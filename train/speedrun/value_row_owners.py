"""Vocabulary-row ownership for the four Identity value tables, and the all-reduce and Adam step of the rest of the
Identity flat gradient: wte and lm_head early in bf16, the lambdas and value gates in fp32."""
import torch
import torch.distributed as dist

PARTNER = (2, 3, 0, 1)


def bind(model, group, rates):
    """rates: the tables' Adam rate at every Identity update, (updates,) fp32 on the device."""
    blocks = tuple(model.ve)
    values = torch.stack([model.ve[i] for i in blocks], dim=1).contiguous()
    vocab = values.shape[0]
    model.owner_bank = values
    model.owner_group = group
    model.owner_stream = torch.cuda.Stream()
    model.owner_rates = rates
    model.owner_slice = slice(model.rank * (vocab // 8), (model.rank + 1) * (vocab // 8))
    model.owner_in = torch.empty_like(values[model.owner_slice], dtype=torch.float16)
    model.owner_early_end = model.wte.numel() + model.lm_head.numel()
    model.owner_ve_start = model.flat_grad.numel() - values.numel()
    model.owner_early_wire = torch.empty(model.owner_early_end, device=values.device, dtype=torch.bfloat16)
    for k, block in enumerate(blocks):
        param = values[:, k]
        model.ve[block] = param
        _, grad, lr = model.adam[8 + k]
        model.adam[8 + k] = param, grad, lr


def reduce_early(model):
    # (id_kernels.wte_csr_to_bf16 and identity_head_product.staged_product wrote owner_early_wire)
    return dist.all_reduce(model.owner_early_wire, group=model.early_group, async_op=True)


def reduce_small(model):
    return dist.all_reduce(model.flat_grad[model.owner_early_end:model.owner_ve_start], group=model.early_group, async_op=True)


def delta_rows(g, ms, vs, n, rate, step, beta1, beta2, eps):
    c1, c2 = 1 - beta1 ** (step + 1), 1 - beta2 ** (step + 1)
    out = []
    for j in range(4):
        grad = ((g[:, j].float() * 0.03125) / n).to(torch.bfloat16).float()
        m = beta1 * ms[j] + (1 - beta1) * grad
        v = beta2 * vs[j] + (1 - beta2) * grad.square()
        out.append(rate * (m / c1) / (torch.sqrt(v) / torch.sqrt(c2) + eps))
        ms[j].copy_(m)
        vs[j].copy_(v)
    return torch.stack(out)


@torch.compile(dynamic=False, options={'combo_kernels': True})
def _delta_and_stats(g, ms, vs, frames, n, rate, step, beta1, beta2, eps):
    delta = delta_rows(g, ms, vs, n, rate, step, beta1, beta2, eps)
    transform = torch.bmm(frames, frames[list(PARTNER)].transpose(1, 2))
    sent = torch.bmm(delta, transform)
    borrow = sent[list(PARTNER)]
    scalar = torch.stack([delta.square().sum((1, 2)), borrow.square().sum((1, 2)),
                          (delta * borrow).sum((1, 2))], dim=1)
    stats = torch.cat([delta.sum(1), borrow.sum(1), scalar], dim=1)
    return delta, borrow, stats


@torch.compile(dynamic=False, options={'combo_kernels': True})
def _unpack_shape_apply(values, delta, raw_borrow, stats, vocab: int, gain: float, transfer: float):
    dim = delta.shape[-1]
    mu = stats[:, None, :dim] / vocab
    bm = stats[:, None, dim:2 * dim] / vocab
    total, borrow_total, cross = stats[:, 2 * dim:].unbind(1)
    c2 = (total - vocab * mu.square().sum((1, 2))).clamp_min(0.)
    b2 = (borrow_total - vocab * bm.square().sum((1, 2))).clamp_min(0.)
    cb = cross - vocab * (mu * bm).sum((1, 2))
    centered, borrowed = delta - mu, raw_borrow - bm
    total = total[:, None, None]
    csq = c2[:, None, None]
    bsq = b2[:, None, None]
    cross = cb[:, None, None]
    common = vocab * mu.square().sum((1, 2), keepdim=True)
    s = torch.sqrt(total / (total + (gain * gain - 1.) * common).clamp_min(1.e-30))
    energy = s.square() * csq
    b = torch.sqrt(energy / bsq.clamp_min(1.e-30))
    mixed = (1. + transfer * transfer) * energy + 2 * transfer * s * b * cross
    scale = torch.sqrt(energy / mixed.clamp_min(1.e-30))
    shaped = gain * s * mu + scale * (s * centered + transfer * b * borrowed)
    return (values.float() - shaped.transpose(0, 1)).to(values.dtype).contiguous()


@torch.compile(dynamic=False, options={'combo_kernels': True})
def _delta_and_apply(values, g, ms, vs, n, rate, step, beta1, beta2, eps):
    delta = delta_rows(g, ms, vs, n, rate, step, beta1, beta2, eps)
    return (values.float() - delta.transpose(0, 1)).to(values.dtype).contiguous()


def advance(model, n, frames, api, at):
    """at: the update's index, (1,) int64."""
    rows = model.owner_slice
    rate = model.owner_rates.index_select(0, at)[0]
    ms = [m[rows] for m in model.m[8:]]
    vs = [v[rows] for v in model.v[8:]]
    if api.SHAPING_ON:
        delta, sent, stats = _delta_and_stats(model.owner_in, ms, vs, frames, n, rate, model.step_t,
                                              api.BETA1, api.BETA2, api.ADAM_EPS)
        dist.all_reduce(stats, group=model.owner_group)
        published = _unpack_shape_apply(model.owner_bank[rows], delta, sent, stats,
                                        model.owner_bank.shape[0], api.VE_COMMON_GAIN, api.VE_PARTNER_GAIN)
    else:
        published = _delta_and_apply(model.owner_bank[rows], model.owner_in, ms, vs, n, rate, model.step_t,
                                     api.BETA1, api.BETA2, api.ADAM_EPS)
    gathered = dist.all_gather_into_tensor(model.owner_bank, published,
                                           group=model.owner_group, async_op=True)
    gathered.wait()
    return published


def update_early(model, works, n, api):
    works['flat_early'].wait()
    wte_n = model.wte.numel()
    wte_g = model.owner_early_wire[:wte_n].view_as(model.wte)
    lm_g = model.owner_early_wire[wte_n:].view_as(model.lm_head)
    api.adam_math_early(model.wte, model.lm_head, model.lm_head_bf, model.lm_head_t_bf,
                        wte_g, lm_g, n, model.m[0], model.v[0], model.v[1],
                        model.step_t, api.SHAPING_ON)


def update_small(model, works, n, api):
    works['small'].wait()
    ps, gs, lrs = zip(*model.adam[2:8])
    gates_bf = [model.gates_bf[i] for i in api.VE_BLOCKS]
    api.adam_math_small(list(ps), list(gs), gates_bf, n, model.m[2:8], model.v[2:8], lrs, model.step_t)
    torch.cuda.current_stream().wait_stream(model.owner_stream)
