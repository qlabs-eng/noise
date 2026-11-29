"""The Identity phase's readout from the clean logits: the final stream's credit, each token's clean loss and the
lm_head's response. The credit is a one-sided finite difference along 512 sign-flipped Walsh-Hadamard directions; the
moved loss is a third-order expansion of the softmax partition sum whose second- and third-order terms involving the
direction are sampled at one vocabulary entry in STRIDE. The head's response is each logit's central loss difference
over raw logit +- 0.1."""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice
import fwht
import id_kernels


@triton.jit
def _tanh_exp2(x, CAP: tl.constexpr):
    # tanh(x / CAP) from e = exp(-2 |x| / CAP), which cannot overflow
    k: tl.constexpr = 2.0 * 1.4426950408889634 / CAP
    e = tl.exp2(-tl.abs(x) * k)
    return tl.where(x >= 0.0, 1.0, -1.0) * ((1.0 - e) / (1.0 + e))


@triton.jit
def _step_signs(Step, col, SEED: tl.constexpr):
    s = tl.load(Step).to(tl.uint32)
    c = col.to(tl.uint32)
    z = s * tl.full((), 0x9E3779B1, tl.uint32) + c * tl.full((), 0x85EBCA77, tl.uint32) + tl.full((), SEED, tl.uint32)
    z = (z ^ (z >> 15)) * tl.full((), 0x2C1B3C6D, tl.uint32)
    z = (z ^ (z >> 12)) * tl.full((), 0x297A2D39, tl.uint32)
    z = z ^ (z >> 15)
    return 1.0 - 2.0 * (z & 1).to(tl.float32)


@triton.jit
def _indices_kernel(Step, Pick, GROUPS: tl.constexpr, STRIDE: tl.constexpr, RANK: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    groups = i.to(tl.uint32)
    step = tl.load(Step).to(tl.uint32)
    # _step_signs' mix with a salt of its own (134), so the picks are not the probe signs' stream
    z = groups * tl.full((), 0x85EBCA77, tl.uint32) + step * tl.full((), 0x9E3779B1, tl.uint32) + 134
    z = (z ^ (z >> 15)) * tl.full((), 0x2C1B3C6D, tl.uint32)
    z = (z ^ (z >> 12)) * tl.full((), 0x297A2D39, tl.uint32)
    phase = ((z ^ (z >> 15)) + RANK) & (STRIDE - 1)
    tl.store(Pick + i, (groups * STRIDE + phase).to(tl.int64), i < GROUPS)


def indices(step, rank: int, stride: int, vocab: int):
    groups = vocab // stride
    out = torch.empty((groups,), device=step.device, dtype=torch.int64)
    _indices_kernel[(triton.cdiv(groups, 256),)](step, out, GROUPS=groups, STRIDE=stride, RANK=rank, BLOCK=256)
    return out


@triton.jit
def _pick_powers_kernel(LM_T, Pick, Step, CB, C2, C3, SEED: tl.constexpr, BR: tl.constexpr):
    """The sampled vocabulary entries' directions c = FWHT(signs * the entry's lm_head vector) and c^2, c^3, in bf16."""
    row = tl.program_id(0) * BR + tl.arange(0, BR)
    col = tl.arange(0, 512)
    idx = tl.load(Pick + row).to(tl.int64)
    w = tl.load(LM_T + idx[:, None] * 512 + col[None, :]).to(tl.float32)
    sign = _step_signs(Step, col, SEED)[None, :]
    c = fwht._butterfly(w * sign, BR)
    off = row[:, None] * 512 + col[None, :]
    tl.store(CB + off, c.to(tl.bfloat16))
    tl.store(C2 + off, (c * c).to(tl.bfloat16))
    tl.store(C3 + off, (c * c * c).to(tl.bfloat16))


@triton.jit
def _sample_weights_and_head_kernel(RawF32, Pick, Y, FG1, Fast, Rows, Total, RawY, LossOut, HeadOut,
                                   T: tl.constexpr, V: tl.constexpr, BLOCK: tl.constexpr,
                                   CAP: tl.constexpr, STRIDE: tl.constexpr):
    """One token's logits in two passes: the readout cycle's per-logit part, the target's raw logit and the clean loss;
    then every logit's central loss difference times 320 in fp16 (staged_product's 1 / 64 makes that 1 / 0.2)."""
    token = tl.program_id(0).to(tl.int64)
    y_tok = tl.load(Y + token).to(tl.int64)
    raw_y = tl.load(RawF32 + token * V + y_tok)
    tl.store(RawY + token, raw_y)
    total = tl.zeros((BLOCK,), tl.float32)
    r1 = tl.zeros((BLOCK,), tl.float32)
    r2 = tl.zeros((BLOCK,), tl.float32)
    r3 = tl.zeros((BLOCK,), tl.float32)
    inv_cap: tl.constexpr = 1.0 / CAP
    log2e: tl.constexpr = 1.4426950408889634
    k_exp: tl.constexpr = CAP * 1.4426950408889634
    for v0 in range(0, V, BLOCK):
        cols = v0 + tl.arange(0, BLOCK)
        out = token * V + cols
        z = tl.load(RawF32 + out)
        t = _tanh_exp2(z, CAP)
        f = tl.exp2(k_exp * t)
        g1 = 1.0 - t * t
        d1 = -2.0 * t * g1 * inv_cap
        d2 = -2.0 * g1 * (1.0 - 3.0 * t * t) * (inv_cap * inv_cap)
        g2 = g1 * g1 + d1
        g3 = g1 * g1 * g1 + 3.0 * g1 * d1 + d2
        fz = f * z
        fzz = fz * z
        total += f
        r1 += fz * g1
        r2 += fzz * g2
        r3 += fzz * z * g3
        tl.store(FG1 + out, (f * g1).to(tl.bfloat16))
        compact = token * (V // STRIDE) + cols // STRIDE
        selected = cols == tl.load(Pick + cols // STRIDE)
        tl.store(Fast + compact, (fz * g2).to(tl.bfloat16), selected)
        tl.store(Fast + 1 * T * (V // STRIDE) + compact, (fzz * g3).to(tl.bfloat16), selected)
        tl.store(Fast + 2 * T * (V // STRIDE) + compact, (f * g2).to(tl.bfloat16), selected)
        tl.store(Fast + 3 * T * (V // STRIDE) + compact, (fz * g3).to(tl.bfloat16), selected)
        tl.store(Fast + 4 * T * (V // STRIDE) + compact, (f * g3).to(tl.bfloat16), selected)
    tot = tl.sum(total, 0)
    tl.store(Total + token, tot)
    tl.store(Rows + token * 3, tl.sum(r1, 0))
    tl.store(Rows + token * 3 + 1, tl.sum(r2, 0))
    tl.store(Rows + token * 3 + 2, tl.sum(r3, 0))
    clean_y = CAP * _tanh_exp2(raw_y, CAP)
    tl.store(LossOut + token, tl.log(tot) - clean_y)
    inv_tot = 1.0 / tot
    # tanh(0.1 / CAP), written out for CAP = 15
    th: tl.constexpr = 0.0066665679029903665
    for v0 in range(0, V, BLOCK):
        cols = v0 + tl.arange(0, BLOCK)
        out = token * V + cols
        z = tl.load(RawF32 + out, eviction_policy='evict_first')
        t0 = _tanh_exp2(z, CAP)
        clean = CAP * t0
        up = CAP * ((t0 + th) / (1.0 + t0 * th))
        dn = CAP * ((t0 - th) / (1.0 - t0 * th))
        p = tl.exp2(clean * log2e) * inv_tot
        a = p * (tl.exp2((up - clean) * log2e) - 1.0)
        b = p * (tl.exp2((dn - clean) * log2e) - 1.0)
        diff = libdevice.log1p((a - b) / (1.0 + b))
        delta = diff - tl.where(cols == y_tok, up - dn, 0.0)
        tl.store(HeadOut + out, (delta * 320.0).to(tl.float16))


@triton.jit
def _finish_credit_kernel(X, ExactRaw, PAll, Rows, Total, RawY, LM_T, Y, Step, Out,
                          N: tl.constexpr, STRIDE: tl.constexpr, CAP: tl.constexpr, SIGMA: tl.constexpr,
                          EPS: tl.constexpr, SEED: tl.constexpr, BR: tl.constexpr):
    """The readout cycle's finish for BR tokens: the moved loss at the 512 probes (the target's logit in closed form)
    and its difference over step through the signed FWHT."""
    row = tl.program_id(0) * BR + tl.arange(0, BR)
    col = tl.arange(0, 512)
    off = row[:, None] * 512 + col[None, :]
    sign = _step_signs(Step, col, SEED)[None, :]

    x = tl.load(X + off, eviction_policy='evict_first').to(tl.float32)
    sq = tl.sum(x * x, 1)
    step = SIGMA * tl.maximum(tl.sqrt(sq * (1.0 / 512.0)), 1e-6)
    dots = fwht._butterfly(x * sign, BR)
    inv0 = tl.rsqrt(sq * (1.0 / 512.0) + EPS)
    inv = tl.rsqrt((sq[:, None] + 2.0 * step[:, None] * dots + (step * step)[:, None] * 512.0) * (1.0 / 512.0) + EPS)
    delta = inv / inv0[:, None] - 1.0
    sigma = step[:, None] * inv

    exact = fwht._butterfly(tl.load(ExactRaw + off) * sign, BR)
    y_tok = tl.load(Y + row).to(tl.int64)
    wy = tl.load(LM_T + y_tok[:, None] * 512 + col[None, :]).to(tl.float32)
    dirs_y = fwht._butterfly(wy * sign, BR)

    stride_p: tl.constexpr = N * 512
    f0 = tl.load(PAll + off).to(tl.float32) * STRIDE
    f1 = tl.load(PAll + stride_p + off).to(tl.float32) * STRIDE
    f2 = tl.load(PAll + 2 * stride_p + off).to(tl.float32) * STRIDE
    f3 = tl.load(PAll + 3 * stride_p + off).to(tl.float32) * STRIDE
    f4 = tl.load(PAll + 4 * stride_p + off).to(tl.float32) * STRIDE

    r1 = tl.load(Rows + row * 3)[:, None]
    r2 = tl.load(Rows + row * 3 + 1)[:, None]
    r3 = tl.load(Rows + row * 3 + 2)[:, None]
    tot = tl.load(Total + row)[:, None]
    raw_y = tl.load(RawY + row)[:, None]

    d2 = delta * delta
    s2 = sigma * sigma
    ratio = (sigma * exact + delta * sigma * f0 + 0.5 * d2 * sigma * f1 + 0.5 * s2 * f2
             + 0.5 * delta * s2 * f3 + (s2 * sigma) * (1.0 / 6.0) * f4
             + delta * r1 + 0.5 * d2 * r2 + (d2 * delta) * (1.0 / 6.0) * r3)

    cap_c = CAP * _tanh_exp2(raw_y, CAP)
    moved_y = raw_y * (1.0 + delta) + sigma * dirs_y
    cap_m = CAP * _tanh_exp2(moved_y, CAP)

    scaled = (libdevice.log1p(ratio / tot) - (cap_m - cap_c)) / (step[:, None] * 512.0)
    out = fwht._butterfly(scaled, BR) * sign
    tl.store(Out + off, out)


def credit_and_head(ops, model, x, y, stride, raw_f32):
    if stride not in (1, 2, 4):
        raise ValueError("Identity vocabulary stride must be 1, 2, or 4")
    dev = x.device
    tokens, vocab = raw_f32.shape
    groups = vocab // stride
    pick = indices(model.step_t, model.rank, stride, ops.VOCAB)

    fg1 = torch.empty((tokens, vocab), device=dev, dtype=torch.bfloat16)
    fast = torch.empty((5, tokens, groups), device=dev, dtype=torch.bfloat16)
    rows = torch.empty((tokens, 3), device=dev, dtype=torch.float32)
    total = torch.empty((tokens,), device=dev, dtype=torch.float32)
    raw_y = torch.empty((tokens,), device=dev, dtype=torch.float32)
    loss_out = torch.empty((tokens,), device=dev, dtype=torch.float32)
    head_out = torch.empty((tokens, vocab), device=dev, dtype=torch.float16)
    _sample_weights_and_head_kernel[(tokens,)](
        raw_f32, pick, y, fg1, fast, rows, total, raw_y, loss_out, head_out,
        T=tokens, V=vocab, BLOCK=512, CAP=ops.SOFTCAP, STRIDE=stride, num_warps=4)

    lm_t = model.lm_head_t_bf
    exact_raw = torch.mm(fg1, lm_t, out_dtype=torch.float32)

    cb = torch.empty((groups, 512), device=dev, dtype=torch.bfloat16)
    c2 = torch.empty((groups, 512), device=dev, dtype=torch.bfloat16)
    c3 = torch.empty((groups, 512), device=dev, dtype=torch.bfloat16)
    _pick_powers_kernel[(triton.cdiv(groups, 4),)](
        lm_t, pick, model.step_t, cb, c2, c3, SEED=ops.SEED, BR=4, num_warps=4)

    p_all = torch.empty((5, tokens, 512), device=dev, dtype=torch.bfloat16)
    id_kernels.mm_batched_bf16(fast.unbind(0), [cb, cb, c2, c2, c3], p_all)

    out = torch.empty((tokens, 512), device=dev, dtype=torch.float32)
    _finish_credit_kernel[(triton.cdiv(tokens, 4),)](
        x, exact_raw, p_all, rows, total, raw_y, lm_t, y, model.step_t, out,
        N=tokens, STRIDE=stride, CAP=ops.SOFTCAP, SIGMA=ops.SIGMA, EPS=ops.EPS, SEED=ops.SEED, BR=4, num_warps=4)
    return out, loss_out, head_out
