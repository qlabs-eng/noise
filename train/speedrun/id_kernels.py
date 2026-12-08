"""Identity-phase kernels: embedding gather, batched cuBLAS products, block/lambda credits, wte CSR gradient,
lm_head gradient product, and value-gate gradients."""
import functools
import torch
import triton
import triton.language as tl
import attention_wire


@triton.jit
def _gather_id_embeddings_kernel(Wte, OwnerBank, Ids, LamR, Lam0, OutVE4, OutX0, OutMixed0, OutN1_0,
                                N_TOK: tl.constexpr, BT: tl.constexpr):
    """Table 0: the tokens' wte rows RMS-normed (OutX0), block 0's input LamR[0] * x0 + Lam0[0] * x0 (OutMixed0) and
    its RMS norm in bf16 (OutN1_0). Tables 1-4: the tokens' rows of the four value tables (OwnerBank, (V, 4, 512))."""
    tok_blk = tl.program_id(0)
    tbl = tl.program_id(1)
    t = tok_blk * BT + tl.arange(0, BT)
    col = tl.arange(0, 512)
    ids = tl.load(Ids + t).to(tl.int64)
    dst_tok = t[:, None].to(tl.int64) * 512 + col[None, :]
    if tbl == 0:
        e = tl.load(Wte + ids[:, None] * 512 + col[None, :]).to(tl.float32)
        inv0 = tl.rsqrt(tl.sum(e * e, 1) * (1.0 / 512.0) + 1.0e-6)
        x0 = e * inv0[:, None]
        tl.store(OutX0 + dst_tok, x0)
        lr0 = tl.load(LamR).to(tl.float32)
        l00 = tl.load(Lam0).to(tl.float32)
        mixed0 = lr0 * x0 + l00 * x0
        tl.store(OutMixed0 + dst_tok, mixed0)
        inv1 = tl.rsqrt(tl.sum(mixed0 * mixed0, 1) * (1.0 / 512.0) + 1.0e-6)
        tl.store(OutN1_0 + dst_tok, (mixed0 * inv1[:, None]).to(tl.bfloat16))
    else:
        vals = tl.load(OwnerBank + (ids[:, None] * 4 + (tbl - 1)) * 512 + col[None, :])
        tl.store(OutVE4 + (tbl - 1).to(tl.int64) * (N_TOK * 512) + dst_tok, vals)


def gather_id_embeddings(wte: torch.Tensor, owner_bank: torch.Tensor, ids: torch.Tensor,
                        lam_r: torch.Tensor, lam_0: torch.Tensor):
    b, t = ids.shape
    n_tok = b * t
    assert wte.is_contiguous() and owner_bank.is_contiguous() and n_tok % 4 == 0 and wte.shape[1] == 512
    ve4 = torch.empty((4, n_tok, 512), device=wte.device, dtype=wte.dtype)
    x0 = torch.empty((n_tok, 512), device=wte.device, dtype=torch.bfloat16)
    mixed0 = torch.empty((n_tok, 512), device=wte.device, dtype=torch.bfloat16)
    n1_0 = torch.empty((n_tok, 512), device=wte.device, dtype=torch.bfloat16)
    _gather_id_embeddings_kernel[(n_tok // 4, 5)](
        wte, owner_bank, ids.view(-1), lam_r, lam_0, ve4, x0, mixed0, n1_0,
        N_TOK=n_tok, BT=4, num_warps=4, enable_fp_fusion=True)
    return ve4, x0, mixed0, n1_0


@functools.cache
def _get_scales(dev):
    """cuBLAS's alpha = 1 and beta = 0 as device scalars (the batched products run in device pointer mode)."""
    return torch.ones((), device=dev, dtype=torch.float32), torch.zeros((), device=dev, dtype=torch.float32)


def at_b_layers(As, Bs, out):
    """out[l] = As[l]^T @ Bs[l] (bf16 out, fp32 accumulation) for len(As) pairs of (K, P) / (K, Q) bf16 matrices by one
    cublasGemmBatchedEx call."""
    count = len(As)
    p, q = As[0].shape[-1], Bs[0].shape[-1]
    k = As[0].numel() // p
    assert count == len(Bs) == len(out) and all(x.shape == (p, q) and x.is_contiguous() for x in out)
    assert all(a.numel() == k * p for a in As) and all(b.numel() == k * q for b in Bs)
    alpha, zero = _get_scales(As[0].device)
    algo = 99 if (count == 24 and p == 512 and q == 512 and k == 4096) else -1
    attention_wire._products(Bs, As, tuple(out), k, p, q, alpha, zero, algo=algo)


@triton.jit
def _block_and_scalar_credits_kernel(CreditTop, Ps, LamR, CredB, CtE4, CtScale, Partial,
                                     N: tl.constexpr, BLOCKS: tl.constexpr, BT: tl.constexpr):
    """BT tokens' block credits, their top credit in E4M3 with each row's scale, and this program's part of the dot
    products (see block_and_scalar_credits)."""
    pid = tl.program_id(0)
    row = pid * BT + tl.arange(0, BT)
    col = tl.arange(0, 512)
    off = row[:, None].to(tl.int64) * 512 + col[None, :]
    stride_l: tl.constexpr = N * 512

    ct = tl.load(CreditTop + off).to(tl.float32)
    am = tl.maximum(tl.max(tl.abs(ct), 1), 1.0e-12)
    tl.store(CtScale + row, am * (1.0 / 448.0))
    tl.store(CtE4 + off, tl.minimum(tl.maximum(ct * (448.0 / am)[:, None], -448.0), 448.0).to(tl.float8e4nv))
    tl.store(CredB + 7 * stride_l + off, ct.to(tl.bfloat16))
    s = tl.load(LamR + 7).to(tl.float32)
    for layer in tl.static_range(6, -1, -1):
        tl.store(CredB + layer * stride_l + off, (ct * s).to(tl.bfloat16))
        if layer > 0:
            s = tl.load(LamR + layer).to(tl.float32) * s
    for j in tl.static_range(8):
        tl.store(Partial + j * BLOCKS + pid, tl.sum(tl.sum(ct * tl.load(Ps[j] + off, eviction_policy='evict_first').to(tl.float32), axis=1), axis=0))


@triton.jit
def _finish_scalars_kernel(Partial, LamR, Lam0, GradLamR, GradLam0, GainOut, S8Out, BLOCKS: tl.constexpr):
    idx = tl.arange(0, BLOCKS)
    for j in tl.static_range(8):
        s = 1.0
        for i in tl.static_range(7, j, -1):
            s = tl.load(LamR + i).to(tl.float32) * s
        d = tl.sum(tl.load(Partial + j * BLOCKS + idx), 0)
        term = tl.load(Lam0 + j).to(tl.float32) * s
        if j == 0:
            s0, d0, gain = s, d, term
        else:
            gain = gain + term
        tl.store(S8Out + j, s)
        tl.store(GradLamR + j, s * d)
        tl.store(GradLam0 + j, s * d0)
    tl.store(GainOut, gain + tl.load(LamR).to(tl.float32) * s0)


def block_and_scalar_credits(credit_top, p0, p1, p2, p3, p4, p5, p6, p7, lam_r, lam_0, grad_lam_r, grad_lam_0):
    """With s_l = lam_r[l + 1] * ... * lam_r[7] and d_l the dot product of credit_top with p_l (p0..p7: x0 and the
    output streams of blocks 0-6): returns the blocks' credits bf16(credit_top * s_l), (8, N, 512), and x0's gain
    sum_l lam_0[l] * s_l + lam_r[0] * s_0 (x0's credit is the gain times credit_top), and writes
    grad_lam_r[l] = s_l * d_l and grad_lam_0[l] = s_l * d_0. Also returns the top credit in E4M3 with its row scales
    and the layer scalars (cut_mlp.hidden_credits)."""
    n = credit_top.shape[0]
    bt = 4
    blocks = n // bt
    assert n % bt == 0 and (blocks & (blocks - 1)) == 0
    dev = credit_top.device
    credb = torch.empty((8, n, 512), device=dev, dtype=torch.bfloat16)
    ct_e4 = torch.empty((n, 512), device=dev, dtype=torch.float8_e4m3fn)
    ct_sc = torch.empty((n,), device=dev, dtype=torch.float32)
    s8 = torch.empty((8,), device=dev, dtype=torch.float32)
    partial = torch.empty((8, blocks), device=dev, dtype=torch.float32)
    gain_out = torch.empty((1,), device=dev, dtype=torch.float32)
    _block_and_scalar_credits_kernel[(blocks,)](
        credit_top, (p0, p1, p2, p3, p4, p5, p6, p7), lam_r, credb, ct_e4, ct_sc, partial,
        N=n, BLOCKS=blocks, BT=bt, num_warps=4)
    _finish_scalars_kernel[(1,)](partial, lam_r, lam_0, grad_lam_r, grad_lam_0, gain_out, s8, BLOCKS=blocks, num_warps=4)
    return credb, gain_out, ct_e4, ct_sc, s8


@triton.jit
def _wte_csr_to_bf16_kernel(CreditTop, GainPtr, Positions, Starts, OutBF16):
    v = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, 512)
    gain = tl.load(GainPtr).to(tl.float32)
    first = tl.load(Starts + v)
    last = tl.load(Starts + v + 1)
    acc = tl.zeros((512,), dtype=tl.float32)
    for idx in range(first, last):
        pos = tl.load(Positions + idx).to(tl.int64)
        acc += tl.load(CreditTop + pos * 512 + col)
    tl.store(OutBF16 + v * 512 + col, (acc * gain).to(tl.bfloat16))


def wte_csr_to_bf16(credit_top, gain_ptr, positions, starts, out_bf16):
    """The embedding's gradient: out_bf16[v] = bf16(gain * the sum of credit_top over token v's positions, in order,
    positions[starts[v]:starts[v + 1]] of identity_lexical's plan)."""
    _wte_csr_to_bf16_kernel[(4096,)](credit_top, gain_ptr, positions, starts, out_bf16, num_warps=4)


@triton.jit
def _id_ve_gate_finish(Part, Outs, SK: tl.constexpr):
    idx = tl.arange(0, 256)
    ch = idx // 8
    hd = idx % 8
    for slot in tl.static_range(4):
        s = tl.zeros((256,), dtype=tl.float32)
        for sk in tl.static_range(SK):
            s += tl.load(Part + ((slot * 8 + hd) * SK + sk) * 32 + ch)
        tl.store(Outs[slot] + idx, s)


def value_gate_credits_into(zs, ves, vcredits, n1s, outs):
    """The four value gates' gradients, summed over SK token chunks into outs ((32, 8) fp32 each)."""
    n_tok = zs[0].shape[0]
    sk = 16
    assert len(zs) == 4 and n_tok % (sk * 128) == 0
    part = torch.empty((4 * 8 * sk * 32,), device=zs[0].device, dtype=torch.float32)
    attention_wire._ve_gate_splitk_reduce[(sk, 4, 8)](
        tuple(zs), tuple(n1s), None, part, n_tok, sk, tuple(ves), tuple(vcredits), num_warps=4)
    _id_ve_gate_finish[(1,)](part, tuple(outs), SK=sk, num_warps=4)


@functools.cache
def _head_scales(dev):
    return (torch.full((), 0.015625, device=dev, dtype=torch.float32),
            torch.zeros((), device=dev, dtype=torch.float32))


def staged_head_product(hidden, response, out):
    """Identity lm_head gradient written directly in bf16 into the wire via cuBLAS."""
    alpha, zero = _head_scales(hidden.device)
    n, d = hidden.shape
    v = response.shape[1]
    if n == 1024:
        attention_wire._products([response], [hidden], [out], n, d, v, alpha, zero, algo=14)
    else:
        attention_wire._product(response, hidden, out, n, d, v, alpha, zero)

def recenter_gate_logits(cut_model, optimizer, input_units=256):
    def nb(xx):
        return (xx.float() * torch.rsqrt(xx.float().square().mean(-1, True) + torch.finfo(torch.float32).eps)).bfloat16()
    wt = nb(cut_model.transformer.wte.weight)
    z = (cut_model.resid_lambdas[0] + cut_model.x0_lambdas[0]) * wt.float()
    mb = optimizer.optimizers[0].mlp_publication.weights
    h = (nb(z) @ mb['transformer.h.0.mlp.c_fc'][:input_units].T).float().relu().square().bfloat16()
    zz = z + (h @ mb['transformer.h.0.mlp.c_proj'][:, :input_units].T).float()
    x = nb(cut_model.resid_lambdas[1] * zz + cut_model.x0_lambdas[1] * wt.float())[:, :32].contiguous()
    g = cut_model.transformer.h[1].attn.ve_gate.weight
    ta = cut_model.value_embeds['1'].weight
    old = (x @ g.bfloat16().T).float()
    xm = x.float().mean(0)
    bias = xm / xm.square().sum().clamp_min(1.e-8)
    av = old.mean(0)
    newav = av.lerp(torch.full_like(av, 1.6), 1.0)
    ng = g.float() * 0.5 + torch.outer(newav - 0.5 * av, bias)
    new = (x @ ng.bfloat16().T).float()
    nu = (ta.view(4096, 8, 64).float() * (old.sigmoid() / new.sigmoid().clamp_min(1.e-6))[:, :, None]).view(4096, 512)
    return ng, nu
