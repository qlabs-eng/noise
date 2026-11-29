"""Identity-phase kernels: fused pieces of the identity step (forward_impl and identity_grad): the embedding gather,
batched cuBLAS products, the blocks' and lambdas' credits, the embedding's gradient and the value gates' gradients."""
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
    x0 = torch.empty((n_tok, 512), device=wte.device, dtype=torch.float32)
    mixed0 = torch.empty((n_tok, 512), device=wte.device, dtype=torch.float32)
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
    assert count == len(Bs) and out.shape == (count, p, q) and out.is_contiguous()
    assert all(a.numel() == k * p for a in As) and all(b.numel() == k * q for b in Bs)
    alpha, zero = _get_scales(out.device)
    attention_wire._products(Bs, As, out.unbind(0), k, p, q, p, alpha, zero)


def mm_batched_bf16(As, Bs, out):
    """out[j] = bf16(As[j] @ Bs[j]) (fp32 accumulation) for len(As) pairs of (M, K) @ (K, N) bf16 matrices
    in one cublasGemmBatchedEx call."""
    count = len(As)
    m, k = As[0].shape
    n = Bs[0].shape[1]
    assert count == len(Bs) and out.shape == (count, m, n) and out.is_contiguous()
    alpha, zero = _get_scales(out.device)
    attention_wire._products(Bs, As, out.unbind(0), k, m, n, k, alpha, zero, transpose=0)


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
        tl.store(Partial + j * BLOCKS + pid, tl.sum(tl.sum(ct * tl.load(Ps[j] + off).to(tl.float32), axis=1), axis=0))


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
    and the layer scalars (cut_mlp.hidden_credits_rms)."""
    n = credit_top.shape[0]
    bt = 8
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
        N=n, BLOCKS=blocks, BT=bt, num_warps=8)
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
def _id_ve_gate_chunk(Z0, Z1, Z2, Z3, VE0, VE1, VE2, VE3, VC0, VC1, VC2, VC3,
                       N0, N1, N2, N3, Part,
                       N_TOK: tl.constexpr, BT: tl.constexpr, SK: tl.constexpr):
    """One of SK token chunks of a gated block (slot) and head: the sum over tokens of slope * dot(value credit, value
    embedding) * the block's normed input's first 32 channels; slope: the gate 2 sigmoid(z)'s central difference."""
    sk = tl.program_id(0)
    slot = tl.program_id(1)
    head = tl.program_id(2)
    ch = tl.arange(0, 32)
    hd = tl.arange(0, 64)
    acc = tl.zeros((32,), dtype=tl.float32)
    chunk = N_TOK // SK
    t_start = sk * chunk
    log2e: tl.constexpr = 1.4426950408889634
    for t0 in range(0, chunk, BT):
        t = t_start + t0 + tl.arange(0, BT)
        if slot == 0:
            z = tl.load(Z0 + t * 8 + head).to(tl.float32)
            ve = tl.load(VE0 + t[:, None] * 512 + head * 64 + hd[None, :]).to(tl.float32)
            vc = tl.load(VC0 + t[:, None] * 512 + head * 64 + hd[None, :]).to(tl.float32)
            xv = tl.load(N0 + t[:, None] * 512 + ch[None, :]).to(tl.float32)
        elif slot == 1:
            z = tl.load(Z1 + t * 8 + head).to(tl.float32)
            ve = tl.load(VE1 + t[:, None] * 512 + head * 64 + hd[None, :]).to(tl.float32)
            vc = tl.load(VC1 + t[:, None] * 512 + head * 64 + hd[None, :]).to(tl.float32)
            xv = tl.load(N1 + t[:, None] * 512 + ch[None, :]).to(tl.float32)
        elif slot == 2:
            z = tl.load(Z2 + t * 8 + head).to(tl.float32)
            ve = tl.load(VE2 + t[:, None] * 512 + head * 64 + hd[None, :]).to(tl.float32)
            vc = tl.load(VC2 + t[:, None] * 512 + head * 64 + hd[None, :]).to(tl.float32)
            xv = tl.load(N2 + t[:, None] * 512 + ch[None, :]).to(tl.float32)
        else:
            z = tl.load(Z3 + t * 8 + head).to(tl.float32)
            ve = tl.load(VE3 + t[:, None] * 512 + head * 64 + hd[None, :]).to(tl.float32)
            vc = tl.load(VC3 + t[:, None] * 512 + head * 64 + hd[None, :]).to(tl.float32)
            xv = tl.load(N3 + t[:, None] * 512 + ch[None, :]).to(tl.float32)
        read = tl.sum(vc * ve, axis=1)
        slope = (1.0 / (1.0 + tl.exp2(-(z + 0.1) * log2e)) - 1.0 / (1.0 + tl.exp2(-(z - 0.1) * log2e))) * 10.0
        acc += tl.sum((slope * read)[:, None] * xv, axis=0)
    tl.store(Part + ((slot * 8 + head) * SK + sk) * 32 + ch, acc)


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
    _id_ve_gate_chunk[(sk, 4, 8)](*zs, *ves, *vcredits, *n1s, part, N_TOK=n_tok, BT=128, SK=sk, num_warps=4)
    _id_ve_gate_finish[(1,)](part, tuple(outs), SK=sk, num_warps=4)
