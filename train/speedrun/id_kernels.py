"""Identity-phase kernels: embedding gather, batched cuBLAS products, block/lambda credits, wte CSR gradient,
lm_head gradient product, and value-gate gradients."""
import ctypes
import functools
import math
import torch
import torch.nn.functional as F
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import (
    mbarrier, tma, warpgroup_mma, warpgroup_mma_wait, fence_async_shared,
)
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor
import id_p2p_gather
import attention_wire


@triton.jit
def _gather_id_embeddings_kernel(Wte, OwnerBank, Ids, LamR, Lam0, OutVE4, OutX0, OutMixed0, OutN1_0,
                                N_TOK: tl.constexpr, BT: tl.constexpr, SKIP3: tl.constexpr = False):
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
        ve_slot = tbl - 1
        if SKIP3:
            ve_slot = ve_slot + (ve_slot >= 1).to(tl.int32)
        vals = tl.load(OwnerBank + (ids[:, None] * 4 + ve_slot) * 512 + col[None, :])
        tl.store(OutVE4 + ve_slot.to(tl.int64) * (N_TOK * 512) + dst_tok, vals)


def gather_id_embeddings(wte: torch.Tensor, owner_bank: torch.Tensor, ids: torch.Tensor,
                        lam_r: torch.Tensor, lam_0: torch.Tensor, skip3: bool = False, n1_0_out=None):
    b, t = ids.shape
    n_tok = b * t
    assert wte.is_contiguous() and owner_bank.is_contiguous() and n_tok % 4 == 0 and wte.shape[1] == 512
    ve4 = torch.empty((4, n_tok, 512), device=wte.device, dtype=wte.dtype)
    x0 = torch.empty((n_tok, 512), device=wte.device, dtype=torch.bfloat16)
    mixed0 = torch.empty((n_tok, 512), device=wte.device, dtype=torch.bfloat16)
    n1_0 = n1_0_out if n1_0_out is not None else torch.empty((n_tok, 512), device=wte.device, dtype=torch.bfloat16)
    _gather_id_embeddings_kernel[(n_tok // 4, 4 if skip3 else 5)](
        wte, owner_bank, ids.view(-1), lam_r, lam_0, ve4, x0, mixed0, n1_0,
        N_TOK=n_tok, BT=4, SKIP3=skip3, num_warps=4, enable_fp_fusion=True)
    return ve4, x0, mixed0, n1_0


def targets_o_layers(credb: torch.Tensor, c_proj_bf: torch.Tensor, skip0: bool = False, skip3: bool = False, skip6: bool = False, skip2: bool = False):
    """targets_o[i] = credb[i] @ c_proj_bf[i].T over live attention layers only (1 cublasGemmBatchedEx call)."""
    if not (skip0 or skip3 or skip6 or skip2):
        return torch.bmm(credb, c_proj_bf.transpose(1, 2))
    l, m, d = credb.shape
    out = torch.empty((l, m, d), device=credb.device, dtype=credb.dtype)
    live = [i for i in range(l) if not (skip0 and i == 0) and not (skip3 and i == 3) and not (skip6 and i == 6) and not (skip2 and i == 2)]
    count = len(live)
    alpha, zero = _get_scales(credb.device)
    attention_wire.ensure_pre_tables(credb.device)
    ptrs = ([c_proj_bf[i].data_ptr() for i in live]
            + [credb[i].data_ptr() for i in live]
            + [out[i].data_ptr() for i in live])
    addr, _keep = attention_wire._alloc_table_addr(ptrs, credb.device)
    gemm, get_mode, set_mode = attention_wire._blas()
    handle = torch.cuda.current_blas_handle()
    original = ctypes.c_int()
    if get_mode(handle, ctypes.byref(original)) or set_mode(handle, 1):
        raise RuntimeError('cannot set the cuBLAS pointer mode')
    try:
        status = gemm(handle, 1, 0, d, m, d,
                      alpha.data_ptr(), addr, 14, d, addr + 8 * count, 14, d,
                      zero.data_ptr(), addr + 16 * count, 14, d, count, 68, -1)
        if status:
            raise RuntimeError(f'cublasGemmBatchedEx returned status {status}')
    finally:
        if set_mode(handle, original.value):
            raise RuntimeError('cannot restore the cuBLAS pointer mode')
    return out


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


@triton.jit
def _scale_cproj_layers_k(CProjBF, S8, OutBF, SRC_STRIDE: tl.constexpr, SKIP0: tl.constexpr, SKIP3: tl.constexpr, SKIP6: tl.constexpr = False):
    layer = tl.program_id(0).to(tl.int64)
    if (SKIP0 and layer == 0) or (SKIP3 and layer == 3) or (SKIP6 and layer == 6):
        return
    bid = tl.program_id(1).to(tl.int64)
    s = tl.load(S8 + layer).to(tl.float32)
    in_off = bid * 4096 + tl.arange(0, 4096)
    v = tl.load(CProjBF + layer * SRC_STRIDE + in_off, eviction_policy='evict_first').to(tl.float32)
    tl.store(OutBF + layer * (512 * 512) + in_off, (v * s).to(tl.bfloat16), eviction_policy='evict_first')


def targets_o_layers_shared(credit_top: torch.Tensor, c_proj_bf: torch.Tensor, s8: torch.Tensor,
                            scaled_cp_buf: torch.Tensor, skip0: bool = False, skip3: bool = False, skip6: bool = False, skip2: bool = False):
    """targets_o[i] = (s8[i] * credit_top) @ c_proj_bf[i].T reading L2-hot credit_top once (persistent scaled_cp_buf)."""
    assert c_proj_bf.stride(1) == 512 and c_proj_bf.stride(2) == 1 and scaled_cp_buf.is_contiguous()
    l, m, d = c_proj_bf.shape[0], credit_top.shape[0], credit_top.shape[1]
    _scale_cproj_layers_k[(l, (512 * 512) // 4096)](
        c_proj_bf, s8, scaled_cp_buf, SRC_STRIDE=c_proj_bf.stride(0), SKIP0=skip0, SKIP3=skip3, SKIP6=skip6, num_warps=4)
    out = torch.empty((l, m, d), device=credit_top.device, dtype=credit_top.dtype)
    live = [i for i in range(l) if not (skip0 and i == 0) and not (skip3 and i == 3) and not (skip6 and i == 6) and not (skip2 and i == 2)]
    count = len(live)
    alpha, zero = _get_scales(credit_top.device)
    attention_wire.ensure_pre_tables(credit_top.device)
    ptrs = ([scaled_cp_buf[i].data_ptr() for i in live]
            + [credit_top.data_ptr() for _ in live]
            + [out[i].data_ptr() for i in live])
    addr, _keep = attention_wire._alloc_table_addr(ptrs, credit_top.device)
    gemm, get_mode, set_mode = attention_wire._blas()
    handle = torch.cuda.current_blas_handle()
    original = ctypes.c_int()
    if get_mode(handle, ctypes.byref(original)) or set_mode(handle, 1):
        raise RuntimeError('cannot set the cuBLAS pointer mode')
    try:
        status = gemm(handle, 1, 0, d, m, d,
                      alpha.data_ptr(), addr, 14, d, addr + 8 * count, 14, d,
                      zero.data_ptr(), addr + 16 * count, 14, d, count, 68, -1)
        if status:
            raise RuntimeError(f'cublasGemmBatchedEx returned status {status}')
    finally:
        if set_mode(handle, original.value):
            raise RuntimeError('cannot restore the cuBLAS pointer mode')
    return out


@triton.jit
def _block_and_scalar_credits_nocred_kernel(CreditTop, Ps, LamR, CtE4, CtScale, Partial,
                                            N: tl.constexpr, BLOCKS: tl.constexpr, BT: tl.constexpr):
    pid = tl.program_id(0)
    row = pid * BT + tl.arange(0, BT)
    col = tl.arange(0, 512)
    off = row[:, None].to(tl.int64) * 512 + col[None, :]
    ct = tl.load(CreditTop + off).to(tl.float32)
    am = tl.maximum(tl.max(tl.abs(ct), 1), 1.0e-12)
    tl.store(CtScale + row, am * (1.0 / 448.0))
    tl.store(CtE4 + off, tl.minimum(tl.maximum(ct * (448.0 / am)[:, None], -448.0), 448.0).to(tl.float8e4nv))
    for j in tl.static_range(8):
        tl.store(Partial + j * BLOCKS + pid, tl.sum(tl.sum(ct * tl.load(Ps[j] + off, eviction_policy='evict_first').to(tl.float32), axis=1), axis=0))


def block_and_scalar_credits_nocred(credit_top, p0, p1, p2, p3, p4, p5, p6, p7, lam_r, lam_0, grad_lam_r, grad_lam_0):
    n = credit_top.shape[0]
    bt = 8
    blocks = n // bt
    assert n % bt == 0 and (blocks & (blocks - 1)) == 0
    dev = credit_top.device
    ct_e4 = torch.empty((n, 512), device=dev, dtype=torch.float8_e4m3fn)
    ct_sc = torch.empty((n,), device=dev, dtype=torch.float32)
    s8 = torch.empty((8,), device=dev, dtype=torch.float32)
    partial = torch.empty((8, blocks), device=dev, dtype=torch.float32)
    gain_out = torch.empty((1,), device=dev, dtype=torch.float32)
    _block_and_scalar_credits_nocred_kernel[(blocks,)](
        credit_top, (p0, p1, p2, p3, p4, p5, p6, p7), lam_r, ct_e4, ct_sc, partial,
        N=n, BLOCKS=blocks, BT=bt, num_warps=4)
    _finish_scalars_kernel[(1,)](partial, lam_r, lam_0, grad_lam_r, grad_lam_0, gain_out, s8, BLOCKS=blocks, num_warps=4)
    return gain_out, ct_e4, ct_sc, s8



@triton.jit
def _wte_csr_to_bf16_kernel(CreditTop, GainPtr, Positions, Starts, OutBF16):
    v = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, 512)
    first = tl.load(Starts + v)
    last = tl.load(Starts + v + 1)
    cnt = last - first
    if cnt == 0:
        tl.store(OutBF16 + v * 512 + col, tl.zeros((512,), dtype=tl.bfloat16), eviction_policy='evict_first')
        return
    gain = tl.load(GainPtr).to(tl.float32)
    if cnt == 1:
        pos = tl.load(Positions + first).to(tl.int64)
        val = tl.load(CreditTop + pos * 512 + col).to(tl.float32)
        tl.store(OutBF16 + v * 512 + col, (val * gain).to(tl.bfloat16), eviction_policy='evict_first')
        return
    acc = tl.zeros((512,), dtype=tl.float32)
    r8 = tl.arange(0, 8)
    for idx in range(first, last, 8):
        m = (idx + r8) < last
        pos = tl.load(Positions + idx + r8, mask=m, other=0).to(tl.int64)
        vals = tl.load(CreditTop + pos[:, None] * 512 + col[None, :], mask=m[:, None], other=0.0).to(tl.float32)
        acc += tl.sum(vals, axis=0)
    tl.store(OutBF16 + v * 512 + col, (acc * gain).to(tl.bfloat16), eviction_policy='evict_first')


def wte_csr_to_bf16(credit_top, gain_ptr, positions, starts, out_bf16):
    """The embedding's gradient: out_bf16[v] = bf16(gain * the sum of credit_top over token v's positions, in order,
    positions[starts[v]:starts[v + 1]] of the lexical plan)."""
    _wte_csr_to_bf16_kernel[(4096,)](credit_top, gain_ptr, positions, starts, out_bf16, num_warps=4)


@triton.jit
def _id_ve_gate_finish(Part, Outs, SK: tl.constexpr, SKIP3: tl.constexpr = False):
    idx = tl.arange(0, 256)
    ch = idx // 8
    hd = idx % 8
    for slot in tl.static_range(4):
        if (not SKIP3) or (slot != 1):
            s = tl.zeros((256,), dtype=tl.float32)
            for sk in tl.static_range(SK):
                s += tl.load(Part + ((slot * 8 + hd) * SK + sk) * 32 + ch)
            tl.store(Outs[slot] + idx, s)


def value_gate_credits_into(zs, ves, vcredits, n1s, outs, skip3: bool = False):
    n_tok = zs[0].shape[0]
    sk = 16
    assert len(zs) == 4 and n_tok % (sk * 128) == 0
    part = torch.empty((4 * 8 * sk * 32,), device=zs[0].device, dtype=torch.float32)
    attention_wire._ve_gate_splitk_reduce[(sk, 3 if skip3 else 4, 8)](
        tuple(zs), tuple(n1s), None, part, n_tok, sk, tuple(ves), tuple(vcredits), SKIP_SLOT1=skip3, num_warps=4)
    _id_ve_gate_finish[(1,)](part, tuple(outs), SK=sk, SKIP3=skip3, num_warps=4)


@functools.cache
def _head_scales(dev):
    return (torch.full((), 0.015625, device=dev, dtype=torch.float32),
            torch.zeros((), device=dev, dtype=torch.float32))


def staged_head_product_t(hidden, response, out_t):
    """Identity lm_head^T gradient (4096, 512) written directly in bf16 into the wire via cuBLAS."""
    alpha, zero = _head_scales(hidden.device)
    n, d = hidden.shape
    v = response.shape[1]
    attention_wire._product(hidden, response, out_t, n, v, d, alpha, zero)

def recenter_gate_logits(cut_model, optimizer, input_units=256):
    return recenter_gate_logits_fast(cut_model, optimizer, input_units)





# =============================================================================
# 1. Fused resid_lambdas / x0_lambdas handoff composition (4.9us, 0.00e+00 exact)
# =============================================================================
@triton.jit
def _compose_lambdas_k(SrcR, Src0, DstR, Dst0):
    r0 = tl.load(SrcR + 0); r1 = tl.load(SrcR + 1); r2 = tl.load(SrcR + 2); r3 = tl.load(SrcR + 3)
    r4 = tl.load(SrcR + 4); r5 = tl.load(SrcR + 5); r6 = tl.load(SrcR + 6); r7 = tl.load(SrcR + 7)
    x0 = tl.load(Src0 + 0); x1 = tl.load(Src0 + 1); x2 = tl.load(Src0 + 2); x3 = tl.load(Src0 + 3)
    x4 = tl.load(Src0 + 4); x5 = tl.load(Src0 + 5); x6 = tl.load(Src0 + 6); x7 = tl.load(Src0 + 7)
    # layer = 1
    safe1 = tl.where(tl.abs(r1) > 0.03125, r1, 1.0)
    back1 = tl.where(tl.abs(r1) > 0.03125, 1.0, 0.0)
    dx1 = x1 * back1 / safe1
    old0 = r0 + x0
    ok1 = (old0 * (old0 + dx1)) > 0.00001
    dx1 = tl.where(ok1, dx1, 0.0)
    back1 = tl.where(ok1, back1, 0.0)
    x0 = x0 + dx1
    x2 = x2 + r2 * x1 * (1.0 - back1)
    x1 = 0.0
    # layer = 3
    safe3 = tl.where(tl.abs(r3) > 0.03125, r3, 1.0)
    back3 = tl.where(tl.abs(r3) > 0.03125, 1.0, 0.0)
    dx3 = x3 * back3 / safe3
    x2 = x2 + dx3
    x4 = x4 + r4 * x3 * (1.0 - back3)
    x3 = 0.0
    # layer = 5 (back = 0)
    x6 = x6 + r6 * x5
    x5 = 0.0
    # compose B2 and B3 into B4
    alpha = r4 * r3
    x4 = x4 + alpha * x2
    r4 = alpha * r2
    r2 = 1.0; r3 = 1.0
    x2 = 0.0; x3 = 0.0
    tl.store(DstR + 0, r0); tl.store(DstR + 1, r1); tl.store(DstR + 2, r2); tl.store(DstR + 3, r3)
    tl.store(DstR + 4, r4); tl.store(DstR + 5, r5); tl.store(DstR + 6, r6); tl.store(DstR + 7, r7)
    tl.store(Dst0 + 0, x0); tl.store(Dst0 + 1, x1); tl.store(Dst0 + 2, x2); tl.store(Dst0 + 3, x3)
    tl.store(Dst0 + 4, x4); tl.store(Dst0 + 5, x5); tl.store(Dst0 + 6, x6); tl.store(Dst0 + 7, x7)


def compose_lambdas_fast(src_r, src_0, dst_r, dst_0):
    _compose_lambdas_k[(1,)](src_r, src_0, dst_r, dst_0, num_warps=1)


# =============================================================================
# 2. Fused VE[1,5,7] value_dc_axis + reflect_head_basis * VO_GAUGE (41us vs 254us)
# =============================================================================
@triton.jit
def _ve_dc_part_k(V0, V1, V2, PartSum, SRC_STRIDE: tl.constexpr):
    bid = tl.program_id(0).to(tl.int64)
    ti = tl.program_id(1)
    ptr = V0 if ti == 0 else (V1 if ti == 1 else V2)
    col = tl.arange(0, 512).to(tl.int64)
    acc = tl.zeros((512,), dtype=tl.float32)
    for dr in range(0, 128, 4):
        rows = bid * 128 + dr + tl.arange(0, 4).to(tl.int64)
        v = tl.load(ptr + rows[:, None] * SRC_STRIDE + col[None, :]).to(tl.float32)
        acc += tl.sum(v, axis=0)
    tl.store(PartSum + (ti * 32 + bid) * 512 + col, acc)


@triton.jit
def _ve_dc_axis_k(PartSum, AxisOut):
    ti = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, 512).to(tl.int64)
    acc = tl.zeros((512,), dtype=tl.float32)
    for b in tl.static_range(32):
        acc += tl.load(PartSum + (ti * 32 + b) * 512 + col)
    a8 = tl.reshape(acc * (1.0 / 4096.0), (8, 64))
    nrm = tl.maximum(tl.sqrt(tl.sum(a8 * a8, axis=1)), 1.0e-12)
    ax = tl.reshape(a8 / nrm[:, None], (512,))
    tl.store(AxisOut + ti * 512 + col, ax)


@triton.jit
def _ve_reflect_scale_k(S0, S1, S2, D0, D1, D2, Axis, SRC_STRIDE: tl.constexpr, VO_GAUGE: tl.constexpr):
    bid = tl.program_id(0).to(tl.int64)
    ti = tl.program_id(1)
    src = S0 if ti == 0 else (S1 if ti == 1 else S2)
    dst = D0 if ti == 0 else (D1 if ti == 1 else D2)
    col = tl.arange(0, 512).to(tl.int64)
    ax = tl.reshape(tl.load(Axis + ti * 512 + col), (8, 64))
    for dr in tl.static_range(32):
        row = bid * 32 + dr
        x = tl.reshape(tl.load(src + row * SRC_STRIDE + col).to(tl.float32), (8, 64))
        dot = tl.sum(x * ax, axis=1)[:, None]
        y = (x - 2.0 * dot * ax) * VO_GAUGE
        tl.store(dst + row * 512 + col, tl.reshape(y, (512,)))


def ve157_reflect_scale_fast(v1, v5, v7, d1, d5, d7, vo_gauge: float):
    assert v1.stride(0) == v5.stride(0) == v7.stride(0) and v1.stride(1) == 1
    assert d1.is_contiguous() and d5.is_contiguous() and d7.is_contiguous()
    src_stride = v1.stride(0)
    dev = v1.device
    part_s = torch.empty((3, 32, 512), device=dev, dtype=torch.float32)
    ax_out = torch.empty((3, 512), device=dev, dtype=torch.float32)
    _ve_dc_part_k[(32, 3)](v1, v5, v7, part_s, SRC_STRIDE=src_stride, num_warps=4)
    _ve_dc_axis_k[(3,)](part_s, ax_out, num_warps=4)
    _ve_reflect_scale_k[(128, 3)](v1, v5, v7, d1, d5, d7, ax_out, SRC_STRIDE=src_stride, VO_GAUGE=vo_gauge, num_warps=4)


# =============================================================================
# 3. Fused copy_handoff_plain (g_xfer_ch: 189us -> ~35us, bit-exact)
# =============================================================================
@triton.jit
def _copy_handoff_part_k(Table, PartMean):
    bid = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, 512).to(tl.int64)
    acc = tl.zeros((512,), dtype=tl.float32)
    for dr in range(0, 128, 4):
        rows = bid * 128 + dr + tl.arange(0, 4).to(tl.int64)
        v = tl.load(Table + rows[:, None] * 512 + col[None, :]).to(tl.float32)
        acc += tl.sum(v, axis=0)
    tl.store(PartMean + bid * 512 + col, acc)


@triton.jit
def _copy_handoff_mean_k(PartMean, MeanOut):
    col = tl.arange(0, 512).to(tl.int64)
    acc = tl.zeros((512,), dtype=tl.float32)
    for b in tl.static_range(32):
        acc += tl.load(PartMean + b * 512 + col)
    tl.store(MeanOut + col, acc * (1.0 / 4096.0))


@triton.jit
def _copy_handoff_apply_k(Table, DirRaw, Mean, Out):
    bid = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, 512).to(tl.int64)
    cen = tl.reshape(tl.load(Mean + col), (8, 64))
    for dr in tl.static_range(16):
        row = bid * 16 + dr
        off = row * 512 + col
        d_raw = tl.reshape(tl.load(DirRaw + off).to(tl.float32), (8, 64))
        d_nrm = tl.maximum(tl.sqrt(tl.sum(d_raw * d_raw, axis=1)), 1.0e-12)[:, None]
        d = d_raw / d_nrm
        val = tl.reshape(tl.load(Table + off).to(tl.float32), (8, 64))
        res = val - cen
        length = tl.sqrt(tl.sum(res * res, axis=1))[:, None]
        unit = res / tl.maximum(length, 1.0e-12)
        before = tl.sum(unit * d, axis=1)[:, None]
        tang = d - before * unit
        m_raw = unit + 0.2 * tang
        m_nrm = tl.maximum(tl.sqrt(tl.sum(m_raw * m_raw, axis=1)), 1.0e-12)[:, None]
        out = cen + length * (m_raw / m_nrm)
        tl.store(Out + off, tl.reshape(out, (512,)))


def copy_handoff_fast(table, classifier, writer, out):
    dev = table.device
    cf = classifier.float()
    centered = (cf - cf.mean(0)).to(writer.dtype)
    dir_raw = torch.mm(centered, writer, out_dtype=torch.float32)
    part_m = torch.empty((32, 512), device=dev, dtype=torch.float32)
    mean_v = torch.empty((512,), device=dev, dtype=torch.float32)
    _copy_handoff_part_k[(32,)](table, part_m, num_warps=4)
    _copy_handoff_mean_k[(1,)](part_m, mean_v, num_warps=4)
    _copy_handoff_apply_k[(256,)](table, dir_raw, mean_v, out, num_warps=4)


# =============================================================================
# 4. Exact Batched-FP32 + 8-Rank-Sharded share_lexical_frame (g_xfer_lex)
# =============================================================================
def share_lexical_frame_fast(embedding, values, classifier, eye_d, diag_mask_r, rank, p2p, out_lm_head, confidence):
    """Bit-exact FP32 batched Schulz (torch.baddbmm) + 8-rank sharded Part 2 via 2nd half of p2p.sq_grad (16MB)."""
    r0 = rank * 512
    ef = embedding.float()
    u_e0 = F.normalize(ef, dim=1)
    u_e_mean = u_e0.mean(0)
    x_c = u_e0 - u_e_mean
    x = x_c.bfloat16()
    u_e = F.normalize(x_c, dim=1).bfloat16()
    u_v = F.normalize(values.float(), dim=1)
    u_v = F.normalize(u_v - u_v.mean(0), dim=1).bfloat16()
    aff = (torch.mm(u_e[r0:r0 + 512], u_e.T, out_dtype=torch.float32)
           + torch.mm(u_v[r0:r0 + 512], u_v.T, out_dtype=torch.float32)) * 0.5
    aff = aff - aff.mean(1, keepdim=True)
    beta = math.sqrt(math.log(4096)) * torch.rsqrt(aff.square().mean(1, keepdim=True).clamp_min(1.e-20))
    neighbors = torch.softmax((aff * beta).masked_fill(diag_mask_r, -torch.inf), dim=1).bfloat16()

    h = classifier
    center = h.mean(0)
    hc = h - center
    y = hc.bfloat16()
    source = F.normalize(hc, dim=1)
    source = (source - source.mean(0)).bfloat16()

    # Exact FP32 batched Schulz for both 512x512 inversions (zero eye+res allocs via baddbmm!)
    cov1 = torch.mm(x.T, x, out_dtype=torch.float32)
    cov2 = torch.mm(source.T, source, out_dtype=torch.float32)
    mats = torch.stack((cov1, cov2))
    eye2 = eye_d.unsqueeze(0)
    diag_m = mats.diagonal(dim1=1, dim2=2).mean(1, keepdim=True).unsqueeze(-1) * 0.125
    mats = mats + diag_m * eye2
    sc = mats.abs().sum(1).amax(1, keepdim=True).clamp_min(1.e-12).unsqueeze(-1)
    res = eye2 - mats / sc
    inv = eye2.expand_as(mats).contiguous()
    for it in range(12):
        inv = torch.baddbmm(inv, inv, res)
        if it < 11:
            res = torch.bmm(res, res)
    inv_s = inv / sc

    cross1 = torch.mm(x.T, y, out_dtype=torch.float32)
    proj1 = torch.mm(inv_s[0], cross1).bfloat16()
    fit = center + torch.mm(x, proj1, out_dtype=torch.float32)
    smooth_res = torch.mm(neighbors, (h - fit).bfloat16(), out_dtype=torch.float32)
    shrink_r = 1.0 / (1.0 + 1.0 * confidence[r0:r0 + 512].exp2())
    out_r = h[r0:r0 + 512].lerp(fit[r0:r0 + 512] + smooth_res, shrink_r).contiguous()
    id_p2p_gather._mm_bf16_k[(32,)](out_r, p2p.sqg_mc, rank * 65536, 65536, 32, 256, 1, num_warps=8)

    # Sharded Part 2: compute local 512 rows of embedding update, multicast into 2nd 8MB half of p2p.sq_grad!
    cross2 = torch.mm(source.T, x, out_dtype=torch.float32)
    proj2 = torch.mm(inv_s[1], cross2).bfloat16()
    shared_r = torch.mm(source[r0:r0 + 512], proj2, out_dtype=torch.float32)
    target_r = u_e_mean + shared_r
    aligned_r = F.normalize(u_e0[r0:r0 + 512].lerp(target_r, shrink_r), dim=1)
    emb_r = (ef[r0:r0 + 512].norm(dim=1, keepdim=True) * aligned_r).contiguous()
    id_p2p_gather._mm_bf16_k[(32,)](emb_r, p2p.sqg_mc, 8 * 65536 + rank * 65536, 65536, 32, 256, 1, num_warps=8)

    p2p.mm_pool.barrier(channel=2)
    out_lm_head.copy_(p2p.lm_share_f32)
    emb_share_f32 = p2p.slab[4096 * 512 * 2 : 4096 * 512 * 4].view(torch.float32).view(4096, 512)
    embedding.copy_(emb_share_f32)


# =============================================================================
# 5. Fused recenter_gate_logits (g_xfer_finish: 319us -> ~80us, bit-exact)
# =============================================================================
@triton.jit
def _rcg_stage1_k(Wte, LamR, Lam0, OutZ, OutNBZ, EPS: tl.constexpr):
    """Fused nb(wte) -> z = (r0+x0)*wt -> nb(z) across 4096 rows."""
    bid = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, 512).to(tl.int64)
    g0 = tl.load(LamR) + tl.load(Lam0)
    for dr in tl.static_range(16):
        row = bid * 16 + dr
        off = row * 512 + col
        w = tl.load(Wte + off).to(tl.float32)
        wt = (w * tl.rsqrt(tl.sum(w * w, 0) * (1.0 / 512.0) + EPS)).to(tl.bfloat16).to(tl.float32)
        z = g0 * wt
        tl.store(OutZ + off, z)
        nbz = (z * tl.rsqrt(tl.sum(z * z, 0) * (1.0 / 512.0) + EPS)).to(tl.bfloat16)
        tl.store(OutNBZ + off, nbz)


@triton.jit
def _rcg_relu2_k(HIn, HOut, N_ELEM: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    offs = pid * 1024 + tl.arange(0, 1024).to(tl.int64)
    m = offs < N_ELEM
    x = tl.maximum(tl.load(HIn + offs, mask=m, other=0.0).to(tl.float32), 0.0)
    tl.store(HOut + offs, (x * x).to(tl.bfloat16), mask=m)


@triton.jit
def _rcg_stage2_k(Z, Delta, Wte, LamR1, Lam01, OutX1, EPS: tl.constexpr):
    """Fused zz = z + delta; x1 = nb(r1*zz + x01*wt) across 4096 rows."""
    bid = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, 512).to(tl.int64)
    r1 = tl.load(LamR1)
    x01 = tl.load(Lam01)
    for dr in tl.static_range(16):
        row = bid * 16 + dr
        off = row * 512 + col
        w = tl.load(Wte + off).to(tl.float32)
        wt = (w * tl.rsqrt(tl.sum(w * w, 0) * (1.0 / 512.0) + EPS)).to(tl.bfloat16).to(tl.float32)
        zz = tl.load(Z + off) + tl.load(Delta + off)
        val = r1 * zz + x01 * wt
        x1 = (val * tl.rsqrt(tl.sum(val * val, 0) * (1.0 / 512.0) + EPS)).to(tl.bfloat16)
        tl.store(OutX1 + off, x1)


@triton.jit
def _rcg_apply_ve_k(Ta, OldG, NewG, Corr, OutNu):
    """Fused nu = ta * (sig(old)/sig(new)) + corr * (0.5 / sig(new)) across 4096 rows."""
    bid = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, 512).to(tl.int64)
    h8 = tl.arange(0, 8).to(tl.int64)
    for dr in tl.static_range(16):
        row = bid * 16 + dr
        og = tl.load(OldG + row * 8 + h8)
        ng = tl.load(NewG + row * 8 + h8)
        sig_o = 1.0 / (1.0 + tl.exp(-og))
        sig_n = tl.maximum(1.0 / (1.0 + tl.exp(-ng)), 1.0e-6)
        ratio = (sig_o / sig_n)[:, None]
        inv_g = (0.5 / sig_n)[:, None]
        off = row * 512 + col
        ta = tl.reshape(tl.load(Ta + off).to(tl.float32), (8, 64))
        co = tl.reshape(tl.load(Corr + off).to(tl.float32), (8, 64))
        nu = ta * ratio + co * inv_g
        tl.store(OutNu + off, tl.reshape(nu, (512,)))


def recenter_gate_logits_fast(cut_model, optimizer, input_units=256):
    dev = cut_model.transformer.wte.weight.device
    eps = float(torch.finfo(torch.float32).eps)
    wte = cut_model.transformer.wte.weight
    z = torch.empty((4096, 512), device=dev, dtype=torch.float32)
    nbz = torch.empty((4096, 512), device=dev, dtype=torch.bfloat16)
    _rcg_stage1_k[(256,)](wte, cut_model.resid_lambdas, cut_model.x0_lambdas, z, nbz, EPS=eps, num_warps=4)

    mb = optimizer.optimizers[0].mlp_publication.weights
    h_raw = torch.mm(nbz, mb['transformer.h.0.mlp.c_fc'][:input_units].T, out_dtype=torch.float32)
    h = torch.empty((4096, input_units), device=dev, dtype=torch.bfloat16)
    n_h = 4096 * input_units
    _rcg_relu2_k[((n_h + 1023) // 1024,)](h_raw, h, N_ELEM=n_h, num_warps=4)
    delta = torch.mm(h, mb['transformer.h.0.mlp.c_proj'][:, :input_units].T, out_dtype=torch.float32)
    x1 = torch.empty((4096, 512), device=dev, dtype=torch.bfloat16)
    _rcg_stage2_k[(256,)](z, delta, wte, cut_model.resid_lambdas[1:], cut_model.x0_lambdas[1:], x1, EPS=eps, num_warps=4)

    x = x1[:, :32].contiguous()
    g = cut_model.transformer.h[1].attn.ve_gate.weight
    ta = cut_model.value_embeds['1'].weight
    old = torch.mm(x, g.bfloat16().T, out_dtype=torch.float32)
    xm = x.float().mean(0)
    bias = xm / xm.square().sum().clamp_min(1.e-8)
    av = old.mean(0)
    ng = g.float() * 0.5 + torch.outer(1.6 - 0.5 * av, bias)
    new = torch.mm(x, ng.bfloat16().T, out_dtype=torch.float32)

    writers = mb['transformer.h.0.mlp.c_proj'][:, :input_units].float().reshape(256, 2, -1)
    gram = writers @ writers.mT
    trace = gram.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(1.e-12)
    projector = gram / trace[:, None, None]
    published = optimizer.optimizers[0].attn_recv_bf16[1, 2]
    v = published.float().view(8, 64, 512)
    paired = v.view(512, 256, 2).transpose(0, 1)
    projected = (paired @ projector).transpose(0, 1).reshape_as(v)
    raw = v - projected
    length2 = v.square().sum((1, 2), keepdim=True)
    rotated = raw * (length2 / raw.square().sum((1, 2), keepdim=True).clamp_min(1.e-12)).sqrt()

    corr = torch.mm(x1, (v - rotated).view(512, 512).bfloat16().T, out_dtype=torch.float32)
    nu = torch.empty((4096, 512), device=dev, dtype=torch.float32)
    _rcg_apply_ve_k[(256,)](ta, old, new, corr, nu, num_warps=4)
    cut_model.transformer.h[1].attn.c_v.weight.copy_(rotated.view(512, 512))
    published.copy_(rotated.view(512, 512))
    return ng, nu


# =============================================================================
# 6. Fused publish_mlp_weights_full stats (cut_symm.py)
# =============================================================================
@triton.jit
def _mlp_pub_fc_stats_k(FcBF, RrOut, PartMax, WRITE_RR: tl.constexpr):
    """Grid (64,): each CTA handles 32 rows of fc_bf (2048, 512) -> rr[row] + amax partial."""
    bid = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, 512).to(tl.int64)
    mx = tl.full((), 1.0e-12, dtype=tl.float32)
    for dr in range(0, 32, 4):
        rows = bid * 32 + dr + tl.arange(0, 4).to(tl.int64)
        v = tl.load(FcBF + rows[:, None] * 512 + col[None, :]).to(tl.float32)
        mx = tl.maximum(mx, tl.max(tl.abs(v)))
        if WRITE_RR:
            rr = tl.maximum(tl.sum(v * v, axis=1), 1.0e-20)
            tl.store(RrOut + rows, rr)
    tl.store(PartMax + bid, mx)


@triton.jit
def _mlp_pub_cp_stats_k(CpBF, WcpOut, PartMax, N_MAX_COLS: tl.constexpr, WRITE_WCP: tl.constexpr):
    """Grid (32,): each CTA handles 64 cols of cp_bf (512, 2048) -> wcp[col] + amax partial."""
    bid = tl.program_id(0).to(tl.int64)
    cols = bid * 64 + tl.arange(0, 64).to(tl.int64)
    acc = tl.zeros((64,), dtype=tl.float32)
    mx = tl.full((), 1.0e-12, dtype=tl.float32)
    in_am = bid * 64 < N_MAX_COLS
    for r0 in range(0, 512, 8):
        rows = r0 + tl.arange(0, 8).to(tl.int64)
        v = tl.load(CpBF + rows[:, None] * 2048 + cols[None, :]).to(tl.float32)
        if in_am:
            mx = tl.maximum(mx, tl.max(tl.abs(v)))
        if WRITE_WCP:
            acc += tl.sum(v * v, axis=0)
    if WRITE_WCP:
        tl.store(WcpOut + cols, acc)
    tl.store(PartMax + bid, mx)


@triton.jit
def _mlp_pub_fin_amax_k(PartCp, PartFc, AmaxV4):
    c = tl.max(tl.load(PartCp + tl.arange(0, 32)))
    f = tl.max(tl.load(PartFc + tl.arange(0, 64)))
    tl.store(AmaxV4 + 0, c.to(tl.int32, bitcast=True))
    tl.store(AmaxV4 + 1, f.to(tl.int32, bitcast=True))


def compute_mlp_pub_stats_fast(fc_bf, cp_bf, rank, amax_v4, rr_out, wcp_out):
    dev = fc_bf.device
    pfc = torch.empty((64,), device=dev, dtype=torch.float32)
    pcp = torch.empty((32,), device=dev, dtype=torch.float32)
    _mlp_pub_fc_stats_k[(64,)](fc_bf, rr_out if rr_out is not None else pfc, pfc, WRITE_RR=(rr_out is not None), num_warps=4)
    _mlp_pub_cp_stats_k[(32,)](cp_bf, wcp_out if wcp_out is not None else pcp, pcp, N_MAX_COLS=(1024 if rank == 0 else 2048), WRITE_WCP=(wcp_out is not None), num_warps=4)
    _mlp_pub_fin_amax_k[(1,)](pcp, pfc, amax_v4, num_warps=1)





@triton.jit
def _qtrans_id_n2_live_k(
    N2Stack, Dst,
    K: tl.constexpr, BK: tl.constexpr, BD: tl.constexpr, SCALE: tl.constexpr,
    FIRST_OMITTED: tl.constexpr, OMIT_COUNT: tl.constexpr,
):
    pk = tl.program_id(0)
    pd = tl.program_id(1)
    pb = tl.program_id(2)
    layer = pb + (OMIT_COUNT * (pb >= FIRST_OMITTED).to(tl.int32) if OMIT_COUNT else 0)
    ks = pk * BK + tl.arange(0, BK)
    ds = pd * BD + tl.arange(0, BD)
    src_off = (layer.to(tl.int64) * K + ks[:, None].to(tl.int64)) * 512 + ds[None, :].to(tl.int64)
    v = tl.load(N2Stack + src_off, eviction_policy="evict_first").to(tl.float32) * SCALE
    v = tl.clamp(v, -448.0, 448.0).to(tl.float8e4nv)
    dst_off = (pb.to(tl.int64) * 512 + ds[:, None].to(tl.int64)) * K + ks[None, :].to(tl.int64)
    tl.store(Dst + dst_off, tl.trans(v))


def prepare_id_n2_e4m3_t(n2_stack: torch.Tensor, retired=(), n2_scale: float = 32.0) -> torch.Tensor:
    layers, k, _ = n2_stack.shape
    l_live = layers - len(retired)
    first_omitted = retired[0] if retired else 0
    dst = torch.empty((l_live, 512, k), device=n2_stack.device, dtype=torch.float8_e4m3fn)
    _qtrans_id_n2_live_k[(k // 64, 512 // 64, l_live)](
        n2_stack, dst, K=k, BK=64, BD=64, SCALE=n2_scale,
        FIRST_OMITTED=first_omitted, OMIT_COUNT=len(retired), num_warps=4)
    return dst


@gluon.jit
def _id_mlp_e5m2_t_k(
    a_desc, wt_desc, u_desc, out_t_desc, SA_ROW, S8, SW,
    M: gl.constexpr, N: gl.constexpr, K: gl.constexpr,
    BM: gl.constexpr, BN: gl.constexpr, BK: gl.constexpr, GROUP: gl.constexpr,
    FIRST_OMITTED: gl.constexpr, OMIT_COUNT: gl.constexpr, NW: gl.constexpr,
    FC_SCALE: gl.constexpr, MULTI_ROOT: gl.constexpr = False,
):
    pid = gl.program_id(0)
    out_slot = gl.program_id(1)
    layer = out_slot
    if OMIT_COUNT:
        layer += OMIT_COUNT * (layer >= FIRST_OMITTED).to(gl.int32)
    NM: gl.constexpr = M // BM
    NN: gl.constexpr = N // BN
    grp = pid // (GROUP * NN)
    first = grp * GROUP
    gsz = gl.minimum(NM - first, GROUP)
    pm = first + (pid % (GROUP * NN)) % gsz
    pn = (pid % (GROUP * NN)) // gsz
    m0 = pm * BM
    n0 = pn * BN
    a_row0 = (gl.maximum(layer - 3, 0) * M + m0) if MULTI_ROOT else m0
    w_row0 = layer * N + n0

    asm = gl.allocate_shared_memory(gl.float8e4nv, [2, BM, BK], a_desc.layout)
    wsm = gl.allocate_shared_memory(gl.float8e4nv, [2, BN, BK], wt_desc.layout)
    bar = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    NBYTES: gl.constexpr = BM * BK + BN * BK
    for si in gl.static_range(2):
        mbarrier.init(bar.index(si), count=1)
        mbarrier.expect(bar.index(si), NBYTES)
        tma.async_copy_global_to_shared(a_desc, [a_row0, si * BK], bar.index(si), asm.index(si))
        tma.async_copy_global_to_shared(wt_desc, [w_row0, si * BK], bar.index(si), wsm.index(si))

    mma_l: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 32])
    acc = gl.zeros([BM, BN], gl.float32, mma_l)
    mbarrier.wait(bar.index(0), 0)
    acc = warpgroup_mma(asm.index(0), wsm.index(0).permute((1, 0)), acc, use_acc=False, is_async=True)
    mbarrier.wait(bar.index(1), 0)
    acc = warpgroup_mma(asm.index(1), wsm.index(1).permute((1, 0)), acc, is_async=True)
    acc = warpgroup_mma_wait(1, deps=[acc])
    gl.thread_barrier()
    mbarrier.expect(bar.index(0), NBYTES)
    tma.async_copy_global_to_shared(a_desc, [a_row0, 2 * BK], bar.index(0), asm.index(0))
    tma.async_copy_global_to_shared(wt_desc, [w_row0, 2 * BK], bar.index(0), wsm.index(0))
    mbarrier.wait(bar.index(0), 1)
    acc = warpgroup_mma(asm.index(0), wsm.index(0).permute((1, 0)), acc, is_async=True)
    acc = warpgroup_mma_wait(1, deps=[acc])
    gl.thread_barrier()
    mbarrier.expect(bar.index(1), NBYTES)
    tma.async_copy_global_to_shared(a_desc, [a_row0, 3 * BK], bar.index(1), asm.index(1))
    tma.async_copy_global_to_shared(wt_desc, [w_row0, 3 * BK], bar.index(1), wsm.index(1))
    mbarrier.wait(bar.index(1), 1)
    acc = warpgroup_mma(asm.index(1), wsm.index(1).permute((1, 0)), acc, is_async=True)
    acc = warpgroup_mma_wait(1, deps=[acc])
    gl.thread_barrier()

    N_U_REP: gl.constexpr = (2 * BK) // BM
    ep_u = asm._reinterpret(gl.float8e4nv, [N_U_REP, BM, BN], u_desc.layout).index(0)
    mbarrier.expect(bar.index(0), BM * BN)
    tma.async_copy_global_to_shared(u_desc, [layer * M + m0, n0], bar.index(0), ep_u)

    rm = m0 + gl.arange(0, BM, gl.SliceLayout(1, mma_l))
    if MULTI_ROOT:
        scale_row = gl.load(SA_ROW + layer.to(gl.int64) * M + rm.to(gl.int64), eviction_policy="evict_first") * (gl.load(SW + layer) * (2.0 * FC_SCALE))
    else:
        scale_row = gl.load(SA_ROW + rm) * (gl.load(S8 + layer) * (gl.load(SW + layer) * (2.0 * FC_SCALE)))

    acc = warpgroup_mma_wait(0, deps=[acc])
    mbarrier.wait(bar.index(0), 0)
    for si in gl.static_range(2):
        mbarrier.invalidate(bar.index(si))
    u = ep_u.load(mma_l).to(gl.float32)
    up = gl.maximum(u + 0.25, 0.0)
    down = gl.maximum(u - 0.25, 0.0)
    out_f8 = ((acc * scale_row[:, None]) * ((up - down) * (up + down))).to(gl.float8e5)

    gl.thread_barrier()
    ep_ot = wsm._reinterpret(gl.float8e5, [N_U_REP, BN, BM], out_t_desc.layout).index(0)
    ep_ot.store(out_f8.permute((1, 0)))
    fence_async_shared()
    gl.thread_barrier()
    tma.async_copy_shared_to_global(out_t_desc, [out_slot * N + n0, m0], ep_ot)
    tma.store_wait(0)


@gluon.jit
def _id_reader_mlp_fp8_k(
    a_desc, b_desc, WideGrad,
    M: gl.constexpr, N: gl.constexpr, K: gl.constexpr,
    BM: gl.constexpr, BN: gl.constexpr, BK: gl.constexpr,
    STAGES: gl.constexpr, NW: gl.constexpr, INV_SCALE: gl.constexpr,
    FIRST_OMITTED: gl.constexpr, OMIT_COUNT: gl.constexpr,
):
    """Native (512, 2048) Hopper FP8 (E4M3 x E5M2) TMA WGMMA writing directly to WideGrad[layer, 0]."""
    pid_mn = gl.program_id(0)
    pid_b = gl.program_id(1)
    layer = pid_b + (OMIT_COUNT * (pid_b >= FIRST_OMITTED).to(gl.int32) if OMIT_COUNT else 0)
    NN: gl.constexpr = N // BN
    pm = pid_mn // NN
    pn = pid_mn % NN
    m0 = pm * BM
    n0 = pn * BN
    a_row0 = pid_b * M + m0
    b_row0 = pid_b * N + n0
    N_ITERS: gl.constexpr = K // BK

    asm = gl.allocate_shared_memory(gl.float8e4nv, [STAGES, BM, BK], a_desc.layout)
    bsm = gl.allocate_shared_memory(gl.float8e5, [STAGES, BN, BK], b_desc.layout)
    bar = gl.allocate_shared_memory(gl.int64, [STAGES, 1], mbarrier.MBarrierLayout())
    NBYTES: gl.constexpr = BM * BK + BN * BK
    for si in gl.static_range(STAGES):
        mbarrier.init(bar.index(si), count=1)
        mbarrier.expect(bar.index(si), NBYTES)
        tma.async_copy_global_to_shared(a_desc, [a_row0, si * BK], bar.index(si), asm.index(si))
        tma.async_copy_global_to_shared(b_desc, [b_row0, si * BK], bar.index(si), bsm.index(si))

    mma_l: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 32])
    acc = gl.zeros([BM, BN], gl.float32, mma_l)
    mbarrier.wait(bar.index(0), 0)
    acc = warpgroup_mma(asm.index(0), bsm.index(0).permute((1, 0)), acc, use_acc=False, is_async=True)
    for si in gl.static_range(1, STAGES):
        mbarrier.wait(bar.index(si), 0)
        acc = warpgroup_mma(asm.index(si), bsm.index(si).permute((1, 0)), acc, is_async=True)
        acc = warpgroup_mma_wait(1, deps=[acc])
        gl.thread_barrier()
        mbarrier.expect(bar.index(si - 1), NBYTES)
        tma.async_copy_global_to_shared(a_desc, [a_row0, (si - 1 + STAGES) * BK], bar.index(si - 1), asm.index(si - 1))
        tma.async_copy_global_to_shared(b_desc, [b_row0, (si - 1 + STAGES) * BK], bar.index(si - 1), bsm.index(si - 1))
    FULL_END: gl.constexpr = (N_ITERS // STAGES) * STAGES
    phase = 1
    for outer in range(STAGES, FULL_END, STAGES):
        for si in gl.static_range(STAGES):
            it = outer + si
            mbarrier.wait(bar.index(si), phase)
            acc = warpgroup_mma(asm.index(si), bsm.index(si).permute((1, 0)), acc, is_async=True)
            acc = warpgroup_mma_wait(1, deps=[acc])
            k_next = it - 1 + STAGES
            if k_next < N_ITERS:
                gl.thread_barrier()
                mbarrier.expect(bar.index((si - 1) % STAGES), NBYTES)
                tma.async_copy_global_to_shared(a_desc, [a_row0, k_next * BK], bar.index((si - 1) % STAGES), asm.index((si - 1) % STAGES))
                tma.async_copy_global_to_shared(b_desc, [b_row0, k_next * BK], bar.index((si - 1) % STAGES), bsm.index((si - 1) % STAGES))
        phase = phase ^ 1
    REM: gl.constexpr = N_ITERS - FULL_END
    for si in gl.static_range(REM):
        mbarrier.wait(bar.index(si), phase)
        acc = warpgroup_mma(asm.index(si), bsm.index(si).permute((1, 0)), acc, is_async=True)
        acc = warpgroup_mma_wait(1, deps=[acc])
    acc = warpgroup_mma_wait(0, deps=[acc])
    for si in gl.static_range(STAGES):
        mbarrier.invalidate(bar.index(si))
    st_lay: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [NW, 1], [1, 0])
    gl.thread_barrier()
    ep_l: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BM, BN], gl.bfloat16)
    if BN == 256:
        ep_sm = bsm._reinterpret(gl.bfloat16, [(STAGES * BK) // (2 * BM), BM, BN], ep_l).index(0)
    else:
        ep_sm = asm._reinterpret(gl.bfloat16, [(STAGES * BK) // (2 * BN), BM, BN], ep_l).index(0)
    ep_sm.store((acc * INV_SCALE).to(gl.bfloat16))
    gl.thread_barrier()
    out_v = ep_sm.load(st_lay)
    rm = m0 + gl.arange(0, BM, gl.SliceLayout(1, st_lay))
    rn = n0 + gl.arange(0, BN, gl.SliceLayout(0, st_lay))
    gl.store(WideGrad + layer.to(gl.int64) * (2 * 512 * 2048) + rm[:, None].to(gl.int64) * 2048 + rn[None, :].to(gl.int64), out_v)


def id_hidden_and_reader_fp8(
    u_stack: torch.Tensor, a_e4: torch.Tensor, a_scales: torch.Tensor, s8: torch.Tensor,
    wt_f8: torch.Tensor, s_w: torch.Tensor, n2_f8_t: torch.Tensor, wide_grad: torch.Tensor,
    retired=(), fc_scale: float = 256.0, n2_scale: float = 32.0,
):
    layers, m, n = u_stack.shape
    l_live = layers - len(retired)
    first_omitted = retired[0] if retired else 0
    multi_root = (a_e4.ndim == 3)
    bm, bn, bk = 128, 128, 128
    fc_e5_t = torch.empty((l_live, n, m), device=u_stack.device, dtype=torch.float8_e5m2)
    ad = TensorDescriptor.from_tensor(a_e4.view(-1, 512), [bm, bk], gl.NVMMASharedLayout.get_default_for([bm, bk], gl.float8e4nv))
    wd = TensorDescriptor.from_tensor(wt_f8.view(-1, 512), [bn, bk], gl.NVMMASharedLayout.get_default_for([bn, bk], gl.float8e4nv))
    ud = TensorDescriptor.from_tensor(u_stack.view(-1, n), [bm, bn], gl.NVMMASharedLayout.get_default_for([bm, bn], gl.float8e4nv))
    od = TensorDescriptor.from_tensor(fc_e5_t.view(-1, m), [bn, bm], gl.NVMMASharedLayout.get_default_for([bn, bm], gl.float8e5))
    _id_mlp_e5m2_t_k[((m // bm) * (n // bn), l_live)](
        ad, wd, ud, od, a_scales, s8, s_w, m, n, 512, bm, bn, bk, 8,
        FIRST_OMITTED=first_omitted, OMIT_COUNT=len(retired), NW=4,
        FC_SCALE=fc_scale, MULTI_ROOT=multi_root, num_warps=4, maxnreg=160)

    stages = 4
    bn_r, nw_r = (256, 8) if l_live == 8 else (128, 4)
    n2d = TensorDescriptor.from_tensor(n2_f8_t.view(-1, m), [128, 128], gl.NVMMASharedLayout.get_default_for([128, 128], gl.float8e4nv))
    fcd = TensorDescriptor.from_tensor(fc_e5_t.view(-1, m), [bn_r, 128], gl.NVMMASharedLayout.get_default_for([bn_r, 128], gl.float8e5))
    _id_reader_mlp_fp8_k[((512 // 128) * (n // bn_r), l_live)](
        n2d, fcd, wide_grad, 512, n, m, 128, bn_r, 128, stages, nw_r,
        1.0 / (fc_scale * n2_scale), FIRST_OMITTED=first_omitted, OMIT_COUNT=len(retired), num_warps=nw_r)
