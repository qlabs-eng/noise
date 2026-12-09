"""Hidden ReLU-squared credits from one finite response per live hidden unit and token in both phases.

Uses 4-CTA/SM BM=64 BN=128 BK=128 STAGES=2 Hopper Gluon FP8 WGMMA with SMEM-reused TMA U-load and TMA Out-store
(48 KB SMEM, 91 regs, fused Gluon WGMMA), supporting both FP8 E4M3 and BF16 hidden pre-activation buffers."""
import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import (
    fence_async_shared, mbarrier, tma, warpgroup_mma, warpgroup_mma_wait)
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor


INPUT_UNITS = 1024


@gluon.jit
def _hidden_credits_fp8_64x128_reuse(
    a_desc, wt_desc, u_desc, out_desc, raw_desc, SA_ROW, S8, SW,
    M: gl.constexpr, N: gl.constexpr, K: gl.constexpr,
    BM: gl.constexpr, BN: gl.constexpr, BK: gl.constexpr,
    GROUP: gl.constexpr, IS_CUT: gl.constexpr, FIRST_OMITTED: gl.constexpr, OMIT_COUNT: gl.constexpr,
    FIRST_LAYER: gl.constexpr, num_warps: gl.constexpr, SPLIT_TOP: gl.constexpr = False,
    MULTI_ROOT: gl.constexpr = False, U_FP8: gl.constexpr = False, HAS_RAW: gl.constexpr = False,
):
    pid, layer = gl.program_id(0), gl.program_id(1) + FIRST_LAYER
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
    if IS_CUT:
        if SPLIT_TOP:
            a_row0 = gl.maximum(layer - 3, 0) * M + m0
        else:
            a_row0 = gl.minimum(gl.maximum(layer - 3, 0), 3) * M + m0
    elif MULTI_ROOT:
        a_row0 = gl.maximum(layer - 3, 0) * M + m0
    else:
        a_row0 = m0
    w_row0 = layer * N + n0
    gl.static_assert(K // BK == 4)

    asm = gl.allocate_shared_memory(gl.float8e4nv, [2, BM, BK], a_desc.layout)
    wsm = gl.allocate_shared_memory(gl.float8e4nv, [2, BN, BK], wt_desc.layout)
    bar = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    NBYTES: gl.constexpr = BM * BK + BN * BK
    for s in gl.static_range(2):
        mbarrier.init(bar.index(s), count=1)
        mbarrier.expect(bar.index(s), NBYTES)
        tma.async_copy_global_to_shared(a_desc, [a_row0, s * BK], bar.index(s), asm.index(s))
        tma.async_copy_global_to_shared(wt_desc, [w_row0, s * BK], bar.index(s), wsm.index(s))

    mma_l: gl.constexpr = gl.NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=[num_warps, 1], instr_shape=[16, BN, 32])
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
    if U_FP8:
        ep_u = wsm._reinterpret(gl.float8e4nv, [4, BM, BN], u_desc.layout).index(0)
        UBYTES: gl.constexpr = BM * BN
    else:
        ep_u = wsm._reinterpret(gl.bfloat16, [2, BM, BN], u_desc.layout).index(0)
        UBYTES: gl.constexpr = BM * BN * 2
    mbarrier.expect(bar.index(0), UBYTES)
    tma.async_copy_global_to_shared(u_desc, [layer * M + m0, n0], bar.index(0), ep_u)

    rm = m0 + gl.arange(0, BM, gl.SliceLayout(1, mma_l))
    if IS_CUT:
        if SPLIT_TOP:
            sc_idx = layer
        else:
            sc_idx = gl.where(layer < 4, layer, gl.minimum(layer + 1, 7))
        sc_off = sc_idx.to(gl.int64) * M + rm.to(gl.int64)
        gain = gl.where((layer >= 4) & (layer < 7),
                        gl.load(S8 + gl.minimum(layer + 1, 7)),
                        gl.full((), 1.0, gl.float32))
        scale_row = gl.load(SA_ROW + sc_off, eviction_policy='evict_first') * (gain * gl.load(SW + layer))
    elif MULTI_ROOT:
        sc_off = layer.to(gl.int64) * M + rm.to(gl.int64)
        scale_row = gl.load(SA_ROW + sc_off, eviction_policy='evict_first') * gl.load(SW + layer)
    else:
        scale_row = gl.load(SA_ROW + rm) * (gl.load(S8 + layer) * gl.load(SW + layer))

    acc = warpgroup_mma_wait(0, deps=[acc])
    mbarrier.wait(bar.index(0), 0)
    for s in gl.static_range(2):
        mbarrier.invalidate(bar.index(s))
    u = ep_u.load(mma_l).to(gl.float32)
    up = gl.maximum(u + 0.25, 0.0)
    down = gl.maximum(u - 0.25, 0.0)
    response = (up - down) * (up + down) * 2.0
    raw_val = acc * scale_row[:, None]
    out_bf = (raw_val * response).to(gl.bfloat16)

    gl.thread_barrier()
    ep_o = wsm._reinterpret(gl.bfloat16, [2, BM, BN], out_desc.layout).index(0)
    ep_o.store(out_bf)
    if HAS_RAW:
        ep_r = wsm._reinterpret(gl.bfloat16, [2, BM, BN], out_desc.layout).index(1)
        if layer == 1:
            ep_r.store(raw_val.to(gl.bfloat16))
    fence_async_shared()
    gl.thread_barrier()
    tma.async_copy_shared_to_global(out_desc, [layer * M + m0, n0], ep_o)
    if HAS_RAW:
        if layer == 1:
            tma.async_copy_shared_to_global(raw_desc, [m0, n0], ep_r)
    tma.store_wait(0)


@gluon.jit
def _hidden_credits_fp8_kernel(
    a_desc, wt_desc, SA_ROW, S8, SW, U, Out,
    M: gl.constexpr, N: gl.constexpr, K: gl.constexpr,
    BM: gl.constexpr, BN: gl.constexpr, BK: gl.constexpr,
    GROUP: gl.constexpr, IS_CUT: gl.constexpr, FIRST_OMITTED: gl.constexpr, OMIT_COUNT: gl.constexpr,
    FIRST_LAYER: gl.constexpr, num_warps: gl.constexpr, SPLIT_TOP: gl.constexpr = False,
    WordSlots=None, TokenAct=None, MULTI_ROOT: gl.constexpr = False,
):
    pid, layer = gl.program_id(0), gl.program_id(1) + FIRST_LAYER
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
    if IS_CUT:
        if SPLIT_TOP:
            a_row0 = gl.maximum(layer - 3, 0) * M + m0
        else:
            a_row0 = gl.minimum(gl.maximum(layer - 3, 0), 3) * M + m0
    elif MULTI_ROOT:
        a_row0 = gl.maximum(layer - 3, 0) * M + m0
    else:
        a_row0 = m0
    w_row0 = layer * N + n0
    gl.static_assert(K // BK == 4)

    asm = gl.allocate_shared_memory(gl.float8e4nv, [2, BM, BK], a_desc.layout)
    wsm = gl.allocate_shared_memory(gl.float8e4nv, [2, BN, BK], wt_desc.layout)
    bar = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    NBYTES: gl.constexpr = BM * BK + BN * BK
    for s in gl.static_range(2):
        mbarrier.init(bar.index(s), count=1)
        mbarrier.expect(bar.index(s), NBYTES)
        tma.async_copy_global_to_shared(a_desc, [a_row0, s * BK], bar.index(s), asm.index(s))
        tma.async_copy_global_to_shared(wt_desc, [w_row0, s * BK], bar.index(s), wsm.index(s))

    mma_l: gl.constexpr = gl.NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=[num_warps, 1], instr_shape=[16, BN, 32])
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
    acc = warpgroup_mma_wait(0, deps=[acc])
    for s in gl.static_range(2):
        mbarrier.invalidate(bar.index(s))

    ep_l: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [num_warps, 1], [1, 0])
    ep_sm_l: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BM, BN], gl.bfloat16)
    gl.thread_barrier()
    N_REP: gl.constexpr = (2 * BK) // (2 * BM)
    ep_sm = wsm._reinterpret(gl.bfloat16, [N_REP, BM, BN], ep_sm_l).index(0)
    ep_sm.store(acc.to(gl.bfloat16))
    gl.thread_barrier()
    read = ep_sm.load(ep_l).to(gl.float32)

    rm = m0 + gl.arange(0, BM, gl.SliceLayout(1, ep_l))
    rn = n0 + gl.arange(0, BN, gl.SliceLayout(0, ep_l))
    row_off = layer.to(gl.int64) * M + rm.to(gl.int64)
    off = row_off[:, None] * N + rn[None, :]
    if IS_CUT:
        if SPLIT_TOP:
            sc_idx = layer
        else:
            sc_idx = gl.where(layer < 4, layer, gl.minimum(layer + 1, 7))
        sc_off = sc_idx.to(gl.int64) * M + rm.to(gl.int64)
        gain = gl.where((layer >= 4) & (layer < 7),
                        gl.load(S8 + gl.minimum(layer + 1, 7)),
                        gl.full((), 1.0, gl.float32))
        scale_row = gl.load(SA_ROW + sc_off, eviction_policy='evict_first') * (gain * gl.load(SW + layer))
    elif MULTI_ROOT:
        sc_off = layer.to(gl.int64) * M + rm.to(gl.int64)
        scale_row = gl.load(SA_ROW + sc_off, eviction_policy='evict_first') * gl.load(SW + layer)
    else:
        scale_row = gl.load(SA_ROW + rm) * (gl.load(S8 + layer) * gl.load(SW + layer))
    if WordSlots is None:
        u = gl.load(U + off, eviction_policy='evict_first').to(gl.float32)
    else:
        word_slot = gl.load(WordSlots + rm).to(gl.int32)
        u = gl.load(U + word_slot[:, None] * N + rn[None, :]).to(gl.float32)
        active = gl.maximum(u, 0.)
        gl.store(TokenAct + off, (active * active).to(gl.bfloat16))
    up = gl.maximum(u + 0.25, 0.0)
    down = gl.maximum(u - 0.25, 0.0)
    response = (up - down) * (up + down) * 2.0
    gl.store(Out + off, ((read * scale_row[:, None]) * response).to(gl.bfloat16), eviction_policy='evict_first')


def hidden_credits(u_stack: torch.Tensor, a_e4: torch.Tensor, a_scales: torch.Tensor,
                   resid_lambdas: torch.Tensor, wt_f8: torch.Tensor, s_w: torch.Tensor,
                   is_cut: bool = True, retired=(2, 3), word_slots=None, token_activations=None, raw_1=None) -> torch.Tensor:
    layers, m, n = u_stack.shape
    k = a_e4.shape[-1]
    assert layers == 8 and k == 512 and n == 2048
    split_top = is_cut and (a_e4.shape[0] == 5)
    multi_root = (not is_cut) and (a_e4.ndim == 3)
    if is_cut:
        assert a_e4.shape == ((5 if split_top else 4), m, 512) and a_scales.shape == (8, m)
    elif multi_root:
        assert a_e4.shape == (5, m, 512) and a_scales.shape == (8, m)
    else:
        assert a_e4.shape == (m, 512) and a_scales.shape == (m,)
    assert (a_e4.is_contiguous() and a_scales.is_contiguous() and resid_lambdas.is_contiguous()
            and wt_f8.is_contiguous() and u_stack.is_contiguous())
    output = torch.empty((layers, m, n), device=a_e4.device, dtype=torch.bfloat16)
    u_fp8 = (u_stack.dtype == torch.float8_e4m3fn)
    bk = 128
    bn = 128
    if is_cut:
        bm0 = 128
        ad0 = TensorDescriptor.from_tensor(a_e4.view(-1, k), [bm0, bk],
                                           gl.NVMMASharedLayout.get_default_for([bm0, bk], gl.float8e4nv))
        wd0 = TensorDescriptor.from_tensor(wt_f8.view(-1, k), [bn, bk],
                                           gl.NVMMASharedLayout.get_default_for([bn, bk], gl.float8e4nv))
        _hidden_credits_fp8_kernel[((m // bm0) * (INPUT_UNITS // bn), 1)](
            ad0, wd0, a_scales, resid_lambdas, s_w, u_stack, output, m, INPUT_UNITS, k, bm0, bn, bk, 8,
            IS_CUT=True, FIRST_OMITTED=retired[0] if retired else 0, OMIT_COUNT=len(retired),
            FIRST_LAYER=0, num_warps=4, SPLIT_TOP=split_top,
            WordSlots=word_slots, TokenAct=token_activations, MULTI_ROOT=False)
        bm = 64
        ad = TensorDescriptor.from_tensor(a_e4.view(-1, k), [bm, bk],
                                          gl.NVMMASharedLayout.get_default_for([bm, bk], gl.float8e4nv))
        wd = TensorDescriptor.from_tensor(wt_f8.view(-1, k), [bn, bk],
                                          gl.NVMMASharedLayout.get_default_for([bn, bk], gl.float8e4nv))
        u_lay = gl.NVMMASharedLayout.get_default_for([bm, bn], gl.float8e4nv if u_fp8 else gl.bfloat16)
        ud = TensorDescriptor.from_tensor(u_stack.view(-1, n), [bm, bn], u_lay)
        od = TensorDescriptor.from_tensor(output.view(-1, n), [bm, bn],
                                          gl.NVMMASharedLayout.get_default_for([bm, bn], gl.bfloat16))
        rd = (TensorDescriptor.from_tensor(raw_1, [bm, bn], gl.NVMMASharedLayout.get_default_for([bm, bn], gl.bfloat16))
              if raw_1 is not None else od)
        _hidden_credits_fp8_64x128_reuse[((m // bm) * (n // bn), 5)](
            ad, wd, ud, od, rd, a_scales, resid_lambdas, s_w, m, n, k, bm, bn, bk, 16,
            IS_CUT=True, FIRST_OMITTED=retired[0] if retired else 0, OMIT_COUNT=len(retired),
            FIRST_LAYER=1, num_warps=4, maxnreg=112, SPLIT_TOP=split_top, MULTI_ROOT=False, U_FP8=u_fp8,
            HAS_RAW=(raw_1 is not None))
    else:
        bm = 64
        ad = TensorDescriptor.from_tensor(a_e4.view(-1, k), [bm, bk],
                                          gl.NVMMASharedLayout.get_default_for([bm, bk], gl.float8e4nv))
        wd = TensorDescriptor.from_tensor(wt_f8.view(-1, k), [bn, bk],
                                          gl.NVMMASharedLayout.get_default_for([bn, bk], gl.float8e4nv))
        u_lay = gl.NVMMASharedLayout.get_default_for([bm, bn], gl.float8e4nv if u_fp8 else gl.bfloat16)
        ud = TensorDescriptor.from_tensor(u_stack.view(-1, n), [bm, bn], u_lay)
        od = TensorDescriptor.from_tensor(output.view(-1, n), [bm, bn],
                                          gl.NVMMASharedLayout.get_default_for([bm, bn], gl.bfloat16))
        _hidden_credits_fp8_64x128_reuse[((m // bm) * (n // bn), layers - len(retired))](
            ad, wd, ud, od, od, a_scales, resid_lambdas, s_w, m, n, k, bm, bn, bk, 16,
            IS_CUT=False, FIRST_OMITTED=retired[0] if retired else 0, OMIT_COUNT=len(retired),
            FIRST_LAYER=0, num_warps=4, maxnreg=128, SPLIT_TOP=False, MULTI_ROOT=multi_root, U_FP8=u_fp8,
            HAS_RAW=False)
    return output


import triton
import triton.language as tl


@triton.jit
def _tc_rr_k(W, Out, BR: tl.constexpr):
    r = tl.program_id(0).to(tl.int64) * BR + tl.arange(0, BR).to(tl.int64)
    c = tl.arange(0, 512).to(tl.int64)
    w = tl.load(W + r[:, None] * 512 + c[None, :], eviction_policy='evict_first').to(tl.float32)
    tl.store(Out + r, tl.maximum(tl.sum(w * w, axis=1), 1.0e-20))


@triton.jit
def _tc2048_coeffs_k(IcU, Raw, RR, XX, CcOut, CxOut):
    """Block-1 MLP finite-step tangent carry (single symmetric perturbation through RMSNorm + ReLU^2)."""
    row = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, 2048)
    off = row * 2048 + col
    xx = tl.load(XX + row)
    eps: tl.constexpr = 1.1920928955078125e-7
    inv = tl.rsqrt(xx * (1.0 / 512.0) + eps)
    inv_inv = 1.0 / inv
    inv_xx = 1.0 / xx
    rr = tl.load(RR + col)
    u = tl.load(IcU + off, eviction_policy='evict_first').to(tl.float32)
    lc = tl.load(Raw + off, eviction_policy='evict_first').to(tl.float32)
    rx = u * inv_inv
    b = rx * inv_xx
    da = rr - b * rx
    inv_da = tl.inline_asm_elementwise("rcp.approx.ftz.f32 $0, $1;", "=f,f", [tl.maximum(da, 1.0e-18)], dtype=tl.float32, is_pure=True, pack=1)
    npm = tl.maximum(xx + (0.25 * inv_inv * inv_inv) * inv_da, 1.0e-20)
    ratio = tl.rsqrt(npm * (1.0 / 512.0) + eps) * inv_inv
    up = tl.maximum(u + 0.5, 0.0) * ratio
    um = tl.maximum(u - 0.5, 0.0) * ratio
    coeff = tl.where(da > 1.0e-14, (up * up - um * um) * lc * inv, 0.0)
    tl.store(CcOut + off, coeff.to(tl.bfloat16), eviction_policy='evict_last')
    tl.store(CxOut + row, -tl.sum(coeff * b, axis=0))


@triton.jit
def _arc_finish_apply_k(AvMM, CX, X, Ap1, Ap0, LamR, W1Out, M0Out, BR: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    r = pid * BR + tl.arange(0, BR).to(tl.int64)
    c = tl.arange(0, 512).to(tl.int64)
    off = r[:, None] * 512 + c[None, :]
    mm = tl.load(AvMM + off, eviction_policy='evict_first')
    cx = tl.load(CX + r)[:, None]
    x = tl.load(X + off, eviction_policy='evict_first').to(tl.float32)
    av = (mm + cx * x).to(tl.bfloat16).to(tl.float32)
    lam1 = tl.load(LamR + 1).to(tl.float32)
    ap1 = tl.load(Ap1 + off, eviction_policy='evict_first').to(tl.float32)
    ap0 = tl.load(Ap0 + off, eviction_policy='evict_first').to(tl.float32)
    tl.store(W1Out + off, (ap1 + av).to(tl.bfloat16), eviction_policy='evict_first')
    tl.store(M0Out + off, (ap0 + lam1 * av).to(tl.bfloat16), eviction_policy='evict_first')


def tc2048_rr(c_fc1: torch.Tensor) -> torch.Tensor:
    rr = torch.empty((2048,), device=c_fc1.device, dtype=torch.float32)
    _tc_rr_k[(2048 // 8,)](c_fc1, rr, BR=8, num_warps=4)
    return rr


def tc2048_compute(xx1: torch.Tensor, c_fc1: torch.Tensor, rr1: torch.Tensor,
                   ic_u: torch.Tensor, raw1: torch.Tensor):
    m = xx1.shape[0]
    dev = xx1.device
    cc = torch.empty((m, 2048), device=dev, dtype=torch.bfloat16)
    cx = torch.empty((m,), device=dev, dtype=torch.float32)
    _tc2048_coeffs_k[(m,)](ic_u, raw1, rr1, xx1, cc, cx, num_warps=4)
    av_mm = torch.mm(cc, c_fc1, out_dtype=torch.float32)
    return av_mm, cx


def arc_finish_apply_credits(av_mm: torch.Tensor, cx: torch.Tensor, x1: torch.Tensor,
                             ap1: torch.Tensor, ap0: torch.Tensor, lam_r: torch.Tensor):
    m = x1.shape[0]
    w1_out = torch.empty_like(ap1)
    m0_out = torch.empty_like(ap0)
    br = 8 if m <= 4096 else 1
    _arc_finish_apply_k[(m // br,)](av_mm, cx, x1, ap1, ap0, lam_r, w1_out, m0_out, BR=br, num_warps=4)
    return w1_out, m0_out


@gluon.jit
def _cut_mlp_e5m2_t_k(
    a_desc, wt_desc, u_desc, out_t_desc, raw_desc, SA_ROW, S8, SW,
    M: gl.constexpr, N: gl.constexpr, K: gl.constexpr,
    BM: gl.constexpr, BN: gl.constexpr, BK: gl.constexpr, GROUP: gl.constexpr,
    FIRST_OMITTED: gl.constexpr, OMIT_COUNT: gl.constexpr, FIRST_LAYER: gl.constexpr, NW: gl.constexpr,
    SPLIT_TOP: gl.constexpr, FC_SCALE: gl.constexpr, U_FP8: gl.constexpr = False, HAS_RAW: gl.constexpr = False,
):
    """Fused FP8 cut_mlp to transposed E5M2 [5, 2048, M] via TMA."""
    pid = gl.program_id(0)
    out_slot = gl.program_id(1)
    layer = out_slot + FIRST_LAYER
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
    if SPLIT_TOP:
        a_row0 = gl.maximum(layer - 3, 0) * M + m0
    else:
        a_row0 = gl.minimum(gl.maximum(layer - 3, 0), 3) * M + m0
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

    mma_l: gl.constexpr = gl.NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 32])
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

    # OVERLAP_U: wait(1) finishes k=2 releasing wsm[0] while k=3 runs on asm[1], wsm[1]!
    acc = warpgroup_mma_wait(1, deps=[acc])
    gl.thread_barrier()
    if U_FP8:
        N_U_REP: gl.constexpr = (2 * BK) // BM
        ep_u = wsm._reinterpret(gl.float8e4nv, [N_U_REP, BM, BN], u_desc.layout).index(0)
        UBYTES: gl.constexpr = BM * BN
    else:
        ep_u = wsm._reinterpret(gl.bfloat16, [2, BM, BN], u_desc.layout).index(0)
        UBYTES: gl.constexpr = BM * BN * 2
    mbarrier.expect(bar.index(0), UBYTES)
    tma.async_copy_global_to_shared(u_desc, [layer * M + m0, n0], bar.index(0), ep_u)

    rm = m0 + gl.arange(0, BM, gl.SliceLayout(1, mma_l))
    if SPLIT_TOP:
        sc_idx = layer
    else:
        sc_idx = gl.where(layer < 4, layer, gl.minimum(layer + 1, 7))
    sc_off = sc_idx.to(gl.int64) * M + rm.to(gl.int64)
    gain = gl.where((layer >= 4) & (layer < 7), gl.load(S8 + gl.minimum(layer + 1, 7)), gl.full((), 1.0, gl.float32))
    scale_row = gl.load(SA_ROW + sc_off, eviction_policy='evict_first') * (gain * gl.load(SW + layer))

    acc = warpgroup_mma_wait(0, deps=[acc])
    mbarrier.wait(bar.index(0), 0)
    for si in gl.static_range(2):
        mbarrier.invalidate(bar.index(si))

    # Early raw_1 TMA store frees raw_val registers and overlaps activation.
    raw_val = acc * scale_row[:, None]
    if HAS_RAW:
        if BM * BN * 2 <= 2 * BM * BK:
            ep_r = asm._reinterpret(gl.bfloat16, [(2 * BK) // (2 * BN), BM, BN], raw_desc.layout).index(0)
        else:
            ep_r = wsm._reinterpret(gl.bfloat16, [(2 * BK) // (2 * BM), BM, BN], raw_desc.layout).index(1)
        if layer == 1:
            ep_r.store(raw_val.to(gl.bfloat16))
            fence_async_shared()
            gl.thread_barrier()
            tma.async_copy_shared_to_global(raw_desc, [m0, n0], ep_r)

    u = ep_u.load(mma_l).to(gl.float32)
    up = gl.maximum(u + 0.25, 0.0)
    down = gl.maximum(u - 0.25, 0.0)
    response = (up - down) * (up + down) * 2.0
    val = (raw_val * response) * FC_SCALE
    out_f8 = gl.maximum(gl.minimum(val, 57344.0), -57344.0).to(gl.float8e5)

    gl.thread_barrier()
    N_OT_REP: gl.constexpr = (2 * BK) // BM
    ep_ot = wsm._reinterpret(gl.float8e5, [N_OT_REP, BN, BM], out_t_desc.layout).index(0)
    ep_ot.store(out_f8.permute((1, 0)))
    fence_async_shared()
    gl.thread_barrier()
    tma.async_copy_shared_to_global(out_t_desc, [out_slot * N + n0, m0], ep_ot)
    tma.store_wait(0)


def hidden_credits_e5m2_t(u_stack: torch.Tensor, a_e4: torch.Tensor, a_scales: torch.Tensor,
                          resid_lambdas: torch.Tensor, wt_f8: torch.Tensor, s_w: torch.Tensor,
                          retired=(2, 3), word_slots=None, token_activations=None, fc_scale: float = 256.0, raw_1=None):
    """Compute L0 BF16 [M, 256] + L1,4,5,6,7 transposed E5M2 [5, 2048, M] for direct FP8 reader_mlp!"""
    layers, m, n = u_stack.shape
    k = a_e4.shape[-1]
    assert layers == 8 and k == 512 and n == 2048
    u_fp8 = (u_stack.dtype == torch.float8_e4m3fn)
    split_top = (a_e4.shape[0] == 5)
    bk, bn = 128, 128

    # Layer 0: [m, 256] BF16 (identical to hidden_credits)
    fc0 = torch.empty((m, INPUT_UNITS), device=a_e4.device, dtype=torch.bfloat16)
    bm0 = 128
    ad0 = TensorDescriptor.from_tensor(a_e4.view(-1, k), [bm0, bk],
                                       gl.NVMMASharedLayout.get_default_for([bm0, bk], gl.float8e4nv))
    wd0 = TensorDescriptor.from_tensor(wt_f8.view(-1, k), [bn, bk],
                                       gl.NVMMASharedLayout.get_default_for([bn, bk], gl.float8e4nv))
    _hidden_credits_fp8_kernel[((m // bm0) * (INPUT_UNITS // bn), 1)](
        ad0, wd0, a_scales, resid_lambdas, s_w, u_stack, fc0, m, INPUT_UNITS, k, bm0, bn, bk, 8,
        IS_CUT=True, FIRST_OMITTED=retired[0] if retired else 0, OMIT_COUNT=len(retired),
        FIRST_LAYER=0, num_warps=4, SPLIT_TOP=split_top,
        WordSlots=word_slots, TokenAct=token_activations, MULTI_ROOT=False)

    # Layers 1,4,5,6,7 -> transposed E5M2 [5, 2048, m]
    # 128x128 tiles with 4 warps and 2 stages (64 KB SMEM, 3 CTAs/SM).
    fc_e5m2_t = torch.empty((5, n, m), device=a_e4.device, dtype=torch.float8_e5m2)
    bm = 128 if (u_fp8 and m % 128 == 0) else 64
    grp = 8 if bm == 128 else 16
    ad = TensorDescriptor.from_tensor(a_e4.view(-1, k), [bm, bk],
                                      gl.NVMMASharedLayout.get_default_for([bm, bk], gl.float8e4nv))
    wd = TensorDescriptor.from_tensor(wt_f8.view(-1, k), [bn, bk],
                                      gl.NVMMASharedLayout.get_default_for([bn, bk], gl.float8e4nv))
    u_lay = gl.NVMMASharedLayout.get_default_for([bm, bn], gl.float8e4nv if u_fp8 else gl.bfloat16)
    ud = TensorDescriptor.from_tensor(u_stack.view(-1, n), [bm, bn], u_lay)
    od_t = TensorDescriptor.from_tensor(fc_e5m2_t.view(-1, m), [bn, bm],
                                        gl.NVMMASharedLayout.get_default_for([bn, bm], gl.float8e5))
    rd = (TensorDescriptor.from_tensor(raw_1, [bm, bn], gl.NVMMASharedLayout.get_default_for([bm, bn], gl.bfloat16))
          if raw_1 is not None else od_t)
    kw = {'num_warps': 4, 'maxnreg': 160} if bm == 128 else {'num_warps': 4, 'maxnreg': 112}
    _cut_mlp_e5m2_t_k[((m // bm) * (n // bn), 5)](
        ad, wd, ud, od_t, rd, a_scales, resid_lambdas, s_w, m, n, k, bm, bn, bk, grp,
        FIRST_OMITTED=retired[0] if retired else 0, OMIT_COUNT=len(retired),
        FIRST_LAYER=1, NW=4, SPLIT_TOP=split_top, FC_SCALE=fc_scale, U_FP8=u_fp8,
        HAS_RAW=(raw_1 is not None), **kw)
    return fc0, fc_e5m2_t
