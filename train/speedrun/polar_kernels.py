"""ANVIL's polar map as Hopper Gluon TMA/WGMMA and fused on-chip kernels, plus the Cut's ANVIL step for the MLP,
V/O and Q/K matrices (including fused key-band momentum and key-only QK polar for block 1).

The polar map is two quintic steps (QUINTIC_STEPS) then two degree-9 steps (NONIC_STEPS). Gram matrices and their
polynomials are symmetric: their kernels compute the upper-triangle tiles and mirror them with coalesced SMEM
transposes. For Q/K heads ((8, 128, 512) and block 1's key-only (8, 64, 512)), _qk_polar_fused_gluon keeps the
entire head matrix on-chip in shared memory across all four polar iterations and fuses _qk_column_gain into the
final epilogue."""


import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import (
    fence_async_shared, mbarrier, tma, warpgroup_mma, warpgroup_mma_wait)
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor


QUINTIC_STEPS = (
    (8.235015700009, -26.935737500492, 22.573404946721),
    (4.040277833713, -3.303997180868, 0.696559392674),
)


NONIC_STEPS = (
    (1.674697974002, 1.031046131046, 1.061976891614, -3.192903157013, -3.629151671835, 5.577703722647),
    (1.267254633779, 0.888977334975, -0.296332600520, 0.238756551594, -0.863718847273, 0.680334060105),
)

NONIC3_STEPS = (
    (0.423210125, 2.439310429068, 3.785705146836, -11.201910174234, -10.610163531857, 17.674172530653),
    (1.844274063568, 0.997473469429, 1.076708974841, -3.271866202976, -3.584256382196, 5.622286759533),
    (1.332759141402, 0.88163876564, -0.267456729921, 0.006379057142, -0.91057923433, 1.051452305022),
)


@triton.jit
def _tile(pid, NN: tl.constexpr, BM: tl.constexpr):
    """The rows and columns of BM x BM tile pid in a grid with NN tiles a row."""
    return (pid // NN) * BM + tl.arange(0, BM), (pid % NN) * BM + tl.arange(0, BM)


@triton.jit
def _tri_tile(pid, NT: tl.constexpr, BM: tl.constexpr):
    """Tile (pm, pn), pm <= pn, of program pid in the upper triangle of an NT x NT grid of BM x BM tiles."""
    pm = (pid >= NT).to(tl.int32)
    for i in tl.static_range(2, NT):
        pm += (pid >= i * NT - (i * (i - 1)) // 2).to(tl.int32)
    row_start = pm * NT - (pm * (pm - 1)) // 2
    pn = pm + (pid - row_start)
    return pm, pn, pm * BM + tl.arange(0, BM), pn * BM + tl.arange(0, BM)


@triton.jit
def _mm_tile(A, B, b, rm, rn, M: tl.constexpr, N: tl.constexpr, BM: tl.constexpr):
    """Rows rm and columns rn (BM each) of A[b] @ B[b], accumulated in fp32; A: (B, M, M), B: (B, M, N) FP16."""
    rk = tl.arange(0, 64)
    a_ptr = A + b * (M * M) + rm[:, None] * M + rk[None, :]
    b_ptr = B + b * (M * N) + rk[:, None] * N + rn[None, :]
    acc = tl.zeros((BM, BM), dtype=tl.float32)
    for _ in range(0, M, 64):
        acc = tl.dot(tl.load(a_ptr), tl.load(b_ptr), acc)
        a_ptr += 64
        b_ptr += 64 * N
    return acc


@gluon.jit
def _qk_polar_metric_fused_gluon(
    x_desc, PMetric, POut, LmPart,
    DEFLATE_ETA: gl.constexpr,
    Q0A: gl.constexpr, Q0B: gl.constexpr, Q0C: gl.constexpr,
    Q1A: gl.constexpr, Q1B: gl.constexpr, Q1C: gl.constexpr,
    N0IC: gl.constexpr, N0Q0: gl.constexpr, N0Q1: gl.constexpr,
    N0P0: gl.constexpr, N0P1: gl.constexpr, N0P2: gl.constexpr,
    N1IC: gl.constexpr, N1Q0: gl.constexpr, N1Q1: gl.constexpr,
    N1P0: gl.constexpr, N1P1: gl.constexpr, N1P2: gl.constexpr,
):
    """On-chip fused pre-metric + 4-step split-QK polar (64x512) + on-chip S0 deflation + post-metric + LmPart.
    Total SMEM = 96KB (2 CTAs/SM on H100), ZERO HBM Tmp/S0 round-trips."""
    M: gl.constexpr = 64
    num_warps: gl.constexpr = 4
    s_lay: gl.constexpr = gl.NVMMASharedLayout.get_default_for([M, M], gl.float16)
    x_sm = gl.allocate_shared_memory(gl.float16, [4, M, 128], x_desc.layout)
    a_sm = gl.allocate_shared_memory(gl.float16, [M, M], s_lay)
    b_sm = gl.allocate_shared_memory(gl.float16, [M, M], s_lay)
    s0_sm = gl.allocate_shared_memory(gl.float16, [M, M], s_lay)
    p_sm = gl.allocate_shared_memory(gl.float16, [M, M], s_lay)
    bar = gl.allocate_shared_memory(gl.int64, [1, 1], mbarrier.MBarrierLayout())

    head = gl.program_id(0)
    r0 = head * M
    mbarrier.init(bar.index(0), count=1)
    mbarrier.expect(bar.index(0), 4 * M * 128 * 2)
    for j in gl.static_range(4):
        tma.async_copy_global_to_shared(x_desc, [r0, j * 128], bar.index(0), x_sm.index(j))

    mma_s: gl.constexpr = gl.NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=[num_warps, 1], instr_shape=[16, M, 16])
    mma_x: gl.constexpr = gl.NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=[num_warps, 1], instr_shape=[16, 128, 16])
    st_lay: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [num_warps, 1], [1, 0])

    rm_p = gl.arange(0, M, gl.SliceLayout(1, st_lay))
    rn_p = gl.arange(0, M, gl.SliceLayout(0, st_lay))
    p_off = head.to(gl.int64) * (M * M) + rm_p[:, None].to(gl.int64) * M + rn_p[None, :]
    p_sm.store(gl.load(PMetric + p_off))
    fence_async_shared()
    mbarrier.wait(bar.index(0), 0)
    mbarrier.invalidate(bar.index(0))
    gl.thread_barrier()

    rm_s = gl.arange(0, M, gl.SliceLayout(1, mma_s))
    rn_s = gl.arange(0, M, gl.SliceLayout(0, mma_s))
    eye_s = (rm_s[:, None] == rn_s[None, :]).to(gl.float32)
    zero_s = gl.zeros([M, M], gl.float32, mma_s)
    zero_x = gl.zeros([M, 128], gl.float32, mma_x)

    # 1. On-chip pre-metric: R = (P @ X).half(), preserve role Frobenius norm
    sq_x = gl.zeros((), gl.float32)
    sq_r = gl.zeros((), gl.float32)
    for j in gl.static_range(4):
        xj_in = x_sm.index(j).load(st_lay).to(gl.float32)
        sq_x = sq_x + gl.sum(gl.sum(xj_in * xj_in, axis=0), axis=0)
        rt_j = warpgroup_mma(p_sm, x_sm.index(j), zero_x, use_acc=False, is_async=True)
        rt_j = warpgroup_mma_wait(0, deps=[rt_j])
        rt_f16 = rt_j.to(gl.float16)
        rt_f32 = gl.convert_layout(rt_f16, st_lay).to(gl.float32)
        sq_r = sq_r + gl.sum(gl.sum(rt_f32 * rt_f32, axis=0), axis=0)
        gl.thread_barrier()
        x_sm.index(j).store(rt_f16)
    fence_async_shared()
    gl.thread_barrier()
    scale_pre = (gl.sqrt(sq_x) / gl.maximum(gl.sqrt(sq_r), 1.0e-10)).to(gl.float16).to(gl.float32)
    for j in gl.static_range(4):
        rt_st = x_sm.index(j).load(st_lay)
        gl.thread_barrier()
        x_sm.index(j).store((rt_st.to(gl.float32) * scale_pre).to(gl.float16))
    fence_async_shared()
    gl.thread_barrier()

    # 2. Two quintic steps (on-chip S0 saved in s0_sm!)
    for step in gl.static_range(2):
        qa = Q0A if step == 0 else Q1A
        qb = Q0B if step == 0 else Q1B
        qc = Q0C if step == 0 else Q1C
        s_acc = warpgroup_mma(x_sm.index(0), x_sm.index(0).permute((1, 0)), zero_s, use_acc=False, is_async=True)
        for j in gl.static_range(1, 4):
            s_acc = warpgroup_mma(x_sm.index(j), x_sm.index(j).permute((1, 0)), s_acc, is_async=True)
        s_acc = warpgroup_mma_wait(0, deps=[s_acc])
        s_f16 = s_acc.to(gl.float16)
        a_sm.store(s_f16)
        if DEFLATE_ETA != 0.0 and step == 0:
            s0_sm.store(s_f16)
        fence_async_shared()
        gl.thread_barrier()
        s2_acc = warpgroup_mma(a_sm, a_sm.permute((1, 0)), zero_s, use_acc=False, is_async=True)
        s2_acc = warpgroup_mma_wait(0, deps=[s2_acc])
        p_f16 = (qa * eye_s + qb * s_f16.to(gl.float32) + qc * s2_acc.to(gl.float16).to(gl.float32)).to(gl.float16)
        gl.thread_barrier()
        a_sm.store(p_f16)
        fence_async_shared()
        gl.thread_barrier()
        for j in gl.static_range(4):
            xj = warpgroup_mma(a_sm, x_sm.index(j), zero_x, use_acc=False, is_async=True)
            xj = warpgroup_mma_wait(0, deps=[xj])
            gl.thread_barrier()
            x_sm.index(j).store(xj.to(gl.float16))
        fence_async_shared()
        gl.thread_barrier()

    # 3. Two nonic steps (on-chip s0_sm deflation!)
    for step in gl.static_range(2):
        inv_c = N0IC if step == 0 else N1IC
        nq0 = N0Q0 if step == 0 else N1Q0
        nq1 = N0Q1 if step == 0 else N1Q1
        np0 = N0P0 if step == 0 else N1P0
        np1 = N0P1 if step == 0 else N1P1
        np2 = N0P2 if step == 0 else N1P2

        s_acc = warpgroup_mma(x_sm.index(0), x_sm.index(0).permute((1, 0)), zero_s, use_acc=False, is_async=True)
        for j in gl.static_range(1, 4):
            s_acc = warpgroup_mma(x_sm.index(j), x_sm.index(j).permute((1, 0)), s_acc, is_async=True)
        s_acc = warpgroup_mma_wait(0, deps=[s_acc])
        t_f16 = (s_acc.to(gl.float16).to(gl.float32) * inv_c - eye_s).to(gl.float16)
        a_sm.store(t_f16)
        fence_async_shared()
        gl.thread_barrier()

        t2_acc = warpgroup_mma(a_sm, a_sm.permute((1, 0)), zero_s, use_acc=False, is_async=True)
        t2_acc = warpgroup_mma_wait(0, deps=[t2_acc])
        t2_f16 = t2_acc.to(gl.float16)
        t2p_f16 = (np0 * eye_s + np1 * t_f16.to(gl.float32) + np2 * t2_f16.to(gl.float32)).to(gl.float16)
        gl.thread_barrier()
        a_sm.store(t2_f16)
        b_sm.store(t2p_f16)
        fence_async_shared()
        gl.thread_barrier()

        ab_acc = warpgroup_mma(a_sm, b_sm.permute((1, 0)), zero_s, use_acc=False, is_async=True)
        ab_acc = warpgroup_mma_wait(0, deps=[ab_acc])
        q_f16 = (nq0 * eye_s + nq1 * t_f16.to(gl.float32) + ab_acc.to(gl.float16).to(gl.float32)).to(gl.float16)
        gl.thread_barrier()
        a_sm.store(q_f16)
        fence_async_shared()
        gl.thread_barrier()
        if DEFLATE_ETA != 0.0 and step == 1:
            gq_acc = warpgroup_mma(s0_sm, a_sm.permute((1, 0)), zero_s, use_acc=False, is_async=True)
            gq_acc = warpgroup_mma_wait(0, deps=[gq_acc])
            q_def = (q_f16.to(gl.float32) - DEFLATE_ETA * gq_acc.to(gl.float16).to(gl.float32)).to(gl.float16)
            gl.thread_barrier()
            a_sm.store(q_def)
            fence_async_shared()
            gl.thread_barrier()

        if step == 0:
            for j in gl.static_range(4):
                xj = warpgroup_mma(a_sm, x_sm.index(j), zero_x, use_acc=False, is_async=True)
                xj = warpgroup_mma_wait(0, deps=[xj])
                gl.thread_barrier()
                x_sm.index(j).store(xj.to(gl.float16))
            fence_async_shared()
            gl.thread_barrier()
        else:
            # 4. On-chip post-metric + exact role Frobenius norm preservation + POut & LmPart export!
            sq_x2 = gl.zeros((), gl.float32)
            for j in gl.static_range(4):
                xj = warpgroup_mma(a_sm, x_sm.index(j), zero_x, use_acc=False, is_async=True)
                xj = warpgroup_mma_wait(0, deps=[xj])
                xj_f16 = xj.to(gl.float16)
                xj_f32 = gl.convert_layout(xj_f16, st_lay).to(gl.float32)
                sq_x2 = sq_x2 + gl.sum(gl.sum(xj_f32 * xj_f32, axis=0), axis=0)
                gl.thread_barrier()
                x_sm.index(j).store(xj_f16)
            fence_async_shared()
            gl.thread_barrier()
            sq_r2 = gl.zeros((), gl.float32)
            for j in gl.static_range(4):
                rt_j = warpgroup_mma(p_sm, x_sm.index(j), zero_x, use_acc=False, is_async=True)
                rt_j = warpgroup_mma_wait(0, deps=[rt_j])
                rt_f16 = rt_j.to(gl.float16)
                rt_f32 = gl.convert_layout(rt_f16, st_lay).to(gl.float32)
                sq_r2 = sq_r2 + gl.sum(gl.sum(rt_f32 * rt_f32, axis=0), axis=0)
                gl.thread_barrier()
                x_sm.index(j).store(rt_f16)
            fence_async_shared()
            gl.thread_barrier()
            scale_post = (gl.sqrt(sq_x2) / gl.maximum(gl.sqrt(sq_r2), 1.0e-10)).to(gl.float16).to(gl.float32)
            rm_st = gl.arange(0, M, gl.SliceLayout(1, st_lay))
            rn_st = gl.arange(0, 128, gl.SliceLayout(0, st_lay))
            out_base = head.to(gl.int64) * (M * 512) + rm_st[:, None].to(gl.int64) * 512
            lm_base = head.to(gl.int64) * 512
            for j in gl.static_range(4):
                rt_st = x_sm.index(j).load(st_lay)
                u_h = (rt_st.to(gl.float32) * scale_post).to(gl.float16)
                c = j * 128 + rn_st
                gl.store(POut + out_base + c[None, :], u_h)
                u_f32 = u_h.to(gl.float32)
                gl.store(LmPart + lm_base + c, gl.sum(u_f32 * u_f32, axis=0))


@triton.jit
def _bmm_xxt_sym_kernel(X, Out, M: tl.constexpr, K: tl.constexpr, BM: tl.constexpr, INV_C: tl.constexpr = 0.0,
                        PrePsq=None, PRE_TARGET: tl.constexpr = 0.0):
    b = tl.program_id(1).to(tl.int64)
    pm, pn, rm, rn = _tri_tile(tl.program_id(0), M // BM, BM)
    rk = tl.arange(0, 64)
    a_ptr = X + b * (M * K) + rm[:, None] * K + rk[None, :]
    b_ptr = X + b * (M * K) + rn[:, None] * K + rk[None, :]
    acc = tl.zeros((BM, BM), dtype=tl.float32)
    for _ in range(0, K, 64):
        acc = tl.dot(tl.load(a_ptr), tl.trans(tl.load(b_ptr)), acc)
        a_ptr += 64
        b_ptr += 64
    if PrePsq is not None:
        sq_pre = tl.sum(tl.load(PrePsq + b * 64 + tl.arange(0, 64)), axis=0)
        sc_pre = PRE_TARGET / tl.maximum(tl.sqrt(sq_pre), 1.0e-12)
        acc = acc * (sc_pre * sc_pre)
    val = acc.to(tl.float16)
    if INV_C != 0.0:
        if pm == pn:
            eye = (rm[:, None] == rn[None, :]).to(tl.float32)
            val = (val.to(tl.float32) * INV_C - eye).to(tl.float16)
        else:
            val = (val.to(tl.float32) * INV_C).to(tl.float16)
    base = b * (M * M)
    tl.store(Out + base + rm[:, None] * M + rn[None, :], val)
    if pm != pn:
        tl.store(Out + base + rn[:, None] * M + rm[None, :], tl.trans(val))


@triton.jit
def _bmm_poly2_sym_kernel(R, Z, BETA: tl.constexpr, GAMMA: tl.constexpr, M: tl.constexpr, BM: tl.constexpr,
                          EYE: tl.constexpr = 0.0, R2=None, Q=None, ALPHA: tl.constexpr = 0.0):
    b = tl.program_id(1).to(tl.int64)
    pm, pn, rm, rn = _tri_tile(tl.program_id(0), M // BM, BM)
    r2 = _mm_tile(R, R, b, rm, rn, M, M, BM).to(tl.float16)
    base = b * (M * M)
    off = base + rm[:, None] * M + rn[None, :]
    r_tile = tl.load(R + off).to(tl.float32)
    if EYE != 0.0:
        if pm == pn:
            eye = (rm[:, None] == rn[None, :]).to(tl.float32)
            z_val = (EYE * eye + BETA * r_tile + GAMMA * r2.to(tl.float32)).to(tl.float16)
        else:
            z_val = (BETA * r_tile + GAMMA * r2.to(tl.float32)).to(tl.float16)
    else:
        z_val = (BETA * r_tile + GAMMA * r2.to(tl.float32)).to(tl.float16)
    tl.store(Z + off, z_val)
    if R2 is not None:
        tl.store(R2 + off, r2)
    if Q is not None:
        if pm == pn:
            eye = (rm[:, None] == rn[None, :]).to(tl.float32)
            q_val = (z_val.to(tl.float32) + ALPHA * eye).to(tl.float16)
        else:
            q_val = z_val
        tl.store(Q + off, q_val)
    if pm != pn:
        off_t = base + rn[:, None] * M + rm[None, :]
        z_t = tl.trans(z_val)
        tl.store(Z + off_t, z_t)
        if R2 is not None:
            tl.store(R2 + off_t, tl.trans(r2))
        if Q is not None:
            tl.store(Q + off_t, z_t)


@triton.jit
def _bmm_xxt_dual_sym_kernel(X, OutRaw, OutT, M: tl.constexpr, K: tl.constexpr, BM: tl.constexpr, INV_C: tl.constexpr):
    b = tl.program_id(1).to(tl.int64)
    pm, pn, rm, rn = _tri_tile(tl.program_id(0), M // BM, BM)
    rk = tl.arange(0, 64)
    a_ptr = X + b * (M * K) + rm[:, None] * K + rk[None, :]
    b_ptr = X + b * (M * K) + rn[:, None] * K + rk[None, :]
    acc = tl.zeros((BM, BM), dtype=tl.float32)
    for _ in range(0, K, 64):
        acc = tl.dot(tl.load(a_ptr), tl.trans(tl.load(b_ptr)), acc)
        a_ptr += 64
        b_ptr += 64
    raw = acc.to(tl.float16)
    if pm == pn:
        eye = (rm[:, None] == rn[None, :]).to(tl.float32)
        tval = (raw.to(tl.float32) * INV_C - eye).to(tl.float16)
    else:
        tval = (raw.to(tl.float32) * INV_C).to(tl.float16)
    base = b * (M * M)
    off = base + rm[:, None] * M + rn[None, :]
    tl.store(OutRaw + off, raw)
    tl.store(OutT + off, tval)
    if pm != pn:
        off_t = base + rn[:, None] * M + rm[None, :]
        tl.store(OutRaw + off_t, tl.trans(raw))
        tl.store(OutT + off_t, tl.trans(tval))


@triton.jit
def _bmm_axpy_sym_kernel(A, B, C, Out, ALPHA: tl.constexpr, M: tl.constexpr, BM: tl.constexpr,
                         EYE: tl.constexpr = 0.0, INV_C: tl.constexpr = 0.0, PRODUCT_SCALE: tl.constexpr = 1.0):
    b = tl.program_id(1).to(tl.int64)
    pm, pn, rm, rn = _tri_tile(tl.program_id(0), M // BM, BM)
    ab = _mm_tile(A, B, b, rm, rn, M, M, BM).to(tl.float16).to(tl.float32)
    base = b * (M * M)
    off = base + rm[:, None] * M + rn[None, :]
    if INV_C != 0.0:
        if pm == pn:
            eye = (rm[:, None] == rn[None, :]).to(tl.float32)
            val = (ab * INV_C - eye).to(tl.float16)
        else:
            val = (ab * INV_C).to(tl.float16)
    elif ALPHA != 0.0:
        c_tile = tl.load(C + off).to(tl.float32)
        if EYE != 0.0:
            if pm == pn:
                eye = (rm[:, None] == rn[None, :]).to(tl.float32)
                val = (EYE * eye + ALPHA * c_tile + PRODUCT_SCALE * ab).to(tl.float16)
            else:
                val = (ALPHA * c_tile + PRODUCT_SCALE * ab).to(tl.float16)
        else:
            val = (ALPHA * c_tile + PRODUCT_SCALE * ab).to(tl.float16)
    else:
        val = ab.to(tl.float16)
    tl.store(Out + off, val)
    if pm != pn:
        tl.store(Out + base + rn[:, None] * M + rm[None, :], tl.trans(val))


@triton.jit
def _bmm_axpy_kernel(A, B, Out, M: tl.constexpr, N: tl.constexpr, BM: tl.constexpr, ALPHA: tl.constexpr = 0.0,
                     PartSq=None, PartColSq=None, PrePsq=None, PRE_TARGET: tl.constexpr = 0.0):
    pid = tl.program_id(0)
    b = tl.program_id(1).to(tl.int64)
    rm, rn = _tile(pid, N // BM, BM)
    acc = _mm_tile(A, B, b, rm, rn, M, N, BM)
    out_off = b * (M * N) + rm[:, None] * N + rn[None, :]
    if PrePsq is not None:
        sq_pre = tl.sum(tl.load(PrePsq + b * 64 + tl.arange(0, 64)), axis=0)
        sc_pre = PRE_TARGET / tl.maximum(tl.sqrt(sq_pre), 1.0e-12)
        if ALPHA != 0.0:
            c_tile = tl.load(B + out_off).to(tl.float32) * sc_pre
            val = (ALPHA * c_tile + (acc * sc_pre).to(tl.float16).to(tl.float32)).to(tl.float16)
        else:
            val = (acc * sc_pre).to(tl.float16)
    elif ALPHA != 0.0:
        c_tile = tl.load(B + out_off).to(tl.float32)
        val = (ALPHA * c_tile + acc.to(tl.float16).to(tl.float32)).to(tl.float16)
    else:
        val = acc.to(tl.float16)
    tl.store(Out + out_off, val)
    if PartSq is not None:
        tl.store(PartSq + b * ((M // BM) * (N // BM)) + pid, tl.sum(tl.sum(acc * acc, axis=1), axis=0))
    if PartColSq is not None:
        vf = val.to(tl.float32)
        pm = pid // (N // BM)
        tl.store(PartColSq + (b * (M // BM) + pm) * N + rn, tl.sum(vf * vf, axis=0))


_LAY_64x128_F16 = gl.NVMMASharedLayout.get_default_for([64, 128], gl.float16)



def _qk_polar_metric_fused(x_in, p_out, lag_factor, ec, gnc, hscale, deflate_eta: float = 1.0):
    n_heads = x_in.shape[0]
    x_f = x_in.view(-1, 64, 512)
    p_f = p_out.view(-1, 64, 512)
    b = x_f.shape[0]
    assert b == 2 * n_heads and x_f.is_contiguous() and p_f.is_contiguous()
    x_desc = TensorDescriptor.from_tensor(x_f.view(b * 64, 512), [64, 128], _LAY_64x128_F16)
    lm_part = _SCRATCH['qk_lag_lm']
    (q0a, q0b, q0c), (q1a, q1b, q1c) = QUINTIC_STEPS
    (n0c, n0q0, n0q1, n0p0, n0p1, n0p2), (n1c, n1q0, n1q1, n1p0, n1p1, n1p2) = NONIC_STEPS
    _qk_polar_metric_fused_gluon[(b,)](
        x_desc, lag_factor, p_f, lm_part,
        DEFLATE_ETA=deflate_eta,
        Q0A=q0a, Q0B=q0b, Q0C=q0c, Q1A=q1a, Q1B=q1b, Q1C=q1c,
        N0IC=1.0 / n0c, N0Q0=n0q0, N0Q1=n0q1, N0P0=n0p0, N0P1=n0p1, N0P2=n0p2,
        N1IC=1.0 / n1c, N1Q0=n1q0, N1Q1=n1q1, N1P0=n1p0, N1P1=n1p1, N1P2=n1p2,
    )
    _qk_gnc_from_lmpart_k[(n_heads,)](lm_part, ec, gnc, hscale, num_warps=4)
    return p_out


@triton.jit
def _mlp_lane_gain_from_parts(PartColSq, E0, E1, OutGain, OutNorms, OutWeightNorms, Alpha, Scalars, KAPPA: tl.constexpr, K_OFF: tl.constexpr = 0):
    """Compute MLP lane gains by reducing (2, 4, 2048) partial column squares."""
    pid = tl.program_id(0)
    k = tl.program_id(1) + K_OFF
    lane_beta = tl.load(Scalars + 4)
    h = pid * 32 + tl.arange(0, 32)
    acc = tl.zeros((32,), dtype=tl.float32)
    base = PartColSq + tl.program_id(1).to(tl.int64) * (4 * 2048)
    for r in tl.static_range(4):
        acc += tl.load(base + r * 2048 + h)
    lm = acc * (1.0 / 512.0)
    e_ptr = E0 if k == 0 else E1
    e = tl.load(e_ptr + h)
    en = e + (1.0 - lane_beta) * (lm - e)
    tl.store(e_ptr + h, en)
    en_c = tl.maximum(en, 1e-6)
    lane_power = tl.load(Scalars + 3)
    g = tl.exp2(-lane_power * tl.log2(en_c))
    tl.store(OutGain + k * 2048 + h, g)
    tl.store(OutNorms + k * 2 * 64 + pid, tl.sum(lm, axis=0))
    tl.store(OutNorms + (k * 2 + 1) * 64 + pid, tl.sum(lm * g * g, axis=0))
    if k == 0:
        a_n = tl.load(OutWeightNorms + h)
        b_n = tl.load(OutWeightNorms + 2048 + h)
        valid = (a_n > 1e-6) & (a_n < 1e6) & (b_n > 1e-6) & (b_n < 1e6)
        ratio = (KAPPA * tl.maximum(b_n, 1e-8)) / tl.maximum(a_n, 1e-8)
        alpha_n = tl.where(valid, tl.exp(tl.log(ratio) * (1.0 / 3.0)), 1.0)
        alpha_n = tl.minimum(tl.maximum(alpha_n, 0.5), 2.0).to(tl.float32)
        tl.store(Alpha + h, alpha_n)


# Degree-6 Chebyshev approximation of x^(-1/2) on [0.05, 1.0] for the VO pullback metric.
VO_CHEB6_C = (0.2977249, -0.1778298, 0.1974339, 0.1904316, -0.3546430, -0.3898429, 0.4603113)


@triton.jit
def _vo_weight_gram3_sym_kernel(W_vo, W_fc, OutG, DiagSum):
    b = tl.program_id(1).to(tl.int64)
    pm, pn, rm, rn = _tri_tile(tl.program_id(0), 8, 64)
    rk = tl.arange(0, 64)
    acc = tl.zeros((64, 64), dtype=tl.float32)
    if b == 0:
        a0_ptr = W_vo + rm[:, None].to(tl.int64) * 512 + rk[None, :]
        b0_ptr = W_vo + rn[:, None].to(tl.int64) * 512 + rk[None, :]
        for _ in range(0, 512, 64):
            acc = tl.dot(tl.load(a0_ptr), tl.trans(tl.load(b0_ptr)), acc)
            a0_ptr += 64
            b0_ptr += 64
    elif b == 1:
        a1_ptr = W_vo + 262144 + rk[:, None].to(tl.int64) * 512 + rm[None, :]
        b1_ptr = W_vo + 262144 + rk[:, None].to(tl.int64) * 512 + rn[None, :]
        for _ in range(0, 512, 64):
            acc = tl.dot(tl.trans(tl.load(a1_ptr)), tl.load(b1_ptr), acc)
            a1_ptr += 64 * 512
            b1_ptr += 64 * 512
    else:
        a2_ptr = W_fc + rk[:, None].to(tl.int64) * 512 + rm[None, :]
        b2_ptr = W_fc + rk[:, None].to(tl.int64) * 512 + rn[None, :]
        for _ in range(0, 2048, 64):
            acc = tl.dot(tl.trans(tl.load(a2_ptr)), tl.load(b2_ptr), acc)
            a2_ptr += 64 * 512
            b2_ptr += 64 * 512
    base = b * (512 * 512)
    tl.store(OutG + base + rm[:, None] * 512 + rn[None, :], acc)
    if pm != pn:
        tl.store(OutG + base + rn[:, None] * 512 + rm[None, :], tl.trans(acc))
    else:
        diag = tl.sum(tl.sum(tl.where(rm[:, None] == rn[None, :], acc, 0.0), axis=1), axis=0)
        tl.store(DiagSum + b * 64 + pm, diag)


@triton.jit
def _vo_gram_to_cheb_t_kernel(G, DiagSum, OutT, BLOCK_THREE: tl.constexpr, LIVE_DIM: tl.constexpr = 512):
    pid = tl.program_id(0)
    b = tl.program_id(1).to(tl.int64)
    rm, rn = _tile(pid, 8, 64)
    tr = tl.sum(tl.load(DiagSum + b * 64 + tl.arange(0, 8)), axis=0)
    divisor = tl.where(b < 2, 16., 512.) if BLOCK_THREE else float(LIVE_DIM)
    scale = 0.1 / tl.maximum(tr / divisor, 1e-12)
    off = b * (512 * 512) + rm[:, None] * 512 + rn[None, :]
    g = tl.load(G + off)
    if pid // 8 == pid % 8:
        eye = (rm[:, None] == rn[None, :]).to(tl.float32)
        t = g * scale - eye
    else:
        t = g * scale
    tl.store(OutT + off, t.to(tl.float16))


@triton.jit
def _vo_cheb6_combine_kernel(T, T2, T3, OutLo, OutHi, C: tl.constexpr):
    pid = tl.program_id(0)
    b = tl.program_id(1).to(tl.int64)
    rm, rn = _tile(pid, 8, 64)
    off = b * (512 * 512) + rm[:, None] * 512 + rn[None, :]
    t = tl.load(T + off).to(tl.float32)
    t2 = tl.load(T2 + off).to(tl.float32)
    t3 = tl.load(T3 + off).to(tl.float32)
    lo = C[1] * t + C[2] * t2 + C[3] * t3
    if pid // 8 == pid % 8:
        lo += C[0] * (rm[:, None] == rn[None, :]).to(tl.float32)
    hi = C[4] * t + C[5] * t2 + C[6] * t3
    tl.store(OutLo + off, lo.to(tl.float16))
    tl.store(OutHi + off, hi.to(tl.float16))


@triton.jit
def _vo_frob_parts_kernel(PIn, PartSq, LIVE_DIM: tl.constexpr = 512):
    pid = tl.program_id(0)
    b = tl.program_id(1).to(tl.int64)
    rm, rn = _tile(pid, 8, 64)
    off = b * (512 * 512) + rm[:, None] * 512 + rn[None, :]
    val = tl.load(PIn + off).to(tl.float32)
    if LIVE_DIM < 512:
        live = (rm[:, None] < LIVE_DIM) & (rn[None, :] < LIVE_DIM)
        val = tl.where(live, val, 0.0)
        tl.store(PIn + off, val.to(tl.float16))
    tl.store(PartSq + b * 64 + pid, tl.sum(tl.sum(val * val, axis=1), axis=0))


@triton.jit
def _vo_frob_scale_kernel(PIn, PartSq, POut, TARGET: tl.constexpr):
    bid = tl.program_id(0)
    k = tl.program_id(1).to(tl.int64)
    sq = tl.sum(tl.load(PartSq + k * 64 + tl.arange(0, 64)), axis=0)
    sc = TARGET / tl.maximum(tl.sqrt(sq), 1e-12)
    offs = k * 262144 + bid.to(tl.int64) * 4096 + tl.arange(0, 4096)
    tl.store(POut + offs, (tl.load(PIn + offs).to(tl.float32) * sc).to(tl.float16))


@triton.jit
def _vo_pre_polar_norm_fused_k(PreR1, PreL0, InF32, VoSq, AgreeGain, Out, PartSq, MARGIN: tl.constexpr, BM: tl.constexpr):
    """Fused VO normalize + inner metric directly from fp32 m_buf (ZERO buf0 HBM round-trip!)."""
    pid = tl.program_id(0)
    b = tl.program_id(1).to(tl.int64)
    sq = tl.sum(tl.load(VoSq + b * 512 + tl.arange(0, 512)), axis=0)
    if pid == 0:
        tl.store(AgreeGain + b, tl.full((), 1.0, dtype=tl.float32))
    inv = 1.0 / (MARGIN * tl.sqrt(sq) + 1.0e-6)
    rm, rn = _tile(pid, 512 // BM, BM)
    rk = tl.arange(0, 64)
    acc = tl.zeros((BM, BM), dtype=tl.float32)
    if b == 0:
        a0_ptr = PreL0 + rm[:, None].to(tl.int64) * 512 + rk[None, :]
        b0_ptr = InF32 + rk[:, None].to(tl.int64) * 512 + rn[None, :]
        for _ in range(0, 512, 64):
            acc = tl.dot(tl.load(a0_ptr), (tl.load(b0_ptr) * inv).to(tl.float16), acc)
            a0_ptr += 64
            b0_ptr += 64 * 512
    else:
        a1_ptr = InF32 + 262144 + rm[:, None].to(tl.int64) * 512 + rk[None, :]
        b1_ptr = PreR1 + rk[:, None].to(tl.int64) * 512 + rn[None, :]
        for _ in range(0, 512, 64):
            acc = tl.dot((tl.load(a1_ptr) * inv).to(tl.float16), tl.load(b1_ptr), acc)
            a1_ptr += 64
            b1_ptr += 64 * 512
    tl.store(Out + b * 262144 + rm[:, None].to(tl.int64) * 512 + rn[None, :], acc.to(tl.float16))
    tl.store(PartSq + b * 64 + pid, tl.sum(tl.sum(acc * acc, axis=1), axis=0))


@triton.jit
def _vo_proposal_fused(Cur, PreL0, PreR1, Gain, W, S, b, rows, cols, lr, wd_lr, ratio, BM: tl.constexpr):
    """ANVIL uses the inner metric for orientation only."""
    offset = b * 262144 + rows[:, None].to(tl.int64) * 512 + cols[None, :]
    u = tl.load(Cur + offset).to(tl.float32) * tl.load(Gain + b) * 1.15
    w = tl.load(W + offset)
    if wd_lr != 0.0:
        decay = tl.where(tl.load(S + offset) * w >= 0, w * wd_lr, 0.)
        wn = w - (lr * ratio) * (u + decay)
    else:
        wn = w - (lr * ratio) * u
    return offset, w, wn


@triton.jit
def _plane_trust(u, w, PHASE: tl.constexpr, SCALE: tl.constexpr):
    """Modify proposal mobility only along RoPE-plane generators Jw and w."""
    wr, wi = tl.split(tl.permute(tl.reshape(w, (2, 4, 512)), (1, 2, 0)))
    ur, ui = tl.split(tl.permute(tl.reshape(u, (2, 4, 512)), (1, 2, 0)))
    inv = 1.0 / tl.maximum(tl.sum(wr * wr + wi * wi, axis=1), 1.e-20)
    if PHASE != 1.0:
        dtheta = ((PHASE - 1.0) * inv * tl.sum(wr * ui - wi * ur, axis=1))[:, None]
        rr = ur - dtheta * wi
        ri = ui + dtheta * wr
    else:
        rr, ri = ur, ui
    if SCALE != 1.0:
        dr = ((SCALE - 1.0) * inv * tl.sum(wr * ur + wi * ui, axis=1))[:, None]
        rr += dr * wr
        ri += dr * wi
    return tl.reshape(tl.permute(tl.join(rr, ri), (2, 0, 1)), (8, 512))


@triton.jit
def _qk_rows(rb, mat, Polar, W, S, GnC, HScale, Scalars, KEY_ONLY: tl.constexpr):
    h = rb // 8
    h_scale = tl.load(HScale + h)
    col = tl.arange(0, 512)
    sc_c = tl.load(GnC + h * 512 + col) * h_scale
    local_r = (rb % 8) * 4 + tl.arange(0, 8) % 4 + 32 * (tl.arange(0, 8) // 4)
    if KEY_ONLY:
        p_off = h.to(tl.int64) * 32768 + local_r[:, None].to(tl.int64) * 512 + col[None, :]
    else:
        p_row = mat * 64 + local_r
        p_off = h.to(tl.int64) * 65536 + p_row[:, None].to(tl.int64) * 512 + col[None, :]
    u_col = tl.load(Polar + p_off).to(tl.float32) * sc_c[None, :]
    w_row = h * 64 + local_r
    w_off = mat.to(tl.int64) * 262144 + w_row[:, None].to(tl.int64) * 512 + col[None, :]
    w = tl.load(W + w_off)
    wd_lr = tl.load(Scalars + 6) * tl.load(Scalars + 5)
    if wd_lr != 0.0:
        sl = tl.load(S + w_off)
        dc = tl.where(sl * w >= 0.0, w * wd_lr, 0.0)
    else:
        dc = tl.zeros((8, 512), dtype=tl.float32)
    return u_col, w_row, w_off, w, dc


@triton.jit
def _qk_step_sums(Polar, W, S, GnC, HScale, AgreeGain, Rg, RgNorm, Con, Scalars, KEY_ONLY: tl.constexpr):
    rb = tl.program_id(0)
    mat = 1 if KEY_ONLY else tl.program_id(1)
    h = rb // 8
    sub = rb % 8
    u_col, w_row, _, w, dc = _qk_rows(rb, mat, Polar, W, S, GnC, HScale, Scalars, KEY_ONLY)
    lm0 = tl.sum(u_col * u_col, axis=1) * (1.0 / 512.0)
    rg = tl.load(Rg + mat * 512 + w_row)
    tl.store(RgNorm + mat * 128 + rb, tl.sum(lm0, axis=0))
    tl.store(RgNorm + mat * 128 + 64 + rb, tl.sum(lm0 * rg * rg, axis=0))
    ag = tl.load(AgreeGain + h)
    p_part = tl.sum(tl.sum(w * w, axis=1), axis=0)
    v = u_col * (rg * ag)[:, None]
    a_part = tl.sum(tl.sum(v * w, axis=1), axis=0)
    e_part = tl.sum(tl.sum(v * v, axis=1), axis=0)
    plane_sq = tl.sum(tl.reshape(tl.sum(w * w, axis=1), (2, 4)), axis=0)
    plane_dot = tl.sum(tl.reshape(tl.sum(v * w, axis=1), (2, 4)), axis=0)
    axial = tl.sum(plane_dot * plane_dot / tl.maximum(plane_sq, 1.e-20), axis=0)
    b_part = tl.sum(tl.sum(dc * w, axis=1), axis=0)
    hm = mat * 8 + h
    tl.store(Con + hm * 40 + sub, p_part)
    tl.store(Con + hm * 40 + 8 + sub, a_part)
    tl.store(Con + hm * 40 + 16 + sub, b_part)
    tl.store(Con + hm * 40 + 24 + sub, e_part)
    tl.store(Con + hm * 40 + 32 + sub, axial)


_SCRATCH = {}



def _lag_moments(device):
    """SO(2) conjugation kernel for the 32 frequency planes of a role pair."""
    import numpy as np
    frequency = 10000.0 ** (-np.arange(32) / 32.0)
    lag = np.arange(1024)
    weights = 1. / (lag + 1.)
    weights /= weights.sum()
    phase = np.outer(lag, frequency)
    c, s = np.cos(phase), np.sin(phase)
    # For score q^T R(-lag) k, dQ sees R(-lag) K and dK sees R(lag) Q.
    def moment(a, b):
        return np.tile((a.T * weights) @ b, (2,2))
    cc = moment(c, c)
    ss = moment(s, s)
    sc = moment(s, c)
    handed = np.repeat([1., -1.], 32)
    even = np.stack([cc, handed[:, None] * ss * handed[None, :]])
    odd = np.stack([handed[:, None] * sc, sc.T * handed[None, :]])
    return (torch.tensor(even, device=device, dtype=torch.float32),
            torch.tensor(np.stack([-odd, odd]), device=device, dtype=torch.float32),
            torch.eye(64, device=device, dtype=torch.float32))


def qk_lag_factor(w0, heads, stride):
    _, _, eye = _SCRATCH['lag']
    # Choose only the leading rows of each tied group. Balance each metric to its own role.
    w = w0.view(2, 8, 64, 512)[:, :stride * heads:stride].transpose(0, 1)
    g = w @ w.mT
    g = g * (64. / g.diagonal(dim1=-2, dim2=-1).sum(-1).clamp_min(1e-18))[..., None, None]
    # Exact 7-iter coupled Newton-Schulz square root of unit-ridge own-role scatter (I + G_self)^(1/2).
    regular = g + eye
    y = regular / regular.norm(dim=(-2, -1), keepdim=True)
    z = eye
    for _ in range(7):
        t = 1.5 * eye - 0.5 * (z @ y)
        y, z = y @ t, t @ z
    pull = y
    scale = pull.square().sum((-2, -1), keepdim=True).clamp_min(1e-16)
    return (pull * (64. / scale).sqrt()).reshape(-1,64,64).half()


@triton.jit
def _qk_gnc_from_lmpart_k(LmPart, EC, GnC, HScale):
    """1-us 512-vec kernel: update EC/GnC/HScale from exact post-colored Q+K column squares."""
    h = tl.program_id(0).to(tl.int64)
    c = tl.arange(0, 512).to(tl.int64)
    lm = (tl.load(LmPart + (2 * h) * 512 + c) + tl.load(LmPart + (2 * h + 1) * 512 + c)) * (1.0 / 128.0)
    ec_off = h * 512 + c
    ec = tl.load(EC + ec_off)
    lane_beta: tl.constexpr = 0.975
    en = ec + (1.0 - lane_beta) * (lm - ec)
    tl.store(EC + ec_off, en)
    gn = tl.rsqrt(tl.maximum(en, 1.0e-10))
    tl.store(GnC + ec_off, gn)
    u_sum = tl.sum(lm, axis=0)
    g_sum = tl.sum(lm * gn * gn, axis=0)
    tl.store(HScale + h, tl.sqrt(u_sum) / tl.maximum(tl.sqrt(g_sum), 1.0e-10))


def warm_scratch(device):
    _SCRATCH['lag'] = _lag_moments(device)
    _SCRATCH['qk_lag_tmp'] = torch.empty((16, 64, 512), device=device, dtype=torch.float16)
    _SCRATCH['qk_lag_lm'] = torch.empty((16, 512), device=device, dtype=torch.float32)
    def empty(dtype, *shapes):
        return [torch.empty(shape, device=device, dtype=dtype) for shape in shapes]

    f16, f32 = torch.float16, torch.float32
    _SCRATCH['cheb'] = empty(f16, *[(3, 512, 512)] * 5) + empty(f32, (3, 512, 512), (3, 64))
    _SCRATCH['vo'] = empty(f16, *[(2, 512, 512)] * 7) + empty(f32, (2, 512, 512), (2, 128), (4, 128), (2,), (2, 64))
    _SCRATCH['qk'] = empty(f16, (8, 128, 512), (8, 128, 512), (8, 128, 128)) + empty(
        f32, (8, 128, 512), (8, 32), (16, 32), (8,), (8, 512), (8,), (2, 2, 64), (16, 5, 8))
    _SCRATCH['mlp'] = empty(f16, (2, 512, 2048)) + empty(
        f32, (2048, 512), (512, 2048), (2, 512), (4, 512), (2,), (2, 2048), (4, 64), (2, 4, 2048))
    _SCRATCH['mlp_polar'] = empty(f16, *[(2, 512, 512)] * 5, *[(2, 512, 2048)] * 2)


def refresh_vo_pullback_cheb6(w1: torch.Tensor, w_fc: torch.Tensor, out_p: torch.Tensor, block_three: bool = False, live_dim: int = 512):
    s, p, q, buf0, buf1, g_f, diag = _SCRATCH['cheb']
    g_sym, g64 = (36, 2), (64, 2)
    _vo_weight_gram3_sym_kernel[g_sym](w1, w_fc, g_f, diag, num_warps=4, num_stages=2)
    _vo_gram_to_cheb_t_kernel[g64](g_f, diag, s, BLOCK_THREE=block_three, LIVE_DIM=live_dim, num_warps=4)
    _bmm_poly2_sym_kernel[g_sym](s, p, 0.0, 1.0, M=512, BM=64, num_warps=4, num_stages=4)
    _bmm_axpy_sym_kernel[g_sym](s, p, s, q, 0.0, M=512, BM=64, num_warps=4, num_stages=4)
    _vo_cheb6_combine_kernel[g64](s, p, q, buf0, buf1, VO_CHEB6_C, num_warps=4)
    _bmm_axpy_sym_kernel[g_sym](q, buf1, buf0, s, 1.0, M=512, BM=64, num_warps=4, num_stages=4)
    _vo_frob_parts_kernel[g64](s, diag, LIVE_DIM=live_dim, num_warps=4)
    _vo_frob_scale_kernel[g64](s, diag, out_p, TARGET=float(live_dim) ** 0.5, num_warps=4)


def _polar512(cur, s, p, q, buf0, buf1, part_colsq=None, gram_buf=None, deflate_eta: float = 0.0,
              pre_psq=None, pre_target: float = 0.0):
    """Symmetric-Gram 512x512 polar map for B in (2, 3, 4), with optional (I - eta X X^T) deflation & fused pre-scale."""
    b = cur.shape[0]
    g_sym, grid = (36, b), (64, b)
    for i, (a, bv, cv) in enumerate(QUINTIC_STEPS):
        dst = buf0 if (i & 1) == 0 else buf1
        s_out = gram_buf if (i == 0 and gram_buf is not None and deflate_eta != 0.0) else s
        _psq = pre_psq if i == 0 else None
        _pt = pre_target if (i == 0 and pre_psq is not None) else 0.0
        _bmm_xxt_sym_kernel[g_sym](cur, s_out, M=512, K=512, BM=64, PrePsq=_psq, PRE_TARGET=_pt, num_warps=4, num_stages=4)
        _bmm_poly2_sym_kernel[g_sym](s_out, p, bv, cv, M=512, BM=64, num_warps=4, num_stages=4)
        _bmm_axpy_kernel[grid](p, cur, dst, M=512, N=512, BM=64, ALPHA=a, PrePsq=_psq, PRE_TARGET=_pt, num_warps=4, num_stages=4)
        cur = dst
    for ni, (centre, q0, q1, p0, p1, p2) in enumerate(NONIC_STEPS):
        dst = buf0 if cur is buf1 else buf1
        _bmm_xxt_sym_kernel[g_sym](cur, s, M=512, K=512, BM=64, INV_C=1.0 / centre, num_warps=4, num_stages=4)
        _bmm_poly2_sym_kernel[g_sym](s, dst, p1, p2, M=512, BM=64, EYE=p0, R2=p, num_warps=4, num_stages=4)
        _bmm_axpy_sym_kernel[g_sym](p, dst, s, q, q1, M=512, BM=64, EYE=q0, num_warps=4, num_stages=4)
        if ni == 1 and deflate_eta != 0.0 and gram_buf is not None:
            _bmm_axpy_sym_kernel[g_sym](gram_buf, q, q, s, ALPHA=1.0, M=512, BM=64, PRODUCT_SCALE=-deflate_eta, num_warps=4, num_stages=4)
            q_use = s
        else:
            q_use = q
        _bmm_axpy_kernel[grid](q_use, cur, dst, M=512, N=512, BM=64,
                               PartColSq=part_colsq if ni == 1 else None, num_warps=4, num_stages=4)
        cur = dst
    return cur


def _mlp_polar(x_in, R, Z, Q0, Q, RZ, x_buf0, x_buf1, part_colsq=None):
    """Pure-Gram 3-step centered-nonic polar (13 GEMMs) for rectangular (b, 512, 2048)."""
    g_sym, g2048 = (36, x_in.shape[0]), ((512 // 128) * (2048 // 128), x_in.shape[0])
    (nc0, n0q0, n0q1, n0p0, n0p1, n0p2), (nc1, n1q0, n1q1, n1p0, n1p1, n1p2), (nc2, n2q0, n2q1, n2p0, n2p1, n2p2) = NONIC3_STEPS
    _bmm_xxt_sym_kernel[g_sym](x_in, Q0, M=512, K=2048, BM=64, INV_C=1.0 / nc0, num_warps=4, num_stages=5)
    _bmm_poly2_sym_kernel[g_sym](Q0, RZ, n0p1, n0p2, M=512, BM=64, EYE=n0p0, R2=Z, num_warps=4, num_stages=4)
    _bmm_axpy_sym_kernel[g_sym](Z, RZ, Q0, Q, n0q1, M=512, BM=64, EYE=n0q0, num_warps=4, num_stages=4)
    _bmm_axpy_kernel[g2048](Q, x_in, x_buf1, M=512, N=2048, BM=128, num_warps=8, num_stages=3)
    _bmm_xxt_dual_sym_kernel[g_sym](x_buf1, R, Q0, M=512, K=2048, BM=64, INV_C=1.0 / nc1, num_warps=4, num_stages=4)
    _bmm_poly2_sym_kernel[g_sym](Q0, RZ, n1p1, n1p2, M=512, BM=64, EYE=n1p0, R2=Z, num_warps=4, num_stages=4)
    _bmm_axpy_sym_kernel[g_sym](Z, RZ, Q0, Q, n1q1, M=512, BM=64, EYE=n1q0, num_warps=4, num_stages=4)
    _bmm_axpy_sym_kernel[g_sym](R, Q, R, RZ, 0.0, M=512, BM=64, num_warps=4, num_stages=4)
    _bmm_axpy_sym_kernel[g_sym](Q, RZ, Q, Q0, 0.0, M=512, BM=64, INV_C=1.0 / nc2, num_warps=4, num_stages=4)
    _bmm_poly2_sym_kernel[g_sym](Q0, RZ, n2p1, n2p2, M=512, BM=64, EYE=n2p0, R2=Z, num_warps=4, num_stages=4)
    _bmm_axpy_sym_kernel[g_sym](Z, RZ, Q0, R, n2q1, M=512, BM=64, EYE=n2q0, num_warps=4, num_stages=4)
    _bmm_axpy_sym_kernel[g_sym](R, Q, R, Z, 0.0, M=512, BM=64, num_warps=4, num_stages=4)
    _bmm_axpy_kernel[g2048](Z, x_buf1, x_buf0, M=512, N=2048, BM=128, PartColSq=part_colsq, num_warps=8, num_stages=3)
    return x_buf0


# ==============================================================================
# V4 FUSED MULTIMEM.ST WEIGHT STEPS (ZERO mlp_pub, ZERO attn_pub on Ranks 4..7 & ALL VO!)
# ==============================================================================
@triton.jit
def _pack_f32_to_v4_bf16(x, M: tl.constexpr, N8: tl.constexpr):
    """Pack (M, N8*8) fp32 into 4 x uint32 (each shape (M, N8)) via cvt.rn.bf16x2.f32."""
    c = tl.reshape(x, (M, N8, 2, 2, 2))
    b0, b1 = tl.split(c)
    a0, a2 = tl.split(b0)
    a1, a3 = tl.split(b1)
    f0, f4 = tl.split(a0)
    f1, f5 = tl.split(a1)
    f2, f6 = tl.split(a2)
    f3, f7 = tl.split(a3)
    w0 = tl.inline_asm_elementwise("cvt.rn.bf16x2.f32 $0, $2, $1;", "=r,f,f", [f0, f1], dtype=tl.uint32, is_pure=True, pack=1)
    w1 = tl.inline_asm_elementwise("cvt.rn.bf16x2.f32 $0, $2, $1;", "=r,f,f", [f2, f3], dtype=tl.uint32, is_pure=True, pack=1)
    w2 = tl.inline_asm_elementwise("cvt.rn.bf16x2.f32 $0, $2, $1;", "=r,f,f", [f4, f5], dtype=tl.uint32, is_pure=True, pack=1)
    w3 = tl.inline_asm_elementwise("cvt.rn.bf16x2.f32 $0, $2, $1;", "=r,f,f", [f6, f7], dtype=tl.uint32, is_pure=True, pack=1)
    return w0, w1, w2, w3


@triton.jit
def _bmm_vo_weight_step_fused_mm(Cur, PreL0, PreR1, Gain, W, S, McRecv, Scalars, R0: tl.constexpr, R1: tl.constexpr,
                                 PAIR: tl.constexpr, BM: tl.constexpr):
    """Unscaled polar + weight step + NVSwitch multimem.st (zero dst1 HBM round-trip)."""
    b = tl.program_id(1).to(tl.int64)
    rm, rn = _tile(tl.program_id(0), 512 // BM, BM)
    lr = tl.load(Scalars + 5)
    wd_lr = 0.0
    off, w, wn = _vo_proposal_fused(Cur, PreL0, PreR1, Gain, W, S, b, rm, rn, lr, wd_lr, R0 if b == 0 else R1, BM)
    mc = McRecv.to(tl.uint64)
    vn = tl.arange(0, BM // 8)[None, :].to(tl.uint64)
    rm_base = ((tl.program_id(0) // (512 // BM)) * BM).to(tl.uint64)
    rn_base = ((tl.program_id(0) % (512 // BM)) * BM).to(tl.uint64)
    if PAIR:
        other, o, on = _vo_proposal_fused(Cur, PreL0, PreR1, Gain, W, S, 1, rn, rm, lr, wd_lr, R1, BM)
        extra = 0.5 * ((wn - w) - tl.trans(on - o))
        wn += extra
        on -= tl.trans(extra)
        tl.store(W + other, on)
        u0, u1, u2, u3 = _pack_f32_to_v4_bf16(on, BM, BM // 8)
        addr_o = mc + (262144 + rn[:, None].to(tl.uint64) * 512 + rm_base + vn * 8) * 2
        tl.inline_asm_elementwise(
            "{multimem.st.relaxed.sys.global.v4.f32 [$1], {$2,$3,$4,$5}; mov.u32 $0, 0;}",
            "=r,l,r,r,r,r", [addr_o, u0, u1, u2, u3], dtype=tl.uint32, is_pure=False, pack=1)
    tl.store(W + off, wn)
    w0, w1, w2, w3 = _pack_f32_to_v4_bf16(wn, BM, BM // 8)
    addr = mc + (b.to(tl.uint64) * 262144 + rm[:, None].to(tl.uint64) * 512 + rn_base + vn * 8) * 2
    tl.inline_asm_elementwise(
        "{multimem.st.relaxed.sys.global.v4.f32 [$1], {$2,$3,$4,$5}; mov.u32 $0, 0;}",
        "=r,l,r,r,r,r", [addr, w0, w1, w2, w3], dtype=tl.uint32, is_pure=False, pack=1)


@triton.jit
def _qk_weight_step_mm(Polar, W, S, McRecv, GnC, HScale, AgreeGain, Rg, RgNorm, Con, R0Ptr, Scalars,
                       KEY_ONLY: tl.constexpr, N_HEADS: tl.constexpr = 8):
    """QK weight step with fused NVSwitch multimem.st directly into attn_recv[rank, 0:2]."""
    rb = tl.program_id(0)
    mat = 1 if KEY_ONLY else tl.program_id(1)
    h = rb // 8
    u_col, w_row, w_off, w, dc = _qk_rows(rb, mat, Polar, W, S, GnC, HScale, Scalars, KEY_ONLY)
    p64 = tl.arange(0, 64)
    pm = p64 < (N_HEADS * 8)
    rg_u = tl.sum(tl.load(RgNorm + mat * 128 + p64, mask=pm, other=0.0), axis=0)
    rg_g = tl.sum(tl.load(RgNorm + mat * 128 + 64 + p64, mask=pm, other=0.0), axis=0)
    rg_scale = tl.sqrt(rg_u) / tl.maximum(tl.sqrt(rg_g), 1e-10)
    hm = mat * 8 + h
    p8 = tl.arange(0, 8)
    power = tl.sum(tl.load(Con + hm * 40 + p8), axis=0)
    a_dot = tl.sum(tl.load(Con + hm * 40 + 8 + p8), axis=0)
    b_dot = tl.sum(tl.load(Con + hm * 40 + 16 + p8), axis=0)
    lr_r = tl.load(Scalars + 5) * tl.load(R0Ptr + mat)
    qk_mult = tl.load(Scalars + 7)
    # Preserve the tangent step norm after changing the radial-plane component.
    whole_axis_sq = (a_dot * a_dot) / tl.maximum(power, 1e-30)
    tangent_sq = tl.maximum(tl.sum(tl.load(Con + hm * 40 + 24 + p8), axis=0) - whole_axis_sq, 1.e-20)
    axial_sq = tl.maximum(tl.sum(tl.load(Con + hm * 40 + 32 + p8), axis=0) - whole_axis_sq, 0.0)
    rg_scale *= tl.sqrt(tangent_sq / tl.maximum(tangent_sq + (2.5 * 2.5 - 1.0) * axial_sq, 1.e-20))
    radial = -lr_r * (qk_mult * rg_scale * a_dot * 2.5 + b_dot) / tl.maximum(power, 1e-30)
    rg = tl.load(Rg + mat * 512 + w_row)
    u_adj = _plane_trust(u_col * rg[:, None], w, 1.0, 2.5)
    delta = -lr_r * (u_adj * (qk_mult * rg_scale * tl.load(AgreeGain + h)) + dc)
    wn = w + delta - radial * w
    tl.store(W + w_off, wn)
    w0, w1, w2, w3 = _pack_f32_to_v4_bf16(wn, 8, 64)
    v64 = tl.arange(0, 64)[None, :].to(tl.uint64)
    addr = McRecv.to(tl.uint64) + (mat.to(tl.uint64) * 262144 + w_row[:, None].to(tl.uint64) * 512 + v64 * 8) * 2
    tl.inline_asm_elementwise(
        "{multimem.st.relaxed.sys.global.v4.f32 [$1], {$2,$3,$4,$5}; mov.u32 $0, 0;}",
        "=r,l,r,r,r,r", [addr, w0, w1, w2, w3], dtype=tl.uint32, is_pure=False, pack=1)


# ==============================================================================
# V5 NVSWITCH MULTIMEM.LD_REDUCE MOMENTUM + LOCAL_SQ (ZERO 8-PEER UNICAST P2P!)
# ==============================================================================
@triton.jit
def _unpack_v4_bf16_to_f32_2d(r0, r1, r2, r3, M: tl.constexpr, N: tl.constexpr):
    f0 = ((r0 & 0xFFFF) << 16).to(tl.float32, bitcast=True)
    f1 = (r0 & 0xFFFF0000).to(tl.float32, bitcast=True)
    f2 = ((r1 & 0xFFFF) << 16).to(tl.float32, bitcast=True)
    f3 = (r1 & 0xFFFF0000).to(tl.float32, bitcast=True)
    f4 = ((r2 & 0xFFFF) << 16).to(tl.float32, bitcast=True)
    f5 = (r2 & 0xFFFF0000).to(tl.float32, bitcast=True)
    f6 = ((r3 & 0xFFFF) << 16).to(tl.float32, bitcast=True)
    f7 = (r3 & 0xFFFF0000).to(tl.float32, bitcast=True)
    a0 = tl.join(f0, f4); a1 = tl.join(f1, f5); a2 = tl.join(f2, f6); a3 = tl.join(f3, f7)
    return tl.reshape(tl.join(tl.join(a0, a2), tl.join(a1, a3)), (M, N))


@triton.jit
def _unpack_v4_bf16_to_f32_1d_pk(r0, r1, r2, r3, N: tl.constexpr):
    f0 = ((r0 & 0xFFFF) << 16).to(tl.float32, bitcast=True)
    f1 = (r0 & 0xFFFF0000).to(tl.float32, bitcast=True)
    f2 = ((r1 & 0xFFFF) << 16).to(tl.float32, bitcast=True)
    f3 = (r1 & 0xFFFF0000).to(tl.float32, bitcast=True)
    f4 = ((r2 & 0xFFFF) << 16).to(tl.float32, bitcast=True)
    f5 = (r2 & 0xFFFF0000).to(tl.float32, bitcast=True)
    f6 = ((r3 & 0xFFFF) << 16).to(tl.float32, bitcast=True)
    f7 = (r3 & 0xFFFF0000).to(tl.float32, bitcast=True)
    a0 = tl.join(f0, f4); a1 = tl.join(f1, f5); a2 = tl.join(f2, f6); a3 = tl.join(f3, f7)
    return tl.reshape(tl.join(tl.join(a0, a2), tl.join(a1, a3)), (N,))


@triton.jit
def _mlp_normalize_mm(M0, M1, PartSq, PartG, SqMc, AgreeEma0, AgreeEma1, AgreeGain, OutX, MARGIN: tl.constexpr, USE_AGREE: tl.constexpr = False, K_OFF: tl.constexpr = 0):
    pid = tl.program_id(0)
    k = tl.program_id(1) + K_OFF
    sq = tl.sum(tl.load(PartSq + k * 512 + tl.arange(0, 512)), axis=0)
    if pid == 0:
        if USE_AGREE:
            g_sq = tl.sum(tl.load(PartG + (k * 2 + 0) * 512 + tl.arange(0, 512)), axis=0)
            i2 = tl.arange(0, 2)
            sq2 = tl.inline_asm_elementwise(
                "{multimem.ld_reduce.relaxed.sys.global.add.f32 $0, [$1];}",
                "=f,l", [SqMc.to(tl.uint64) + i2.to(tl.uint64) * 4],
                dtype=tl.float32, is_pure=False, pack=1)
            sq_sum = tl.sum(tl.where(i2 == k, sq2, 0.0), axis=0)
            v_sq = tl.maximum(sq_sum - 0.125 * g_sq, 0.0) * (8.0 / 7.0)
            rho = tl.sqrt(tl.maximum(1.0 - v_sq / (g_sq + 1e-30), 0.04))
            ema_ptr = AgreeEma0 if k == 0 else AgreeEma1
            ema = tl.load(ema_ptr)
            ema_new = tl.where(g_sq > 0.0, tl.where(ema > 0.0, 0.96 * ema + 0.04 * rho, rho), ema).to(tl.float32)
            gain = tl.where(g_sq > 0.0, tl.minimum(tl.maximum(rho / tl.maximum(ema_new, 1e-6), 0.75), 1.30), 1.0).to(tl.float32)
            tl.store(ema_ptr, ema_new)
            tl.store(AgreeGain + k, gain)
        else:
            tl.store(AgreeGain + k, tl.full((), 1.0, dtype=tl.float32))
    inv = 1.0 / (MARGIN * tl.sqrt(sq) + 1e-6)
    rm, rn = _tile(pid, 32, 64)
    if k == 0:
        tile = tl.load(M0 + rn[:, None].to(tl.int64) * 512 + rm[None, :])
        val = (tl.trans(tile) * inv).to(tl.float16)
    else:
        tile = tl.load(M1 + rm[:, None].to(tl.int64) * 2048 + rn[None, :])
        val = (tile * inv).to(tl.float16)
    tl.store(OutX + k.to(tl.int64) * (512 * 2048) + rm[:, None].to(tl.int64) * 2048 + rn[None, :], val)


@triton.jit
def _attn_normalize_mm(M, PartSq, PartG, SqMc, AgreeEma, AgreeGain, OutX,
                       MARGIN: tl.constexpr, ROWS: tl.constexpr, NP: tl.constexpr, N_SQ: tl.constexpr, USE_AGREE: tl.constexpr = False):
    bid = tl.program_id(0)
    k = tl.program_id(1)
    sq = tl.sum(tl.load(PartSq + k * NP + tl.arange(0, NP)), axis=0)
    if bid == 0:
        if USE_AGREE:
            g_sq = tl.sum(tl.load(PartG + (k * 2 + 0) * NP + tl.arange(0, NP)), axis=0)
            isq = tl.arange(0, N_SQ)
            sq_vec = tl.inline_asm_elementwise(
                "{multimem.ld_reduce.relaxed.sys.global.add.f32 $0, [$1];}",
                "=f,l", [SqMc.to(tl.uint64) + isq.to(tl.uint64) * 4],
                dtype=tl.float32, is_pure=False, pack=1)
            sq_sum = tl.sum(tl.where(isq == k, sq_vec, 0.0), axis=0)
            v_sq = tl.maximum(sq_sum - 0.125 * g_sq, 0.0) * (8.0 / 7.0)
            rho = tl.sqrt(tl.maximum(1.0 - v_sq / (g_sq + 1e-30), 0.04))
            ema_ptr = AgreeEma + k
            ema = tl.load(ema_ptr)
            ema_new = tl.where(g_sq > 0.0, tl.where(ema > 0.0, 0.96 * ema + 0.04 * rho, rho), ema).to(tl.float32)
            gain = tl.where(g_sq > 0.0, tl.minimum(tl.maximum(rho / tl.maximum(ema_new, 1e-6), 0.75), 1.30), 1.0).to(tl.float32)
            tl.store(ema_ptr, ema_new)
            tl.store(AgreeGain + k, gain)
        else:
            tl.store(AgreeGain + k, tl.full((), 1.0, dtype=tl.float32))
    inv = 1.0 / (MARGIN * tl.sqrt(sq) + 1e-6)
    offs = k.to(tl.int64) * (ROWS * 512) + bid.to(tl.int64) * 2048 + tl.arange(0, 2048)
    m = tl.load(M + offs)
    tl.store(OutX + offs, (m * inv).to(tl.float16))


# === Multimem-fused ANVIL update kernels ===


@triton.jit
def _bmm_axpy_mlp_final_k(A, B, Out, M: tl.constexpr, N: tl.constexpr, BM: tl.constexpr, PartColSq=None,
                          TRANS_B0: tl.constexpr = False, Normalized=None):
    """Exact _bmm_axpy_kernel with optional TRANS_B0=True: stores b=0 directly as (2048, 512) row-major!"""
    pid = tl.program_id(0)
    b = tl.program_id(1).to(tl.int64)
    rm, rn = _tile(pid, N // BM, BM)
    acc = _mm_tile(A, B, b, rm, rn, M, N, BM)
    if Normalized is not None:
        x = tl.load(Normalized + b * (M * N) + rm[:, None] * N + rn[None, :])
        acc -= 0.9 * x.to(tl.float32)
    val = acc.to(tl.float16)
    if TRANS_B0 and b == 0:
        tl.store(Out + rn[:, None] * M + rm[None, :], tl.trans(val))
    else:
        tl.store(Out + b * (M * N) + rm[:, None] * N + rn[None, :], val)
    if PartColSq is not None:
        vf = val.to(tl.float32)
        pm = pid // (N // BM)
        tl.store(PartColSq + (b * (M // BM) + pm) * N + rn, tl.sum(vf * vf, axis=0))


def _mlp_polar_trans0(x_in, R, Z, Q0, Q, RZ, x_buf0, x_buf1, part_colsq=None):
    """Pure-Gram 3-step centered-nonic polar (13 GEMMs) for rectangular (b, 512, 2048)."""
    g_sym, g2048 = (36, x_in.shape[0]), ((512 // 128) * (2048 // 128), x_in.shape[0])
    (nc0, n0q0, n0q1, n0p0, n0p1, n0p2), (nc1, n1q0, n1q1, n1p0, n1p1, n1p2), (nc2, n2q0, n2q1, n2p0, n2p1, n2p2) = NONIC3_STEPS
    _bmm_xxt_sym_kernel[g_sym](x_in, Q0, M=512, K=2048, BM=64, INV_C=1.0 / nc0, num_warps=4, num_stages=5)
    _bmm_poly2_sym_kernel[g_sym](Q0, RZ, n0p1, n0p2, M=512, BM=64, EYE=n0p0, R2=Z, num_warps=4, num_stages=4)
    _bmm_axpy_sym_kernel[g_sym](Z, RZ, Q0, Q, n0q1, M=512, BM=64, EYE=n0q0, num_warps=4, num_stages=4)
    _bmm_axpy_kernel[g2048](Q, x_in, x_buf1, M=512, N=2048, BM=128, num_warps=8, num_stages=3)
    _bmm_xxt_dual_sym_kernel[g_sym](x_buf1, R, Q0, M=512, K=2048, BM=64, INV_C=1.0 / nc1, num_warps=4, num_stages=4)
    _bmm_poly2_sym_kernel[g_sym](Q0, RZ, n1p1, n1p2, M=512, BM=64, EYE=n1p0, R2=Z, num_warps=4, num_stages=4)
    _bmm_axpy_sym_kernel[g_sym](Z, RZ, Q0, Q, n1q1, M=512, BM=64, EYE=n1q0, num_warps=4, num_stages=4)
    _bmm_axpy_sym_kernel[g_sym](R, Q, R, RZ, 0.0, M=512, BM=64, num_warps=4, num_stages=4)
    _bmm_axpy_sym_kernel[g_sym](Q, RZ, Q, Q0, 0.0, M=512, BM=64, INV_C=1.0 / nc2, num_warps=4, num_stages=4)
    _bmm_poly2_sym_kernel[g_sym](Q0, RZ, n2p1, n2p2, M=512, BM=64, EYE=n2p0, R2=Z, num_warps=4, num_stages=4)
    _bmm_axpy_sym_kernel[g_sym](Z, RZ, Q0, R, n2q1, M=512, BM=64, EYE=n2q0, num_warps=4, num_stages=4)
    _bmm_axpy_sym_kernel[g_sym](R, Q, R, Z, 0.0, M=512, BM=64, num_warps=4, num_stages=4)
    _bmm_axpy_mlp_final_k[g2048](Z, x_buf1, x_buf0, M=512, N=2048, BM=128, PartColSq=part_colsq, Normalized=x_in, TRANS_B0=True, num_warps=8, num_stages=3)
    return x_buf0


def _mlp_polar_writer1(x_in, R, Z, Q0, Q, RZ, x_buf0, x_buf1, part_colsq=None):
    """Pure-Gram 3-step centered-nonic polar (13 GEMMs) for single writer matrix (1, 512, 2048)."""
    g_sym, g2048 = (36, x_in.shape[0]), ((512 // 128) * (2048 // 128), x_in.shape[0])
    (nc0, n0q0, n0q1, n0p0, n0p1, n0p2), (nc1, n1q0, n1q1, n1p0, n1p1, n1p2), (nc2, n2q0, n2q1, n2p0, n2p1, n2p2) = NONIC3_STEPS
    _bmm_xxt_sym_kernel[g_sym](x_in, Q0, M=512, K=2048, BM=64, INV_C=1.0 / nc0, num_warps=4, num_stages=5)
    _bmm_poly2_sym_kernel[g_sym](Q0, RZ, n0p1, n0p2, M=512, BM=64, EYE=n0p0, R2=Z, num_warps=4, num_stages=4)
    _bmm_axpy_sym_kernel[g_sym](Z, RZ, Q0, Q, n0q1, M=512, BM=64, EYE=n0q0, num_warps=4, num_stages=4)
    _bmm_axpy_kernel[g2048](Q, x_in, x_buf1, M=512, N=2048, BM=128, num_warps=8, num_stages=3)
    _bmm_xxt_dual_sym_kernel[g_sym](x_buf1, R, Q0, M=512, K=2048, BM=64, INV_C=1.0 / nc1, num_warps=4, num_stages=4)
    _bmm_poly2_sym_kernel[g_sym](Q0, RZ, n1p1, n1p2, M=512, BM=64, EYE=n1p0, R2=Z, num_warps=4, num_stages=4)
    _bmm_axpy_sym_kernel[g_sym](Z, RZ, Q0, Q, n1q1, M=512, BM=64, EYE=n1q0, num_warps=4, num_stages=4)
    _bmm_axpy_sym_kernel[g_sym](R, Q, R, RZ, 0.0, M=512, BM=64, num_warps=4, num_stages=4)
    _bmm_axpy_sym_kernel[g_sym](Q, RZ, Q, Q0, 0.0, M=512, BM=64, INV_C=1.0 / nc2, num_warps=4, num_stages=4)
    _bmm_poly2_sym_kernel[g_sym](Q0, RZ, n2p1, n2p2, M=512, BM=64, EYE=n2p0, R2=Z, num_warps=4, num_stages=4)
    _bmm_axpy_sym_kernel[g_sym](Z, RZ, Q0, R, n2q1, M=512, BM=64, EYE=n2q0, num_warps=4, num_stages=4)
    _bmm_axpy_sym_kernel[g_sym](R, Q, R, Z, 0.0, M=512, BM=64, num_warps=4, num_stages=4)
    _bmm_axpy_mlp_final_k[g2048](Z, x_buf1, x_buf0, M=512, N=2048, BM=128, PartColSq=part_colsq, Normalized=x_in, TRANS_B0=False, num_warps=8, num_stages=3)
    return x_buf0


@triton.jit
def _mlp_ws_coalesced_k(
    Polar, Gain, NormParts, AgreeGain, W0, S0, McRecv0, W1, S1, McRecv1,
    OutWeightNorms, K1NormParts, Alpha, Scalars,
    K1NormPartsBf, CtaAmax, RrLocal,
    R0: tl.constexpr, R1: tl.constexpr,
    POLAR0_TRANS: tl.constexpr, SPLIT_D: tl.constexpr, BH1: tl.constexpr, BD1: tl.constexpr,
    PairAxis=None, R0_CHUNK: tl.constexpr = 2, K_OFF: tl.constexpr = 0, FIXED_ALPHA: tl.constexpr = False, WD_MULT_FC: tl.constexpr = 1.0, WD_MULT_PROJ: tl.constexpr = 1.0,
    EMIT_META: tl.constexpr = True, HALF_BLK0: tl.constexpr = False,
):
    """100% coalesced zero-spill _mlp_weight_step_mm!
    grid = (128, 2):
      k=0 (128 CTAs): each CTA processes 16 rows x 512 cols (1024-byte contiguous multimem.st!).
                      If POLAR0_TRANS=True, Polar[0] is already (2048,512) -> ZERO transpose, 1 row/iter!
                      If POLAR0_TRANS=False, reads Polar[0] as 16 rows x 512 in 8 iterations of 64 columns.
      k=1 (128 CTAs): SPLIT_D * (2048 // BH1) = 128 CTAs! (e.g. SPLIT_D=8, BH1=128 -> 8*16=128 CTAs; or SPLIT_D=4, BH1=64 -> 4*32=128 CTAs).
                      Each CTA processes (512 // SPLIT_D) rows in chunks of BD1 x BH1 -> 256B coalesced multimem.st!
                      Writes partial w_sq to K1NormParts[sd, h] (reduced by tiny 16-CTA kernel, bit-exact!)."""
    pid = tl.program_id(0)
    k = tl.program_id(1) + K_OFF
    lr = tl.load(Scalars + 5)
    wd = tl.load(Scalars + 6)
    p64 = tl.arange(0, 64)
    u_sum = tl.sum(tl.load(NormParts + k * 2 * 64 + p64), axis=0)
    g_sum = tl.sum(tl.load(NormParts + (k * 2 + 1) * 64 + p64), axis=0)
    u_norm = tl.sqrt(u_sum * 512.0)
    u_norm = u_norm / (1.0 - 0.9 / (512.0 ** 0.5))
    g_norm = tl.maximum(tl.sqrt(g_sum * 512.0), 1e-10)
    ratio = R0 if k == 0 else R1
    lr_r = lr * ratio
    wd_m = WD_MULT_FC if k == 0 else WD_MULT_PROJ
    wd_lr = wd * lr * wd_m
    scale_base = (u_norm / g_norm) * tl.load(AgreeGain + k)

    if k == 0:
        if HALF_BLK0:
            if pid >= 32:
                h0z = pid * 16 + tl.arange(0, 16)
                tl.store(OutWeightNorms + h0z, tl.zeros((16,), dtype=tl.float32))
                if EMIT_META:
                    tl.store(RrLocal + h0z, tl.full((16,), 1.0e-20, dtype=tl.float32))
                    tl.store(CtaAmax + pid, tl.full((), 1.0e-12, dtype=tl.float32))
                return
        mc0 = McRecv0.to(tl.uint64)
        if POLAR0_TRANS:
            c512 = tl.arange(0, 512)[None, :]
            v64 = tl.arange(0, 64)[None, :].to(tl.uint64)
            mx0 = tl.full((), 1.0e-12, dtype=tl.float32)
            for i0 in range(0, 16, R0_CHUNK):
                h0t = pid * 16 + i0 + tl.arange(0, R0_CHUNK)
                sc0t = tl.load(Gain + h0t) * scale_base
                al0t = tl.load(Alpha + h0t)
                off0t = h0t[:, None].to(tl.int64) * 512 + c512
                u0t = tl.load(Polar + off0t).to(tl.float32)
                w0t = tl.load(W0 + off0t)
                if wd_lr != 0.0:
                    sl0t = tl.load(S0 + off0t)
                    dc0t = tl.where(sl0t * w0t >= 0.0, w0t * wd_lr, 0.0)
                    wn0t = (w0t - lr_r * (u0t * sc0t[:, None] + dc0t)) * al0t[:, None]
                else:
                    wn0t = (w0t - lr_r * (u0t * sc0t[:, None])) * al0t[:, None]
                tl.store(W0 + off0t, wn0t)
                p0a, p0b, p0c, p0d = _pack_f32_to_v4_bf16(wn0t, R0_CHUNK, 64)
                addr0t = mc0 + (h0t[:, None].to(tl.uint64) * 512 + v64 * 8) * 2
                tl.inline_asm_elementwise(
                    "{multimem.st.relaxed.sys.global.v4.f32 [$1], {$2,$3,$4,$5}; mov.u32 $0, 0;}",
                    "=r,l,r,r,r,r", [addr0t, p0a, p0b, p0c, p0d], dtype=tl.uint32, is_pure=False, pack=1)
                tl.store(OutWeightNorms + h0t, tl.sqrt(tl.sum(wn0t * wn0t, axis=1)))
                if EMIT_META:
                    wn0_bf = wn0t.to(tl.bfloat16).to(tl.float32)
                    mx0 = tl.maximum(mx0, tl.max(tl.abs(wn0_bf)))
                    tl.store(RrLocal + h0t, tl.maximum(tl.sum(wn0_bf * wn0_bf, axis=1), 1.0e-20))
            if EMIT_META:
                tl.store(CtaAmax + pid, mx0)
        else:
            h0 = pid * 16 + tl.arange(0, 16)
            sc0 = tl.load(Gain + h0) * scale_base
            al0 = tl.load(Alpha + h0)
            wsq0 = tl.zeros((16,), dtype=tl.float32)
            v8 = tl.arange(0, 8)[None, :].to(tl.uint64)
            h64 = h0[:, None].to(tl.uint64)
            for d0 in range(0, 512, 64):
                dd0 = d0 + tl.arange(0, 64)
                u0 = tl.trans(tl.load(Polar + dd0[:, None].to(tl.int64) * 2048 + h0[None, :]).to(tl.float32))
                off0 = h0[:, None].to(tl.int64) * 512 + dd0[None, :]
                w0f = tl.load(W0 + off0)
                if wd_lr != 0.0:
                    sl0 = tl.load(S0 + off0)
                    dc0 = tl.where(sl0 * w0f >= 0.0, w0f * wd_lr, 0.0)
                    wn0 = (w0f - lr_r * (u0 * sc0[:, None] + dc0)) * al0[:, None]
                else:
                    wn0 = (w0f - lr_r * (u0 * sc0[:, None])) * al0[:, None]
                tl.store(W0 + off0, wn0)
                q0a, q0b, q0c, q0d = _pack_f32_to_v4_bf16(wn0, 16, 8)
                addr0 = mc0 + (h64 * 512 + d0 + v8 * 8) * 2
                tl.inline_asm_elementwise(
                    "{multimem.st.relaxed.sys.global.v4.f32 [$1], {$2,$3,$4,$5}; mov.u32 $0, 0;}",
                    "=r,l,r,r,r,r", [addr0, q0a, q0b, q0c, q0d], dtype=tl.uint32, is_pure=False, pack=1)
                wsq0 += tl.sum(wn0 * wn0, axis=1)
            tl.store(OutWeightNorms + h0, tl.sqrt(wsq0))
    else:
        n_h = 2048 // BH1
        sd = pid // n_h
        hb = pid % n_h
        h1 = hb * BH1 + tl.arange(0, BH1)
        if HALF_BLK0:
            if hb * BH1 >= 512:
                tl.store(K1NormParts + sd.to(tl.int64) * 2048 + h1, tl.zeros((BH1,), dtype=tl.float32))
                if EMIT_META:
                    tl.store(K1NormPartsBf + sd.to(tl.int64) * 2048 + h1, tl.zeros((BH1,), dtype=tl.float32))
                    tl.store(CtaAmax + 128 + pid, tl.full((), 1.0e-12, dtype=tl.float32))
                return
        sc1 = tl.load(Gain + 2048 + h1) * scale_base
        if FIXED_ALPHA:
            inv_a2 = tl.full((BH1,), 1.0, dtype=tl.float32)
        else:
            al1 = tl.load(Alpha + h1)
            inv_a2 = 1.0 / (al1 * al1)
        mc1 = McRecv1.to(tl.uint64)
        v_n = tl.arange(0, BH1 // 8)[None, :].to(tl.uint64)
        h_base = (hb * BH1).to(tl.uint64)
        p_base = Polar + (0 if K_OFF == 1 else (512 * 2048))
        d_chunk: tl.constexpr = 512 // SPLIT_D
        d_start = sd * d_chunk
        wsq1 = tl.zeros((BH1,), dtype=tl.float32)
        wsq1_bf = tl.zeros((BH1,), dtype=tl.float32)
        mx1 = tl.full((), 1.0e-12, dtype=tl.float32)
        for di in range(0, d_chunk, BD1):
            d1 = d_start + di + tl.arange(0, BD1)
            off1 = d1[:, None].to(tl.int64) * 2048 + h1[None, :]
            u1 = tl.load(p_base + off1).to(tl.float32)
            w1f = tl.load(W1 + off1)
            if wd_lr != 0.0:
                sl1 = tl.load(S1 + off1)
                dc1 = tl.where(sl1 * w1f >= 0.0, w1f * wd_lr, 0.0)
                wn1 = (w1f - lr_r * (u1 * sc1[None, :] + dc1)) * inv_a2[None, :]
            else:
                wn1 = (w1f - lr_r * (u1 * sc1[None, :])) * inv_a2[None, :]
            if PairAxis is not None:
                axis1 = tl.load(PairAxis + d1)[:, None]
                prod1 = tl.inline_asm_elementwise(
                    "mul.rn.f32 $0, $1, $2;", "=f,f,f", [wn1, axis1], dtype=tl.float32, is_pure=True, pack=1)
                both1 = tl.sum(tl.reshape(prod1, (BD1 // 2, 2, BH1)), axis=1)
                wn1 = tl.reshape(tl.broadcast_to(both1[:, None, :], (BD1 // 2, 2, BH1)), (BD1, BH1)) * axis1
            tl.store(W1 + off1, wn1)
            p1a, p1b, p1c, p1d = _pack_f32_to_v4_bf16(wn1, BD1, BH1 // 8)
            addr1 = mc1 + (d1[:, None].to(tl.uint64) * 2048 + h_base + v_n * 8) * 2
            tl.inline_asm_elementwise(
                "{multimem.st.relaxed.sys.global.v4.f32 [$1], {$2,$3,$4,$5}; mov.u32 $0, 0;}",
                "=r,l,r,r,r,r", [addr1, p1a, p1b, p1c, p1d], dtype=tl.uint32, is_pure=False, pack=1)
            wsq1 += tl.sum(wn1 * wn1, axis=0)
            if EMIT_META:
                wn1_bf = wn1.to(tl.bfloat16).to(tl.float32)
                if HALF_BLK0:
                    mx1 = tl.maximum(mx1, tl.max(tl.where(h1[None, :] < 1024, tl.abs(wn1_bf), 0.0)))
                else:
                    mx1 = tl.maximum(mx1, tl.max(tl.abs(wn1_bf)))
                wsq1_bf += tl.sum(wn1_bf * wn1_bf, axis=0)
        tl.store(K1NormParts + sd.to(tl.int64) * 2048 + h1, wsq1)
        if EMIT_META:
            tl.store(K1NormPartsBf + sd.to(tl.int64) * 2048 + h1, wsq1_bf)
            tl.store(CtaAmax + 128 + pid, mx1)


@triton.jit
def _mlp_k1_norm_reduce_k(
    K1NormParts, OutWeightNorms,
    K1NormPartsBf, CtaAmax, RrLocal, AmaxLocalSelf,
    AmaxMc, RrMc, WcpMc,
    SPLIT_D: tl.constexpr,
    PUB_AMAX: tl.constexpr = False, PUB_RR: tl.constexpr = False, PUB_WCP: tl.constexpr = False,
    K_OFF: tl.constexpr = 0,
):
    """16-CTA x 1-warp (num_warps=1 -> 32 threads x v4.f32 = 128 f32/CTA, ZERO dup multimem.st!)."""
    pid = tl.program_id(0)
    h = pid * 128 + tl.arange(0, 128)
    s = tl.zeros((128,), dtype=tl.float32)
    for sd in tl.static_range(SPLIT_D):
        s += tl.load(K1NormParts + sd * 2048 + h)
    tl.store(OutWeightNorms + 2048 + h, tl.sqrt(s))
    lane = tl.arange(0, 32).to(tl.uint64)
    if PUB_WCP:
        sbf = tl.zeros((128,), dtype=tl.float32)
        for sd in tl.static_range(SPLIT_D):
            sbf += tl.load(K1NormPartsBf + sd * 2048 + h)
        p_even, p_odd = tl.split(tl.reshape(sbf, (32, 2, 2)))
        w0, w2 = tl.split(p_even)
        w1, w3 = tl.split(p_odd)
        addr_w = WcpMc.to(tl.uint64) + (pid.to(tl.uint64) * 32 + lane) * 16
        tl.inline_asm_elementwise(
            "{multimem.st.relaxed.sys.global.v4.f32 [$1], {$2,$3,$4,$5}; mov.u32 $0, 0;}",
            "=r,l,f,f,f,f", [addr_w, w0, w1, w2, w3], dtype=tl.uint32, is_pure=False, pack=1)
    if PUB_RR:
        rr = tl.load(RrLocal + h)
        r_even, r_odd = tl.split(tl.reshape(rr, (32, 2, 2)))
        u0, u2 = tl.split(r_even)
        u1, u3 = tl.split(r_odd)
        addr_r = RrMc.to(tl.uint64) + (pid.to(tl.uint64) * 32 + lane) * 16
        tl.inline_asm_elementwise(
            "{multimem.st.relaxed.sys.global.v4.f32 [$1], {$2,$3,$4,$5}; mov.u32 $0, 0;}",
            "=r,l,f,f,f,f", [addr_r, u0, u1, u2, u3], dtype=tl.uint32, is_pure=False, pack=1)
    if PUB_AMAX and pid == 0:
        idx128 = tl.arange(0, 128)
        mx_cp = tl.max(tl.load(CtaAmax + 128 + idx128), axis=0)
        b_cp = mx_cp.to(tl.uint32, bitcast=True)
        if K_OFF == 0:
            mx_fc = tl.max(tl.load(CtaAmax + idx128), axis=0)
            b_fc = mx_fc.to(tl.uint32, bitcast=True)
        else:
            b_fc = tl.load(AmaxLocalSelf + 1).to(tl.uint32, bitcast=True)
        z0 = tl.full((), 0, dtype=tl.uint32)
        addr_a = AmaxMc.to(tl.uint64)
        tl.inline_asm_elementwise(
            "{.reg .u32 tid; .reg .pred pt; mov.u32 tid, %tid.x; setp.ne.u32 pt, tid, 0; @pt bra DONE_AM; "
            "multimem.st.relaxed.sys.global.v4.f32 [$1], {$2,$3,$4,$5}; DONE_AM: mov.u32 $0, 0;}",
            "=r,l,r,r,r,r", [addr_a, b_cp, b_fc, z0, z0], dtype=tl.uint32, is_pure=False, pack=1)


@triton.jit
def _spectral_momentum(beta, fast, gain):
    delay = beta * fast / (1.0 - fast)
    edge = 1.0 - (2.0 * beta * fast) / (1.0 + fast)
    c = 0.5 * (1.0 - gain * edge)
    pole = (delay - c) / (delay + c)
    weight = 2.0 * delay * c / (delay - c)
    return weight, pole


@triton.jit
def _attn_momentum_mm_loop512(WireMc, F, S, M, PartSq, PartG, Scalars, RowEnergy, ROWS: tl.constexpr, CHUNKS: tl.constexpr, USE_AGREE: tl.constexpr = False):
    """Zero-spill _attn_momentum_mm with compact per-row innovation-energy EMA clipping and dead-S skip when wd==0."""
    bid = tl.program_id(0)
    k = tl.program_id(1)
    cols = tl.arange(0, 512)
    v64 = tl.arange(0, 64).to(tl.uint64)
    mc = WireMc.to(tl.uint64)
    beta = tl.load(Scalars)
    fbeta = tl.load(Scalars + 1)
    if ROWS == 512:
        gain = tl.where(k == 0, 0.25, 0.75)
        beta, fbeta = _spectral_momentum(beta, fbeta, gain)
    sbeta = tl.load(Scalars + 2)
    decay = tl.load(Scalars + 6) != 0.0 if ROWS == 128 else False
    part_g = tl.zeros((), dtype=tl.float32)
    part_sq = tl.zeros((), dtype=tl.float32)
    for i in range(CHUNKS):
        ridx = bid * CHUNKS + i
        if ROWS == 512:
            mat = k
            row = ridx
        else:
            mat = ridx // 64
            row = k * 64 + (ridx % 64)
        offs = mat.to(tl.int64) * 262144 + row.to(tl.int64) * 512 + cols
        addr = mc + (mat.to(tl.uint64) * 262144 + row.to(tl.uint64) * 512 + v64 * 8) * 2
        r0, r1, r2, r3 = tl.inline_asm_elementwise(
            "{multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {$0,$1,$2,$3}, [$4];}",
            "=r,=r,=r,=r,l", [addr],
            dtype=(tl.uint32, tl.uint32, tl.uint32, tl.uint32), is_pure=False, pack=1)
        g = _unpack_v4_bf16_to_f32_1d_pk(r0, r1, r2, r3, 512)
        if USE_AGREE:
            part_g += tl.sum(g * g, axis=0)
        f = tl.load(F + offs)
        r = g - f
        en = tl.sum(r * r, axis=0)
        re_idx = mat * 512 + row
        prev = tl.load(RowEnergy + re_idx)
        upd = tl.where(prev > 0.0, prev + 0.05 * (en - prev), en)
        tl.store(RowEnergy + re_idx, upd)
        clip = tl.where(prev > 0.0, tl.minimum(1.0, tl.sqrt(4.0 * prev / tl.maximum(en, 1e-30))), 1.0)
        eff = r * clip
        g_eff = f + eff
        fn = f + (1.0 - fbeta) * eff
        m = g_eff + beta * (fn - g_eff)
        tl.store(F + offs, fn)
        if decay:
            s_val = tl.load(S + offs)
            tl.store(S + offs, s_val + (1.0 - sbeta) * (g_eff - s_val))
        m_row = k * ROWS + ridx
        tl.store(M + m_row.to(tl.int64) * 512 + cols, m)
        part_sq += tl.sum(m * m, axis=0)
    np_ = ROWS // CHUNKS
    if USE_AGREE:
        tl.store(PartG + (k * 2 + 0) * np_ + bid, part_g)
    tl.store(PartSq + k * np_ + bid, part_sq)


@triton.jit
def _mlp_momentum_mm_nospill_k(
    WireMc, F0, S0, M0, F1, S1, M1, Alpha, PartSq, PartG, Scalars, RowEnergy,
    UNITS: tl.constexpr, CHUNKS: tl.constexpr, USE_AGREE: tl.constexpr = False,
    K_OFF: tl.constexpr = 0, FIXED_ALPHA: tl.constexpr = False,
):
    bid = tl.program_id(0)
    k = tl.program_id(1) + K_OFF
    np_: tl.constexpr = 2048 // CHUNKS
    mc = WireMc.to(tl.uint64)
    c512 = tl.arange(0, 512)
    v64 = tl.arange(0, 64).to(tl.uint64)
    beta = tl.load(Scalars)
    fbeta = tl.load(Scalars + 1)
    sbeta = tl.load(Scalars + 2)
    decay = tl.load(Scalars + 6) != 0.0
    part_g = tl.zeros((), dtype=tl.float32)
    part_sq = tl.zeros((), dtype=tl.float32)
    if k == 0:
        for i in range(CHUNKS):
            row = bid * CHUNKS + i
            offs0 = row.to(tl.int64) * 512 + c512
            inv_a0 = 1.0 / tl.load(Alpha + row)
            if UNITS < 2048 and row >= UNITS:
                g0 = tl.zeros((512,), dtype=tl.float32)
            else:
                addr0 = mc + (row.to(tl.uint64) * 512 + v64 * 8) * 2
                ma0, ma1, ma2, ma3 = tl.inline_asm_elementwise(
                    "{multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {$0,$1,$2,$3}, [$4];}",
                    "=r,=r,=r,=r,l", [addr0],
                    dtype=(tl.uint32, tl.uint32, tl.uint32, tl.uint32), is_pure=False, pack=1)
                g0 = _unpack_v4_bf16_to_f32_1d_pk(ma0, ma1, ma2, ma3, 512)
            if USE_AGREE:
                part_g += tl.sum(g0 * g0, axis=0)
            f0 = tl.load(F0 + offs0) * inv_a0
            r0_d = g0 - f0
            en0 = tl.sum(r0_d * r0_d, axis=0)
            prev0 = tl.load(RowEnergy + row) * (inv_a0 * inv_a0)
            upd0 = tl.where(prev0 > 0.0, prev0 + 0.25 * (en0 - prev0), en0)
            tl.store(RowEnergy + row, upd0)
            clip0 = tl.where(prev0 > 0.0, tl.minimum(1.0, tl.sqrt(4.0 * prev0 / tl.maximum(en0, 1e-30))), 1.0)
            eff0 = r0_d * clip0
            g_eff0 = f0 + eff0
            fn0 = f0 + (1.0 - fbeta) * eff0
            m0 = g_eff0 + beta * (fn0 - g_eff0)
            tl.store(F0 + offs0, fn0)
            if decay:
                s0 = tl.load(S0 + offs0) * inv_a0
                tl.store(S0 + offs0, s0 + (1.0 - sbeta) * (g_eff0 - s0))
            tl.store(M0 + offs0, m0)
            part_sq += tl.sum(m0 * m0, axis=0)
    else:
        for i in range(CHUNKS):
            cidx = bid * CHUNKS + i
            row1 = cidx // 4
            col_off = (cidx % 4) * 512
            cols1 = col_off + c512
            offs1 = row1.to(tl.int64) * 2048 + cols1
            if FIXED_ALPHA:
                a1_sq = tl.full((512,), 1.0, dtype=tl.float32)
            else:
                a1 = tl.load(Alpha + cols1)
                a1_sq = a1 * a1
            if UNITS < 2048 and col_off >= UNITS:
                g1 = tl.zeros((512,), dtype=tl.float32)
            else:
                p_base = (UNITS * 512 + row1.to(tl.int64) * UNITS + col_off).to(tl.uint64)
                valid_v = v64 * 8 + col_off < UNITS
                vec = tl.where(valid_v, v64, 0) if UNITS % 512 else v64
                addr1 = mc + (p_base + vec * 8) * 2
                mb0, mb1, mb2, mb3 = tl.inline_asm_elementwise(
                    "{multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {$0,$1,$2,$3}, [$4];}",
                    "=r,=r,=r,=r,l", [addr1],
                    dtype=(tl.uint32, tl.uint32, tl.uint32, tl.uint32), is_pure=False, pack=1)
                g1 = _unpack_v4_bf16_to_f32_1d_pk(mb0, mb1, mb2, mb3, 512)
                if UNITS % 512:
                    g1 = tl.where(cols1 < UNITS, g1, 0.0)
            if USE_AGREE:
                part_g += tl.sum(g1 * g1, axis=0)
            f1 = tl.load(F1 + offs1) * a1_sq
            r1_d = g1 - f1
            en1 = tl.sum(r1_d * r1_d, axis=0)
            prev1 = tl.load(RowEnergy + 2048 + cidx)
            upd1 = tl.where(prev1 > 0.0, prev1 + 0.05 * (en1 - prev1), en1)
            tl.store(RowEnergy + 2048 + cidx, upd1)
            clip1 = tl.where(prev1 > 0.0, tl.minimum(1.0, tl.sqrt(4.0 * prev1 / tl.maximum(en1, 1e-30))), 1.0)
            eff1 = r1_d * clip1
            g_eff1 = f1 + eff1
            fn1 = f1 + (1.0 - fbeta) * eff1
            m1 = g_eff1 + beta * (fn1 - g_eff1)
            tl.store(F1 + offs1, fn1)
            if decay:
                s1 = tl.load(S1 + offs1) * a1_sq
                tl.store(S1 + offs1, s1 + (1.0 - sbeta) * (g_eff1 - s1))
            tl.store(M1 + offs1, m1)
            part_sq += tl.sum(m1 * m1, axis=0)
    tl.store(PartSq + k * np_ + bid, part_sq)
    if USE_AGREE:
        tl.store(PartG + (k * 2 + 0) * np_ + bid, part_g)


def _ensure_anvil_scratch(device):
    if 'anvil_scratch' not in _SCRATCH:
        _SCRATCH['anvil_scratch'] = (
            torch.empty((8, 2048), device=device, dtype=torch.float32),
            torch.empty((2, 512), device=device, dtype=torch.float32),
            torch.empty((4, 512), device=device, dtype=torch.float32),
            torch.empty((8, 64), device=device, dtype=torch.float32),
            torch.empty((16, 64), device=device, dtype=torch.float32),
        )
        _SCRATCH['mlp_meta_scratch'] = (
            torch.empty((8, 2048), device=device, dtype=torch.float32),
            torch.empty((2, 128), device=device, dtype=torch.float32),
            torch.empty((2048,), device=device, dtype=torch.float32),
        )
    return _SCRATCH['anvil_scratch']


def run_mlp_anvil_v5(wire_mc: int, sq_mc: int, units: int, w0, w1, mc_recv0: int, mc_recv1: int, f0, f1, s0, s1,
                     agree_ema0, agree_ema1, gauge_alpha, e0, e1, out_norms, scalars, r0: float, r1: float,
                     margin: float, writer_axis=None, row_energy=None, cut_symm=None):
    x_polar, m0_buf, m1_buf, part_sq, part_gv, agree_gain, gain_buf, norm_parts, part_colsq = _SCRATCH['mlp']
    _mlp_momentum_mm_nospill_k[(512, 2)](
        wire_mc, f0, s0, m0_buf, f1, s1, m1_buf, gauge_alpha, part_sq, part_gv, scalars, row_energy,
        UNITS=units, CHUNKS=4, num_warps=2)
    _mlp_normalize_mm[((512 // 64) * (2048 // 64), 2)](
        m0_buf, m1_buf, part_sq, part_gv, sq_mc, agree_ema0, agree_ema1, agree_gain, x_polar, MARGIN=margin, num_warps=4)
    k1np, _, _, _, _ = _ensure_anvil_scratch(w0.device)
    k1np_bf, cta_amax, rr_local = _SCRATCH['mlp_meta_scratch']
    p_out = _mlp_polar_trans0(x_polar, *_SCRATCH['mlp_polar'], part_colsq=part_colsq)
    _mlp_lane_gain_from_parts[(2048 // 32, 2)](
        part_colsq, e0, e1, gain_buf, norm_parts, out_norms, gauge_alpha, scalars,
        KAPPA=(2.0 ** 0.5) * (r0 / r1), num_warps=4)
    emit_meta = (cut_symm is not None)
    _mlp_ws_coalesced_k[(128, 2)](
        p_out, gain_buf, norm_parts, agree_gain, w0, s0, mc_recv0, w1, s1, mc_recv1,
        out_norms, k1np, gauge_alpha, scalars, k1np_bf, cta_amax, rr_local,
        R0=r0, R1=r1, POLAR0_TRANS=True, SPLIT_D=8, BH1=128, BD1=8, PairAxis=writer_axis, R0_CHUNK=2,
        WD_MULT_FC=1.5, WD_MULT_PROJ=3.0, EMIT_META=emit_meta, HALF_BLK0=(units < 2048), num_warps=2)
    _mlp_k1_norm_reduce_k[(16,)](
        k1np, out_norms, k1np_bf, cta_amax, rr_local,
        cut_symm.mlp_amax_v4[cut_symm.rank] if emit_meta else out_norms,
        cut_symm.mlp_amax_mc_self if emit_meta else 0,
        cut_symm.mlp_rr_mc_self if emit_meta else 0,
        cut_symm.mlp_wcp_mc_self if emit_meta else 0,
        SPLIT_D=8, PUB_AMAX=emit_meta,
        PUB_RR=(emit_meta and bool(cut_symm.mlp_rr_mc_self)),
        PUB_WCP=(emit_meta and bool(cut_symm.mlp_wcp_mc_self)),
        K_OFF=0, num_warps=1)


def run_mlp_writer_only_v5(wire_mc: int, sq_mc: int, units: int, w0, w1, mc_recv0: int, mc_recv1: int, f0, f1, s0, s1,
                           agree_ema0, agree_ema1, gauge_alpha, e0, e1, out_norms, scalars, r0: float, r1: float,
                           margin: float, writer_axis=None, row_energy=None, cut_symm=None):
    """1-matrix (c_proj ONLY) MLP ANVIL update: half polar FLOPs, zero c_fc traffic, fixed gauge alpha=1."""
    x_polar, m0_buf, m1_buf, part_sq, part_gv, agree_gain, gain_buf, norm_parts, part_colsq = _SCRATCH['mlp']
    _mlp_momentum_mm_nospill_k[(512, 1)](
        wire_mc, f0, s0, m0_buf, f1, s1, m1_buf, gauge_alpha, part_sq, part_gv, scalars, row_energy,
        UNITS=units, CHUNKS=4, K_OFF=1, FIXED_ALPHA=True, num_warps=2)
    _mlp_normalize_mm[((512 // 64) * (2048 // 64), 1)](
        m0_buf, m1_buf, part_sq, part_gv, sq_mc, agree_ema0, agree_ema1, agree_gain, x_polar,
        MARGIN=margin, K_OFF=1, num_warps=4)
    k1np, _, _, _, _ = _ensure_anvil_scratch(w0.device)
    k1np_bf, cta_amax, rr_local = _SCRATCH['mlp_meta_scratch']
    R, Z, Q0, Q, RZ, x_buf0, x_buf1 = _SCRATCH['mlp_polar']
    x_w = x_polar[1:2]
    p_out = _mlp_polar_writer1(x_w, R[:1], Z[:1], Q0[:1], Q[:1], RZ[:1], x_buf0[:1], x_buf1[:1], part_colsq=part_colsq[:1])
    _mlp_lane_gain_from_parts[(2048 // 32, 1)](
        part_colsq[:1], e0, e1, gain_buf, norm_parts, out_norms, gauge_alpha, scalars,
        KAPPA=(2.0 ** 0.5) * (r0 / r1), K_OFF=1, num_warps=4)
    emit_meta = (cut_symm is not None)
    _mlp_ws_coalesced_k[(128, 1)](
        p_out, gain_buf, norm_parts, agree_gain, w0, s0, mc_recv0, w1, s1, mc_recv1,
        out_norms, k1np, gauge_alpha, scalars, k1np_bf, cta_amax, rr_local,
        R0=r0, R1=r1, POLAR0_TRANS=False, SPLIT_D=8, BH1=128, BD1=8, PairAxis=writer_axis, R0_CHUNK=2,
        K_OFF=1, FIXED_ALPHA=True, EMIT_META=emit_meta, HALF_BLK0=False, num_warps=2)
    _mlp_k1_norm_reduce_k[(16,)](
        k1np, out_norms, k1np_bf, cta_amax, rr_local,
        cut_symm.mlp_amax_v4[cut_symm.rank] if emit_meta else out_norms,
        cut_symm.mlp_amax_mc_self if emit_meta else 0,
        0,
        cut_symm.mlp_wcp_mc_self if emit_meta else 0,
        SPLIT_D=8, PUB_AMAX=emit_meta, PUB_RR=False,
        PUB_WCP=(emit_meta and bool(cut_symm.mlp_wcp_mc_self)),
        K_OFF=1, num_warps=1)


def run_vo_anvil_v5(wire_mc: int, sq_mc: int, w1, mc_recv: int, f1, sl1, agree_ema1, vo_precond, scalars,
                    r0: float, r1: float, margin: float, pair_steps, row_energy=None):
    x_polar, s, p, q, buf0, buf1, vo_gram, m_buf, part_sq, part_gv, agree_gain, psq64 = _SCRATCH['vo']
    pre_r1, pre_l0 = vo_precond[1], vo_precond[2]
    _, vo_sq512, vo_gv512, _, _ = _ensure_anvil_scratch(w1.device)
    _attn_momentum_mm_loop512[(512, 2)](wire_mc, f1, sl1, m_buf, vo_sq512, vo_gv512, scalars, row_energy, ROWS=512, CHUNKS=1, num_warps=2)
    _vo_pre_polar_norm_fused_k[(64, 2)](pre_r1, pre_l0, m_buf, vo_sq512, agree_gain, x_polar, psq64,
                                        MARGIN=margin, BM=64, num_warps=4, num_stages=3)
    cur = _polar512(x_polar, s, p, q, buf0, buf1, gram_buf=vo_gram, deflate_eta=1.0,
                    pre_psq=psq64, pre_target=1.0 / margin)
    if pair_steps:
        _bmm_vo_weight_step_fused_mm[(256, 1)](
            cur, pre_l0, pre_r1, agree_gain, w1, sl1, mc_recv, scalars, R0=r0, R1=r1, PAIR=True, BM=32,
            num_warps=4, num_stages=4)
    else:
        _bmm_vo_weight_step_fused_mm[(64, 2)](
            cur, pre_l0, pre_r1, agree_gain, w1, sl1, mc_recv, scalars, R0=r0, R1=r1, PAIR=False, BM=64,
            num_warps=8, num_stages=3)



def run_qk_anvil_v5(wire_mc: int, sq_mc: int, w0, mc_recv: int, f0, sl0, agree_ema0, ec0, r0_ptr, rg0, scalars, margin: float, row_energy=None, n_heads: int = 8, lag_factor=None):
    x_polar, p_out, s0_buf, m_head, part_sq, part_gv, agree_gain, gnc, hscale, rg_norm, con = _SCRATCH['qk']
    _, _, _, qk_sq64, qk_gv64 = _ensure_anvil_scratch(w0.device)
    _attn_momentum_mm_loop512[(64, n_heads)](wire_mc, f0, sl0, m_head, qk_sq64, qk_gv64, scalars, row_energy, ROWS=128, CHUNKS=2, num_warps=2)
    _attn_normalize_mm[(32, n_heads)](m_head, qk_sq64, qk_gv64, sq_mc, agree_ema0, agree_gain, x_polar,
                                      MARGIN=margin, ROWS=128, NP=64, N_SQ=n_heads, num_warps=4)
    _qk_polar_metric_fused(x_polar[:n_heads], p_out[:n_heads], lag_factor, ec0, gnc, hscale, deflate_eta=1.0)
    _qk_step_sums[(n_heads * 8, 2)](p_out, w0, sl0, gnc, hscale, agree_gain, rg0, rg_norm, con, scalars, KEY_ONLY=False, num_warps=4)
    _qk_weight_step_mm[(n_heads * 8, 2)](p_out, w0, sl0, mc_recv, gnc, hscale, agree_gain, rg0, rg_norm, con, r0_ptr, scalars, KEY_ONLY=False, N_HEADS=n_heads, num_warps=4)


@triton.jit
def _paired_rows(rb, mat, Polar, W, S, GnC, HScale, Scalars, KEY_ONLY: tl.constexpr, SYM44: tl.constexpr = False):
    h = rb // 8
    h_scale = tl.load(HScale + h)
    col = tl.arange(0, 512)
    sc_c = tl.load(GnC + h * 512 + col) * h_scale
    local_r = (rb % 8) * 4 + tl.arange(0, 8) % 4 + 32 * (tl.arange(0, 8) // 4)
    if KEY_ONLY:
        p_off = h.to(tl.int64) * 32768 + local_r[:, None].to(tl.int64) * 512 + col[None, :]
    else:
        p_row = mat * 64 + local_r
        p_off = h.to(tl.int64) * 65536 + p_row[:, None].to(tl.int64) * 512 + col[None, :]
    u_col = tl.load(Polar + p_off).to(tl.float32) * sc_c[None, :]
    w_row = h * (256 if SYM44 else 128) + local_r
    w_off = mat.to(tl.int64) * 262144 + w_row[:, None].to(tl.int64) * 512 + col[None, :]
    w = tl.load(W + w_off)
    wd_lr = tl.load(Scalars + 6) * tl.load(Scalars + 5)
    if wd_lr != 0.0:
        sl = tl.load(S + w_off)
        dc = tl.where(sl * w >= 0.0, w * wd_lr, 0.0)
    else:
        dc = tl.zeros((8, 512), dtype=tl.float32)
    return u_col, w_row, w_off, w, dc


@triton.jit
def _paired_step_sums(Polar, W, S, GnC, HScale, AgreeGain, Rg, RgNorm, Con, Scalars, KEY_ONLY: tl.constexpr, SYM44: tl.constexpr = False):
    rb = tl.program_id(0)
    mat = 1 if KEY_ONLY else tl.program_id(1)
    h = rb // 8
    sub = rb % 8
    u_col, w_row, _, w, dc = _paired_rows(rb, mat, Polar, W, S, GnC, HScale, Scalars, KEY_ONLY, SYM44)
    lm0 = tl.sum(u_col * u_col, axis=1) * (1.0 / 512.0)
    rg = tl.load(Rg + mat * 512 + w_row)
    tl.store(RgNorm + mat * 128 + rb, tl.sum(lm0, axis=0))
    tl.store(RgNorm + mat * 128 + 64 + rb, tl.sum(lm0 * rg * rg, axis=0))
    ag = tl.load(AgreeGain + h)
    p_part = tl.sum(tl.sum(w * w, axis=1), axis=0)
    v = u_col * (rg * ag)[:, None]
    a_part = tl.sum(tl.sum(v * w, axis=1), axis=0)
    e_part = tl.sum(tl.sum(v * v, axis=1), axis=0)
    plane_sq = tl.sum(tl.reshape(tl.sum(w * w, axis=1), (2, 4)), axis=0)
    plane_dot = tl.sum(tl.reshape(tl.sum(v * w, axis=1), (2, 4)), axis=0)
    axial = tl.sum(plane_dot * plane_dot / tl.maximum(plane_sq, 1.e-20), axis=0)
    b_part = tl.sum(tl.sum(dc * w, axis=1), axis=0)
    hm = mat * 8 + h
    tl.store(Con + hm * 40 + sub, p_part)
    tl.store(Con + hm * 40 + 8 + sub, a_part)
    tl.store(Con + hm * 40 + 16 + sub, b_part)
    tl.store(Con + hm * 40 + 24 + sub, e_part)
    tl.store(Con + hm * 40 + 32 + sub, axial)


@triton.jit
def _paired_momentum_mm(WireMc, F, S, M, PartSq, PartG, Scalars, RowEnergy, ROWS: tl.constexpr, USE_AGREE: tl.constexpr = False, SYM44: tl.constexpr = False):
    """V5 paired Attn momentum with compact per-row innovation-energy EMA clipping and dead-S skip when wd==0."""
    bid = tl.program_id(0)
    k = tl.program_id(1)
    if ROWS == 512:
        mat = k
        rows = bid * 4 + tl.arange(0, 4)
        wire_rows = rows
    else:
        mat = bid // 16
        rows = k * (256 if SYM44 else 128) + (bid % 16) * 4 + tl.arange(0, 4)
        wire_rows = k * 64 + (bid % 16) * 4 + tl.arange(0, 4)
    cols = tl.arange(0, 512)
    offs = mat.to(tl.int64) * 262144 + rows[:, None].to(tl.int64) * 512 + cols[None, :]
    v64 = tl.arange(0, 64).to(tl.uint64)
    addr = WireMc.to(tl.uint64) + (mat.to(tl.uint64) * 262144 + wire_rows[:, None].to(tl.uint64) * 512 + v64[None, :] * 8) * 2
    r0, r1, r2, r3 = tl.inline_asm_elementwise(
        "{multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {$0,$1,$2,$3}, [$4];}",
        "=r,=r,=r,=r,l", [addr],
        dtype=(tl.uint32, tl.uint32, tl.uint32, tl.uint32), is_pure=False, pack=1)
    g = _unpack_v4_bf16_to_f32_2d(r0, r1, r2, r3, 4, 512)
    if USE_AGREE:
        part_g = tl.sum(tl.sum(g * g, axis=1), axis=0)
        tl.store(PartG + (k * 2 + 0) * (ROWS // 4) + bid, part_g)
    beta = tl.load(Scalars)
    fbeta = tl.load(Scalars + 1)
    sbeta = tl.load(Scalars + 2)
    decay = tl.load(Scalars + 6) != 0.0
    f = tl.load(F + offs)
    r = g - f
    en = tl.sum(r * r, axis=1)
    re_idx = mat * 512 + rows
    prev = tl.load(RowEnergy + re_idx)
    upd = tl.where(prev > 0.0, prev + 0.05 * (en - prev), en)
    tl.store(RowEnergy + re_idx, upd)
    clip = tl.where(prev > 0.0, tl.minimum(1.0, tl.sqrt(4.0 * prev / tl.maximum(en, 1e-30))), 1.0)
    eff = r * clip[:, None]
    g_eff = f + eff
    fn = f + (1.0 - fbeta) * eff
    m = g_eff + beta * (fn - g_eff)
    tl.store(F + offs, fn)
    if decay:
        s_val = tl.load(S + offs)
        tl.store(S + offs, s_val + (1.0 - sbeta) * (g_eff - s_val))
    m_rows = k * ROWS + bid * 4 + tl.arange(0, 4)
    tl.store(M + m_rows[:, None].to(tl.int64) * 512 + cols[None, :], m)
    tl.store(PartSq + k * (ROWS // 4) + bid, tl.sum(tl.sum(m * m, axis=1), axis=0))


@triton.jit
def _paired_weight_mm(Polar, W, S, McRecv, GnC, HScale, AgreeGain, Rg, RgNorm, Con, R0Ptr, Scalars,
                       KEY_ONLY: tl.constexpr, GROUPS: tl.constexpr = 3, SYM44: tl.constexpr = False):
    """QK weight step with fused NVSwitch multimem.st directly into attn_recv[rank, 0:2]."""
    rb = tl.program_id(0)
    mat = 1 if KEY_ONLY else tl.program_id(1)
    h = rb // 8
    u_col, w_row, w_off, w, dc = _paired_rows(rb, mat, Polar, W, S, GnC, HScale, Scalars, KEY_ONLY, SYM44)
    p64 = tl.arange(0, 32)
    N_RG: tl.constexpr = GROUPS * 8
    rg_u = tl.sum(tl.load(RgNorm + mat * 128 + p64, p64 < N_RG, 0.), axis=0)
    rg_g = tl.sum(tl.load(RgNorm + mat * 128 + 64 + p64, p64 < N_RG, 0.), axis=0)
    rg_scale = tl.sqrt(rg_u) / tl.maximum(tl.sqrt(rg_g), 1e-10)
    hm = mat * 8 + h
    p8 = tl.arange(0, 8)
    power = tl.sum(tl.load(Con + hm * 40 + p8), axis=0)
    a_dot = tl.sum(tl.load(Con + hm * 40 + 8 + p8), axis=0)
    b_dot = tl.sum(tl.load(Con + hm * 40 + 16 + p8), axis=0)
    lr_r = tl.load(Scalars + 5) * tl.load(R0Ptr + mat)
    power_ratio: tl.constexpr = 2.0 ** (2.0 * (0.5))
    pair_rate: tl.constexpr = ((GROUPS + 1.0) / (GROUPS - 1.0 + 2.0 * power_ratio)) ** 0.5
    route_rate = 1.0 if SYM44 else tl.where(h == GROUPS - 1, pair_rate * (power_ratio ** 0.5), pair_rate)
    qk_mult = tl.load(Scalars + 7) * route_rate
    # Preserve the tangent step norm after changing the radial-plane component.
    whole_axis_sq = (a_dot * a_dot) / tl.maximum(power, 1e-30)
    tangent_sq = tl.maximum(tl.sum(tl.load(Con + hm * 40 + 24 + p8), axis=0) - whole_axis_sq, 1.e-20)
    axial_sq = tl.maximum(tl.sum(tl.load(Con + hm * 40 + 32 + p8), axis=0) - whole_axis_sq, 0.0)
    rg_scale *= tl.sqrt(tangent_sq / tl.maximum(tangent_sq + (2.5 * 2.5 - 1.0) * axial_sq, 1.e-20))
    radial = -lr_r * (qk_mult * rg_scale * a_dot * 2.5 + b_dot) / tl.maximum(power, 1e-30)
    rg = tl.load(Rg + mat * 512 + w_row)
    u_adj = _plane_trust(u_col * rg[:, None], w, 1.0, 2.5)
    delta = -lr_r * (u_adj * (qk_mult * rg_scale * tl.load(AgreeGain + h)) + dc)
    wn = w + delta - radial * w
    tl.store(W + w_off, wn);tl.store(W + w_off + 32768, wn)
    if SYM44 or (h == (GROUPS - 1)):
        tl.store(W+w_off+65536,wn);tl.store(W+w_off+98304,wn)

    w0, w1, w2, w3 = _pack_f32_to_v4_bf16(wn, 8, 64)
    v64 = tl.arange(0, 64)[None, :].to(tl.uint64)
    addr = McRecv.to(tl.uint64) + (mat.to(tl.uint64) * 262144 + w_row[:, None].to(tl.uint64) * 512 + v64 * 8) * 2
    tl.inline_asm_elementwise(
        "{multimem.st.relaxed.sys.global.v4.f32 [$1], {$2,$3,$4,$5}; mov.u32 $0, 0;}",
        "=r,l,r,r,r,r", [addr, w0, w1, w2, w3], dtype=tl.uint32, is_pure=False, pack=1)


    tl.inline_asm_elementwise(
        "{multimem.st.relaxed.sys.global.v4.f32 [$1], {$2,$3,$4,$5}; mov.u32 $0, 0;}",
        "=r,l,r,r,r,r", [addr + 65536, w0, w1, w2, w3], dtype=tl.uint32, is_pure=False, pack=1)


    if SYM44 or (h == (GROUPS - 1)):
        tl.inline_asm_elementwise(
            "{multimem.st.relaxed.sys.global.v4.f32 [$1], {$2,$3,$4,$5}; mov.u32 $0, 0;}",
            "=r,l,r,r,r,r", [addr + 131072, w0, w1, w2, w3], dtype=tl.uint32, is_pure=False, pack=1)
        tl.inline_asm_elementwise(
            "{multimem.st.relaxed.sys.global.v4.f32 [$1], {$2,$3,$4,$5}; mov.u32 $0, 0;}",
            "=r,l,r,r,r,r", [addr + 196608, w0, w1, w2, w3], dtype=tl.uint32, is_pure=False, pack=1)


def paired_qk_v5(wire_mc: int, sq_mc: int, w0, mc_recv: int, f0, sl0, agree_ema0, ec0, r0_ptr, rg0, scalars, margin: float, row_energy=None, scratch=None, groups: int = 3, lag_factor=None, sym44: bool = False):
    x_polar, p_out, s0_buf, m_head, part_sq, part_gv, agree_gain, gnc, hscale, rg_norm, con = _SCRATCH['qk'] if scratch is None else scratch
    x_polar=x_polar[:groups];p_out=p_out[:groups];s0_buf=s0_buf[:groups]
    _paired_momentum_mm[(32, groups)](wire_mc, f0, sl0, m_head, part_sq, part_gv, scalars, row_energy, ROWS=128, SYM44=sym44, num_warps=4)
    _attn_normalize_mm[(32, groups)](m_head, part_sq, part_gv, sq_mc, agree_ema0, agree_gain, x_polar,
                                     MARGIN=margin, ROWS=128, NP=32, N_SQ=4, num_warps=4)
    _qk_polar_metric_fused(x_polar, p_out, lag_factor, ec0, gnc, hscale, deflate_eta=1.0)
    _paired_step_sums[(groups * 8, 2)](p_out, w0, sl0, gnc, hscale, agree_gain, rg0, rg_norm, con, scalars, KEY_ONLY=False, SYM44=sym44, num_warps=4)
    _paired_weight_mm[(groups * 8, 2)](p_out, w0, sl0, mc_recv, gnc, hscale, agree_gain, rg0, rg_norm, con, r0_ptr, scalars, KEY_ONLY=False, GROUPS=groups, SYM44=sym44, num_warps=4)


