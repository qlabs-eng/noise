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
def _qk_polar_fused_gluon(
    x_desc, POut, EC, GnC, HScale, Scalars,
    M: gl.constexpr, num_warps: gl.constexpr, FUSE_GAIN: gl.constexpr,
    Q0A: gl.constexpr, Q0B: gl.constexpr, Q0C: gl.constexpr,
    Q1A: gl.constexpr, Q1B: gl.constexpr, Q1C: gl.constexpr,
    N0IC: gl.constexpr, N0Q0: gl.constexpr, N0Q1: gl.constexpr,
    N0P0: gl.constexpr, N0P1: gl.constexpr, N0P2: gl.constexpr,
    N1IC: gl.constexpr, N1Q0: gl.constexpr, N1Q1: gl.constexpr,
    N1P0: gl.constexpr, N1P1: gl.constexpr, N1P2: gl.constexpr,
):
    """Fused on-chip 4-step polar map for one head (M x 512, M in {64, 128}) in FP16.
    Executes the exact two-quintic + two-nonic FP16 iteration path on-chip via Hopper TMA/WGMMA."""
    s_lay: gl.constexpr = gl.NVMMASharedLayout.get_default_for([M, M], gl.float16)
    x_sm = gl.allocate_shared_memory(gl.float16, [4, M, 128], x_desc.layout)
    a_sm = gl.allocate_shared_memory(gl.float16, [M, M], s_lay)
    b_sm = gl.allocate_shared_memory(gl.float16, [M, M], s_lay)
    bar = gl.allocate_shared_memory(gl.int64, [1, 1], mbarrier.MBarrierLayout())

    head = gl.program_id(0)
    r0 = head * M
    mbarrier.init(bar.index(0), count=1)
    mbarrier.expect(bar.index(0), 4 * M * 128 * 2)
    for j in gl.static_range(4):
        tma.async_copy_global_to_shared(x_desc, [r0, j * 128], bar.index(0), x_sm.index(j))
    mbarrier.wait(bar.index(0), 0)
    mbarrier.invalidate(bar.index(0))

    mma_s: gl.constexpr = gl.NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=[num_warps, 1], instr_shape=[16, M, 16])
    mma_x: gl.constexpr = gl.NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=[num_warps, 1], instr_shape=[16, 128, 16])
    st_lay: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [num_warps, 1], [1, 0])

    rm_s = gl.arange(0, M, gl.SliceLayout(1, mma_s))
    rn_s = gl.arange(0, M, gl.SliceLayout(0, mma_s))
    eye_s = (rm_s[:, None] == rn_s[None, :]).to(gl.float32)
    zero_s = gl.zeros([M, M], gl.float32, mma_s)
    zero_x = gl.zeros([M, 128], gl.float32, mma_x)

    # Two quintic steps (direct axpy with FP16 intermediate rounding)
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

    # Two nonic steps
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

        if step == 0:
            for j in gl.static_range(4):
                xj = warpgroup_mma(a_sm, x_sm.index(j), zero_x, use_acc=False, is_async=True)
                xj = warpgroup_mma_wait(0, deps=[xj])
                gl.thread_barrier()
                x_sm.index(j).store(xj.to(gl.float16))
            fence_async_shared()
            gl.thread_barrier()
        else:
            rm_st = gl.arange(0, M, gl.SliceLayout(1, st_lay))
            rn_st = gl.arange(0, 128, gl.SliceLayout(0, st_lay))
            out_base = head.to(gl.int64) * (M * 512) + rm_st[:, None].to(gl.int64) * 512
            if FUSE_GAIN:
                lane_beta = gl.load(Scalars + 4)
                for j in gl.static_range(4):
                    xj = warpgroup_mma(a_sm, x_sm.index(j), zero_x, use_acc=False, is_async=True)
                    xj = warpgroup_mma_wait(0, deps=[xj])
                    xj_st = gl.convert_layout(xj.to(gl.float16), st_lay)
                    c = j * 128 + rn_st
                    gl.store(POut + out_base + c[None, :], xj_st)
                    u_f32 = xj_st.to(gl.float32)
                    lm = gl.sum(u_f32 * u_f32, axis=0) * (1.0 / 128.0)
                    ec_off = head.to(gl.int64) * 512 + c
                    ec = gl.load(EC + ec_off)
                    en = ec + (1.0 - lane_beta) * (lm - ec)
                    gl.store(EC + ec_off, en)
                    gn = gl.rsqrt(gl.maximum(en, 1e-10))
                    gl.store(GnC + ec_off, gn)
                    part_u = gl.sum(lm, axis=0)
                    part_g = gl.sum(lm * gn * gn, axis=0)
                    u_sum = part_u if j == 0 else u_sum + part_u  # noqa: F821
                    g_sum = part_g if j == 0 else g_sum + part_g  # noqa: F821
                gl.store(HScale + head, gl.sqrt(u_sum) / gl.maximum(gl.sqrt(g_sum), 1e-10))
            else:
                for j in gl.static_range(4):
                    xj = warpgroup_mma(a_sm, x_sm.index(j), zero_x, use_acc=False, is_async=True)
                    xj = warpgroup_mma_wait(0, deps=[xj])
                    xj_st = gl.convert_layout(xj.to(gl.float16), st_lay)
                    gl.store(POut + out_base + (j * 128 + rn_st)[None, :], xj_st)


@triton.jit
def _bmm_xxt_sym_kernel(X, Out, M: tl.constexpr, K: tl.constexpr, BM: tl.constexpr, INV_C: tl.constexpr = 0.0):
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
                         EYE: tl.constexpr = 0.0, INV_C: tl.constexpr = 0.0):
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
                val = (EYE * eye + ALPHA * c_tile + ab).to(tl.float16)
            else:
                val = (ALPHA * c_tile + ab).to(tl.float16)
        else:
            val = (ALPHA * c_tile + ab).to(tl.float16)
    else:
        val = ab.to(tl.float16)
    tl.store(Out + off, val)
    if pm != pn:
        tl.store(Out + base + rn[:, None] * M + rm[None, :], tl.trans(val))


@triton.jit
def _bmm_axpy_kernel(A, B, Out, M: tl.constexpr, N: tl.constexpr, BM: tl.constexpr, ALPHA: tl.constexpr = 0.0,
                     PartSq=None, PartColSq=None):
    pid = tl.program_id(0)
    b = tl.program_id(1).to(tl.int64)
    rm, rn = _tile(pid, N // BM, BM)
    acc = _mm_tile(A, B, b, rm, rn, M, N, BM)
    out_off = b * (M * N) + rm[:, None] * N + rn[None, :]
    if ALPHA != 0.0:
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


_LAY_128x128_F16 = gl.NVMMASharedLayout.get_default_for([128, 128], gl.float16)


def _qk_polar_fused(x_in, p_out, ec=None, gnc=None, hscale=None, scalars=None):
    b, m, k = x_in.shape
    assert m in (64, 128) and k == 512 and x_in.is_contiguous() and p_out.is_contiguous()
    x_lay = _LAY_128x128_F16 if m == 128 else _LAY_64x128_F16
    x_desc = TensorDescriptor.from_tensor(x_in.view(b * m, 512), [m, 128], x_lay)
    nw = 8 if m == 128 else 4
    fuse_gain = ec is not None
    (q0a, q0b, q0c), (q1a, q1b, q1c) = QUINTIC_STEPS
    (n0c, n0q0, n0q1, n0p0, n0p1, n0p2), (n1c, n1q0, n1q1, n1p0, n1p1, n1p2) = NONIC_STEPS
    _qk_polar_fused_gluon[(b,)](
        x_desc, p_out,
        p_out if ec is None else ec,
        p_out if gnc is None else gnc,
        p_out if hscale is None else hscale,
        p_out if scalars is None else scalars,
        M=m, num_warps=nw, FUSE_GAIN=fuse_gain,
        Q0A=q0a, Q0B=q0b, Q0C=q0c, Q1A=q1a, Q1B=q1b, Q1C=q1c,
        N0IC=1.0 / n0c, N0Q0=n0q0, N0Q1=n0q1, N0P0=n0p0, N0P1=n0p1, N0P2=n0p2,
        N1IC=1.0 / n1c, N1Q0=n1q0, N1Q1=n1q1, N1P0=n1p0, N1P1=n1p1, N1P2=n1p2,
    )
    return p_out


@triton.jit
def _sum_shards(G, offs, SENDER_STRIDE: tl.constexpr, mask=True):
    """The eight ranks' bf16 gradient shards at offs, summed in fp32, and the sum of their squares."""
    g = tl.zeros(offs.shape, dtype=tl.float32)
    sq = tl.zeros(offs.shape, dtype=tl.float32)
    for sender in tl.static_range(8):
        xk = tl.load(G + sender * SENDER_STRIDE + offs, mask=mask, other=0, eviction_policy='evict_first').to(tl.float32)
        g += xk
        sq += xk * xk
    return g, sq


@triton.jit
def _clip(r, f, s, Scalars):
    """Limit the full row innovation at twice its estimated noise norm."""
    fast_beta = tl.load(Scalars + 1)
    slow_beta = tl.load(Scalars + 2)
    separation = f - s
    ref_sq = tl.sum(separation * separation, axis=-1, keep_dims=True)
    ratio_sq = ((1.0 + slow_beta) * (1.0 - fast_beta * slow_beta)) / ((fast_beta - slow_beta) * (fast_beta - slow_beta))
    energy = tl.sum(r * r, axis=-1, keep_dims=True)
    scale = tl.where(ref_sq > 0.0, tl.minimum(1.0, tl.sqrt(4.0 * ratio_sq * ref_sq / tl.maximum(energy, 1e-30))), 1.0)
    return scale * r


@triton.jit
def _average(f, s, r_eff, Scalars):
    """With g' = f + r_eff, the fast average plus the scaled innovation."""
    beta = tl.load(Scalars + 0)
    fbeta = tl.load(Scalars + 1)
    sbeta = tl.load(Scalars + 2)
    wt = tl.load(Scalars + 3)
    g_eff = f + r_eff
    fn = f + (1.0 - fbeta) * r_eff
    sn = s + (1.0 - sbeta) * (g_eff - s)
    mix = wt * fn + (1.0 - wt) * sn
    return fn, sn, g_eff + beta * (mix - g_eff)


@triton.jit
def _agree_gain(PartGV, k, Ema, AgreeGain, NP: tl.constexpr):
    """Matrix (or head) k's cross-rank coherence rho and scalar step gain."""
    p = tl.arange(0, NP)
    g_sq = tl.sum(tl.load(PartGV + (k * 2 + 0) * NP + p), axis=0)
    v_sq = tl.sum(tl.load(PartGV + (k * 2 + 1) * NP + p), axis=0)
    rho = tl.sqrt(tl.maximum(1.0 - v_sq / (g_sq + 1e-30), 0.04))
    ema = tl.load(Ema)
    ema_new = tl.where(g_sq > 0.0, tl.where(ema > 0.0, 0.96 * ema + 0.04 * rho, rho), ema).to(tl.float32)
    gain = tl.where(g_sq > 0.0, tl.minimum(tl.maximum(rho / tl.maximum(ema_new, 1e-6), 0.75), 1.30),
                    1.0).to(tl.float32)
    tl.store(Ema, ema_new)
    tl.store(AgreeGain + k, gain)


@triton.jit
def _mlp_momentum(G0, F0, S0, M0, G1, F1, S1, M1, Alpha, PartSq, PartGV, Scalars,
                  SENDER_STRIDE: tl.constexpr, UNITS: tl.constexpr):
    """Update both MLP momentum matrices from the sum and variance of eight gradient shards."""
    bid = tl.program_id(0)
    k = tl.program_id(1)
    if k == 0:
        rows = bid * 4 + tl.arange(0, 4)
        offs0 = rows[:, None].to(tl.int64) * 512 + tl.arange(0, 512)[None, :]
        inv_a0 = 1.0 / tl.load(Alpha + rows)
        g0, sq0 = _sum_shards(G0, offs0, SENDER_STRIDE, rows[:, None] < UNITS if UNITS < 2048 else True)
        part_g = tl.sum(tl.sum(g0 * g0, axis=1), axis=0)
        part_v = tl.maximum(tl.sum(tl.sum(sq0, axis=1), axis=0) - 0.125 * part_g, 0.0) * (8.0 / 7.0)
        f0 = tl.load(F0 + offs0) * inv_a0[:, None]
        s0 = tl.load(S0 + offs0) * inv_a0[:, None]
        r0 = g0 - f0
        effective0 = _clip(r0, f0, s0, Scalars)
        fn0, sn0, m0 = _average(f0, s0, effective0, Scalars)
        tl.store(F0 + offs0, fn0)
        tl.store(S0 + offs0, sn0)
        tl.store(M0 + offs0, m0)
        part_sq = tl.sum(tl.sum(m0 * m0, axis=1), axis=0)
    else:
        cols1 = tl.arange(0, 2048)
        offs1 = bid.to(tl.int64) * 2048 + cols1
        a1 = tl.load(Alpha + cols1)
        a1_sq = a1 * a1
        g1, sq1 = _sum_shards(G1, bid.to(tl.int64) * UNITS + cols1, SENDER_STRIDE, cols1 < UNITS if UNITS < 2048 else True)
        part_g = tl.sum(g1 * g1, axis=0)
        part_v = tl.maximum(tl.sum(sq1, axis=0) - 0.125 * part_g, 0.0) * (8.0 / 7.0)
        f1 = tl.load(F1 + offs1) * a1_sq
        s1 = tl.load(S1 + offs1) * a1_sq
        r1 = g1 - f1
        effective1 = _clip(r1, f1, s1, Scalars)
        fn1, sn1, m1 = _average(f1, s1, effective1, Scalars)
        tl.store(F1 + offs1, fn1)
        tl.store(S1 + offs1, sn1)
        tl.store(M1 + offs1, m1)
        part_sq = tl.sum(m1 * m1, axis=0)
    tl.store(PartSq + k * 512 + bid, part_sq)
    tl.store(PartGV + (k * 2 + 0) * 512 + bid, part_g)
    tl.store(PartGV + (k * 2 + 1) * 512 + bid, part_v)


@triton.jit
def _mlp_normalize(M0, M1, PartSq, PartGV, AgreeEma0, AgreeEma1, AgreeGain, OutX, MARGIN: tl.constexpr):
    """m / (MARGIN * its Frobenius norm + 1e-6) in fp16, (2, 512, 2048): c_fc's transposed."""
    pid = tl.program_id(0)
    k = tl.program_id(1)
    sq = tl.sum(tl.load(PartSq + k * 512 + tl.arange(0, 512)), axis=0)
    if pid == 0:
        ema_ptr = AgreeEma0 if k == 0 else AgreeEma1
        _agree_gain(PartGV, k, ema_ptr, AgreeGain, 512)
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
def _mlp_lane_gain_from_parts(PartColSq, E0, E1, OutGain, OutNorms, OutWeightNorms, Alpha, Scalars, KAPPA: tl.constexpr):
    """Compute MLP lane gains by reducing (2, 4, 2048) partial column squares."""
    pid = tl.program_id(0)
    k = tl.program_id(1)
    lane_beta = tl.load(Scalars + 4)
    h = pid * 32 + tl.arange(0, 32)
    acc = tl.zeros((32,), dtype=tl.float32)
    base = PartColSq + k.to(tl.int64) * (4 * 2048)
    for r in tl.static_range(4):
        acc += tl.load(base + r * 2048 + h)
    lm = acc * (1.0 / 512.0)
    e_ptr = E0 if k == 0 else E1
    e = tl.load(e_ptr + h)
    en = e + (1.0 - lane_beta) * (lm - e)
    tl.store(e_ptr + h, en)
    en_c = tl.maximum(en, 1e-6)
    g = tl.rsqrt(en_c) * tl.rsqrt(tl.sqrt(en_c))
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


@triton.jit
def _mlp_weight_step(Polar, Gain, NormParts, AgreeGain, W0, S0, Send0, W1, S1, Send1, OutWeightNorms, Alpha,
                     Scalars, R0: tl.constexpr, R1: tl.constexpr, PairAxis=None, Recv0=None, Recv1=None):
    pid = tl.program_id(0)
    k = tl.program_id(1)
    lr = tl.load(Scalars + 5)
    wd = tl.load(Scalars + 6)
    p64 = tl.arange(0, 64)
    u_sum = tl.sum(tl.load(NormParts + k * 2 * 64 + p64), axis=0)
    g_sum = tl.sum(tl.load(NormParts + (k * 2 + 1) * 64 + p64), axis=0)
    u_norm = tl.sqrt(u_sum * 512.0)
    g_norm = tl.maximum(tl.sqrt(g_sum * 512.0), 1e-10)
    ratio = R0 if k == 0 else R1
    lr_r = lr * ratio
    wd_lr = wd * lr
    h = pid * 32 + tl.arange(0, 32)
    sc = tl.load(Gain + k * 2048 + h) * (u_norm / g_norm) * tl.load(AgreeGain + k)
    alpha = tl.load(Alpha + h)
    w_sq = tl.zeros((32,), dtype=tl.float32)
    p_base = Polar + k.to(tl.int64) * (512 * 2048)
    if k == 0:
        for d0 in range(0, 512, 64):
            d = d0 + tl.arange(0, 64)
            u = tl.trans(tl.load(p_base + d[:, None].to(tl.int64) * 2048 + h[None, :]).to(tl.float32))
            off = h[:, None].to(tl.int64) * 512 + d[None, :]
            w = tl.load(W0 + off)
            if wd_lr != 0.0:
                sl = tl.load(S0 + off)
                dc = tl.where(sl * w >= 0.0, w * wd_lr, 0.0)
                wn = (w - lr_r * (u * sc[:, None] + dc)) * alpha[:, None]
            else:
                wn = (w - lr_r * (u * sc[:, None])) * alpha[:, None]
            wn_bf = wn.to(tl.bfloat16)
            tl.store(W0 + off, wn)
            tl.store(Send0 + off, wn_bf)
            if Recv0 is not None:
                tl.store(Recv0 + off, wn_bf)
            w_sq += tl.sum(wn * wn, axis=1)
        tl.store(OutWeightNorms + h, tl.sqrt(w_sq))
    else:
        inv_a2 = 1.0 / (alpha * alpha)
        for d0 in range(0, 512, 64):
            d = d0 + tl.arange(0, 64)
            off = d[:, None].to(tl.int64) * 2048 + h[None, :]
            u = tl.load(p_base + off).to(tl.float32)
            w = tl.load(W1 + off)
            if wd_lr != 0.0:
                sl = tl.load(S1 + off)
                dc = tl.where(sl * w >= 0.0, w * wd_lr, 0.0)
                wn = (w - lr_r * (u * sc[None, :] + dc)) * inv_a2[None, :]
            else:
                wn = (w - lr_r * (u * sc[None, :])) * inv_a2[None, :]
            if PairAxis is not None:
                axis = tl.load(PairAxis + d)[:, None]
                products = tl.inline_asm_elementwise(
                    "mul.rn.f32 $0, $1, $2;", "=f,f,f", [wn, axis], dtype=tl.float32, is_pure=True, pack=1)
                both = tl.sum(tl.reshape(products, (32, 2, 32)), axis=1)
                wn = tl.reshape(tl.broadcast_to(both[:, None, :], (32, 2, 32)), (64, 32)) * axis
            wn_bf = wn.to(tl.bfloat16)
            tl.store(W1 + off, wn)
            tl.store(Send1 + off, wn_bf)
            if Recv1 is not None:
                tl.store(Recv1 + off, wn_bf)
            w_sq += tl.sum(wn * wn, axis=0)
        tl.store(OutWeightNorms + 2048 + h, tl.sqrt(w_sq))


@triton.jit
def _attn_momentum(G, F, S, M, PartSq, PartGV, Scalars, SENDER_STRIDE: tl.constexpr, ROWS: tl.constexpr):
    bid = tl.program_id(0)
    k = tl.program_id(1)
    if ROWS == 512:
        mat = k
        rows = bid * 4 + tl.arange(0, 4)
    else:
        mat = bid // 16
        rows = k * 64 + (bid % 16) * 4 + tl.arange(0, 4)
    cols = tl.arange(0, 512)
    offs = mat.to(tl.int64) * 262144 + rows[:, None].to(tl.int64) * 512 + cols[None, :]
    g, sq = _sum_shards(G, offs, SENDER_STRIDE)
    part_g = tl.sum(tl.sum(g * g, axis=1), axis=0)
    part_v = tl.maximum(tl.sum(tl.sum(sq, axis=1), axis=0) - 0.125 * part_g, 0.0) * (8.0 / 7.0)
    tl.store(PartGV + (k * 2 + 0) * (ROWS // 4) + bid, part_g)
    tl.store(PartGV + (k * 2 + 1) * (ROWS // 4) + bid, part_v)
    f = tl.load(F + offs)
    s = tl.load(S + offs)
    r = g - f
    effective = _clip(r, f, s, Scalars)
    fn, sn, m = _average(f, s, effective, Scalars)
    tl.store(F + offs, fn)
    tl.store(S + offs, sn)
    m_rows = k * ROWS + bid * 4 + tl.arange(0, 4)
    tl.store(M + m_rows[:, None].to(tl.int64) * 512 + cols[None, :], m)
    tl.store(PartSq + k * (ROWS // 4) + bid, tl.sum(tl.sum(m * m, axis=1), axis=0))


@triton.jit
def _rank1_key_momentum(Gk, Basis, Fk, Sk, Mk, PartSq, PartGV, Scalars, SENDER_STRIDE: tl.constexpr):
    """Block 1 fused key-band gradient projection + 8-shard sum + momentum update directly from attention_inbox.
    Grid: (8 bands per head, 8 heads). Reads Gk (8, 512, 512) with stride SENDER_STRIDE and writes Mk (8, 64, 512)."""
    band_in_h = tl.program_id(0)
    h = tl.program_id(1)
    r_local = band_in_h * 4 + tl.arange(0, 4)
    row_u = h * 64 + r_local
    row_v = row_u + 32
    cols = tl.arange(0, 512)
    off_u = row_u[:, None].to(tl.int64) * 512 + cols[None, :]
    off_v = row_v[:, None].to(tl.int64) * 512 + cols[None, :]
    a = tl.load(Basis + row_u)[:, None]
    b = tl.load(Basis + row_v)[:, None]
    gu = tl.zeros((4, 512), dtype=tl.float32)
    gv = tl.zeros((4, 512), dtype=tl.float32)
    squ = tl.zeros((4, 512), dtype=tl.float32)
    sqv = tl.zeros((4, 512), dtype=tl.float32)
    for sender in tl.static_range(8):
        s_off = sender * SENDER_STRIDE
        u = tl.load(Gk + s_off + off_u, eviction_policy='evict_first').to(tl.float32)
        v = tl.load(Gk + s_off + off_v, eviction_policy='evict_first').to(tl.float32)
        reader = tl.sum(a * u + b * v, axis=0)
        xu = (a * reader[None, :]).to(tl.bfloat16).to(tl.float32)
        xv = (b * reader[None, :]).to(tl.bfloat16).to(tl.float32)
        gu += xu
        gv += xv
        squ += xu * xu
        sqv += xv * xv
    part_g = tl.sum(tl.sum(gu * gu + gv * gv, axis=1), axis=0)
    part_v = tl.maximum(tl.sum(tl.sum(squ + sqv, axis=1), axis=0) - 0.125 * part_g, 0.0) * (8.0 / 7.0)
    tl.store(PartGV + (h * 2 + 0) * 8 + band_in_h, part_g)
    tl.store(PartGV + (h * 2 + 1) * 8 + band_in_h, part_v)
    fu = tl.load(Fk + off_u)
    su = tl.load(Sk + off_u)
    eff_u = _clip(gu - fu, fu, su, Scalars)
    fnu, snu, mu = _average(fu, su, eff_u, Scalars)
    tl.store(Fk + off_u, fnu)
    tl.store(Sk + off_u, snu)
    fv = tl.load(Fk + off_v)
    sv = tl.load(Sk + off_v)
    eff_v = _clip(gv - fv, fv, sv, Scalars)
    fnv, snv, mv = _average(fv, sv, eff_v, Scalars)
    tl.store(Fk + off_v, fnv)
    tl.store(Sk + off_v, snv)
    tl.store(Mk + off_u, mu)
    tl.store(Mk + off_v, mv)
    tl.store(PartSq + h * 8 + band_in_h, tl.sum(tl.sum(mu * mu + mv * mv, axis=1), axis=0))


@triton.jit
def _attn_normalize(M, PartSq, PartGV, AgreeEma, AgreeGain, OutX,
                    MARGIN: tl.constexpr, ROWS: tl.constexpr, NP: tl.constexpr):
    bid = tl.program_id(0)
    k = tl.program_id(1)
    sq = tl.sum(tl.load(PartSq + k * NP + tl.arange(0, NP)), axis=0)
    if bid == 0:
        _agree_gain(PartGV, k, AgreeEma + k, AgreeGain, NP)
    inv = 1.0 / (MARGIN * tl.sqrt(sq) + 1e-6)
    offs = k.to(tl.int64) * (ROWS * 512) + bid.to(tl.int64) * 2048 + tl.arange(0, 2048)
    m = tl.load(M + offs)
    tl.store(OutX + offs, (m * inv).to(tl.float16))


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
def _vo_gram_to_cheb_t_kernel(G, DiagSum, OutT, BLOCK_THREE: tl.constexpr):
    pid = tl.program_id(0)
    b = tl.program_id(1).to(tl.int64)
    rm, rn = _tile(pid, 8, 64)
    tr = tl.sum(tl.load(DiagSum + b * 64 + tl.arange(0, 8)), axis=0)
    divisor = tl.where(b < 2, 16., 512.) if BLOCK_THREE else 512.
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
def _vo_frob_parts_kernel(PIn, PartSq):
    pid = tl.program_id(0)
    b = tl.program_id(1).to(tl.int64)
    rm, rn = _tile(pid, 8, 64)
    val = tl.load(PIn + b * (512 * 512) + rm[:, None] * 512 + rn[None, :]).to(tl.float32)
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
def _vo_frob_scale_split_kernel(PIn0, PIn1, PartSq, POut, TARGET: tl.constexpr):
    """POut[0] = PIn0[0] scaled, POut[1] = PIn1[1] scaled to Frobenius norm TARGET."""
    bid = tl.program_id(0)
    k = tl.program_id(1).to(tl.int64)
    sq = tl.sum(tl.load(PartSq + k * 64 + tl.arange(0, 64)), axis=0)
    sc = TARGET / tl.maximum(tl.sqrt(sq), 1e-12)
    offs = k * 262144 + bid.to(tl.int64) * 4096 + tl.arange(0, 4096)
    if k == 0:
        v = tl.load(PIn0 + offs).to(tl.float32)
    else:
        v = tl.load(PIn1 + offs).to(tl.float32)
    tl.store(POut + offs, (v * sc).to(tl.float16))


@triton.jit
def _vo_proposal(A, B, Gain, W, S, b, rows, cols, lr, wd_lr, ratio, BM: tl.constexpr):
    """b == 0 uses right-metric I directly (no GEMM); b == 1 multiplies by P_V."""
    if b == 0:
        u = tl.load(A + rows[:, None] * 512 + cols[None, :]).to(tl.float32) * tl.load(Gain + 0)
    else:
        u = _mm_tile(A, B, 1, rows, cols, 512, 512, BM).to(tl.float16).to(tl.float32) * tl.load(Gain + 1)
    offset = b * 262144 + rows[:, None] * 512 + cols[None, :]
    w = tl.load(W + offset)
    if wd_lr != 0.0:
        decay = tl.where(tl.load(S + offset) * w >= 0, w * wd_lr, 0.)
        wn = w - (lr * ratio) * (u + decay)
    else:
        wn = w - (lr * ratio) * u
    return offset, w, wn


@triton.jit
def _unpack_rank3_attn_kernel(Panels, Inbox, KIND_BASE: tl.constexpr = 0):
    """Unpack Rank-3 (8, 3, 128, 512) panels into (8, 4, 512, 512) inbox:
    kind 0 -> inbox[:, 1, :128], kind 1 -> inbox[:, 2, :128], kind 2^T -> inbox[:, 3, :, :128]."""
    sender = tl.program_id(2).to(tl.int64)
    kind = KIND_BASE + tl.program_id(1)
    pid = tl.program_id(0)
    rm = (pid // 8) * 64 + tl.arange(0, 64)
    rn = (pid % 8) * 64 + tl.arange(0, 64)
    p_base = sender * (3 * 128 * 512) + kind.to(tl.int64) * (128 * 512)
    tile = tl.load(Panels + p_base + rm[:, None].to(tl.int64) * 512 + rn[None, :])
    i_base = sender * (4 * 262144)
    if kind < 2:
        dst_mat = kind + 1
        tl.store(Inbox + i_base + dst_mat.to(tl.int64) * 262144 + rm[:, None].to(tl.int64) * 512 + rn[None, :], tile)
    else:
        tl.store(Inbox + i_base + 3 * 262144 + rn[:, None].to(tl.int64) * 512 + rm[None, :], tl.trans(tile))


@triton.jit
def _bmm_vo_weight_step_kernel(A, B, Gain, W, S, Send, Scalars, R0: tl.constexpr, R1: tl.constexpr,
                               PAIR: tl.constexpr, BM: tl.constexpr, Recv=None):
    b = tl.program_id(1).to(tl.int64)
    rm, rn = _tile(tl.program_id(0), 512 // BM, BM)
    lr = tl.load(Scalars + 5)
    wd_lr = tl.load(Scalars + 6) * lr
    off, w, wn = _vo_proposal(A, B, Gain, W, S, b, rm, rn, lr, wd_lr, R0 if b == 0 else R1, BM)
    if PAIR:
        other, o, on = _vo_proposal(A, B, Gain, W, S, 1, rn, rm, lr, wd_lr, R1, BM)
        extra = 0.5 * ((wn - w) - tl.trans(on - o))
        wn += extra
        on -= tl.trans(extra)
        tl.store(W + other, on)
        tl.store(Send + other, on)
        if Recv is not None:
            tl.store(Recv + other, on)
    tl.store(W + off, wn)
    tl.store(Send + off, wn)
    if Recv is not None:
        tl.store(Recv + off, wn)


@triton.jit
def _qk_rows(rb, mat, Polar, W, S, GnC, HScale, Scalars, KEY_ONLY: tl.constexpr):
    h = rb // 8
    h_scale = tl.load(HScale + h)
    col = tl.arange(0, 512)
    sc_c = tl.load(GnC + h * 512 + col) * h_scale
    local_r = (rb % 8) * 8 + tl.arange(0, 8)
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
    a_part = tl.sum(tl.sum((u_col * (rg * ag)[:, None]) * w, axis=1), axis=0)
    b_part = tl.sum(tl.sum(dc * w, axis=1), axis=0)
    hm = mat * 8 + h
    tl.store(Con + hm * 24 + sub, p_part)
    tl.store(Con + hm * 24 + 8 + sub, a_part)
    tl.store(Con + hm * 24 + 16 + sub, b_part)


@triton.jit
def _qk_weight_step(Polar, W, S, Send, GnC, HScale, AgreeGain, Rg, RgNorm, Con, R0Ptr, Scalars,
                    KEY_ONLY: tl.constexpr, Recv=None):
    rb = tl.program_id(0)
    mat = 1 if KEY_ONLY else tl.program_id(1)
    h = rb // 8
    u_col, w_row, w_off, w, dc = _qk_rows(rb, mat, Polar, W, S, GnC, HScale, Scalars, KEY_ONLY)
    p64 = tl.arange(0, 64)
    rg_u = tl.sum(tl.load(RgNorm + mat * 128 + p64), axis=0)
    rg_g = tl.sum(tl.load(RgNorm + mat * 128 + 64 + p64), axis=0)
    rg_scale = tl.sqrt(rg_u) / tl.maximum(tl.sqrt(rg_g), 1e-10)
    hm = mat * 8 + h
    p8 = tl.arange(0, 8)
    power = tl.sum(tl.load(Con + hm * 24 + p8), axis=0)
    a_dot = tl.sum(tl.load(Con + hm * 24 + 8 + p8), axis=0)
    b_dot = tl.sum(tl.load(Con + hm * 24 + 16 + p8), axis=0)
    lr_r = tl.load(Scalars + 5) * tl.load(R0Ptr + mat)
    radial = -lr_r * (rg_scale * a_dot + b_dot) / tl.maximum(power, 1e-30)
    rg = tl.load(Rg + mat * 512 + w_row) * (rg_scale * tl.load(AgreeGain + h))
    delta = -lr_r * (u_col * rg[:, None] + dc)
    wn = w + delta - radial * w
    wn_bf = wn.to(tl.bfloat16)
    tl.store(W + w_off, wn)
    tl.store(Send + w_off, wn_bf)
    if Recv is not None:
        tl.store(Recv + w_off, wn_bf)


@triton.jit
def project_key_bands(W, Basis, Send, STRIDE: tl.constexpr = 0, Reference=None, Recv=None):
    """Project key gradients and weights into rotary bands. Halve the angular change of each reader at its proposed length."""
    band = tl.program_id(0)
    row = (band // 8) * 64 + (band % 8) * 4 + tl.arange(0, 4)
    if Reference is None:
        col = tl.program_id(1) * 32 + tl.arange(0, 32)
    else:
        col = tl.arange(0, 512)
    offset = row[:, None] * 512 + col[None, :]
    offset += tl.program_id(2).to(tl.int64) * STRIDE
    a = tl.load(Basis + row)[:, None]
    b = tl.load(Basis + row + 32)[:, None]
    u = tl.load(W + offset)
    v = tl.load(W + offset + 32 * 512)
    reader = tl.sum(a * u + b * v, axis=0)
    if Reference is not None:
        previous = tl.load(Reference + band * 512 + col)
        norm = tl.sqrt(tl.maximum(tl.sum(reader * reader, 0), 1e-24))
        unit = reader / norm
        bisector = previous + unit
        energy = tl.sum(bisector * bisector, 0)
        unit = tl.where(energy > 1e-12, bisector * tl.rsqrt(tl.maximum(energy, 1e-12)), unit)
        reader = norm * unit
        tl.store(Reference + band * 512 + col, unit)
    x = a * reader[None, :]
    y = b * reader[None, :]
    tl.store(W + offset, x)
    tl.store(W + offset + 32 * 512, y)
    if Send is not None:
        tl.store(Send + offset, x)
        tl.store(Send + offset + 32 * 512, y)
    if Recv is not None:
        tl.store(Recv + offset, x)
        tl.store(Recv + offset + 32 * 512, y)


_SCRATCH = {}


def warm_scratch(device):
    def empty(dtype, *shapes):
        return [torch.empty(shape, device=device, dtype=dtype) for shape in shapes]

    f16, f32 = torch.float16, torch.float32
    _SCRATCH['cheb'] = empty(f16, *[(3, 512, 512)] * 5) + empty(f32, (3, 512, 512), (3, 64))
    _SCRATCH['vo'] = empty(f16, *[(2, 512, 512)] * 6) + empty(f32, (2, 512, 512), (2, 128), (4, 128), (2,), (2, 64))
    _SCRATCH['qk'] = empty(f16, (8, 128, 512), (8, 128, 512)) + empty(
        f32, (8, 128, 512), (8, 32), (16, 32), (8,), (8, 512), (8,), (2, 2, 64), (16, 3, 8))
    _SCRATCH['qk_k'] = empty(f16, (8, 64, 512), (8, 64, 512)) + empty(
        f32, (8, 64, 512), (8, 8), (16, 8), (8,), (8, 512), (8,), (2, 2, 64), (16, 3, 8))
    _SCRATCH['mlp'] = empty(f16, (2, 512, 2048)) + empty(
        f32, (2048, 512), (512, 2048), (2, 512), (4, 512), (2,), (2, 2048), (4, 64), (2, 4, 2048))
    _SCRATCH['mlp_polar'] = empty(f16, *[(2, 512, 512)] * 5, *[(2, 512, 2048)] * 2)


def refresh_vo_pullback_cheb6(w1: torch.Tensor, w_fc: torch.Tensor, out_p: torch.Tensor):
    s, p, q, buf0, buf1, g_f, diag = _SCRATCH['cheb']
    g_sym, g64 = (36, 3), (64, 3)
    _vo_weight_gram3_sym_kernel[g_sym](w1, w_fc, g_f, diag, num_warps=4, num_stages=2)
    _vo_gram_to_cheb_t_kernel[g64](g_f, diag, s, BLOCK_THREE=torch.distributed.get_rank() == 3, num_warps=4)
    _bmm_poly2_sym_kernel[g_sym](s, p, 0.0, 1.0, M=512, BM=64, num_warps=4, num_stages=4)
    _bmm_axpy_sym_kernel[g_sym](s, p, s, q, 0.0, M=512, BM=64, num_warps=4, num_stages=4)
    _vo_cheb6_combine_kernel[g64](s, p, q, buf0, buf1, VO_CHEB6_C, num_warps=4)
    _bmm_axpy_sym_kernel[g_sym](q, buf1, buf0, s, 1.0, M=512, BM=64, num_warps=4, num_stages=4)
    _vo_frob_parts_kernel[g64](s, diag, num_warps=4)
    _vo_frob_scale_kernel[g64](s, diag, out_p, TARGET=22.627416997969522, num_warps=4)


def _polar512(cur, s, p, q, buf0, buf1, part_colsq=None):
    """Symmetric-Gram 512x512 polar map for B in (2, 3, 4)."""
    b = cur.shape[0]
    g_sym, grid = (36, b), (64, b)
    for i, (a, bv, cv) in enumerate(QUINTIC_STEPS):
        dst = buf0 if (i & 1) == 0 else buf1
        _bmm_xxt_sym_kernel[g_sym](cur, s, M=512, K=512, BM=64, num_warps=4, num_stages=4)
        _bmm_poly2_sym_kernel[g_sym](s, p, bv, cv, M=512, BM=64, num_warps=4, num_stages=4)
        _bmm_axpy_kernel[grid](p, cur, dst, M=512, N=512, BM=64, ALPHA=a, num_warps=4, num_stages=4)
        cur = dst
    for ni, (centre, q0, q1, p0, p1, p2) in enumerate(NONIC_STEPS):
        dst = buf0 if cur is buf1 else buf1
        _bmm_xxt_sym_kernel[g_sym](cur, s, M=512, K=512, BM=64, INV_C=1.0 / centre, num_warps=4, num_stages=4)
        _bmm_poly2_sym_kernel[g_sym](s, dst, p1, p2, M=512, BM=64, EYE=p0, R2=p, num_warps=4, num_stages=4)
        _bmm_axpy_sym_kernel[g_sym](p, dst, s, q, q1, M=512, BM=64, EYE=q0, num_warps=4, num_stages=4)
        _bmm_axpy_kernel[grid](q, cur, dst, M=512, N=512, BM=64,
                               PartColSq=part_colsq if ni == 1 else None, num_warps=4, num_stages=4)
        cur = dst
    return cur


def run_vo_anvil(g1, w1, send1, f1, sl1, agree_ema1, vo_precond, scalars, r0: float, r1: float, margin: float, pair_steps, recv1=None):
    x_polar, s, p, q, buf0, buf1, m_buf, part_sq, part_gv, agree_gain, part_sq64 = _SCRATCH['vo']
    assert g1.shape == (8, 2, 512, 512) and g1.stride()[1:] == (262144, 512, 1)
    precond_r, precond_l = vo_precond[:2], vo_precond[2:]
    grid = (64, 2)
    _attn_momentum[(128, 2)](g1, f1, sl1, m_buf, part_sq, part_gv, scalars,
                             SENDER_STRIDE=g1.stride(0), ROWS=512, num_warps=8)
    _attn_normalize[(128, 2)](m_buf, part_sq, part_gv, agree_ema1, agree_gain, buf0,
                              MARGIN=margin, ROWS=512, NP=128, num_warps=8)
    # precond_r[0] == I: compute part_sq64[0] directly during precond_l @ buf0 and multiply b=1 against P_V.
    _bmm_axpy_kernel[grid](precond_l, buf0, buf1, M=512, N=512, BM=64, PartSq=part_sq64, num_warps=4, num_stages=4)
    _bmm_axpy_kernel[(64, 1)](buf1[1:], precond_r[1:], buf0[1:], M=512, N=512, BM=64, PartSq=part_sq64[1:], num_warps=4, num_stages=4)
    _vo_frob_scale_split_kernel[grid](buf1, buf0, part_sq64, x_polar, TARGET=1.0 / margin, num_warps=4)
    cur = _polar512(x_polar, s, p, q, buf0, buf1)
    dst1 = buf0 if cur is buf1 else buf1
    _bmm_axpy_kernel[grid](precond_l, cur, dst1, M=512, N=512, BM=64, num_warps=4, num_stages=4)
    bm = 32 if pair_steps else 64
    _bmm_vo_weight_step_kernel[((512 // bm) ** 2, 1 if pair_steps else 2)](
        dst1, precond_r, agree_gain, w1, sl1, send1, scalars, R0=r0, R1=r1, PAIR=pair_steps, BM=bm,
        Recv=recv1, num_warps=4, num_stages=4)


def run_qk_anvil(g0, w0, send0, f0, sl0, agree_ema0, ec0, r0_ptr, rg0, scalars, margin: float, recv0=None):
    """The Cut's ANVIL step for c_q and c_k using fused on-chip Hopper Gluon QK polar + fused column gain."""
    x_polar, p_out, m_h, part_sq, part_gv, agree_gain, gnc, hscale, rgnorm, con = _SCRATCH['qk']
    assert g0.shape == (8, 2, 512, 512) and g0.stride()[1:] == (262144, 512, 1)
    _attn_momentum[(32, 8)](g0, f0, sl0, m_h, part_sq, part_gv, scalars,
                            SENDER_STRIDE=g0.stride(0), ROWS=128, num_warps=4)
    _attn_normalize[(32, 8)](m_h, part_sq, part_gv, agree_ema0, agree_gain, x_polar,
                             MARGIN=margin, ROWS=128, NP=32, num_warps=4)
    _qk_polar_fused(x_polar, p_out, ec=ec0, gnc=gnc, hscale=hscale, scalars=scalars)
    _qk_step_sums[(64, 2)](p_out, w0, sl0, gnc, hscale, agree_gain, rg0, rgnorm, con, scalars,
                           KEY_ONLY=False, num_warps=4)
    _qk_weight_step[(64, 2)](p_out, w0, sl0, send0, gnc, hscale, agree_gain, rg0, rgnorm, con, r0_ptr, scalars,
                             KEY_ONLY=False, Recv=recv0, num_warps=4)


def run_qk_anvil_rank1(gk, basis, w0, send0, f0, sl0, agree_ema0, ec0, r0_ptr, rg0, scalars, margin: float, recv0=None):
    """Block 1 key-only ANVIL step: reads raw key gradients directly from attention_inbox (no inbox copy, no
    global project_key_bands pass, half-size (8, 64, 512) on-chip polar, skips frozen c_q)."""
    x_polar, p_out, m_k, part_sq, part_gv, agree_gain, gnc, hscale, rgnorm, con = _SCRATCH['qk_k']
    assert gk.shape == (8, 512, 512) and gk.stride()[1:] == (512, 1)
    _rank1_key_momentum[(8, 8)](gk, basis, f0[1], sl0[1], m_k, part_sq, part_gv, scalars,
                                SENDER_STRIDE=gk.stride(0), num_warps=8)
    _attn_normalize[(16, 8)](m_k, part_sq, part_gv, agree_ema0, agree_gain, x_polar,
                             MARGIN=margin, ROWS=64, NP=8, num_warps=4)
    _qk_polar_fused(x_polar, p_out, ec=ec0, gnc=gnc, hscale=hscale, scalars=scalars)
    _qk_step_sums[(64, 1)](p_out, w0, sl0, gnc, hscale, agree_gain, rg0, rgnorm, con, scalars,
                           KEY_ONLY=True, num_warps=4)
    _qk_weight_step[(64, 1)](p_out, w0, sl0, send0, gnc, hscale, agree_gain, rg0, rgnorm, con, r0_ptr, scalars,
                             KEY_ONLY=True, Recv=recv0, num_warps=4)


def run_mlp_anvil(g0, g1, w0, w1, send0, send1, f0, f1, s0, s1, agree_ema0, agree_ema1, gauge_alpha,
                  e0, e1, out_norms, scalars, r0: float, r1: float, margin: float, writer_axis=None,
                  recv0=None, recv1=None):
    x_polar, m0_buf, m1_buf, part_sq, part_gv, agree_gain, gain_buf, norm_parts, part_colsq = _SCRATCH['mlp']
    units = g0.shape[2]
    assert g0.shape == (8, 1, units, 512) and g1.shape == (8, 1, 512, units)
    assert g0.stride(0) == g1.stride(0) and g0.stride()[2:] == (512, 1) and g1.stride()[2:] == (units, 1)
    _mlp_momentum[(512, 2)](g0, f0, s0, m0_buf, g1, f1, s1, m1_buf, gauge_alpha, part_sq, part_gv, scalars,
                            SENDER_STRIDE=g0.stride(0), UNITS=units, num_warps=4)
    _mlp_normalize[((512 // 64) * (2048 // 64), 2)](
        m0_buf, m1_buf, part_sq, part_gv, agree_ema0, agree_ema1, agree_gain, x_polar, MARGIN=margin, num_warps=4)
    p_out = _mlp_polar(x_polar, *_SCRATCH['mlp_polar'], part_colsq=part_colsq)
    _mlp_lane_gain_from_parts[(2048 // 32, 2)](part_colsq, e0, e1, gain_buf, norm_parts, out_norms, gauge_alpha, scalars,
                                               KAPPA=(2.0 ** 0.5) * (r0 / r1), num_warps=4)
    _mlp_weight_step[(2048 // 32, 2)](
        p_out, gain_buf, norm_parts, agree_gain, w0, s0, send0, w1, s1, send1, out_norms, gauge_alpha,
        scalars, R0=r0, R1=r1, PairAxis=writer_axis, Recv0=recv0, Recv1=recv1, num_warps=8)




def _mlp_polar(x_in, R, Z, Q0, Q, RZ, x_buf0, x_buf1, part_colsq=None):
    """Algebraic N0+N1 composition: eliminates 1 full 512x2048 xxt and 1 full 512x2048 Q@X (cos=0.99997)."""
    g_sym, g2048 = (36, x_in.shape[0]), ((512 // 128) * (2048 // 128), x_in.shape[0])
    (a0, b0, c0), (a1, b1, c1) = QUINTIC_STEPS
    (nc0, n0q0, n0q1, n0p0, n0p1, n0p2), (nc1, n1q0, n1q1, n1p0, n1p1, n1p2) = NONIC_STEPS
    _bmm_xxt_sym_kernel[g_sym](x_in, R, M=512, K=2048, BM=64, num_warps=4, num_stages=5)
    _bmm_poly2_sym_kernel[g_sym](R, Z, b0, c0, M=512, BM=64, Q=Q0, ALPHA=a0, num_warps=4, num_stages=4)
    _bmm_axpy_sym_kernel[g_sym](R, Z, R, RZ, a0, M=512, BM=64, num_warps=4, num_stages=4)
    _bmm_axpy_sym_kernel[g_sym](Z, RZ, RZ, R, a0, M=512, BM=64, num_warps=4, num_stages=4)
    _bmm_poly2_sym_kernel[g_sym](R, Z, b1, c1, M=512, BM=64, num_warps=4, num_stages=4)
    _bmm_axpy_sym_kernel[g_sym](Q0, Z, Q0, Q, a1, M=512, BM=64, num_warps=4, num_stages=4)
    # Apply Q01 once -> x_buf1 = X1
    _bmm_axpy_kernel[g2048](Q, x_in, x_buf1, M=512, N=2048, BM=128, num_warps=8, num_stages=3)
    # Single xxt(K=2048) writes BOTH R = R1 and Q0 = T0 = R1/nc0 - I
    _bmm_xxt_dual_sym_kernel[g_sym](x_buf1, R, Q0, M=512, K=2048, BM=64, INV_C=1.0 / nc0, num_warps=4, num_stages=4)
    # Nonic 0 -> Q = QN0
    _bmm_poly2_sym_kernel[g_sym](Q0, RZ, n0p1, n0p2, M=512, BM=64, EYE=n0p0, R2=Z, num_warps=4, num_stages=4)
    _bmm_axpy_sym_kernel[g_sym](Z, RZ, Q0, Q, n0q1, M=512, BM=64, EYE=n0q0, num_warps=4, num_stages=4)
    # Algebraic T1 = (QN0 @ R1 @ QN0) / nc1 - I in 512x512!
    _bmm_axpy_sym_kernel[g_sym](R, Q, R, RZ, 0.0, M=512, BM=64, num_warps=4, num_stages=4)
    _bmm_axpy_sym_kernel[g_sym](Q, RZ, Q, Q0, 0.0, M=512, BM=64, INV_C=1.0 / nc1, num_warps=4, num_stages=4)
    # Nonic 1 -> R = QN1
    _bmm_poly2_sym_kernel[g_sym](Q0, RZ, n1p1, n1p2, M=512, BM=64, EYE=n1p0, R2=Z, num_warps=4, num_stages=4)
    _bmm_axpy_sym_kernel[g_sym](Z, RZ, Q0, R, n1q1, M=512, BM=64, EYE=n1q0, num_warps=4, num_stages=4)
    # Compose Z = QN1 @ QN0, then final 512x2048 matmul!
    _bmm_axpy_sym_kernel[g_sym](R, Q, R, Z, 0.0, M=512, BM=64, num_warps=4, num_stages=4)
    _bmm_axpy_kernel[g2048](Z, x_buf1, x_buf0, M=512, N=2048, BM=128, PartColSq=part_colsq, num_warps=8, num_stages=3)
    return x_buf0


@triton.jit
def _mlp_momentum_p2p(Peers, F0, S0, M0, F1, S1, M1, Alpha, PartSq, PartGV, Scalars,
                      RANK: tl.constexpr, UNITS: tl.constexpr):
    bid = tl.program_id(0)
    k = tl.program_id(1)
    if k == 0:
        rows = bid * 4 + tl.arange(0, 4)
        offs0 = rows[:, None].to(tl.int64) * 512 + tl.arange(0, 512)[None, :]
        inv_a0 = 1.0 / tl.load(Alpha + rows)
        mask0 = rows[:, None] < UNITS if UNITS < 2048 else True
        g0 = tl.zeros((4, 512), dtype=tl.float32)
        sq0 = tl.zeros((4, 512), dtype=tl.float32)
        for s0_i in tl.static_range(8):
            p0 = Peers[(s0_i + RANK) % 8]
            x0 = tl.load(p0 + offs0, mask=mask0, other=0, eviction_policy='evict_first').to(tl.float32)
            g0 += x0
            sq0 += x0 * x0
        part_g = tl.sum(tl.sum(g0 * g0, axis=1), axis=0)
        part_v = tl.maximum(tl.sum(tl.sum(sq0, axis=1), axis=0) - 0.125 * part_g, 0.0) * (8.0 / 7.0)
        f0 = tl.load(F0 + offs0) * inv_a0[:, None]
        s0 = tl.load(S0 + offs0) * inv_a0[:, None]
        r0 = g0 - f0
        effective0 = _clip(r0, f0, s0, Scalars)
        fn0, sn0, m0 = _average(f0, s0, effective0, Scalars)
        tl.store(F0 + offs0, fn0)
        tl.store(S0 + offs0, sn0)
        tl.store(M0 + offs0, m0)
        part_sq = tl.sum(tl.sum(m0 * m0, axis=1), axis=0)
    else:
        cols1 = tl.arange(0, 2048)
        offs1 = bid.to(tl.int64) * 2048 + cols1
        a1 = tl.load(Alpha + cols1)
        a1_sq = a1 * a1
        mask1 = cols1 < UNITS if UNITS < 2048 else True
        p_off = (UNITS * 512) + bid.to(tl.int64) * UNITS + cols1
        g1 = tl.zeros((2048,), dtype=tl.float32)
        sq1 = tl.zeros((2048,), dtype=tl.float32)
        for s1_i in tl.static_range(8):
            p1 = Peers[(s1_i + RANK) % 8]
            x1 = tl.load(p1 + p_off, mask=mask1, other=0, eviction_policy='evict_first').to(tl.float32)
            g1 += x1
            sq1 += x1 * x1
        part_g = tl.sum(g1 * g1, axis=0)
        part_v = tl.maximum(tl.sum(sq1, axis=0) - 0.125 * part_g, 0.0) * (8.0 / 7.0)
        f1 = tl.load(F1 + offs1) * a1_sq
        s1 = tl.load(S1 + offs1) * a1_sq
        r1 = g1 - f1
        effective1 = _clip(r1, f1, s1, Scalars)
        fn1, sn1, m1 = _average(f1, s1, effective1, Scalars)
        tl.store(F1 + offs1, fn1)
        tl.store(S1 + offs1, sn1)
        tl.store(M1 + offs1, m1)
        part_sq = tl.sum(m1 * m1, axis=0)
    tl.store(PartSq + k * 512 + bid, part_sq)
    tl.store(PartGV + (k * 2 + 0) * 512 + bid, part_g)
    tl.store(PartGV + (k * 2 + 1) * 512 + bid, part_v)


@triton.jit
def _attn_momentum_p2p(Peers, F, S, M, PartSq, PartGV, Scalars,
                       RANK: tl.constexpr, ROWS: tl.constexpr):
    bid = tl.program_id(0)
    k = tl.program_id(1)
    if ROWS == 512:
        mat = k
        rows = bid * 4 + tl.arange(0, 4)
    else:
        mat = bid // 16
        rows = k * 64 + (bid % 16) * 4 + tl.arange(0, 4)
    cols = tl.arange(0, 512)
    offs = mat.to(tl.int64) * 262144 + rows[:, None].to(tl.int64) * 512 + cols[None, :]
    g = tl.zeros((4, 512), dtype=tl.float32)
    sq = tl.zeros((4, 512), dtype=tl.float32)
    for s_i in tl.static_range(8):
        p = Peers[(s_i + RANK) % 8]
        x = tl.load(p + offs, eviction_policy='evict_first').to(tl.float32)
        g += x
        sq += x * x
    part_g = tl.sum(tl.sum(g * g, axis=1), axis=0)
    part_v = tl.maximum(tl.sum(tl.sum(sq, axis=1), axis=0) - 0.125 * part_g, 0.0) * (8.0 / 7.0)
    tl.store(PartGV + (k * 2 + 0) * (ROWS // 4) + bid, part_g)
    tl.store(PartGV + (k * 2 + 1) * (ROWS // 4) + bid, part_v)
    f = tl.load(F + offs)
    s_val = tl.load(S + offs)
    r = g - f
    effective = _clip(r, f, s_val, Scalars)
    fn, sn, m = _average(f, s_val, effective, Scalars)
    tl.store(F + offs, fn)
    tl.store(S + offs, sn)
    m_rows = k * ROWS + bid * 4 + tl.arange(0, 4)
    tl.store(M + m_rows[:, None].to(tl.int64) * 512 + cols[None, :], m)
    tl.store(PartSq + k * (ROWS // 4) + bid, tl.sum(tl.sum(m * m, axis=1), axis=0))




@triton.jit
def _rank1_key_momentum_p2p(Peers, Basis, Fk, Sk, Mk, PartSq, PartGV, Scalars):
    band_in_h = tl.program_id(0)
    h = tl.program_id(1)
    r_local = band_in_h * 4 + tl.arange(0, 4)
    row_u = h * 64 + r_local
    row_v = row_u + 32
    cols = tl.arange(0, 512)
    off_u = row_u[:, None].to(tl.int64) * 512 + cols[None, :]
    off_v = row_v[:, None].to(tl.int64) * 512 + cols[None, :]
    a = tl.load(Basis + row_u)[:, None]
    b = tl.load(Basis + row_v)[:, None]
    gu = tl.zeros((4, 512), dtype=tl.float32)
    gv = tl.zeros((4, 512), dtype=tl.float32)
    squ = tl.zeros((4, 512), dtype=tl.float32)
    sqv = tl.zeros((4, 512), dtype=tl.float32)
    for s_i in tl.static_range(8):
        p = Peers[(s_i + 1) % 8]
        u = tl.load(p + off_u, eviction_policy='evict_first').to(tl.float32)
        v = tl.load(p + off_v, eviction_policy='evict_first').to(tl.float32)
        reader = tl.sum(a * u + b * v, axis=0)
        xu = (a * reader[None, :]).to(tl.bfloat16).to(tl.float32)
        xv = (b * reader[None, :]).to(tl.bfloat16).to(tl.float32)
        gu += xu
        gv += xv
        squ += xu * xu
        sqv += xv * xv
    part_g = tl.sum(tl.sum(gu * gu + gv * gv, axis=1), axis=0)
    part_v = tl.maximum(tl.sum(tl.sum(squ + sqv, axis=1), axis=0) - 0.125 * part_g, 0.0) * (8.0 / 7.0)
    tl.store(PartGV + (h * 2 + 0) * 8 + band_in_h, part_g)
    tl.store(PartGV + (h * 2 + 1) * 8 + band_in_h, part_v)
    fu = tl.load(Fk + off_u)
    su = tl.load(Sk + off_u)
    eff_u = _clip(gu - fu, fu, su, Scalars)
    fnu, snu, mu = _average(fu, su, eff_u, Scalars)
    tl.store(Fk + off_u, fnu)
    tl.store(Sk + off_u, snu)
    fv = tl.load(Fk + off_v)
    sv = tl.load(Sk + off_v)
    eff_v = _clip(gv - fv, fv, sv, Scalars)
    fnv, snv, mv = _average(fv, sv, eff_v, Scalars)
    tl.store(Fk + off_v, fnv)
    tl.store(Sk + off_v, snv)
    tl.store(Mk + off_u, mu)
    tl.store(Mk + off_v, mv)
    tl.store(PartSq + h * 8 + band_in_h, tl.sum(tl.sum(mu * mu + mv * mv, axis=1), axis=0))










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
def _mlp_weight_step_mm(Polar, Gain, NormParts, AgreeGain, W0, S0, McRecv0, W1, S1, McRecv1, OutWeightNorms, Alpha,
                        Scalars, R0: tl.constexpr, R1: tl.constexpr, PairAxis=None):
    """MLP weight step with fused NVSwitch multimem.st directly into all 8 GPUs' mlp_recv[rank] (ZERO mlp_pub!)."""
    pid = tl.program_id(0)
    k = tl.program_id(1)
    lr = tl.load(Scalars + 5)
    wd = tl.load(Scalars + 6)
    p64 = tl.arange(0, 64)
    u_sum = tl.sum(tl.load(NormParts + k * 2 * 64 + p64), axis=0)
    g_sum = tl.sum(tl.load(NormParts + (k * 2 + 1) * 64 + p64), axis=0)
    u_norm = tl.sqrt(u_sum * 512.0)
    g_norm = tl.maximum(tl.sqrt(g_sum * 512.0), 1e-10)
    ratio = R0 if k == 0 else R1
    lr_r = lr * ratio
    wd_lr = wd * lr
    h = pid * 32 + tl.arange(0, 32)
    sc = tl.load(Gain + k * 2048 + h) * (u_norm / g_norm) * tl.load(AgreeGain + k)
    alpha = tl.load(Alpha + h)
    w_sq = tl.zeros((32,), dtype=tl.float32)
    p_base = Polar + k.to(tl.int64) * (512 * 2048)
    if k == 0:
        mc0 = McRecv0.to(tl.uint64)
        v8 = tl.arange(0, 8)[None, :].to(tl.uint64)
        h64 = h[:, None].to(tl.uint64)
        for d0 in range(0, 512, 64):
            d = d0 + tl.arange(0, 64)
            u = tl.trans(tl.load(p_base + d[:, None].to(tl.int64) * 2048 + h[None, :]).to(tl.float32))
            off = h[:, None].to(tl.int64) * 512 + d[None, :]
            w = tl.load(W0 + off)
            if wd_lr != 0.0:
                sl = tl.load(S0 + off)
                dc = tl.where(sl * w >= 0.0, w * wd_lr, 0.0)
                wn = (w - lr_r * (u * sc[:, None] + dc)) * alpha[:, None]
            else:
                wn = (w - lr_r * (u * sc[:, None])) * alpha[:, None]
            tl.store(W0 + off, wn)
            w0, w1, w2, w3 = _pack_f32_to_v4_bf16(wn, 32, 8)
            addr = mc0 + (h64 * 512 + d0 + v8 * 8) * 2
            tl.inline_asm_elementwise(
                "{multimem.st.relaxed.sys.global.v4.f32 [$1], {$2,$3,$4,$5}; mov.u32 $0, 0;}",
                "=r,l,r,r,r,r", [addr, w0, w1, w2, w3], dtype=tl.uint32, is_pure=False, pack=1)
            w_sq += tl.sum(wn * wn, axis=1)
        tl.store(OutWeightNorms + h, tl.sqrt(w_sq))
    else:
        inv_a2 = 1.0 / (alpha * alpha)
        mc1 = McRecv1.to(tl.uint64)
        v4 = tl.arange(0, 4)[None, :].to(tl.uint64)
        h_base = (pid * 32).to(tl.uint64)
        for d0 in range(0, 512, 64):
            d = d0 + tl.arange(0, 64)
            off = d[:, None].to(tl.int64) * 2048 + h[None, :]
            u = tl.load(p_base + off).to(tl.float32)
            w = tl.load(W1 + off)
            if wd_lr != 0.0:
                sl = tl.load(S1 + off)
                dc = tl.where(sl * w >= 0.0, w * wd_lr, 0.0)
                wn = (w - lr_r * (u * sc[None, :] + dc)) * inv_a2[None, :]
            else:
                wn = (w - lr_r * (u * sc[None, :])) * inv_a2[None, :]
            if PairAxis is not None:
                axis = tl.load(PairAxis + d)[:, None]
                products = tl.inline_asm_elementwise(
                    "mul.rn.f32 $0, $1, $2;", "=f,f,f", [wn, axis], dtype=tl.float32, is_pure=True, pack=1)
                both = tl.sum(tl.reshape(products, (32, 2, 32)), axis=1)
                wn = tl.reshape(tl.broadcast_to(both[:, None, :], (32, 2, 32)), (64, 32)) * axis
            tl.store(W1 + off, wn)
            w0, w1, w2, w3 = _pack_f32_to_v4_bf16(wn, 64, 4)
            addr = mc1 + (d[:, None].to(tl.uint64) * 2048 + h_base + v4 * 8) * 2
            tl.inline_asm_elementwise(
                "{multimem.st.relaxed.sys.global.v4.f32 [$1], {$2,$3,$4,$5}; mov.u32 $0, 0;}",
                "=r,l,r,r,r,r", [addr, w0, w1, w2, w3], dtype=tl.uint32, is_pure=False, pack=1)
            w_sq += tl.sum(wn * wn, axis=0)
        tl.store(OutWeightNorms + 2048 + h, tl.sqrt(w_sq))


@triton.jit
def _bmm_vo_weight_step_mm(A, B, Gain, W, S, McRecv, Scalars, R0: tl.constexpr, R1: tl.constexpr,
                           PAIR: tl.constexpr, BM: tl.constexpr):
    """VO weight step with fused NVSwitch multimem.st directly into attn_recv[rank, 2:4]."""
    b = tl.program_id(1).to(tl.int64)
    rm, rn = _tile(tl.program_id(0), 512 // BM, BM)
    lr = tl.load(Scalars + 5)
    wd_lr = tl.load(Scalars + 6) * lr
    off, w, wn = _vo_proposal(A, B, Gain, W, S, b, rm, rn, lr, wd_lr, R0 if b == 0 else R1, BM)
    mc = McRecv.to(tl.uint64)
    vn = tl.arange(0, BM // 8)[None, :].to(tl.uint64)
    rm_base = ((tl.program_id(0) // (512 // BM)) * BM).to(tl.uint64)
    rn_base = ((tl.program_id(0) % (512 // BM)) * BM).to(tl.uint64)
    if PAIR:
        other, o, on = _vo_proposal(A, B, Gain, W, S, 1, rn, rm, lr, wd_lr, R1, BM)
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
                       KEY_ONLY: tl.constexpr):
    """QK weight step with fused NVSwitch multimem.st directly into attn_recv[rank, 0:2]."""
    rb = tl.program_id(0)
    mat = 1 if KEY_ONLY else tl.program_id(1)
    h = rb // 8
    u_col, w_row, w_off, w, dc = _qk_rows(rb, mat, Polar, W, S, GnC, HScale, Scalars, KEY_ONLY)
    p64 = tl.arange(0, 64)
    rg_u = tl.sum(tl.load(RgNorm + mat * 128 + p64), axis=0)
    rg_g = tl.sum(tl.load(RgNorm + mat * 128 + 64 + p64), axis=0)
    rg_scale = tl.sqrt(rg_u) / tl.maximum(tl.sqrt(rg_g), 1e-10)
    hm = mat * 8 + h
    p8 = tl.arange(0, 8)
    power = tl.sum(tl.load(Con + hm * 24 + p8), axis=0)
    a_dot = tl.sum(tl.load(Con + hm * 24 + 8 + p8), axis=0)
    b_dot = tl.sum(tl.load(Con + hm * 24 + 16 + p8), axis=0)
    lr_r = tl.load(Scalars + 5) * tl.load(R0Ptr + mat)
    radial = -lr_r * (rg_scale * a_dot + b_dot) / tl.maximum(power, 1e-30)
    rg = tl.load(Rg + mat * 512 + w_row) * (rg_scale * tl.load(AgreeGain + h))
    delta = -lr_r * (u_col * rg[:, None] + dc)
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
def _mlp_momentum_mm(WireMc, F0, S0, M0, F1, S1, M1, Alpha, PartSq, PartG, Scalars,
                     UNITS: tl.constexpr):
    """V5 MLP momentum using hardware NVSwitch multimem.ld_reduce (4MB instead of 32MB P2P!)."""
    bid = tl.program_id(0)
    k = tl.program_id(1)
    mc = WireMc.to(tl.uint64)
    if k == 0:
        rows = bid * 4 + tl.arange(0, 4)
        offs0 = rows[:, None].to(tl.int64) * 512 + tl.arange(0, 512)[None, :]
        inv_a0 = 1.0 / tl.load(Alpha + rows)
        if UNITS < 2048 and bid >= (UNITS // 4):
            g0 = tl.zeros((4, 512), dtype=tl.float32)
        else:
            v64 = tl.arange(0, 64).to(tl.uint64)
            addr0 = mc + (rows[:, None].to(tl.uint64) * 512 + v64[None, :] * 8) * 2
            ma0, ma1, ma2, ma3 = tl.inline_asm_elementwise(
                "{multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {$0,$1,$2,$3}, [$4];}",
                "=r,=r,=r,=r,l", [addr0],
                dtype=(tl.uint32, tl.uint32, tl.uint32, tl.uint32), is_pure=False, pack=1)
            g0 = _unpack_v4_bf16_to_f32_2d(ma0, ma1, ma2, ma3, 4, 512)
        part_g = tl.sum(tl.sum(g0 * g0, axis=1), axis=0)
        f0 = tl.load(F0 + offs0) * inv_a0[:, None]
        s0 = tl.load(S0 + offs0) * inv_a0[:, None]
        r0_d = g0 - f0
        effective0 = _clip(r0_d, f0, s0, Scalars)
        fn0, sn0, m0 = _average(f0, s0, effective0, Scalars)
        tl.store(F0 + offs0, fn0)
        tl.store(S0 + offs0, sn0)
        tl.store(M0 + offs0, m0)
        part_sq = tl.sum(tl.sum(m0 * m0, axis=1), axis=0)
    else:
        cols1 = tl.arange(0, 2048)
        offs1 = bid.to(tl.int64) * 2048 + cols1
        a1 = tl.load(Alpha + cols1)
        a1_sq = a1 * a1
        v256 = tl.arange(0, 256).to(tl.uint64)
        v_safe = tl.minimum(v256, (UNITS // 8) - 1) if UNITS < 2048 else v256
        p_base = (UNITS * 512 + bid.to(tl.int64) * UNITS).to(tl.uint64)
        addr1 = mc + (p_base + v_safe * 8) * 2
        mb0, mb1, mb2, mb3 = tl.inline_asm_elementwise(
            "{multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {$0,$1,$2,$3}, [$4];}",
            "=r,=r,=r,=r,l", [addr1],
            dtype=(tl.uint32, tl.uint32, tl.uint32, tl.uint32), is_pure=False, pack=1)
        g1 = _unpack_v4_bf16_to_f32_1d_pk(mb0, mb1, mb2, mb3, 2048)
        if UNITS < 2048:
            g1 = tl.where(cols1 < UNITS, g1, 0.0)
        part_g = tl.sum(g1 * g1, axis=0)
        f1 = tl.load(F1 + offs1) * a1_sq
        s1 = tl.load(S1 + offs1) * a1_sq
        r1_d = g1 - f1
        effective1 = _clip(r1_d, f1, s1, Scalars)
        fn1, sn1, m1 = _average(f1, s1, effective1, Scalars)
        tl.store(F1 + offs1, fn1)
        tl.store(S1 + offs1, sn1)
        tl.store(M1 + offs1, m1)
        part_sq = tl.sum(m1 * m1, axis=0)
    tl.store(PartSq + k * 512 + bid, part_sq)
    tl.store(PartG + (k * 2 + 0) * 512 + bid, part_g)


@triton.jit
def _mlp_normalize_mm(M0, M1, PartSq, PartG, SqMc, AgreeEma0, AgreeEma1, AgreeGain, OutX, MARGIN: tl.constexpr):
    pid = tl.program_id(0)
    k = tl.program_id(1)
    sq = tl.sum(tl.load(PartSq + k * 512 + tl.arange(0, 512)), axis=0)
    if pid == 0:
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
def _attn_momentum_mm(WireMc, F, S, M, PartSq, PartG, Scalars, ROWS: tl.constexpr):
    """V5 Attn momentum using hardware NVSwitch multimem.ld_reduce (2MB instead of 16MB P2P!)."""
    bid = tl.program_id(0)
    k = tl.program_id(1)
    if ROWS == 512:
        mat = k
        rows = bid * 4 + tl.arange(0, 4)
    else:
        mat = bid // 16
        rows = k * 64 + (bid % 16) * 4 + tl.arange(0, 4)
    cols = tl.arange(0, 512)
    offs = mat.to(tl.int64) * 262144 + rows[:, None].to(tl.int64) * 512 + cols[None, :]
    v64 = tl.arange(0, 64).to(tl.uint64)
    addr = WireMc.to(tl.uint64) + (mat.to(tl.uint64) * 262144 + rows[:, None].to(tl.uint64) * 512 + v64[None, :] * 8) * 2
    r0, r1, r2, r3 = tl.inline_asm_elementwise(
        "{multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {$0,$1,$2,$3}, [$4];}",
        "=r,=r,=r,=r,l", [addr],
        dtype=(tl.uint32, tl.uint32, tl.uint32, tl.uint32), is_pure=False, pack=1)
    g = _unpack_v4_bf16_to_f32_2d(r0, r1, r2, r3, 4, 512)
    part_g = tl.sum(tl.sum(g * g, axis=1), axis=0)
    tl.store(PartG + (k * 2 + 0) * (ROWS // 4) + bid, part_g)
    f = tl.load(F + offs)
    s_val = tl.load(S + offs)
    r = g - f
    effective = _clip(r, f, s_val, Scalars)
    fn, sn, m = _average(f, s_val, effective, Scalars)
    tl.store(F + offs, fn)
    tl.store(S + offs, sn)
    m_rows = k * ROWS + bid * 4 + tl.arange(0, 4)
    tl.store(M + m_rows[:, None].to(tl.int64) * 512 + cols[None, :], m)
    tl.store(PartSq + k * (ROWS // 4) + bid, tl.sum(tl.sum(m * m, axis=1), axis=0))


@triton.jit
def _attn_normalize_mm(M, PartSq, PartG, SqMc, AgreeEma, AgreeGain, OutX,
                       MARGIN: tl.constexpr, ROWS: tl.constexpr, NP: tl.constexpr, N_SQ: tl.constexpr):
    bid = tl.program_id(0)
    k = tl.program_id(1)
    sq = tl.sum(tl.load(PartSq + k * NP + tl.arange(0, NP)), axis=0)
    if bid == 0:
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
    inv = 1.0 / (MARGIN * tl.sqrt(sq) + 1e-6)
    offs = k.to(tl.int64) * (ROWS * 512) + bid.to(tl.int64) * 2048 + tl.arange(0, 2048)
    m = tl.load(M + offs)
    tl.store(OutX + offs, (m * inv).to(tl.float16))


@triton.jit
def _rank3_vo_momentum_mm(CvBuf, CoTBuf, F, S, M, PartSq, PartG, Scalars):
    """V5 Rank 3 VO momentum from local 128x512 multimem-reduced buffers (ZERO 16MB inbox!)."""
    bid = tl.program_id(0)
    k = tl.program_id(1)
    rows = bid * 4 + tl.arange(0, 4)
    cols = tl.arange(0, 512)
    offs = k.to(tl.int64) * 262144 + rows[:, None].to(tl.int64) * 512 + cols[None, :]
    if k == 0:
        if bid < 32:
            g = tl.load(CvBuf + rows[:, None].to(tl.int64) * 512 + cols[None, :]).to(tl.float32)
        else:
            g = tl.zeros((4, 512), dtype=tl.float32)
    else:
        # c_proj[rows, cols] = CoTBuf[cols, rows] for cols < 128, else 0
        g = tl.load(CoTBuf + cols[None, :].to(tl.int64) * 512 + rows[:, None].to(tl.int64),
                    mask=cols[None, :] < 128, other=0.0).to(tl.float32)
    part_g = tl.sum(tl.sum(g * g, axis=1), axis=0)
    tl.store(PartG + (k * 2 + 0) * 128 + bid, part_g)
    f = tl.load(F + offs)
    s_val = tl.load(S + offs)
    r = g - f
    effective = _clip(r, f, s_val, Scalars)
    fn, sn, m = _average(f, s_val, effective, Scalars)
    tl.store(F + offs, fn)
    tl.store(S + offs, sn)
    m_rows = k * 512 + bid * 4 + tl.arange(0, 4)
    tl.store(M + m_rows[:, None].to(tl.int64) * 512 + cols[None, :], m)
    tl.store(PartSq + k * 128 + bid, tl.sum(tl.sum(m * m, axis=1), axis=0))


@triton.jit
def _rank3_qk_momentum_mm(CkBuf, F, S, M, PartSq, PartG, Scalars):
    """V5 Rank 3 QK momentum from local 128x512 multimem-reduced c_k buffer (ZERO 16MB inbox!)."""
    bid = tl.program_id(0)
    k = tl.program_id(1)
    mat = bid // 16
    rows = k * 64 + (bid % 16) * 4 + tl.arange(0, 4)
    cols = tl.arange(0, 512)
    offs = mat.to(tl.int64) * 262144 + rows[:, None].to(tl.int64) * 512 + cols[None, :]
    if mat == 1 and k < 2:
        g = tl.load(CkBuf + rows[:, None].to(tl.int64) * 512 + cols[None, :]).to(tl.float32)
    else:
        g = tl.zeros((4, 512), dtype=tl.float32)
    part_g = tl.sum(tl.sum(g * g, axis=1), axis=0)
    tl.store(PartG + (k * 2 + 0) * 32 + bid, part_g)
    f = tl.load(F + offs)
    s_val = tl.load(S + offs)
    r = g - f
    effective = _clip(r, f, s_val, Scalars)
    fn, sn, m = _average(f, s_val, effective, Scalars)
    tl.store(F + offs, fn)
    tl.store(S + offs, sn)
    m_rows = k * 128 + bid * 4 + tl.arange(0, 4)
    tl.store(M + m_rows[:, None].to(tl.int64) * 512 + cols[None, :], m)
    tl.store(PartSq + k * 32 + bid, tl.sum(tl.sum(m * m, axis=1), axis=0))


# === Multimem-fused ANVIL update kernels ===


@triton.jit
def _bmm_axpy_mlp_final_k(A, B, Out, M: tl.constexpr, N: tl.constexpr, BM: tl.constexpr, PartColSq=None,
                          TRANS_B0: tl.constexpr = False):
    """Exact _bmm_axpy_kernel with optional TRANS_B0=True: stores b=0 directly as (2048, 512) row-major!"""
    pid = tl.program_id(0)
    b = tl.program_id(1).to(tl.int64)
    rm, rn = _tile(pid, N // BM, BM)
    acc = _mm_tile(A, B, b, rm, rn, M, N, BM)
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
    """Exact _mlp_polar with final b=0 stored transposed as (2048, 512) for 1024B coalesced weight_step!"""
    g_sym, g2048 = (36, x_in.shape[0]), ((512 // 128) * (2048 // 128), x_in.shape[0])
    (a0, b0, c0), (a1, b1, c1) = QUINTIC_STEPS
    (nc0, n0q0, n0q1, n0p0, n0p1, n0p2), (nc1, n1q0, n1q1, n1p0, n1p1, n1p2) = NONIC_STEPS
    _bmm_xxt_sym_kernel[g_sym](x_in, R, M=512, K=2048, BM=64, num_warps=4, num_stages=5)
    _bmm_poly2_sym_kernel[g_sym](R, Z, b0, c0, M=512, BM=64, Q=Q0, ALPHA=a0, num_warps=4, num_stages=4)
    _bmm_axpy_sym_kernel[g_sym](R, Z, R, RZ, a0, M=512, BM=64, num_warps=4, num_stages=4)
    _bmm_axpy_sym_kernel[g_sym](Z, RZ, RZ, R, a0, M=512, BM=64, num_warps=4, num_stages=4)
    _bmm_poly2_sym_kernel[g_sym](R, Z, b1, c1, M=512, BM=64, num_warps=4, num_stages=4)
    _bmm_axpy_sym_kernel[g_sym](Q0, Z, Q0, Q, a1, M=512, BM=64, num_warps=4, num_stages=4)
    _bmm_axpy_kernel[g2048](Q, x_in, x_buf1, M=512, N=2048, BM=128, num_warps=8, num_stages=3)
    _bmm_xxt_dual_sym_kernel[g_sym](x_buf1, R, Q0, M=512, K=2048, BM=64, INV_C=1.0 / nc0, num_warps=4, num_stages=4)
    _bmm_poly2_sym_kernel[g_sym](Q0, RZ, n0p1, n0p2, M=512, BM=64, EYE=n0p0, R2=Z, num_warps=4, num_stages=4)
    _bmm_axpy_sym_kernel[g_sym](Z, RZ, Q0, Q, n0q1, M=512, BM=64, EYE=n0q0, num_warps=4, num_stages=4)
    _bmm_axpy_sym_kernel[g_sym](R, Q, R, RZ, 0.0, M=512, BM=64, num_warps=4, num_stages=4)
    _bmm_axpy_sym_kernel[g_sym](Q, RZ, Q, Q0, 0.0, M=512, BM=64, INV_C=1.0 / nc1, num_warps=4, num_stages=4)
    _bmm_poly2_sym_kernel[g_sym](Q0, RZ, n1p1, n1p2, M=512, BM=64, EYE=n1p0, R2=Z, num_warps=4, num_stages=4)
    _bmm_axpy_sym_kernel[g_sym](Z, RZ, Q0, R, n1q1, M=512, BM=64, EYE=n1q0, num_warps=4, num_stages=4)
    _bmm_axpy_sym_kernel[g_sym](R, Q, R, Z, 0.0, M=512, BM=64, num_warps=4, num_stages=4)
    _bmm_axpy_mlp_final_k[g2048](Z, x_buf1, x_buf0, M=512, N=2048, BM=128, PartColSq=part_colsq, TRANS_B0=True, num_warps=8, num_stages=3)
    return x_buf0


@triton.jit
def _mlp_ws_coalesced_k(
    Polar, Gain, NormParts, AgreeGain, W0, S0, McRecv0, W1, S1, McRecv1,
    OutWeightNorms, K1NormParts, Alpha, Scalars,
    R0: tl.constexpr, R1: tl.constexpr,
    POLAR0_TRANS: tl.constexpr, SPLIT_D: tl.constexpr, BH1: tl.constexpr, BD1: tl.constexpr,
    PairAxis=None, R0_CHUNK: tl.constexpr = 2,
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
    k = tl.program_id(1)
    lr = tl.load(Scalars + 5)
    wd = tl.load(Scalars + 6)
    p64 = tl.arange(0, 64)
    u_sum = tl.sum(tl.load(NormParts + k * 2 * 64 + p64), axis=0)
    g_sum = tl.sum(tl.load(NormParts + (k * 2 + 1) * 64 + p64), axis=0)
    u_norm = tl.sqrt(u_sum * 512.0)
    g_norm = tl.maximum(tl.sqrt(g_sum * 512.0), 1e-10)
    ratio = R0 if k == 0 else R1
    lr_r = lr * ratio
    wd_lr = wd * lr
    scale_base = (u_norm / g_norm) * tl.load(AgreeGain + k)

    if k == 0:
        mc0 = McRecv0.to(tl.uint64)
        if POLAR0_TRANS:
            c512 = tl.arange(0, 512)[None, :]
            v64 = tl.arange(0, 64)[None, :].to(tl.uint64)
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
        sc1 = tl.load(Gain + 2048 + h1) * scale_base
        al1 = tl.load(Alpha + h1)
        inv_a2 = 1.0 / (al1 * al1)
        mc1 = McRecv1.to(tl.uint64)
        v_n = tl.arange(0, BH1 // 8)[None, :].to(tl.uint64)
        h_base = (hb * BH1).to(tl.uint64)
        p_base = Polar + (512 * 2048)
        d_chunk: tl.constexpr = 512 // SPLIT_D
        d_start = sd * d_chunk
        wsq1 = tl.zeros((BH1,), dtype=tl.float32)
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
        tl.store(K1NormParts + sd.to(tl.int64) * 2048 + h1, wsq1)


@triton.jit
def _mlp_k1_norm_reduce_k(K1NormParts, OutWeightNorms, SPLIT_D: tl.constexpr):
    pid = tl.program_id(0)
    h = pid * 128 + tl.arange(0, 128)
    s = tl.zeros((128,), dtype=tl.float32)
    for sd in tl.static_range(SPLIT_D):
        s += tl.load(K1NormParts + sd * 2048 + h)
    tl.store(OutWeightNorms + 2048 + h, tl.sqrt(s))


@triton.jit
def _attn_momentum_mm_loop512(WireMc, F, S, M, PartSq, PartG, Scalars, ROWS: tl.constexpr, CHUNKS: tl.constexpr):
    """Zero-spill _attn_momentum_mm: processes 1 row of 512 at a time!
    grid = (ROWS // CHUNKS, 2). CHUNKS=4 -> grid=(128,2), CHUNKS=1 -> grid=(512,2), CHUNKS=2 -> grid=(256,2)."""
    bid = tl.program_id(0)
    k = tl.program_id(1)
    cols = tl.arange(0, 512)
    v64 = tl.arange(0, 64).to(tl.uint64)
    mc = WireMc.to(tl.uint64)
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
        part_g += tl.sum(g * g, axis=0)
        f = tl.load(F + offs)
        s_val = tl.load(S + offs)
        r = g - f
        effective = _clip(r, f, s_val, Scalars)
        fn, sn, m = _average(f, s_val, effective, Scalars)
        tl.store(F + offs, fn)
        tl.store(S + offs, sn)
        m_row = k * ROWS + ridx
        tl.store(M + m_row.to(tl.int64) * 512 + cols, m)
        part_sq += tl.sum(m * m, axis=0)
    np_ = ROWS // CHUNKS
    tl.store(PartG + (k * 2 + 0) * np_ + bid, part_g)
    tl.store(PartSq + k * np_ + bid, part_sq)


def _ensure_anvil_scratch(device):
    if 'anvil_scratch' not in _SCRATCH:
        _SCRATCH['anvil_scratch'] = (
            torch.empty((8, 2048), device=device, dtype=torch.float32),
            torch.empty((2, 512), device=device, dtype=torch.float32),
            torch.empty((4, 512), device=device, dtype=torch.float32),
        )
    return _SCRATCH['anvil_scratch']


def run_mlp_anvil_v5(wire_mc: int, sq_mc: int, units: int, w0, w1, mc_recv0: int, mc_recv1: int, f0, f1, s0, s1,
                     agree_ema0, agree_ema1, gauge_alpha, e0, e1, out_norms, scalars, r0: float, r1: float,
                     margin: float, writer_axis=None):
    x_polar, m0_buf, m1_buf, part_sq, part_gv, agree_gain, gain_buf, norm_parts, part_colsq = _SCRATCH['mlp']
    _mlp_momentum_mm[(512, 2)](
        wire_mc, f0, s0, m0_buf, f1, s1, m1_buf, gauge_alpha, part_sq, part_gv, scalars,
        UNITS=units, num_warps=4)
    _mlp_normalize_mm[((512 // 64) * (2048 // 64), 2)](
        m0_buf, m1_buf, part_sq, part_gv, sq_mc, agree_ema0, agree_ema1, agree_gain, x_polar, MARGIN=margin, num_warps=4)
    k1np, _, _ = _ensure_anvil_scratch(w0.device)
    p_out = _mlp_polar_trans0(x_polar, *_SCRATCH['mlp_polar'], part_colsq=part_colsq)
    _mlp_lane_gain_from_parts[(2048 // 32, 2)](
        part_colsq, e0, e1, gain_buf, norm_parts, out_norms, gauge_alpha, scalars,
        KAPPA=(2.0 ** 0.5) * (r0 / r1), num_warps=4)
    _mlp_ws_coalesced_k[(128, 2)](
        p_out, gain_buf, norm_parts, agree_gain, w0, s0, mc_recv0, w1, s1, mc_recv1,
        out_norms, k1np, gauge_alpha, scalars,
        R0=r0, R1=r1, POLAR0_TRANS=True, SPLIT_D=8, BH1=128, BD1=8, PairAxis=writer_axis, R0_CHUNK=2, num_warps=4)
    _mlp_k1_norm_reduce_k[(16,)](k1np, out_norms, SPLIT_D=8, num_warps=4)


def run_vo_anvil_v5(wire_mc: int, sq_mc: int, w1, mc_recv: int, f1, sl1, agree_ema1, vo_precond, scalars,
                    r0: float, r1: float, margin: float, pair_steps):
    x_polar, s, p, q, buf0, buf1, m_buf, part_sq, part_gv, agree_gain, psq64 = _SCRATCH['vo']
    pre_r, pre_l = vo_precond[:2], vo_precond[2:]
    _, vo_sq512, vo_gv512 = _ensure_anvil_scratch(w1.device)
    _attn_momentum_mm_loop512[(512, 2)](wire_mc, f1, sl1, m_buf, vo_sq512, vo_gv512, scalars, ROWS=512, CHUNKS=1, num_warps=2)
    _attn_normalize_mm[(128, 2)](m_buf, vo_sq512, vo_gv512, sq_mc, agree_ema1, agree_gain, buf0,
                                 MARGIN=margin, ROWS=512, NP=512, N_SQ=2, num_warps=8)
    _bmm_axpy_kernel[(64, 2)](pre_l, buf0, buf1, M=512, N=512, BM=64, PartSq=psq64, num_warps=4, num_stages=4)
    _bmm_axpy_kernel[(64, 1)](buf1[1:], pre_r[1:], buf0[1:], M=512, N=512, BM=64, PartSq=psq64[1:], num_warps=4, num_stages=4)
    _vo_frob_scale_split_kernel[(64, 2)](buf1, buf0, psq64, x_polar, TARGET=1.0 / margin, num_warps=4)
    cur = _polar512(x_polar, s, p, q, buf0, buf1)
    dst1 = buf0 if cur is buf1 else buf1
    _bmm_axpy_kernel[(64, 2)](pre_l, cur, dst1, M=512, N=512, BM=64, num_warps=4, num_stages=4)
    if pair_steps:
        _bmm_vo_weight_step_mm[(256, 1)](
            dst1, pre_r, agree_gain, w1, sl1, mc_recv, scalars, R0=r0, R1=r1, PAIR=True, BM=32,
            num_warps=4, num_stages=4)
    else:
        _bmm_vo_weight_step_mm[(64, 2)](
            dst1, pre_r, agree_gain, w1, sl1, mc_recv, scalars, R0=r0, R1=r1, PAIR=False, BM=64,
            num_warps=8, num_stages=3)


def run_qk_anvil_v5(wire_mc: int, sq_mc: int, w0, mc_recv: int, f0, sl0, agree_ema0, ec0, r0_ptr, rg0, scalars, margin: float):
    x_polar, p_out, m_head, part_sq, part_gv, agree_gain, gnc, hscale, rg_norm, con = _SCRATCH['qk']
    _attn_momentum_mm[(32, 8)](wire_mc, f0, sl0, m_head, part_sq, part_gv, scalars, ROWS=128, num_warps=4)
    _attn_normalize_mm[(32, 8)](m_head, part_sq, part_gv, sq_mc, agree_ema0, agree_gain, x_polar,
                                MARGIN=margin, ROWS=128, NP=32, N_SQ=8, num_warps=4)
    _qk_polar_fused(x_polar, p_out, ec=ec0, gnc=gnc, hscale=hscale, scalars=scalars)
    _qk_step_sums[(64, 2)](p_out, w0, sl0, gnc, hscale, agree_gain, rg0, rg_norm, con, scalars, KEY_ONLY=False, num_warps=4)
    _qk_weight_step_mm[(64, 2)](p_out, w0, sl0, mc_recv, gnc, hscale, agree_gain, rg0, rg_norm, con, r0_ptr, scalars, KEY_ONLY=False, num_warps=4)


def run_vo_anvil_rank3_v5(cv_buf, co_buf, sq_mc: int, w1, mc_recv: int, f1, sl1, agree_ema1, vo_precond, scalars,
                          r0: float, r1: float, margin: float):
    x_polar, s, p, q, buf0, buf1, m_buf, part_sq, part_gv, agree_gain, psq64 = _SCRATCH['vo']
    pre_r, pre_l = vo_precond[:2], vo_precond[2:]
    _rank3_vo_momentum_mm[(128, 2)](cv_buf, co_buf, f1, sl1, m_buf, part_sq, part_gv, scalars, num_warps=8)
    _attn_normalize_mm[(128, 2)](m_buf, part_sq, part_gv, sq_mc, agree_ema1, agree_gain, buf0,
                                 MARGIN=margin, ROWS=512, NP=128, N_SQ=2, num_warps=8)
    _bmm_axpy_kernel[(64, 2)](pre_l, buf0, buf1, M=512, N=512, BM=64, PartSq=psq64, num_warps=4, num_stages=4)
    _bmm_axpy_kernel[(64, 1)](buf1[1:], pre_r[1:], buf0[1:], M=512, N=512, BM=64, PartSq=psq64[1:], num_warps=4, num_stages=4)
    _vo_frob_scale_split_kernel[(64, 2)](buf1, buf0, psq64, x_polar, TARGET=1.0 / margin, num_warps=4)
    cur = _polar512(x_polar, s, p, q, buf0, buf1)
    dst1 = buf0 if cur is buf1 else buf1
    _bmm_axpy_kernel[(64, 2)](pre_l, cur, dst1, M=512, N=512, BM=64, num_warps=4, num_stages=4)
    _bmm_vo_weight_step_mm[(64, 2)](
        dst1, pre_r, agree_gain, w1, sl1, mc_recv, scalars, R0=r0, R1=r1, PAIR=False, BM=64,
        num_warps=8, num_stages=3)


def run_qk_anvil_rank3_v5(ck_buf, sq_mc: int, w0, send0, f0, sl0, agree_ema0, ec0, r0_ptr, rg0, scalars,
                          margin: float, recv0=None):
    x_polar, p_out, m_head, part_sq, part_gv, agree_gain, gnc, hscale, rg_norm, con = _SCRATCH['qk']
    _rank3_qk_momentum_mm[(32, 8)](ck_buf, f0, sl0, m_head, part_sq, part_gv, scalars, num_warps=4)
    _attn_normalize_mm[(32, 8)](m_head, part_sq, part_gv, sq_mc, agree_ema0, agree_gain, x_polar,
                                MARGIN=margin, ROWS=128, NP=32, N_SQ=2, num_warps=4)
    _qk_polar_fused(x_polar, p_out, ec=ec0, gnc=gnc, hscale=hscale, scalars=scalars)
    _qk_step_sums[(64, 2)](p_out, w0, sl0, gnc, hscale, agree_gain, rg0, rg_norm, con, scalars, KEY_ONLY=False, num_warps=4)
    _qk_weight_step[(64, 2)](p_out, w0, sl0, send0, gnc, hscale, agree_gain, rg0, rg_norm, con, r0_ptr, scalars,
                             KEY_ONLY=False, Recv=recv0, num_warps=4)


@triton.jit
def _paired_rows(rb, mat, Polar, W, S, GnC, HScale, Scalars, KEY_ONLY: tl.constexpr):
    h = rb // 8
    h_scale = tl.load(HScale + h)
    col = tl.arange(0, 512)
    sc_c = tl.load(GnC + h * 512 + col) * h_scale
    local_r = (rb % 8) * 8 + tl.arange(0, 8)
    if KEY_ONLY:
        p_off = h.to(tl.int64) * 32768 + local_r[:, None].to(tl.int64) * 512 + col[None, :]
    else:
        p_row = mat * 64 + local_r
        p_off = h.to(tl.int64) * 65536 + p_row[:, None].to(tl.int64) * 512 + col[None, :]
    u_col = tl.load(Polar + p_off).to(tl.float32) * sc_c[None, :]
    w_row = h * 128 + local_r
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
def _paired_step_sums(Polar, W, S, GnC, HScale, AgreeGain, Rg, RgNorm, Con, Scalars, KEY_ONLY: tl.constexpr):
    rb = tl.program_id(0)
    mat = 1 if KEY_ONLY else tl.program_id(1)
    h = rb // 8
    sub = rb % 8
    u_col, w_row, _, w, dc = _paired_rows(rb, mat, Polar, W, S, GnC, HScale, Scalars, KEY_ONLY)
    lm0 = tl.sum(u_col * u_col, axis=1) * (1.0 / 512.0)
    rg = tl.load(Rg + mat * 512 + w_row)
    tl.store(RgNorm + mat * 128 + rb, tl.sum(lm0, axis=0))
    tl.store(RgNorm + mat * 128 + 64 + rb, tl.sum(lm0 * rg * rg, axis=0))
    ag = tl.load(AgreeGain + h)
    p_part = tl.sum(tl.sum(w * w, axis=1), axis=0)
    a_part = tl.sum(tl.sum((u_col * (rg * ag)[:, None]) * w, axis=1), axis=0)
    b_part = tl.sum(tl.sum(dc * w, axis=1), axis=0)
    hm = mat * 8 + h
    tl.store(Con + hm * 24 + sub, p_part)
    tl.store(Con + hm * 24 + 8 + sub, a_part)
    tl.store(Con + hm * 24 + 16 + sub, b_part)


@triton.jit
def _paired_momentum_mm(WireMc, F, S, M, PartSq, PartG, Scalars, ROWS: tl.constexpr):
    """V5 Attn momentum using hardware NVSwitch multimem.ld_reduce (2MB instead of 16MB P2P!)."""
    bid = tl.program_id(0)
    k = tl.program_id(1)
    if ROWS == 512:
        mat = k
        rows = bid * 4 + tl.arange(0, 4)
    else:
        mat = bid // 16
        rows = k * 128 + (bid % 16) * 4 + tl.arange(0, 4)
    cols = tl.arange(0, 512)
    offs = mat.to(tl.int64) * 262144 + rows[:, None].to(tl.int64) * 512 + cols[None, :]
    v64 = tl.arange(0, 64).to(tl.uint64)
    addr = WireMc.to(tl.uint64) + (mat.to(tl.uint64) * 262144 + rows[:, None].to(tl.uint64) * 512 + v64[None, :] * 8) * 2
    r0, r1, r2, r3 = tl.inline_asm_elementwise(
        "{multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {$0,$1,$2,$3}, [$4];}",
        "=r,=r,=r,=r,l", [addr],
        dtype=(tl.uint32, tl.uint32, tl.uint32, tl.uint32), is_pure=False, pack=1)
    g = _unpack_v4_bf16_to_f32_2d(r0, r1, r2, r3, 4, 512)
    part_g = tl.sum(tl.sum(g * g, axis=1), axis=0)
    tl.store(PartG + (k * 2 + 0) * (ROWS // 4) + bid, part_g)
    f = tl.load(F + offs)
    s_val = tl.load(S + offs)
    r = g - f
    effective = _clip(r, f, s_val, Scalars)
    fn, sn, m = _average(f, s_val, effective, Scalars)
    tl.store(F + offs, fn)
    tl.store(S + offs, sn)
    m_rows = k * ROWS + bid * 4 + tl.arange(0, 4)
    tl.store(M + m_rows[:, None].to(tl.int64) * 512 + cols[None, :], m)
    tl.store(PartSq + k * (ROWS // 4) + bid, tl.sum(tl.sum(m * m, axis=1), axis=0))


@triton.jit
def _paired_weight_mm(Polar, W, S, McRecv, GnC, HScale, AgreeGain, Rg, RgNorm, Con, R0Ptr, Scalars,
                       KEY_ONLY: tl.constexpr):
    """QK weight step with fused NVSwitch multimem.st directly into attn_recv[rank, 0:2]."""
    rb = tl.program_id(0)
    mat = 1 if KEY_ONLY else tl.program_id(1)
    h = rb // 8
    u_col, w_row, w_off, w, dc = _paired_rows(rb, mat, Polar, W, S, GnC, HScale, Scalars, KEY_ONLY)
    p64 = tl.arange(0, 32)
    rg_u = tl.sum(tl.load(RgNorm + mat * 128 + p64,p64<24,0.), axis=0)
    rg_g = tl.sum(tl.load(RgNorm + mat * 128 + 64 + p64,p64<24,0.), axis=0)
    rg_scale = tl.sqrt(rg_u) / tl.maximum(tl.sqrt(rg_g), 1e-10)
    hm = mat * 8 + h
    p8 = tl.arange(0, 8)
    power = tl.sum(tl.load(Con + hm * 24 + p8), axis=0)
    a_dot = tl.sum(tl.load(Con + hm * 24 + 8 + p8), axis=0)
    b_dot = tl.sum(tl.load(Con + hm * 24 + 16 + p8), axis=0)
    lr_r = tl.load(Scalars + 5) * tl.load(R0Ptr + mat)
    radial = -lr_r * (rg_scale * a_dot + b_dot) / tl.maximum(power, 1e-30)
    rg = tl.load(Rg + mat * 512 + w_row) * (rg_scale * tl.load(AgreeGain + h))
    delta = -lr_r * (u_col * rg[:, None] + dc)
    wn = w + delta - radial * w
    tl.store(W + w_off, wn);tl.store(W + w_off + 32768, wn)
    if h==2:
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


    if h==2:
        tl.inline_asm_elementwise(
            "{multimem.st.relaxed.sys.global.v4.f32 [$1], {$2,$3,$4,$5}; mov.u32 $0, 0;}",
            "=r,l,r,r,r,r", [addr + 131072, w0, w1, w2, w3], dtype=tl.uint32, is_pure=False, pack=1)
        tl.inline_asm_elementwise(
            "{multimem.st.relaxed.sys.global.v4.f32 [$1], {$2,$3,$4,$5}; mov.u32 $0, 0;}",
            "=r,l,r,r,r,r", [addr + 196608, w0, w1, w2, w3], dtype=tl.uint32, is_pure=False, pack=1)


def paired_qk_v5(wire_mc: int, sq_mc: int, w0, mc_recv: int, f0, sl0, agree_ema0, ec0, r0_ptr, rg0, scalars, margin: float):
    x_polar, p_out, m_head, part_sq, part_gv, agree_gain, gnc, hscale, rg_norm, con = _SCRATCH['qk']
    x_polar=x_polar[:3];p_out=p_out[:3]
    _paired_momentum_mm[(32, 3)](wire_mc, f0, sl0, m_head, part_sq, part_gv, scalars, ROWS=128, num_warps=4)
    _attn_normalize_mm[(32, 3)](m_head, part_sq, part_gv, sq_mc, agree_ema0, agree_gain, x_polar,
                                MARGIN=margin, ROWS=128, NP=32, N_SQ=4, num_warps=4)
    _qk_polar_fused(x_polar, p_out, ec=ec0, gnc=gnc, hscale=hscale, scalars=scalars)
    _paired_step_sums[(24, 2)](p_out, w0, sl0, gnc, hscale, agree_gain, rg0, rg_norm, con, scalars, KEY_ONLY=False, num_warps=4)
    _paired_weight_mm[(24, 2)](p_out, w0, sl0, mc_recv, gnc, hscale, agree_gain, rg0, rg_norm, con, r0_ptr, scalars, KEY_ONLY=False, num_warps=4)


