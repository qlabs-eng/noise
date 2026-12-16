"""Hidden ReLU-squared credits from one finite response per live hidden unit and token in both phases.

Uses 4-CTA/SM BM=64 BN=128 BK=128 STAGES=2 Hopper Gluon FP8 WGMMA with SMEM-reused TMA U-load and TMA Out-store
(48 KB SMEM, 91 regs, fused Gluon WGMMA), supporting both FP8 E4M3 and BF16 hidden pre-activation buffers."""
import torch
import torch.distributed as dist
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import (
    fence_async_shared, mbarrier, tma, warpgroup_mma, warpgroup_mma_wait)
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor


INPUT_UNITS = 512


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




@gluon.jit
def _tc_fp8_gemm_k(
    a_desc, b_desc, x_desc, av_desc, WfcSc, CxPart, XxStack,
    M: gl.constexpr, N: gl.constexpr, K: gl.constexpr,
    BM: gl.constexpr, BN: gl.constexpr, BK: gl.constexpr,
    STAGES: gl.constexpr, NW: gl.constexpr, INV_SCALE: gl.constexpr,
    USE_TC4: gl.constexpr, SLOT_OFF: gl.constexpr = 0, TC_MASK: gl.constexpr = 31,
):
    """Paired finite-step MLP tangent carry through RMSNorm + ReLU^2 (FP8 WGMMA + radial norm correction)."""
    pid_mn = gl.program_id(0)
    pid_b = gl.program_id(1) + SLOT_OFF
    if ((TC_MASK != 31) and (((TC_MASK >> pid_b) & 1) == 0)) or ((not USE_TC4) and (pid_b == 1)):
        return
    NM: gl.constexpr = M // BM
    NN: gl.constexpr = N // BN
    GROUP_M: gl.constexpr = 8
    grp = pid_mn // (GROUP_M * NN)
    first_m = grp * GROUP_M
    gsz = gl.minimum(NM - first_m, GROUP_M)
    pm = first_m + (pid_mn % (GROUP_M * NN)) % gsz
    pn = (pid_mn % (GROUP_M * NN)) // gsz
    m0 = pm * BM
    n0 = pn * BN
    a_row0 = pid_b * M + m0
    b_row0 = pid_b * N + n0
    N_ITERS: gl.constexpr = K // BK

    asm = gl.allocate_shared_memory(gl.float8e5, [STAGES, BM, BK], a_desc.layout)
    bsm = gl.allocate_shared_memory(gl.float8e4nv, [STAGES, BN, BK], b_desc.layout)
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
    gl.thread_barrier()
    for si in gl.static_range(STAGES):
        mbarrier.invalidate(bar.index(si))

    # Reuse bsm (32KB) for TMA-load of X[pid_b, m0:m0+128, n0:n0+128] (exact FP32 +cx*x in mma_l!)
    mbarrier.init(bar.index(0), count=1)
    x_sm = bsm._reinterpret(gl.bfloat16, [1, BM, BN], x_desc.layout).index(0)
    mbarrier.expect(bar.index(0), BM * BN * 2)
    tma.async_copy_global_to_shared(x_desc, [a_row0, n0], bar.index(0), x_sm)

    rm = m0 + gl.arange(0, BM, gl.SliceLayout(1, mma_l))
    # Apply the displacement's common scale after FP8 quantization, once per
    # token in TC instead of a second quantization of the same paired probes.
    xx = gl.load(XxStack + pid_b.to(gl.int64) * M + rm.to(gl.int64))
    inv_tc = gl.rsqrt(xx * (1.0 / 512.0) + 1.1920928955078125e-7)
    tangent_step: gl.constexpr = 1.0
    inv_moved = inv_tc * (1.0 / (1.0 + tangent_step * tangent_step / 512.0))
    sc = (gl.load(WfcSc + pid_b) * INV_SCALE) * inv_moved
    cx_b = (pid_b.to(gl.int64) * M + rm.to(gl.int64)) * 16
    cx = gl.load(CxPart + cx_b)
    for p_i in gl.static_range(1, 16):
        cx = cx + gl.load(CxPart + cx_b + p_i)
    mbarrier.wait(bar.index(0), 0)
    mbarrier.invalidate(bar.index(0))

    x_val = x_sm.load(mma_l).to(gl.float32)
    av_bf = (1.2 * (acc * sc[:, None] + cx[:, None] * x_val)).to(gl.bfloat16)

    gl.thread_barrier()
    av_sm = bsm._reinterpret(gl.bfloat16, [1, BM, BN], av_desc.layout).index(0)
    av_sm.store(av_bf)
    fence_async_shared()
    gl.thread_barrier()
    tma.async_copy_shared_to_global(av_desc, [a_row0, n0], av_sm)
    tma.store_wait(0)


@gluon.jit
def _cut_mlp_e5m2_t_k(
    a_desc, wt_desc, u_desc, out_t_desc, raw_desc, SA_ROW, S8, SW,
    XxStack, RrStack, CxPart,
    M: gl.constexpr, N: gl.constexpr, K: gl.constexpr,
    BM: gl.constexpr, BN: gl.constexpr, BK: gl.constexpr, GROUP: gl.constexpr,
    FIRST_OMITTED: gl.constexpr, OMIT_COUNT: gl.constexpr, FIRST_LAYER: gl.constexpr, NW: gl.constexpr,
    SPLIT_TOP: gl.constexpr, FC_SCALE: gl.constexpr, U_FP8: gl.constexpr = False,
    HAS_RAW: gl.constexpr = False,
    SLOT_OFF: gl.constexpr = 0, SPLIT_TOP_6: gl.constexpr = False,
):
    """Fused FP8 cut_mlp to transposed E5M2 [5 or 3, 2048, M] via TMA."""
    pid = gl.program_id(0)
    out_idx = gl.program_id(1)
    out_slot = out_idx + SLOT_OFF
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
    a_row0 = (gl.where(layer == 4, 5, gl.maximum(layer - 3, 0)) if SPLIT_TOP_6 else (gl.maximum(layer - 3, 0) if SPLIT_TOP else gl.minimum(gl.maximum(layer - 3, 0), 3))) * M + m0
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

    u_full = ep_u.load(mma_l).to(gl.float32)
    if not HAS_RAW:
        r0, r1 = gl.split(gl.permute(gl.reshape(raw_val * FC_SCALE, [BM, 2, 64]), (0, 2, 1)))
        u0, u1 = gl.split(gl.permute(gl.reshape(u_full, [BM, 2, 64]), (0, 2, 1)))
        up0 = gl.maximum(u0 + 0.25, 0.0); dn0 = gl.maximum(u0 - 0.25, 0.0)
        o0 = (r0 * ((up0 - dn0) * (up0 + dn0) * 2.0)).to(gl.float8e5)
        up1 = gl.maximum(u1 + 0.25, 0.0); dn1 = gl.maximum(u1 - 0.25, 0.0)
        o1 = (r1 * ((up1 - dn1) * (up1 + dn1) * 2.0)).to(gl.float8e5)
        out_f8 = gl.reshape(gl.permute(gl.join(o0, o1), (0, 2, 1)), [BM, BN])
    else:
        up = gl.maximum(u_full + 0.25, 0.0)
        down = gl.maximum(u_full - 0.25, 0.0)
        response = (up - down) * (up + down) * 2.0
        val = (raw_val * response) * FC_SCALE
        out_f8 = gl.maximum(gl.minimum(val, 57344.0), -57344.0).to(gl.float8e5)

    gl.thread_barrier()
    N_OT_REP: gl.constexpr = (2 * BK) // BM
    ep_ot = wsm._reinterpret(gl.float8e5, [N_OT_REP, BN, BM], out_t_desc.layout).index(0)
    ep_ot.store(out_f8.permute((1, 0)))
    fence_async_shared()
    gl.thread_barrier()
    tma.async_copy_shared_to_global(out_t_desc, [out_idx * N + n0, m0], ep_ot)

    tma.store_wait(0)


@gluon.jit
def _cut_mlp_e5m2_t_bm128_fused_k(
    a_desc, wt_desc, u_desc, out_t_desc, raw_desc, SA_ROW, S8, SW,
    XxStack, RrStack, CxPart,
    M: gl.constexpr, N: gl.constexpr, K: gl.constexpr,
    BM: gl.constexpr, BN: gl.constexpr, BK: gl.constexpr, GROUP: gl.constexpr,
    FIRST_OMITTED: gl.constexpr, OMIT_COUNT: gl.constexpr, FIRST_LAYER: gl.constexpr, NW: gl.constexpr,
    SPLIT_TOP: gl.constexpr, FC_SCALE: gl.constexpr, U_FP8: gl.constexpr = True, USE_TC4: gl.constexpr = True,
    SLOT_OFF: gl.constexpr = 0, SPLIT_TOP_6: gl.constexpr = False, TC_MASK: gl.constexpr = 31,
):
    """BM=128 BN=128 BK=128 NW=8 (64KB -> 2 CTA/SM, 2x fewer CTAs & weight TMA!) fused cut_mlp + tc2048."""
    pid = gl.program_id(0); out_idx = gl.program_id(1); out_slot = out_idx + SLOT_OFF
    layer = out_slot + FIRST_LAYER
    if OMIT_COUNT:
        layer += OMIT_COUNT * (layer >= FIRST_OMITTED).to(gl.int32)
    NM: gl.constexpr = M // BM; NN: gl.constexpr = N // BN
    grp = pid // (GROUP * NN); first = grp * GROUP
    gsz = gl.minimum(NM - first, GROUP)
    pm = first + (pid % (GROUP * NN)) % gsz
    pn = (pid % (GROUP * NN)) // gsz
    m0 = pm * BM; n0 = pn * BN
    a_row0 = (gl.where(layer == 4, 5, gl.maximum(layer - 3, 0)) if SPLIT_TOP_6 else (gl.maximum(layer - 3, 0) if SPLIT_TOP else gl.minimum(gl.maximum(layer - 3, 0), 3))) * M + m0
    w_row0 = layer * N + n0

    asm = gl.allocate_shared_memory(gl.float8e4nv, [2, BM, BK], a_desc.layout)
    wsm = gl.allocate_shared_memory(gl.float8e4nv, [2, BN, BK], wt_desc.layout)
    bar = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    NBYTES: gl.constexpr = BM * BK + BN * BK
    for si in gl.static_range(2):
        mbarrier.init(bar.index(si), count=1); mbarrier.expect(bar.index(si), NBYTES)
        tma.async_copy_global_to_shared(a_desc, [a_row0, si * BK], bar.index(si), asm.index(si))
        tma.async_copy_global_to_shared(wt_desc, [w_row0, si * BK], bar.index(si), wsm.index(si))
    mma_l: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 32])
    acc = gl.zeros([BM, BN], gl.float32, mma_l)
    mbarrier.wait(bar.index(0), 0)
    acc = warpgroup_mma(asm.index(0), wsm.index(0).permute((1, 0)), acc, use_acc=False, is_async=True)
    mbarrier.wait(bar.index(1), 0)
    acc = warpgroup_mma(asm.index(1), wsm.index(1).permute((1, 0)), acc, is_async=True)
    acc = warpgroup_mma_wait(1, deps=[acc]); gl.thread_barrier()
    mbarrier.expect(bar.index(0), NBYTES)
    tma.async_copy_global_to_shared(a_desc, [a_row0, 2 * BK], bar.index(0), asm.index(0))
    tma.async_copy_global_to_shared(wt_desc, [w_row0, 2 * BK], bar.index(0), wsm.index(0))
    mbarrier.wait(bar.index(0), 1)
    acc = warpgroup_mma(asm.index(0), wsm.index(0).permute((1, 0)), acc, is_async=True)
    acc = warpgroup_mma_wait(1, deps=[acc]); gl.thread_barrier()
    mbarrier.expect(bar.index(1), NBYTES)
    tma.async_copy_global_to_shared(a_desc, [a_row0, 3 * BK], bar.index(1), asm.index(1))
    tma.async_copy_global_to_shared(wt_desc, [w_row0, 3 * BK], bar.index(1), wsm.index(1))
    mbarrier.wait(bar.index(1), 1)
    acc = warpgroup_mma(asm.index(1), wsm.index(1).permute((1, 0)), acc, is_async=True)
    acc = warpgroup_mma_wait(1, deps=[acc]); gl.thread_barrier()

    # For BM=128, BN=128, BK=128, wsm[0] is 16KB == [128, 128] fp8!
    ep_u = wsm._reinterpret(gl.float8e4nv, [2, BM, BN], u_desc.layout).index(0)
    mbarrier.expect(bar.index(0), BM * BN)
    tma.async_copy_global_to_shared(u_desc, [layer * M + m0, n0], bar.index(0), ep_u)

    rm = m0 + gl.arange(0, BM, gl.SliceLayout(1, mma_l))
    sc_idx = layer if SPLIT_TOP else gl.where(layer < 4, layer, gl.minimum(layer + 1, 7))
    gain = gl.where((layer >= 4) & (layer < 7), gl.load(S8 + gl.minimum(layer + 1, 7)), gl.full((), 1.0, gl.float32))
    scale_row = gl.load(SA_ROW + sc_idx.to(gl.int64) * M + rm.to(gl.int64), eviction_policy='evict_first') * (gain * gl.load(SW + layer))
    acc = warpgroup_mma_wait(0, deps=[acc]); mbarrier.wait(bar.index(0), 0)
    for si in gl.static_range(2): mbarrier.invalidate(bar.index(si))

    projection_step: gl.constexpr = 0.5
    tangent_step: gl.constexpr = 1.0
    raw_val = acc * (scale_row * (FC_SCALE * (0.5 / projection_step)))[:, None]
    r0, r1 = gl.split(gl.permute(gl.reshape(raw_val, [BM, 2, 64]), (0, 2, 1)))
    u_full = ep_u.load(mma_l).to(gl.float32)
    u0, u1 = gl.split(gl.permute(gl.reshape(u_full, [BM, 2, 64]), (0, 2, 1)))

    if ((TC_MASK == 31) or (((TC_MASK >> out_slot) & 1) != 0)) and (USE_TC4 or (out_slot != 1)):
        h_lay: gl.constexpr = r0.type.layout
        rm_h = m0 + gl.arange(0, BM, gl.SliceLayout(1, h_lay))
        rn_h = gl.arange(0, 64, gl.SliceLayout(0, h_lay))
        xx = gl.load(XxStack + out_slot.to(gl.int64) * M + rm_h.to(gl.int64))
        eps_tc: gl.constexpr = 1.1920928955078125e-7
        inv_tc = gl.rsqrt(xx * (1.0 / 512.0) + eps_tc)
        c_xx = (1.0 / 512.0) + eps_tc * gl.inline_asm_elementwise(
            "rcp.approx.ftz.f32 $0, $1;", "=f,f", [xx], dtype=gl.float32, is_pure=True, pack=1)
        required_proj_sq: gl.constexpr = (projection_step / tangent_step) ** 2
        inv_moved = inv_tc * (1.0 / (1.0 + tangent_step * tangent_step / 512.0))

        rr0 = gl.load(RrStack + out_slot.to(gl.int64) * N + n0 + rn_h)
        proj_sq0 = rr0[None, :] - (u0 * u0) * c_xx[:, None]
        shift0 = gl.where(proj_sq0 >= required_proj_sq, projection_step, 0.0)
        up0 = gl.maximum(u0 + shift0, 0.0); dn0 = gl.maximum(u0 - shift0, 0.0)
        response0 = r0 * (up0 * up0 - dn0 * dn0)
        o0 = response0.to(gl.float8e5)
        cx_acc = -gl.sum(response0 * u0, 1)

        rr1 = gl.load(RrStack + out_slot.to(gl.int64) * N + n0 + 64 + rn_h)
        proj_sq1 = rr1[None, :] - (u1 * u1) * c_xx[:, None]
        shift1 = gl.where(proj_sq1 >= required_proj_sq, projection_step, 0.0)
        up1 = gl.maximum(u1 + shift1, 0.0); dn1 = gl.maximum(u1 - shift1, 0.0)
        response1 = r1 * (up1 * up1 - dn1 * dn1)
        o1 = response1.to(gl.float8e5)
        cx_part = (cx_acc - gl.sum(response1 * u1, 1)) * ((inv_moved * inv_tc * c_xx) * (1.0 / FC_SCALE))
        gl.store(CxPart + (out_slot.to(gl.int64) * M + rm_h.to(gl.int64)) * (N // BN) + pn, cx_part)

        out_f8 = gl.reshape(gl.permute(gl.join(o0, o1), (0, 2, 1)), [BM, BN])
        ep_ot = asm._reinterpret(gl.float8e5, [2, BN, BM], out_t_desc.layout).index(0)
        ep_cc = wsm._reinterpret(gl.float8e5, [2, BM, BN], raw_desc.layout).index(0)
        gl.thread_barrier()
        ep_ot.store(out_f8.permute((1, 0)))
        ep_cc.store(out_f8)
        fence_async_shared(); gl.thread_barrier()
        tma.async_copy_shared_to_global(out_t_desc, [out_idx * N + n0, m0], ep_ot)
        tma.async_copy_shared_to_global(raw_desc, [(out_slot * M + m0).to(gl.int32), n0], ep_cc)
    else:
        r0 *= 2.0 * projection_step
        r1 *= 2.0 * projection_step
        up0 = gl.maximum(u0 + 0.25, 0.0); dn0 = gl.maximum(u0 - 0.25, 0.0)
        o0 = (r0 * ((up0 - dn0) * (up0 + dn0) * 2.0)).to(gl.float8e5)
        up1 = gl.maximum(u1 + 0.25, 0.0); dn1 = gl.maximum(u1 - 0.25, 0.0)
        o1 = (r1 * ((up1 - dn1) * (up1 + dn1) * 2.0)).to(gl.float8e5)
        out_f8 = gl.reshape(gl.permute(gl.join(o0, o1), (0, 2, 1)), [BM, BN])
        ep_ot = asm._reinterpret(gl.float8e5, [2, BN, BM], out_t_desc.layout).index(0)
        gl.thread_barrier()
        ep_ot.store(out_f8.permute((1, 0)))
        fence_async_shared(); gl.thread_barrier()
        tma.async_copy_shared_to_global(out_t_desc, [out_idx * N + n0, m0], ep_ot)
    tma.store_wait(0)


def hidden_credits_e5m2_t(u_stack: torch.Tensor, a_e4: torch.Tensor, a_scales: torch.Tensor,
                          resid_lambdas: torch.Tensor, wt_f8: torch.Tensor, s_w: torch.Tensor,
                          retired=(2, 3), word_slots=None, token_activations=None, fc_scale: float = 256.0,
                          raw_1=None, tc_fused=None, freeze_b04: bool = False, min_live_blk: int = 0,
                          tc_mask: int = 31, hc_done_event=None):
    """Compute L0 BF16 [M, 256] + L1,4,5,6,7 transposed E5M2 [5, 2048, M] for direct FP8 reader_mlp!
    Splits TC-active prefix slots (s64_fused + early hc_done_event) from TC-free suffix slots (fast BM=128)."""
    layers, m, n = u_stack.shape
    k = a_e4.shape[-1]
    assert layers == 8 and k == 512 and n == 2048
    u_fp8 = (u_stack.dtype == torch.float8_e4m3fn)
    split_top = (a_e4.shape[0] >= 5)
    split_top_6 = (a_e4.shape[0] == 6)
    bk, bn = 128, 128

    eff_min = max(min_live_blk, 5 if freeze_b04 else 0)
    fc0 = None
    if eff_min == 0:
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

    slot_off = 3 if eff_min >= 6 else (2 if eff_min >= 5 else (1 if eff_min >= 4 else 0))
    n_out = 5 - slot_off
    fc_e5m2_t = torch.empty((n_out, n, m), device=a_e4.device, dtype=torch.float8_e5m2)
    wd = TensorDescriptor.from_tensor(wt_f8.view(-1, k), [bn, bk],
                                      gl.NVMMASharedLayout.get_default_for([bn, bk], gl.float8e4nv))

    active_tc_mask = tc_mask & (((1 << 5) - 1) ^ ((1 << slot_off) - 1))
    if tc_fused is not None and not tc_fused[4]:
        active_tc_mask &= ~2
    if tc_fused is not None and active_tc_mask != 0:
        tc_lo = (active_tc_mask & -active_tc_mask).bit_length() - 1
        tc_end = active_tc_mask.bit_length()
        # Check if active_tc_mask is a contiguous range [tc_lo, tc_end) -> compile-time constant TC_MASK=31 (0 spills!)
        full_range_mask = ((1 << tc_end) - 1) ^ ((1 << tc_lo) - 1)
        pure_tc = (active_tc_mask == full_range_mask)
        n_pre_notc = max(0, tc_lo - slot_off)
        n_tc = tc_end - tc_lo
        n_post_notc = 5 - tc_end
    else:
        tc_lo = slot_off
        tc_end = slot_off
        pure_tc = False
        n_pre_notc = 0
        n_tc = 0
        n_post_notc = 5 - slot_off

    if n_tc > 0:
        cc_f8, xx_stack, rr_stack, cx_part, use_tc4 = tc_fused
        tc_out_slice = fc_e5m2_t[n_pre_notc:n_pre_notc + n_tc]
        if pure_tc and u_fp8 and m % 128 == 0:
            bm, grp = 128, 8
            ad128 = TensorDescriptor.from_tensor(a_e4.view(-1, k), [bm, bk],
                                                 gl.NVMMASharedLayout.get_default_for([bm, bk], gl.float8e4nv))
            ud128 = TensorDescriptor.from_tensor(u_stack.view(-1, n), [bm, bn],
                                                 gl.NVMMASharedLayout.get_default_for([bm, bn], gl.float8e4nv))
            od128 = TensorDescriptor.from_tensor(tc_out_slice.view(-1, m), [bn, bm],
                                                 gl.NVMMASharedLayout.get_default_for([bn, bm], gl.float8e5))
            rd128 = TensorDescriptor.from_tensor(cc_f8.view(-1, n), [bm, bn],
                                                 gl.NVMMASharedLayout.get_default_for([bm, bn], gl.float8e5))
            _cut_mlp_e5m2_t_bm128_fused_k[((m // bm) * (n // bn), n_tc)](
                ad128, wd, ud128, od128, rd128, a_scales, resid_lambdas, s_w,
                xx_stack, rr_stack, cx_part,
                m, n, k, bm, bn, bk, grp,
                FIRST_OMITTED=retired[0] if retired else 0, OMIT_COUNT=len(retired),
                FIRST_LAYER=1, NW=4, SPLIT_TOP=split_top, FC_SCALE=fc_scale, U_FP8=True, USE_TC4=True,
                SLOT_OFF=tc_lo, SPLIT_TOP_6=split_top_6, TC_MASK=31, num_warps=4)
        else:
            raise AssertionError(f"Expected u_fp8 & m%128==0 for TC MLP, got u_fp8={u_fp8}, m={m}")
        if hc_done_event is not None:
            hc_done_event.record()

    for (ns_off, ns_cnt, out_sl) in ((slot_off, n_pre_notc, fc_e5m2_t[:n_pre_notc]),
                                     (tc_end, n_post_notc, fc_e5m2_t[n_pre_notc + n_tc:])):
        if ns_cnt <= 0:
            continue
        bm = 128 if (u_fp8 and m % 128 == 0) else 64
        grp = 8 if bm == 128 else 16
        ad_n = TensorDescriptor.from_tensor(a_e4.view(-1, k), [bm, bk],
                                            gl.NVMMASharedLayout.get_default_for([bm, bk], gl.float8e4nv))
        u_lay_n = gl.NVMMASharedLayout.get_default_for([bm, bn], gl.float8e4nv if u_fp8 else gl.bfloat16)
        ud_n = TensorDescriptor.from_tensor(u_stack.view(-1, n), [bm, bn], u_lay_n)
        od_n = TensorDescriptor.from_tensor(out_sl.view(-1, m), [bn, bm],
                                            gl.NVMMASharedLayout.get_default_for([bn, bm], gl.float8e5))
        rd_n = (TensorDescriptor.from_tensor(raw_1, [bm, bn], gl.NVMMASharedLayout.get_default_for([bm, bn], gl.bfloat16))
                if raw_1 is not None else od_n)
        kw = {'num_warps': 4, 'maxnreg': 160} if bm == 128 else {'num_warps': 4, 'maxnreg': 112}
        _cut_mlp_e5m2_t_k[((m // bm) * (n // bn), ns_cnt)](
            ad_n, wd, ud_n, od_n, rd_n, a_scales, resid_lambdas, s_w,
            a_scales, a_scales, a_scales,
            m, n, k, bm, bn, bk, grp,
            FIRST_OMITTED=retired[0] if retired else 0, OMIT_COUNT=len(retired),
            FIRST_LAYER=1, NW=4, SPLIT_TOP=split_top, FC_SCALE=fc_scale, U_FP8=u_fp8,
            HAS_RAW=(raw_1 is not None), SLOT_OFF=ns_off,
            SPLIT_TOP_6=split_top_6, **kw)
    return fc0, fc_e5m2_t


def tc2048_compute_v4_fp8(
    cc_f8: torch.Tensor, cx_part: torch.Tensor, hid_stack: torch.Tensor,
    mid_tc_stack: torch.Tensor, xx_tc_stack: torch.Tensor,
    wfc_f8_t: torch.Tensor, wfc_sc: torch.Tensor, wfc7_bf16: torch.Tensor,
    r5_idx: torch.Tensor, r6_idx: torch.Tensor, r7_idx: torch.Tensor,
    use_tc4: bool, fc_scale: float = 256.0, k_late: int = 32, freeze_b04: bool = False, min_live_blk: int = 0,
    skip_b7_routed: bool = False, tc_mask: int = 31,
):
    eff_min = max(min_live_blk, 5 if freeze_b04 else 0)
    slot_off = 3 if eff_min >= 6 else (2 if eff_min >= 5 else (1 if eff_min >= 4 else 0))
    m = hid_stack.shape[1]
    dev = hid_stack.device
    active_mask = tc_mask & (((1 << 5) - 1) ^ ((1 << slot_off) - 1))
    if not use_tc4:
        active_mask &= ~2
    if active_mask == 0:
        return None, None
    lo_slot = (active_mask & -active_mask).bit_length() - 1
    hi_slot = active_mask.bit_length()
    av_all = torch.empty((5, m, 512), device=dev, dtype=torch.bfloat16)
    bm, bn, bk, stages, nw = 128, 256, 128, 4, 8
    ad = TensorDescriptor.from_tensor(cc_f8.view(-1, 2048), [bm, bk],
                                      gl.NVMMASharedLayout.get_default_for([bm, bk], gl.float8e5))
    bd = TensorDescriptor.from_tensor(wfc_f8_t.view(-1, 2048), [bn, bk],
                                      gl.NVMMASharedLayout.get_default_for([bn, bk], gl.float8e4nv))
    xd = TensorDescriptor.from_tensor(mid_tc_stack.view(-1, 512), [bm, bn],
                                      gl.NVMMASharedLayout.get_default_for([bm, bn], gl.bfloat16))
    avd = TensorDescriptor.from_tensor(av_all.view(-1, 512), [bm, bn],
                                       gl.NVMMASharedLayout.get_default_for([bm, bn], gl.bfloat16))
    _tc_fp8_gemm_k[((m // bm) * (512 // bn), hi_slot - lo_slot)](
        ad, bd, xd, avd, wfc_sc, cx_part, xx_tc_stack,
        M=m, N=512, K=2048, BM=bm, BN=bn, BK=bk, STAGES=stages, NW=nw,
        INV_SCALE=1.0 / fc_scale, USE_TC4=use_tc4, SLOT_OFF=lo_slot, TC_MASK=(31 if tc_mask == 31 else active_mask),
        num_warps=nw, maxnreg=224)

    assert skip_b7_routed
    return av_all, av_all[4]





@triton.jit
def _amax_cproj_kernel(BaseCP, CP_STRIDE: tl.constexpr, MaxBits, Reader5=None, OMIT_MID: tl.constexpr = False,
                       SKIP_L3: tl.constexpr = False, HALF_BLK0: tl.constexpr = False, SKIP_PID: tl.constexpr = 0):
    blk = tl.program_id(0).to(tl.int64)
    pid1 = tl.program_id(1) + SKIP_PID
    if Reader5 is not None:
        if pid1 >= 6:
            # pid1==6 -> F7 (slot 2), pid1==7 -> F6 (slot 3), pid1==8 -> F5 (slot 8)
            off_l = tl.where(pid1 == 6, 2 * CP_STRIDE, tl.where(pid1 == 7, CP_STRIDE, 0))
            dst = tl.where(pid1 == 6, 2, tl.where(pid1 == 7, 3, 8))
            ptr = Reader5 + off_l
            start = blk * 65536
            mx = tl.full((), 1.0e-12, dtype=tl.float32)
            for off in tl.static_range(0, 65536, 4096):
                idx = start + off + tl.arange(0, 4096)
                v1 = tl.load(ptr + idx, eviction_policy='evict_last').to(tl.float32)
                mx = tl.maximum(mx, tl.max(tl.abs(v1), 0))
            tl.atomic_max(MaxBits + dst, mx.to(tl.int32, bitcast=True))
            return
    layer = pid1
    if OMIT_MID:
        layer += 2 * (layer >= 2).to(tl.int32)
    elif SKIP_L3:
        layer += (layer >= 3).to(tl.int32)
    ptr = BaseCP + layer.to(tl.int64) * CP_STRIDE
    if HALF_BLK0:
        if layer == 0:
            rn = tl.arange(0, 1024)
            mx0 = tl.full((), 1.0e-12, dtype=tl.float32)
            for dr in tl.static_range(0, 32, 8):
                rm = blk * 32 + dr + tl.arange(0, 8)
                v0 = tl.load(ptr + rm[:, None] * 2048 + rn[None, :], eviction_policy='evict_last').to(tl.float32)
                mx0 = tl.maximum(mx0, tl.max(tl.abs(v0)))
            tl.atomic_max(MaxBits + layer, mx0.to(tl.int32, bitcast=True))
            return
    start = blk * 65536
    mx = tl.full((), 1.0e-12, dtype=tl.float32)
    for off in tl.static_range(0, 65536, 4096):
        idx = start + off + tl.arange(0, 4096)
        v1 = tl.load(ptr + idx, eviction_policy='evict_last').to(tl.float32)
        mx = tl.maximum(mx, tl.max(tl.abs(v1), 0))
    tl.atomic_max(MaxBits + layer, mx.to(tl.int32, bitcast=True))


@triton.jit
def _transpose_quant_cproj_kernel(BaseCP, CP_STRIDE: tl.constexpr, MaxBits, Scales, Out8F8,
                                  Out4BF=None, Reader5=None, OutFC567_F8=None, Wcp567Sq=None,
                                  OMIT_MID: tl.constexpr = False, SKIP_L3: tl.constexpr = False,
                                  HALF_BLK0: tl.constexpr = False, SKIP_PID: tl.constexpr = 0):
    """Transpose & E4M3-quantize active c_proj weights; emit E4M3 w_fc[5..7] and exact W_cp[5..7] row sq norms."""
    pid = tl.program_id(0)
    layer = tl.program_id(1).to(tl.int64) + SKIP_PID
    if OMIT_MID:
        layer += 2 * (layer >= 2).to(tl.int64)
    elif SKIP_L3:
        layer += (layer >= 3).to(tl.int64)
    tn = pid % 32
    if HALF_BLK0 and layer == 0:
        if tn >= 16:
            return
    rm = (pid // 32) * 64 + tl.arange(0, 64)
    rn = tn * 64 + tl.arange(0, 64)
    am = tl.maximum(tl.load(MaxBits + layer).to(tl.float32, bitcast=True), 1.0e-12)
    if pid == 0:
        tl.store(Scales + layer, am * (1.0 / 448.0))
    in_off = layer * CP_STRIDE + rm[:, None].to(tl.int64) * 2048 + rn[None, :]
    tile = tl.load(BaseCP + in_off, eviction_policy='evict_first')
    t_bf = tl.trans(tile)
    out_off = rn[:, None].to(tl.int64) * 512 + rm[None, :]
    t_f = t_bf.to(tl.float32)
    if Out4BF is not None:
        if layer >= 4:
            tl.store(Out4BF + (layer - 4) * (2048 * 512) + out_off, t_bf, eviction_policy='evict_first')
    if Reader5 is not None:
        if layer >= 5:
            reader = tl.load(Reader5 + (layer - 5) * CP_STRIDE + out_off, eviction_policy='evict_first')
            fc_slot = tl.where(layer == 5, 8, tl.where(layer == 6, 3, 2))
            am_fc = tl.maximum(tl.load(MaxBits + fc_slot).to(tl.float32, bitcast=True), 1.0e-12)
            if pid == 0:
                tl.store(Scales + fc_slot, am_fc * (1.0 / 448.0))
            fc_f8 = tl.minimum(tl.maximum(reader.to(tl.float32) * (448.0 / am_fc), -448.0), 448.0).to(tl.float8e4nv)
            tl.store(OutFC567_F8 + (layer - 5) * (2048 * 512) + out_off, fc_f8, eviction_policy='evict_first')
            if Wcp567Sq is not None:
                tl.atomic_add(Wcp567Sq + (layer - 5) * 2048 + rn, tl.sum(t_f * t_f, axis=1))
    t_f8 = tl.minimum(tl.maximum(t_f * (448.0 / am), -448.0), 448.0).to(tl.float8e4nv)
    tl.store(Out8F8 + layer * (2048 * 512) + out_off, t_f8, eviction_policy='evict_first')


def prepare_cproj_fp8_into(w_cproj: torch.Tensor, max_bits: torch.Tensor,
                           out_f8: torch.Tensor, out_sc: torch.Tensor, retired=()):
    assert w_cproj.shape == (8, 512, 2048) and w_cproj.stride(1) == 2048 and w_cproj.stride(2) == 1
    cp_stride = w_cproj.stride(0)
    max_bits.zero_()
    omit_mid = retired == (2, 3)
    skip_l3 = retired == (3,)
    n_layers = 6 if omit_mid else (7 if skip_l3 else 8)
    _amax_cproj_kernel[(16, n_layers)](w_cproj, cp_stride, max_bits, OMIT_MID=omit_mid, SKIP_L3=skip_l3, num_warps=8)
    _transpose_quant_cproj_kernel[((512 // 64) * (2048 // 64), n_layers)](
        w_cproj, cp_stride, max_bits, out_sc, out_f8, OMIT_MID=omit_mid, SKIP_L3=skip_l3, num_warps=4)



@triton.jit
def _fused_quant_cproj_cfc_k(
    BaseCP, CP_STRIDE: tl.constexpr, AmaxV4, Scales9, Out8F8,
    Wfc0, Wfc1, Wfc2, Wfc3, Wfc4, WfcF8T, WfcSc, OutFC567_F8,
    OMIT_MID: tl.constexpr = True, HALF_BLK0: tl.constexpr = True,
    SKIP_PID: tl.constexpr = 0, TC_SLOT_OFF: tl.constexpr = 0, DO_TC_WFC: tl.constexpr = True,
):
    """Single-read zero-amax fused E4M3 quant/transpose using ANVIL-published BF16 amax bits."""
    pid = tl.program_id(0)
    pid1 = tl.program_id(1)
    n_cp: tl.constexpr = 6 - SKIP_PID
    tn128 = (pid % 16).to(tl.int64)
    tm128 = (pid // 16).to(tl.int64)
    ar128 = tl.arange(0, 128).to(tl.int64)
    if pid1 < n_cp:
        layer = (pid1 + SKIP_PID).to(tl.int64)
        if OMIT_MID:
            layer += 2 * (layer >= 2).to(tl.int64)
        if HALF_BLK0 and layer == 0 and tn128 >= 8:
            return
        rm_cp = tm128 * 128 + ar128
        rn_cp = tn128 * 128 + ar128
        am = tl.maximum(tl.load(AmaxV4 + layer * 4).to(tl.float32, bitcast=True), 1.0e-12)
        if pid == 0:
            tl.store(Scales9 + layer, am * (1.0 / 448.0))
        tile = tl.load(BaseCP + layer * CP_STRIDE + rm_cp[:, None] * 2048 + rn_cp[None, :], eviction_policy='evict_first')
        t_f8 = tl.minimum(tl.maximum(tl.trans(tile).to(tl.float32) * (448.0 / am), -448.0), 448.0).to(tl.float8e4nv)
        tl.store(Out8F8 + layer * (2048 * 512) + rn_cp[:, None] * 512 + rm_cp[None, :], t_f8, eviction_policy='evict_first')
    else:
        slot = (pid1 - n_cp + TC_SLOT_OFF).to(tl.int64)
        blk = tl.where(slot == 0, 1, slot + 3).to(tl.int64)
        rk = tn128 * 128 + ar128
        rn = tm128 * 128 + ar128
        off_in = rk[:, None] * 512 + rn[None, :]
        am = tl.maximum(tl.load(AmaxV4 + blk * 4 + 1).to(tl.float32, bitcast=True), 1.0e-12)
        if pid == 0:
            tl.store(WfcSc + slot, am * (1.0 / 448.0))
            if slot >= 2:
                fc_slot = tl.where(slot == 2, 8, tl.where(slot == 3, 3, 2))
                tl.store(Scales9 + fc_slot, am * (1.0 / 448.0))
        if slot == 0:
            w = tl.load(Wfc0 + off_in, eviction_policy='evict_first').to(tl.float32)
        elif slot == 1:
            w = tl.load(Wfc1 + off_in, eviction_policy='evict_first').to(tl.float32)
        elif slot == 2:
            w = tl.load(Wfc2 + off_in, eviction_policy='evict_first').to(tl.float32)
        elif slot == 3:
            w = tl.load(Wfc3 + off_in, eviction_policy='evict_first').to(tl.float32)
        else:
            w = tl.load(Wfc4 + off_in, eviction_policy='evict_first').to(tl.float32)
        q_raw = tl.minimum(tl.maximum(w * (448.0 / am), -448.0), 448.0).to(tl.float8e4nv)
        if slot >= 2:
            tl.store(OutFC567_F8 + (slot - 2) * (2048 * 512) + off_in, q_raw, eviction_policy='evict_first')
        if DO_TC_WFC:
            tl.store(WfcF8T + (slot * 512 + rn[:, None]) * 2048 + rk[None, :], tl.trans(q_raw), eviction_policy='evict_first')


def prepare_mlp_tables_fused(w_cp, tc_cfcs, cut_symm, min_live_blk: int = 0, mlp_min: int = 0, tc_mask: int = 31):
    """Zero-amax single-pass fused replacement for prepare_wfc_fp8_rr + prepare_cproj_fp8."""
    dev = w_cp[0].device
    cp_stride = (w_cp[1].data_ptr() - w_cp[0].data_ptr()) // 2
    assert all((w_cp[i].data_ptr() - w_cp[0].data_ptr()) // 2 == i * cp_stride for i in range(8))
    skip_pid = 4 if mlp_min >= 6 else (3 if mlp_min >= 5 else (2 if mlp_min >= 4 else (1 if mlp_min >= 1 else 0)))
    tc_slot_off = 3 if min_live_blk >= 6 else (2 if min_live_blk >= 5 else (1 if min_live_blk >= 4 else 0))
    active_tc = tc_mask & (((1 << 5) - 1) ^ ((1 << tc_slot_off) - 1))
    do_tc = (active_tc != 0)
    fc_lo = tc_slot_off if do_tc else 2
    n_cp = 6 - skip_pid
    n_fc = 5 - fc_lo
    scales9 = torch.empty((9,), device=dev, dtype=torch.float32)
    out8_f8 = torch.empty((8, 2048, 512), device=dev, dtype=torch.float8_e4m3fn)
    out_fc567_f8 = torch.empty((3, 2048, 512), device=dev, dtype=torch.float8_e4m3fn)
    wfc_f8_t = torch.empty((5, 512, 2048), device=dev, dtype=torch.float8_e4m3fn)
    wfc_sc = torch.empty((5,), device=dev, dtype=torch.float32)
    _fused_quant_cproj_cfc_k[(64, n_cp + n_fc)](
        w_cp[0], cp_stride, cut_symm.mlp_amax_v4, scales9, out8_f8,
        tc_cfcs[0], tc_cfcs[1], tc_cfcs[2], tc_cfcs[3], tc_cfcs[4], wfc_f8_t, wfc_sc, out_fc567_f8,
        OMIT_MID=True, HALF_BLK0=True, SKIP_PID=skip_pid, TC_SLOT_OFF=fc_lo, DO_TC_WFC=do_tc, num_warps=8)
    wcp567_sq = cut_symm.mlp_wcp567_sq
    packed6 = (out_fc567_f8[1], wcp567_sq[1:3], out8_f8[6], out8_f8[7], out_fc567_f8[2], scales9)
    packed5 = (out_fc567_f8[0], wcp567_sq[0], out8_f8[5], scales9)
    tc_pack = (wfc_f8_t, wfc_sc, cut_symm.mlp_rr_stack)
    return tc_pack, packed6, packed5, (out8_f8, scales9)


class MLPPublication:
    def __init__(self, anvil, model, group, cut_symm=None):
        self.group = group
        self.cut_symm = cut_symm
        self.group_index = len(anvil.rank_groups) - 1
        rank, world = dist.get_rank(), dist.get_world_size()
        self.master = anvil.rank_stores[self.group_index].view(world, -1)[rank]
        layers = model.transformer.h
        hidden, width = layers[0].mlp.c_fc.weight.shape
        send_proto = torch.empty_like(self.master, dtype=torch.bfloat16)
        assert cut_symm is not None
        self.network = None
        self.received = cut_symm.mlp_recv
        self.send = send_proto
        self.graph = None
        self.weight_norms = self.master.new_empty((2, hidden))
        self.weights = {}
        self.send_views = []
        self.recv_self_views = []
        local = {}
        for index in anvil.rank_groups[self.group_index]:
            parameters = anvil.batches[index][0]
            shape = parameters[0].shape
            kind = 'c_fc' if shape == (hidden, width) else 'c_proj'
            start = anvil.rank_offsets[index]
            stop = start + parameters[0].numel()
            local[kind] = self.master[start:stop].view(shape)
            self.send_views.append(self.send[start:stop].view(1, *shape))
            self.recv_self_views.append(self.received[rank, start:stop].view(1, *shape))
            for layer in range(len(parameters)):
                name = f'transformer.h.{layer}.mlp.{kind}'
                self.weights[name] = self.received[layer, start:stop].view(shape)
        self.reader, self.writer = local['c_fc'], local['c_proj']
        self.published = torch.cuda.Event(external=True)
        self.published.record()

    @torch.no_grad()
    def initialize(self, async_op=False):
        self.send.copy_(self.master)
        self.weight_norms[0].copy_(self.reader.norm(dim=1))
        self.weight_norms[1].copy_(self.writer.norm(dim=0))
        self.cut_symm.publish_mlp_weights_full(self.send)
        if not async_op:
            self.published.record()
        return None
