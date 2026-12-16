"""Causal windowed forward attention in Hopper Gluon using separate K/V mbarriers and bounded fixed-pivot softmax.
Supports optional clean block-attention root mean energy BlockMass[head, q_tile, k_tile] emission for unbiased HT sampling."""

import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import mbarrier, tma, warpgroup_mma, warpgroup_mma_wait
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor
from ptx_helpers import _bf16

LOG2E = gl.constexpr(1.4426950408889634)
SCALE_LOG2E = gl.constexpr(0.125 * 1.4426950408889634)


@gluon.jit
def _rcp_approx(x):
    return gl.inline_asm_elementwise("rcp.approx.ftz.f32 $0, $1;", "=f,f", [x], dtype=gl.float32, is_pure=True, pack=1)


@gluon.jit
def _load_pair(keys, values, barrier, ksm, vsm, slot, row, active, BS: gl.constexpr):
    mbarrier.expect(barrier.index(slot), 2 * BS * 64 * 2, pred=active)
    tma.async_copy_global_to_shared(keys, [row, 0], barrier.index(slot), ksm.index(slot), pred=active)
    tma.async_copy_global_to_shared(values, [row, 0], barrier.index(slot), vsm.index(slot), pred=active)


@gluon.jit
def _load_one(desc, bar, sm, slot, row, active, BS: gl.constexpr):
    mbarrier.expect(bar.index(slot), BS * 64 * 2, pred=active)
    tma.async_copy_global_to_shared(desc, [row, 0], bar.index(slot), sm.index(slot), pred=active)


@gluon.jit
def _prep_mass(
    scores,
    denom,
    second,
    third,
    qpos,
    kpos,
    start,
    block,
    W: gl.constexpr,
    BQ: gl.constexpr,
    BS: gl.constexpr,
    v_left: gl.constexpr,
    SAVE_CONCENTRATION: gl.constexpr,
    MASK: gl.constexpr = -1,
):
    edge = (block * BS + BS - 1 > start) | (start + BQ - 1 - block * BS > W)
    exponent = scores * SCALE_LOG2E
    if MASK == 2:
        exponent = gl.where(qpos[:, None] >= (block * BS + kpos)[None, :], exponent, -float("inf"))
    elif MASK == -1 and edge:
        lag = qpos[:, None] - (block * BS + kpos)[None, :]
        exponent = gl.where((lag >= 0) & (lag <= W), exponent, -float("inf"))
    mass = gl.exp2(exponent)
    denom += gl.sum(mass, axis=1)
    if SAVE_CONCENTRATION:
        sq = mass * mass
        second += gl.sum(sq, axis=1)
        third += gl.sum(sq * mass, axis=1)
    prob = gl.convert_layout(mass.to(gl.bfloat16), v_left)
    return denom, second, third, prob


@gluon.jit
def _prep_mass_rs(
    scores,
    denom,
    qpos,
    kpos,
    start,
    block,
    W: gl.constexpr,
    BQ: gl.constexpr,
    BS: gl.constexpr,
    v_left: gl.constexpr,
    MASK: gl.constexpr = -1,
):
    edge = (block * BS + BS - 1 > start) | (start + BQ - 1 - block * BS > W)
    exponent = scores * SCALE_LOG2E
    if MASK == 2:
        exponent = gl.where(qpos[:, None] >= (block * BS + kpos)[None, :], exponent, -float("inf"))
    elif MASK == -1 and edge:
        lag = qpos[:, None] - (block * BS + kpos)[None, :]
        exponent = gl.where((lag >= 0) & (lag <= W), exponent, -float("inf"))
    mass = gl.exp2(exponent)
    rs = gl.sum(mass, axis=1)
    denom = denom + rs
    prob = gl.convert_layout(mass.to(gl.bfloat16), v_left)
    return denom, gl.sum(mass * mass, axis=1), prob


@gluon.jit
def _direct_attention_cut(
    queries,
    keys,
    values,
    Out,
    LSE,
    Concentration,
    T: gl.constexpr,
    W: gl.constexpr,
    BQ: gl.constexpr,
    BS: gl.constexpr,
    SAVE_CONCENTRATION: gl.constexpr,
    KEEP: gl.constexpr,
    GROUP: gl.constexpr,
    FarMass=None,
    BlockMass=None,
    SUBDIAG: gl.constexpr = False,
):
    head = gl.program_id(0) // GROUP
    if KEEP < 8:
        head = (head // KEEP) * 8 + head % KEEP
    tile = T // BQ - 1 - (gl.program_id(1) * GROUP + gl.program_id(0) % GROUP)
    start = tile * BQ
    out_base = (head // 8) * T
    out_channel = (head % 8) * 64
    base = head * T
    first = gl.maximum(0, (start - W) // BS)
    stop = (start + BQ - 1) // BS + 1
    n_blocks = stop - first
    NT: gl.constexpr = T // BQ

    qsm = gl.allocate_shared_memory(gl.bfloat16, [BQ, 64], queries.layout)
    ksm = gl.allocate_shared_memory(gl.bfloat16, [2, BS, 64], keys.layout)
    vsm = gl.allocate_shared_memory(gl.bfloat16, [2, BS, 64], values.layout)
    MAX_B: gl.constexpr = 16 if (T <= 1024 or W <= 1024) else 32
    if BlockMass is not None:
        tsm = gl.allocate_shared_memory(gl.float32, [MAX_B, BQ], gl.SwizzledSharedLayout(1, 1, 1, [0]))
    qbar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    kbar = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    vbar = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    mbarrier.init(qbar, count=1)
    for j in gl.static_range(2):
        mbarrier.init(kbar.index(j), count=1)
        mbarrier.init(vbar.index(j), count=1)

    mbarrier.expect(qbar, BQ * 64 * 2)
    tma.async_copy_global_to_shared(queries, [base + start, 0], qbar, qsm)
    _load_one(keys, kbar, ksm, 0, base + first * BS, True, BS)
    _load_one(values, vbar, vsm, 0, base + first * BS, True, BS)
    _load_one(keys, kbar, ksm, 1, base + (first + 1) * BS, first + 1 < stop, BS)
    _load_one(values, vbar, vsm, 1, base + (first + 1) * BS, first + 1 < stop, BS)

    s_layout: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, BS, 16])
    o_layout: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 64, 16])
    v_left: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=o_layout, k_width=2)
    row_lay: gl.constexpr = gl.SliceLayout(1, s_layout)
    qpos = start + gl.arange(0, BQ, row_lay)
    kpos = gl.arange(0, BS, gl.SliceLayout(0, s_layout))
    zero = gl.full([BQ, BS], 0.0, gl.float32, s_layout)
    denom = gl.full([BQ], 0.0, gl.float32, row_lay)
    second = denom
    far = denom
    third = denom
    numer = gl.full([BQ, 64], 0.0, gl.float32, o_layout)

    mbarrier.wait(qbar, 0)
    mbarrier.wait(kbar.index(0), 0)
    scores = warpgroup_mma(qsm, ksm.index(0).permute((1, 0)), zero, use_acc=False, is_async=True)
    scores = warpgroup_mma_wait(0, deps=[scores])

    if n_blocks == 1:
        denom, second, third, prob = _prep_mass(
            scores, denom, second, third, qpos, kpos, start, first, W, BQ, BS, v_left, SAVE_CONCENTRATION, 2 if W >= T and BQ == BS else -1
        )
        mbarrier.wait(vbar.index(0), 0)
        numer = warpgroup_mma(prob, vsm.index(0), numer, is_async=True)
        numer, prob = warpgroup_mma_wait(0, deps=[numer, prob])
    else:
        gl.thread_barrier()
        _load_one(keys, kbar, ksm, 0, base + (first + 2) * BS, first + 2 < stop, BS)
        if BlockMass is not None:
            denom, rs, prev_prob = _prep_mass_rs(scores, denom, qpos, kpos, start, first, W, BQ, BS, v_left, 0 if W >= T and BQ == BS else -1)
            if first < (stop - 1 if SUBDIAG else stop - 2):
                tsm.index(0).store(rs)
        else:
            denom, second, third, prev_prob = _prep_mass(
                scores, denom, second, third, qpos, kpos, start, first, W, BQ, BS, v_left, SAVE_CONCENTRATION, 0 if W >= T and BQ == BS else -1
            )
        if FarMass is not None:
            far = gl.where(first == stop - 3, denom, far)
        mbarrier.wait(kbar.index(1), 0)
        following = warpgroup_mma(qsm, ksm.index(1).permute((1, 0)), zero, use_acc=False, is_async=True)
        mbarrier.wait(vbar.index(0), 0)
        numer = warpgroup_mma(prev_prob, vsm.index(0), numer, is_async=True)
        scores = warpgroup_mma_wait(1, deps=[following])

        for block in range(first + 1, stop - 1):
            index = block - first
            slot = index & 1
            nxt = slot ^ 1
            gl.thread_barrier()
            _load_one(keys, kbar, ksm, slot, base + (block + 2) * BS, block + 2 < stop, BS)
            if BlockMass is not None:
                denom, rs, prob = _prep_mass_rs(scores, denom, qpos, kpos, start, block, W, BQ, BS, v_left, 0 if (BQ == BS and W % BS == 0) else -1)
                if block < (stop - 1 if SUBDIAG else stop - 2):
                    tsm.index(index).store(rs)
            else:
                denom, second, third, prob = _prep_mass(
                    scores, denom, second, third, qpos, kpos, start, block, W, BQ, BS, v_left, SAVE_CONCENTRATION, 0 if (BQ == BS and W % BS == 0) else -1
                )
            if FarMass is not None:
                far = gl.where(block == stop - 3, denom, far)
            mbarrier.wait(kbar.index(nxt), ((index + 1) >> 1) & 1)
            following = warpgroup_mma(qsm, ksm.index(nxt).permute((1, 0)), zero, use_acc=False, is_async=True)
            numer, prev_prob = warpgroup_mma_wait(1, deps=[numer, prev_prob])
            gl.thread_barrier()
            _load_one(values, vbar, vsm, nxt, base + (block + 1) * BS, block + 1 < stop, BS)
            mbarrier.wait(vbar.index(slot), (index >> 1) & 1)
            numer = warpgroup_mma(prob, vsm.index(slot), numer, is_async=True)
            scores = warpgroup_mma_wait(1, deps=[following])
            prev_prob = prob

        last_idx = stop - 1 - first
        denom, second, third, prob = _prep_mass(
            scores, denom, second, third, qpos, kpos, start, stop - 1, W, BQ, BS, v_left, SAVE_CONCENTRATION, 2 if (BQ == BS and W >= BQ) else -1
        )
        numer, prev_prob = warpgroup_mma_wait(0, deps=[numer, prev_prob])
        mbarrier.wait(vbar.index(last_idx & 1), (last_idx >> 1) & 1)
        numer = warpgroup_mma(prob, vsm.index(last_idx & 1), numer, is_async=True)
        numer, prob = warpgroup_mma_wait(0, deps=[numer, prob])

    mbarrier.invalidate(qbar)
    for j in gl.static_range(2):
        mbarrier.invalidate(kbar.index(j))
        mbarrier.invalidate(vbar.index(j))

    lg2_den = gl.inline_asm_elementwise(
        "{ .reg .f32 f0, f1; mov.b32 f1, $1; lg2.approx.f32 f0, f1; mov.b32 $0, f0; }",
        "=r,r",
        [denom],
        dtype=gl.float32,
        is_pure=True,
        pack=1,
    )
    lse = lg2_den * 0.6931471805599453
    gl.store(LSE + head.to(gl.int64) * T + qpos, lse)
    inv_d = _rcp_approx(denom)
    if FarMass is not None:
        gl.static_assert(BQ == 64 and BS == 64)
        tail = gl.sum(far * inv_d, axis=0) * (1.0 / BQ)
        gl.store(FarMass + head * (T // BQ) + tile, tail)
    if BlockMass is not None:
        gl.static_assert(BQ == 64 and BS == 64)
        n_far = gl.maximum(0, n_blocks - (1 if SUBDIAG else 2))
        if n_far > 0:
            gl.thread_barrier()
            bm_row = (head.to(gl.int64) * NT + tile) * NT + first
            red_lay: gl.constexpr = gl.BlockedLayout([1, 2], [1, 32], [4, 1], [1, 0])
            chunked = tsm._reinterpret(gl.float32, [MAX_B // 4, 4, BQ], gl.SwizzledSharedLayout(1, 1, 1, [1, 0]))
            scale_sq = gl.convert_layout(inv_d * inv_d, gl.SliceLayout(0, red_lay))
            for group_idx in range(0, (n_far + 3) // 4):
                block_nr = group_idx * 4 + gl.arange(0, 4, gl.SliceLayout(1, red_lay))
                squared = chunked.index(group_idx).load(red_lay)
                energy = gl.sqrt(gl.sum(squared * scale_sq[None, :], axis=1) * (1.0 / BQ))
                gl.store(BlockMass + bm_row + block_nr, energy.to(gl.float16), mask=block_nr < n_far)
    if SAVE_CONCENTRATION:
        s2 = second * (inv_d * inv_d)
        factor = gl.maximum(s2 - 2.0 * third * (inv_d * inv_d * inv_d) + s2 * s2, 0.0)
        gl.store(Concentration + head.to(gl.int64) * T + qpos, factor)

    st_lay: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [4, 1], [1, 0])
    inv_o = gl.convert_layout(inv_d, gl.SliceLayout(1, o_layout))
    out_bf = gl.convert_layout(_bf16(numer * inv_o[:, None]), st_lay)
    row = out_base + start + gl.arange(0, BQ, gl.SliceLayout(1, st_lay))
    col = out_channel + gl.arange(0, 64, gl.SliceLayout(0, st_lay))
    gl.store(Out + row[:, None].to(gl.int64) * 512 + col[None, :], out_bf)


def attention_lse_slot(
    q_w: torch.Tensor,
    k_w: torch.Tensor,
    v_w: torch.Tensor,
    lse_w: torch.Tensor,
    slot: int,
    window: int,
    out: torch.Tensor,
    concentration: torch.Tensor = None,
    keep=8,
    clear_tail=True,
    far_mass=None,
    block_mass=None,
    subdiag: bool = False,
) -> torch.Tensor:
    q, k, v = q_w[slot], k_w[slot], v_w[slot]
    b, h, t, d = q.shape
    bq = 64
    bs = 64 if block_mass is not None else (128 if ((t >= 128 and keep == 1) or (b <= 2 and window >= 1024 and t == 1024)) else 64)
    mr = 128 if (window <= 256 or t >= 2048) else (160 if window <= 1024 else 224)
    q_layout = gl.NVMMASharedLayout.get_default_for([bq, d], gl.bfloat16)
    kv_layout = gl.NVMMASharedLayout.get_default_for([bs, d], gl.bfloat16)
    qdesc = TensorDescriptor.from_tensor(q.view(b * h * t, d), [bq, d], q_layout)
    kdesc = TensorDescriptor.from_tensor(k.view(b * h * t, d), [bs, d], kv_layout)
    vdesc = TensorDescriptor.from_tensor(v.view(b * h * t, d), [bs, d], kv_layout)
    if keep < h and clear_tail:
        out[..., keep * d :].zero_()
        lse_w[slot, :, keep:].zero_()
    group = 1 if bs != bq else (2 if b * t <= 4096 else 4)
    assert t % (bq * group) == 0
    _direct_attention_cut[(b * keep * group, t // (bq * group))](
        qdesc,
        kdesc,
        vdesc,
        out,
        lse_w[slot],
        concentration,
        t,
        window,
        bq,
        bs,
        concentration is not None,
        keep,
        GROUP=group,
        FarMass=far_mass,
        BlockMass=block_mass,
        SUBDIAG=subdiag,
        num_warps=4,
        **({} if (bs == 128 or (window == 1024 and t == 1024)) else {'maxnreg': mr}),
    )
    return out



INV_LOG2E = gl.constexpr(0.6931471805599453)


@gluon.jit
def _load_four_v_fa(values, vbar, vsm0, vsm1, vsm2, vsm3, slot, r0, delta, active, BS: gl.constexpr):
    mbarrier.expect(vbar.index(slot), 4 * BS * 64 * 2, pred=active)
    tma.async_copy_global_to_shared(values, [r0, 0], vbar.index(slot), vsm0.index(slot), pred=active)
    tma.async_copy_global_to_shared(values, [r0 + delta, 0], vbar.index(slot), vsm1.index(slot), pred=active)
    tma.async_copy_global_to_shared(values, [r0 + 2 * delta, 0], vbar.index(slot), vsm2.index(slot), pred=active)
    tma.async_copy_global_to_shared(values, [r0 + 3 * delta, 0], vbar.index(slot), vsm3.index(slot), pred=active)


@gluon.jit
def _direct_attention_g4_k(
    queries, keys, values, Out, LSE, Concentration,
    T: gl.constexpr, W: gl.constexpr, BQ: gl.constexpr, BS: gl.constexpr,
    SAVE_CONCENTRATION: gl.constexpr,
    BlockMass=None,
    SUBDIAG: gl.constexpr = True,
    DUP_META: gl.constexpr = False,
):
    """Native 4-head G=4 SYM44 forward attention: 92-96KB SMEM (2 CTA/SM), 2x fewer CTAs/Q@K^T/softmax."""
    grp = gl.program_id(0) // 2
    b_idx = grp // 2
    g_idx = grp % 2
    h0 = g_idx * 4
    head0 = b_idx * 8 + h0
    tile = T // BQ - 1 - (gl.program_id(1) * 2 + gl.program_id(0) % 2)
    start = tile * BQ
    out_base = b_idx * T
    base0 = head0 * T
    first = gl.maximum(0, (start - W) // BS)
    stop = (start + BQ - 1) // BS + 1
    n_blocks = stop - first

    qsm = gl.allocate_shared_memory(gl.bfloat16, [BQ, 64], queries.layout)
    ksm = gl.allocate_shared_memory(gl.bfloat16, [2, BS, 64], keys.layout)
    vsm0 = gl.allocate_shared_memory(gl.bfloat16, [2, BS, 64], values.layout)
    vsm1 = gl.allocate_shared_memory(gl.bfloat16, [2, BS, 64], values.layout)
    vsm2 = gl.allocate_shared_memory(gl.bfloat16, [2, BS, 64], values.layout)
    vsm3 = gl.allocate_shared_memory(gl.bfloat16, [2, BS, 64], values.layout)
    NT: gl.constexpr = T // BQ
    MAX_B: gl.constexpr = 16 if T <= 1024 else 32
    if BlockMass is not None:
        tsm = gl.allocate_shared_memory(gl.float32, [MAX_B, BQ], gl.SwizzledSharedLayout(1, 1, 1, [0]))
    qbar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    kbar = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    vbar = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    mbarrier.init(qbar, count=1)
    for j in gl.static_range(2):
        mbarrier.init(kbar.index(j), count=1)
        mbarrier.init(vbar.index(j), count=1)

    mbarrier.expect(qbar, BQ * 64 * 2)
    tma.async_copy_global_to_shared(queries, [base0 + start, 0], qbar, qsm)
    _load_one(keys, kbar, ksm, 0, base0 + first * BS, True, BS)
    _load_four_v_fa(values, vbar, vsm0, vsm1, vsm2, vsm3, 0, base0 + first * BS, T, True, BS)
    _load_one(keys, kbar, ksm, 1, base0 + (first + 1) * BS, first + 1 < stop, BS)
    _load_four_v_fa(values, vbar, vsm0, vsm1, vsm2, vsm3, 1, base0 + (first + 1) * BS, T, first + 1 < stop, BS)

    s_layout: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, BS, 16])
    o_layout: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 64, 16])
    v_left: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=o_layout, k_width=2)
    qpos = start + gl.arange(0, BQ, gl.SliceLayout(1, s_layout))
    kpos = gl.arange(0, BS, gl.SliceLayout(0, s_layout))
    zero = gl.full([BQ, BS], 0.0, gl.float32, s_layout)
    denom = gl.full([BQ], 0.0, gl.float32, gl.SliceLayout(1, s_layout))
    second = denom
    third = denom
    numer0 = gl.full([BQ, 64], 0.0, gl.float32, o_layout)
    numer1 = gl.full([BQ, 64], 0.0, gl.float32, o_layout)
    numer2 = gl.full([BQ, 64], 0.0, gl.float32, o_layout)
    numer3 = gl.full([BQ, 64], 0.0, gl.float32, o_layout)

    mbarrier.wait(qbar, 0)
    mbarrier.wait(kbar.index(0), 0)
    scores = warpgroup_mma(qsm, ksm.index(0).permute((1, 0)), zero, use_acc=False, is_async=True)
    scores = warpgroup_mma_wait(0, deps=[scores])

    if n_blocks == 1:
        denom, second, third, prob = _prep_mass(
            scores, denom, second, third, qpos, kpos, start, first, W, BQ, BS, v_left, SAVE_CONCENTRATION, 2 if W >= T and BQ == BS else -1)
        mbarrier.wait(vbar.index(0), 0)
        numer0 = warpgroup_mma(prob, vsm0.index(0), numer0, is_async=True)
        numer1 = warpgroup_mma(prob, vsm1.index(0), numer1, is_async=True)
        numer2 = warpgroup_mma(prob, vsm2.index(0), numer2, is_async=True)
        numer3 = warpgroup_mma(prob, vsm3.index(0), numer3, is_async=True)
        numer0, numer1, numer2, numer3, prob = warpgroup_mma_wait(0, deps=[numer0, numer1, numer2, numer3, prob])
    else:
        gl.thread_barrier()
        _load_one(keys, kbar, ksm, 0, base0 + (first + 2) * BS, first + 2 < stop, BS)
        if BlockMass is not None:
            denom, rs, prev_prob = _prep_mass_rs(
                scores, denom, qpos, kpos, start, first, W, BQ, BS, v_left, 0 if W >= T and BQ == BS else -1)
            if SAVE_CONCENTRATION:
                second += rs
            tsm.index(0).store(rs)
        else:
            denom, second, third, prev_prob = _prep_mass(
                scores, denom, second, third, qpos, kpos, start, first, W, BQ, BS, v_left, SAVE_CONCENTRATION, 0 if W >= T and BQ == BS else -1)
        mbarrier.wait(kbar.index(1), 0)
        following = warpgroup_mma(qsm, ksm.index(1).permute((1, 0)), zero, use_acc=False, is_async=True)
        mbarrier.wait(vbar.index(0), 0)
        numer0 = warpgroup_mma(prev_prob, vsm0.index(0), numer0, is_async=True)
        numer1 = warpgroup_mma(prev_prob, vsm1.index(0), numer1, is_async=True)
        numer2 = warpgroup_mma(prev_prob, vsm2.index(0), numer2, is_async=True)
        numer3 = warpgroup_mma(prev_prob, vsm3.index(0), numer3, is_async=True)
        scores = warpgroup_mma_wait(4, deps=[following])

        for block in range(first + 1, stop - 1):
            index = block - first
            slot = index & 1
            nxt = slot ^ 1
            gl.thread_barrier()
            _load_one(keys, kbar, ksm, slot, base0 + (block + 2) * BS, block + 2 < stop, BS)
            if BlockMass is not None:
                denom, rs, prob = _prep_mass_rs(
                    scores, denom, qpos, kpos, start, block, W, BQ, BS, v_left, 0 if W >= T and BQ == BS else -1)
                if SAVE_CONCENTRATION:
                    second += rs
                tsm.index(index).store(rs)
            else:
                denom, second, third, prob = _prep_mass(
                    scores, denom, second, third, qpos, kpos, start, block, W, BQ, BS, v_left, SAVE_CONCENTRATION, 0 if W >= T and BQ == BS else -1)
            mbarrier.wait(kbar.index(nxt), ((index + 1) >> 1) & 1)
            following = warpgroup_mma(qsm, ksm.index(nxt).permute((1, 0)), zero, use_acc=False, is_async=True)
            numer0, numer1, numer2, numer3, prev_prob = warpgroup_mma_wait(1, deps=[numer0, numer1, numer2, numer3, prev_prob])
            gl.thread_barrier()
            _load_four_v_fa(values, vbar, vsm0, vsm1, vsm2, vsm3, nxt, base0 + (block + 1) * BS, T, block + 1 < stop, BS)
            mbarrier.wait(vbar.index(slot), (index >> 1) & 1)
            numer0 = warpgroup_mma(prob, vsm0.index(slot), numer0, is_async=True)
            numer1 = warpgroup_mma(prob, vsm1.index(slot), numer1, is_async=True)
            numer2 = warpgroup_mma(prob, vsm2.index(slot), numer2, is_async=True)
            numer3 = warpgroup_mma(prob, vsm3.index(slot), numer3, is_async=True)
            scores = warpgroup_mma_wait(4, deps=[following])
            prev_prob = prob

        last_idx = stop - 1 - first
        denom, second, third, prob = _prep_mass(
            scores, denom, second, third, qpos, kpos, start, stop - 1, W, BQ, BS, v_left, SAVE_CONCENTRATION, 2 if W >= T and BQ == BS else -1)
        numer0, numer1, numer2, numer3, prev_prob = warpgroup_mma_wait(0, deps=[numer0, numer1, numer2, numer3, prev_prob])
        mbarrier.wait(vbar.index(last_idx & 1), (last_idx >> 1) & 1)
        numer0 = warpgroup_mma(prob, vsm0.index(last_idx & 1), numer0, is_async=True)
        numer1 = warpgroup_mma(prob, vsm1.index(last_idx & 1), numer1, is_async=True)
        numer2 = warpgroup_mma(prob, vsm2.index(last_idx & 1), numer2, is_async=True)
        numer3 = warpgroup_mma(prob, vsm3.index(last_idx & 1), numer3, is_async=True)
        numer0, numer1, numer2, numer3, prob = warpgroup_mma_wait(0, deps=[numer0, numer1, numer2, numer3, prob])

    mbarrier.invalidate(qbar)
    for j in gl.static_range(2):
        mbarrier.invalidate(kbar.index(j))
        mbarrier.invalidate(vbar.index(j))

    lg2_den = gl.inline_asm_elementwise(
        "{ .reg .f32 f0, f1; mov.b32 f1, $1; lg2.approx.f32 f0, f1; mov.b32 $0, f0; }",
        "=r,r", [denom], dtype=gl.float32, is_pure=True, pack=1,
    )
    lse = lg2_den * 0.6931471805599453
    n_meta: gl.constexpr = 4 if DUP_META else 1
    for j in gl.static_range(n_meta):
        gl.store(LSE + (head0 + j).to(gl.int64) * T + qpos, lse)
    inv_d = _rcp_approx(denom)
    if BlockMass is not None:
        gl.static_assert(BQ == 64 and BS == 64)
        n_far = gl.maximum(0, n_blocks - (1 if SUBDIAG else 2))
        if n_far > 0:
            gl.thread_barrier()
            bm_row = ((b_idx * 2 + g_idx).to(gl.int64) * NT + tile) * NT + first
            red_lay: gl.constexpr = gl.BlockedLayout([1, 2], [1, 32], [4, 1], [1, 0])
            chunked = tsm._reinterpret(gl.float32, [MAX_B // 4, 4, BQ], gl.SwizzledSharedLayout(1, 1, 1, [1, 0]))
            scale_sq = gl.convert_layout(inv_d * inv_d, gl.SliceLayout(0, red_lay))
            for group_idx in range(0, (n_far + 3) // 4):
                block_nr = group_idx * 4 + gl.arange(0, 4, gl.SliceLayout(1, red_lay))
                squared = chunked.index(group_idx).load(red_lay)
                energy = gl.sqrt(gl.sum(squared * scale_sq[None, :], axis=1) * (1.0 / BQ))
                gl.store(BlockMass + bm_row + block_nr, energy.to(gl.float16), mask=block_nr < n_far)
    if SAVE_CONCENTRATION:
        s2 = second * (inv_d * inv_d)
        if BlockMass is not None:
            factor = gl.maximum(s2 * (1.0 - s2), 0.0)
        else:
            factor = gl.maximum(s2 - 2.0 * third * (inv_d * inv_d * inv_d) + s2 * s2, 0.0)
        for j in gl.static_range(n_meta):
            gl.store(Concentration + (head0 + j).to(gl.int64) * T + qpos, factor)

    st_lay: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [4, 1], [1, 0])
    inv_o = gl.convert_layout(inv_d, gl.SliceLayout(1, o_layout))
    row = out_base + start + gl.arange(0, BQ, gl.SliceLayout(1, st_lay))
    col0 = h0 * 64 + gl.arange(0, 64, gl.SliceLayout(0, st_lay))
    gl.store(Out + row[:, None].to(gl.int64) * 512 + col0[None, :], gl.convert_layout(_bf16(numer0 * inv_o[:, None]), st_lay))
    gl.store(Out + row[:, None].to(gl.int64) * 512 + (col0 + 64)[None, :], gl.convert_layout(_bf16(numer1 * inv_o[:, None]), st_lay))
    gl.store(Out + row[:, None].to(gl.int64) * 512 + (col0 + 128)[None, :], gl.convert_layout(_bf16(numer2 * inv_o[:, None]), st_lay))
    gl.store(Out + row[:, None].to(gl.int64) * 512 + (col0 + 192)[None, :], gl.convert_layout(_bf16(numer3 * inv_o[:, None]), st_lay))


@gluon.jit
def _qkv_cut_g4_s2_k(
    x_desc, w64_desc, w128_desc, VE, WGate, GateOut, Cos, Sin,
    QW, KW, VW, QueryInv, KeyInv, QuerySq,
    SLOT, HAS_VE: gl.constexpr, B: gl.constexpr, T: gl.constexpr,
    EPS: gl.constexpr, DUP_QK: gl.constexpr = False, TokenIds=None,
):
    """Native G=4 SYM44 Cut QKV: 1x64 Q + 1x64 K + 2x128 V (112KB SMEM, 2 CTA/SM, 2x fewer CTAs/Q/K/RoPE)."""
    BM: gl.constexpr = 64
    BK: gl.constexpr = 64
    KS: gl.constexpr = 8
    STAGES: gl.constexpr = 2
    pid0 = gl.program_id(0)
    h0 = gl.program_id(1) * 4
    tiles_per_row: gl.constexpr = T // BM
    row = pid0 // tiles_per_row
    t0 = (pid0 % tiles_per_row) * BM
    m0 = pid0 * BM

    x_sm = gl.allocate_shared_memory(gl.bfloat16, [STAGES, BM, BK], x_desc.layout)
    wq_sm = gl.allocate_shared_memory(gl.bfloat16, [STAGES, 64, BK], w64_desc.layout)
    wk_sm = gl.allocate_shared_memory(gl.bfloat16, [STAGES, 64, BK], w64_desc.layout)
    wv0_sm = gl.allocate_shared_memory(gl.bfloat16, [STAGES, 128, BK], w128_desc.layout)
    wv1_sm = gl.allocate_shared_memory(gl.bfloat16, [STAGES, 128, BK], w128_desc.layout)
    bar = gl.allocate_shared_memory(gl.int64, [STAGES, 1], mbarrier.MBarrierLayout())
    nbytes: gl.constexpr = (BM + 64 + 64 + 256) * BK * 2
    hq0 = h0 * 64
    hk0 = 512 + h0 * 64
    hv0 = 1024 + h0 * 64

    for s in gl.static_range(STAGES):
        mbarrier.init(bar.index(s), count=1)
        mbarrier.expect(bar.index(s), nbytes)
        tma.async_copy_global_to_shared(x_desc, [m0, s * BK], bar.index(s), x_sm.index(s))
        tma.async_copy_global_to_shared(w64_desc, [hq0, s * BK], bar.index(s), wq_sm.index(s))
        tma.async_copy_global_to_shared(w64_desc, [hk0, s * BK], bar.index(s), wk_sm.index(s))
        tma.async_copy_global_to_shared(w128_desc, [hv0, s * BK], bar.index(s), wv0_sm.index(s))
        tma.async_copy_global_to_shared(w128_desc, [hv0 + 128, s * BK], bar.index(s), wv1_sm.index(s))

    mma64: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 64, 16])
    mma128: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 128, 16])
    vec16_64: gl.constexpr = gl.BlockedLayout([1, 8], [8, 4], [4, 1], [1, 0])
    vec16_128: gl.constexpr = gl.BlockedLayout([1, 8], [8, 4], [4, 1], [1, 0])

    acc_q = gl.zeros([BM, 64], gl.float32, mma64)
    acc_k = gl.zeros([BM, 64], gl.float32, mma64)
    acc_v0 = gl.zeros([BM, 128], gl.float32, mma128)
    acc_v1 = gl.zeros([BM, 128], gl.float32, mma128)

    mbarrier.wait(bar.index(0), 0)
    z0 = gl.zeros([BM], gl.float32, gl.SliceLayout(1, vec16_64))
    z1 = z0; z2 = z0; z3 = z0
    if HAS_VE:
        x_first, _ = gl.split(
            gl.permute(gl.reshape(x_sm.index(0).load(vec16_64).to(gl.float32), [BM, 2, 32]), (0, 2, 1))
        )
        col32 = gl.arange(0, 32, gl.SliceLayout(0, x_first.type.layout))
        z0 = gl.sum(x_first * gl.load(WGate + (h0 + 0) * 32 + col32).to(gl.float32)[None, :], axis=1)
        z1 = gl.sum(x_first * gl.load(WGate + (h0 + 1) * 32 + col32).to(gl.float32)[None, :], axis=1)
        z2 = gl.sum(x_first * gl.load(WGate + (h0 + 2) * 32 + col32).to(gl.float32)[None, :], axis=1)
        z3 = gl.sum(x_first * gl.load(WGate + (h0 + 3) * 32 + col32).to(gl.float32)[None, :], axis=1)

    for k in gl.static_range(KS):
        s = k & 1
        if k > 0:
            mbarrier.wait(bar.index(s), (k >> 1) & 1)
        xs = x_sm.index(s)
        acc_q = warpgroup_mma(xs, wq_sm.index(s).permute((1, 0)), acc_q, use_acc=(k > 0), is_async=True)
        acc_k = warpgroup_mma(xs, wk_sm.index(s).permute((1, 0)), acc_k, use_acc=(k > 0), is_async=True)
        acc_v0 = warpgroup_mma(xs, wv0_sm.index(s).permute((1, 0)), acc_v0, use_acc=(k > 0), is_async=True)
        acc_v1 = warpgroup_mma(xs, wv1_sm.index(s).permute((1, 0)), acc_v1, use_acc=(k > 0), is_async=True)
        acc_q, acc_k, acc_v0, acc_v1 = warpgroup_mma_wait(0, deps=[acc_q, acc_k, acc_v0, acc_v1])
        nxt = k + 2
        if nxt < KS:
            gl.thread_barrier()
            mbarrier.expect(bar.index(s), nbytes)
            k0 = nxt * BK
            tma.async_copy_global_to_shared(x_desc, [m0, k0], bar.index(s), x_sm.index(s))
            tma.async_copy_global_to_shared(w64_desc, [hq0, k0], bar.index(s), wq_sm.index(s))
            tma.async_copy_global_to_shared(w64_desc, [hk0, k0], bar.index(s), wk_sm.index(s))
            tma.async_copy_global_to_shared(w128_desc, [hv0, k0], bar.index(s), wv0_sm.index(s))
            tma.async_copy_global_to_shared(w128_desc, [hv0 + 128, k0], bar.index(s), wv1_sm.index(s))

    for s in gl.static_range(STAGES):
        mbarrier.invalidate(bar.index(s))

    gl.thread_barrier()
    ep64: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BM, 64], gl.bfloat16)
    ep128: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BM, 128], gl.bfloat16)
    q_sm = wq_sm.index(0)._reinterpret(gl.bfloat16, [BM, 64], ep64)
    k_sm = wk_sm.index(0)._reinterpret(gl.bfloat16, [BM, 64], ep64)
    v0_sm = wv0_sm.index(0)._reinterpret(gl.bfloat16, [BM, 128], ep128)
    v1_sm = wv1_sm.index(0)._reinterpret(gl.bfloat16, [BM, 128], ep128)
    q_sm.store(acc_q.to(gl.bfloat16))
    k_sm.store(acc_k.to(gl.bfloat16))
    v0_sm.store(acc_v0.to(gl.bfloat16))
    v1_sm.store(acc_v1.to(gl.bfloat16))
    gl.thread_barrier()

    q0_b, q1_b = gl.split(gl.permute(gl.reshape(q_sm.load(vec16_64), [BM, 2, 32]), (0, 2, 1)))
    k0_b, k1_b = gl.split(gl.permute(gl.reshape(k_sm.load(vec16_64), [BM, 2, 32]), (0, 2, 1)))
    q0, q1 = q0_b.to(gl.float32), q1_b.to(gl.float32)
    k0, k1 = k0_b.to(gl.float32), k1_b.to(gl.float32)
    h_lay: gl.constexpr = q0.type.layout
    rm = gl.arange(0, BM, gl.SliceLayout(1, h_lay))
    rc = gl.arange(0, 32, gl.SliceLayout(0, h_lay))
    tt = t0 + rm
    c = gl.load(Cos + tt[:, None] * 32 + rc[None, :]).to(gl.float32)
    sn = gl.load(Sin + tt[:, None] * 32 + rc[None, :]).to(gl.float32)
    qr0 = q0 * c + q1 * sn; qr1 = q1 * c - q0 * sn
    kr0 = k0 * c + k1 * sn; kr1 = k1 * c - k0 * sn
    qi = gl.rsqrt(gl.sum(qr0 * qr0 + qr1 * qr1, axis=1) * (1.0 / 64.0) + EPS)
    ki = gl.rsqrt(gl.sum(kr0 * kr0 + kr1 * kr1, axis=1) * (1.0 / 64.0) + EPS)
    qsq = gl.sum(q0 * q0 + q1 * q1, axis=1)
    q_out0 = (qr0 * qi[:, None]).to(gl.bfloat16); q_out1 = (qr1 * qi[:, None]).to(gl.bfloat16)
    k_out0 = (kr0 * ki[:, None]).to(gl.bfloat16); k_out1 = (kr1 * ki[:, None]).to(gl.bfloat16)
    bh0 = row * 8 + h0
    n_dup: gl.constexpr = 4 if DUP_QK else 1
    for j in gl.static_range(n_dup):
        obj = ((SLOT * (B * 8) + bh0 + j).to(gl.int64) * T + tt[:, None]) * 64
        gl.store(QW + obj + rc[None, :], q_out0)
        gl.store(QW + obj + 32 + rc[None, :], q_out1)
        gl.store(KW + obj + rc[None, :], k_out0)
        gl.store(KW + obj + 32 + rc[None, :], k_out1)
        stj = (SLOT * (B * 8) + bh0 + j).to(gl.int64) * T + tt
        gl.store(KeyInv + stj, ki)
        gl.store(QueryInv + stj, qi)
        gl.store(QuerySq + stj, qsq)

    va, vb = gl.split(gl.permute(gl.reshape(v0_sm.load(vec16_128), [BM, 2, 64]), (0, 2, 1)))
    vc, vd = gl.split(gl.permute(gl.reshape(v1_sm.load(vec16_128), [BM, 2, 64]), (0, 2, 1)))
    va0, va1 = gl.split(gl.permute(gl.reshape(va, [BM, 2, 32]), (0, 2, 1)))
    vb0, vb1 = gl.split(gl.permute(gl.reshape(vb, [BM, 2, 32]), (0, 2, 1)))
    vc0, vc1 = gl.split(gl.permute(gl.reshape(vc, [BM, 2, 32]), (0, 2, 1)))
    vd0, vd1 = gl.split(gl.permute(gl.reshape(vd, [BM, 2, 32]), (0, 2, 1)))
    v_lay: gl.constexpr = va0.type.layout
    rm_v = gl.arange(0, BM, gl.SliceLayout(1, v_lay))
    rc_v = gl.arange(0, 32, gl.SliceLayout(0, v_lay))
    tt_v = t0 + rm_v
    if HAS_VE:
        row_tok = (row * T + tt_v).to(gl.int64)
        ve_row = gl.load(TokenIds + row_tok).to(gl.int32) if TokenIds is not None else row_tok
        z0_b = gl.convert_layout(z0, gl.SliceLayout(1, v_lay)).to(gl.bfloat16)
        z1_b = gl.convert_layout(z1, gl.SliceLayout(1, v_lay)).to(gl.bfloat16)
        z2_b = gl.convert_layout(z2, gl.SliceLayout(1, v_lay)).to(gl.bfloat16)
        z3_b = gl.convert_layout(z3, gl.SliceLayout(1, v_lay)).to(gl.bfloat16)
        gl.store(GateOut + row_tok * 8 + h0 + 0, z0_b)
        gl.store(GateOut + row_tok * 8 + h0 + 1, z1_b)
        gl.store(GateOut + row_tok * 8 + h0 + 2, z2_b)
        gl.store(GateOut + row_tok * 8 + h0 + 3, z3_b)
        g0 = 2.0 / (1.0 + gl.exp2(-z0_b.to(gl.float32) * LOG2E))
        g1 = 2.0 / (1.0 + gl.exp2(-z1_b.to(gl.float32) * LOG2E))
        g2 = 2.0 / (1.0 + gl.exp2(-z2_b.to(gl.float32) * LOG2E))
        g3 = 2.0 / (1.0 + gl.exp2(-z3_b.to(gl.float32) * LOG2E))
        ve_b0 = ve_row[:, None] * 512 + h0 * 64
        va0 = (va0.to(gl.float32) + g0[:, None] * gl.load(VE + ve_b0 + rc_v[None, :]).to(gl.float32)).to(gl.bfloat16)
        va1 = (va1.to(gl.float32) + g0[:, None] * gl.load(VE + ve_b0 + 32 + rc_v[None, :]).to(gl.float32)).to(gl.bfloat16)
        vb0 = (vb0.to(gl.float32) + g1[:, None] * gl.load(VE + ve_b0 + 64 + rc_v[None, :]).to(gl.float32)).to(gl.bfloat16)
        vb1 = (vb1.to(gl.float32) + g1[:, None] * gl.load(VE + ve_b0 + 96 + rc_v[None, :]).to(gl.float32)).to(gl.bfloat16)
        vc0 = (vc0.to(gl.float32) + g2[:, None] * gl.load(VE + ve_b0 + 128 + rc_v[None, :]).to(gl.float32)).to(gl.bfloat16)
        vc1 = (vc1.to(gl.float32) + g2[:, None] * gl.load(VE + ve_b0 + 160 + rc_v[None, :]).to(gl.float32)).to(gl.bfloat16)
        vd0 = (vd0.to(gl.float32) + g3[:, None] * gl.load(VE + ve_b0 + 192 + rc_v[None, :]).to(gl.float32)).to(gl.bfloat16)
        vd1 = (vd1.to(gl.float32) + g3[:, None] * gl.load(VE + ve_b0 + 224 + rc_v[None, :]).to(gl.float32)).to(gl.bfloat16)
    ob0 = ((SLOT * (B * 8) + bh0 + 0).to(gl.int64) * T + tt_v[:, None]) * 64
    ob1 = ((SLOT * (B * 8) + bh0 + 1).to(gl.int64) * T + tt_v[:, None]) * 64
    ob2 = ((SLOT * (B * 8) + bh0 + 2).to(gl.int64) * T + tt_v[:, None]) * 64
    ob3 = ((SLOT * (B * 8) + bh0 + 3).to(gl.int64) * T + tt_v[:, None]) * 64
    gl.store(VW + ob0 + rc_v[None, :], va0); gl.store(VW + ob0 + 32 + rc_v[None, :], va1)
    gl.store(VW + ob1 + rc_v[None, :], vb0); gl.store(VW + ob1 + 32 + rc_v[None, :], vb1)
    gl.store(VW + ob2 + rc_v[None, :], vc0); gl.store(VW + ob2 + 32 + rc_v[None, :], vc1)
    gl.store(VW + ob3 + rc_v[None, :], vd0); gl.store(VW + ob3 + 32 + rc_v[None, :], vd1)


def run_fa_paired(q_w, k_w, v_w, lse_w, slot, window, out, concentration=None, bs=64, groups=4, far_mass=None, block_mass=None, subdiag: bool = False, sym44: bool = False, dup_meta: bool = True):
    q, k, v = q_w[slot], k_w[slot], v_w[slot]
    b, h, t, d = q.shape
    bq = 64
    q_lay = gl.NVMMASharedLayout.get_default_for([bq, d], gl.bfloat16)
    kv_lay = gl.NVMMASharedLayout.get_default_for([bs, d], gl.bfloat16)
    qdesc = TensorDescriptor.from_tensor(q.view(b * h * t, d), [bq, d], q_lay)
    kdesc = TensorDescriptor.from_tensor(k.view(b * h * t, d), [bs, d], kv_lay)
    vdesc = TensorDescriptor.from_tensor(v.view(b * h * t, d), [bs, d], kv_lay)
    assert t % (bq * 2) == 0
    assert sym44 and groups == 2 and far_mass is None
    _direct_attention_g4_k[(b * 4, t // (2 * bq))](
        qdesc, kdesc, vdesc, out, lse_w[slot], concentration,
        t, window, bq, bs, concentration is not None, BlockMass=block_mass,
        SUBDIAG=subdiag, DUP_META=dup_meta, num_warps=4,
    )


def run_qkv_paired(xn_bf16, w_qkv, ve, w_gate, cos, sin, q_w, k_w, v_w, query_inv, key_inv, query_sq,
                   slot, token_ids=None, dup_qk=True, pairs: int = 4, sym44: bool = False):
    b, t, _ = xn_bf16.shape
    has_ve = ve is not None
    gate_out = (torch.zeros((b, t, 8), device=xn_bf16.device, dtype=torch.bfloat16) if (has_ve and pairs < 4)
                else (torch.empty((b, t, 8), device=xn_bf16.device, dtype=torch.bfloat16) if has_ve else xn_bf16))
    lay64 = gl.NVMMASharedLayout.get_default_for([64, 64], gl.bfloat16)
    lay128 = gl.NVMMASharedLayout.get_default_for([128, 64], gl.bfloat16)
    x_desc = TensorDescriptor.from_tensor(xn_bf16.view(b * t, 512), [64, 64], lay64)
    w64_desc = TensorDescriptor.from_tensor(w_qkv, [64, 64], lay64)
    w128_desc = TensorDescriptor.from_tensor(w_qkv, [128, 64], lay128)
    assert sym44 and pairs == 4
    _qkv_cut_g4_s2_k[(b * (t // 64), 2)](
        x_desc, w64_desc, w128_desc, ve if has_ve else xn_bf16, w_gate if has_ve else xn_bf16,
        gate_out, cos, sin, q_w, k_w, v_w, query_inv, key_inv, query_sq,
        SLOT=slot, HAS_VE=has_ve, B=b, T=t, EPS=1.1920928955078125e-7,
        DUP_QK=dup_qk, TokenIds=token_ids, num_warps=4,
    )
    return gate_out
