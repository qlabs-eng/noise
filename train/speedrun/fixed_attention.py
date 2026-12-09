"""Causal windowed forward attention in Hopper Gluon using separate K/V mbarriers and bounded fixed-pivot softmax."""

import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import mbarrier, tma, warpgroup_mma, warpgroup_mma_wait
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor
from visit_chain import _bf16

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
):
    edge = (block * BS + BS - 1 > start) | (start + BQ - 1 - block * BS > W)
    exponent = scores * SCALE_LOG2E
    if edge:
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
):
    head = gl.program_id(0)
    if KEEP < 8:
        head = (head // KEEP) * 8 + head % KEEP
    tile = T // BQ - 1 - gl.program_id(1)
    start = tile * BQ
    out_base = (head // 8) * T
    out_channel = (head % 8) * 64
    base = head * T
    first = gl.maximum(0, (start - W) // BS)
    stop = (start + BQ - 1) // BS + 1
    n_blocks = stop - first

    qsm = gl.allocate_shared_memory(gl.bfloat16, [BQ, 64], queries.layout)
    ksm = gl.allocate_shared_memory(gl.bfloat16, [2, BS, 64], keys.layout)
    vsm = gl.allocate_shared_memory(gl.bfloat16, [2, BS, 64], values.layout)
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
    qpos = start + gl.arange(0, BQ, gl.SliceLayout(1, s_layout))
    kpos = gl.arange(0, BS, gl.SliceLayout(0, s_layout))
    zero = gl.full([BQ, BS], 0.0, gl.float32, s_layout)
    denom = gl.full([BQ], 0.0, gl.float32, gl.SliceLayout(1, s_layout))
    second = denom
    third = denom
    numer = gl.full([BQ, 64], 0.0, gl.float32, o_layout)

    mbarrier.wait(qbar, 0)
    mbarrier.wait(kbar.index(0), 0)
    scores = warpgroup_mma(qsm, ksm.index(0).permute((1, 0)), zero, use_acc=False, is_async=True)
    scores = warpgroup_mma_wait(0, deps=[scores])

    if n_blocks == 1:
        denom, second, third, prob = _prep_mass(
            scores, denom, second, third, qpos, kpos, start, first, W, BQ, BS, v_left, SAVE_CONCENTRATION
        )
        mbarrier.wait(vbar.index(0), 0)
        numer = warpgroup_mma(prob, vsm.index(0), numer, is_async=True)
        numer, prob = warpgroup_mma_wait(0, deps=[numer, prob])
    else:
        gl.thread_barrier()
        _load_one(keys, kbar, ksm, 0, base + (first + 2) * BS, first + 2 < stop, BS)
        denom, second, third, prev_prob = _prep_mass(
            scores, denom, second, third, qpos, kpos, start, first, W, BQ, BS, v_left, SAVE_CONCENTRATION
        )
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
            denom, second, third, prob = _prep_mass(
                scores, denom, second, third, qpos, kpos, start, block, W, BQ, BS, v_left, SAVE_CONCENTRATION
            )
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
            scores, denom, second, third, qpos, kpos, start, stop - 1, W, BQ, BS, v_left, SAVE_CONCENTRATION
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
    if SAVE_CONCENTRATION:
        s2 = second * (inv_d * inv_d)
        factor = gl.maximum(s2 - 2.0 * third * (inv_d * inv_d * inv_d) + s2 * s2, 0.0)
        gl.store(Concentration + head.to(gl.int64) * T + qpos, factor)

    st_lay: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [4, 1], [1, 0])
    inv_o = gl.convert_layout(inv_d, gl.SliceLayout(1, o_layout))
    gl.thread_barrier()
    qsm.store(_bf16(numer * inv_o[:, None]))
    gl.thread_barrier()
    out_bf = qsm.load(st_lay)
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
) -> torch.Tensor:
    q, k, v = q_w[slot], k_w[slot], v_w[slot]
    b, h, t, d = q.shape
    bq = 64
    bs = 128 if ((t >= 128 and keep == 1) or (b <= 2 and window >= 1024 and t == 1024)) else 64
    mr = 128 if (window <= 256 or (t >= 2048 and window <= 1024)) else (160 if window <= 1024 else 224)
    q_layout = gl.NVMMASharedLayout.get_default_for([bq, d], gl.bfloat16)
    kv_layout = gl.NVMMASharedLayout.get_default_for([bs, d], gl.bfloat16)
    qdesc = TensorDescriptor.from_tensor(q.view(b * h * t, d), [bq, d], q_layout)
    kdesc = TensorDescriptor.from_tensor(k.view(b * h * t, d), [bs, d], kv_layout)
    vdesc = TensorDescriptor.from_tensor(v.view(b * h * t, d), [bs, d], kv_layout)
    if keep < h and clear_tail:
        out[..., keep * d :].zero_()
        lse_w[slot, :, keep:].zero_()
    _direct_attention_cut[(b * keep, t // bq)](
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
        num_warps=4,
        **({} if (bs == 128 or window == 1024) else {'maxnreg': mr}),
    )
    return out
