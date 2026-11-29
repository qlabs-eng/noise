"""Gluon (Hopper) three-block chain of the Root-4 replay on the shared (P, 512) frame: block 5's routed visit with the
attention replay's response added (block A), block 6's routed visit (block M) and block 7's readout visit (block B),
back to back per tile of 128 moves, the tile's delta kept in shared memory throughout.

The root visit's output is not read from memory: block A's gate rebuilds each chunk in fp32 from the tile's change4,
Wo4[routes4] and the frame tile, and the response accumulates onto it before the bf16 rounding. Ring of routed rows:
per tile Wo 4 interleaved with Fc A, Wo A, Fc M, Wo M interleaved with Fc B, Wo B (7 KC items). The response's value
rows are gathered by cp.async from a per-key table into two staging slots, and its centring enters as a k16 wgmma
[s, s] @ [-Op_hi; -Op_lo] (s the weights' per-head sums); while blocks M and B run, the slots hold their bf16 parts.
"""
import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import (
    async_copy as cp, fence_async_shared, mbarrier, tma, warpgroup_mma, warpgroup_mma_init, warpgroup_mma_wait)
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

from visit_chain import (EPS, _bf16, _rbf16, _change, _gate_done, _gate_tc_done,
  _gate_tc_init, _issue_rows, _readout_tc_done, _row_sum, _rows_issue)

CONFIG = dict(BM=128, NS=4, num_warps=8)


@gluon.jit
def _stats_store(Stats, token, move0, s0, s1, s2, s3, s4, s5, P: gl.constexpr, BM: gl.constexpr, mma2: gl.constexpr):
    m = move0 + gl.arange(0, BM, gl.SliceLayout(1, mma2))
    base = token.to(gl.int64) * (6 * P) + m.to(gl.int64)
    gl.store(Stats + base, s0)
    gl.store(Stats + base + P, s1)
    gl.store(Stats + base + 2 * P, s2)
    gl.store(Stats + base + 3 * P, s3)
    gl.store(Stats + base + 4 * P, s4)
    gl.store(Stats + base + 5 * P, s5)


@gluon.jit
def _rslot_phase(r):
    """Slot and phase of the tile's response item r: its 8 value items alternate between the two slots."""
    return r % 2, ((r - 1) // 2) & 1


@gluon.jit
def _w_issue_wb(w_desc, wbar, wbuf, row0, pred, NBYTES: gl.constexpr, BK: gl.constexpr):
    """The tile's response weights (BM x 2 BK) into their own buffer, as two BK-column halves."""
    mbarrier.expect(wbar, 2 * NBYTES, pred=pred)
    tma.async_copy_global_to_shared(w_desc, [row0, 0], wbar, wbuf.index(0), pred=pred)
    tma.async_copy_global_to_shared(w_desc, [row0, BK], wbar, wbuf.index(1), pred=pred)


@gluon.jit
def _gv_issue(astage, abar, slot, prow, cols, c, BK: gl.constexpr):
    """Chunk c of the token's 128 gathered value rows into slot; every thread's completion arrives on its barrier."""
    cp.async_copy_global_to_shared(astage.index(slot), prow[:, None] + (c * BK + cols)[None, :])
    cp.mbarrier_arrive(abar.index(slot), increment_count=False)


@gluon.jit
def _gate_resp(j, acc, sq_x, dots, moved_sq, x_next, h, dsm, wsm, abar, astage, w0, w1, zero,
    X, Clean, frame_desc, fbar, fbuf, sub, f_phase, step4, scale4, base, wo4_rows, fc_rows, wo_rows, cols, xcols,
    token, nxt_token, D: gl.constexpr, R: gl.constexpr, BM: gl.constexpr, BK: gl.constexpr, KC: gl.constexpr,
    NS: gl.constexpr, NBYTES: gl.constexpr, mma1: gl.constexpr, mma2: gl.constexpr, a_layout: gl.constexpr,
    prow=None, a2=None, obuf=None, wbar=None):
    """Block A's gate chunk j. The root visit's output chunk is rebuilt in fp32, (step4 * frame chunk + bf16(change4 @
    Wo4[routes] chunk)) * scale4: change4 sits in delta slot 7, and the frame tile is loaded by TMA into fbuf, a free
    slot (delta slot j; response slot 1 for the last chunk). The response chunk accumulates onto it, giving d; then
    acc += bf16(d) @ Fc[routes]^T with the norm sums of d, and bf16(d) is stored as delta chunk j for the residual."""
    item = 2 * j
    cp.wait_group(NS - 3)
    fence_async_shared()
    gl.thread_barrier()
    _fused_issue(wsm.index((base + item + NS - 1) % NS), item + NS - 1,
      wo4_rows, fc_rows, wo_rows, cols, BK, KC)
    r = 1 + j
    if j + 1 < KC:
        _gv_issue(astage, abar, (r + 1) % 2, prow, cols, j + 1, BK)
    s, ph = _rslot_phase(r)

    d4 = warpgroup_mma(dsm.index(7), wsm.index((base + item) % NS), zero, use_acc=False, is_async=True)
    mbarrier.expect(fbar, NBYTES)
    tma.async_copy_global_to_shared(frame_desc, [sub * BM, j * BK], fbar, fbuf)
    if j == 0:
        mbarrier.wait(wbar, 1)
    mbarrier.wait(abar.index(s), ph)
    mbarrier.wait(fbar, f_phase)
    fence_async_shared()
    d4 = warpgroup_mma_wait(0, deps=[d4])
    f_bf = fbuf.load(mma2)
    gl.thread_barrier()
    _fused_issue(wsm.index((base + item + NS) % NS), item + NS,
      wo4_rows, fc_rows, wo_rows, cols, BK, KC)
    old_frame = step4 * f_bf.to(gl.float32)
    old_d = (old_frame + _rbf16(d4)) * scale4
    racc = warpgroup_mma_init(old_d)
    racc = warpgroup_mma(w0, astage.index(s).slice(0, BK), racc, is_async=True)
    racc = warpgroup_mma(w1, astage.index(s).slice(BK, BK), racc, is_async=True)
    racc = warpgroup_mma(a2, obuf.index(j), racc, is_async=True)
    d = warpgroup_mma_wait(0, deps=[racc, w0, w1, a2])[0]

    moved = _bf16(d)
    dsm.index(j).store(moved)
    a_op = gl.convert_layout(moved, a_layout)
    acc = warpgroup_mma(a_op, wsm.index((base + item + 1) % NS).permute((1, 0)), acc, is_async=True)
    x = x_next
    x_next = gl.load(X + gl.where(j + 1 < KC, token, nxt_token) * D + ((j + 1) % KC) * BK + xcols)
    if j == KC - 2:
        h = gl.load(Clean + token * R + gl.arange(0, R, gl.SliceLayout(0, mma1))).to(gl.float32)
    sq_x += gl.sum(gl.expand_dims(x * x, 0), 1)
    dots += gl.sum(d * x[None, :], 1)
    moved_sq += gl.sum(d * d, 1)
    acc, a_op = warpgroup_mma_wait(0, deps=[acc, a_op])
    return acc, sq_x, dots, moved_sq, x_next, h


@gluon.jit
def _output_resp(c, dsm, wsm, change, zero, scale, base, wo_rows, next_rows,
    cols, BK: gl.constexpr, KC: gl.constexpr, NS: gl.constexpr, mma2: gl.constexpr):
    """Block A's output chunk c: bf16(bf16(d + change @ Wo[routes][:, c]) * scale) back into delta chunk c."""
    cp.wait_group(NS - 2)
    fence_async_shared()
    gl.thread_barrier()
    _issue_rows(wsm.index((base + c + NS - 1) % NS), gl.where(c + NS - 1 < KC, wo_rows, next_rows), cols,
      ((c + NS - 1) % KC) * BK)
    out = warpgroup_mma(change, wsm.index((base + c) % NS), zero, use_acc=False, is_async=True)
    old = dsm.index(c).load(mma2).to(gl.float32)
    out = warpgroup_mma_wait(0, deps=[out, change])[0]
    value = (old + out.to(gl.bfloat16).to(gl.float32)).to(gl.bfloat16)
    dsm.index(c).store((value.to(gl.float32) * scale).to(gl.bfloat16))


@gluon.jit
def _fused_issue(buf, item, wo_rows, fc_rows, next_rows, cols,
    BK: gl.constexpr, KC: gl.constexpr):
    rows = gl.where(item < 2 * KC, gl.where(item % 2 == 0, wo_rows, fc_rows), next_rows)
    chunk = gl.where(item < 2 * KC, item // 2, item - 2 * KC)
    _issue_rows(buf, rows, cols, chunk * BK)


@gluon.jit
def _gate_to_fused(j, acc, accx, moved_sq, h, dsm, wsm, x3, Clean, base,
    fc_rows, wo_rows, next_fc_rows, cols, token, R: gl.constexpr, XOFF: gl.constexpr,
    BK: gl.constexpr, KC: gl.constexpr, NS: gl.constexpr,
    mma1: gl.constexpr, s_layout: gl.constexpr, BM: gl.constexpr):
    cp.wait_group(NS - 2)
    fence_async_shared()
    acc, accx = warpgroup_mma_wait(0, deps=[acc, accx])
    gl.thread_barrier()
    future = j + NS - 1
    following = future - KC
    rows = gl.where(future < KC, fc_rows, gl.where(following % 2 == 0, wo_rows, next_fc_rows))
    chunk = gl.where(future < KC, future, following // 2)
    _issue_rows(wsm.index((base + future) % NS), rows, cols, chunk * BK)
    acc = warpgroup_mma(dsm.index(j), wsm.index((base + j) % NS).permute((1, 0)), acc, is_async=True)
    accx = warpgroup_mma(dsm.index(j), x3.index(XOFF + j).permute((1, 0)), accx, is_async=True)
    d = dsm.index(j).load(s_layout).to(gl.float32)
    if j == KC - 2:
        h = gl.load(Clean + token * R + gl.arange(0, R, gl.SliceLayout(0, mma1))).to(gl.float32)
    moved_sq += gl.sum(gl.reshape(d * d, [BM, BK // 8, 8]), 2)
    return acc, accx, moved_sq, h


@gluon.jit
def _output_gate(c, acc, accx, moved_sq, h, dsm, wsm, x3, Clean,
    change, zero, scale, base, wo_rows, fc_rows, next_rows, cols, token,
    R: gl.constexpr, BK: gl.constexpr, KC: gl.constexpr, NS: gl.constexpr, BM: gl.constexpr,
    mma1: gl.constexpr, mma2: gl.constexpr, mmax: gl.constexpr, s_layout: gl.constexpr):
    item = 2 * c
    cp.wait_group(NS - 3)
    fence_async_shared()
    gl.thread_barrier()
    _fused_issue(wsm.index((base + item + NS - 1) % NS), item + NS - 1,
        wo_rows, fc_rows, next_rows, cols, BK, KC)
    out = warpgroup_mma(change, wsm.index((base + item) % NS), zero, use_acc=False, is_async=True)
    old = dsm.index(c).load(mma2).to(gl.float32)
    out = warpgroup_mma_wait(0, deps=[out, change])[0]
    value = (old + out.to(gl.bfloat16).to(gl.float32)).to(gl.bfloat16)
    moved = (value.to(gl.float32) * scale).to(gl.bfloat16)
    dsm.index(c).store(moved)
    gl.thread_barrier()
    _fused_issue(wsm.index((base + item + NS) % NS), item + NS,
        wo_rows, fc_rows, next_rows, cols, BK, KC)
    operand = gl.convert_layout(moved, gl.DotOperandLayout(operand_index=0, parent=mma1, k_width=2))
    xoperand = gl.convert_layout(moved, gl.DotOperandLayout(operand_index=0, parent=mmax, k_width=2))
    acc = warpgroup_mma(operand, wsm.index((base + item + 1) % NS).permute((1, 0)), acc, is_async=True)
    accx = warpgroup_mma(xoperand, x3.index(8 + c).permute((1, 0)), accx, is_async=True)
    d = dsm.index(c).load(s_layout).to(gl.float32)
    if c == KC - 2:
        h = gl.load(Clean + token * R + gl.arange(0, R, gl.SliceLayout(0, mma1))).to(gl.float32)
    moved_sq += gl.sum(gl.reshape(d * d, [BM, BK // 8, 8]), 2)
    acc, accx, operand, xoperand = warpgroup_mma_wait(0, deps=[acc, accx, operand, xoperand])
    return acc, accx, moved_sq, h


@gluon.jit
def _output_readout_tc(c, accr, s1, c4_desc, c4bar, dsm, wsm, v3, change, zero, base,
    wo_rows, next_wo4_rows, next_fca_rows, cols, nxt_row0, has_next,
    BK: gl.constexpr, KC: gl.constexpr, NS: gl.constexpr, NBYTES: gl.constexpr,
    mma2: gl.constexpr, mmax: gl.constexpr, BM: gl.constexpr = 128):
    """Block B's output chunk c, reduced to the readout sums: the four linear ones by one wgmma against the vector
    parts (accr columns 2k, 2k + 1: xl, target, mu, nu). After the last chunk, delta slot 7 takes the next change4."""
    cp.wait_group(NS - 2)
    fence_async_shared()
    gl.thread_barrier()
    future = c + NS - 1
    f_rows = gl.where(future < KC, wo_rows, gl.where(future == KC + 1, next_fca_rows, next_wo4_rows))
    f_chunk = gl.where(future < KC, future, (future - KC) // 2)
    _issue_rows(wsm.index((base + future) % NS), f_rows, cols, f_chunk * BK)
    out = warpgroup_mma(change, wsm.index((base + c) % NS), zero, use_acc=False, is_async=True)
    old = dsm.index(c).load(mma2)
    out = warpgroup_mma_wait(0, deps=[out, change])[0]
    value = (old.to(gl.float32) + out.to(gl.bfloat16).to(gl.float32)).to(gl.bfloat16)
    if c == KC - 1:
        fence_async_shared()
        gl.thread_barrier()
        mbarrier.expect(c4bar, NBYTES, pred=has_next)
        tma.async_copy_global_to_shared(c4_desc, [nxt_row0, 0], c4bar, dsm.index(7), pred=has_next)
    vop = gl.convert_layout(value, gl.DotOperandLayout(operand_index=0, parent=mmax, k_width=2))
    accr = warpgroup_mma(vop, v3.index(16 + c).permute((1, 0)), accr, is_async=True)
    v = value.to(gl.float32)
    s1 += _row_sum(v * v, BM, BK)
    accr, vop = warpgroup_mma_wait(0, deps=[accr, vop])
    return accr, s1


@gluon.jit
def _chain3_kernel(c4_desc, w_desc, frame_desc, Wo4, Routes4, Steps4, Scale4,
    XA, FcA, WoA, RoutesA, CleanA, ScaleA,
    FcM, WoM, RoutesM, CleanM, ScaleM, FcB, WoB, RoutesB, CleanB,
    Diag, Stats, XPM, SQM, XPB, SQB, VP, TILES, VT, RIX, op_desc,
    P: gl.constexpr, D: gl.constexpr, R: gl.constexpr, BM: gl.constexpr, NS: gl.constexpr,
    EPSILON: gl.constexpr, num_warps: gl.constexpr):
    BK: gl.constexpr = 64
    KC: gl.constexpr = D // BK
    MT: gl.constexpr = P // BM
    NBYTES: gl.constexpr = BM * BK * 2
    IT: gl.constexpr = 7 * KC
    gl.static_assert(NS == 4 and BM == 2 * BK and KC == 8)
    G = gl.num_programs(0)
    pid = gl.program_id(0)

    dsm = gl.allocate_shared_memory(gl.bfloat16, [KC, BM, BK], c4_desc.layout)
    wsm = gl.allocate_shared_memory(gl.bfloat16, [NS, R, BK],
      gl.NVMMASharedLayout.get_default_for([R, BK], gl.bfloat16))
    c4bar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    mbarrier.init(c4bar, count=1)
    fbar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    mbarrier.init(fbar, count=1)
    astage = gl.allocate_shared_memory(gl.bfloat16, [2, 2 * BK, BK], c4_desc.layout)
    abar = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    for i in gl.static_range(2):
        mbarrier.init(abar.index(i), count=num_warps * 32)
    vbar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    mbarrier.init(vbar, count=num_warps * 32)
    wbuf = gl.allocate_shared_memory(gl.bfloat16, [2, BM, BK], c4_desc.layout)
    wbar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    mbarrier.init(wbar, count=1)
    # -Op (hi, lo) of the tile's token per chunk, in the weights' buffer while block A's gate runs
    obuf = wbuf._reinterpret(gl.bfloat16, [KC, 16, BK], op_desc.layout)
    # the head selector E (2 BK x 16, E[16 h + k, c] = [c % 8 == h]): the head sums [s, s] = weights @ E by wgmma
    ebuf = wbuf.index(1)._reinterpret(gl.bfloat16, [2 * BK, 16],
      gl.NVMMASharedLayout.get_default_for([2 * BK, 16], gl.bfloat16))
    # blocks M's and B's parts in the response slots: [32, 8, BK] tiles (x_m 0-7, x_b 8-15, readout vectors 16-23)
    t3 = astage._reinterpret(gl.bfloat16, [32, 8, BK], c4_desc.layout)
    q4 = astage._reinterpret(gl.bfloat16, [4, 8 * KC, BK], c4_desc.layout)
    mmax: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[num_warps, 1], instr_shape=[16, 8, 16])
    row_first = (pid // MT) * P + (pid % MT) * BM
    _w_issue_wb(w_desc, wbar, wbuf, row_first, True, NBYTES, BK)
    mbarrier.expect(c4bar, NBYTES, pred=True)
    tma.async_copy_global_to_shared(c4_desc, [row_first, 0], c4bar, dsm.index(7), pred=True)

    g_layout: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [num_warps, 1], [1, 0])
    rr = gl.arange(0, R, gl.SliceLayout(1, g_layout))
    cols = gl.arange(0, BK, gl.SliceLayout(0, g_layout))
    chosen_4 = gl.load(Routes4 + (pid // MT) * R + rr).to(gl.int32)
    chosen_a = gl.load(RoutesA + (pid // MT) * R + rr).to(gl.int32)
    _issue_rows(wsm.index(0), Wo4 + chosen_4 * D, cols, 0)
    _issue_rows(wsm.index(1), FcA + chosen_a * D, cols, 0)
    _issue_rows(wsm.index(2), Wo4 + chosen_4 * D, cols, BK)

    mma1: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[num_warps, 1],
      instr_shape=[16, R, 16])
    mma2: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[num_warps, 1],
      instr_shape=[16, BK, 16])
    a_layout: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mma1, k_width=2)
    w_layout: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mma2, k_width=2)
    # the first tile's gathered row indices (later tiles': prefetched a tile ahead)
    r128 = gl.arange(0, 2 * BK, gl.SliceLayout(1, g_layout))
    rix_next = gl.load(RIX + (pid // MT) * (2 * BK) + r128)
    e_layout: gl.constexpr = gl.BlockedLayout([1, 8], [16, 2], [num_warps, 1], [1, 0])
    sel = (gl.arange(0, 2 * BK, gl.SliceLayout(1, e_layout))[:, None] // 16 ==
           gl.arange(0, 16, gl.SliceLayout(0, e_layout))[None, :] % 8)
    mmas: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[num_warps, 1],
      instr_shape=[16, 16, 16])
    sw_layout: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mmas, k_width=2)
    s_layout: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [num_warps, 1], [1, 0])
    xcols2 = gl.arange(0, BK, gl.SliceLayout(0, mma2))
    xa_next = gl.load(XA + (pid // MT) * D + xcols2)
    scale_4 = gl.load(Scale4).to(gl.float32)
    scale_a = gl.load(ScaleA).to(gl.float32)
    scale_m = gl.load(ScaleM).to(gl.float32)
    zero = gl.zeros([BM, BK], gl.float32, mma2)

    it = 0
    for tile in range(pid, TILES, G):
        token = tile // MT
        sub = tile % MT
        base = it * IT
        nxt_tile = tile + G
        has_next = nxt_tile < TILES
        nxt_token = gl.where(has_next, nxt_tile // MT, token)
        nxt_row0 = nxt_token * P + (nxt_tile % MT) * BM
        chosen_m = gl.load(RoutesM + token * R + rr).to(gl.int32)
        chosen_b = gl.load(RoutesB + token * R + rr).to(gl.int32)
        chosen_4_next = gl.load(Routes4 + nxt_token * R + rr).to(gl.int32)
        chosen_a_next = gl.load(RoutesA + nxt_token * R + rr).to(gl.int32)
        step4 = gl.load(Steps4 + token)

        # block A: the response weights into registers, the first gathered-values chunk in flight
        fence_async_shared()
        gl.thread_barrier()  # every warp is done with the readout vectors in slot 1
        s, ph = _rslot_phase(1)
        prow = VT + rix_next.to(gl.int64) * D
        _gv_issue(astage, abar, s, prow, cols, 0, BK)
        rix_next = gl.load(RIX + nxt_token * (2 * BK) + r128)
        mbarrier.wait(wbar, 0)  # the weights into registers, then -Op into their buffer
        w0 = wbuf.index(0).load(w_layout)
        w1 = wbuf.index(1).load(w_layout)
        fence_async_shared()
        gl.thread_barrier()
        mbarrier.expect(wbar, KC * 16 * BK * 2)
        for c in gl.static_range(KC):
            tma.async_copy_global_to_shared(op_desc, [token * 16, c * BK], wbar, obuf.index(c))
        ebuf.store(gl.where(sel, 1.0, 0.0).to(gl.bfloat16))
        fence_async_shared()
        gl.thread_barrier()
        sw0 = gl.convert_layout(w0, sw_layout)  # (the same registers: A operands of the N = 16 wgmma)
        sw1 = gl.convert_layout(w1, sw_layout)
        sums = warpgroup_mma(sw0, ebuf.slice(0, BK), gl.zeros([BM, 16], gl.float32, mmas), use_acc=False,
          is_async=True)
        sums = warpgroup_mma(sw1, ebuf.slice(BK, BK), sums, is_async=True)
        sums = warpgroup_mma_wait(0, deps=[sums, sw0, sw1])[0]
        a2 = gl.convert_layout(sums.to(gl.bfloat16), w_layout)  # (in registers: accumulator -> A operand)
        sq_x = gl.zeros([1], gl.float32, gl.SliceLayout(1, mma2))
        dots = gl.zeros([BM], gl.float32, gl.SliceLayout(1, mma2))
        moved_sq = dots
        acc = gl.zeros([BM, R], gl.float32, mma1)
        h = gl.zeros([R], gl.float32, gl.SliceLayout(0, mma1))
        mbarrier.wait(c4bar, it & 1)
        for j in range(KC - 1):
            acc, sq_x, dots, moved_sq, xa_next, h = _gate_resp(j, acc, sq_x, dots, moved_sq, xa_next, h,
              dsm, wsm, abar, astage, w0, w1, zero, XA, CleanA, frame_desc, fbar, dsm.index(j), sub, j & 1, step4, scale_4,
              base % NS, Wo4 + chosen_4 * D, FcA + chosen_a * D, WoA + chosen_a * D, cols, xcols2,
              token, nxt_token, D=D, R=R, BM=BM, BK=BK, KC=KC, NS=NS, NBYTES=NBYTES, mma1=mma1, mma2=mma2, a_layout=a_layout,
              prow=prow, a2=a2, obuf=obuf, wbar=wbar)
        acc, sq_x, dots, moved_sq, xa_next, h = _gate_resp(KC - 1, acc, sq_x, dots, moved_sq, xa_next, h,
          dsm, wsm, abar, astage, w0, w1, zero, XA, CleanA, frame_desc, fbar, astage.index(1), sub, 1, step4, scale_4,
          base % NS, Wo4 + chosen_4 * D, FcA + chosen_a * D, WoA + chosen_a * D, cols, xcols2,
          token, nxt_token, D=D, R=R, BM=BM, BK=BK, KC=KC, NS=NS, NBYTES=NBYTES, mma1=mma1, mma2=mma2, a_layout=a_layout,
          prow=prow, a2=a2, obuf=obuf, wbar=wbar)
        sq_x, dots, moved_sq = _gate_done(sq_x, dots, moved_sq, mma1)
        # the response slots are free: this tile's parts in flight under block A's output
        fence_async_shared()
        gl.thread_barrier()
        # -Op is spent: the next tile's weights
        _w_issue_wb(w_desc, wbar, wbuf, nxt_row0, has_next, NBYTES, BK)
        _rows_issue(q4.index(0), XPM, token, True, D, BK, num_warps)
        _rows_issue(q4.index(1), XPB, token, True, D, BK, num_warps)
        _rows_issue(q4.index(2), VP, token, True, D, BK, num_warps)
        cp.mbarrier_arrive(vbar, increment_count=False)
        change = _change(acc, sq_x, dots, moved_sq, h, D, EPSILON, mma1, mma2)
        for c in range(KC):
            _output_resp(c, dsm, wsm, change, zero, scale_a, (base + 2 * KC) % NS,
              WoA + chosen_a * D, FcM + chosen_m * D, cols, BK=BK, KC=KC, NS=NS, mma2=mma2)


        kc = KC + (TILES >> 31)  # = KC, opaque: LLVM unrolls the (short) TC gate loops otherwise (spills)
        mbarrier.wait(vbar, it & 1)  # the parts
        acc, accx, moved_sq, h = _gate_tc_init(BM, BK, R, s_layout, mma1, mmax)
        for j in range(kc):
            acc, accx, moved_sq, h = _gate_to_fused(j, acc, accx, moved_sq, h, dsm, wsm, t3, CleanM,
              (base + 3 * KC) % NS, FcM + chosen_m * D, WoM + chosen_m * D, FcB + chosen_b * D, cols,
              token, R=R, XOFF=0, BK=BK, KC=KC, NS=NS, mma1=mma1, s_layout=s_layout, BM=BM)
        acc, sq_x, dots, moved_sq = _gate_tc_done(acc, accx, moved_sq, gl.load(SQM + token), mma1, mmax)
        change = _change(acc, sq_x, dots, moved_sq, h, D, EPSILON, mma1, mma2)
        acc = gl.zeros([BM, R], gl.float32, mma1)
        accx = gl.zeros([BM, 8], gl.float32, mmax)
        h = gl.zeros([R], gl.float32, gl.SliceLayout(0, mma1))
        moved_sq = gl.sum(gl.reshape(gl.zeros([BM, BK], gl.float32, s_layout), [BM, BK // 8, 8]), 2)
        for c in range(kc):
            acc, accx, moved_sq, h = _output_gate(c, acc, accx, moved_sq, h, dsm, wsm, t3, CleanB,
                change, zero, scale_m, (base + 4 * KC) % NS, WoM + chosen_m * D,
                FcB + chosen_b * D, WoB + chosen_b * D, cols, token,
                R, BK, KC, NS, BM, mma1, mma2, mmax, s_layout)
        acc, sq_x, dots, moved_sq = _gate_tc_done(acc, accx, moved_sq, gl.load(SQB + token), mma1, mmax)
        change = _change(acc, sq_x, dots, moved_sq, h, D, EPSILON, mma1, mma2)
        accr = gl.zeros([BM, 8], gl.float32, mmax)
        s1 = _row_sum(zero, BM, BK)
        for c in range(kc):
            accr, s1 = _output_readout_tc(c, accr, s1, c4_desc, c4bar, dsm, wsm, t3, change, zero,
              (base + 6 * KC) % NS, WoB + chosen_b * D, Wo4 + chosen_4_next * D, FcA + chosen_a_next * D,
              cols, nxt_row0, has_next, BK=BK, KC=KC, NS=NS, NBYTES=NBYTES, mma2=mma2, mmax=mmax, BM=BM)
        s0, s1, s2, s3, s4 = _readout_tc_done(accr, s1, mma2, mmax)
        s5 = s1 * gl.load(Diag + token)  # the readout's curvature as one scalar per token
        _stats_store(Stats, token, sub * BM, s0, s1, s2, s3, s4, s5, P, BM, mma2)
        chosen_4 = chosen_4_next
        chosen_a = chosen_a_next
        it += 1
    cp.wait_group(0)
    mbarrier.invalidate(c4bar)
    mbarrier.invalidate(fbar)
    for i in gl.static_range(2):
        mbarrier.invalidate(abar.index(i))
    mbarrier.invalidate(vbar)
    mbarrier.invalidate(wbar)


def fused_resp_visit_readout_fast(change4: torch.Tensor, frame_bf16: torch.Tensor,
    wo4: torch.Tensor, routes4: torch.Tensor, steps4: torch.Tensor, scale4: torch.Tensor,
    x_a: torch.Tensor, fc_a: torch.Tensor, wo_a: torch.Tensor, routes_a: torch.Tensor, clean_a: torch.Tensor,
    scale_a: torch.Tensor, add_weights: torch.Tensor, add_values: torch.Tensor,
    fc_m: torch.Tensor, wo_m: torch.Tensor, routes_m: torch.Tensor, clean_m: torch.Tensor,
    scale_m: torch.Tensor, fc_b: torch.Tensor, wo_b: torch.Tensor, routes_b: torch.Tensor,
    clean_b: torch.Tensor, diag: torch.Tensor,
    xpm: torch.Tensor, sqm: torch.Tensor, xpb: torch.Tensor, sqb: torch.Tensor, vp: torch.Tensor,
    gathered_rows: torch.Tensor, correction: torch.Tensor) -> torch.Tensor:
    """Root 4's chain after its visit of block 4: blocks A, M and B in one kernel. Returns the readout sums (n, 6, P)
    fp32, sum k of move m at [token, k, m]. Row j of token t's response values is add_values[gathered_rows[t, j]] +
    correction[t, h] + correction[t, 8 + h], h = j // 16, the correction weighted by each head's sum of add_weights.
    xpm, sqm, xpb, sqb, vp: split_parts's bf16 parts of blocks M's and B's inputs and the readout vectors."""
    f32 = lambda z: z.float().contiguous()
    n, p, r = change4.shape
    d = wo4.shape[1]
    stats = torch.empty((n, 6, p), device=change4.device, dtype=torch.float32)
    cfg = dict(CONFIG)
    bm = cfg.pop('BM')
    hk = add_weights.shape[-1]
    assert p % bm == 0 and d == 512 and r == 64 and hk == 128 and frame_bf16.shape == (p, d)
    layout = gl.NVMMASharedLayout.get_default_for([bm, 64], gl.bfloat16)
    c4_desc = TensorDescriptor.from_tensor(change4.contiguous().view(n * p, r), [bm, 64], layout)
    w_desc = TensorDescriptor.from_tensor(add_weights.contiguous().reshape(n * p, hk), [bm, 64], layout)
    frame_desc = TensorDescriptor.from_tensor(frame_bf16.contiguous(), [bm, 64], layout)
    op_desc = TensorDescriptor.from_tensor(correction.contiguous().reshape(n * 16, d), [16, 64],
      gl.NVMMASharedLayout.get_default_for([16, 64], gl.bfloat16))
    tiles, sms = n * (p // bm), torch.cuda.get_device_properties(change4.device).multi_processor_count
    _chain3_kernel[(min(tiles, sms),)](c4_desc, w_desc, frame_desc,
      wo4.contiguous(), routes4.contiguous(), f32(steps4).reshape(-1), scale4,
      f32(x_a), fc_a.contiguous(), wo_a.contiguous(), routes_a.contiguous(), f32(clean_a), scale_a,
      fc_m.contiguous(), wo_m.contiguous(), routes_m.contiguous(), f32(clean_m), scale_m,
      fc_b.contiguous(), wo_b.contiguous(), routes_b.contiguous(), f32(clean_b),
      f32(diag), stats, xpm, sqm, xpb, sqb, vp, tiles, add_values.contiguous(), gathered_rows.contiguous(), op_desc,
      p, d, r, bm, EPSILON=EPS, **cfg)
    return stats
