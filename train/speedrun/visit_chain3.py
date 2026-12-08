"""2-CTA/SM visit_chain3 with packed XPMB+VP single-barrier load and fused residual scatter."""

import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import (
    async_copy as cp,
    fence_async_shared,
    mbarrier,
    tma,
    warpgroup_mma,
    warpgroup_mma_init,
    warpgroup_mma_wait,
)
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

from visit_chain import (
    EPS,
    _bf16,
    _rbf16,
    _change,
    _gate_done,
    _gate_tc_done,
    _gate_tc_init,
    _issue_rows,
    _readout_tc_done,
    _row_sum,
    _rows_issue,
)


@gluon.jit
def _fused_res_store(
    ResOut,
    Fields,
    Labels,
    B1,
    B2,
    CtrlH,
    token,
    move0,
    step4,
    s0,
    s1,
    s2,
    s3,
    s4,
    s5,
    P: gl.constexpr,
    BM: gl.constexpr,
    mma2: gl.constexpr,
):
    sq = gl.load(Fields + token * 3)
    raw = gl.load(Fields + token * 3 + 1)
    clean = gl.load(Fields + token * 3 + 2)
    b1 = gl.load(B1 + token)
    b2 = gl.load(B2 + token)
    lbl = gl.load(Labels + token)
    eps: gl.constexpr = 1.1920928955078125e-7
    inv = gl.rsqrt((sq + 2.0 * s0 + s1) * (1.0 / 512.0) + eps)
    inv0 = gl.rsqrt(sq * (1.0 / 512.0) + eps)
    a = inv - inv0
    lin = a * b1 + inv * s3
    change = lin + a * a * b2 + 2.0 * a * inv * s4 + inv * inv * s5 - 0.5 * lin * lin
    moved = clean + (a * raw + inv * s2)
    cap_m = 15.0 * gl.inline_asm_elementwise(
        "tanh.approx.f32 $0, $1;", "=f,f", [moved * (1.0 / 15.0)], dtype=gl.float32, is_pure=True, pack=1
    )
    cap_c = 15.0 * gl.inline_asm_elementwise(
        "tanh.approx.f32 $0, $1;", "=f,f", [clean * (1.0 / 15.0)], dtype=gl.float32, is_pure=True, pack=1
    )
    lc = gl.where(lbl >= 0, change - (cap_m - cap_c), 0.0)
    m = move0 + gl.arange(0, BM, gl.SliceLayout(1, mma2))
    off = token.to(gl.int64) * P + m.to(gl.int64)
    ctrl_h = gl.load(CtrlH + off)
    res = lc * (1.0 / step4) - ctrl_h
    gl.store(ResOut + off, res.to(gl.bfloat16))


@gluon.jit
def _gv_issue_128(astage128, abar, prow, cols, c, BK: gl.constexpr):
    cp.async_copy_global_to_shared(astage128, prow[:, None] + (c * BK + cols)[None, :])
    cp.mbarrier_arrive(abar, increment_count=False)


@gluon.jit
def _fused_issue(buf, item, wo_rows, fc_rows, next_rows, cols, BK: gl.constexpr, KC: gl.constexpr):
    rows = gl.where(item < 2 * KC, gl.where(item % 2 == 0, wo_rows, fc_rows), next_rows)
    chunk = gl.where(item < 2 * KC, item // 2, item - 2 * KC)
    _issue_rows(buf, rows, cols, chunk * BK)


@gluon.jit
def _gate_resp_fbar2(
    j,
    acc,
    sq_x,
    dots,
    moved_sq,
    x_next,
    h,
    dsm,
    wsm,
    abar,
    astage128,
    w0,
    w1,
    zero,
    X,
    Clean,
    frame_desc,
    fbar,
    sub,
    f_phase,
    step4,
    scale4,
    wo4_rows,
    fc_rows,
    wo_rows,
    cols,
    xcols,
    token,
    D: gl.constexpr,
    R: gl.constexpr,
    BM: gl.constexpr,
    BK: gl.constexpr,
    KC: gl.constexpr,
    NS: gl.constexpr,
    NBYTES: gl.constexpr,
    mma1: gl.constexpr,
    mma2: gl.constexpr,
    a_layout: gl.constexpr,
    IS_LAST: gl.constexpr,
    prow=None,
    a2=None,
    obuf=None,
    op_desc=None,
    obar=None,
):
    item = 2 * j
    cp.wait_group(NS - 3)
    fence_async_shared()
    gl.thread_barrier()
    _fused_issue(wsm.index((item + NS - 1) % NS), item + NS - 1, wo4_rows, fc_rows, wo_rows, cols, BK, KC)

    d4 = warpgroup_mma(dsm.index(7), wsm.index(item % NS), zero, use_acc=False, is_async=True)
    if not IS_LAST:
        if j < 6:
            if (j & 1) == 0:
                mbarrier.expect(fbar.index(1), NBYTES)
                tma.async_copy_global_to_shared(frame_desc, [sub * BM, (j + 1) * BK], fbar.index(1), dsm.index(j + 1))
            else:
                mbarrier.expect(fbar.index(0), NBYTES)
                tma.async_copy_global_to_shared(frame_desc, [sub * BM, (j + 1) * BK], fbar.index(0), dsm.index(j + 1))
        d4 = warpgroup_mma_wait(0, deps=[d4])
    else:
        d4 = warpgroup_mma_wait(0, deps=[d4])
        fence_async_shared()
        gl.thread_barrier()
        mbarrier.expect(fbar.index(1), NBYTES)
        tma.async_copy_global_to_shared(frame_desc, [sub * BM, 7 * BK], fbar.index(1), dsm.index(7))

    if j == 0:
        mbarrier.wait(obar, 0)
    if j == 4:
        mbarrier.wait(obar, 1)
    mbarrier.wait(abar, f_phase)
    if not IS_LAST:
        if (j & 1) == 0:
            mbarrier.wait(fbar.index(0), (j >> 1) & 1)
        else:
            mbarrier.wait(fbar.index(1), (j >> 1) & 1)
    else:
        mbarrier.wait(fbar.index(1), 1)
    fence_async_shared()
    f_bf = dsm.index(j).load(mma2)
    gl.thread_barrier()
    _fused_issue(wsm.index((item + NS) % NS), item + NS, wo4_rows, fc_rows, wo_rows, cols, BK, KC)
    old_frame = step4 * f_bf.to(gl.float32)
    old_d = (old_frame + _rbf16(d4)) * scale4
    racc = warpgroup_mma_init(old_d)
    racc = warpgroup_mma(w0, astage128.slice(0, BK), racc, is_async=True)
    racc = warpgroup_mma(w1, astage128.slice(BK, BK), racc, is_async=True)
    racc = warpgroup_mma(a2, obuf.index(j % 4), racc, is_async=True)
    d = warpgroup_mma_wait(0, deps=[racc, w0, w1, a2])[0]

    if not IS_LAST:
        fence_async_shared()
        gl.thread_barrier()
        _gv_issue_128(astage128, abar, prow, cols, j + 1, BK)
        if j == 3:
            mbarrier.expect(obar, 4 * 16 * BK * 2)
            for oc in gl.static_range(4):
                tma.async_copy_global_to_shared(op_desc, [token * 16, (4 + oc) * BK], obar, obuf.index(oc))

    moved = _bf16(d)
    dsm.index(j).store(moved)
    a_op = gl.convert_layout(moved, a_layout)
    acc = warpgroup_mma(a_op, wsm.index((item + 1) % NS).permute((1, 0)), acc, is_async=True)
    x = x_next
    if not IS_LAST:
        x_next = gl.load(X + token * D + (j + 1) * BK + xcols).to(gl.float32)
    if j == KC - 2:
        h = gl.load(Clean + token * R + gl.arange(0, R, gl.SliceLayout(0, mma1))).to(gl.float32)
    sq_x += gl.sum(gl.expand_dims(x * x, 0), 1)
    dots += gl.sum(d * x[None, :], 1)
    moved_sq += gl.sum(d * d, 1)
    acc, a_op = warpgroup_mma_wait(0, deps=[acc, a_op])
    return acc, sq_x, dots, moved_sq, x_next, h


@gluon.jit
def _output_resp(
    c,
    dsm,
    wsm,
    change,
    zero,
    scale,
    base,
    wo_rows,
    next_rows,
    cols,
    BK: gl.constexpr,
    KC: gl.constexpr,
    NS: gl.constexpr,
    mma2: gl.constexpr,
):
    cp.wait_group(NS - 2)
    fence_async_shared()
    gl.thread_barrier()
    _issue_rows(
        wsm.index((base + c + NS - 1) % NS),
        gl.where(c + NS - 1 < KC, wo_rows, next_rows),
        cols,
        ((c + NS - 1) % KC) * BK,
    )
    out = warpgroup_mma(change, wsm.index((base + c) % NS), zero, use_acc=False, is_async=True)
    old = dsm.index(c).load(mma2).to(gl.float32)
    out = warpgroup_mma_wait(0, deps=[out, change])[0]
    value = (old + out.to(gl.bfloat16).to(gl.float32)).to(gl.bfloat16)
    dsm.index(c).store((value.to(gl.float32) * scale).to(gl.bfloat16))


@gluon.jit
def _gate_to_fused(
    j,
    acc,
    accx,
    moved_sq,
    h,
    dsm,
    wsm,
    x2,
    Clean,
    base,
    fc_rows,
    wo_rows,
    next_fc_rows,
    cols,
    token,
    R: gl.constexpr,
    XOFF: gl.constexpr,
    BK: gl.constexpr,
    KC: gl.constexpr,
    NS: gl.constexpr,
    mma1: gl.constexpr,
    s_layout: gl.constexpr,
    BM: gl.constexpr,
):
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
    accx = warpgroup_mma(dsm.index(j), x2.index(XOFF + j).permute((1, 0)), accx, is_async=True)
    d = dsm.index(j).load(s_layout).to(gl.float32)
    if j == KC - 2:
        h = gl.load(Clean + token * R + gl.arange(0, R, gl.SliceLayout(0, mma1))).to(gl.float32)
    moved_sq += gl.sum(gl.reshape(d * d, [BM, BK // 8, 8]), 2)
    return acc, accx, moved_sq, h


@gluon.jit
def _output_gate(
    c,
    acc,
    accx,
    moved_sq,
    h,
    dsm,
    wsm,
    x2,
    Clean,
    change,
    zero,
    scale,
    base,
    wo_rows,
    fc_rows,
    next_rows,
    cols,
    token,
    R: gl.constexpr,
    BK: gl.constexpr,
    KC: gl.constexpr,
    NS: gl.constexpr,
    BM: gl.constexpr,
    mma1: gl.constexpr,
    mma2: gl.constexpr,
    mmax: gl.constexpr,
    s_layout: gl.constexpr,
):
    item = 2 * c
    cp.wait_group(NS - 3)
    fence_async_shared()
    gl.thread_barrier()
    _fused_issue(wsm.index((base + item + NS - 1) % NS), item + NS - 1, wo_rows, fc_rows, next_rows, cols, BK, KC)
    out = warpgroup_mma(change, wsm.index((base + item) % NS), zero, use_acc=False, is_async=True)
    old = dsm.index(c).load(mma2).to(gl.float32)
    out = warpgroup_mma_wait(0, deps=[out, change])[0]
    value = (old + out.to(gl.bfloat16).to(gl.float32)).to(gl.bfloat16)
    moved = (value.to(gl.float32) * scale).to(gl.bfloat16)
    dsm.index(c).store(moved)
    gl.thread_barrier()
    _fused_issue(wsm.index((base + item + NS) % NS), item + NS, wo_rows, fc_rows, next_rows, cols, BK, KC)
    operand = gl.convert_layout(moved, gl.DotOperandLayout(operand_index=0, parent=mma1, k_width=2))
    xoperand = gl.convert_layout(moved, gl.DotOperandLayout(operand_index=0, parent=mmax, k_width=2))
    acc = warpgroup_mma(operand, wsm.index((base + item + 1) % NS).permute((1, 0)), acc, is_async=True)
    # Packed XPMB sits in t2[0..7] (rows 4..6 are XPB)
    accx = warpgroup_mma(xoperand, x2.index(c).permute((1, 0)), accx, is_async=True)
    d = dsm.index(c).load(s_layout).to(gl.float32)
    if c == KC - 2:
        h = gl.load(Clean + token * R + gl.arange(0, R, gl.SliceLayout(0, mma1))).to(gl.float32)
    moved_sq += gl.sum(gl.reshape(d * d, [BM, BK // 8, 8]), 2)
    acc, accx, operand, xoperand = warpgroup_mma_wait(0, deps=[acc, accx, operand, xoperand])
    return acc, accx, moved_sq, h


@gluon.jit
def _output_readout_tc(
    c,
    accr,
    s1,
    dsm,
    wsm,
    v2,
    change,
    zero,
    wo_rows,
    cols,
    BK: gl.constexpr,
    KC: gl.constexpr,
    NS: gl.constexpr,
    mma2: gl.constexpr,
    mmax: gl.constexpr,
    BM: gl.constexpr = 64,
):
    if c < KC - 2:
        cp.wait_group(NS - 2)
    else:
        cp.wait_group(0)
    fence_async_shared()
    gl.thread_barrier()
    future = c + NS - 1
    if future < KC:
        _issue_rows(wsm.index(future % NS), wo_rows, cols, future * BK)
    out = warpgroup_mma(change, wsm.index(c % NS), zero, use_acc=False, is_async=True)
    old = dsm.index(c).load(mma2)
    out = warpgroup_mma_wait(0, deps=[out, change])[0]
    value = (old.to(gl.float32) + out.to(gl.bfloat16).to(gl.float32)).to(gl.bfloat16)
    vop = gl.convert_layout(value, gl.DotOperandLayout(operand_index=0, parent=mmax, k_width=2))
    # VP sits in t2[8..15] (loaded at vbar).
    accr = warpgroup_mma(vop, v2.index(8 + c).permute((1, 0)), accr, is_async=True)
    v = value.to(gl.float32)
    s1 += _row_sum(v * v, BM, BK)
    accr, vop = warpgroup_mma_wait(0, deps=[accr, vop])
    return accr, s1


@gluon.jit
def _chain3_fbar2_kernel(
    c4_desc,
    w_desc,
    frame_desc,
    Wo4,
    Routes4,
    Steps4,
    Scale4,
    XA,
    FcA,
    WoA,
    RoutesA,
    CleanA,
    ScaleA,
    FcM,
    WoM,
    RoutesM,
    CleanM,
    ScaleM,
    FcB,
    WoB,
    RoutesB,
    CleanB,
    Diag,
    Stats,
    XPMB,
    SQM,
    SQB,
    VP,
    TILES,
    VT,
    RIX,
    op_desc,
    Fields,
    Labels,
    B1,
    B2,
    CtrlH,
    ResOut,
    P: gl.constexpr,
    D: gl.constexpr,
    R: gl.constexpr,
    BM: gl.constexpr,
    NS: gl.constexpr,
    EPSILON: gl.constexpr,
    FUSED_RES: gl.constexpr,
    num_warps: gl.constexpr,
):
    BK: gl.constexpr = 64
    KC: gl.constexpr = D // BK
    MT: gl.constexpr = P // BM
    NBYTES: gl.constexpr = BM * BK * 2
    gl.static_assert(NS == 3 and BM == 16 * num_warps and KC == 8)

    tile = gl.program_id(0)
    token = tile // MT
    sub = tile % MT
    row0 = token * P + sub * BM

    dsm = gl.allocate_shared_memory(gl.bfloat16, [KC, BM, BK], c4_desc.layout)
    wsm = gl.allocate_shared_memory(
        gl.bfloat16, [NS, R, BK], gl.NVMMASharedLayout.get_default_for([R, BK], gl.bfloat16)
    )
    astage = gl.allocate_shared_memory(gl.bfloat16, [2, BK, BK], c4_desc.layout)
    wbuf = gl.allocate_shared_memory(gl.bfloat16, [BM, BK], c4_desc.layout)

    c4bar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    mbarrier.init(c4bar, count=1)
    fbar = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    mbarrier.init(fbar.index(0), count=1)
    mbarrier.init(fbar.index(1), count=1)
    abar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    mbarrier.init(abar, count=num_warps * 32)
    vbar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    mbarrier.init(vbar, count=num_warps * 32)
    wbar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    mbarrier.init(wbar, count=1)
    obar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    mbarrier.init(obar, count=1)

    obuf = wbuf._reinterpret(gl.bfloat16, [4, 16, BK], op_desc.layout)
    astage128 = astage._reinterpret(gl.bfloat16, [2 * BK, BK], c4_desc.layout)
    head_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for([2 * BK, 16], gl.bfloat16)
    ebuf_all = astage._reinterpret(gl.bfloat16, [4, 2 * BK, 16], head_layout)
    t2 = astage._reinterpret(gl.bfloat16, [16, 8, BK], c4_desc.layout)

    mbarrier.expect(wbar, 2 * NBYTES)
    tma.async_copy_global_to_shared(w_desc, [row0, 0], wbar, wbuf)
    tma.async_copy_global_to_shared(w_desc, [row0, BK], wbar, astage.index(1))
    mbarrier.expect(c4bar, NBYTES)
    tma.async_copy_global_to_shared(c4_desc, [row0, 0], c4bar, dsm.index(7))
    mbarrier.expect(fbar.index(0), NBYTES)
    tma.async_copy_global_to_shared(frame_desc, [sub * BM, 0], fbar.index(0), dsm.index(0))

    g_layout: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [num_warps, 1], [1, 0])
    rr = gl.arange(0, R, gl.SliceLayout(1, g_layout))
    cols = gl.arange(0, BK, gl.SliceLayout(0, g_layout))
    chosen_4 = gl.load(Routes4 + token * R + rr).to(gl.int32)
    chosen_a = gl.load(RoutesA + token * R + rr).to(gl.int32)
    _issue_rows(wsm.index(0), Wo4 + chosen_4 * D, cols, 0)
    _issue_rows(wsm.index(1), FcA + chosen_a * D, cols, 0)

    e_layout: gl.constexpr = gl.BlockedLayout([1, 8], [16, 2], [num_warps, 1], [1, 0])
    sel_bf = gl.where(
        gl.arange(0, 2 * BK, gl.SliceLayout(1, e_layout))[:, None] // 16
        == gl.arange(0, 16, gl.SliceLayout(0, e_layout))[None, :] % 8,
        1.0,
        0.0,
    ).to(gl.bfloat16)
    ebuf_all.index(0).store(sel_bf)

    r128 = gl.arange(0, 2 * BK, gl.SliceLayout(1, g_layout))
    prow = VT + gl.load(RIX + token * (2 * BK) + r128).to(gl.int64) * D
    chosen_m = gl.load(RoutesM + token * R + rr).to(gl.int32)
    chosen_b = gl.load(RoutesB + token * R + rr).to(gl.int32)

    mma1: gl.constexpr = gl.NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=[num_warps, 1], instr_shape=[16, R, 16]
    )
    mma2: gl.constexpr = gl.NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=[num_warps, 1], instr_shape=[16, BK, 16]
    )
    mmax: gl.constexpr = gl.NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=[num_warps, 1], instr_shape=[16, 8, 16]
    )
    mmas: gl.constexpr = gl.NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=[num_warps, 1], instr_shape=[16, 16, 16]
    )
    a_layout: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mma1, k_width=2)
    w_layout: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mma2, k_width=2)
    sw_layout: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mmas, k_width=2)
    s_layout: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [num_warps, 1], [1, 0])
    xcols2 = gl.arange(0, BK, gl.SliceLayout(0, mma2))
    xa_next = gl.load(XA + token * D + xcols2).to(gl.float32)
    step4 = gl.load(Steps4 + token).to(gl.float32)
    scale_4 = gl.load(Scale4).to(gl.float32)
    scale_a = gl.load(ScaleA).to(gl.float32)
    scale_m = gl.load(ScaleM).to(gl.float32)
    zero = gl.zeros([BM, BK], gl.float32, mma2)

    mbarrier.wait(wbar, 0)
    w0 = wbuf.load(w_layout)
    w1 = astage.index(1).load(w_layout)
    fence_async_shared()
    gl.thread_barrier()
    mbarrier.expect(obar, 4 * 16 * BK * 2)
    for oc in gl.static_range(4):
        tma.async_copy_global_to_shared(op_desc, [token * 16, oc * BK], obar, obuf.index(oc))
    sw0 = gl.convert_layout(w0, sw_layout)
    sw1 = gl.convert_layout(w1, sw_layout)
    sums = warpgroup_mma(
        sw0, ebuf_all.index(0).slice(0, BK), gl.zeros([BM, 16], gl.float32, mmas), use_acc=False, is_async=True
    )
    sums = warpgroup_mma(sw1, ebuf_all.index(0).slice(BK, BK), sums, is_async=True)
    sums = warpgroup_mma_wait(0, deps=[sums, sw0, sw1])[0]
    a2 = gl.convert_layout(sums.to(gl.bfloat16), w_layout)

    fence_async_shared()
    gl.thread_barrier()
    _gv_issue_128(astage128, abar, prow, cols, 0, BK)

    sq_x = gl.zeros([1], gl.float32, gl.SliceLayout(1, mma2))
    dots = gl.zeros([BM], gl.float32, gl.SliceLayout(1, mma2))
    moved_sq = dots
    acc = gl.zeros([BM, R], gl.float32, mma1)
    h = gl.zeros([R], gl.float32, gl.SliceLayout(0, mma1))
    mbarrier.wait(c4bar, 0)
    for j in range(KC - 1):
        acc, sq_x, dots, moved_sq, xa_next, h = _gate_resp_fbar2(
            j,
            acc,
            sq_x,
            dots,
            moved_sq,
            xa_next,
            h,
            dsm,
            wsm,
            abar,
            astage128,
            w0,
            w1,
            zero,
            XA,
            CleanA,
            frame_desc,
            fbar,
            sub,
            j & 1,
            step4,
            scale_4,
            Wo4 + chosen_4 * D,
            FcA + chosen_a * D,
            WoA + chosen_a * D,
            cols,
            xcols2,
            token,
            D=D,
            R=R,
            BM=BM,
            BK=BK,
            KC=KC,
            NS=NS,
            NBYTES=NBYTES,
            mma1=mma1,
            mma2=mma2,
            a_layout=a_layout,
            IS_LAST=False,
            prow=prow,
            a2=a2,
            obuf=obuf,
            op_desc=op_desc,
            obar=obar,
        )
    acc, sq_x, dots, moved_sq, xa_next, h = _gate_resp_fbar2(
        KC - 1,
        acc,
        sq_x,
        dots,
        moved_sq,
        xa_next,
        h,
        dsm,
        wsm,
        abar,
        astage128,
        w0,
        w1,
        zero,
        XA,
        CleanA,
        frame_desc,
        fbar,
        sub,
        1,
        step4,
        scale_4,
        Wo4 + chosen_4 * D,
        FcA + chosen_a * D,
        WoA + chosen_a * D,
        cols,
        xcols2,
        token,
        D=D,
        R=R,
        BM=BM,
        BK=BK,
        KC=KC,
        NS=NS,
        NBYTES=NBYTES,
        mma1=mma1,
        mma2=mma2,
        a_layout=a_layout,
        IS_LAST=True,
        prow=prow,
        a2=a2,
        obuf=obuf,
        op_desc=op_desc,
        obar=obar,
    )
    sq_x, dots, moved_sq = _gate_done(sq_x, dots, moved_sq, mma1)

    # Load packed XPMB (into t2[0..7]) and VP (into t2[8..15]) once behind block-5 output.
    fence_async_shared()
    gl.thread_barrier()
    _rows_issue(astage.index(0), XPMB, token, True, D, BK, num_warps)
    _rows_issue(astage.index(1), VP, token, True, D, BK, num_warps)
    cp.mbarrier_arrive(vbar, increment_count=False)
    change = _change(acc, sq_x, dots, moved_sq, h, D, EPSILON, mma1, mma2)
    for c in range(KC):
        _output_resp(
            c,
            dsm,
            wsm,
            change,
            zero,
            scale_a,
            (2 * KC) % NS,
            WoA + chosen_a * D,
            FcM + chosen_m * D,
            cols,
            BK=BK,
            KC=KC,
            NS=NS,
            mma2=mma2,
        )

    kc = KC + (TILES >> 31)
    mbarrier.wait(vbar, 0)
    acc, accx, moved_sq, h = _gate_tc_init(BM, BK, R, s_layout, mma1, mmax)
    for j in range(kc):
        acc, accx, moved_sq, h = _gate_to_fused(
            j,
            acc,
            accx,
            moved_sq,
            h,
            dsm,
            wsm,
            t2,
            CleanM,
            (3 * KC) % NS,
            FcM + chosen_m * D,
            WoM + chosen_m * D,
            FcB + chosen_b * D,
            cols,
            token,
            R=R,
            XOFF=0,
            BK=BK,
            KC=KC,
            NS=NS,
            mma1=mma1,
            s_layout=s_layout,
            BM=BM,
        )
    acc, sq_x, dots, moved_sq = _gate_tc_done(acc, accx, moved_sq, gl.load(SQM + token).to(gl.float32), mma1, mmax, HI_HALF=False)
    change = _change(acc, sq_x, dots, moved_sq, h, D, EPSILON, mma1, mma2)
    acc = gl.zeros([BM, R], gl.float32, mma1)
    accx = gl.zeros([BM, 8], gl.float32, mmax)
    h = gl.zeros([R], gl.float32, gl.SliceLayout(0, mma1))
    moved_sq = gl.sum(gl.reshape(gl.zeros([BM, BK], gl.float32, s_layout), [BM, BK // 8, 8]), 2)
    for c in range(kc):
        acc, accx, moved_sq, h = _output_gate(
            c,
            acc,
            accx,
            moved_sq,
            h,
            dsm,
            wsm,
            t2,
            CleanB,
            change,
            zero,
            scale_m,
            (4 * KC) % NS,
            WoM + chosen_m * D,
            FcB + chosen_b * D,
            WoB + chosen_b * D,
            cols,
            token,
            R,
            BK,
            KC,
            NS,
            BM,
            mma1,
            mma2,
            mmax,
            s_layout,
        )
    acc, sq_x, dots, moved_sq = _gate_tc_done(acc, accx, moved_sq, gl.load(SQB + token).to(gl.float32), mma1, mmax, HI_HALF=True)
    change = _change(acc, sq_x, dots, moved_sq, h, D, EPSILON, mma1, mma2)
    accr = gl.zeros([BM, 8], gl.float32, mmax)
    s1 = _row_sum(zero, BM, BK)
    for c in range(kc):
        accr, s1 = _output_readout_tc(
            c,
            accr,
            s1,
            dsm,
            wsm,
            t2,
            change,
            zero,
            WoB + chosen_b * D,
            cols,
            BK=BK,
            KC=KC,
            NS=NS,
            mma2=mma2,
            mmax=mmax,
            BM=BM,
        )
    s0, s1, s2, s3, s4 = _readout_tc_done(accr, s1, mma2, mmax)
    s5 = s1 * gl.load(Diag + token).to(gl.float32)
    _fused_res_store(ResOut, Fields, Labels, B1, B2, CtrlH, token, sub * BM, step4, s0, s1, s2, s3, s4, s5, P, BM, mma2)
    cp.wait_group(0)
    mbarrier.invalidate(c4bar)
    mbarrier.invalidate(fbar.index(0))
    mbarrier.invalidate(fbar.index(1))
    mbarrier.invalidate(abar)
    mbarrier.invalidate(vbar)
    mbarrier.invalidate(wbar)
    mbarrier.invalidate(obar)


def fused_resp_visit_readout_res(
    change4,
    frame,
    wo4,
    routes4,
    steps4,
    scale4,
    xa,
    fc_a,
    wo_a,
    routes_a,
    clean_a,
    scale_a,
    weights,
    vt,
    fc_m,
    wo_m,
    routes_m,
    clean_m,
    scale_m,
    fc_b,
    wo_b,
    routes_b,
    clean_b,
    diag,
    xpmb,
    sqm,
    sqb,
    vp,
    rix,
    op,
    fields,
    labels,
    b1,
    b2,
    ctrl_h,
):
    n, p, r = change4.shape
    d = xa.shape[1]
    bm = 64
    tiles = n * (p // bm)
    bf = lambda z: z.contiguous()
    f32 = lambda z: z.contiguous()
    layout = gl.NVMMASharedLayout.get_default_for([bm, 64], gl.bfloat16)
    c4_desc = TensorDescriptor.from_tensor(bf(change4).view(n * p, r), [bm, 64], layout)
    w_desc = TensorDescriptor.from_tensor(bf(weights).view(n * p, weights.shape[-1]), [bm, 64], layout)
    frame_desc = TensorDescriptor.from_tensor(bf(frame), [bm, 64], layout)
    op_desc = TensorDescriptor.from_tensor(
        bf(op).view(n * 16, d), [16, 64], gl.NVMMASharedLayout.get_default_for([16, 64], gl.bfloat16)
    )
    res_out = torch.empty((n, p), device=xa.device, dtype=torch.bfloat16)
    _chain3_fbar2_kernel[(tiles,)](
        c4_desc,
        w_desc,
        frame_desc,
        bf(wo4),
        routes4.contiguous(),
        f32(steps4).reshape(-1),
        scale4,
        f32(xa),
        bf(fc_a),
        bf(wo_a),
        routes_a.contiguous(),
        f32(clean_a),
        scale_a,
        bf(fc_m),
        bf(wo_m),
        routes_m.contiguous(),
        f32(clean_m),
        scale_m,
        bf(fc_b),
        bf(wo_b),
        routes_b.contiguous(),
        f32(clean_b),
        f32(diag),
        res_out,
        bf(xpmb),
        f32(sqm),
        f32(sqb),
        bf(vp),
        tiles,
        bf(vt),
        rix.contiguous(),
        op_desc,
        fields.contiguous(),
        labels.contiguous(),
        b1.contiguous(),
        b2.contiguous(),
        ctrl_h.contiguous(),
        res_out,
        p,
        d,
        r,
        BM=bm,
        NS=3,
        EPSILON=EPS,
        FUSED_RES=True,
        num_warps=4,
    )
    return res_out


@triton.jit
def _frame_recon_scatter_kernel(
    Res,
    Frame,
    Control,
    Boost,
    DstIdx,
    Out,
    N: tl.constexpr,
    P: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    CORR_SCALE=1.0,
):
    """Add the projected correction to each selected position's control at its inverse inclusion probability."""
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    r_ok = rm < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in tl.range(0, P, BK, num_stages=3):
        rk = k0 + tl.arange(0, BK)
        a = tl.load(Res + rm[:, None] * P + rk[None, :], r_ok[:, None], other=0.0)
        b = tl.load(Frame + rk[:, None] * 512 + rn[None, :])
        acc = tl.dot(a, b, acc)
    ctrl = tl.load(Control + rm[:, None] * 512 + rn[None, :], r_ok[:, None], other=0.0).to(tl.float32)
    boost = tl.load(Boost + rm, r_ok, other=1.0)[:, None]
    val = ctrl + (boost * (CORR_SCALE / 512.0)) * acc
    dst_row = tl.load(DstIdx + rm, r_ok, other=0).to(tl.int64)
    tl.store(Out + dst_row[:, None] * 512 + rn[None, :], val, r_ok[:, None])


def recon_scatter_frame(
    res_bf16: torch.Tensor,
    control: torch.Tensor,
    frame_bf16: torch.Tensor,
    boost: torch.Tensor,
    out: torch.Tensor,
    dst_idx: torch.Tensor,
    bm: int = 64,
    bn: int = 64,
    corr_scale: float = 1.0,
):
    """Project fused bf16 frame residuals and scatter into control_all."""
    n, p = res_bf16.shape
    _frame_recon_scatter_kernel[(triton.cdiv(n, bm), 512 // bn)](
        res_bf16,
        frame_bf16.contiguous(),
        control.contiguous(),
        boost.reshape(-1).contiguous(),
        dst_idx.contiguous(),
        out,
        n,
        p,
        bm,
        bn,
        64,
        float(corr_scale),
        num_warps=4,
        enable_fp_fusion=True,
    )
