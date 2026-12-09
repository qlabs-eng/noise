"""Identity and Cut key scans share the receiver pipeline, finite rotary move and raw projection responses.
Identity stores gated lexical credits. The Cut stores value-gate dots. The query scans share the finite rotary
move and scalar moment evaluation."""
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import (
    fence_async_shared, mbarrier, tma, warpgroup_mma, warpgroup_mma_wait)
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor
import torch
from visit_chain import _bf16
_L1_STREAM = None
_L1_EV = None

LOG2E = gl.constexpr(1.4426950408889634)
INV_LOG2E = gl.constexpr(0.6931471805599453)


@gluon.jit
def _emit_gate_dot(raw, sources, out, layer_row, head, rows, channels, T: gl.constexpr,
                   ROWS: gl.constexpr, TokenIds=None):
    layer = layer_row // ROWS
    if layer % 2 == 1:
        slot = layer // 2
        source = sources[0]
        for i in gl.static_range(1, 4):
            source = gl.where(slot == i, sources[i], source)
        row = layer_row % ROWS * T + rows
        table_row = gl.load(TokenIds + row).to(gl.int32) if TokenIds is not None else row
        lexical = gl.load(source + table_row[:, None] * 512 + head * 64 + channels[None, :])
        projection = gl.sum(raw * lexical.to(gl.float32), axis=1)
        gl.store(out + (slot * ROWS * T + row) * 8 + head, projection)


def gate_dot_arguments(capture, dots):
    ids = capture.inputs['transformer.wte']
    sources = tuple(capture.outputs[f'value_embeds.{i}'] for i in (1, 3, 5, 7))
    return sources, dots, ids


@gluon.jit
def _issue(q_desc, h_desc, lse_desc, cen_desc, bar, qsm, hsm, lsesm, censm, slot, row, hub_row, hub_col, pred,
           BS: gl.constexpr):
    mbarrier.expect(bar.index(slot), 2 * BS * 64 * 2 + 2 * BS * 4, pred=pred)
    tma.async_copy_global_to_shared(q_desc, [row, 0], bar.index(slot), qsm.index(slot), pred=pred)
    tma.async_copy_global_to_shared(h_desc, [hub_row, hub_col], bar.index(slot), hsm.index(slot), pred=pred)
    tma.async_copy_global_to_shared(lse_desc, [row // BS, 0], bar.index(slot), lsesm.index(slot), pred=pred)
    tma.async_copy_global_to_shared(cen_desc, [row // BS, 0], bar.index(slot), censm.index(slot), pred=pred)


@gluon.jit
def _tile_products(bar, ksm, vsm, qsm, hsm, lse_view, cen_view, zero_s, slot, phase, mma_s: gl.constexpr):
    mbarrier.wait(bar.index(slot), phase)
    logit = warpgroup_mma(ksm, qsm.index(slot).permute((1, 0)), zero_s, use_acc=False, is_async=True)
    score = warpgroup_mma(vsm, hsm.index(slot).permute((1, 0)), zero_s, use_acc=False, is_async=True)
    lse = lse_view.index(slot).load(gl.SliceLayout(0, mma_s)) * LOG2E
    center = cen_view.index(slot).load(gl.SliceLayout(0, mma_s))
    return logit, score, lse, center


@gluon.jit
def _inverse_probability(it, quarter, half, sampled, even_layer):
    scale_even = gl.where(it < quarter, 1.0, gl.where(it < half, 2.0, 4.0))
    scale_odd = gl.where(it < half, 1.0, 2.0)
    return gl.where(sampled, gl.where(even_layer, scale_even, scale_odd), 1.0)


@gluon.jit
def _tile_sums(a, logit, score, center, target, cols, t0, it, Window, qsm, hsm, g2sm, slot,
               p2, raw64, q2, r2, BT: gl.constexpr, BS: gl.constexpr, a_f: gl.constexpr, inverse_probability):
    c = score - center[None, :]
    edge = (it * BS < t0 + BT - 1) | (it * BS + BS - 1 - t0 > Window)
    if edge:
        lag = (it * BS + cols)[None, :] - target[:, None]
        valid = (lag >= 0) & (lag <= Window)
        a = gl.where(valid, a, 0.0)
        c = gl.where(valid, c, 0.0)
    weighted = a * inverse_probability
    w1 = weighted * c
    w2 = (0.5 - a) * w1
    w2l = w2 * logit
    w1d = gl.convert_layout(_bf16(w1), a_f)
    probability = gl.convert_layout(_bf16(weighted), a_f)
    w2d = gl.convert_layout(_bf16(w2), a_f)
    w2ld = gl.convert_layout(_bf16(w2l), a_f)
    p2 = warpgroup_mma(w1d, qsm.index(slot), p2, is_async=True)
    raw64 = warpgroup_mma(probability, hsm.index(slot), raw64, is_async=True)
    q2 = warpgroup_mma(w2d, g2sm, q2, is_async=True)
    r2 = warpgroup_mma(w2ld, qsm.index(slot), r2, is_async=True)
    return p2, raw64, q2, r2, w1d, probability, w2d, w2ld


@gluon.jit
def _rotary_coefficients(angle_ptr, Cos, Sin, d):
    angle = angle_ptr + (d & 31)[None, :]
    return gl.load(Cos + angle), gl.load(Sin + angle) * gl.where(d < 32, 1.0, -1.0)[None, :]


@gluon.jit
def _normalized_move(clean, inv_scale, sigma, eps: gl.constexpr):
    sq_eps = gl.sum(clean * clean, 1)[:, None] * (1.0 / 64.0) + eps * inv_scale * inv_scale
    ratio = (2.0 * sigma * clean + sigma * sigma) * (1.0 / 64.0) / sq_eps
    root = gl.sqrt(1.0 + ratio)
    radial = -ratio / (root * (1.0 + root))
    inv = gl.rsqrt(sq_eps)
    return radial * inv, sigma * inv * (1.0 + radial), inv_scale / sigma


@gluon.jit
def _axis_moment(a, b, first, square, mixed, scalar_first, scalar_square):
    return (b * first + b * b * square + a * b * mixed
            + a * scalar_first[:, None] + a * a * scalar_square[:, None])


@gluon.jit
def _raw_response(response, cs, sn):
    rows: gl.constexpr = response.shape[0]
    first, second = gl.split(gl.permute(gl.reshape(response, [rows, 2, 32]), (0, 2, 1)))
    other = gl.reshape(gl.permute(gl.join(second, first), (0, 2, 1)), [rows, 64])
    return cs * response - sn * gl.convert_layout(other, response.type.layout)


@gluon.jit
def _key_response(a, b, inv_step, cs, sn, p2, q2, r2, ksm, logit_scale: gl.constexpr):
    layout: gl.constexpr = a.type.layout
    first = gl.convert_layout(p2 * 0.125, layout)
    square = gl.convert_layout(q2, layout)
    mixed = gl.convert_layout(r2 * logit_scale, layout)
    clean = ksm.load(layout).to(gl.float32)
    moved = _axis_moment(a, b, first, square, 2.0 * mixed, gl.sum(clean * first, 1), gl.sum(clean * mixed, 1))
    return _raw_response(moved * inv_step, cs, sn)


@gluon.jit
def _key_l1_kernel(k_desc, q_desc, h_desc, lse_desc, OutMap, ValueOut, VALUE_LAYER, VALUE_TOKEN, ROWS: gl.constexpr, Lexical, Dots, T: gl.constexpr, Window: gl.constexpr, BT: gl.constexpr, BS: gl.constexpr, STAGES: gl.constexpr, OUT_H: gl.constexpr, num_warps: gl.constexpr, ReceiverSeeds=None, TokenIds=None):
    head = gl.program_id(0); t0 = gl.program_id(1) * BT; base = head * T; layer_row = gl.load(OutMap + head // OUT_H); ksm = gl.allocate_shared_memory(gl.bfloat16, [BT, 64], k_desc.layout); qsm = gl.allocate_shared_memory(gl.bfloat16, [STAGES, BS, 64], q_desc.layout); hsm = gl.allocate_shared_memory(gl.bfloat16, [STAGES, BS, 64], h_desc.layout); lsesm = gl.allocate_shared_memory(gl.float32, [STAGES, 1, BS], lse_desc.layout); kbar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout()); bar = gl.allocate_shared_memory(gl.int64, [STAGES, 1], mbarrier.MBarrierLayout()); mbarrier.init(kbar, count=1)
    for i in gl.static_range(STAGES): mbarrier.init(bar.index(i), count=1)
    first = t0 // BS; last = gl.minimum((t0 + BT - 1 + Window) // BS + 1, T // BS); half = gl.minimum(last, first + 128 // BS); half = half + (last - half + 1) // 2; mbarrier.expect(kbar, BT * 64 * 2); tma.async_copy_global_to_shared(k_desc, [base + t0, 0], kbar, ksm)
    if ReceiverSeeds is not None: idx = (layer_row * 29 + ((head % OUT_H) + 7 * gl.program_id(1)) % 29) % 256; last = gl.where(2 * ((gl.load(ReceiverSeeds + idx + 256).to(gl.int32) >> 21) & 1) + ((gl.load(ReceiverSeeds + idx).to(gl.int32) >> 21) & 1) < 2, half, last)
    for i in gl.static_range(STAGES - 1):
        r0 = base + (first + i) * BS; pr = first + i < last; mbarrier.expect(bar.index(i), 2 * BS * 64 * 2 + BS * 4, pred=pr); tma.async_copy_global_to_shared(q_desc, [r0, 0], bar.index(i), qsm.index(i), pred=pr); tma.async_copy_global_to_shared(h_desc, [r0, 0], bar.index(i), hsm.index(i), pred=pr); tma.async_copy_global_to_shared(lse_desc, [r0 // BS, 0], bar.index(i), lsesm.index(i), pred=pr)
    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[num_warps, 1], instr_shape=[16, BS, 16]); mma_f: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[num_warps, 1], instr_shape=[16, 64, 16]); a_f: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mma_f, k_width=2); vec_lay: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [num_warps, 1], [1, 0]); target = t0 + gl.arange(0, BT, gl.SliceLayout(1, mma_s)); cols = gl.arange(0, BS, gl.SliceLayout(0, mma_s)); raw64 = gl.zeros([BT, 64], gl.float32, mma_f); zero_s = gl.zeros([BT, BS], gl.float32, mma_s); lse_view = lsesm._reinterpret(gl.float32, [STAGES, BS], gl.SwizzledSharedLayout(1, 1, 1, [0])); mbarrier.wait(kbar, 0); n = 0
    for it in range(first, last):
        slot = n % STAGES; ns = (n + STAGES - 1) % STAGES; up = it + STAGES - 1; r1 = base + up * BS; pr1 = up < last; gl.thread_barrier(); mbarrier.expect(bar.index(ns), 2 * BS * 64 * 2 + BS * 4, pred=pr1); tma.async_copy_global_to_shared(q_desc, [r1, 0], bar.index(ns), qsm.index(ns), pred=pr1); tma.async_copy_global_to_shared(h_desc, [r1, 0], bar.index(ns), hsm.index(ns), pred=pr1); tma.async_copy_global_to_shared(lse_desc, [r1 // BS, 0], bar.index(ns), lsesm.index(ns), pred=pr1); mbarrier.wait(bar.index(slot), (n // STAGES) & 1); logit = warpgroup_mma(ksm, qsm.index(slot).permute((1, 0)), zero_s, use_acc=False, is_async=True); lse = lse_view.index(slot).load(gl.SliceLayout(0, mma_s)) * LOG2E; logit = warpgroup_mma_wait(0, deps=[logit]); weights = gl.exp2(logit * (0.125 * LOG2E) - lse[None, :])
        if (it * BS < t0 + BT - 1) | (it * BS + BS - 1 - t0 > Window): lag = (it * BS + cols)[None, :] - target[:, None]; weights = gl.where((lag >= 0) & (lag <= Window), weights, 0.0)
        prob = gl.convert_layout(_bf16(weights * (gl.where(it < half, 1.0, 2.0) if ReceiverSeeds is not None else 1.0)), a_f); raw64 = warpgroup_mma(prob, hsm.index(slot), raw64, is_async=True); raw64, prob = warpgroup_mma_wait(0, deps=[raw64, prob]); n += 1
    mbarrier.invalidate(kbar)
    for i in gl.static_range(STAGES): mbarrier.invalidate(bar.index(i))
    _emit_gate_dot(raw64, Lexical, Dots, layer_row, head % OUT_H, t0 + gl.arange(0, BT, gl.SliceLayout(1, mma_f)), gl.arange(0, 64, gl.SliceLayout(0, mma_f)), T, ROWS, TokenIds); v_rows = t0 + gl.arange(0, BT, gl.SliceLayout(1, vec_lay)); v_cols = gl.arange(0, 64, gl.SliceLayout(0, vec_lay)); gl.thread_barrier(); qsm.index(0).store(raw64.to(gl.bfloat16)); gl.thread_barrier(); gl.store(ValueOut + layer_row.to(gl.int64) * VALUE_LAYER + v_rows[:, None].to(gl.int64) * VALUE_TOKEN + v_cols[None, :] + (head % OUT_H) * 64, qsm.index(0).load(vec_lay))


@gluon.jit
def _key_gluon_kernel(k_desc, v_desc, q_desc, h_desc, lse_desc, cen_desc, InvScale, Cos, Sin, Out,
    OutMap, OUT_LAYER, OUT_TOKEN, ValueOut, VALUE_LAYER, VALUE_TOKEN, ROWS: gl.constexpr,
    Lexical, Dots, KEEP: gl.constexpr,
    T: gl.constexpr, Window: gl.constexpr, Sigma: gl.constexpr, BT: gl.constexpr, BS: gl.constexpr,
    STAGES: gl.constexpr, OUT_H: gl.constexpr, num_warps: gl.constexpr, Gates=None, Destinations=None, ReceiverSeeds=None, TokenIds=None, StepT=None, ID_START: gl.constexpr = 0):
    head = gl.program_id(0)
    if ID_START: head = head + ID_START
    if KEEP < OUT_H:
        mapped = (head // KEEP) * OUT_H + head % KEEP
        head = gl.where(head < ROWS * KEEP, mapped, head + ROWS * (OUT_H - KEEP))
    t0 = gl.program_id(1) * BT
    base = head * T
    if OutMap is None:
        layer_row = head // OUT_H
        block = layer_row // ROWS
        hub_base, hub_col = layer_row * T, (head % OUT_H) * 64
        window = gl.where(block % 4 == 3, T, Window)
    else:
        layer_row = gl.load(OutMap + head // OUT_H)
        hub_base, hub_col, window = base, 0, Window
    ksm = gl.allocate_shared_memory(gl.bfloat16, [BT, 64], k_desc.layout)
    vsm = gl.allocate_shared_memory(gl.bfloat16, [BT, 64], k_desc.layout)
    qsm = gl.allocate_shared_memory(gl.bfloat16, [STAGES, BS, 64], q_desc.layout)
    hsm = gl.allocate_shared_memory(gl.bfloat16, [STAGES, BS, 64], h_desc.layout)
    g2sm = gl.allocate_shared_memory(gl.bfloat16, [BS, 64], q_desc.layout)
    vec_lay: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [num_warps, 1], [1, 0])
    lsesm = gl.allocate_shared_memory(gl.float32, [STAGES, 1, BS], lse_desc.layout)
    censm = gl.allocate_shared_memory(gl.float32, [STAGES, 1, BS], cen_desc.layout)
    kbar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    bar = gl.allocate_shared_memory(gl.int64, [STAGES, 1], mbarrier.MBarrierLayout())
    mbarrier.init(kbar, count=1)
    for i in gl.static_range(STAGES):
        mbarrier.init(bar.index(i), count=1)
    first = t0 // BS
    last = gl.minimum((t0 + BT - 1 + window) // BS + 1, T // BS)
    near_tiles: gl.constexpr = 128 // BS
    near = gl.minimum(last, first + near_tiles)
    quarter = near + (last - near + 3) // 4
    half = near + (last - near + 1) // 2
    stop = last
    sampled = False
    even_layer = True
    if ReceiverSeeds is not None:
        phase_slot = ((head % OUT_H) + 7 * gl.program_id(1)) % 29
        idx = (layer_row * 29 + phase_slot) % 256
        low = (gl.load(ReceiverSeeds + idx).to(gl.int32) >> 21) & 1
        high = (gl.load(ReceiverSeeds + idx + 256).to(gl.int32) >> 21) & 1
        phase = 2 * high + low
        even_layer = (layer_row // ROWS) % 2 == 0
        sampled = True
        stop_even = gl.where(phase < 2, quarter, gl.where(phase == 2, half, last))
        stop_odd = gl.where(phase < 2, half, last)
        stop = gl.where(even_layer, stop_even, stop_odd)
    elif OutMap is None and StepT is not None:
        step_i = gl.load(StepT).to(gl.int32)
        hz = (head * 0x45D9F3B + gl.program_id(1) * 0x1E35A7BD + step_i * 0x2C1B3C6D + 137).to(gl.int32)
        hz = (hz ^ (hz >> 15)) * 0x2C1B3C6D
        hz = (hz ^ (hz >> 12)) * 0x297A2D39
        phase = (hz ^ (hz >> 15)) & 3
        even_layer = (block % 2) == 0
        sampled = True
        stop_even = gl.where(phase < 2, quarter, gl.where(phase == 2, half, last))
        stop_odd = gl.where(phase < 2, half, last)
        stop = gl.where(even_layer, stop_even, stop_odd)
    last = stop
    mbarrier.expect(kbar, 2 * BT * 64 * 2)
    tma.async_copy_global_to_shared(k_desc, [base + t0, 0], kbar, ksm)
    tma.async_copy_global_to_shared(v_desc, [base + t0, 0], kbar, vsm)
    for i in gl.static_range(STAGES - 1):
        _issue(q_desc, h_desc, lse_desc, cen_desc, bar, qsm, hsm, lsesm, censm, i,
               base + (first + i) * BS, hub_base + (first + i) * BS, hub_col, first + i < last, BS)

    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[num_warps, 1],
      instr_shape=[16, BS, 16])
    mma_f: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[num_warps, 1],
      instr_shape=[16, 64, 16])
    a_f: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mma_f, k_width=2)
    target = t0 + gl.arange(0, BT, gl.SliceLayout(1, mma_s))
    cols = gl.arange(0, BS, gl.SliceLayout(0, mma_s))
    p2 = gl.zeros([BT, 64], gl.float32, mma_f)
    q2 = gl.zeros([BT, 64], gl.float32, mma_f)
    r2 = gl.zeros([BT, 64], gl.float32, mma_f)
    raw64 = gl.zeros([BT, 64], gl.float32, mma_f)
    zero_s = gl.zeros([BT, BS], gl.float32, mma_s)
    lse_view = lsesm._reinterpret(gl.float32, [STAGES, BS], gl.SwizzledSharedLayout(1, 1, 1, [0]))
    cen_view = censm._reinterpret(gl.float32, [STAGES, BS], gl.SwizzledSharedLayout(1, 1, 1, [0]))
    mbarrier.wait(kbar, 0)

    n = 0
    for it in range(first, last):
        slot = n % STAGES
        gl.thread_barrier()
        upcoming = it + STAGES - 1
        _issue(q_desc, h_desc, lse_desc, cen_desc, bar, qsm, hsm, lsesm, censm,
               (n + STAGES - 1) % STAGES, base + upcoming * BS, hub_base + upcoming * BS, hub_col, upcoming < last, BS)
        logit, score, lse, center = _tile_products(
            bar, ksm, vsm, qsm, hsm, lse_view, cen_view, zero_s, slot, (n // STAGES) & 1, mma_s)
        lin = qsm.index(slot).load(vec_lay).to(gl.float32)
        g2sm.store(_bf16(lin * lin))
        fence_async_shared()
        logit = warpgroup_mma_wait(1, deps=[logit])
        scaled = logit * (0.125 * LOG2E)
        weights = gl.exp2(scaled - lse[None, :])
        score = warpgroup_mma_wait(0, deps=[score])
        gl.thread_barrier()
        inv_p = _inverse_probability(it, quarter, half, sampled, even_layer) if (ReceiverSeeds is not None or StepT is not None) else 1.0
        p2, raw64, q2, r2, w1d, probability, w2d, w2ld = _tile_sums(
            weights, scaled, score, center, target, cols, t0, it, window,
            qsm, hsm, g2sm, slot, p2, raw64, q2, r2, BT, BS, a_f, inv_p)
        p2, raw64, q2, r2, w1d, probability, w2d, w2ld = warpgroup_mma_wait(
            0, deps=[p2, raw64, q2, r2, w1d, probability, w2d, w2ld])
        n += 1

    mbarrier.invalidate(kbar)
    for i in gl.static_range(STAGES):
        mbarrier.invalidate(bar.index(i))
    value_rows = t0 + gl.arange(0, BT, gl.SliceLayout(1, mma_f))
    value_cols = gl.arange(0, 64, gl.SliceLayout(0, mma_f))
    value = raw64.to(gl.bfloat16)
    if OutMap is None:
        if block % 2 == 1:
            table = block // 2
            pos_v = (layer_row % ROWS) * T + value_rows
            z = gl.load(Gates + (table * (ROWS * T) + pos_v) * OUT_H + head % OUT_H).to(gl.float32)
            gated = value.to(gl.float32) * (2.0 / (1.0 + gl.exp2(-z * LOG2E)))[:, None]
            dst = gl.load(Destinations + pos_v).to(gl.int32)
            offsets = (((dst * 4 + table) * OUT_H + head % OUT_H) * 64)[:, None].to(gl.int64) + value_cols[None, :]
            gl.store(Lexical + offsets, gated)
    else:
        _emit_gate_dot(raw64, Lexical, Dots, layer_row, head % OUT_H, value_rows, value_cols, T, ROWS, TokenIds)
    v_rows = t0 + gl.arange(0, BT, gl.SliceLayout(1, vec_lay))
    v_cols = gl.arange(0, 64, gl.SliceLayout(0, vec_lay))
    gl.thread_barrier()
    vsm.store(value)
    gl.thread_barrier()
    gl.store(ValueOut + layer_row.to(gl.int64) * VALUE_LAYER + v_rows[:, None].to(gl.int64) * VALUE_TOKEN + v_cols[None, :] + (head % OUT_H) * 64, vsm.load(vec_lay))
    out_l: gl.constexpr = gl.BlockedLayout([1, 1], [4, 8], [num_warps, 1], [1, 0])
    rows = t0 + gl.arange(0, BT, gl.SliceLayout(1, out_l))
    d = gl.arange(0, 64, gl.SliceLayout(0, out_l))
    cs, sn = _rotary_coefficients(rows[:, None] * 32, Cos, Sin, d)
    inv_scale = gl.load(InvScale + base + rows)[:, None]
    eps: gl.constexpr = 1e-6 if OutMap is None else 1.1920928955078125e-7
    logit_scale: gl.constexpr = 0.125 * INV_LOG2E
    a, b, inv_step = _normalized_move(ksm.load(out_l).to(gl.float32), inv_scale, Sigma, eps)
    credit = _key_response(a, b, inv_step, cs, sn, p2, q2 * (1.0 / 64.0), r2, ksm, logit_scale)
    gl.thread_barrier()
    vsm.store(_bf16(credit))
    gl.thread_barrier()
    gl.store(Out + layer_row.to(gl.int64) * OUT_LAYER + v_rows[:, None].to(gl.int64) * OUT_TOKEN + (head % OUT_H) * 64 + v_cols[None, :], vsm.load(vec_lay))


def key_values_into(q, k, key_inv_scale, lse, values, hub, center, cos, sin, window, sigma, heads, key_out, layers, packed,
                    batch_rows, gate_args, keep=8, receiver_seeds=None):
    h, t = key_inv_scale.shape
    bt, bs = 64, 64
    f32k = gl.NVMMASharedLayout.get_default_for([bt, 64], gl.bfloat16)
    f_q = gl.NVMMASharedLayout.get_default_for([bs, 64], gl.bfloat16)
    k_c, v_c, q_c, h_c = k.contiguous(), values.contiguous(), q.contiguous(), hub.contiguous()
    lse_c, cen_c = lse.contiguous(), center.contiguous()
    k_desc = TensorDescriptor.from_tensor(k_c.view(h * t, 64), [bt, 64], f32k)
    v_desc = TensorDescriptor.from_tensor(v_c.view(h * t, 64), [bt, 64], f32k)
    q_desc = TensorDescriptor.from_tensor(q_c.view(h * t, 64), [bs, 64], f_q)
    h_desc = TensorDescriptor.from_tensor(h_c.view(h * t, 64), [bs, 64], f_q)
    rows32 = gl.NVMMASharedLayout(swizzle_byte_width=0, element_bitwidth=32, rank=2)
    lse_desc = TensorDescriptor.from_tensor(lse_c.view(h * t // bs, bs), [1, bs], rows32)
    cen_desc = TensorDescriptor.from_tensor(cen_c.view(h * t // bs, bs), [1, bs], rows32)
    gate_sources, dots = gate_args[:2]
    token_ids = gate_args[2] if len(gate_args) == 3 else None
    is_l1456 = window < t; l1_h = batch_rows * heads if is_l1456 else 0
    if is_l1456:
        global _L1_STREAM, _L1_EV
        if _L1_STREAM is None: _L1_STREAM = torch.cuda.Stream(device=k.device); _L1_EV = (torch.cuda.Event(), torch.cuda.Event())
        _L1_EV[0].record(torch.cuda.current_stream()); _L1_STREAM.wait_event(_L1_EV[0])
        with torch.cuda.stream(_L1_STREAM):
            _key_l1_kernel[(l1_h, t // bt)](k_desc, q_desc, h_desc, lse_desc, layers, packed, packed.stride(0), packed.stride(1), batch_rows, gate_sources, dots, T=t, Window=window, BT=bt, BS=bs, STAGES=2, OUT_H=heads, num_warps=bt // 16, ReceiverSeeds=receiver_seeds, TokenIds=token_ids, enable_fp_fusion=True)
        for _t in (k_c, q_c, h_c, lse_c): _t.record_stream(_L1_STREAM)
        _L1_EV[1].record(_L1_STREAM)
    _key_gluon_kernel[(h - l1_h - batch_rows * (heads - keep), t // bt)](k_desc, v_desc, q_desc, h_desc, lse_desc, cen_desc,
      key_inv_scale.contiguous(), cos.contiguous(), sin.contiguous(), key_out, layers,
      key_out.stride(0), key_out.stride(1), packed, packed.stride(0), packed.stride(1), batch_rows,
      gate_sources, dots, keep, T=t, Window=min(window, t), Sigma=sigma, BT=bt, BS=bs,
      STAGES=2, OUT_H=heads, num_warps=bt // 16, ReceiverSeeds=receiver_seeds if keep == heads else None, TokenIds=token_ids, ID_START=l1_h, enable_fp_fusion=True)
    if is_l1456: torch.cuda.current_stream().wait_event(_L1_EV[1])
