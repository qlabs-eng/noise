"""Identity and Cut key scans share the receiver pipeline, finite rotary move and raw projection responses.
Identity stores gated lexical credits. The Cut stores value-gate dots. The query scans share the finite rotary
move and scalar moment evaluation."""
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import (
    fence_async_shared, mbarrier, tma, warpgroup_mma, warpgroup_mma_wait)
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor
import torch
import triton
import triton.language as tl
import b1_toeplitz
from ptx_helpers import _bf16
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
def _inverse_probability(it, near, b1, b2, sampled, even_layer):
    # Exact unbiased Horvitz-Thompson weights for dyadic geometric stopping:
    # Even+B7: [first..near) p=1, [near..b1) p=1/2, [b1..b2) p=1/4, [b2..last) p=1/8
    # Odd VE (B1,B5): [first..b1) p=1, [b1..b2) p=1/2, [b2..last) p=1/4
    scale_even = gl.where(it < near, 1.0, gl.where(it < b1, 2.0, gl.where(it < b2, 4.0, 8.0)))
    scale_odd = gl.where(it < b1, 1.0, gl.where(it < b2, 2.0, 4.0))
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
def _lag_index(slot, dense_end, phase, stride):
    # Draw a uniformly translated lattice of far lags beyond the dense interval.
    return gl.where(slot < dense_end, slot, dense_end + phase + (slot - dense_end) * stride)


@gluon.jit
def _key_gluon_kernel(k_desc, v_desc, q_desc, h_desc, lse_desc, cen_desc, InvScale, Cos, Sin, Out,
    OutMap, OUT_LAYER, OUT_TOKEN, ValueOut, VALUE_LAYER, VALUE_TOKEN, ROWS: gl.constexpr,
    Lexical, Dots, KEEP: gl.constexpr,
    T: gl.constexpr, Window: gl.constexpr, Sigma: gl.constexpr, BT: gl.constexpr, BS: gl.constexpr,
    STAGES: gl.constexpr, OUT_H: gl.constexpr, num_warps: gl.constexpr, Gates=None, Destinations=None, ReceiverSeeds=None, TokenIds=None, StepT=None, ID_START: gl.constexpr = 0, FarMass=None, ID_SKIP_THREE: gl.constexpr = False, ID_SKIP_SIX: gl.constexpr = False, ID_SKIP_TWO: gl.constexpr = False, TAIL_START: gl.constexpr = 0, TAIL_KEEP: gl.constexpr = 8):
    head = gl.program_id(0)
    if ID_START: head = head + ID_START
    if TAIL_KEEP < OUT_H:
        if head >= TAIL_START:
            loc = head - TAIL_START
            head = TAIL_START + (loc // TAIL_KEEP) * OUT_H + (loc % TAIL_KEEP)
    if ID_SKIP_TWO:
        head = gl.where(head >= 2 * ROWS * OUT_H, head + 2 * ROWS * OUT_H, head)
    elif ID_SKIP_THREE:
        head = gl.where(head >= 3 * ROWS * OUT_H, head + ROWS * OUT_H, head)
    if ID_SKIP_SIX:
        head = gl.where(head >= 6 * ROWS * OUT_H, head + ROWS * OUT_H, head)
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
    b1 = gl.minimum(last, near + 2)
    b2 = gl.minimum(last, near + 6)
    stop = last
    sampled = False
    even_layer = True
    if ReceiverSeeds is not None:
        phase_slot = ((head % OUT_H) + 7 * gl.program_id(1)) % 29
        idx = (layer_row * 29 + phase_slot) % 256
        phase = (gl.load(ReceiverSeeds + idx).to(gl.int32) >> 21) & 7
        layer_id = layer_row // ROWS
        even_layer = (layer_id % 2 == 0) | (layer_id == 7)
        sampled = layer_id != 3
        stop_even = gl.where(phase < 4, near, gl.where(phase < 6, b1, gl.where(phase == 6, b2, last)))
        stop_odd = gl.where(phase < 4, b1, gl.where(phase < 6, b2, last))
        stop = gl.where(sampled, gl.where(even_layer, stop_even, stop_odd), last)
    elif OutMap is None and StepT is not None:
        step_i = gl.load(StepT).to(gl.int32)
        hz = (head * 0x45D9F3B + gl.program_id(1) * 0x1E35A7BD + step_i * 0x2C1B3C6D + 137).to(gl.int32)
        hz = (hz ^ (hz >> 15)) * 0x2C1B3C6D
        hz = (hz ^ (hz >> 12)) * 0x297A2D39
        phase = (hz ^ (hz >> 15)) & 7
        even_layer = ((block % 2) == 0) | (block % 4 == 3)
        sampled = True
        stop_even = gl.where(phase < 4, near, gl.where(phase < 6, b1, gl.where(phase == 6, b2, last)))
        stop_odd = gl.where(phase < 4, b1, gl.where(phase < 6, b2, last))
        stop = gl.where(even_layer, stop_even, stop_odd)
    if FarMass is not None:
        # Clean tail probability for local attention, used solely as a sampling ratio.
        index = (layer_row - 4 * ROWS) * OUT_H + head % OUT_H
        point = gl.minimum(T // BS - 1, first + 5)
        mass = gl.load(FarMass + index * (T // BS) + point)
        dense_end = gl.minimum(last, first + 2)
        stride = gl.where(mass < 0.5, 8, 4)
        stride = gl.where(even_layer, stride, stride // 2)
        phase = phase & (stride - 1)
        last = dense_end + (last - dense_end + stride - 1 - phase) // stride
    else:
        last = stop
    mbarrier.expect(kbar, 2 * BT * 64 * 2)
    tma.async_copy_global_to_shared(k_desc, [base + t0, 0], kbar, ksm)
    tma.async_copy_global_to_shared(v_desc, [base + t0, 0], kbar, vsm)
    for i in gl.static_range(STAGES - 1):
        pos = first + i
        if FarMass is not None:
            pos = _lag_index(pos, dense_end, phase, stride)
        _issue(q_desc, h_desc, lse_desc, cen_desc, bar, qsm, hsm, lsesm, censm, i,
               base + pos * BS, hub_base + pos * BS, hub_col, first + i < last, BS)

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
        prefetch = it + STAGES - 1
        if FarMass is not None:
            upcoming = _lag_index(prefetch, dense_end, phase, stride)
            tile = _lag_index(it, dense_end, phase, stride)
        else:
            upcoming, tile = prefetch, it
        _issue(q_desc, h_desc, lse_desc, cen_desc, bar, qsm, hsm, lsesm, censm,
               (n + STAGES - 1) % STAGES, base + upcoming * BS, hub_base + upcoming * BS, hub_col, prefetch < last, BS)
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
        if FarMass is not None:
            inv_p = gl.where(it < dense_end, 1.0, stride.to(gl.float32))
        else:
            inv_p = _inverse_probability(it, near, b1, b2, sampled, even_layer) if (ReceiverSeeds is not None or StepT is not None) else 1.0
        p2, raw64, q2, r2, w1d, probability, w2d, w2ld = _tile_sums(
            weights, scaled, score, center, target, cols, t0, tile, window,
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


def build_madow_schedule_cut(
    block_mass, far_mass, receiver_seeds, layers, n_cta_h, l1_h, batch_rows, heads, t, window,
    is_b7=False, madow_tau=0.05, madow_pmin=0.0625, hub_sq=None, tail_start=0, tail_keep=8, b7_groups=3,
    min_layer=4, near_tiles=2, near_b6=2, b7_sym44=False,
):
    nt = t // 64
    eff_win = min(window, t)
    dev = block_mass.device
    sel_tile = torch.empty((n_cta_h * nt, nt), device=dev, dtype=torch.int32)
    sel_invp = torch.empty((n_cta_h * nt, nt), device=dev, dtype=torch.float32)
    sel_cnt = torch.empty((n_cta_h * nt,), device=dev, dtype=torch.int32)
    if hub_sq is not None:
        h_all = hub_sq.shape[0]
        hub_rms = torch.empty((h_all, nt), device=dev, dtype=torch.float32)
        hub_sum = torch.empty((h_all,), device=dev, dtype=torch.float32)
        _hub_tile_rms_k[(h_all,)](hub_sq, hub_rms, hub_sum, NT=nt, num_warps=4)
    else:
        hub_rms = None
        hub_sum = None
    _madow_schedule_cut_k[(n_cta_h, nt)](
        block_mass, hub_rms, hub_sum, receiver_seeds, layers,
        sel_tile, sel_invp, sel_cnt,
        NT=nt, WIN_TILES=eff_win // 64, ROWS=batch_rows, OUT_H=heads, ID_START=l1_h,
        IS_B7=is_b7, HAS_HUB=(hub_sq is not None), MIN_LAYER=min_layer,
        NEAR_TILES=near_tiles, NEAR_B6=near_b6,
        INV_TAU=1.0 / madow_tau, PMIN=madow_pmin,
        TAIL_START=tail_start, TAIL_KEEP=tail_keep, B7_GROUPS=b7_groups, B7_SYM44=b7_sym44, num_warps=1)
    return sel_tile, sel_invp, sel_cnt


def key_values_into(q, k, key_inv_scale, lse, values, hub, center, cos, sin, window, sigma, heads, key_out, layers, packed,
                    batch_rows, gate_args, keep=8, receiver_seeds=None, skip_first_keys=False, has_l1=True, b1_pack=None, far_mass=None, block_mass=None, is_b7=False, madow_tau=0.06, madow_pmin=0.0625, schedule=None, tail_keep=8):
    global _L1_STREAM, _L1_EV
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
    is_l1456 = bool(has_l1 and (skip_first_keys or (window < t))); l1_h = batch_rows * heads if is_l1456 else 0
    stages_r = 2
    use_l1_stream = is_l1456 and (t >= 2048)
    if is_l1456:
        assert b1_pack is not None
        b1_tbl, b1_a, b1_flg, b1_lse = b1_pack
        if use_l1_stream:
            if _L1_STREAM is None: _L1_STREAM = torch.cuda.Stream(device=k.device); _L1_EV = (torch.cuda.Event(), torch.cuda.Event())
            _L1_EV[0].record(torch.cuda.current_stream()); _L1_STREAM.wait_event(_L1_EV[0])
            with torch.cuda.stream(_L1_STREAM):
                b1_toeplitz.b1_toeplitz_key_l1(h_c, b1_tbl, b1_a, b1_flg, b1_lse, layers, packed, batch_rows, gate_args, t, window, receiver_seeds=receiver_seeds)
            for _t in (h_c, b1_a, b1_flg, b1_lse): _t.record_stream(_L1_STREAM)
            _L1_EV[1].record(_L1_STREAM)
        else:
            b1_toeplitz.b1_toeplitz_key_l1(h_c, b1_tbl, b1_a, b1_flg, b1_lse, layers, packed, batch_rows, gate_args, t, window, receiver_seeds=receiver_seeds)
    tail_start = h - batch_rows * heads
    n_cta_h = h - l1_h - batch_rows * (heads - keep) - batch_rows * (heads - tail_keep)
    nt = t // bt
    eff_win = min(window, t)
    if (schedule is not None or block_mass is not None) and keep == heads:
        if schedule is not None:
            sel_tile, sel_invp, sel_cnt = schedule
        else:
            sel_tile, sel_invp, sel_cnt = build_madow_schedule_cut(
                block_mass, far_mass, receiver_seeds, layers, n_cta_h, l1_h, batch_rows, heads, t, window,
                is_b7=is_b7, madow_tau=madow_tau, madow_pmin=madow_pmin, tail_start=tail_start, tail_keep=tail_keep)
        _key_gluon_madow_kernel[(n_cta_h, nt)](
            k_desc, v_desc, q_desc, h_desc, lse_desc, cen_desc,
            key_inv_scale.contiguous(), cos.contiguous(), sin.contiguous(), key_out, layers,
            key_out.stride(0), key_out.stride(1), packed, packed.stride(0), packed.stride(1), batch_rows,
            gate_sources, dots, keep, sel_tile, sel_invp, sel_cnt,
            T=t, Window=eff_win, Sigma=sigma, BT=bt, BS=bs,
            STAGES=stages_r, OUT_H=heads, num_warps=bt // 16, TokenIds=token_ids, ID_START=l1_h,
            TAIL_START=tail_start, TAIL_KEEP=tail_keep, enable_fp_fusion=True)
    else:
        _key_gluon_kernel[(n_cta_h, nt)](k_desc, v_desc, q_desc, h_desc, lse_desc, cen_desc,
          key_inv_scale.contiguous(), cos.contiguous(), sin.contiguous(), key_out, layers,
          key_out.stride(0), key_out.stride(1), packed, packed.stride(0), packed.stride(1), batch_rows,
          gate_sources, dots, keep, T=t, Window=eff_win, Sigma=sigma, BT=bt, BS=bs,
          STAGES=stages_r, OUT_H=heads, num_warps=bt // 16, ReceiverSeeds=receiver_seeds, TokenIds=token_ids, ID_START=l1_h, FarMass=far_mass, TAIL_START=tail_start, TAIL_KEEP=tail_keep, enable_fp_fusion=True)
    if use_l1_stream: torch.cuda.current_stream().wait_event(_L1_EV[1])



@triton.jit
def _hub_tile_rms_k(HubSq, OutRms, OutSum, NT: tl.constexpr):
    """Per-(head, 64-tok query tile) RMS of upstream hub credit norm-sq (H_TOT, NT*64) -> (H_TOT, NT) + head sums."""
    h = tl.program_id(0).to(tl.int64)
    q = tl.arange(0, NT).to(tl.int64)
    c = tl.arange(0, 64).to(tl.int64)
    sq = tl.load(HubSq + (h * NT + q[:, None]) * 64 + c[None, :], eviction_policy='evict_first').to(tl.float32)
    rms = tl.sqrt(tl.sum(sq, axis=1) * (1.0 / 64.0) + 1.0e-20)
    tl.store(OutRms + h * NT + q, rms)
    tl.store(OutSum + h, tl.sum(rms, axis=0))


@triton.jit
def _quadratic_tail(positions, seed, cta):
    """Swap a uniform draw from this first-stage Madow sample into the last slot.
    Every selected tile contributes to order one; the final slot also estimates
    all quadratic terms with conditional inverse probability equal to count.
    """
    count = tl.max(positions, axis=0)
    h = (seed.to(tl.uint32) + cta.to(tl.uint32) * 0x9E3779B9).to(tl.uint32)
    h = ((h ^ (h >> 16)) * 0x2C1B3C6D).to(tl.uint32)
    h = ((h ^ (h >> 12)) * 0x297A2D39).to(tl.uint32)
    h = h ^ (h >> 16)
    chosen = 1 + ((h.to(tl.uint64) * count.to(tl.uint64)) >> 32).to(tl.int32)
    return tl.where(positions == count, chosen, tl.where(positions == chosen, count, positions))


@triton.jit
def _madow_schedule_cut_k(
    BlockMass, HubRms, HubSum, ReceiverSeeds, OutMap,
    SelTile, SelInvP, SelCount,
    NT: tl.constexpr, WIN_TILES: tl.constexpr,
    ROWS: tl.constexpr, OUT_H: tl.constexpr, ID_START: tl.constexpr,
    IS_B7: tl.constexpr, HAS_HUB: tl.constexpr, MIN_LAYER: tl.constexpr,
    NEAR_TILES: tl.constexpr, NEAR_B6: tl.constexpr,
    INV_TAU: tl.constexpr, PMIN: tl.constexpr,
    TAIL_START: tl.constexpr = 0, TAIL_KEEP: tl.constexpr = 8,
    B7_GROUPS: tl.constexpr = 3, B7_SYM44: tl.constexpr = False,
):
    """Unified per-head-normalized 2D BlockMass*HubRms Madow PPS across B4-7 with exact quantized HT."""
    cta_h = tl.program_id(0)
    k_tile = tl.program_id(1)
    head = cta_h + ID_START
    if TAIL_KEEP < OUT_H:
        if head >= TAIL_START:
            loc = head - TAIL_START
            head = TAIL_START + (loc // TAIL_KEEP) * OUT_H + (loc % TAIL_KEEP)
    cta = cta_h * NT + k_tile
    last = tl.minimum(k_tile + WIN_TILES + 1, NT)
    layer_row = tl.load(OutMap + head // OUT_H)
    layer_id = layer_row // ROWS
    row_in_layer = layer_row % ROWS
    h_in_row = head % OUT_H
    near_cnt = NEAR_TILES if IS_B7 else tl.where(layer_id == 6, NEAR_B6, NEAR_TILES)
    dense_end = tl.minimum(last, k_tile + near_cnt)
    phase_slot = (h_in_row + 7 * k_tile) % 29
    seed_idx = (layer_row * 29 + phase_slot) % 256
    raw_i32 = tl.load(ReceiverSeeds + seed_idx).to(tl.int32)
    q = tl.arange(0, NT)
    active = (q >= k_tile) & (q < last)
    near = active & (q < dense_end)
    far = active & ~near
    if IS_B7:
        bm_head = row_in_layer * B7_GROUPS + ((h_in_row >> 2) if B7_SYM44 else tl.minimum(h_in_row // 2, B7_GROUPS - 1))
        l_slot = 0
    else:
        bm_head = ((layer_id - 4) * ROWS + row_in_layer) * OUT_H + h_in_row
        l_slot = layer_id - MIN_LAYER
    inv_tau = INV_TAU
    pmin = PMIN
    energy = tl.load(BlockMass + bm_head * (NT * NT) + q * NT + k_tile,
                     mask=far, other=0.0).to(tl.float32)
    if HAS_HUB:
        h_idx = (l_slot * ROWS + row_in_layer) * OUT_H + h_in_row
        hr = tl.load(HubRms + h_idx * NT + q, mask=far, other=0.0)
        r_offs = tl.arange(0, triton.next_power_of_2(ROWS))
        h_sum_head = tl.sum(tl.load(HubSum + (l_slot * ROWS + r_offs) * OUT_H + h_in_row, mask=r_offs < ROWS, other=0.0), axis=0)
        inv_h_mean = (ROWS * NT) / tl.maximum(h_sum_head, 1.0e-12)
        score = energy * (hr * inv_h_mean)
    else:
        score = energy
    p = tl.minimum(1.0, tl.maximum(pmin, score * inv_tau))
    grid: tl.constexpr = 65536
    tickets = (p * grid + 0.5).to(tl.int32)
    tickets = tl.where(near, grid, tl.where(far, tickets, 0))
    shift = (raw_i32 >> 8) & (grid - 1)
    end = tl.cumsum(tickets, axis=0) + shift
    chosen = (end >> 16) > ((end - tickets) >> 16)
    inv_p = grid / tl.maximum(tickets, 1).to(tl.float32)
    positions = tl.cumsum(chosen.to(tl.int32), axis=0)
    order = _quadratic_tail(positions, tl.load(ReceiverSeeds + 256 + seed_idx), cta)
    dst = cta * NT + order - 1
    tl.store(SelTile + dst, q, mask=chosen)
    tl.store(SelInvP + dst, inv_p, mask=chosen)
    tl.store(SelCount + cta, tl.max(positions, axis=0))


@gluon.jit
def _key_gluon_madow_kernel(
    k_desc, v_desc, q_desc, h_desc, lse_desc, cen_desc, InvScale, Cos, Sin, Out,
    OutMap, OUT_LAYER, OUT_TOKEN, ValueOut, VALUE_LAYER, VALUE_TOKEN, ROWS: gl.constexpr,
    Lexical, Dots, KEEP: gl.constexpr,
    SelTile, SelInvP, SelCount,
    T: gl.constexpr, Window: gl.constexpr, Sigma: gl.constexpr, BT: gl.constexpr, BS: gl.constexpr,
    STAGES: gl.constexpr, OUT_H: gl.constexpr, num_warps: gl.constexpr,
    TokenIds=None, ID_START: gl.constexpr = 0,
    TAIL_START: gl.constexpr = 0, TAIL_KEEP: gl.constexpr = 8,
):
    """Madow-scheduled Cut _key_gluon_kernel reading precomputed (SelTile, SelInvP, SelCount)."""
    cta_h = gl.program_id(0)
    head = cta_h + ID_START
    if TAIL_KEEP < OUT_H:
        if head >= TAIL_START:
            loc = head - TAIL_START
            head = TAIL_START + (loc // TAIL_KEEP) * OUT_H + (loc % TAIL_KEEP)
    k_tile = gl.program_id(1)
    t0 = k_tile * BT
    base = head * T
    NT: gl.constexpr = T // BS
    cta = cta_h * NT + k_tile
    sel_base = cta.to(gl.int64) * NT
    n_tiles = gl.load(SelCount + cta)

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

    mbarrier.expect(kbar, 2 * BT * 64 * 2)
    tma.async_copy_global_to_shared(k_desc, [base + t0, 0], kbar, ksm)
    tma.async_copy_global_to_shared(v_desc, [base + t0, 0], kbar, vsm)
    for i in gl.static_range(STAGES - 1):
        pred = i < n_tiles
        pos = gl.load(SelTile + sel_base + i, mask=pred, other=k_tile)
        _issue(q_desc, h_desc, lse_desc, cen_desc, bar, qsm, hsm, lsesm, censm, i,
               base + pos * BS, hub_base + pos * BS, hub_col, pred, BS)

    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[num_warps, 1], instr_shape=[16, BS, 16])
    mma_f: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[num_warps, 1], instr_shape=[16, 64, 16])
    a_f: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mma_f, k_width=2)
    target = t0 + gl.arange(0, BT, gl.SliceLayout(1, mma_s))
    cols = gl.arange(0, BS, gl.SliceLayout(0, mma_s))
    p2 = gl.zeros([BT, 64], gl.float32, mma_f)
    raw64 = gl.zeros([BT, 64], gl.float32, mma_f)
    zero_s = gl.zeros([BT, BS], gl.float32, mma_s)
    lse_view = lsesm._reinterpret(gl.float32, [STAGES, BS], gl.SwizzledSharedLayout(1, 1, 1, [0]))
    cen_view = censm._reinterpret(gl.float32, [STAGES, BS], gl.SwizzledSharedLayout(1, 1, 1, [0]))
    mbarrier.wait(kbar, 0)

    gl.static_assert(STAGES == 2)
    for n in range(0, n_tiles - 1):
        slot = n % STAGES
        gl.thread_barrier()
        upcoming = gl.load(SelTile + sel_base + n + 1)
        tile = gl.load(SelTile + sel_base + n)
        inv_p = gl.load(SelInvP + sel_base + n)
        _issue(q_desc, h_desc, lse_desc, cen_desc, bar, qsm, hsm, lsesm, censm,
               (n + 1) % STAGES, base + upcoming * BS, hub_base + upcoming * BS, hub_col, n + 1 < n_tiles, BS)
        logit, score, lse, center = _tile_products(
            bar, ksm, vsm, qsm, hsm, lse_view, cen_view, zero_s, slot, (n // STAGES) & 1, mma_s)
        logit = warpgroup_mma_wait(1, deps=[logit])
        scaled = logit * (0.125 * LOG2E)
        weights = gl.exp2(scaled - lse[None, :])
        edge = (tile * BS < t0 + BT - 1) | (tile * BS + BS - 1 - t0 > window)
        if edge:
            lag = (tile * BS + cols)[None, :] - target[:, None]
            weights = gl.where((lag >= 0) & (lag <= window), weights, 0.0)
        weighted = weights * inv_p
        probability = gl.convert_layout(_bf16(weighted), a_f)
        score = warpgroup_mma_wait(0, deps=[score])
        w1d = gl.convert_layout(_bf16(weighted * (score - center[None, :])), a_f)
        p2 = warpgroup_mma(w1d, qsm.index(slot), p2, is_async=True)
        raw64 = warpgroup_mma(probability, hsm.index(slot), raw64, is_async=True)
        p2, raw64, w1d, probability = warpgroup_mma_wait(0, deps=[p2, raw64, w1d, probability])

    # Uniform second-stage draw: use all products including curvature on this visit.
    n = n_tiles - 1
    slot = n % STAGES
    gl.thread_barrier()
    tile = gl.load(SelTile + sel_base + n)
    inv_p = gl.load(SelInvP + sel_base + n)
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
    p2, raw64, q2, r2, w1d, probability, w2d, w2ld = _tile_sums(
        weights, scaled, score, center, target, cols, t0, tile, window,
        qsm, hsm, g2sm, slot, p2, raw64, zero_s, zero_s, BT, BS, a_f, inv_p)
    p2, raw64, q2, r2, w1d, probability, w2d, w2ld = warpgroup_mma_wait(
        0, deps=[p2, raw64, q2, r2, w1d, probability, w2d, w2ld])

    mbarrier.invalidate(kbar)
    for i in gl.static_range(STAGES):
        mbarrier.invalidate(bar.index(i))
    # The quadratic products above are within-tile; the randomly selected
    # final sample estimates the complete second moments of the finite move.
    q2 = q2 * n_tiles.to(gl.float32)
    r2 = r2 * n_tiles.to(gl.float32)
    value_rows = t0 + gl.arange(0, BT, gl.SliceLayout(1, mma_f))
    value_cols = gl.arange(0, 64, gl.SliceLayout(0, mma_f))
    value = raw64.to(gl.bfloat16)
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
    eps: gl.constexpr = 1.1920928955078125e-7
    logit_scale: gl.constexpr = 0.125 * INV_LOG2E
    a, b, inv_step = _normalized_move(ksm.load(out_l).to(gl.float32), inv_scale, Sigma, eps)
    credit = _key_response(a, b, inv_step, cs, sn, p2, q2 * (1.0 / 64.0), r2, ksm, logit_scale)
    gl.thread_barrier()
    vsm.store(_bf16(credit))
    gl.thread_barrier()
    gl.store(Out + layer_row.to(gl.int64) * OUT_LAYER + v_rows[:, None].to(gl.int64) * OUT_TOKEN + (head % OUT_H) * 64 + v_cols[None, :], vsm.load(vec_lay))


@triton.jit
def _hub_tile_rms_g4_k(HubSq, OutRms, OutSum, NT: tl.constexpr):
    """Per-(4-head group, 64-tok query tile) RMS of summed hub credit norm-sq (B*8, NT*64) -> (B*2, NT)."""
    g = tl.program_id(0).to(tl.int64)
    h0 = g * 4
    q = tl.arange(0, NT).to(tl.int64)
    c = tl.arange(0, 64).to(tl.int64)
    sq = tl.load(HubSq + (h0 * NT + q[:, None]) * 64 + c[None, :], eviction_policy='evict_first').to(tl.float32)
    sq += tl.load(HubSq + ((h0 + 1) * NT + q[:, None]) * 64 + c[None, :], eviction_policy='evict_first').to(tl.float32)
    sq += tl.load(HubSq + ((h0 + 2) * NT + q[:, None]) * 64 + c[None, :], eviction_policy='evict_first').to(tl.float32)
    sq += tl.load(HubSq + ((h0 + 3) * NT + q[:, None]) * 64 + c[None, :], eviction_policy='evict_first').to(tl.float32)
    rms = tl.sqrt(tl.sum(sq, axis=1) * (1.0 / 64.0) + 1.0e-20)
    tl.store(OutRms + g * NT + q, rms)
    tl.store(OutSum + g, tl.sum(rms, axis=0))


@triton.jit
def _madow_schedule_b7_g4_k(
    BlockMass, HubRms, HubSum, ReceiverSeeds, OutMap,
    SelTile, SelInvP, SelCount,
    NT: tl.constexpr, WIN_TILES: tl.constexpr,
    ROWS: tl.constexpr, NEAR_TILES: tl.constexpr,
    INV_TAU_7: tl.constexpr, PMIN_7: tl.constexpr,
    HAS_HUB: tl.constexpr = True,
):
    """Two-stage HT Madow PPS for uniform 4+4 B7 groups (2 CTAs/row): swaps uniform quadratic draw to final slot."""
    cta_g = tl.program_id(0)
    k_tile = tl.program_id(1)
    row_in_layer = cta_g // 2
    gp = cta_g % 2
    cta = cta_g * NT + k_tile
    last = tl.minimum(k_tile + WIN_TILES + 1, NT)
    layer_row = tl.load(OutMap + row_in_layer)
    dense_end = tl.minimum(last, k_tile + NEAR_TILES)
    phase_slot = (gp * 4 + 7 * k_tile) % 29
    seed_idx = (layer_row * 29 + phase_slot) % 256
    raw_i32 = tl.load(ReceiverSeeds + seed_idx).to(tl.int32)
    q = tl.arange(0, NT)
    active = (q >= k_tile) & (q < last)
    near = active & (q < dense_end)
    far = active & ~near
    energy = tl.load(BlockMass + cta_g.to(tl.int64) * (NT * NT) + q * NT + k_tile,
                     mask=far, other=0.0).to(tl.float32)
    if HAS_HUB:
        hr = tl.load(HubRms + cta_g.to(tl.int64) * NT + q, mask=far, other=0.0)
        r_offs = tl.arange(0, triton.next_power_of_2(ROWS))
        h_sum_gp = tl.sum(tl.load(HubSum + r_offs * 2 + gp, mask=r_offs < ROWS, other=0.0), axis=0)
        inv_h_mean = (ROWS * NT) / tl.maximum(h_sum_gp, 1.0e-12)
        score = energy * (hr * inv_h_mean)
    else:
        score = energy
    p = tl.minimum(1.0, tl.maximum(PMIN_7, score * INV_TAU_7))
    grid: tl.constexpr = 65536
    tickets = (p * grid + 0.5).to(tl.int32)
    tickets = tl.where(near, grid, tl.where(far, tickets, 0))
    shift = (raw_i32 >> 8) & (grid - 1)
    end = tl.cumsum(tickets, axis=0) + shift
    chosen = (end >> 16) > ((end - tickets) >> 16)
    inv_p = grid / tl.maximum(tickets, 1).to(tl.float32)
    positions = tl.cumsum(chosen.to(tl.int32), axis=0)
    order = _quadratic_tail(positions, tl.load(ReceiverSeeds + 256 + seed_idx), cta)
    dst = cta.to(tl.int64) * NT + order - 1
    tl.store(SelTile + dst, q, mask=chosen)
    tl.store(SelInvP + dst, inv_p, mask=chosen)
    tl.store(SelCount + cta, tl.max(positions, axis=0))


@gluon.jit
def _issue_q_g4(q_desc, lse_desc, qbar, qsm, lsesm, slot, row, pred, BS: gl.constexpr):
    mbarrier.expect(qbar.index(slot), BS * 64 * 2 + BS * 4, pred=pred)
    tma.async_copy_global_to_shared(q_desc, [row, 0], qbar.index(slot), qsm.index(slot), pred=pred)
    tma.async_copy_global_to_shared(lse_desc, [row // BS, 0], qbar.index(slot), lsesm.index(slot), pred=pred)


@gluon.jit
def _issue_h_g4(h_desc, cen_desc, hbar, hsm0, hsm1, hsm2, hsm3, censm,
                r0, r1, r2, r3, pred, BS: gl.constexpr):
    mbarrier.expect(hbar, 4 * BS * 64 * 2 + 4 * BS * 4, pred=pred)
    tma.async_copy_global_to_shared(h_desc, [r0, 0], hbar, hsm0, pred=pred)
    tma.async_copy_global_to_shared(h_desc, [r1, 0], hbar, hsm1, pred=pred)
    tma.async_copy_global_to_shared(h_desc, [r2, 0], hbar, hsm2, pred=pred)
    tma.async_copy_global_to_shared(h_desc, [r3, 0], hbar, hsm3, pred=pred)
    tma.async_copy_global_to_shared(cen_desc, [r0 // BS, 0], hbar, censm.index(0), pred=pred)
    tma.async_copy_global_to_shared(cen_desc, [r1 // BS, 0], hbar, censm.index(1), pred=pred)
    tma.async_copy_global_to_shared(cen_desc, [r2 // BS, 0], hbar, censm.index(2), pred=pred)
    tma.async_copy_global_to_shared(cen_desc, [r3 // BS, 0], hbar, censm.index(3), pred=pred)


@gluon.jit
def _key_gluon_madow_g4_k(
    k_desc, v_desc, q_desc, h_desc, lse_desc, cen_desc, InvScale, Cos, Sin, Out,
    OutMap, OUT_LAYER, OUT_TOKEN, ValueOut, VALUE_LAYER, VALUE_TOKEN, ROWS: gl.constexpr,
    Lexical, Dots,
    SelTile, SelInvP, SelCount,
    T: gl.constexpr, Window: gl.constexpr, Sigma: gl.constexpr, BT: gl.constexpr, BS: gl.constexpr,
    OUT_H: gl.constexpr, num_warps: gl.constexpr,
    TokenIds=None,
):
    """Single-launch uniform 4-head/CTA grouped B7 Key+Value Madow scan with 2-stage HT quadratic tail!
    Only 5 live accumulators (80 regs/thread) + 10 WGMMAs/tile in main loop (no g2sm/q2/r2), and complete
    second-order moments evaluated on the uniformly sampled final tile scaled by n_tiles."""
    cta_g = gl.program_id(0)
    k_tile = gl.program_id(1)
    row_slot = cta_g // 2
    gp = cta_g % 2
    h0 = gp * 4
    head0 = row_slot * OUT_H + h0
    t0 = k_tile * BT
    base0 = head0 * T
    base1 = base0 + T
    base2 = base0 + 2 * T
    base3 = base0 + 3 * T
    NT: gl.constexpr = T // BS
    cta = cta_g * NT + k_tile
    sel_base = cta.to(gl.int64) * NT
    n_tiles = gl.load(SelCount + cta)
    layer_row = gl.load(OutMap + row_slot)

    ksm = gl.allocate_shared_memory(gl.bfloat16, [BT, 64], k_desc.layout)
    vsm0 = gl.allocate_shared_memory(gl.bfloat16, [BT, 64], v_desc.layout)
    vsm1 = gl.allocate_shared_memory(gl.bfloat16, [BT, 64], v_desc.layout)
    vsm2 = gl.allocate_shared_memory(gl.bfloat16, [BT, 64], v_desc.layout)
    vsm3 = gl.allocate_shared_memory(gl.bfloat16, [BT, 64], v_desc.layout)
    qsm = gl.allocate_shared_memory(gl.bfloat16, [2, BS, 64], q_desc.layout)
    g2sm = gl.allocate_shared_memory(gl.bfloat16, [BS, 64], q_desc.layout)
    hsm0 = gl.allocate_shared_memory(gl.bfloat16, [BS, 64], h_desc.layout)
    hsm1 = gl.allocate_shared_memory(gl.bfloat16, [BS, 64], h_desc.layout)
    hsm2 = gl.allocate_shared_memory(gl.bfloat16, [BS, 64], h_desc.layout)
    hsm3 = gl.allocate_shared_memory(gl.bfloat16, [BS, 64], h_desc.layout)
    lsesm = gl.allocate_shared_memory(gl.float32, [2, 1, BS], lse_desc.layout)
    censm = gl.allocate_shared_memory(gl.float32, [4, 1, BS], cen_desc.layout)
    kbar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    qbar = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    hbar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    mbarrier.init(kbar, count=1)
    mbarrier.init(qbar.index(0), count=1)
    mbarrier.init(qbar.index(1), count=1)
    mbarrier.init(hbar, count=1)

    mbarrier.expect(kbar, 5 * BT * 64 * 2)
    tma.async_copy_global_to_shared(k_desc, [base0 + t0, 0], kbar, ksm)
    tma.async_copy_global_to_shared(v_desc, [base0 + t0, 0], kbar, vsm0)
    tma.async_copy_global_to_shared(v_desc, [base1 + t0, 0], kbar, vsm1)
    tma.async_copy_global_to_shared(v_desc, [base2 + t0, 0], kbar, vsm2)
    tma.async_copy_global_to_shared(v_desc, [base3 + t0, 0], kbar, vsm3)

    pos0 = gl.load(SelTile + sel_base)
    _issue_q_g4(q_desc, lse_desc, qbar, qsm, lsesm, 0, base0 + pos0 * BS, True, BS)
    _issue_h_g4(h_desc, cen_desc, hbar, hsm0, hsm1, hsm2, hsm3, censm,
                base0 + pos0 * BS, base1 + pos0 * BS, base2 + pos0 * BS, base3 + pos0 * BS, True, BS)

    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 2], instr_shape=[16, 32, 16])
    mma_f: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 2], instr_shape=[16, 32, 16])
    a_f: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mma_f, k_width=2)
    vec_lay: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [8, 1], [1, 0])
    col_s: gl.constexpr = gl.SliceLayout(0, mma_s)

    target = t0 + gl.arange(0, BT, gl.SliceLayout(1, mma_s))
    cols = gl.arange(0, BS, col_s)
    p2 = gl.zeros([BT, 64], gl.float32, mma_f)
    raw0 = gl.zeros([BT, 64], gl.float32, mma_f)
    raw1 = gl.zeros([BT, 64], gl.float32, mma_f)
    raw2 = gl.zeros([BT, 64], gl.float32, mma_f)
    raw3 = gl.zeros([BT, 64], gl.float32, mma_f)
    zero_s = gl.zeros([BT, BS], gl.float32, mma_s)
    lse_view = lsesm._reinterpret(gl.float32, [2, BS], gl.SwizzledSharedLayout(1, 1, 1, [0]))
    cen_view = censm._reinterpret(gl.float32, [4, BS], gl.SwizzledSharedLayout(1, 1, 1, [0]))

    mbarrier.wait(kbar, 0)
    tile_cur = pos0
    for n in range(0, n_tiles - 1):
        slot = n & 1
        nslot = slot ^ 1
        q_phase = (n >> 1) & 1
        h_phase = n & 1
        upcoming = gl.load(SelTile + sel_base + n + 1)
        inv_p = gl.load(SelInvP + sel_base + n)

        _issue_q_g4(q_desc, lse_desc, qbar, qsm, lsesm, nslot, base0 + upcoming * BS, True, BS)
        mbarrier.wait(qbar.index(slot), q_phase)
        q_cur = qsm.index(slot)
        logit = warpgroup_mma(ksm, q_cur.permute((1, 0)), zero_s, use_acc=False, is_async=True)
        lse = lse_view.index(slot).load(col_s) * LOG2E

        mbarrier.wait(hbar, h_phase)
        score = warpgroup_mma(vsm0, hsm0.permute((1, 0)), zero_s, use_acc=False, is_async=True)
        score = warpgroup_mma(vsm1, hsm1.permute((1, 0)), score, use_acc=True, is_async=True)
        score = warpgroup_mma(vsm2, hsm2.permute((1, 0)), score, use_acc=True, is_async=True)
        score = warpgroup_mma(vsm3, hsm3.permute((1, 0)), score, use_acc=True, is_async=True)
        cen_sum = (cen_view.index(0).load(col_s) + cen_view.index(1).load(col_s)
                   + cen_view.index(2).load(col_s) + cen_view.index(3).load(col_s))

        logit = warpgroup_mma_wait(4, deps=[logit])
        weights = gl.exp2(logit * (0.125 * LOG2E) - lse[None, :])
        edge = (tile_cur * BS < t0 + BT - 1) | (tile_cur * BS + BS - 1 - t0 > Window)
        if edge:
            lag = (tile_cur * BS + cols)[None, :] - target[:, None]
            weights = gl.where((lag >= 0) & (lag <= Window), weights, 0.0)
        weighted = weights * inv_p
        prob = gl.convert_layout(_bf16(weighted), a_f)
        score = warpgroup_mma_wait(0, deps=[score])
        w1d = gl.convert_layout(_bf16(weighted * (0.25 * (score - cen_sum[None, :]))), a_f)

        raw0 = warpgroup_mma(prob, hsm0, raw0, is_async=True)
        raw1 = warpgroup_mma(prob, hsm1, raw1, is_async=True)
        raw2 = warpgroup_mma(prob, hsm2, raw2, is_async=True)
        raw3 = warpgroup_mma(prob, hsm3, raw3, is_async=True)
        p2 = warpgroup_mma(w1d, q_cur, p2, is_async=True)

        raw0, raw1, raw2, raw3, prob = warpgroup_mma_wait(1, deps=[raw0, raw1, raw2, raw3, prob])
        gl.thread_barrier()
        _issue_h_g4(h_desc, cen_desc, hbar, hsm0, hsm1, hsm2, hsm3, censm,
                    base0 + upcoming * BS, base1 + upcoming * BS, base2 + upcoming * BS, base3 + upcoming * BS,
                    True, BS)
        p2, w1d = warpgroup_mma_wait(0, deps=[p2, w1d])
        gl.thread_barrier()
        tile_cur = upcoming

    # Final uniformly-sampled tile: complete order-1 + order-2 curvature moments (scaled by n_tiles).
    n = n_tiles - 1
    slot = n & 1
    q_phase = (n >> 1) & 1
    h_phase = n & 1
    inv_p = gl.load(SelInvP + sel_base + n)
    mbarrier.wait(qbar.index(slot), q_phase)
    q_cur = qsm.index(slot)
    logit = warpgroup_mma(ksm, q_cur.permute((1, 0)), zero_s, use_acc=False, is_async=True)
    lse = lse_view.index(slot).load(col_s) * LOG2E
    lin = q_cur.load(vec_lay).to(gl.float32)
    g2sm.store(_bf16(lin * lin))
    fence_async_shared()

    mbarrier.wait(hbar, h_phase)
    score = warpgroup_mma(vsm0, hsm0.permute((1, 0)), zero_s, use_acc=False, is_async=True)
    score = warpgroup_mma(vsm1, hsm1.permute((1, 0)), score, use_acc=True, is_async=True)
    score = warpgroup_mma(vsm2, hsm2.permute((1, 0)), score, use_acc=True, is_async=True)
    score = warpgroup_mma(vsm3, hsm3.permute((1, 0)), score, use_acc=True, is_async=True)
    cen_sum = (cen_view.index(0).load(col_s) + cen_view.index(1).load(col_s)
               + cen_view.index(2).load(col_s) + cen_view.index(3).load(col_s))

    logit = warpgroup_mma_wait(4, deps=[logit])
    scaled = logit * (0.125 * LOG2E)
    weights = gl.exp2(scaled - lse[None, :])
    score = warpgroup_mma_wait(0, deps=[score])
    c = 0.25 * (score - cen_sum[None, :])
    edge = (tile_cur * BS < t0 + BT - 1) | (tile_cur * BS + BS - 1 - t0 > Window)
    if edge:
        lag = (tile_cur * BS + cols)[None, :] - target[:, None]
        valid = (lag >= 0) & (lag <= Window)
        weights = gl.where(valid, weights, 0.0)
        c = gl.where(valid, c, 0.0)
    weighted = weights * inv_p
    w1 = weighted * c
    w2 = (0.5 - weights) * w1
    w2l = w2 * scaled
    prob = gl.convert_layout(_bf16(weighted), a_f)
    w1d = gl.convert_layout(_bf16(w1), a_f)
    w2d = gl.convert_layout(_bf16(w2), a_f)
    w2ld = gl.convert_layout(_bf16(w2l), a_f)
    gl.thread_barrier()

    raw0 = warpgroup_mma(prob, hsm0, raw0, is_async=True)
    raw1 = warpgroup_mma(prob, hsm1, raw1, is_async=True)
    raw2 = warpgroup_mma(prob, hsm2, raw2, is_async=True)
    raw3 = warpgroup_mma(prob, hsm3, raw3, is_async=True)
    p2 = warpgroup_mma(w1d, q_cur, p2, is_async=True)
    q2 = warpgroup_mma(w2d, g2sm, zero_s, use_acc=False, is_async=True)
    r2 = warpgroup_mma(w2ld, q_cur, zero_s, use_acc=False, is_async=True)
    raw0, raw1, raw2, raw3, p2, q2, r2, prob, w1d, w2d, w2ld = warpgroup_mma_wait(
        0, deps=[raw0, raw1, raw2, raw3, p2, q2, r2, prob, w1d, w2d, w2ld])

    mbarrier.invalidate(kbar)
    mbarrier.invalidate(qbar.index(0))
    mbarrier.invalidate(qbar.index(1))
    mbarrier.invalidate(hbar)

    ht_n = n_tiles.to(gl.float32)
    q2 = q2 * ht_n
    r2 = r2 * ht_n

    value_rows = t0 + gl.arange(0, BT, gl.SliceLayout(1, mma_f))
    value_cols = gl.arange(0, 64, gl.SliceLayout(0, mma_f))
    v_rows = t0 + gl.arange(0, BT, gl.SliceLayout(1, vec_lay))
    v_cols = gl.arange(0, 64, gl.SliceLayout(0, vec_lay))
    val_base = layer_row.to(gl.int64) * VALUE_LAYER + v_rows[:, None].to(gl.int64) * VALUE_TOKEN + v_cols[None, :]

    _emit_gate_dot(raw0, Lexical, Dots, layer_row, h0, value_rows, value_cols, T, ROWS, TokenIds)
    _emit_gate_dot(raw1, Lexical, Dots, layer_row, h0 + 1, value_rows, value_cols, T, ROWS, TokenIds)
    _emit_gate_dot(raw2, Lexical, Dots, layer_row, h0 + 2, value_rows, value_cols, T, ROWS, TokenIds)
    _emit_gate_dot(raw3, Lexical, Dots, layer_row, h0 + 3, value_rows, value_cols, T, ROWS, TokenIds)

    gl.thread_barrier()
    vsm0.store(_bf16(raw0))
    vsm1.store(_bf16(raw1))
    vsm2.store(_bf16(raw2))
    vsm3.store(_bf16(raw3))
    gl.thread_barrier()
    gl.store(ValueOut + val_base + h0 * 64, vsm0.load(vec_lay))
    gl.store(ValueOut + val_base + (h0 + 1) * 64, vsm1.load(vec_lay))
    gl.store(ValueOut + val_base + (h0 + 2) * 64, vsm2.load(vec_lay))
    gl.store(ValueOut + val_base + (h0 + 3) * 64, vsm3.load(vec_lay))

    eps: gl.constexpr = 1.1920928955078125e-7
    logit_scale: gl.constexpr = 0.125 * INV_LOG2E
    inv_scale_m = gl.load(InvScale + base0 + value_rows)[:, None]
    clean_m = ksm.load(mma_f).to(gl.float32)
    a_m, b_m, inv_step_m = _normalized_move(clean_m, inv_scale_m, Sigma, eps)
    first_m = p2 * 0.125
    square_m = q2 * (1.0 / 64.0)
    mixed_m = r2 * logit_scale
    moved_m = _axis_moment(a_m, b_m, first_m, square_m, 2.0 * mixed_m,
                           gl.sum(clean_m * first_m, 1), gl.sum(clean_m * mixed_m, 1)) * inv_step_m
    out_l: gl.constexpr = gl.BlockedLayout([1, 1], [4, 8], [8, 1], [1, 0])
    rows = t0 + gl.arange(0, BT, gl.SliceLayout(1, out_l))
    d = gl.arange(0, 64, gl.SliceLayout(0, out_l))
    cs, sn = _rotary_coefficients(rows[:, None] * 32, Cos, Sin, d)
    credit = _raw_response(gl.convert_layout(moved_m, out_l), cs, sn)
    gl.thread_barrier()
    vsm0.store(_bf16(credit))
    gl.thread_barrier()
    gl.store(Out + layer_row.to(gl.int64) * OUT_LAYER + v_rows[:, None].to(gl.int64) * OUT_TOKEN + gp * 64 + v_cols[None, :], vsm0.load(vec_lay))


def build_madow_schedule_cut_b7_g4(
    block_mass7, receiver_seeds, layers, batch_rows, t, window,
    madow_tau=0.06, madow_pmin=0.0625, hub_sq=None, near_tiles=1,
):
    nt = t // 64
    eff_win = min(window, t)
    dev = block_mass7.device
    n_cta_g = batch_rows * 2
    sel_tile = torch.empty((n_cta_g * nt, nt), device=dev, dtype=torch.int32)
    sel_invp = torch.empty((n_cta_g * nt, nt), device=dev, dtype=torch.float32)
    sel_cnt = torch.empty((n_cta_g * nt,), device=dev, dtype=torch.int32)
    if hub_sq is not None:
        hub_rms = torch.empty((n_cta_g, nt), device=dev, dtype=torch.float32)
        hub_sum = torch.empty((n_cta_g,), device=dev, dtype=torch.float32)
        _hub_tile_rms_g4_k[(n_cta_g,)](hub_sq, hub_rms, hub_sum, NT=nt, num_warps=4)
    else:
        hub_rms = None
        hub_sum = None
    _madow_schedule_b7_g4_k[(n_cta_g, nt)](
        block_mass7, hub_rms, hub_sum, receiver_seeds, layers,
        sel_tile, sel_invp, sel_cnt,
        NT=nt, WIN_TILES=eff_win // 64, ROWS=batch_rows, NEAR_TILES=near_tiles,
        INV_TAU_7=1.0 / madow_tau, PMIN_7=madow_pmin, HAS_HUB=(hub_sq is not None), num_warps=1)
    return sel_tile, sel_invp, sel_cnt


def key_values_b7_g4_into(
    q, k, key_inv_scale, lse, values, hub, center, cos, sin, window, sigma, heads, key_out, layers, packed,
    batch_rows, gate_args, schedule,
):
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
    sel_tile, sel_invp, sel_cnt = schedule
    nt = t // bt
    eff_win = min(window, t)
    _key_gluon_madow_g4_k[(batch_rows * 2, nt)](
        k_desc, v_desc, q_desc, h_desc, lse_desc, cen_desc,
        key_inv_scale.contiguous(), cos.contiguous(), sin.contiguous(), key_out, layers,
        key_out.stride(0), key_out.stride(1), packed, packed.stride(0), packed.stride(1), batch_rows,
        gate_sources, dots, sel_tile, sel_invp, sel_cnt,
        T=t, Window=eff_win, Sigma=sigma, BT=bt, BS=bs,
        OUT_H=heads, num_warps=8, TokenIds=token_ids, enable_fp_fusion=True)
