"""The Cut's key credit scan as a Gluon (Hopper) kernel: each raw key coordinate's degree-2 moment response, with the
raw value credits and the value gates' dots from the same scan."""
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import (
    fence_async_shared, mbarrier, tma, warpgroup_mma, warpgroup_mma_wait)
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor
import gate_head_dot
from visit_chain import _bf16

LOG2E = gl.constexpr(1.4426950408889634)


@gluon.jit
def _issue(q_desc, h_desc, lse_desc, cen_desc, bar, qsm, hsm, lsesm, censm, slot, row, hub_row, hub_col, pred,
           BS: gl.constexpr):
    """If pred, requests the receiver tile at row (its BS queries, log-sum-exps and centers, and its hubs, at
    [hub_row, hub_col]) into ring slot."""
    mbarrier.expect(bar.index(slot), 2 * BS * 64 * 2 + 2 * BS * 4, pred=pred)
    tma.async_copy_global_to_shared(q_desc, [row, 0], bar.index(slot), qsm.index(slot), pred=pred)
    tma.async_copy_global_to_shared(h_desc, [hub_row, hub_col], bar.index(slot), hsm.index(slot), pred=pred)
    tma.async_copy_global_to_shared(lse_desc, [row // BS, 0], bar.index(slot), lsesm.index(slot), pred=pred)
    tma.async_copy_global_to_shared(cen_desc, [row // BS, 0], bar.index(slot), censm.index(slot), pred=pred)


@gluon.jit
def _tile_products(bar, ksm, vsm, qsm, hsm, lse_view, cen_view, zero_s, slot, phase, mma_s: gl.constexpr):
    """Waits for ring slot's tile; returns, in flight, the keys' logits against its queries and scores against its
    hubs, with its log-sum-exps (times log2 e) and centers."""
    mbarrier.wait(bar.index(slot), phase)
    logit = warpgroup_mma(ksm, qsm.index(slot).permute((1, 0)), zero_s, use_acc=False, is_async=True)
    score = warpgroup_mma(vsm, hsm.index(slot).permute((1, 0)), zero_s, use_acc=False, is_async=True)
    lse = lse_view.index(slot).load(gl.SliceLayout(0, mma_s)) * LOG2E
    center = cen_view.index(slot).load(gl.SliceLayout(0, mma_s))
    return logit, score, lse, center


@gluon.jit
def _tile_squares(qsm, g2sm, xysm, slot, gs, BS: gl.constexpr, pair_layout: gl.constexpr):
    """Ring slot's queries over 8, squared, and each RoPE pair's product, in bf16, into slot gs of q2's and qxy's
    operands."""
    lin = qsm.index(slot).load(pair_layout).to(gl.float32) * 0.125
    x, y = gl.split(gl.permute(gl.reshape(lin, [BS, 2, 32]), (0, 2, 1)))
    g2sm.index(gs).store(_bf16(lin * lin))
    xysm.index(gs).store(_bf16(x * y))


@gluon.jit
def _tile_sums(a, logit, score, center, target, cols, t0, it, Window, qsm, hsm, g2sm, xysm, slot, gs,
               p2, raw64, q2, qxy, r2, BT: gl.constexpr, BS: gl.constexpr, a_f: gl.constexpr, a_x: gl.constexpr):
    """Issues receiver tile `it`'s terms of the keys' sums from its attention probabilities a, logits and scores, with
    lags outside 0 to Window masked. Returns the sums in flight with the bf16 weights: the caller's wait takes both."""
    c = score - center[None, :]
    edge = (it * BS < t0 + BT - 1) | (it * BS + BS - 1 - t0 > Window)
    if edge:
        lag = (it * BS + cols)[None, :] - target[:, None]
        valid = (lag >= 0) & (lag <= Window)
        a = gl.where(valid, a, 0.0)
        c = gl.where(valid, c, 0.0)
    w1 = a * c
    w2 = (0.5 - a) * w1
    w2l = w2 * logit
    w1d = gl.convert_layout(_bf16(w1), a_f)
    probability = gl.convert_layout(_bf16(a), a_f)
    w2b = _bf16(w2)
    w2d = gl.convert_layout(w2b, a_f)
    w2x = gl.convert_layout(w2b, a_x)
    w2ld = gl.convert_layout(_bf16(w2l), a_f)
    p2 = warpgroup_mma(w1d, qsm.index(slot), p2, is_async=True)
    raw64 = warpgroup_mma(probability, hsm.index(slot), raw64, is_async=True)
    q2 = warpgroup_mma(w2d, g2sm.index(gs), q2, is_async=True)
    qxy = warpgroup_mma(w2x, xysm.index(gs), qxy, is_async=True)
    r2 = warpgroup_mma(w2ld, qsm.index(slot), r2, is_async=True)
    return p2, raw64, q2, qxy, r2, w1d, probability, w2d, w2x, w2ld


@gluon.jit
def _half_response(px, py, qx, qy, qxy, rx, ry, s1, s2, Raw, step, inv_sq_eps, rsqrt_sq, cs, sn,
                       base, target, half: gl.constexpr, layout: gl.constexpr):
    """The key response of raw (pre-RoPE) coordinates half * 32 + j (pair j): a finite step of the raw key through RoPE
    and the key norm. The step moves both rotated coordinates of the pair (bu and bw), so the degree-2 model carries
    their mixed term (qxy)."""
    j = gl.arange(0, 32, gl.SliceLayout(0, layout))
    raw_j = gl.load(Raw + base + target[:, None] * 64 + (half * 32 + j)[None, :]).to(gl.float32)
    ratio = (2.0 * step * raw_j + step * step) * (1.0 / 64.0) * inv_sq_eps
    root = gl.sqrt(1.0 + ratio)
    ca = -ratio / (root * (1.0 + root))  # = 1 / root - 1, without cancellation
    cb = step * rsqrt_sq * (1.0 + ca)
    if half == 0:
        bu, bw = cb * cs, -cb * sn
    else:
        bu, bw = cb * sn, cb * cs
    response = (px * bu + py * bw + qx * bu * bu + qy * bw * bw + 2.0 * qxy * bu * bw
                + 2.0 * ca * (rx * bu + ry * bw) + s1[:, None] * ca + s2[:, None] * ca * ca)
    return response / step


@gluon.jit
def _key_gluon_kernel(k_desc, v_desc, q_desc, h_desc, lse_desc, cen_desc, Raw, Cos, Sin, Out,
    OutMap, OUT_LAYER, OUT_TOKEN, ValueOut, VALUE_LAYER, VALUE_TOKEN, ROWS: gl.constexpr,
    Lexical, Dots,
    T: gl.constexpr, Window: gl.constexpr, Sigma: gl.constexpr, BT: gl.constexpr, BS: gl.constexpr,
    STAGES: gl.constexpr, OUT_H: gl.constexpr, num_warps: gl.constexpr):
    """One program per head and BT key tokens. It scans the BS-token receiver tiles within the window, issuing the next
    tile's two products while it forms the current tile's weights."""
    head = gl.program_id(0)
    t0 = gl.program_id(1) * BT
    base = head * T
    ksm = gl.allocate_shared_memory(gl.bfloat16, [BT, 64], k_desc.layout)
    vsm = gl.allocate_shared_memory(gl.bfloat16, [BT, 64], k_desc.layout)
    qsm = gl.allocate_shared_memory(gl.bfloat16, [STAGES, BS, 64], q_desc.layout)
    hsm = gl.allocate_shared_memory(gl.bfloat16, [STAGES, BS, 64], h_desc.layout)
    g2sm = gl.allocate_shared_memory(gl.bfloat16, [2, BS, 64], q_desc.layout)
    xysm = gl.allocate_shared_memory(gl.bfloat16, [2, BS, 32],
        gl.NVMMASharedLayout.get_default_for([BS, 32], gl.bfloat16))
    pair_layout: gl.constexpr = gl.BlockedLayout([1, 2], [4, 8], [num_warps, 1], [1, 0])
    lsesm = gl.allocate_shared_memory(gl.float32, [STAGES, 1, BS], lse_desc.layout)
    censm = gl.allocate_shared_memory(gl.float32, [STAGES, 1, BS], cen_desc.layout)
    kbar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    bar = gl.allocate_shared_memory(gl.int64, [STAGES, 1], mbarrier.MBarrierLayout())
    mbarrier.init(kbar, count=1)
    for i in gl.static_range(STAGES):
        mbarrier.init(bar.index(i), count=1)
    layer_row = gl.load(OutMap + head // OUT_H)
    first = t0 // BS
    last = gl.minimum((t0 + BT - 1 + Window) // BS + 1, T // BS)
    mbarrier.expect(kbar, 2 * BT * 64 * 2)
    tma.async_copy_global_to_shared(k_desc, [base + t0, 0], kbar, ksm)
    tma.async_copy_global_to_shared(v_desc, [base + t0, 0], kbar, vsm)
    for i in gl.static_range(STAGES - 1):
        _issue(q_desc, h_desc, lse_desc, cen_desc, bar, qsm, hsm, lsesm, censm, i,
               base + (first + i) * BS, base + (first + i) * BS, 0, first + i < last, BS)

    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[num_warps, 1],
      instr_shape=[16, BS, 16])
    mma_f: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[num_warps, 1],
      instr_shape=[16, 64, 16])
    mma_x: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[num_warps, 1],
      instr_shape=[16, 32, 16])
    a_f: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mma_f, k_width=2)
    a_x: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mma_x, k_width=2)
    target = t0 + gl.arange(0, BT, gl.SliceLayout(1, mma_s))
    cols = gl.arange(0, BS, gl.SliceLayout(0, mma_s))
    p2 = gl.zeros([BT, 64], gl.float32, mma_f)
    q2 = gl.zeros([BT, 64], gl.float32, mma_f)
    r2 = gl.zeros([BT, 64], gl.float32, mma_f)
    qxy = gl.zeros([BT, 32], gl.float32, mma_x)
    raw64 = gl.zeros([BT, 64], gl.float32, mma_f)
    zero_s = gl.zeros([BT, BS], gl.float32, mma_s)
    lse_view = lsesm._reinterpret(gl.float32, [STAGES, BS], gl.SwizzledSharedLayout(1, 1, 1, [0]))
    cen_view = censm._reinterpret(gl.float32, [STAGES, BS], gl.SwizzledSharedLayout(1, 1, 1, [0]))
    mbarrier.wait(kbar, 0)

    logit, score, lse, center = _tile_products(bar, ksm, vsm, qsm, hsm, lse_view, cen_view, zero_s, 0, 0, mma_s)
    _tile_squares(qsm, g2sm, xysm, 0, 0, BS, pair_layout)
    fence_async_shared()
    logit, score = warpgroup_mma_wait(0, deps=[logit, score])
    gl.thread_barrier()
    n = 0
    for it in range(first, last - 1):
        slot = n % STAGES
        nxt = (n + 1) % STAGES
        upcoming = it + STAGES - 1
        _issue(q_desc, h_desc, lse_desc, cen_desc, bar, qsm, hsm, lsesm, censm,
               (n + STAGES - 1) % STAGES, base + upcoming * BS, base + upcoming * BS, 0, upcoming < last, BS)
        logit_n, score_n, lse_n, center_n = _tile_products(
            bar, ksm, vsm, qsm, hsm, lse_view, cen_view, zero_s, nxt, ((n + 1) // STAGES) & 1, mma_s)
        logit = logit * 0.125
        p2, raw64, q2, qxy, r2, w1d, probability, w2d, w2x, w2ld = _tile_sums(
            gl.exp2(gl.fma(logit, LOG2E, -lse[None, :])), logit, score, center, target, cols, t0, it, Window,
            qsm, hsm, g2sm, xysm, slot, n & 1, p2, raw64, q2, qxy, r2, BT, BS, a_f, a_x)
        _tile_squares(qsm, g2sm, xysm, nxt, (n + 1) & 1, BS, pair_layout)
        fence_async_shared()
        logit, score, p2, raw64, q2, qxy, r2, w1d, probability, w2d, w2x, w2ld = warpgroup_mma_wait(
            0, deps=[logit_n, score_n, p2, raw64, q2, qxy, r2, w1d, probability, w2d, w2x, w2ld])
        gl.thread_barrier()
        lse = lse_n
        center = center_n
        n += 1
    logit = logit * 0.125
    p2, raw64, q2, qxy, r2, w1d, probability, w2d, w2x, w2ld = _tile_sums(
        gl.exp2(gl.fma(logit, LOG2E, -lse[None, :])), logit, score, center, target, cols, t0, last - 1, Window,
        qsm, hsm, g2sm, xysm, n % STAGES, n & 1, p2, raw64, q2, qxy, r2, BT, BS, a_f, a_x)
    p2, raw64, q2, qxy, r2, w1d, probability, w2d, w2x, w2ld = warpgroup_mma_wait(
        0, deps=[p2, raw64, q2, qxy, r2, w1d, probability, w2d, w2x, w2ld])

    mbarrier.invalidate(kbar)
    for i in gl.static_range(STAGES):
        mbarrier.invalidate(bar.index(i))
    value_rows = t0 + gl.arange(0, BT, gl.SliceLayout(1, mma_f))
    value_cols = gl.arange(0, 64, gl.SliceLayout(0, mma_f))
    local = value_rows[:, None].to(gl.int64) * VALUE_TOKEN + value_cols[None, :] + (head % OUT_H) * 64
    gate_head_dot.emit(raw64, Lexical, Dots, layer_row, head % OUT_H,
                       value_rows, value_cols, T, ROWS)
    gl.store(ValueOut + layer_row.to(gl.int64) * VALUE_LAYER + local, raw64.to(gl.bfloat16))
    out_l: gl.constexpr = gl.BlockedLayout([1, 1], [4, 8], [num_warps, 1], [1, 0])
    p = gl.convert_layout(p2, pair_layout)
    q = gl.convert_layout(q2, pair_layout)
    r = gl.convert_layout(r2, pair_layout)
    px, py = gl.split(gl.permute(gl.reshape(p * 0.125, [BT, 2, 32]), (0, 2, 1)))
    qx, qy = gl.split(gl.permute(gl.reshape(q, [BT, 2, 32]), (0, 2, 1)))
    rx, ry = gl.split(gl.permute(gl.reshape(r * 0.125, [BT, 2, 32]), (0, 2, 1)))
    px = gl.convert_layout(px, out_l)
    py = gl.convert_layout(py, out_l)
    qx = gl.convert_layout(qx, out_l)
    qy = gl.convert_layout(qy, out_l)
    rx = gl.convert_layout(rx, out_l)
    ry = gl.convert_layout(ry, out_l)
    qxy = gl.convert_layout(qxy, out_l)
    kx, ky = gl.split(gl.permute(gl.reshape(ksm.load(pair_layout).to(gl.float32), [BT, 2, 32]), (0, 2, 1)))
    kx = gl.convert_layout(kx, out_l)
    ky = gl.convert_layout(ky, out_l)
    s1 = gl.sum(kx * px + ky * py, 1)
    s2 = gl.sum(kx * rx + ky * ry, 1)
    rows = t0 + gl.arange(0, BT, gl.SliceLayout(1, out_l))
    start = layer_row.to(gl.int64) * OUT_LAYER + (head % OUT_H) * 64
    j = gl.arange(0, 32, gl.SliceLayout(0, out_l))
    dims = gl.arange(0, 64, gl.SliceLayout(0, out_l))
    raw = gl.load(Raw + base * 64 + rows[:, None] * 64 + dims[None, :]).to(gl.float32)
    sq = gl.convert_layout(gl.sum(raw * raw, 1), gl.SliceLayout(1, out_l))[:, None] * (1.0 / 64.0)
    step = Sigma * gl.maximum(gl.sqrt(sq), 1e-06)
    inv_sq_eps = 1.0 / (sq + 1.1920928955078125e-7)
    rsqrt_sq = gl.rsqrt(sq + 1.1920928955078125e-7)
    cs = gl.load(Cos + rows[:, None] * 32 + j[None, :])
    sn = gl.load(Sin + rows[:, None] * 32 + j[None, :])
    for half in gl.static_range(2):
        resp = _half_response(px, py, qx, qy, qxy, rx, ry, s1, s2, Raw, step, inv_sq_eps, rsqrt_sq,
                                  cs, sn, base * 64, rows, half, out_l)
        gl.store(Out + start + rows[:, None].to(gl.int64) * OUT_TOKEN + (half * 32 + j)[None, :], resp)


def key_values_into(q, k, k_raw, lse, values, hub, center, cos, sin, window, sigma, heads, key_out, layers, packed,
                    batch_rows, gate_args):
    """One bf16 attention scan for the key moments, written into key_out, the raw value credits, into packed, and the
    value gates' dots (gate_args): the (rows, T, 64) operands are heads of rows // heads layers, and both outputs are by
    token, (layers, T, heads * 64), each layer at its index in layers (int32)."""
    h, t, _ = k_raw.shape
    bt, bs = 64, 32
    f32k = gl.NVMMASharedLayout.get_default_for([bt, 64], gl.bfloat16)
    f_q = gl.NVMMASharedLayout.get_default_for([bs, 64], gl.bfloat16)
    k_desc = TensorDescriptor.from_tensor(k.contiguous().view(h * t, 64), [bt, 64], f32k)
    v_desc = TensorDescriptor.from_tensor(values.contiguous().view(h * t, 64), [bt, 64], f32k)
    q_desc = TensorDescriptor.from_tensor(q.contiguous().view(h * t, 64), [bs, 64], f_q)
    h_desc = TensorDescriptor.from_tensor(hub.contiguous().view(h * t, 64), [bs, 64], f_q)
    rows32 = gl.NVMMASharedLayout(swizzle_byte_width=0, element_bitwidth=32, rank=2)
    lse_desc = TensorDescriptor.from_tensor(lse.contiguous().view(h * t // bs, bs), [1, bs], rows32)
    cen_desc = TensorDescriptor.from_tensor(center.contiguous().view(h * t // bs, bs), [1, bs], rows32)
    gate_sources, dots = gate_args
    _key_gluon_kernel[(h, t // bt)](k_desc, v_desc, q_desc, h_desc, lse_desc, cen_desc,
      k_raw.contiguous(), cos.contiguous(), sin.contiguous(), key_out, layers,
      key_out.stride(0), key_out.stride(1), packed, packed.stride(0), packed.stride(1), batch_rows,
      gate_sources, dots, T=t, Window=min(window, t), Sigma=sigma, BT=bt, BS=bs,
      STAGES=3, OUT_H=heads, num_warps=bt // 16)
