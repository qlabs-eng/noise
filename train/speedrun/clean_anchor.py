"""The two phases' readout from one read of the forward's logits: each token's clean loss, the lm_head credit, the readout
credit (the top root) and the head moments the root replays read. Cut draws Walsh column signs and classes for each row.
Identity shares both across this rank's tokens. A Walsh direction's Identity move sign is negative
when the four adjacent bit-pair products of its index have odd parity, and positive otherwise.

Each lm_head credit measures the loss after moving that raw logit alone through the softcap.
The move is +0.15 or -0.15, balanced across adjacent token pairs, with optional class-indexed Walsh phase. The credit is 64 times the loss change divided by the signed
step, stored in bf16. The readout approximates a forward evaluation. For each of 512 signed
Walsh directions, it measures the loss change when the lm_head's input steps one-sidedly along it (0.005 of the input's RMS
per coordinate) through the norm, by a second-order expansion of the log-partition in the logit changes, over the step.
Its first-order sum (mu) and norm-scale sums (b1, b2) run over all 4,096 classes, while the residual second-order
curvature uses the exact trace/target-class moment summary (mean_diag, resvar). The target logit's change goes
through the softcap directly."""
import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl



@triton.jit
def _tanh_exp2(x):
    k: tl.constexpr = 2.0 * 1.4426950408889634 / 15.0
    e = tl.exp2(-tl.abs(x) * k)
    return tl.where(x >= 0.0, 1.0, -1.0) * ((1.0 - e) / (1.0 + e))


@triton.jit
def _rcp_approx(x):
    return tl.inline_asm_elementwise(
        "rcp.approx.ftz.f32 $0, $1;", constraints="=f,f",
        args=[x], dtype=tl.float32, is_pure=True, pack=1)


@triton.jit
def _tanh_fast(x, USE_APPROX: tl.constexpr):
    return tl.inline_asm_elementwise(
        "tanh.approx.f32 $0, $1;", constraints="=f,f",
        args=[x * (1.0 / 15.0)], dtype=tl.float32, is_pure=True, pack=1)


@gluon.jit
def _gl_tanh_approx(x):
    return gl.inline_asm_elementwise(
        "tanh.approx.f32 $0, $1;", "=f,f", [x * (1.0 / 15.0)],
        dtype=gl.float32, is_pure=True, pack=1)


@gluon.jit
def _gl_tanh_exp2(x):
    k: gl.constexpr = 2.0 * 1.4426950408889634 / 15.0
    e = gl.exp2(-gl.abs(x) * k)
    return gl.where(x >= 0.0, 1.0, -1.0) * ((1.0 - e) / (1.0 + e))


@gluon.jit
def _warp_fwht512(v, col, BR: gl.constexpr, row_lay: gl.constexpr):
    """Zero-SMEM, 1-warp-per-row 512-point FWHT for layout BlockedLayout([1, 16], [1, 32], [BR, 1], [1, 0])."""
    u = gl.reshape(v, [BR, 32, 16])
    for _ in gl.static_range(4):
        a, b = gl.split(gl.reshape(u, [BR, 32, 8, 2]))
        u = gl.reshape(gl.permute(gl.join(a + b, a - b), (0, 1, 3, 2)), [BR, 32, 16])
    v = gl.convert_layout(gl.reshape(u, [BR, 512]), row_lay)
    p = gl.inline_asm_elementwise("shfl.sync.bfly.b32 $0, $1, 1, 0x1f, 0xffffffff;", "=f,f", [v], dtype=gl.float32, is_pure=True, pack=1)
    v = gl.where((((col >> 4) & 1) != 0)[None, :], p - v, v + p)
    p = gl.inline_asm_elementwise("shfl.sync.bfly.b32 $0, $1, 2, 0x1f, 0xffffffff;", "=f,f", [v], dtype=gl.float32, is_pure=True, pack=1)
    v = gl.where((((col >> 5) & 1) != 0)[None, :], p - v, v + p)
    p = gl.inline_asm_elementwise("shfl.sync.bfly.b32 $0, $1, 4, 0x1f, 0xffffffff;", "=f,f", [v], dtype=gl.float32, is_pure=True, pack=1)
    v = gl.where((((col >> 6) & 1) != 0)[None, :], p - v, v + p)
    p = gl.inline_asm_elementwise("shfl.sync.bfly.b32 $0, $1, 8, 0x1f, 0xffffffff;", "=f,f", [v], dtype=gl.float32, is_pure=True, pack=1)
    v = gl.where((((col >> 7) & 1) != 0)[None, :], p - v, v + p)
    p = gl.inline_asm_elementwise("shfl.sync.bfly.b32 $0, $1, 16, 0x1f, 0xffffffff;", "=f,f", [v], dtype=gl.float32, is_pure=True, pack=1)
    v = gl.where((((col >> 8) & 1) != 0)[None, :], p - v, v + p)
    return v

@gluon.jit
def _block_fwht16(v, col, BR: gl.constexpr, row_lay: gl.constexpr):
    """Zero-SMEM, 1-warp-per-row 16-point block FWHT for layout BlockedLayout([1, 16], [1, 32], [BR, 1], [1, 0])."""
    u = gl.reshape(v, [BR, 32, 16])
    for _ in gl.static_range(4):
        a, b = gl.split(gl.reshape(u, [BR, 32, 8, 2]))
        u = gl.reshape(gl.permute(gl.join(a + b, a - b), (0, 1, 3, 2)), [BR, 32, 16])
    v = gl.convert_layout(gl.reshape(u, [BR, 512]), row_lay)
    return v


@gluon.jit
def _finish_gluon_nor4(X, Normalized, Y, Frames, WeightF32, Base, TargetZ, TargetCurv, Square, Step, Inv0, B1, B2,
                       Mu, Mean, Output, Meta8, RoNuSoa, Plane, PlaneGram,
                       START: gl.constexpr, COUNT: gl.constexpr,
                       N: gl.constexpr, T: gl.constexpr, EPS: gl.constexpr, BR: gl.constexpr,
                       OUT_BF16: gl.constexpr = False):
    """Bit-exact Zero-V8B/Zero-Nu/Zero-3rd-FWHT _finish_gluon_nor4: writes Meta8(N,8) + coalesced SoA RoNuPack(10,N)."""
    pid = gl.program_id(0)
    row_lay: gl.constexpr = gl.BlockedLayout([1, 16], [1, 32], [BR, 1], [1, 0])
    row = pid * BR + gl.arange(0, BR, gl.SliceLayout(1, row_lay))
    col = gl.arange(0, 512, gl.SliceLayout(0, row_lay))
    r64 = row.to(gl.int64)
    pos = r64[:, None] * 512 + col[None, :]

    label = gl.load(Y + row)
    target = gl.maximum(label, 0)
    b1_1d = gl.load(B1 + row)
    b2_1d = gl.load(B2 + row)
    tz = gl.load(TargetZ + row)

    x_f32 = gl.load(X + pos, eviction_policy="evict_first").to(gl.float32)
    square_idx = gl.sum(x_f32 * x_f32, 1)
    inv_idx = gl.rsqrt(square_idx * (1.0 / 512.0) + EPS)
    norm_f = gl.load(Normalized + pos, eviction_policy="evict_first").to(gl.bfloat16).to(gl.float32)
    w = gl.load(WeightF32 + target[:, None].to(gl.int64) * 512 + col[None, :]).to(gl.bfloat16).to(gl.float32)
    change_x = gl.sum((x_f32 * inv_idx[:, None] - norm_f) * w, 1)
    clean_idx = tz + change_x
    raw_idx = gl.sum(x_f32 * w, 1)
    valid_idx = (label >= 0).to(gl.float32)

    target_q_1d = gl.load(TargetCurv + row)
    base_1d = gl.load(Base + row)
    norm2_1d = gl.maximum(square_idx, 1.0e-8)
    cw_1d = target_q_1d * base_1d
    ky_1d = cw_1d * base_1d
    kp_1d = (b2_1d - ky_1d) / norm2_1d
    md_1d = gl.load(Mean + row)

    gl.store(Meta8 + r64 * 8 + 0, square_idx)
    gl.store(Meta8 + r64 * 8 + 1, raw_idx)
    gl.store(Meta8 + r64 * 8 + 2, b1_1d)
    gl.store(Meta8 + r64 * 8 + 3, b2_1d)
    gl.store(Meta8 + r64 * 8 + 4, valid_idx)
    gl.store(Meta8 + r64 * 8 + 5, clean_idx)
    gl.store(Meta8 + r64 * 8 + 6, cw_1d)
    gl.store(Meta8 + r64 * 8 + 7, kp_1d)

    if RoNuSoa is not None:
        gl.store(RoNuSoa + 0 * N + r64, gl.where(label >= 0, square_idx, -1.0))
        gl.store(RoNuSoa + 1 * N + r64, raw_idx)
        gl.store(RoNuSoa + 2 * N + r64, clean_idx)
        gl.store(RoNuSoa + 3 * N + r64, inv_idx)
        gl.store(RoNuSoa + 4 * N + r64, 15.0 * _gl_tanh_exp2(clean_idx))
        gl.store(RoNuSoa + 5 * N + r64, b1_1d)
        gl.store(RoNuSoa + 6 * N + r64, b2_1d)
        gl.store(RoNuSoa + 7 * N + r64, md_1d)
        gl.store(RoNuSoa + 8 * N + r64, cw_1d)
        gl.store(RoNuSoa + 9 * N + r64, kp_1d)

    mu_bf = gl.load(Mu + pos, eviction_policy="evict_first").to(gl.bfloat16)
    if Plane is not None:
        if (pid * BR >= START) & (pid * BR < START + COUNT):
            # Orthonormal readout plane and change of basis for the selected B5 probes.
            xx = gl.maximum(square_idx, 1.e-12)
            m = mu_bf.to(gl.float32)
            wt = w - (raw_idx / xx)[:, None] * x_f32
            mt = m - (gl.sum(m * x_f32, 1) / xx)[:, None] * x_f32
            aa = gl.sqrt(gl.maximum(gl.sum(wt * wt, 1), 1.e-12))
            e0 = wt / aa[:, None]
            bb = gl.sum(e0 * mt, 1)
            u = mt - bb[:, None] * e0
            cc = gl.sqrt(gl.maximum(gl.sum(u * u, 1), 1.e-12))
            e1 = u / cc[:, None]
            out_ix = pos - START * 512
            gl.store(Plane + out_ix, e0.to(gl.bfloat16))
            gl.store(Plane + out_ix + COUNT * 512, e1.to(gl.bfloat16))
            gl.store(PlaneGram + (r64 - START), aa)
            gl.store(PlaneGram + (r64 - START) + COUNT, bb)
            gl.store(PlaneGram + (r64 - START) + COUNT * 2, cc)

    sign = gl.load(Frames + (pid * BR // T) * 512 + col)[None, :]
    square = gl.load(Square + row)[:, None]
    b4 = ((col & 1) & ((col >> 1) & 1)) ^ (((col >> 2) & 1) & ((col >> 3) & 1))
    tok_sgn = 1.0 - 2.0 * (row & 1).to(gl.float32)
    b4_sgn = 1.0 - 2.0 * b4.to(gl.float32)
    step = (gl.load(Step + row)[:, None] * (5.656854249492381 * tok_sgn[:, None])) * b4_sgn[None, :]
    inv0 = gl.load(Inv0 + row)[:, None]
    xh = _block_fwht16(x_f32 * sign, col, BR, row_lay)
    f = 1.0 - step * xh / gl.maximum(square, 1.0e-8)
    pert_sq = gl.maximum(0.0, 16.0 - xh * xh / gl.maximum(square, 1.0e-8))
    inv = gl.rsqrt((square + step * step * pert_sq) * (1.0 / 512.0) + EPS)
    a = f * inv - inv0
    b1 = b1_1d[:, None]
    b2 = b2_1d[:, None]
    muh = _block_fwht16(mu_bf.to(gl.float32) * sign, col, BR, row_lay)
    lin = a * b1 + inv * step * muh
    target_q = target_q_1d[:, None]
    base = base_1d[:, None]
    norm2 = norm2_1d[:, None]
    kp = kp_1d[:, None]
    w2 = gl.sum(w * w, 1)[:, None]
    kt = (512.0 * md_1d[:, None] - target_q * w2 - kp) * (1.0 / 511.0)
    wh = _block_fwht16(w * sign, col, BR, row_lay)
    nuh = cw_1d[:, None] * wh + kp * xh
    xfrac = xh * xh / norm2
    quad = target_q * wh * wh + kp * xfrac + kt * (16.0 - xfrac)
    change = lin + a * a * b2 + 2.0 * a * inv * step * nuh + (inv * inv) * (step * step) * quad - 0.5 * lin * lin
    zm = (f * base + step * wh) * inv
    moved = 15.0 * _gl_tanh_exp2(zm)
    clean = (15.0 * _gl_tanh_exp2(tz))[:, None]
    derivative = gl.where(label[:, None] >= 0, (change - (moved - clean)) / step, 0.0)
    credit = _block_fwht16(derivative.to(gl.bfloat16).to(gl.float32), col, BR, row_lay) * sign * (1.0 / 16.0)
    credit = credit - x_f32 * (gl.sum(credit * x_f32, 1)[:, None] / gl.maximum(square, 1.0e-8))
    if OUT_BF16:
        gl.store(Output + pos, credit.to(gl.bfloat16), eviction_policy="evict_first")
    else:
        gl.store(Output + pos, credit, eviction_policy="evict_first")


@gluon.jit
def _finish_id_gluon(X, Y, Frames, Head, Base, TargetZ, TargetCurv, Square, Step, Inv0, B1, B2,
                     Mu, Nu, Quad, Mean, Output,
                     N: gl.constexpr, T: gl.constexpr, EPS: gl.constexpr, BR: gl.constexpr,
                     STORE_NU: gl.constexpr = False, OUT_BF16: gl.constexpr = False):
    """Zero-SMEM 1-warp-per-row Gluon readout credit kernel for Identity."""
    pid = gl.program_id(0)
    row_lay: gl.constexpr = gl.BlockedLayout([1, 16], [1, 32], [BR, 1], [1, 0])
    row = pid * BR + gl.arange(0, BR, gl.SliceLayout(1, row_lay))
    col = gl.arange(0, 512, gl.SliceLayout(0, row_lay))
    r64 = row.to(gl.int64)
    pos = r64[:, None] * 512 + col[None, :]

    sign = gl.load(Frames + (pid * BR // T) * 512 + col)[None, :]
    label = gl.load(Y + row)
    target = gl.maximum(label, 0)
    square = gl.load(Square + row)[:, None]
    step_base = gl.load(Step + row)[:, None]
    pairs = col & (col >> 1) & 0x55
    parity = gl.inline_asm_elementwise("popc.b32 $0, $1;", "=r,r", [pairs],
                                       dtype=gl.int32, is_pure=True, pack=1)
    orientation = 1.0 - 2.0 * (parity & 1).to(gl.float32)
    step = step_base * orientation[None, :]
    inv0 = gl.load(Inv0 + row)[:, None]
    x = gl.load(X + pos, eviction_policy='evict_first').to(gl.bfloat16).to(gl.float32)
    xh = _warp_fwht512(x * sign, col, BR, row_lay)
    inv = gl.rsqrt((square + (2.0 * step) * xh + (step * step) * 512.0) / 512.0 + EPS)
    a = inv - inv0
    b1 = gl.load(B1 + row)[:, None]
    b2 = gl.load(B2 + row)[:, None]
    mu = gl.load(Mu + pos, eviction_policy='evict_first').to(gl.bfloat16).to(gl.float32)
    muh = _warp_fwht512(mu * sign, col, BR, row_lay)
    lin = a * b1 + inv * step * muh
    target_q = gl.load(TargetCurv + row)[:, None]
    w = gl.load(Head + target[:, None].to(gl.int64) * 512 + col[None, :]).to(gl.float32)
    base = gl.load(Base + row)[:, None]
    norm2 = gl.maximum(square, 1.0e-8)
    wh = _warp_fwht512(w * sign, col, BR, row_lay)
    if Mean is None:
        nu_f = gl.load(Nu + pos, eviction_policy='evict_first').to(gl.float32) + target_q * base * w
        if STORE_NU:
            gl.store(Nu + pos, nu_f, eviction_policy='evict_first')
        nu = nu_f.to(gl.bfloat16).to(gl.float32)
        nuh = _warp_fwht512(nu * sign, col, BR, row_lay)
    else:
        cw = target_q * base
        ky = cw * base
        kp = (b2 - ky) / norm2
        w2 = gl.sum(w * w, 1)[:, None]
        kt = (512.0 * gl.load(Mean + row)[:, None] - target_q * w2 - kp) * (1.0 / 511.0)
        if STORE_NU:
            gl.store(Nu + pos, cw * w + kp * x, eviction_policy='evict_first')
        nuh = cw * wh + kp * xh
    if Mean is None:
        quad = gl.load(Quad + pos, eviction_policy='evict_first') + target_q * wh * wh
    if Mean is not None:
        xfrac = xh*xh/norm2
        quad = target_q*wh*wh + kp*xfrac + kt*(512.-xfrac)
    change = lin + a * a * b2 + 2.0 * a * inv * step * nuh + (inv * inv) * (step * step) * quad - 0.5 * lin * lin
    zm = (base + step * wh) * inv
    moved = 15.0 * _gl_tanh_approx(zm)
    tz = gl.load(TargetZ + row)
    clean = (15.0 * _gl_tanh_approx(tz))[:, None]
    derivative = gl.where(label[:, None] >= 0, (change - (moved - clean)) / step, 0.0)
    credit = _warp_fwht512(derivative.to(gl.bfloat16).to(gl.float32), col, BR, row_lay) * sign / 512.0
    if OUT_BF16:
        gl.store(Output + pos, credit.to(gl.bfloat16), eviction_policy='evict_first')
    else:
        gl.store(Output + pos, credit, eviction_policy='evict_first')


@triton.jit
def _class_id(IX, row, group, M: tl.constexpr):
    first = (row * M + group) * 2
    a = tl.load(IX + first).to(tl.int32) & 31
    b = tl.load(IX + first + 1).to(tl.int32) & 31
    return group * 64 + ((a * 32 + b) // 16)


@triton.jit
def _cap_and_factors(Clean, Labels, Inv, Indices, WMeanSq, TargetCurv,
                     LossOut, HeadOut, Linear, Quadratic, Cross, Stats, TargetCleanOut,
                     N: tl.constexpr, T: tl.constexpr, V: tl.constexpr, BC: tl.constexpr,
                     USE_TANH_APPROX: tl.constexpr, EVICT_P1_LAST: tl.constexpr = True,
                     CLASS_PHASE: tl.constexpr = False):
    """Tiled 2-pass readout kernel computing clean loss, lm_head finite-difference credits, and readout moments."""
    row = (N - 1 - tl.program_id(0)).to(tl.int64)
    base_off = row * V
    c_local = tl.arange(0, BC)
    log2e: tl.constexpr = 1.4426950408889634
    th: tl.constexpr = 0.00999966667999946  # tanh(0.15 / 15)

    part_v = tl.zeros((BC,), dtype=tl.float32)
    for c0 in tl.static_range(0, V, BC):
        if EVICT_P1_LAST:
            zf = tl.load(Clean + base_off + c0 + c_local, eviction_policy='evict_last').to(tl.float32)
        else:
            zf = tl.load(Clean + base_off + c0 + c_local).to(tl.float32)
        part_v += tl.exp2((15.0 * log2e) * _tanh_fast(zf, USE_TANH_APPROX))
    partition = tl.sum(part_v, 0)
    inv_part = 1.0 / partition

    label = tl.load(Labels + row)
    inv_rcp = 1.0 / tl.load(Inv + row)
    if CLASS_PHASE:
        # 512 high-sequency Walsh codes: reverse the signed move in each pair of
        # adjacent tokens. Different class phases cancel across token positions.
        r = row.to(tl.int32)
        bits = c_local & (r >> 1)
        count = tl.inline_asm_elementwise('popc.b32 $0, $1;', constraints='=r,r',
                                          args=[bits], dtype=tl.int32, is_pure=True, pack=1)
        up = ((count ^ r) & 1) == 0
        shift = tl.where(up, th, -th)
        scale_h = tl.where(up, 426.6666666666667, -426.6666666666667)
    else:
        direction = 1.0 - 2.0 * (row.to(tl.int32) & 1)
        shift = direction * th
        scale_h = 426.6666666666667 * direction

    s0_v = tl.zeros((BC,), dtype=tl.float32)
    s1_v = tl.zeros((BC,), dtype=tl.float32)
    s3_v = tl.zeros((BC,), dtype=tl.float32)
    for c0 in tl.static_range(0, V, BC):
        cols = c0 + c_local
        off = base_off + cols
        zf = tl.load(Clean + off, eviction_policy='evict_first').to(tl.float32)
        tangent = _tanh_fast(zf, USE_TANH_APPROX)
        slope = 1.0 - tangent * tangent
        cap_change = (15.0 * shift) * slope * _rcp_approx(1.0 + tangent * shift)
        probability = tl.exp2((15.0 * log2e) * tangent) * inv_part
        expm1_cc = cap_change * (1.0 + cap_change * (0.5 + cap_change * ((1.0 / 6.0) + cap_change * ((1.0 / 24.0) + cap_change * (1.0 / 120.0)))))
        rc = probability * expm1_cc
        lp = rc * (1. + rc * (-0.5 + rc * ((1./3.) + rc * (-.25 + rc * (.2 - rc * (1./6.))))))
        delta = lp - tl.where(cols == label, cap_change, 0.0)
        tl.store(HeadOut + off, tl.where(label >= 0, delta * scale_h, 0.0), eviction_policy='evict_first')
        first = probability * slope
        tl.store(Linear + off, first, eviction_policy='evict_last')
        base = zf * inv_rcp
        second = 0.5 * first * (slope - (2.0 / 15.0) * tangent)
        s0_v += first * base
        s1_v += second * base * base
        if WMeanSq is not None:
            s3_v += second * tl.load(WMeanSq + cols)

    tl.store(Stats + row, tl.sum(s0_v, 0))
    tl.store(Stats + N + row, tl.sum(s1_v, 0))
    if WMeanSq is not None:
        tl.store(Stats + 3 * N + row, tl.sum(s3_v, 0))

    target_col = tl.maximum(label, 0)
    target = tl.load(Clean + base_off + target_col).to(tl.float32)
    target_tangent = _tanh_exp2(target)
    target_clean = 15.0 * target_tangent
    tl.store(TargetCleanOut + row, target)
    tl.store(Stats + 2 * N + row, target * inv_rcp)
    tl.store(LossOut + row, tl.where(label >= 0, tl.log(partition) - target_clean, 0.0))
    target_slope = 1.0 - target_tangent * target_tangent
    target_second = 0.5 * tl.exp2((15.0 * log2e) * target_tangent) * inv_part * target_slope * (target_slope - (2.0 / 15.0) * target_tangent)
    tl.store(TargetCurv + row, tl.where(label >= 0, target_second, 0.0))

    if Quadratic is not None:
        slots = tl.arange(0, V // 64)
        ids = _class_id(Indices, row // T, slots, V // 64)
        zf_s = tl.load(Clean + base_off + ids).to(tl.float32)
        t_s = _tanh_fast(zf_s, USE_TANH_APPROX)
        p_s = tl.exp2((15.0 * log2e) * t_s) * inv_part
        sl_s = 1.0 - t_s * t_s
        sec_s = 0.5 * p_s * sl_s * (sl_s - (2.0 / 15.0) * t_s)
        selected = tl.where(ids == label, 0.0, sec_s * 64.0)
        tl.store(Quadratic + row * (V // 64) + slots, selected)
        tl.store(Cross + row * (V // 64) + slots, selected * (zf_s * inv_rcp))


def readout(x, y, wb, frames_t, ix, w_msq, eps, clean, precomputed=None, on_head_ready=None,
            normalized=None, weight_f32=None, id_w_msq=None, need_kv_v3=False, bf16_credit=True, need_moments=True, need_r4=False, replay_tokens=None):
    """Return clean token losses, scaled head credits, Walsh readout credits, Cut replay moments and target logits.
    When normalized and weight_f32 are provided (Cut), fuses token indexing and V8B0/V8B1 preparation
    directly into _finish_gluon_nor4, returning (clean_loss, head, credit, moments, target_z, fused_pack)."""
    n, v = clean.shape
    rows = frames_t.shape[0]
    t = n // rows
    dev = clean.device
    sq, inv, steps = precomputed
    clean_loss = torch.empty((n,), device=dev, dtype=torch.float32)
    head = torch.empty((n, v), device=dev, dtype=torch.bfloat16)
    c1 = torch.empty((n, v), device=dev, dtype=wb.dtype)
    msq_ptr = w_msq if w_msq is not None else id_w_msq
    assert msq_ptr is not None and not need_r4
    stats = torch.empty((4, n), device=dev, dtype=torch.float32)
    target_z = torch.empty((n,), device=dev, dtype=torch.float32)
    target_curvature = torch.empty_like(target_z)
    _cap_and_factors[(n,)](
        clean, y, inv, ix, msq_ptr, target_curvature,
        clean_loss, head, c1, None, None, stats, target_z,
        n, t, v, 512, True, EVICT_P1_LAST=(n >= 4096), CLASS_PHASE=True, num_warps=4, enable_fp_fusion=True,
    )
    use_bf16_mu = (w_msq is not None) and (normalized is not None) and (weight_f32 is not None)
    mu_dt = torch.bfloat16 if use_bf16_mu else torch.float32
    if on_head_ready is not None and n <= 4096:
        on_head_ready(head)
        mu = torch.mm(c1, wb, out_dtype=mu_dt)
    else:
        mu = torch.mm(c1, wb, out_dtype=mu_dt)
        if on_head_ready is not None:
            on_head_ready(head)
    nu = torch.empty_like(x, dtype=torch.float32).view(n, 512) if (w_msq is None and need_moments) else None
    out_dt = torch.bfloat16 if bf16_credit else torch.float32
    credit = torch.empty_like(x, dtype=out_dt)
    if w_msq is not None and normalized is not None and weight_f32 is not None:
        meta8 = x.new_empty((n, 8), dtype=torch.float32)
        ro_nu_pack = x.new_empty((10, n), dtype=torch.float32) if need_kv_v3 else None
        plane_start = replay_tokens.start if need_kv_v3 else 0
        plane_size = replay_tokens.stop - plane_start if need_kv_v3 else 0
        plane = x.new_empty((2 * plane_size, 512), dtype=torch.bfloat16) if need_kv_v3 else None
        plane_gram = x.new_empty((3, plane_size), dtype=torch.float32) if need_kv_v3 else None
        _br_fin = 4 if n <= 4096 else 2
        _finish_gluon_nor4[(n // _br_fin,)](
            x, normalized.reshape(n, 512), y, frames_t, weight_f32, stats[2].view(n, 1), target_z, target_curvature,
            sq, steps, inv, stats[0], stats[1], mu, stats[3], credit,
            meta8, ro_nu_pack, plane, plane_gram, plane_start, plane_size,
            n, t, eps, _br_fin, OUT_BF16=bf16_credit, num_warps=_br_fin, enable_fp_fusion=True,
        )
        moments = (stats[0], stats[1], mu, nu, stats[3])
        if need_kv_v3:
            return clean_loss, head, credit, moments, target_z, (None, None, meta8, None, None, ro_nu_pack, (plane, plane_gram))
        return clean_loss, head, credit, moments, target_z, (None, None, meta8, None, None)
    assert w_msq is None and n % 2 == 0
    store_nu = need_moments
    _finish_id_gluon[(n // 2,)](
        x, y, frames_t, wb, stats[2].view(n, 1), target_z, target_curvature,
        sq, steps, inv, stats[0], stats[1], mu, nu, None, stats[3], credit,
        n, t, eps, 2, STORE_NU=store_nu, OUT_BF16=bf16_credit, num_warps=2, enable_fp_fusion=False,
    )
    moments = None if not store_nu else (stats[0], stats[1], mu, nu, stats[3])
    return clean_loss, head, credit, moments, target_z
