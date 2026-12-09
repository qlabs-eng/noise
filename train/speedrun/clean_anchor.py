"""The two phases' readout from one read of the forward's logits: each token's clean loss, the lm_head credit, the readout
credit (the top root) and the head moments the root replays read. Cut draws Walsh column signs and classes for each row.
Identity shares both across this rank's tokens. A Walsh direction's Identity move sign is negative
when the four adjacent bit-pair products of its index have odd parity, and positive otherwise.

Each lm_head credit measures the loss after moving that raw logit alone through the softcap.
The move is +0.1 at even token positions and -0.1 at odd positions. The credit is 64 times the loss change divided by the signed
step, stored in bf16. The readout approximates a forward evaluation. For each of 512 signed
Walsh directions, it measures the loss change when the lm_head's input steps one-sidedly along it (0.005 of the input's RMS
per coordinate) through the norm, by a second-order expansion of the log-partition in the logit changes, over the step.
Its first-order sum (mu) and norm-scale sums (b1, b2) run over all 4,096 classes; its two second-order sums over weight rows
(nu, quad) run over 64 classes, one drawn from every 64 consecutive classes, at weight 64. The target logit's change goes
through the softcap directly. Each token contributes its target class exactly to both sampled sums; only the remaining class
contributions are inverse weighted."""
import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

import fwht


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
def _finish_gluon_fused(X, Normalized, Y, Frames, WeightF32, Base, TargetZ, TargetCurv, Square, Step, Inv0, B1, B2,
                        Mu, Nu, Quad, Mean, Output, TargetOut, Records, Meta, V8B0, V8B1, RoNuPack, MuBfOut,
                        N: gl.constexpr, T: gl.constexpr, EPS: gl.constexpr, BR: gl.constexpr,
                        OUT_BF16: gl.constexpr = False):
    """Zero-SMEM 1-warp-per-row Gluon _finish fused with Root-4/Root-6 token indexing and
    root5_replay V8B0/V8B1 packing."""
    pid = gl.program_id(0)
    row_lay: gl.constexpr = gl.BlockedLayout([1, 16], [1, 32], [BR, 1], [1, 0])
    row = pid * BR + gl.arange(0, BR, gl.SliceLayout(1, row_lay))
    col = gl.arange(0, 512, gl.SliceLayout(0, row_lay))
    r64 = row.to(gl.int64)
    pos = r64[:, None] * 512 + col[None, :]
    base_v = r64[:, None] * 1024 + col[None, :]

    label = gl.load(Y + row)
    target = gl.maximum(label, 0)
    b1_1d = gl.load(B1 + row)
    b2_1d = gl.load(B2 + row)
    tz = gl.load(TargetZ + row)

    # Fused indexed_tokens + V8B0 (XL_bf16, Target_bf16)
    x_f32 = gl.load(X + pos, eviction_policy='evict_first').to(gl.float32)
    x_bf = x_f32.to(gl.bfloat16)
    gl.store(V8B0 + base_v, x_bf, eviction_policy='evict_first')
    square_idx = gl.sum(x_f32 * x_f32, 1)
    inv_idx = gl.rsqrt(square_idx / 512.0 + EPS)
    norm_f = gl.load(Normalized + pos, eviction_policy='evict_first').to(gl.bfloat16).to(gl.float32)
    w_f32 = gl.load(WeightF32 + target[:, None].to(gl.int64) * 512 + col[None, :]).to(gl.float32)
    w_bf = w_f32.to(gl.bfloat16)
    if OUT_BF16:
        gl.store(TargetOut + pos, w_bf, eviction_policy='evict_first')
    else:
        gl.store(TargetOut + pos, w_f32, eviction_policy='evict_first')
    gl.store(V8B0 + base_v + 512, w_bf, eviction_policy='evict_first')
    w = w_bf.to(gl.float32)
    change_x = gl.sum((x_f32 * inv_idx[:, None] - norm_f) * w_f32, 1)
    change_w = gl.sum(norm_f * (w_f32 - w), 1)
    clean_idx = tz + (change_x + change_w)
    raw_idx = gl.sum(x_f32 * w_f32, 1)
    valid_idx = (label >= 0).to(gl.float32)
    gl.store(Records + r64 * 3 + 0, square_idx)
    gl.store(Records + r64 * 3 + 1, raw_idx)
    gl.store(Records + r64 * 3 + 2, clean_idx)
    gl.store(Meta + r64 * 6 + 0, square_idx)
    gl.store(Meta + r64 * 6 + 1, raw_idx)
    gl.store(Meta + r64 * 6 + 2, b1_1d)
    gl.store(Meta + r64 * 6 + 3, b2_1d)
    gl.store(Meta + r64 * 6 + 4, valid_idx)
    gl.store(Meta + r64 * 6 + 5, clean_idx)

    # Exact Cut _finish + V8B1 (Mu_bf16, Nu_bf16)
    sign = gl.load(Frames + (pid * BR // T) * 512 + col)[None, :]
    square = gl.load(Square + row)[:, None]
    step = gl.load(Step + row)[:, None] * 5.656854249492381
    inv0 = gl.load(Inv0 + row)[:, None]
    xh = _block_fwht16(x_f32 * sign, col, BR, row_lay)
    # Tangent-hyperplane Walsh probe (zero first-order norm shift).
    f = 1.0 - step * xh / gl.maximum(square, 1.0e-8)
    pert_sq = gl.maximum(0.0, 16.0 - xh * xh / gl.maximum(square, 1.0e-8))
    inv = gl.rsqrt((square + step * step * pert_sq) / 512.0 + EPS)
    a = f * inv - inv0
    b1 = b1_1d[:, None]
    b2 = b2_1d[:, None]
    mu_bf = gl.load(Mu + pos, eviction_policy='evict_first').to(gl.bfloat16)
    gl.store(V8B1 + base_v, mu_bf, eviction_policy='evict_first')
    if MuBfOut is not None:
        gl.store(MuBfOut + pos, mu_bf, eviction_policy='evict_first')
    muh = _block_fwht16(mu_bf.to(gl.float32) * sign, col, BR, row_lay)
    lin = a * b1 + inv * step * muh
    target_q_1d = gl.load(TargetCurv + row)
    base_1d = gl.load(Base + row)
    target_q = target_q_1d[:, None]
    base = base_1d[:, None]
    if Mean is None:
        nu = gl.load(Nu + pos, eviction_policy='evict_first').to(gl.float32) + target_q * base * w
    norm2_1d = gl.maximum(gl.sum(x_f32 * x_f32, 1), 1.e-8)
    norm2 = norm2_1d[:, None]
    if Mean is not None:
        cw_1d = target_q_1d * base_1d
        ky_1d = cw_1d * base_1d
        kp_1d = (b2_1d - ky_1d) / norm2_1d
        kp = kp_1d[:, None]
        w2 = gl.sum(w * w, 1)[:, None]
        md_1d = gl.load(Mean + row)
        kt = (512. * md_1d[:, None] - target_q * w2 - kp) / 511.
        nu = cw_1d[:, None] * w + kp * x_f32
        if RoNuPack is not None:
            rn_o = r64 * 10
            gl.store(RoNuPack + rn_o + 0, gl.where(label >= 0, square_idx, -1.0))
            gl.store(RoNuPack + rn_o + 1, raw_idx)
            gl.store(RoNuPack + rn_o + 2, clean_idx)
            gl.store(RoNuPack + rn_o + 3, inv_idx)
            gl.store(RoNuPack + rn_o + 4, 15.0 * _gl_tanh_exp2(clean_idx))
            gl.store(RoNuPack + rn_o + 5, b1_1d)
            gl.store(RoNuPack + rn_o + 6, b2_1d)
            gl.store(RoNuPack + rn_o + 7, md_1d)
            gl.store(RoNuPack + rn_o + 8, cw_1d)
            gl.store(RoNuPack + rn_o + 9, kp_1d)
    gl.store(Nu + pos, nu, eviction_policy='evict_first')
    nu_bf = nu.to(gl.bfloat16)
    gl.store(V8B1 + base_v + 512, nu_bf, eviction_policy='evict_first')
    nuh = _block_fwht16(nu_bf.to(gl.float32) * sign, col, BR, row_lay)
    wh = _block_fwht16(w * sign, col, BR, row_lay)
    if Mean is None:
        quad = gl.load(Quad + pos, eviction_policy='evict_first') + target_q * wh * wh
    if Mean is not None:
        xfrac = xh*xh/norm2
        quad = target_q*wh*wh + kp*xfrac + kt*(16.-xfrac)
    change = lin + a * a * b2 + 2.0 * a * inv * step * nuh + (inv * inv) * (step * step) * quad - 0.5 * lin * lin
    zm = (f * base + step * wh) * inv
    moved = 15.0 * _gl_tanh_exp2(zm)
    clean = (15.0 * _gl_tanh_exp2(tz))[:, None]
    derivative = gl.where(label[:, None] >= 0, (change - (moved - clean)) / step, 0.0)
    credit = _block_fwht16(derivative.to(gl.bfloat16).to(gl.float32), col, BR, row_lay) * sign / 16.0
    # Dual frame projection onto local tangent hyperplane.
    credit = credit - x_f32 * (gl.sum(credit * x_f32, 1)[:, None] / gl.maximum(square, 1.0e-8))
    if OUT_BF16:
        gl.store(Output + pos, credit.to(gl.bfloat16), eviction_policy='evict_first')
    else:
        gl.store(Output + pos, credit, eviction_policy='evict_first')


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
    if Mean is None:
        nu_f = gl.load(Nu + pos, eviction_policy='evict_first').to(gl.float32) + target_q * base * w
    norm2 = gl.maximum(gl.sum(x*x,1),1.e-8)[:,None]
    if Mean is not None:
        ky = target_q * base * base
        kp = (b2 - ky) / norm2
        w2 = gl.sum(w*w,1)[:,None]
        kt = (512.*gl.load(Mean + row)[:,None] - target_q * w2 - kp)/511.
        nu_f = target_q*base*w + kp*x
    if STORE_NU:
        gl.store(Nu + pos, nu_f, eviction_policy='evict_first')
    nu = nu_f.to(gl.bfloat16).to(gl.float32)
    nuh = _warp_fwht512(nu * sign, col, BR, row_lay)
    wh = _warp_fwht512(w * sign, col, BR, row_lay)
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
def _fused_steps_pack_m567_kernel(M4, M5, M6, M7, Out4, Out6, V8A, V8M, SQ5, SQ6, SQ7, SUnit,
                                  SCALE46: tl.constexpr, FLOOR46: tl.constexpr,
                                  SIGMA5: tl.constexpr, FLOOR5: tl.constexpr, BR: tl.constexpr):
    """Fused signed root steps and Root-5 V8A/V8M packing in a single pass."""
    row = tl.program_id(0) * BR + tl.arange(0, BR)
    col = tl.arange(0, 512)
    off = row[:, None] * 512 + col[None, :]
    base_v = row[:, None] * 1024 + col[None, :]
    m4 = tl.load(M4 + off, eviction_policy='evict_first').to(tl.float32)
    sgn4 = 1.0 - 2.0 * ((row ^ (row >> 1)) & 1)
    tl.store(Out4 + row, tl.maximum(tl.sqrt(tl.sum(m4 * m4, 1)) * SCALE46, FLOOR46) * sgn4)
    m5_bf = tl.load(M5 + off, eviction_policy='evict_first')
    tl.store(V8A + base_v + 0 * 512, m5_bf)
    m5 = m5_bf.to(tl.float32)
    sq5 = tl.sum(m5 * m5, 1)
    tl.store(SQ5 + row, sq5)
    sgn5 = 1.0 - 2.0 * ((row ^ (row >> 2)) & 1)
    tl.store(SUnit + row, tl.maximum(tl.sqrt(sq5) * SIGMA5, FLOOR5) * sgn5 * 0.35)
    m6_bf = tl.load(M6 + off, eviction_policy='evict_first')
    tl.store(V8M + base_v + 0 * 512, m6_bf)
    m6 = m6_bf.to(tl.float32)
    sq6 = tl.sum(m6 * m6, 1)
    tl.store(SQ6 + row, sq6)
    sgn6 = 1.0 - 2.0 * ((row ^ (row >> 1) ^ (row >> 2)) & 1)
    tl.store(Out6 + row, tl.maximum(tl.sqrt(sq6) * SCALE46, FLOOR46) * sgn6)
    m7_bf = tl.load(M7 + off, eviction_policy='evict_first')
    tl.store(V8M + base_v + 1 * 512, m7_bf)
    m7 = m7_bf.to(tl.float32)
    tl.store(SQ7 + row, tl.sum(m7 * m7, 1))


def fused_steps_pack_m567(m4, m5, m6, m7, chain_sigma, width):
    n = m5.shape[0]
    dev = m5.device
    step4 = torch.empty((n, 1), device=dev, dtype=torch.float32)
    step6 = torch.empty((n, 1), device=dev, dtype=torch.float32)
    v8a = torch.empty((n // 4, 8, 512), device=dev, dtype=torch.bfloat16)
    v8m = torch.empty((n // 4, 8, 512), device=dev, dtype=torch.bfloat16)
    sq5, sq6, sq7, sunit = (torch.empty((n,), device=dev, dtype=torch.float32) for _ in range(4))
    _br_m, _nw_m = 2, 2
    _fused_steps_pack_m567_kernel[(n // _br_m,)](
        m4, m5, m6, m7, step4, step6, v8a, v8m, sq5, sq6, sq7, sunit,
        chain_sigma * (width ** -0.5), chain_sigma * 1.0e-6,
        chain_sigma, chain_sigma * 1.0e-6 * (512.0 ** 0.5), _br_m, num_warps=_nw_m, maxnreg=160, enable_fp_fusion=False)
    return step4, step6, v8a, v8m, sq5, sq6, sq7, sunit


def class_indices(tail_draws, v, device):
    """Each row's sampled classes: its drawn offset within every 32 consecutive classes."""
    base = torch.arange(v // 32, device=device) * 32
    return torch.stack([base + draw for draw in tail_draws])


@triton.jit
def _class_id(IX, row, group, M: tl.constexpr):
    first = (row * M + group) * 2
    a = tl.load(IX + first).to(tl.int32) & 31
    b = tl.load(IX + first + 1).to(tl.int32) & 31
    return group * 64 + ((a * 32 + b) // 16)


@triton.jit
def _gather_project_sq(WB, IX, Signs, OutSW, OutProjSq, M: tl.constexpr, BR: tl.constexpr):
    """Gathers sampled lm_head rows and their squared signed Walsh transforms into two (rows, M, 512) bf16 blocks."""
    idx = tl.program_id(0) * BR + tl.arange(0, BR)
    col = tl.arange(0, 512)
    r = idx // M
    tok_id = _class_id(IX, r, idx % M, M).to(tl.int64)
    w_bf = tl.load(WB + tok_id[:, None] * 512 + col[None, :])
    off = idx[:, None].to(tl.int64) * 512 + col[None, :]
    tl.store(OutSW + off, w_bf)
    sign = tl.load(Signs + r[:, None] * 512 + col[None, :])
    p = fwht._butterfly(w_bf.to(tl.float32) * sign, BR)
    tl.store(OutProjSq + off, (p * p).to(tl.bfloat16))


@triton.jit
def _cap_and_factors(Clean, Labels, Inv, Indices, WMeanSq, TargetCurv,
                     LossOut, HeadOut, Linear, Quadratic, Cross, Stats, TargetCleanOut,
                     N: tl.constexpr, T: tl.constexpr, V: tl.constexpr, BC: tl.constexpr,
                     USE_TANH_APPROX: tl.constexpr):
    """Tiled 2-pass readout kernel computing clean loss, lm_head finite-difference credits, and readout moments."""
    row = tl.program_id(0).to(tl.int64)
    base_off = row * V
    c_local = tl.arange(0, BC)
    log2e: tl.constexpr = 1.4426950408889634
    th: tl.constexpr = 0.006666567895065218  # tanh(0.1 / 15)

    part_v = tl.zeros((BC,), dtype=tl.float32)
    for c0 in tl.static_range(0, V, BC):
        zf = tl.load(Clean + base_off + c0 + c_local).to(tl.float32)
        part_v += tl.exp2((15.0 * log2e) * _tanh_fast(zf, USE_TANH_APPROX))
    partition = tl.sum(part_v, 0)
    inv_part = 1.0 / partition

    label = tl.load(Labels + row)
    inv_rcp = 1.0 / tl.load(Inv + row)
    direction = 1.0 - 2.0 * (row.to(tl.int32) & 1)
    shift = direction * th
    scale_h = 640.0 * direction

    s0_v = tl.zeros((BC,), dtype=tl.float32)
    s1_v = tl.zeros((BC,), dtype=tl.float32)
    s3_v = tl.zeros((BC,), dtype=tl.float32)
    for c0 in tl.static_range(0, V, BC):
        cols = c0 + c_local
        off = base_off + cols
        zf = tl.load(Clean + off, eviction_policy='evict_first').to(tl.float32)
        tangent = _tanh_fast(zf, USE_TANH_APPROX)
        clean = 15.0 * tangent
        moved = 15.0 * ((tangent + shift) * _rcp_approx(1.0 + tangent * shift))
        cap_change = moved - clean
        probability = tl.exp2(clean * log2e) * inv_part
        slope = 1.0 - tangent * tangent
        rc = probability * (tl.exp2(cap_change * log2e) - 1.0)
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



@triton.jit
def _row_mean_sq_bf16(W, Out, V: tl.constexpr, BR: tl.constexpr):
    """Coalesced per-row mean squared norm of (V, 512) BF16 lm_head_t_bf in FP32 (~0.015ms on H100)."""
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    cols = tl.arange(0, 512)
    mask = rows < V
    w = tl.load(W + rows[:, None].to(tl.int64) * 512 + cols[None, :], mask=mask[:, None], other=0.0).to(tl.float32)
    msq = tl.sum(w * w, axis=1) * (1.0 / 512.0)
    tl.store(Out + rows, msq, mask=mask)


def row_mean_sq_bf16(wb):
    """Return (V,) FP32 mean-squared norm per row of contiguous (V, 512) BF16 lm_head_t_bf."""
    v = wb.shape[0]
    out = torch.empty((v,), device=wb.device, dtype=torch.float32)
    _row_mean_sq_bf16[(triton.cdiv(v, 8),)](wb, out, v, 8, num_warps=4)
    return out


def readout(x, y, wb, frames_t, ix, w_msq, eps, clean, precomputed=None, on_head_ready=None,
            normalized=None, weight_f32=None, id_w_msq=None, need_kv_v3=False, bf16_credit=True, need_moments=True):
    """Return clean token losses, scaled head credits, Walsh readout credits, Cut replay moments and target logits.
    When normalized and weight_f32 are provided (Cut), fuses token indexing and root5_replay V8B0/V8B1
    directly into _finish_gluon_fused, returning (clean_loss, head, credit, moments, target_z, fused_pack)."""
    n, v = clean.shape
    rows = frames_t.shape[0]
    t = n // rows
    m = v // 64
    dev = clean.device
    sq, inv, steps = precomputed
    clean_loss = torch.empty((n,), device=dev, dtype=torch.float32)
    head = torch.empty((n, v), device=dev, dtype=torch.bfloat16)
    c1 = torch.empty((n, v), device=dev, dtype=wb.dtype)
    msq_ptr = w_msq if w_msq is not None else id_w_msq
    qc = torch.empty((2, rows, t, m), device=dev, dtype=wb.dtype) if msq_ptr is None else None
    stats = torch.empty((3 if msq_ptr is None else 4, n), device=dev, dtype=torch.float32)
    target_z = torch.empty((n,), device=dev, dtype=torch.float32)
    target_curvature = torch.empty_like(target_z)
    _cap_and_factors[(n,)](
        clean, y, inv, ix, msq_ptr, target_curvature,
        clean_loss, head, c1, qc[1].view(n, m) if qc is not None else None, qc[0].view(n, m) if qc is not None else None, stats, target_z,
        n, t, v, 1024, True, num_warps=4,
    )
    if on_head_ready is not None and n <= 4096:
        on_head_ready(head)
        mu = torch.mm(c1, wb, out_dtype=torch.float32)
    else:
        mu = torch.mm(c1, wb, out_dtype=torch.float32)
        if on_head_ready is not None:
            on_head_ready(head)
    if qc is None:
        nu = torch.empty_like(x, dtype=torch.float32).view(n, 512) if (w_msq is not None or need_moments) else None
        quad = None
    else:
        wp = torch.empty((2, rows, m, 512), device=dev, dtype=wb.dtype)
        _gather_project_sq[(triton.cdiv(rows * m, 2),)](
            wb, ix, frames_t, wp[0], wp[1], m, 2, num_warps=2,
        )
        nq = torch.bmm(qc.view(2 * rows, t, m), wp.view(2 * rows, m, 512), out_dtype=torch.float32)
        nu = nq[:rows].reshape(n, 512)
        quad = nq[rows:].reshape(n, 512)
    out_dt = torch.bfloat16 if bf16_credit else torch.float32
    credit = torch.empty_like(x, dtype=out_dt)
    if w_msq is not None and normalized is not None and weight_f32 is not None:
        records = x.new_empty((n, 3), dtype=torch.float32)
        meta6 = x.new_empty((n, 6), dtype=torch.float32)
        target_w = x.new_empty((n, 512), dtype=out_dt)
        v8b0 = torch.empty((n // 4, 8, 512), device=dev, dtype=torch.bfloat16)
        v8b1 = torch.empty((n // 4, 8, 512), device=dev, dtype=torch.bfloat16)
        ro_nu_pack = x.new_empty((n, 10), dtype=torch.float32) if need_kv_v3 else None
        mu_bf_out = x.new_empty((n, 512), dtype=torch.bfloat16) if need_kv_v3 else None
        _finish_gluon_fused[(n // 2,)](
            x, normalized.reshape(n, 512), y, frames_t, weight_f32, stats[2].view(n, 1), target_z, target_curvature,
            sq, steps, inv, stats[0], stats[1], mu, nu, quad, stats[3], credit,
            target_w, records, meta6, v8b0, v8b1, ro_nu_pack, mu_bf_out,
            n, t, eps, 2, OUT_BF16=bf16_credit, num_warps=2, enable_fp_fusion=False,
        )
        moments = (stats[0], stats[1], mu, nu, stats[3])
        if need_kv_v3:
            return clean_loss, head, credit, moments, target_z, (records, target_w, meta6, v8b0, v8b1, ro_nu_pack, mu_bf_out)
        return clean_loss, head, credit, moments, target_z, (records, target_w, meta6, v8b0, v8b1)
    assert w_msq is None and n % 2 == 0
    store_nu = (msq_ptr is not None) and need_moments
    _finish_id_gluon[(n // 2,)](
        x, y, frames_t, wb, stats[2].view(n, 1), target_z, target_curvature,
        sq, steps, inv, stats[0], stats[1], mu, nu, quad, stats[3] if msq_ptr is not None else None, credit,
        n, t, eps, 2, STORE_NU=store_nu, OUT_BF16=bf16_credit, num_warps=2, enable_fp_fusion=False,
    )
    moments = None if not store_nu else (stats[0], stats[1], mu, nu, stats[3])
    return clean_loss, head, credit, moments, target_z
