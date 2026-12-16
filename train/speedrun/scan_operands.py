"""The Cut's descending pass: 1-warp-per-row Gluon descending scan with exact algebraic B2+B3 lambda-gradient
compression in _reduce (eliminating Blocks[2] load, i==3/i==2 loops, and bx2_cached register live range)."""

import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl


@triton.jit
def _reduce(Partial, Path, Lambda, Skip, COUNT: tl.constexpr, BS: tl.constexpr, MIN_LAYER: tl.constexpr = 0):
    layer = tl.program_id(0)
    if layer < MIN_LAYER:
        tl.store(Path + layer, 0.0)
        tl.store(Path + 8 + layer, 0.0)
        return
    lane = tl.arange(0, BS)
    if (layer == 2) or (layer == 3):
        tl.store(Path + layer, 0.0)
        tl.store(Path + 8 + layer, 0.0)
        return
    mixed = tl.sum(tl.load(Partial + layer * COUNT + lane, lane < COUNT, 0.), 0)
    anchor = tl.sum(tl.load(Partial + (8 + layer) * COUNT + lane, lane < COUNT, 0.), 0)
    r = tl.load(Lambda + layer)
    if (layer != 0) & (tl.abs(r) >= 0.03125):
        mixed = (mixed - tl.load(Skip + layer) * anchor) / r
    tl.store(Path + layer, mixed)
    tl.store(Path + 8 + layer, anchor)


@gluon.jit
def _response(x, v):
    xx = gl.sum(x * x, 1)
    vv = gl.sum(v * v, 1)
    xv = gl.sum(x * v, 1)
    s = 0.01 * gl.sqrt(gl.maximum(xx * (1.0 / 512.0), 1.e-30) /
                       gl.maximum(vv * (1.0 / 512.0), 1.e-30))
    dots = s * xv
    moved_sq = (s * s) * vv
    up = gl.rsqrt((xx + 2.0 * dots + moved_sq) * (1.0 / 512.0) + 1.1920928955078125e-7)
    down = gl.rsqrt((xx - 2.0 * dots + moved_sq) * (1.0 / 512.0) + 1.1920928955078125e-7)
    return (0.5 * (up + down))[:, None] * v + ((up - down) / (2.0 * s))[:, None] * x


@gluon.jit
def _descending_scan_tc_k(
    Blocks, Values, Gates, Previous, X0, Lambda, Chains56, GTop,
    AvAll, Av7Full,
    Mid, Writer46, M1Out, Partial, C5,
    N: gl.constexpr, BT: gl.constexpr,
    HAS_C5: gl.constexpr = False,
    USE_TC4: gl.constexpr = True,
    MIN_LAYER: gl.constexpr = 0,
    C5_START: gl.constexpr = 0, C5_END: gl.constexpr = 0,
    TC_MASK: gl.constexpr = 31,
    AV7_SAME: gl.constexpr = False,
    KEEP_B4_MLP: gl.constexpr = False,
    SKIP_VE1: gl.constexpr = False,
    B6_ATTN_OFF: gl.constexpr = False,
):
    layout: gl.constexpr = gl.BlockedLayout([1, 16], [1, 32], [BT, 1], [1, 0])
    tile = gl.program_id(0)
    t = tile * BT + gl.arange(0, BT, gl.SliceLayout(1, layout))
    d = gl.arange(0, 512, gl.SliceLayout(0, layout))
    off = t[:, None].to(gl.int64) * 512 + d[None, :]
    n512: gl.constexpr = N * 512
    x0 = gl.load(X0 + off, eviction_policy='evict_first').to(gl.float32)
    extra = gl.full((BT, 512), 0.0, gl.float32, layout)
    following = gl.load(GTop + off, eviction_policy='evict_first').to(gl.float32)
    if HAS_C5:
        c_follow = gl.full((BT, 512), 0.0, gl.float32, layout)
    tc_carry = gl.full((BT, 512), 0.0, gl.float32, layout)
    tc_w_prev = gl.full((BT, 512), 0.0, gl.float32, layout)
    count: gl.constexpr = N // BT

    for i in gl.static_range(7, MIN_LAYER - 1, -1):
        if (i == 3) or (i == 2):
            pass
        else:
            if (i > 0) and not (B6_ATTN_OFF and (i == 6)):
                bx = gl.load(Blocks[i] + off, eviction_policy='evict_first').to(gl.float32)
                bv = gl.load(Values[i - 1] + off, eviction_policy='evict_first').to(gl.float32)
                response = _response(bx, bv)
                if i % 2 == 1:
                    gate_row = Gates + ((i // 2) * N + t) * 33
                    front = gl.load(gate_row[:, None] + d[None, :], d[None, :] < 32, other=0.0)
                    radial = gl.load(gate_row + 32)
                    response += gl.where(d[None, :] < 32, front, bx * radial[:, None])
                native = response if i == 7 else (response + extra)
            else:
                if B6_ATTN_OFF and (i == 6):
                    bx = gl.load(Blocks[i] + off, eviction_policy='evict_first').to(gl.float32)
                native = extra

            address = i * n512 + off
            if i == 7:
                base_curr = following
                if (TC_MASK & 16) != 0:
                    av7u = gl.load(AvAll + 4 * n512 + off, eviction_policy='evict_first').to(gl.float32)
                    av7f = av7u if AV7_SAME else gl.load(Av7Full + off, eviction_policy='evict_first').to(gl.float32)
                    tc_here = av7f
                    gl.store(Mid + address, (base_curr + tc_here).to(gl.bfloat16), eviction_policy='evict_first')
                    tc_w_prev = av7f
                    tc_next_base = av7u
                else:
                    tc_here = gl.full((BT, 512), 0.0, gl.float32, layout)
                    gl.store(Mid + address, base_curr.to(gl.bfloat16), eviction_policy='evict_first')
                    tc_w_prev = tc_here
                    tc_next_base = tc_here
            else:
                if i == 1:
                    gain = gl.load(Lambda + 4).to(gl.float32)
                else:
                    gain = gl.load(Lambda + i + 1).to(gl.float32)
                if (i >= 5) and (TC_MASK != 31):
                    base_curr = gl.load(Chains56[i - 5] + off, eviction_policy='evict_first').to(gl.float32)
                else:
                    base_curr = following * gain

                if i == 6:
                    if (TC_MASK & 8) != 0:
                        av6u = gl.load(AvAll + 3 * n512 + off, eviction_policy='evict_first').to(gl.float32)
                        tc_here = tc_carry + av6u
                    else:
                        tc_here = tc_carry
                    tc_w_add = gain * tc_w_prev
                    tc_next_base = tc_here
                elif i == 5:
                    tc_top5 = tc_carry
                    if (TC_MASK & 4) != 0:
                        av5u = gl.load(AvAll + 2 * n512 + off, eviction_policy='evict_first').to(gl.float32)
                        tc_here = tc_top5 + av5u
                    else:
                        tc_here = tc_top5
                    tc_w_add = tc_top5
                    tc_next_base = tc_here if USE_TC4 else tc_top5
                    tc_w_prev = tc_here
                elif i == 4:
                    if USE_TC4 and ((TC_MASK & 2) != 0):
                        av4 = gl.load(AvAll + 1 * n512 + off, eviction_policy='evict_first').to(gl.float32)
                        tc_here = tc_carry + av4
                    else:
                        tc_here = tc_carry
                    tc_w_add = gain * tc_w_prev
                    tc_next_base = tc_here
                elif i == 1:
                    if (TC_MASK & 1) != 0:
                        av1 = gl.load(AvAll + 0 * n512 + off, eviction_policy='evict_first').to(gl.float32)
                        tc_here = tc_carry + av1
                    else:
                        tc_here = tc_carry
                    tc_next_base = tc_here
                else:
                    tc_here = tc_carry
                    tc_next_base = tc_here

                if i == 4:
                    tc_attn = tc_carry
                    extra_mlp = native
                else:
                    tc_attn = tc_here
                    extra_mlp = extra
                if HAS_C5 and (i <= 4):
                    c_out = c_follow * gain
                    if i == 1:
                        gl.store(M1Out + off, (base_curr + c_out + extra + tc_carry).to(gl.bfloat16), eviction_policy='evict_first')
                    gl.store(Mid + address, (base_curr + c_out + extra + tc_attn).to(gl.bfloat16), eviction_policy='evict_first')
                    if i >= 4:
                        gl.store(Writer46 + (i - 4) * n512 + off, ((following + c_follow) * gain + extra_mlp + tc_w_add).to(gl.bfloat16), eviction_policy='evict_first')
                    c_follow = c_out
                else:
                    if i == 1:
                        gl.store(M1Out + off, (base_curr + extra + tc_carry).to(gl.bfloat16), eviction_policy='evict_first')
                    if not (B6_ATTN_OFF and (i == 6)):
                        gl.store(Mid + address, (base_curr + extra + tc_attn).to(gl.bfloat16), eviction_policy='evict_first')
                    if i >= 4:
                        gl.store(Writer46 + (i - 4) * n512 + off, (following * gain + extra_mlp + tc_w_add).to(gl.bfloat16), eviction_policy='evict_first')
                if HAS_C5 and (i == 5):
                    if C5_END > 0:
                        in_c5 = (t >= C5_START) & (t < C5_END)
                        c5_t = gl.where(in_c5, t - C5_START, 0)
                        c5_off = c5_t[:, None].to(gl.int64) * 512 + d[None, :]
                        c_follow = gl.load(C5 + c5_off, mask=in_c5[:, None], other=0.0, eviction_policy='evict_first').to(gl.float32)
                    else:
                        c_follow = gl.load(C5 + off, eviction_policy='evict_first').to(gl.float32)

            following = base_curr
            if i == 0:
                prev = x0
            elif i == 4:
                # Blocks[3] is the mixed residual entering the logical MLP,
                # whereas Blocks[4] is its output and the attention input.
                prev = gl.load(Blocks[3] + off, eviction_policy='evict_first').to(gl.float32)
            else:
                small = gl.abs(gl.load(Lambda + i)) < 0.03125
                fallback = gl.load(Previous[i - 1] + off, small, other=0.0, eviction_policy='evict_first').to(gl.float32)
                prev = gl.where(small, fallback, bx)
            credit = (native + base_curr + c_follow + tc_here) if (HAS_C5 and (i <= 5)) else (native + base_curr + tc_here)
            p0 = gl.sum(gl.sum(credit * prev, 1), 0)
            p1 = gl.sum(gl.sum(credit * x0, 1), 0)
            gl.store(Partial + i * count + tile, p0)
            gl.store(Partial + (8 + i) * count + tile, p1)
            if (i == 4) and (MIN_LAYER == 0):
                lam_jump = gl.load(Lambda + 4).to(gl.float32)
                extra = lam_jump * native
                tc_carry = lam_jump * tc_next_base
            else:
                lam_i = gl.load(Lambda + i).to(gl.float32)
                extra = lam_i * native
                tc_carry = lam_i * tc_next_base
    if MIN_LAYER == 4:
        lam4 = gl.load(Lambda + 4).to(gl.float32)
        r23 = gl.load(Lambda + 2).to(gl.float32) * gl.load(Lambda + 3).to(gl.float32)
        b3_in = ((following + c_follow) * lam4) if HAS_C5 else (following * lam4)
        gl.store(M1Out + off, ((b3_in + extra + tc_carry) * r23).to(gl.bfloat16), eviction_policy='evict_first')
    elif (MIN_LAYER == 5) and (KEEP_B4_MLP or (not SKIP_VE1)):
        lam5 = gl.load(Lambda + 5).to(gl.float32)
        b4_in = ((following + c_follow) * lam5) if HAS_C5 else (following * lam5)
        c4 = b4_in + extra + tc_carry
        if KEEP_B4_MLP:
            gl.store(Writer46 + 0 * n512 + off, c4.to(gl.bfloat16), eviction_policy='evict_first')
        if not SKIP_VE1:
            r234 = gl.load(Lambda + 2).to(gl.float32) * gl.load(Lambda + 3).to(gl.float32) * gl.load(Lambda + 4).to(gl.float32)
            gl.store(M1Out + off, (c4 * r234).to(gl.bfloat16), eviction_policy='evict_first')


def run_tc(gates, blocks, values, lam, x0, outs, chains46, top, skip, av_all, av7_full,
           c5=None, use_tc4=True, min_layer: int = 0, c5_slice=None, tc_mask: int = 31,
           keep_b4_mlp: bool = False, skip_ve1: bool = False, b6_attn_off: bool = False):
    n = x0.shape[0]
    bt = 2 if n >= 16384 else 1
    count = n // bt
    mid_bf = torch.empty((8, n, 512), device=x0.device, dtype=torch.bfloat16)
    writer46_bf = torch.empty((3, n, 512), device=x0.device, dtype=torch.bfloat16)
    m1_bf = torch.empty((n, 512), device=x0.device, dtype=torch.bfloat16)
    partial = torch.empty((2, 8, count), device=x0.device, dtype=torch.float32)
    path = torch.empty((2, 8), device=x0.device, dtype=torch.float32)
    c56 = (chains46[1], chains46[2])
    _descending_scan_tc_k[(count,)](
        tuple(blocks), tuple(values), gates, tuple(outs[:7]), x0, lam, c56, top,
        av_all if av_all is not None else top, av7_full if av7_full is not None else top,
        mid_bf, writer46_bf, m1_bf, partial,
        c5 if c5 is not None else top,
        n, bt,
        HAS_C5=(c5 is not None),
        USE_TC4=use_tc4, MIN_LAYER=min_layer,
        C5_START=(c5_slice[0] if c5_slice is not None else 0),
        C5_END=(c5_slice[1] if c5_slice is not None else 0),
        TC_MASK=tc_mask,
        AV7_SAME=(av_all is not None and av7_full is not None and av7_full.data_ptr() == av_all[4].data_ptr()),
        KEEP_B4_MLP=(keep_b4_mlp and min_layer == 5),
        SKIP_VE1=(skip_ve1 and min_layer == 5),
        B6_ATTN_OFF=b6_attn_off,
        num_warps=bt, enable_fp_fusion=True)
    _reduce[(8,)](partial, path, lam, skip, count, triton.next_power_of_2(count), MIN_LAYER=min_layer,
                   num_warps=4, enable_fp_fusion=True)
    return (mid_bf, writer46_bf, m1_bf), path
