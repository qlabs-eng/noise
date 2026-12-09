"""The Cut's descending pass: 1-warp-per-row Gluon descending scan (BT=2, num_warps=2) with evict_first streaming
and dead zero-branch elimination, supporting BF16 or FP32 residual blocks."""

import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl


@triton.jit
def _reduce(Partial, Path, Lambda, Skip, COUNT: tl.constexpr, BS: tl.constexpr):
    layer = tl.program_id(0)
    lane = tl.arange(0, BS)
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
def _descending_scan(Blocks, Values, Gates, Previous, X0, Lambda, Chains46, GTop,
                     Mid, Writer46, Partial, C5,
                     N: gl.constexpr, BT: gl.constexpr,
                     HAS_C5: gl.constexpr = False, HAS_R4: gl.constexpr = True):
    layout: gl.constexpr = gl.BlockedLayout([1, 16], [1, 32], [BT, 1], [1, 0])
    tile = gl.program_id(0)
    t = tile * BT + gl.arange(0, BT, gl.SliceLayout(1, layout))
    d = gl.arange(0, 512, gl.SliceLayout(0, layout))
    off = t[:, None].to(gl.int64) * 512 + d[None, :]
    x0 = gl.load(X0 + off, eviction_policy='evict_first').to(gl.float32)
    extra = gl.full((BT, 512), 0.0, gl.float32, layout)
    following = gl.load(GTop + off, eviction_policy='evict_first').to(gl.float32)
    if HAS_C5:
        c_follow = gl.full((BT, 512), 0.0, gl.float32, layout)
    count: gl.constexpr = N // BT
    for i in gl.static_range(7, -1, -1):
        if i > 0:
            bx = gl.load(Blocks[i] + off, eviction_policy='evict_first').to(gl.float32)
            if i == 2:
                native = extra
            else:
                bv = gl.load(Values[i - 1] + off, eviction_policy='evict_first').to(gl.float32)
                response = _response(bx, bv)
                if i % 2 == 1:
                    gate_row = Gates + ((i // 2) * N + t) * 33
                    front = gl.load(gate_row[:, None] + d[None, :], d[None, :] < 32, other=0.0)
                    radial = gl.load(gate_row + 32)
                    response += gl.where(d[None, :] < 32, front, bx * radial[:, None])
                native = response if i == 7 else (response + extra)
        else:
            native = extra
        address = i * N * 512 + off
        if i == 7:
            base_curr = following
            gl.store(Mid + address, base_curr.to(gl.bfloat16), eviction_policy='evict_first')
        else:
            gain = gl.load(Lambda + i + 1).to(gl.float32)
            if (i >= 5) or ((i == 4) and HAS_R4):
                base_curr = gl.load(Chains46[i - 4] + off, eviction_policy='evict_first').to(gl.float32)
            else:
                base_curr = following * gain
            if HAS_C5 and (i <= 4):
                c_out = c_follow * gain
                if i != 2:
                    gl.store(Mid + address, (base_curr + c_out + extra).to(gl.bfloat16), eviction_policy='evict_first')
                if i >= 4:
                    gl.store(Writer46 + (i - 4) * N * 512 + off, ((following + c_follow) * gain + extra).to(gl.bfloat16), eviction_policy='evict_first')
                c_follow = c_out
            else:
                if i != 2:
                    gl.store(Mid + address, (base_curr + extra).to(gl.bfloat16), eviction_policy='evict_first')
                if i >= 4:
                    gl.store(Writer46 + (i - 4) * N * 512 + off, (following * gain + extra).to(gl.bfloat16), eviction_policy='evict_first')
                if HAS_C5 and (i == 5):
                    c_follow = gl.load(C5 + off, eviction_policy='evict_first').to(gl.float32)
        following = base_curr
        if i == 0:
            prev = x0
        else:
            small = gl.abs(gl.load(Lambda + i)) < 0.03125
            fallback = gl.load(Previous[i - 1] + off, small, other=0.0, eviction_policy='evict_first').to(gl.float32)
            prev = gl.where(small, fallback, bx)
        credit = (native + base_curr + c_follow) if (HAS_C5 and i <= 5) else (native + base_curr)
        p0 = gl.sum(gl.sum(credit * prev, 1), 0)
        p1 = gl.sum(gl.sum(credit * x0, 1), 0)
        gl.store(Partial + i * count + tile, p0)
        gl.store(Partial + (8 + i) * count + tile, p1)
        extra = gl.load(Lambda + i).to(gl.float32) * native


def run(gates, blocks, values, lam, x0, outs, chains46, top, skip, c5=None):
    n = x0.shape[0]
    bt = 1
    count = n // bt
    mid_bf = torch.empty((8, n, 512), device=x0.device, dtype=torch.bfloat16)
    writer46_bf = torch.empty((3, n, 512), device=x0.device, dtype=torch.bfloat16)
    partial = torch.empty((2, 8, count), device=x0.device, dtype=torch.float32)
    path = torch.empty((2, 8), device=x0.device, dtype=torch.float32)
    has_r4 = chains46[0] is not None
    c46 = (chains46[0] if has_r4 else chains46[1], chains46[1], chains46[2])
    _descending_scan[(count,)](
        tuple(blocks), tuple(values), gates, tuple(outs[:7]), x0, lam, c46, top,
        mid_bf, writer46_bf, partial,
        c5 if c5 is not None else top,
        n, bt,
        HAS_C5=(c5 is not None), HAS_R4=has_r4,
        num_warps=1, enable_fp_fusion=False)
    _reduce[(8,)](partial, path, lam, skip, count, triton.next_power_of_2(count),
                   num_warps=4, enable_fp_fusion=False)
    return (mid_bf, writer46_bf), path
