"""The Cut's descending pass: finite RMS value responses and the linear descending residual scan, which leaves the
writers' credit operands and the residual scalars' path sums. Blocks 4 to 7 take the chain's credits; below block 4
the credit is carried down by the residual scalars. Mid holds the attention writers' operands and Writer46 the MLP
writers' of blocks 4 to 6 (the other blocks' equal Mid's)."""

import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl


@triton.jit
def _reduce(Partial, Path, COUNT: tl.constexpr, BS: tl.constexpr):
    a = tl.arange(0, BS)
    x = tl.load(Partial + tl.program_id(0) * COUNT + a, a < COUNT, other=0)
    tl.store(Path + tl.program_id(0), tl.sum(x, 0))


@gluon.jit
def _response(x, v):
    """The credit v taken through x's RMS norm by a two-sided finite move of 0.01 rms(x) / rms(v) along v."""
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
                     Mid, Writer46, Partial, GATED: gl.constexpr,
                     N: gl.constexpr, BT: gl.constexpr):
    layout: gl.constexpr = gl.BlockedLayout([1, 16], [1, 32], [4, 1], [1, 0])
    tile = gl.program_id(0)
    t = tile * BT + gl.arange(0, BT, gl.SliceLayout(1, layout))
    off = t[:, None] * 512 + gl.arange(0, 512, gl.SliceLayout(0, layout))[None, :]
    ok = t[:, None] < N
    x0 = gl.load(X0 + off, ok, other=0).to(gl.float32)
    extra = gl.full((BT, 512), 0, gl.float32, layout)
    following = gl.load(GTop + off, ok, other=0).to(gl.float32)
    count: gl.constexpr = triton.cdiv(N, BT)
    for i in gl.static_range(7, -1, -1):
        bx = gl.load(Blocks[i] + off, ok, other=0).to(gl.float32)
        bv = gl.load(Values[i] + off, ok, other=0).to(gl.float32)
        response = _response(bx, bv)
        if GATED[i]:
            response = response + gl.load(Gates[i] + off, ok, other=0).to(gl.float32)
        native = response + extra
        address = i * N * 512 + off
        if i == 7:
            current = following
            gl.store(Mid + address, current.to(gl.bfloat16), ok)
        else:
            gain = gl.load(Lambda + i + 1)
            if i >= 4:
                current = gl.load(Chains46[i - 4] + off, ok, other=0)
            else:
                current = following * gain
            gl.store(Mid + address, (current + extra).to(gl.bfloat16), ok)
            if i >= 4:
                gl.store(Writer46 + (i - 4) * N * 512 + off, (following * gain + extra).to(gl.bfloat16), ok)
        following = current
        if i == 0:
            prev = x0
        else:
            prev = gl.load(Previous[i - 1] + off, ok, other=0).to(gl.float32)
        credit = native + current
        p0 = gl.sum(gl.sum(gl.where(ok, credit * prev, 0.), 1), 0)
        p1 = gl.sum(gl.sum(gl.where(ok, credit * x0, 0.), 1), 0)
        gl.store(Partial + i * count + tile, p0)
        gl.store(Partial + (8 + i) * count + tile, p1)
        extra = gl.load(Lambda + i).to(gl.float32) * native


def run(gates, blocks, values, lam, x0, outs, chains46, top):
    n = x0.shape[0]
    mid_bf = torch.empty((8, n, 512), device=x0.device, dtype=torch.bfloat16)
    writer46_bf = torch.empty((3, n, 512), device=x0.device, dtype=torch.bfloat16)
    bt = 4
    count = triton.cdiv(n, bt)
    partial = torch.empty((2, 8, count), device=x0.device, dtype=torch.float32)
    path = torch.empty((2, 8), device=x0.device, dtype=torch.float32)
    flags = tuple(g is not None for g in gates)
    gate_ptrs = tuple(g if g is not None else outs[0] for g in gates)
    _descending_scan[(count,)](
        tuple(blocks), tuple(values), gate_ptrs, tuple(outs[:7]), x0, lam, tuple(chains46), top,
        mid_bf, writer46_bf, partial, flags, n, bt, num_warps=4, enable_fp_fusion=True)
    _reduce[(16,)](partial, path, count, triton.next_power_of_2(count),
                   num_warps=4, enable_fp_fusion=False)
    return (mid_bf, writer46_bf), path
