"""Pieces of the Gluon (Hopper) chain kernel in visit_chain3.py: the cp.async issue of routed rows, a gate's sums and
the routed change, the readout's sums, and split_parts, which splits vectors into bf16 parts for the tensor
cores ahead of the kernel. The packed bf16 conversions (_bf16, _rbf16) also serve the other Gluon kernels.
"""
import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import (
    async_copy as cp, warpgroup_mma_init, warpgroup_mma_wait)

EPS = torch.finfo(torch.float32).eps

# _bf16 / _rbf16: packed fp32 -> bf16 conversions (cvt.rn.bf16x2.f32) where ptxas emits scalar F2F; bitwise
# TC (chain3): dot products on the tensor cores: the gates of blocks fed from shared memory take d . x as a
# wgmma against x in 3 bf16 parts (8-row B tiles; x's sum of squares per token from the host), the readout its four
# linear moments against xl / target / mu / nu in 2 bf16 parts (|residual| <= 2^-17); squares stay on the FMA pipes.
# Not bitwise (fp32 order, the 2-part split).


@gluon.jit
def _issue_rows(buf, rows, cols, c0):
    cp.async_copy_global_to_shared(buf, rows[:, None] + (c0 + cols)[None, :])
    cp.commit_group()


@gluon.jit
def _gate_done(sq_x, dots, moved_sq, mma1: gl.constexpr):
    """The norm sums per row, in the gate accumulator's row layout."""
    rows: gl.constexpr = gl.SliceLayout(1, mma1)
    return gl.convert_layout(sq_x, rows), gl.convert_layout(dots, rows), gl.convert_layout(moved_sq, rows)


@gluon.jit
def _bf16(x):
    """x.to(bfloat16) as packed cvt.rn.bf16x2.f32 (bitwise the same; ptxas emits a scalar F2F per element, on the
    quarter-rate XU pipe, where the result goes straight back to fp32)."""
    return gl.inline_asm_elementwise("cvt.rn.bf16x2.f32 $0, $2, $1;", "=r,r,r", [x], dtype=gl.bfloat16, is_pure=True,
      pack=2)


@gluon.jit
def _rbf16(x):
    """x.to(bfloat16).to(float32) (bitwise): one packed cvt.rn.bf16x2.f32 and two bit ops per pair."""
    return gl.inline_asm_elementwise(
      "{ .reg .b32 t; cvt.rn.bf16x2.f32 t, $3, $2; shl.b32 $0, t, 16; and.b32 $1, t, 0xffff0000; }",
      "=r,=r,r,r", [x], dtype=gl.float32, is_pure=True, pack=2)


@gluon.jit
def _change(acc, sq_x, dots, moved_sq, h, D: gl.constexpr, EPSILON: gl.constexpr, mma1: gl.constexpr,
    mma2: gl.constexpr):
    """The routed MLP's change relu(h + dh)^2 - relu(h)^2 as the output GEMM's register A operand."""
    inv0 = gl.rsqrt(sq_x / D + EPSILON)
    inv_moved = gl.rsqrt((sq_x + 2 * dots + moved_sq) / D + EPSILON)
    inv = gl.convert_layout(inv_moved, gl.SliceLayout(1, mma1))
    ratio = gl.convert_layout(inv_moved / inv0 - 1, gl.SliceLayout(1, mma1))
    dh = inv[:, None] * _rbf16(acc) + ratio[:, None] * h[None, :]
    up = gl.maximum(h[None, :] + dh, 0)
    down = gl.maximum(h[None, :], 0)
    change = _bf16((up - down) * (up + down))
    return gl.convert_layout(change, gl.DotOperandLayout(operand_index=0, parent=mma2, k_width=2))


@gluon.jit
def _row_done(part, mma2: gl.constexpr):
    return gl.convert_layout(gl.sum(part, 1), gl.SliceLayout(1, mma2))


@gluon.jit
def _row_sum(t, BM: gl.constexpr, BK: gl.constexpr):
    """Per-thread partials of an accumulator-layout chunk's row sums: column 8 g + k of a thread's rows sits in its
    registers for all 8 g, so summing over g needs no shuffles (reduced once per tile)."""
    return gl.sum(gl.reshape(t, [BM, 8, BK // 8]), 1)


@triton.jit
def _parts_kernel(XM, XB, V0, V1, V2, V3, XPM, SQM, XPB, SQB, VP, D: tl.constexpr):
    """XPM, XPB (n, 8, D) bf16: x_m and x_b, each as 3 bf16 parts (rows 0-2; the parts sum to the vector to the
    split's precision), other rows zero, with their sums of squares in SQM, SQB (n,); VP (n, 8, D) bf16: the four
    readout vectors, each as 2 bf16 parts (rows 2 s, 2 s + 1)."""
    t = tl.program_id(0).to(tl.int64)
    cols = tl.arange(0, D)
    z = tl.zeros([D], tl.bfloat16)
    xm = tl.load(XM + t * D + cols)
    tl.store(SQM + t, tl.sum(xm * xm, 0))
    om = XPM + t * 8 * D + cols
    for q in tl.static_range(3):
        p = xm.to(tl.bfloat16)
        tl.store(om + q * D, p)
        xm = xm - p.to(tl.float32)
    for k in tl.static_range(3, 8):
        tl.store(om + k * D, z)
    xb = tl.load(XB + t * D + cols)
    tl.store(SQB + t, tl.sum(xb * xb, 0))
    ob = XPB + t * 8 * D + cols
    for q in tl.static_range(3):
        p = xb.to(tl.bfloat16)
        tl.store(ob + q * D, p)
        xb = xb - p.to(tl.float32)
    for k in tl.static_range(3, 8):
        tl.store(ob + k * D, z)
    ov = VP + t * 8 * D + cols
    for s in tl.static_range(4):
        if s == 0:
            v = tl.load(V0 + t * D + cols)
        elif s == 1:
            v = tl.load(V1 + t * D + cols)
        elif s == 2:
            v = tl.load(V2 + t * D + cols)
        else:
            v = tl.load(V3 + t * D + cols)
        p0 = v.to(tl.bfloat16)
        tl.store(ov + (2 * s) * D, p0)
        tl.store(ov + (2 * s + 1) * D, (v - p0.to(tl.float32)).to(tl.bfloat16))


def split_parts(x_m, x_b, xl, target, mu, nu):
    """The bf16 parts of blocks M's and B's inputs and of the four readout vectors, and the inputs' sums of squares
    (_parts_kernel): (xpm, sqm, xpb, sqb, vp)."""
    f32 = lambda z: z.float().contiguous()
    x_m, x_b, xl, target, mu, nu = (f32(z) for z in (x_m, x_b, xl, target, mu, nu))
    n, d = x_m.shape
    dev = x_m.device
    xpm = torch.empty((n, 8, d), device=dev, dtype=torch.bfloat16)
    xpb = torch.empty((n, 8, d), device=dev, dtype=torch.bfloat16)
    vp = torch.empty((n, 8, d), device=dev, dtype=torch.bfloat16)
    sqm = torch.empty((n,), device=dev, dtype=torch.float32)
    sqb = torch.empty((n,), device=dev, dtype=torch.float32)
    _parts_kernel[(n,)](x_m, x_b, xl, target, mu, nu, xpm, sqm, xpb, sqb, vp, d, num_warps=4)
    return xpm, sqm, xpb, sqb, vp


@gluon.jit
def _rows_issue(buf, Src, token, pred, D: gl.constexpr, BK: gl.constexpr, num_warps: gl.constexpr):
    """cp.async of the token's (8, D) bf16 parts into buf [D // BK * 8, BK] (chunk c's 8 rows at 8 c), no commit."""
    lay: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [num_warps, 1], [1, 0])
    rows = gl.arange(0, D // BK * 8, gl.SliceLayout(1, lay))
    cols = gl.arange(0, BK, gl.SliceLayout(0, lay))
    off = token.to(gl.int64) * 8 * D + ((rows % 8) * D + (rows // 8) * BK)[:, None] + cols[None, :]
    cp.async_copy_global_to_shared(buf, Src + off, mask=(cols < BK)[None, :] & pred)


@gluon.jit
def _gate_tc_init(BM: gl.constexpr, BK: gl.constexpr, R: gl.constexpr, s_layout: gl.constexpr, mma1: gl.constexpr,
    mmax: gl.constexpr):
    """Zero gate accumulators (routes, x parts), per-thread partial sums of d^2 and h."""
    acc = warpgroup_mma_init(gl.zeros([BM, R], gl.float32, mma1))
    accx = warpgroup_mma_init(gl.zeros([BM, 8], gl.float32, mmax))
    part = gl.sum(gl.reshape(gl.zeros([BM, BK], gl.float32, s_layout), [BM, BK // 8, 8]), 2)
    return acc, accx, part, gl.zeros([R], gl.float32, gl.SliceLayout(0, mma1))


@gluon.jit
def _gate_tc_done(acc, accx, moved_sq, sq, mma1: gl.constexpr, mmax: gl.constexpr):
    """The gate (acc, sq_x, dots, moved_sq), sums per row in the accumulator's row layout; dots: x parts 0-2."""
    acc, accx = warpgroup_mma_wait(0, deps=[acc, accx])
    rows: gl.constexpr = gl.SliceLayout(1, mma1)
    cx = gl.arange(0, 8, gl.SliceLayout(0, mmax))
    dots = gl.convert_layout(gl.sum(gl.where((cx < 3)[None, :], accx, 0.0), 1), rows)
    moved_sq = gl.convert_layout(gl.sum(moved_sq, 1), rows)
    return acc, dots * 0.0 + sq, dots, moved_sq


@gluon.jit
def _readout_tc_done(accr, s1, mma2: gl.constexpr, mmax: gl.constexpr):
    """(s0, s1, s2, s3, s4) per row in mma2's row layout from the readout accumulator and the squares' sum."""
    rows: gl.constexpr = gl.SliceLayout(1, mma2)
    pr = gl.arange(0, 8, gl.SliceLayout(0, mmax)) // 2
    s0 = gl.convert_layout(gl.sum(gl.where((pr == 0)[None, :], accr, 0.0), 1), rows)
    s2 = gl.convert_layout(gl.sum(gl.where((pr == 1)[None, :], accr, 0.0), 1), rows)
    s3 = gl.convert_layout(gl.sum(gl.where((pr == 2)[None, :], accr, 0.0), 1), rows)
    s4 = gl.convert_layout(gl.sum(gl.where((pr == 3)[None, :], accr, 0.0), 1), rows)
    s1 = _row_done(s1, mma2)
    return s0, s1, s2, s3, s4
