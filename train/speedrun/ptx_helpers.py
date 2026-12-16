"""Shared Hopper inline-PTX and Gluon primitives used across replay and attention kernels."""
from triton.experimental import gluon
from triton.experimental.gluon import language as gl


@gluon.jit
def _bf16(x):
    """x.to(bfloat16) as packed cvt.rn.bf16x2.f32."""
    return gl.inline_asm_elementwise(
        "cvt.rn.bf16x2.f32 $0, $2, $1;",
        "=r,r,r",
        [x],
        dtype=gl.bfloat16,
        is_pure=True,
        pack=2,
    )


@gluon.jit
def _cap(z):
    """15 * tanh(z / 15) via single-cycle Hopper SFU PTX tanh.approx.f32."""
    return 15.0 * gl.inline_asm_elementwise(
        "tanh.approx.f32 $0, $1;",
        "=f,f",
        [z * (1.0 / 15.0)],
        dtype=gl.float32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def _rcp_approx(x):
    return gl.inline_asm_elementwise(
        "rcp.approx.ftz.f32 $0, $1;",
        "=f,f",
        [x],
        dtype=gl.float32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def _e4m3x2_to_f16x2(bits_bf16):
    u16 = bits_bf16.to(gl.uint16, bitcast=True)
    return gl.inline_asm_elementwise(
        "cvt.rn.f16x2.e4m3x2 $0, $1;",
        "=r,h",
        [u16],
        dtype=gl.uint32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def _f16x2_lo(h2):
    return gl.inline_asm_elementwise(
        "{ .reg .b16 h0, h1; mov.b32 {h0, h1}, $1; cvt.f32.f16 $0, h0; }",
        "=f,r",
        [h2],
        dtype=gl.float32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def _f16x2_hi(h2):
    return gl.inline_asm_elementwise(
        "{ .reg .b16 h0, h1; mov.b32 {h0, h1}, $1; cvt.f32.f16 $0, h1; }",
        "=f,r",
        [h2],
        dtype=gl.float32,
        is_pure=True,
        pack=1,
    )


@gluon.jit
def _split2(x, N: gl.constexpr):
    return gl.split(gl.permute(gl.reshape(x, [64, 2, N // 2]), (0, 2, 1)))


@gluon.jit
def _extract_s04_fast(accr, row_layout: gl.constexpr):
    """Extract 4 adjacent pair sums (0+1, 2+3, 4+5, 6+7) from [64, 8] accr using thread-local split+add."""
    hi, lo = gl.split(gl.reshape(accr, [64, 4, 2]))
    p4 = hi + lo
    c4 = gl.arange(0, 4, gl.SliceLayout(0, p4.type.layout))
    s0 = gl.convert_layout(gl.sum(gl.where((c4 == 0)[None, :], p4, 0.0), 1), row_layout)
    s2 = gl.convert_layout(gl.sum(gl.where((c4 == 1)[None, :], p4, 0.0), 1), row_layout)
    s3 = gl.convert_layout(gl.sum(gl.where((c4 == 2)[None, :], p4, 0.0), 1), row_layout)
    s4 = gl.convert_layout(gl.sum(gl.where((c4 == 3)[None, :], p4, 0.0), 1), row_layout)
    return s0, s2, s3, s4


@gluon.jit
def _fma_dot_local_32(a, b):
    """Chained 4-way thread-local [64, 32] -> [64, 8] FMA dot accumulator (zero shuffles)."""
    a0, a1 = _split2(a, 32)
    b0, b1 = _split2(b, 32)
    c0, c1 = _split2(a0, 16)
    c2, c3 = _split2(a1, 16)
    d0, d1 = _split2(b0, 16)
    d2, d3 = _split2(b1, 16)
    acc = c0 * d0
    acc = acc + c1 * d1
    acc = acc + c2 * d2
    acc = acc + c3 * d3
    return acc


@gluon.jit
def _fma_dot_local_acc_32(a, b, acc):
    """Accumulate thread-local [64, 32] dot a*b into existing [64, 8] accumulator via fused FMAs."""
    a0, a1 = _split2(a, 32)
    b0, b1 = _split2(b, 32)
    c0, c1 = _split2(a0, 16)
    c2, c3 = _split2(a1, 16)
    d0, d1 = _split2(b0, 16)
    d2, d3 = _split2(b1, 16)
    acc = acc + c0 * d0
    acc = acc + c1 * d1
    acc = acc + c2 * d2
    acc = acc + c3 * d3
    return acc
