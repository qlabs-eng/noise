"""The 512-point Walsh-Hadamard transform that the Triton kernels share."""
import triton
import triton.language as tl


@triton.jit
def _butterfly(v, BR: tl.constexpr):
    """The unnormalised 512-point transform of each of v's BR rows, in registers."""
    for _ in tl.static_range(9):
        a, b = tl.split(tl.reshape(v, (BR, 256, 2)))
        v = tl.trans(tl.join(a + b, a - b), (0, 2, 1))
    return tl.reshape(v, (BR, 512))
