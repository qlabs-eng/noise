"""The Cut's normalized value gates at two-sided moves along 32 rotated coordinate pairs
and the unit direction of the remaining 480 channels. The move is 0.01 of the input's
Euclidean length (RMS floored at 1e-6). Uses PTX tanh.approx.f32."""
import triton
import triton.language as tl


@triton.jit
def _pick(ptrs, slot):
    out = ptrs[0]
    for i in tl.static_range(1, 4):
        out = tl.where(slot == i, ptrs[i], out)
    return out


@triton.jit
def _tanh(value):
    return tl.inline_asm_elementwise('tanh.approx.f32 $0, $1;', '=r,r', [value], tl.float32, True, 1)


@triton.jit
def _packed(Blocks, Weights, Dots, Squares, Out, N: tl.constexpr, BT: tl.constexpr):
    slot = tl.program_id(1)
    token = tl.program_id(0) * BT + tl.arange(0, BT)
    row = slot * N + token
    X, W = _pick(Blocks, slot), _pick(Weights, slot)
    pair = tl.arange(0, 16)
    first = tl.load(X + token[:, None] * 512 + pair[None, :]).to(tl.float32)
    second = tl.load(X + token[:, None] * 512 + pair[None, :] + 16).to(tl.float32)
    sq = tl.load(Squares + 2 * slot * N + token)
    tail = tl.sqrt(tl.load(Squares + (2 * slot + 1) * N + token))
    radius = 0.01 * 512**0.5 * tl.maximum(tl.sqrt(sq), 1.0e-6)
    factor = 2.0 * radius * (1.0 / 512.0)
    moved = sq + radius * radius * (1.0 / 512.0) + 1.1920928955078125e-7
    tail_plus = 0.5 * tl.rsqrt(moved + factor * tail)
    tail_minus = 0.5 * tl.rsqrt(moved - factor * tail)
    u: tl.constexpr = 0.7071067811865476
    projected = u * (first + second)
    other_shift = (u * factor)[:, None] * (first - second)
    other_plus = 0.5 * tl.rsqrt(moved[:, None] + other_shift)
    other_minus = 0.5 * tl.rsqrt(moved[:, None] - other_shift)
    other_sum = tl.full((BT, 16), 0.0, tl.float32)
    shift = factor[:, None] * projected
    norm_plus = 0.5 * tl.rsqrt(moved[:, None] + shift)
    norm_minus = 0.5 * tl.rsqrt(moved[:, None] - shift)
    response = tl.full((BT, 16), 0.0, tl.float32)
    tail_response = tl.full((BT,), 0.0, tl.float32)
    for head in tl.static_range(8):
        wa = tl.load(W + head * 32 + pair).to(tl.float32)
        wb = tl.load(W + head * 32 + pair + 16).to(tl.float32)
        base = tl.sum(first * wa[None, :] + second * wb[None, :], 1)
        credit = tl.load(Dots + row * 8 + head)
        delta = radius[:, None] * (u * (wa + wb))[None, :]
        other_delta = radius[:, None] * (u * (wa - wb))[None, :]
        other_sum += credit[:, None] * (
            _tanh((base[:, None] + other_delta) * other_plus)
            - _tanh((base[:, None] - other_delta) * other_minus)
        )
        response += credit[:, None] * (
            _tanh((base[:, None] + delta) * norm_plus)
            - _tanh((base[:, None] - delta) * norm_minus)
        )
        tail_response += credit * (_tanh(base * tail_plus) - _tanh(base * tail_minus))
    low = (response + other_sum) * (0.5 * u / radius)[:, None]
    high = (response - other_sum) * (0.5 * u / radius)[:, None]
    pos = Out + row[:, None] * 33 + pair[None, :]
    tl.store(pos, low)
    tl.store(pos + 16, high)
    tl.store(Out + row * 33 + 32, tail_response * (0.5 / radius) / tl.maximum(tail, 1.0e-20))


def probe_gate_inputs(blocks, weights, dots, squares):
    n = dots.numel() // 32
    out = dots.new_empty((4, n, 33))
    bt, nw = (16, 4) if n <= 4096 else (8, 1)
    _packed[(n // bt, 4)](tuple(blocks), tuple(weights), dots, squares, out, n, bt, num_warps=nw, enable_fp_fusion=True)
    return out
