"""The Cut's four root credits (4, 5, 6 and the top) carried down the residual stream to each block and the embedding.

The blocks' credits also leave as the 8-bit (E4M3) operands of initial_hub.window_hubs and cut_mlp.hidden_credits_rms:
four slices, (4, tokens, 512), each token's row scaled by 448 / its maximum magnitude, and the eight blocks' fp32 row
scales, (8, tokens). Blocks 0 to 4 share root 4's slice, and the scales of blocks 0 to 3 carry the residual scalars."""
import torch
import triton
import triton.language as tl
import fwht


@triton.jit
def _embedding(Root4, Root5, Root6, Top, Residual, Skip, Input, Emb, Operand, OpScale,
               N: tl.constexpr, M: tl.constexpr, SIGMA: tl.constexpr):
    col = tl.arange(0, 512)
    row = tl.program_id(0) * 2 + tl.arange(0, 2)
    off = row[:, None] * 512 + col[None, :]
    mask = off < M
    seven = tl.load(Top + off, mask, 0.)
    six = tl.load(Root6 + off, mask, 0.)
    five = tl.load(Root5 + off, mask, 0.)
    four = tl.load(Root4 + off, mask, 0.)
    r4 = tl.load(Residual + 4)
    r3 = tl.load(Residual + 3)
    r2 = tl.load(Residual + 2)
    r1 = tl.load(Residual + 1)
    three = four * r4
    two = three * r3
    one = two * r2
    zero = one * r1
    layers = (zero, one, two, three, four, five, six, seven)
    embedding = tl.full((2, 512), 0., tl.float32)
    for i in tl.static_range(8):
        embedding += tl.load(Skip + i) * layers[i]
    embedding = embedding + tl.load(Residual) * zero

    am4 = tl.maximum(tl.max(tl.abs(four), 1), 1.0e-12)
    sc4 = am4 * (1.0 / 448.0)
    q4 = tl.minimum(tl.maximum(four * (448.0 / am4)[:, None], -448.0), 448.0).to(tl.float8e4nv)
    tl.store(Operand + off, q4, mask)
    r34 = r4 * r3
    r234 = r34 * r2
    r1234 = r234 * r1
    sc_low = (sc4 * r1234, sc4 * r234, sc4 * r34, sc4 * r4, sc4)
    for i in tl.static_range(5):
        tl.store(OpScale + i * N + row, sc_low[i])
    high = (five, six, seven)
    for j in tl.static_range(3):
        c = high[j]
        am = tl.maximum(tl.max(tl.abs(c), 1), 1.0e-12)
        q = tl.minimum(tl.maximum(c * (448.0 / am)[:, None], -448.0), 448.0).to(tl.float8e4nv)
        tl.store(Operand + (1 + j) * M + off, q, mask)
        tl.store(OpScale + (5 + j) * N + row, am * (1.0 / 448.0))

    x = tl.load(Input + off, mask, 0.).to(tl.float32)
    sq = tl.sum(x * x, 1)[:, None]
    dot = tl.sum(x * embedding, 1)[:, None]
    xh = fwht._butterfly(x, 2)
    gh = fwht._butterfly(embedding, 2)
    eps: tl.constexpr = 1.1920928955078125e-7
    step = SIGMA * tl.maximum(tl.sqrt(sq / 512.), 1.e-6)
    inv = tl.rsqrt(sq / 512. + eps)
    up_inv = tl.rsqrt((sq + 2. * step * xh + step * step * 512.) / 512. + eps)
    down_inv = tl.rsqrt((sq - 2. * step * xh + step * step * 512.) / 512. + eps)
    up = step * gh * up_inv + dot * (up_inv - inv)
    down = -step * gh * down_inv + dot * (down_inv - inv)
    embedding = fwht._butterfly((up - down) / (2. * step), 2) / 512.
    tl.store(Emb + off, embedding, mask)


def embed(roots, residual, skip, x, sigma):
    n, d = x.shape
    emb = torch.empty_like(roots[4])
    operands_e4 = x.new_empty((4, n, d), dtype=torch.float8_e4m3fn)
    op_scales = x.new_empty((8, n), dtype=torch.float32)
    _embedding[(n // 2,)](roots[4], roots[5], roots[6], roots[7], residual, skip, x, emb,
        operands_e4, op_scales, n, n * d, sigma, num_warps=2, enable_fp_fusion=False)
    return emb, (operands_e4, op_scales)
