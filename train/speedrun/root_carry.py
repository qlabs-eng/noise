"""The Cut's four root credits (4, 5, 6 and the top) carried down the residual stream to each block and the embedding,
extended with fused cross-token credit at block 5 (which enters blk_5 before Attn_5 and feeds block 4's MLP and
blocks 0..4's attentions, MLPs, and wte without entering Attn_5 or blocks 6..7)."""
import torch
import triton
import triton.language as tl
import fwht


@triton.jit
def _embedding(Root4, Root5, Root6, Top, Residual, Skip, Input, Emb, Operand, OpScale,
               N: tl.constexpr, M: tl.constexpr, SIGMA: tl.constexpr, R4_FROM_R5: tl.constexpr = False):
    col = tl.arange(0, 512)
    row = tl.program_id(0) + tl.arange(0, 1)
    off = row[:, None] * 512 + col[None, :]
    mask = off < M

    r0 = tl.load(Residual + 0)
    r1 = tl.load(Residual + 1)
    r2 = tl.load(Residual + 2)
    r3 = tl.load(Residual + 3)
    r4 = tl.load(Residual + 4)
    r34 = r4 * r3
    r234 = r34 * r2
    r1234 = r234 * r1
    s0 = tl.load(Skip + 0)
    s1 = tl.load(Skip + 1)
    s2 = tl.load(Skip + 2)
    s3 = tl.load(Skip + 3)
    s4 = tl.load(Skip + 4)
    coeff4 = (s0 + r0) * r1234 + s1 * r234 + s2 * r34 + s3 * r4 + s4

    five = tl.load(Root5 + off, mask, 0., eviction_policy='evict_first').to(tl.float32)
    am5 = tl.maximum(tl.max(tl.abs(five), 1), 1.0e-12)
    tl.store(Operand + 1 * M + off, tl.minimum(tl.maximum(five * (448.0 / am5)[:, None], -448.0), 448.0).to(tl.float8e4nv), mask)
    tl.store(OpScale + 5 * N + row, am5 * (1.0 / 448.0))
    embedding = tl.load(Skip + 5) * five

    if R4_FROM_R5:
        four = five * tl.load(Residual + 5)
    else:
        four = tl.load(Root4 + off, mask, 0., eviction_policy='evict_first').to(tl.float32)
    am4 = tl.maximum(tl.max(tl.abs(four), 1), 1.0e-12)
    sc4 = am4 * (1.0 / 448.0)
    tl.store(Operand + off, tl.minimum(tl.maximum(four * (448.0 / am4)[:, None], -448.0), 448.0).to(tl.float8e4nv), mask)
    tl.store(OpScale + 0 * N + row, sc4 * r1234)
    tl.store(OpScale + 1 * N + row, sc4 * r234)
    tl.store(OpScale + 2 * N + row, sc4 * r34)
    tl.store(OpScale + 3 * N + row, sc4 * r4)
    tl.store(OpScale + 4 * N + row, sc4)
    embedding += coeff4 * four

    six = tl.load(Root6 + off, mask, 0., eviction_policy='evict_first').to(tl.float32)
    am6 = tl.maximum(tl.max(tl.abs(six), 1), 1.0e-12)
    tl.store(Operand + 2 * M + off, tl.minimum(tl.maximum(six * (448.0 / am6)[:, None], -448.0), 448.0).to(tl.float8e4nv), mask)
    tl.store(OpScale + 6 * N + row, am6 * (1.0 / 448.0))
    embedding += tl.load(Skip + 6) * six

    seven = tl.load(Top + off, mask, 0., eviction_policy='evict_first').to(tl.float32)
    am7 = tl.maximum(tl.max(tl.abs(seven), 1), 1.0e-12)
    tl.store(Operand + 3 * M + off, tl.minimum(tl.maximum(seven * (448.0 / am7)[:, None], -448.0), 448.0).to(tl.float8e4nv), mask)
    tl.store(OpScale + 7 * N + row, am7 * (1.0 / 448.0))
    embedding += tl.load(Skip + 7) * seven

    x = tl.load(Input + off, mask, 0., eviction_policy='evict_first').to(tl.float32)
    sq = tl.sum(x * x, 1)[:, None]
    dot = tl.sum(x * embedding, 1)[:, None]
    xh = fwht._butterfly(x, 1)
    gh = fwht._butterfly(embedding, 1)
    eps: tl.constexpr = 1.1920928955078125e-7
    step = SIGMA * tl.maximum(tl.sqrt(sq / 512.), 1.e-6)
    inv = tl.rsqrt(sq / 512. + eps)
    up_inv = tl.rsqrt((sq + 2. * step * xh + step * step * 512.) / 512. + eps)
    down_inv = tl.rsqrt((sq - 2. * step * xh + step * step * 512.) / 512. + eps)
    up = step * gh * up_inv + dot * (up_inv - inv)
    down = -step * gh * down_inv + dot * (down_inv - inv)
    embedding = fwht._butterfly((up - down) / (2. * step), 1) / 512.
    tl.store(Emb + off, embedding, mask)


@triton.jit
def _embedding_cross_fused(
    Root4, Root5, Root6, Top, C5, Residual, Skip, Input, Emb,
    AttnOp, AttnScale, MlpOp, MlpScale,
    N: tl.constexpr, M: tl.constexpr, SIGMA: tl.constexpr,
    R4_FROM_R5: tl.constexpr = False,
):
    """Fused block-5 cross-credit residual chain + E4M3 packing for Attention/MLP + wte finite-RMSNorm credit."""
    col = tl.arange(0, 512)
    row = tl.program_id(0) + tl.arange(0, 1)
    off = row[:, None] * 512 + col[None, :]
    mask = off < M

    r0 = tl.load(Residual + 0)
    r1 = tl.load(Residual + 1)
    r2 = tl.load(Residual + 2)
    r3 = tl.load(Residual + 3)
    r4 = tl.load(Residual + 4)
    r5 = tl.load(Residual + 5)
    r34 = r4 * r3
    r234 = r34 * r2
    r1234 = r234 * r1
    s0 = tl.load(Skip + 0)
    s1 = tl.load(Skip + 1)
    s2 = tl.load(Skip + 2)
    s3 = tl.load(Skip + 3)
    s4 = tl.load(Skip + 4)
    s5 = tl.load(Skip + 5)
    s6 = tl.load(Skip + 6)
    s7 = tl.load(Skip + 7)
    coeff4 = (s0 + r0) * r1234 + s1 * r234 + s2 * r34 + s3 * r4 + s4

    # Block 7 (Top) and Block 6
    top = tl.load(Top + off, mask, 0., eviction_policy='evict_first').to(tl.float32)
    am7 = tl.maximum(tl.max(tl.abs(top), 1), 1.0e-12)
    q7 = tl.minimum(tl.maximum(top * (448.0 / am7)[:, None], -448.0), 448.0).to(tl.float8e4nv)
    tl.store(AttnOp + 3 * M + off, q7, mask)
    tl.store(AttnScale + 7 * N + row, am7 * (1.0 / 448.0))
    tl.store(MlpOp + 4 * M + off, q7, mask)
    tl.store(MlpScale + 7 * N + row, am7 * (1.0 / 448.0))
    tl.store(MlpOp + 3 * M + off, q7, mask)
    tl.store(MlpScale + 6 * N + row, am7 * (1.0 / 448.0))
    embedding = s7 * top

    r6_v = tl.load(Root6 + off, mask, 0., eviction_policy='evict_first').to(tl.float32)
    am6 = tl.maximum(tl.max(tl.abs(r6_v), 1), 1.0e-12)
    q6 = tl.minimum(tl.maximum(r6_v * (448.0 / am6)[:, None], -448.0), 448.0).to(tl.float8e4nv)
    tl.store(AttnOp + 2 * M + off, q6, mask)
    tl.store(AttnScale + 6 * N + row, am6 * (1.0 / 448.0))
    tl.store(MlpOp + 2 * M + off, q6, mask)
    tl.store(MlpScale + 5 * N + row, am6 * (1.0 / 448.0))
    embedding += s6 * r6_v

    # Block 5
    r5_v = tl.load(Root5 + off, mask, 0., eviction_policy='evict_first').to(tl.float32)
    am5 = tl.maximum(tl.max(tl.abs(r5_v), 1), 1.0e-12)
    q5 = tl.minimum(tl.maximum(r5_v * (448.0 / am5)[:, None], -448.0), 448.0).to(tl.float8e4nv)
    tl.store(AttnOp + 1 * M + off, q5, mask)
    tl.store(AttnScale + 5 * N + row, am5 * (1.0 / 448.0))

    c5 = tl.load(C5 + off, mask, 0., eviction_policy='evict_first').to(tl.float32)
    b5 = r5_v + c5
    amb5 = tl.maximum(tl.max(tl.abs(b5), 1), 1.0e-12)
    tl.store(MlpOp + 1 * M + off, tl.minimum(tl.maximum(b5 * (448.0 / amb5)[:, None], -448.0), 448.0).to(tl.float8e4nv), mask)
    tl.store(MlpScale + 4 * N + row, amb5 * (1.0 / 448.0))
    embedding += s5 * b5

    # Block 4..0
    c_out4 = r5 * c5
    if R4_FROM_R5:
        r4_v = r5_v * r5
    else:
        r4_v = tl.load(Root4 + off, mask, 0., eviction_policy='evict_first').to(tl.float32)
    a4 = r4_v + c_out4
    am4 = tl.maximum(tl.max(tl.abs(a4), 1), 1.0e-12)
    sc4 = am4 * (1.0 / 448.0)
    q4 = tl.minimum(tl.maximum(a4 * (448.0 / am4)[:, None], -448.0), 448.0).to(tl.float8e4nv)
    tl.store(AttnOp + off, q4, mask)
    tl.store(MlpOp + off, q4, mask)
    tl.store(AttnScale + 0 * N + row, sc4 * r1234)
    tl.store(AttnScale + 1 * N + row, sc4 * r234)
    tl.store(AttnScale + 2 * N + row, sc4 * r34)
    tl.store(AttnScale + 3 * N + row, sc4 * r4)
    tl.store(AttnScale + 4 * N + row, sc4)
    tl.store(MlpScale + 0 * N + row, sc4 * r1234)
    tl.store(MlpScale + 1 * N + row, sc4 * r234)
    tl.store(MlpScale + 2 * N + row, sc4 * r34)
    tl.store(MlpScale + 3 * N + row, sc4 * r4)
    embedding += coeff4 * a4

    x = tl.load(Input + off, mask, 0., eviction_policy='evict_first').to(tl.float32)
    sq = tl.sum(x * x, 1)[:, None]
    dot = tl.sum(x * embedding, 1)[:, None]
    xh = fwht._butterfly(x, 1)
    gh = fwht._butterfly(embedding, 1)
    eps: tl.constexpr = 1.1920928955078125e-7
    step = SIGMA * tl.maximum(tl.sqrt(sq / 512.), 1.e-6)
    inv = tl.rsqrt(sq / 512. + eps)
    up_inv = tl.rsqrt((sq + 2. * step * xh + step * step * 512.) / 512. + eps)
    down_inv = tl.rsqrt((sq - 2. * step * xh + step * step * 512.) / 512. + eps)
    up = step * gh * up_inv + dot * (up_inv - inv)
    down = -step * gh * down_inv + dot * (down_inv - inv)
    embedding = fwht._butterfly((up - down) / (2. * step), 1) / 512.
    tl.store(Emb + off, embedding, mask)


def embed(roots, residual, skip, x, sigma):
    n, d = x.shape
    r4, r5 = roots[4], roots[5]
    emb = torch.empty_like(r5)
    operands_e4 = x.new_empty((4, n, d), dtype=torch.float8_e4m3fn)
    op_scales = x.new_empty((8, n), dtype=torch.float32)
    _embedding[(n,)](r4 if r4 is not None else r5, r5, roots[6], roots[7], residual, skip, x, emb,
        operands_e4, op_scales, n, n * d, sigma, R4_FROM_R5=(r4 is None), num_warps=1, enable_fp_fusion=False)
    return emb, (operands_e4, op_scales)


def embed_with_cross_fused(base_roots, c5, residual, skip, x, sigma):
    """base_roots = (control_all, credit5, credit6, g_top); c5 is block-5 cross-KV credit."""
    r4, r5, r6, top = base_roots
    n, d = x.shape
    emb = torch.empty_like(r5)
    attn_e4 = x.new_empty((4, n, d), dtype=torch.float8_e4m3fn)
    attn_sc = x.new_empty((8, n), dtype=torch.float32)
    mlp_e4 = x.new_empty((5, n, d), dtype=torch.float8_e4m3fn)
    mlp_sc = x.new_empty((8, n), dtype=torch.float32)
    _embedding_cross_fused[(n,)](
        r4 if r4 is not None else r5, r5, r6, top, c5,
        residual, skip, x, emb, attn_e4, attn_sc, mlp_e4, mlp_sc,
        n, n * d, sigma,
        R4_FROM_R5=(r4 is None),
        num_warps=1, enable_fp_fusion=True)
    return emb, (attn_e4, attn_sc), (mlp_e4, mlp_sc)
