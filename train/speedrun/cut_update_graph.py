"""1/8-sharded 5-table Cut Adam + early lm_head common-mode reduction + zero-barrier small param update."""
import math
import numpy as np
import torch
import torch.distributed as dist
import triton
import triton.language as tl


@triton.jit
def _gather_cut_embeddings_kernel(Wte, Ids, LamR, Lam0, OutEmb, OutX0, OutBlk0, OutXn0,
                                  N_TOK: tl.constexpr, BT: tl.constexpr, WordPlan=None, WordInputs=None):
    """Gather wte rows into OutEmb along with x0 = rms_norm(row), blk0 = (LamR[0] + Lam0[0]) * x0, and rms_norm(blk0)."""
    tok_blk = tl.program_id(0)
    t = tok_blk * BT + tl.arange(0, BT)
    col = tl.arange(0, 512)
    ids = tl.load(Ids + t).to(tl.int64)
    row_off = ids[:, None] * 512 + col[None, :]
    dst_tok = t[:, None].to(tl.int64) * 512 + col[None, :]
    e = tl.load(Wte + row_off)
    tl.store(OutEmb + dst_tok, e)
    ef = e.to(tl.float32)
    inv0 = tl.rsqrt(tl.sum(ef * ef, 1) * (1.0 / 512.0) + 1.1920928955078125e-7)
    x0_bf = (ef * inv0[:, None]).to(tl.bfloat16)
    tl.store(OutX0 + dst_tok, x0_bf)
    x0_f = x0_bf.to(tl.float32)
    lr0 = tl.load(LamR).to(tl.float32)
    l00 = tl.load(Lam0).to(tl.float32)
    blk0 = lr0 * x0_f + l00 * x0_f
    tl.store(OutBlk0 + dst_tok, blk0)
    invb = tl.rsqrt(tl.sum(blk0 * blk0, 1) * (1.0 / 512.0) + 1.1920928955078125e-7)
    normalized = (blk0 * invb[:, None]).to(tl.bfloat16)
    tl.store(OutXn0 + dst_tok, normalized)
    if WordPlan is not None:
        word_slot = tl.load(WordPlan + N_TOK + t).to(tl.int32)
        representative = tl.load(WordPlan + word_slot).to(tl.int32)
        tl.store(WordInputs + word_slot[:, None] * 512 + col[None, :], normalized,
                 mask=t[:, None] == representative[:, None])


def gather_cut_embeddings(wte: torch.Tensor, ids: torch.Tensor,
                          lam_r: torch.Tensor, lam_0: torch.Tensor, xn0_out: torch.Tensor,
                          word_plan=None, word_inputs=None):
    b, t = ids.shape
    n_tok = b * t
    emb = torch.empty((1, b, t, 512), device=wte.device, dtype=wte.dtype)
    x0 = torch.empty((b, t, 512), device=wte.device, dtype=torch.bfloat16)
    blk0 = torch.empty((b, t, 512), device=wte.device, dtype=torch.bfloat16)
    _gather_cut_embeddings_kernel[(n_tok // 4,)](
        wte, ids.contiguous().view(-1), lam_r, lam_0,
        emb, x0, blk0, xn0_out, N_TOK=n_tok, BT=4, WordPlan=word_plan, WordInputs=word_inputs, num_warps=4, enable_fp_fusion=True)
    return emb, x0, blk0, xn0_out


@triton.jit
def _lm_sum_only_k(GLm, LmPart):
    """Partial column sums of reduced lm_head gradient (256 CTAs). Runs early on rest_pack."""
    block = tl.program_id(0).to(tl.int64)
    rb = block // 8
    cb = block % 8
    col = cb * 64 + tl.arange(0, 64)
    acc = tl.zeros((64,), dtype=tl.float32)
    base_row = rb * 128
    for r in range(0, 128, 4):
        p0 = GLm + (base_row + r) * 512 + col
        acc += tl.load(p0, eviction_policy='evict_first').to(tl.float32)
        acc += tl.load(p0 + 512, eviction_policy='evict_first').to(tl.float32)
        acc += tl.load(p0 + 1024, eviction_policy='evict_first').to(tl.float32)
        acc += tl.load(p0 + 1536, eviction_policy='evict_first').to(tl.float32)
    tl.store(LmPart + rb * 512 + col, acc)


@triton.jit
def _adam_5tbl_shard_k(
    Ps, GradShard, ParamShard, Ms, Vs, P3, M3, V3,
    Axes, AXIS_ROWS: tl.constexpr, AXIS_ROW3: tl.constexpr,
    Table, Clock, WordClock, C: tl.constexpr,
    COLS: tl.constexpr, COL3: tl.constexpr,
    beta1: tl.constexpr, beta2: tl.constexpr, eps: tl.constexpr,
    WORDS: tl.constexpr, BLOCK: tl.constexpr,
):
    """1/8-sharded 5-table Adam (512 words/rank!). Grid: (128, 5) = 640 CTAs (fused across tensors).
    GradShard / ParamShard layout: [ve1 (262144), ve5 (262144), ve7 (262144), wte (262144), ve3 (32768)]."""
    block = tl.program_id(0).to(tl.int64)
    k = tl.program_id(1)
    t = tl.load(Clock)
    TBL_ELEMS: tl.constexpr = WORDS * 512

    if k == 4:
        N_VE3: tl.constexpr = (WORDS * 64) // BLOCK
        if block >= N_VE3:
            return
        step_size3 = tl.load(Table + t * C + COL3)
        inv_bc2_3 = tl.load(Table + t * C + COL3 + 1)
        g_offs3 = block * BLOCK + tl.arange(0, BLOCK)
        p_offs3 = (g_offs3 // 64) * 512 + (g_offs3 % 64)
        grps3 = (block * (BLOCK // 64) + tl.arange(0, BLOCK // 64)) * 8
        p3 = tl.load(P3 + p_offs3).to(tl.float32)
        g3 = tl.load(GradShard + (4 * TBL_ELEMS) + g_offs3, eviction_policy='evict_first').to(tl.float32)
        m3 = tl.load(M3 + p_offs3, eviction_policy='evict_first').to(tl.float32)
        v3 = tl.load(V3 + grps3, eviction_policy='evict_first').to(tl.float32)
        m3_new = beta1 * m3 + (1.0 - beta1) * g3
        sq3 = tl.reshape(g3 * g3, (BLOCK // 64, 64))
        msq3 = tl.sum(sq3, axis=1) * (1.0 / 64.0)
        v3_new = beta2 * v3 + (1.0 - beta2) * msq3
        den3 = tl.sqrt(v3_new) * inv_bc2_3 + eps
        del3 = tl.reshape(step_size3 * m3_new, (BLOCK // 64, 64)) / den3[:, None]
        ax3 = tl.reshape(tl.load(Axes + 512 * AXIS_ROW3 + p_offs3 % 512), (BLOCK // 64, 64))
        al3 = tl.sum(del3 * ax3, 1)
        osq3 = tl.sum(del3 * del3, 1)
        sh3 = del3 + al3[:, None] * ax3
        ssq3 = tl.sum(sh3 * sh3, 1)
        del3 = sh3 * tl.sqrt(osq3 / tl.maximum(ssq3, 1.0e-30))[:, None]
        p3_new = p3 - tl.reshape(del3, (BLOCK,))
        tl.store(ParamShard + (4 * TBL_ELEMS) + g_offs3, p3_new.to(tl.bfloat16))
        tl.store(M3 + p_offs3, m3_new.to(tl.bfloat16), eviction_policy='evict_first')
        tl.store(V3 + grps3, v3_new.to(tl.bfloat16), eviction_policy='evict_first')
        return

    offs = block * BLOCK + tl.arange(0, BLOCK)
    groups = block * (BLOCK // 64) + tl.arange(0, BLOCK // 64)
    for j in tl.static_range(4):
        if k == j:
            step_size = tl.load(Table + t * C + COLS[j])
            inv_bc2_sqrt = tl.load(Table + t * C + COLS[j] + 1)
            p = tl.load(Ps[j] + offs).to(tl.float32)
            g = tl.load(GradShard + j * TBL_ELEMS + offs, eviction_policy='evict_first').to(tl.float32)
            m = tl.load(Ms[j] + offs, eviction_policy='evict_first').to(tl.float32)
            v = tl.load(Vs[j] + groups, eviction_policy='evict_first').to(tl.float32)
            m_new = beta1 * m + (1.0 - beta1) * g
            squares = tl.reshape(g * g, (BLOCK // 64, 64))
            mean_square = tl.sum(squares, axis=1) * (1.0 / 64.0)
            v_new = beta2 * v + (1.0 - beta2) * mean_square
            if AXIS_ROWS[j] < 0:
                word = block * (BLOCK // 512) + tl.arange(0, BLOCK // 512)
                hits = tl.max(tl.reshape(mean_square, (BLOCK // 512, 8)), 1) > 0
                age = tl.load(WordClock + word) + hits.to(tl.int32)
                tl.store(WordClock + word, age)
                age_index = tl.maximum(age - 1, 0)
                local_correction = tl.load(Table + age_index * C + COLS[j] + 1)
                grouped_v = tl.where(hits[:, None], tl.reshape(v_new, (BLOCK // 512, 8)),
                                     tl.reshape(v, (BLOCK // 512, 8)))
                v_new = tl.reshape(grouped_v, (BLOCK // 64,))
                corrected = tl.sqrt(grouped_v) * local_correction[:, None] + eps
                denom = tl.reshape(corrected, (BLOCK // 64,))
                delta = tl.reshape(step_size * m_new, (BLOCK // 64, 64)) / denom[:, None]
            else:
                denom = tl.sqrt(v_new) * inv_bc2_sqrt + eps
                delta = tl.reshape(step_size * m_new, (BLOCK // 64, 64)) / denom[:, None]
            if AXIS_ROWS[j] >= 0:
                axis = tl.reshape(tl.load(Axes + 512 * AXIS_ROWS[j] + offs % 512), (BLOCK // 64, 64))
                along = tl.sum(delta * axis, 1)
                original_squared = tl.sum(delta * delta, 1)
                shaped = delta + along[:, None] * axis
                shaped_squared = tl.sum(shaped * shaped, 1)
                restore_length = tl.sqrt(original_squared / tl.maximum(shaped_squared, 1.0e-30))
                delta = shaped * restore_length[:, None]
            p_new = p - tl.reshape(delta, (BLOCK,))
            tl.store(ParamShard + j * TBL_ELEMS + offs, p_new.to(tl.bfloat16))
            tl.store(Ms[j] + offs, m_new.to(tl.bfloat16), eviction_policy='evict_first')
            tl.store(Vs[j] + groups, v_new.to(tl.bfloat16), eviction_policy='evict_first')


@triton.jit
def _common_adam_stage_scalars(
    Part, M, V, Step, Table, Clock, LmScalars,
    N_PART: tl.constexpr, BC: tl.constexpr, C: tl.constexpr, COL: tl.constexpr,
    BETA1: tl.constexpr, BETA2: tl.constexpr, EPS: tl.constexpr, GAIN: tl.constexpr,
):
    cb = tl.program_id(0).to(tl.int64)
    col = cb * BC + tl.arange(0, BC)
    g = tl.zeros((BC,), dtype=tl.float32)
    for b in tl.static_range(N_PART):
        g += tl.load(Part + b * 512 + col)
    t = tl.load(Clock)
    rate = tl.load(Table + t * C + COL)
    correction = tl.load(Table + t * C + COL + 1)
    if cb == 0:
        tl.store(LmScalars + 0, rate)
        tl.store(LmScalars + 1, correction)
    m = BETA1 * tl.load(M + col) + (1.0 - BETA1) * g
    v = BETA2 * tl.load(V + col) + (1.0 - BETA2) * g * g
    delta = -GAIN * rate * m / (tl.sqrt(v) * correction + EPS)
    tl.store(M + col, m)
    tl.store(V + col, v)
    tl.store(Step + col, delta)


@triton.jit
def _common_adam_from_reduced_k(
    ColReduced, M, V, Step, Table, Clock, LmScalars,
    BC: tl.constexpr, C: tl.constexpr, COL: tl.constexpr,
    BETA1: tl.constexpr, BETA2: tl.constexpr, EPS: tl.constexpr, GAIN: tl.constexpr,
):
    cb = tl.program_id(0).to(tl.int64)
    col = cb * BC + tl.arange(0, BC)
    g = tl.load(ColReduced + col)
    t = tl.load(Clock)
    rate = tl.load(Table + t * C + COL)
    correction = tl.load(Table + t * C + COL + 1)
    if cb == 0:
        tl.store(LmScalars + 0, rate)
        tl.store(LmScalars + 1, correction)
    m = BETA1 * tl.load(M + col) + (1.0 - BETA1) * g
    v = BETA2 * tl.load(V + col) + (1.0 - BETA2) * g * g
    delta = -GAIN * rate * m / (tl.sqrt(v) * correction + EPS)
    tl.store(M + col, m)
    tl.store(V + col, v)
    tl.store(Step + col, delta)


@triton.jit
def _adam_small_and_clock_kernel(
    SmallPs, SmallGs, SmallMs, SmallVs, GateBf, Table, Clock,
    SMALL_COLS: tl.constexpr, C: tl.constexpr, SMALL_COUNT: tl.constexpr,
    beta1: tl.constexpr, beta2: tl.constexpr, eps: tl.constexpr,
):
    t = tl.load(Clock)
    i = tl.arange(0, 8)
    g_r = tl.load(SmallGs[0] + i).to(tl.float32)
    g_x = tl.load(SmallGs[1] + i).to(tl.float32)
    inv_bc2_sqrt = tl.load(Table + t * C + SMALL_COLS[0] + 1)
    scale: tl.constexpr = 0.7071067811865476
    rv = tl.load(SmallPs[0] + i)
    xv = tl.load(SmallPs[1] + i)
    s = tl.gather(rv + xv, (i + 7) % 8, 0)
    old_a = rv
    old_b = s * rv
    za = g_r - s * g_x
    zb = g_x
    g_r = tl.where(i == 1, za, g_r)
    g_x = tl.where(i == 1, zb, g_x)
    common, difference = (g_r + g_x) * scale, (g_r - g_x) * scale
    mu = beta1 * tl.load(SmallMs[0] + i) + (1.0 - beta1) * common
    vu = beta2 * tl.load(SmallVs[0] + i) + (1.0 - beta2) * common * common
    tl.store(SmallMs[0] + i, mu)
    tl.store(SmallVs[0] + i, vu)
    u = mu / (tl.sqrt(vu) * inv_bc2_sqrt + eps)
    mv = beta1 * tl.load(SmallMs[1] + i) + (1.0 - beta1) * difference
    vv = beta2 * tl.load(SmallVs[1] + i) + (1.0 - beta2) * difference * difference
    tl.store(SmallMs[1] + i, mv)
    tl.store(SmallVs[1] + i, vv)
    v = mv / (tl.sqrt(vv) * inv_bc2_sqrt + eps)
    delta_r, delta_x = (u + v) * scale, (u - v) * scale
    rate_r = tl.load(Table + t * C + SMALL_COLS[0])
    rate_x = tl.load(Table + t * C + SMALL_COLS[1])
    new_r = tl.load(SmallPs[0] + i) - rate_r * delta_r
    proposed_x = tl.load(SmallPs[1] + i) - rate_x * delta_x
    folded = (i == 1) | (i == 3) | (i == 5)
    back = tl.where(((i == 1) | (i == 3)) & (tl.abs(new_r) > .03125), 1.0, 0.)
    safe = tl.where(tl.abs(new_r) > .03125, new_r, 1.)
    prevsum = tl.gather(new_r + proposed_x, (i + 7) % 8, 0)
    ok = (prevsum * (prevsum + back * proposed_x / safe) > 1.e-5) | (i != 1)
    back = tl.where(ok, back, 0.)
    previous = tl.gather(tl.where(folded, (1. - back) * proposed_x, 0.), (i + 7) % 8, 0)
    nex = tl.gather(back * proposed_x / safe, (i + 1) % 8, 0)
    new_x = tl.where(folded, 0., proposed_x) + new_r * previous + nex
    a = tl.maximum(0.06, old_a - 1.0 * rate_r * delta_r)
    b = tl.maximum(0.06, old_b - 1.75 * rate_x * delta_x)
    want_sum = tl.gather(b / a, (i + 1) % 8, 0)
    new_x = tl.where(i == 0, want_sum - rv, new_x)
    new_r = tl.where(i == 0, rv, tl.where(i == 1, a, new_r))
    tl.store(SmallPs[0] + i, new_r)
    tl.store(SmallPs[1] + i, new_x)
    offs = tl.arange(0, 256)
    for j in tl.static_range(2, SMALL_COUNT):
        g = tl.load(SmallGs[j] + offs).to(tl.float32)
        m = beta1 * tl.load(SmallMs[j] + offs) + (1.0 - beta1) * g
        v = beta2 * tl.load(SmallVs[j] + offs) + (1.0 - beta2) * g * g
        tl.store(SmallMs[j] + offs, m)
        tl.store(SmallVs[j] + offs, v)
        rate = tl.load(Table + t * C + SMALL_COLS[j])
        p = tl.load(SmallPs[j] + offs) - rate * m / (tl.sqrt(v) * inv_bc2_sqrt + eps)
        tl.store(SmallPs[j] + offs, p)
        tl.store(GateBf[j - 2] + offs, p.to(tl.bfloat16))
    tl.store(Clock, t + 1)


@triton.jit
def _adam_lm_head_only_kernel(
    P, G, M, V, Cross, P_BF, OutMsq, CommonStep, LmScalars,
    beta1: tl.constexpr, beta2: tl.constexpr, eps: tl.constexpr,
    BR: tl.constexpr,
):
    pid = tl.program_id(0)

    step_size = tl.load(LmScalars + 0)
    inv_bc2_sqrt = tl.load(LmScalars + 1)
    row = pid * BR + tl.arange(0, BR)
    col = tl.arange(0, 512)
    offs = row[:, None].to(tl.int64) * 512 + col[None, :]
    p = tl.load(P + offs).to(tl.float32)
    g = tl.load(G + offs, eviction_policy='evict_first').to(tl.float32)
    m = tl.load(M + offs, eviction_policy='evict_first').to(tl.float32)
    v = tl.load(V + offs, eviction_policy='evict_first').to(tl.float32)
    m_new = beta1 * m + (1.0 - beta1) * g
    v_new = beta2 * v + (1.0 - beta2) * g * g
    denom = tl.sqrt(v_new) * inv_bc2_sqrt + eps
    g0, g1 = tl.split(tl.reshape(g, (BR, 256, 2)))
    pa = row[:, None].to(tl.int64) * 256 + tl.arange(0, 256)[None, :]
    cov = beta2 * tl.load(Cross + pa).to(tl.float32) + (1.0 - beta2) * (g0 * g1)
    tl.store(Cross + pa, cov.to(tl.bfloat16))
    v0, v1 = tl.split(tl.reshape(v_new, (BR, 256, 2)))
    corr = cov * tl.rsqrt(tl.maximum(v0 * v1, 1.0e-36))
    rho = 0.75 * tl.minimum(1.0, tl.maximum(-1.0, corr))
    common = tl.rsqrt(1.0 + rho)
    diff = tl.rsqrt(1.0 - rho)
    a, b = tl.split(tl.reshape(m_new / denom, (BR, 256, 2)))
    along = 0.5 * (a + b) * common
    across = 0.5 * (a - b) * diff
    proposal = tl.reshape(tl.join(along + across, along - across), (BR, 512))
    base_norm2 = tl.sum((m_new / denom) * (m_new / denom), 1)
    moved_norm2 = tl.sum(proposal * proposal, 1)
    restore = tl.sqrt(base_norm2 / tl.maximum(moved_norm2, 1.0e-30))
    p_new = (p - step_size * proposal * restore[:, None]) + tl.load(CommonStep + col)[None, :]
    tl.store(P + offs, p_new)
    tl.store(M + offs, m_new.to(tl.bfloat16), eviction_policy='evict_first')
    tl.store(V + offs, v_new.to(tl.bfloat16), eviction_policy='evict_first')
    tl.store(P_BF + offs, p_new.to(tl.bfloat16))
    tl.store(OutMsq + row, tl.sum(p_new * p_new, axis=1) * (1.0 / 512.0))


@triton.jit
def _adam_lm_head_shard_k(
    PShard, GShard, MShard, VShard, CrossShard, OutF32, OutBF, OutMsq, CommonStep, LmScalars,
    beta1: tl.constexpr, beta2: tl.constexpr, eps: tl.constexpr,
    BR: tl.constexpr,
):
    """1/8-sharded lm_head Adam (512 rows/rank = 256 CTAs!). Bit-exact math vs unsharded."""
    pid = tl.program_id(0)
    step_size = tl.load(LmScalars + 0)
    inv_bc2_sqrt = tl.load(LmScalars + 1)
    row = pid * BR + tl.arange(0, BR)
    col = tl.arange(0, 512)
    offs = row[:, None].to(tl.int64) * 512 + col[None, :]
    p = tl.load(PShard + offs).to(tl.float32)
    g = tl.load(GShard + offs, eviction_policy='evict_first').to(tl.float32)
    m = tl.load(MShard + offs, eviction_policy='evict_first').to(tl.float32)
    v = tl.load(VShard + offs, eviction_policy='evict_first').to(tl.float32)
    m_new = beta1 * m + (1.0 - beta1) * g
    v_new = beta2 * v + (1.0 - beta2) * g * g
    denom = tl.sqrt(v_new) * inv_bc2_sqrt + eps
    g0, g1 = tl.split(tl.reshape(g, (BR, 256, 2)))
    pa = row[:, None].to(tl.int64) * 256 + tl.arange(0, 256)[None, :]
    cov = beta2 * tl.load(CrossShard + pa).to(tl.float32) + (1.0 - beta2) * (g0 * g1)
    tl.store(CrossShard + pa, cov.to(tl.bfloat16))
    v0, v1 = tl.split(tl.reshape(v_new, (BR, 256, 2)))
    corr = cov * tl.rsqrt(tl.maximum(v0 * v1, 1.0e-36))
    rho = 0.75 * tl.minimum(1.0, tl.maximum(-1.0, corr))
    common = tl.rsqrt(1.0 + rho)
    diff = tl.rsqrt(1.0 - rho)
    a, b = tl.split(tl.reshape(m_new / denom, (BR, 256, 2)))
    along = 0.5 * (a + b) * common
    across = 0.5 * (a - b) * diff
    proposal = tl.reshape(tl.join(along + across, along - across), (BR, 512))
    base_norm2 = tl.sum((m_new / denom) * (m_new / denom), 1)
    moved_norm2 = tl.sum(proposal * proposal, 1)
    restore = tl.sqrt(base_norm2 / tl.maximum(moved_norm2, 1.0e-30))
    p_new = (p - step_size * proposal * restore[:, None]) + tl.load(CommonStep + col)[None, :]
    tl.store(OutF32 + offs, p_new)
    tl.store(MShard + offs, m_new.to(tl.bfloat16), eviction_policy='evict_first')
    tl.store(VShard + offs, v_new.to(tl.bfloat16), eviction_policy='evict_first')
    tl.store(OutBF + offs, p_new.to(tl.bfloat16))
    tl.store(OutMsq + row, tl.sum(p_new * p_new, axis=1) * (1.0 / 512.0))



@triton.jit
def _unpack_v4_bf16_to_f32_1d(r0, r1, r2, r3, BLOCK: tl.constexpr):
    f0 = ((r0 & 0xFFFF) << 16).to(tl.float32, bitcast=True)
    f1 = (r0 & 0xFFFF0000).to(tl.float32, bitcast=True)
    f2 = ((r1 & 0xFFFF) << 16).to(tl.float32, bitcast=True)
    f3 = (r1 & 0xFFFF0000).to(tl.float32, bitcast=True)
    f4 = ((r2 & 0xFFFF) << 16).to(tl.float32, bitcast=True)
    f5 = (r2 & 0xFFFF0000).to(tl.float32, bitcast=True)
    f6 = ((r3 & 0xFFFF) << 16).to(tl.float32, bitcast=True)
    f7 = (r3 & 0xFFFF0000).to(tl.float32, bitcast=True)
    a0 = tl.join(f0, f4); a1 = tl.join(f1, f5); a2 = tl.join(f2, f6); a3 = tl.join(f3, f7)
    return tl.reshape(tl.join(tl.join(a0, a2), tl.join(a1, a3)), (BLOCK,))


@triton.jit
def _pack_f32_1d_to_v4_bf16(x, N8: tl.constexpr):
    c = tl.reshape(x, (N8, 2, 2, 2))
    q0, q1 = tl.split(c)
    s0, s2 = tl.split(q0); s1, s3 = tl.split(q1)
    u0, u4 = tl.split(s0); u1, u5 = tl.split(s1); u2, u6 = tl.split(s2); u3, u7 = tl.split(s3)
    w0 = tl.inline_asm_elementwise("cvt.rn.bf16x2.f32 $0, $2, $1;", "=r,f,f", [u0, u1], dtype=tl.uint32, is_pure=True, pack=1)
    w1 = tl.inline_asm_elementwise("cvt.rn.bf16x2.f32 $0, $2, $1;", "=r,f,f", [u2, u3], dtype=tl.uint32, is_pure=True, pack=1)
    w2 = tl.inline_asm_elementwise("cvt.rn.bf16x2.f32 $0, $2, $1;", "=r,f,f", [u4, u5], dtype=tl.uint32, is_pure=True, pack=1)
    w3 = tl.inline_asm_elementwise("cvt.rn.bf16x2.f32 $0, $2, $1;", "=r,f,f", [u6, u7], dtype=tl.uint32, is_pure=True, pack=1)
    return w0, w1, w2, w3


@triton.jit
def _adam_5tbl_fused_persist_k(
    Ps, TblGradMc, TblParamMc, Ms, Vs, P3, M3, V3,
    Axes, AXIS_ROWS: tl.constexpr, AXIS_ROW3: tl.constexpr,
    Table, Clock, WordClock, C: tl.constexpr, COLS: tl.constexpr, COL3: tl.constexpr,
    beta1: tl.constexpr, beta2: tl.constexpr, eps: tl.constexpr,
    W_START: tl.constexpr, WORDS: tl.constexpr, BLOCK: tl.constexpr,
    C_PER_TBL: tl.constexpr,
):
    """Persistent low-CTA 1-kernel fused multimem.ld_reduce -> 5tbl Adam -> multimem.st. Grid: (C_PER_TBL, 5)."""
    pid = tl.program_id(0).to(tl.int64)
    k = tl.program_id(1)
    t = tl.load(Clock)
    g_mc = TblGradMc.to(tl.uint64)
    p_mc = TblParamMc.to(tl.uint64)
    N8: tl.constexpr = BLOCK // 8
    v8 = tl.arange(0, N8).to(tl.uint64)
    TBL_4MB: tl.constexpr = 4096 * 512 * 2

    if k == 4:
        n_blk3: tl.constexpr = WORDS // 32
        step_size3 = tl.load(Table + t * C + COL3)
        inv_bc2_3 = tl.load(Table + t * C + COL3 + 1)
        w_in_blk = v8 >> 3
        v_in_row = v8 & 7
        for blk3 in range(pid, n_blk3, C_PER_TBL):
            g_offs3 = blk3 * BLOCK + tl.arange(0, BLOCK)
            p_offs3 = (g_offs3 // 64) * 512 + (g_offs3 % 64)
            grps3 = (blk3 * (BLOCK // 64) + tl.arange(0, BLOCK // 64)) * 8
            g_addr3 = g_mc + ((4096 * 512 + W_START * 64 + blk3 * BLOCK).to(tl.uint64) + v8 * 8) * 2
            ra0, ra1, ra2, ra3 = tl.inline_asm_elementwise(
                "{multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {$0,$1,$2,$3}, [$4];}",
                "=r,=r,=r,=r,l", [g_addr3],
                dtype=(tl.uint32, tl.uint32, tl.uint32, tl.uint32), is_pure=False, pack=1)
            g3 = _unpack_v4_bf16_to_f32_1d(ra0, ra1, ra2, ra3, BLOCK)
            p3 = tl.load(P3 + p_offs3).to(tl.float32)
            m3 = tl.load(M3 + p_offs3, eviction_policy='evict_first').to(tl.float32)
            v3 = tl.load(V3 + grps3, eviction_policy='evict_first').to(tl.float32)
            m3_new = beta1 * m3 + (1.0 - beta1) * g3
            sq3 = tl.reshape(g3 * g3, (BLOCK // 64, 64))
            msq3 = tl.sum(sq3, axis=1) * (1.0 / 64.0)
            v3_new = beta2 * v3 + (1.0 - beta2) * msq3
            den3 = tl.sqrt(v3_new) * inv_bc2_3 + eps
            del3 = tl.reshape(step_size3 * m3_new, (BLOCK // 64, 64)) / den3[:, None]
            ax3 = tl.reshape(tl.load(Axes + 512 * AXIS_ROW3 + p_offs3 % 512), (BLOCK // 64, 64))
            al3 = tl.sum(del3 * ax3, 1)
            osq3 = tl.sum(del3 * del3, 1)
            sh3 = del3 + al3[:, None] * ax3
            ssq3 = tl.sum(sh3 * sh3, 1)
            del3 = sh3 * tl.sqrt(osq3 / tl.maximum(ssq3, 1.0e-30))[:, None]
            p3_new = p3 - tl.reshape(del3, (BLOCK,))
            wa0, wa1, wa2, wa3 = _pack_f32_1d_to_v4_bf16(p3_new, N8)
            p_addr3 = p_mc + TBL_4MB + (((W_START + blk3 * 32).to(tl.uint64) + w_in_blk) * 512 + v_in_row * 8) * 2
            tl.inline_asm_elementwise(
                "{multimem.st.relaxed.sys.global.v4.f32 [$1], {$2,$3,$4,$5}; mov.u32 $0, 0;}",
                "=r,l,r,r,r,r", [p_addr3, wa0, wa1, wa2, wa3], dtype=tl.uint32, is_pure=False, pack=1)
            tl.store(M3 + p_offs3, m3_new.to(tl.bfloat16), eviction_policy='evict_first')
            tl.store(V3 + grps3, v3_new.to(tl.bfloat16), eviction_policy='evict_first')
        return

    n_blk: tl.constexpr = (WORDS * 512) // BLOCK
    for j in tl.static_range(4):
        if k == j:
            step_size = tl.load(Table + t * C + COLS[j])
            inv_bc2_sqrt = tl.load(Table + t * C + COLS[j] + 1)
            g_base: tl.constexpr = (0 if j == 0 else (4096 * 576 if j == 1 else (4096 * 1088 if j == 2 else 4096 * 1600))) * 2
            p_base: tl.constexpr = (0 if j == 0 else (2 if j == 1 else (3 if j == 2 else 4))) * TBL_4MB
            for blk in range(pid, n_blk, C_PER_TBL):
                offs = blk * BLOCK + tl.arange(0, BLOCK)
                groups = blk * (BLOCK // 64) + tl.arange(0, BLOCK // 64)
                w_byte = (W_START * 512 + blk * BLOCK).to(tl.uint64) * 2 + v8 * 16
                rb0, rb1, rb2, rb3 = tl.inline_asm_elementwise(
                    "{multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {$0,$1,$2,$3}, [$4];}",
                    "=r,=r,=r,=r,l", [g_mc + g_base + w_byte],
                    dtype=(tl.uint32, tl.uint32, tl.uint32, tl.uint32), is_pure=False, pack=1)
                g = _unpack_v4_bf16_to_f32_1d(rb0, rb1, rb2, rb3, BLOCK)
                p = tl.load(Ps[j] + offs).to(tl.float32)
                m = tl.load(Ms[j] + offs, eviction_policy='evict_first').to(tl.float32)
                v = tl.load(Vs[j] + groups, eviction_policy='evict_first').to(tl.float32)
                m_new = beta1 * m + (1.0 - beta1) * g
                squares = tl.reshape(g * g, (BLOCK // 64, 64))
                mean_square = tl.sum(squares, axis=1) * (1.0 / 64.0)
                v_new = beta2 * v + (1.0 - beta2) * mean_square
                if AXIS_ROWS[j] < 0:
                    word = blk * (BLOCK // 512) + tl.arange(0, BLOCK // 512)
                    hits = tl.max(tl.reshape(mean_square, (BLOCK // 512, 8)), 1) > 0
                    age = tl.load(WordClock + word) + hits.to(tl.int32)
                    tl.store(WordClock + word, age)
                    age_index = tl.maximum(age - 1, 0)
                    local_correction = tl.load(Table + age_index * C + COLS[j] + 1)
                    grouped_v = tl.where(hits[:, None], tl.reshape(v_new, (BLOCK // 512, 8)),
                                         tl.reshape(v, (BLOCK // 512, 8)))
                    v_new = tl.reshape(grouped_v, (BLOCK // 64,))
                    corrected = tl.sqrt(grouped_v) * local_correction[:, None] + eps
                    denom = tl.reshape(corrected, (BLOCK // 64,))
                    delta = tl.reshape(step_size * m_new, (BLOCK // 64, 64)) / denom[:, None]
                else:
                    denom = tl.sqrt(v_new) * inv_bc2_sqrt + eps
                    delta = tl.reshape(step_size * m_new, (BLOCK // 64, 64)) / denom[:, None]
                if AXIS_ROWS[j] >= 0:
                    axis = tl.reshape(tl.load(Axes + 512 * AXIS_ROWS[j] + offs % 512), (BLOCK // 64, 64))
                    along = tl.sum(delta * axis, 1)
                    original_squared = tl.sum(delta * delta, 1)
                    shaped = delta + along[:, None] * axis
                    shaped_squared = tl.sum(shaped * shaped, 1)
                    restore_length = tl.sqrt(original_squared / tl.maximum(shaped_squared, 1.0e-30))
                    delta = shaped * restore_length[:, None]
                p_new = p - tl.reshape(delta, (BLOCK,))
                wb0, wb1, wb2, wb3 = _pack_f32_1d_to_v4_bf16(p_new, N8)
                tl.inline_asm_elementwise(
                    "{multimem.st.relaxed.sys.global.v4.f32 [$1], {$2,$3,$4,$5}; mov.u32 $0, 0;}",
                    "=r,l,r,r,r,r", [p_mc + p_base + w_byte, wb0, wb1, wb2, wb3], dtype=tl.uint32, is_pure=False, pack=1)
                tl.store(Ms[j] + offs, m_new.to(tl.bfloat16), eviction_policy='evict_first')
                tl.store(Vs[j] + groups, v_new.to(tl.bfloat16), eviction_policy='evict_first')


@triton.jit
def _common_adam_fused_mm_k(
    ColMc, M, V, Step, Table, Clock, LmScalars,
    C: tl.constexpr, COL: tl.constexpr,
    BETA1: tl.constexpr, BETA2: tl.constexpr, EPS: tl.constexpr, GAIN: tl.constexpr,
):
    """1-CTA fused multimem.ld_reduce.v4.f32 (512 fp32) + common Adam + LmScalars."""
    v128 = tl.arange(0, 128).to(tl.uint64)
    mc = ColMc.to(tl.uint64)
    f0, f1, f2, f3 = tl.inline_asm_elementwise(
        "{multimem.ld_reduce.relaxed.sys.global.add.v4.f32 {$0,$1,$2,$3}, [$4];}",
        "=f,=f,=f,=f,l", [mc + v128 * 16],
        dtype=(tl.float32, tl.float32, tl.float32, tl.float32), is_pure=False, pack=1)
    b0 = tl.join(f0, f2)
    b1 = tl.join(f1, f3)
    g = tl.reshape(tl.join(b0, b1), (512,))
    col = tl.arange(0, 512)
    t = tl.load(Clock)
    rate = tl.load(Table + t * C + COL)
    correction = tl.load(Table + t * C + COL + 1)
    tl.store(LmScalars + 0, rate)
    tl.store(LmScalars + 1, correction)
    m = BETA1 * tl.load(M + col) + (1.0 - BETA1) * g
    v = BETA2 * tl.load(V + col) + (1.0 - BETA2) * g * g
    delta = -GAIN * rate * m / (tl.sqrt(v) * correction + EPS)
    tl.store(M + col, m)
    tl.store(V + col, v)
    tl.store(Step + col, delta)


@triton.jit
def _adam_lm_head_fused_persist_k(
    PShard, LmGradMc, MShard, VShard, CrossShard,
    LmF32Mc, LmBfMc, LmMsqMc, CommonStep, LmScalars,
    beta1: tl.constexpr, beta2: tl.constexpr, eps: tl.constexpr,
    R_START: tl.constexpr, N_ROWS: tl.constexpr, BR: tl.constexpr, C_LM: tl.constexpr,
):
    """Persistent low-CTA 1-kernel fused multimem.ld_reduce -> lm_head Adam -> multimem.st (f32+bf16+msq)."""
    pid = tl.program_id(0).to(tl.int64)
    step_size = tl.load(LmScalars + 0)
    inv_bc2_sqrt = tl.load(LmScalars + 1)
    col = tl.arange(0, 512)
    cstep = tl.load(CommonStep + col)[None, :]
    v64 = tl.arange(0, 64).to(tl.uint64)
    v128 = tl.arange(0, 128).to(tl.uint64)
    n_tiles: tl.constexpr = N_ROWS // BR
    lm_g_mc = LmGradMc.to(tl.uint64)
    lm_f32_mc = LmF32Mc.to(tl.uint64)
    lm_bf_mc = LmBfMc.to(tl.uint64)
    lm_msq_mc = LmMsqMc.to(tl.uint64)

    for tile in range(pid, n_tiles, C_LM):
        row = tile * BR + tl.arange(0, BR)
        row_g = (R_START + row).to(tl.uint64)
        offs = row[:, None].to(tl.int64) * 512 + col[None, :]
        g_addr = lm_g_mc + (row_g[:, None] * 512 + v64[None, :] * 8) * 2
        r0, r1, r2, r3 = tl.inline_asm_elementwise(
            "{multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {$0,$1,$2,$3}, [$4];}",
            "=r,=r,=r,=r,l", [g_addr],
            dtype=(tl.uint32, tl.uint32, tl.uint32, tl.uint32), is_pure=False, pack=1)
        f0 = ((r0 & 0xFFFF) << 16).to(tl.float32, bitcast=True)
        f1 = (r0 & 0xFFFF0000).to(tl.float32, bitcast=True)
        f2 = ((r1 & 0xFFFF) << 16).to(tl.float32, bitcast=True)
        f3 = (r1 & 0xFFFF0000).to(tl.float32, bitcast=True)
        f4 = ((r2 & 0xFFFF) << 16).to(tl.float32, bitcast=True)
        f5 = (r2 & 0xFFFF0000).to(tl.float32, bitcast=True)
        f6 = ((r3 & 0xFFFF) << 16).to(tl.float32, bitcast=True)
        f7 = (r3 & 0xFFFF0000).to(tl.float32, bitcast=True)
        a0 = tl.join(f0, f4); a1 = tl.join(f1, f5); a2 = tl.join(f2, f6); a3 = tl.join(f3, f7)
        g = tl.reshape(tl.join(tl.join(a0, a2), tl.join(a1, a3)), (BR, 512))

        p = tl.load(PShard + offs).to(tl.float32)
        m = tl.load(MShard + offs, eviction_policy='evict_first').to(tl.float32)
        v = tl.load(VShard + offs, eviction_policy='evict_first').to(tl.float32)
        m_new = beta1 * m + (1.0 - beta1) * g
        v_new = beta2 * v + (1.0 - beta2) * g * g
        denom = tl.sqrt(v_new) * inv_bc2_sqrt + eps
        g0, g1 = tl.split(tl.reshape(g, (BR, 256, 2)))
        pa = row[:, None].to(tl.int64) * 256 + tl.arange(0, 256)[None, :]
        cov = beta2 * tl.load(CrossShard + pa).to(tl.float32) + (1.0 - beta2) * (g0 * g1)
        tl.store(CrossShard + pa, cov.to(tl.bfloat16))
        v0, v1 = tl.split(tl.reshape(v_new, (BR, 256, 2)))
        corr = cov * tl.rsqrt(tl.maximum(v0 * v1, 1.0e-36))
        rho = 0.75 * tl.minimum(1.0, tl.maximum(-1.0, corr))
        common = tl.rsqrt(1.0 + rho)
        diff = tl.rsqrt(1.0 - rho)
        a, b = tl.split(tl.reshape(m_new / denom, (BR, 256, 2)))
        along = 0.5 * (a + b) * common
        across = 0.5 * (a - b) * diff
        proposal = tl.reshape(tl.join(along + across, along - across), (BR, 512))
        base_norm2 = tl.sum((m_new / denom) * (m_new / denom), 1)
        moved_norm2 = tl.sum(proposal * proposal, 1)
        restore = tl.sqrt(base_norm2 / tl.maximum(moved_norm2, 1.0e-30))
        p_new = (p - step_size * proposal * restore[:, None]) + cstep
        tl.store(MShard + offs, m_new.to(tl.bfloat16), eviction_policy='evict_first')
        tl.store(VShard + offs, v_new.to(tl.bfloat16), eviction_policy='evict_first')

        c4 = tl.reshape(p_new, (BR, 128, 2, 2))
        e0, e1 = tl.split(c4)
        x0, x2 = tl.split(e0); x1, x3 = tl.split(e1)
        f32_addr = lm_f32_mc + (row_g[:, None] * 512 + v128[None, :] * 4) * 4
        tl.inline_asm_elementwise(
            "{multimem.st.relaxed.sys.global.v4.f32 [$1], {$2,$3,$4,$5}; mov.u32 $0, 0;}",
            "=r,l,f,f,f,f", [f32_addr, x0, x1, x2, x3], dtype=tl.uint32, is_pure=False, pack=1)

        c8 = tl.reshape(p_new, (BR, 64, 2, 2, 2))
        q0, q1 = tl.split(c8)
        s0, s2 = tl.split(q0); s1, s3 = tl.split(q1)
        u0, u4 = tl.split(s0); u1, u5 = tl.split(s1); u2, u6 = tl.split(s2); u3, u7 = tl.split(s3)
        w0 = tl.inline_asm_elementwise("cvt.rn.bf16x2.f32 $0, $2, $1;", "=r,f,f", [u0, u1], dtype=tl.uint32, is_pure=True, pack=1)
        w1 = tl.inline_asm_elementwise("cvt.rn.bf16x2.f32 $0, $2, $1;", "=r,f,f", [u2, u3], dtype=tl.uint32, is_pure=True, pack=1)
        w2 = tl.inline_asm_elementwise("cvt.rn.bf16x2.f32 $0, $2, $1;", "=r,f,f", [u4, u5], dtype=tl.uint32, is_pure=True, pack=1)
        w3 = tl.inline_asm_elementwise("cvt.rn.bf16x2.f32 $0, $2, $1;", "=r,f,f", [u6, u7], dtype=tl.uint32, is_pure=True, pack=1)
        bf_addr = lm_bf_mc + (row_g[:, None] * 512 + v64[None, :] * 8) * 2
        tl.inline_asm_elementwise(
            "{multimem.st.relaxed.sys.global.v4.f32 [$1], {$2,$3,$4,$5}; mov.u32 $0, 0;}",
            "=r,l,r,r,r,r", [bf_addr, w0, w1, w2, w3], dtype=tl.uint32, is_pure=False, pack=1)

        msq = tl.sum(p_new * p_new, 1) * (1.0 / 512.0)
        msq_addr = lm_msq_mc + row_g * 4
        tl.inline_asm_elementwise(
            "{multimem.st.relaxed.sys.global.f32 [$1], $2; mov.u32 $0, 0;}",
            "=r,l,f", [msq_addr, msq], dtype=tl.uint32, is_pure=False, pack=1)


class AdamGraphs:
    def __init__(self, cut, optimizer, schedule, settings, horizon, bf16_mirrors, lm_head_msq):
        self.cut, self.optimizer = cut, optimizer
        self.anvil, self.adam = optimizer.optimizers
        a = self.anvil
        self.rank = dist.get_rank()
        self.device = a.rank_stores[0].device
        self.bf16_mirrors = bf16_mirrors
        self.lm_head_msq = lm_head_msq
        self.common_m, self.common_v, self.common_step = (
            torch.zeros(512, device=self.device) for _ in range(3))
        self.lm_part = torch.empty((32, 512), device=self.device, dtype=torch.float32)
        self.lm_scalars = torch.empty((2,), device=self.device, dtype=torch.float32)
        self.head_cross = torch.zeros((512, 256), device=self.device, dtype=torch.bfloat16)
        self.head_eye = torch.eye(512, device=self.device)
        self.head_gram = self.head_eye.clone()
        self.head_metric = self.head_eye.to(torch.bfloat16)
        self.lm_grad_pre = torch.empty((512, 512), device=self.device, dtype=torch.bfloat16)
        self.value_layers = (1, 3, 5, 7)
        self.value_axis_row = {id(cut.model.value_embeds[str(layer)].weight): row
                               for row, layer in enumerate(self.value_layers)}
        self.value_axes = torch.zeros(4, 512, device=self.device)
        self.clock = torch.zeros(1, dtype=torch.int64, device=self.device)
        self.lm_clock = torch.zeros(1, dtype=torch.int64, device=self.device)
        self.side = torch.cuda.Stream()
        self.check = torch.cuda.Stream()
        self.capture_stream = torch.cuda.Stream()
        self.graphs = {}
        self.adam_meta = []
        cs = a.cut_symm
        self.tbl5_active = cs.tbl5_active
        self.tbl5_words = cs.tbl5_words
        self.tbl5_w_start = cs.tbl5_w_start
        self.tbl5_c_per_tbl = cs.tbl5_c_per_tbl
        self.tbl5_shard_idx = cs.tbl5_shard_idx
        rows_tbl = self.tbl5_words if self.tbl5_active else 4
        # Sharded moments for the 5 bf16 tables (2048 words on Ranks {0,2} for 'r02', or 512 words/rank for '8way')
        for gi, group in enumerate(self.adam.param_groups):
            for p in group['params']:
                state = self.adam.state[p]
                if p.dtype == torch.bfloat16:
                    state.update(
                        exp_avg=torch.zeros((rows_tbl, p.size(1)), device=self.device, dtype=torch.bfloat16),
                        exp_avg_sq=torch.zeros((rows_tbl, p.size(1) // 64), device=self.device, dtype=torch.bfloat16),
                    )
                elif p is cut.model.lm_head.weight:
                    state.update(
                        exp_avg=torch.zeros((512, p.size(1)), device=self.device, dtype=torch.bfloat16),
                        exp_avg_sq=torch.zeros((512, p.size(1)), device=self.device, dtype=torch.bfloat16),
                    )
                else:
                    state.update(
                        exp_avg=torch.zeros_like(p, dtype=p.dtype, memory_format=torch.preserve_format),
                        exp_avg_sq=p.new_zeros(p.shape, dtype=p.dtype),
                    )
                self.adam_meta.append((p, state['exp_avg'], state['exp_avg_sq'], gi, group))
        rows = []
        for t, group_steps in enumerate(schedule, 1):
            step = sum(group_steps) / len(group_steps)
            factor = settings.final + (1 - settings.final) * (min(1.0,
                ((horizon - step + 1) / horizon) / settings.warmdown) ** 1.75)
            row = []
            for group in self.adam.param_groups:
                b1, b2 = group['betas']
                lr = group['lr'] * factor * settings.wide_lr_scale * (1.85 if len(group_steps)==4 else 1.)
                bc1 = float(np.float32(1 - b1 ** t))
                row += [float(np.float32(lr / bc1)), float(np.float32(1.0 / math.sqrt(1 - b2 ** t)))]
            rows.append(row)
        self.table = torch.tensor(rows, dtype=torch.float32, device=self.device)
        self.word_clock = torch.zeros(rows_tbl, device=self.device, dtype=torch.int32)
        self._bind_sharded_meta()

    def _bind_sharded_meta(self):
        by_id = {id(p): (p, m, v, gi, grp) for p, m, v, gi, grp in self.adam_meta}
        m = self.cut.model
        t_ve1 = by_id[id(m.value_embeds['1'].weight)]
        t_ve3 = by_id[id(m.value_embeds['3'].weight)]
        t_ve5 = by_id[id(m.value_embeds['5'].weight)]
        t_ve7 = by_id[id(m.value_embeds['7'].weight)]
        t_wte = by_id[id(m.transformer.wte.weight)]
        t_lm = by_id[id(m.lm_head.weight)]
        # Exact order matching CutSymm._mm_5tbl_ld_reduce_k: [ve1, ve5, ve7, wte] + ve3!
        four = (t_ve1, t_ve5, t_ve7, t_wte)
        if self.tbl5_active:
            w0 = self.tbl5_w_start
            sl = slice(w0, w0 + self.tbl5_words)
            self._ps_4 = tuple(x[0][sl] for x in four)
            self._ms_4 = tuple(x[1] for x in four)
            self._vs_4 = tuple(x[2] for x in four)
            self._p3, self._m3, self._v3 = t_ve3[0][sl], t_ve3[1], t_ve3[2]
        else:
            self._ps_4 = self._ms_4 = self._vs_4 = None
            self._p3 = self._m3 = self._v3 = None
        self._cols_4 = tuple(2 * x[3] for x in four)
        self._axis_rows_4 = (0, 2, 3, -1)
        self._col3 = 2 * t_ve3[3]
        self._axis_row3 = 1
        self._lm = (t_lm[0][self.rank * 512 : (self.rank + 1) * 512], t_lm[1], t_lm[2], 2 * t_lm[3])
        self._b1, self._b2 = t_lm[4]['betas']
        self._eps = t_lm[4]['eps']
        small = [x for x in self.adam_meta if x[0].numel() <= 256]
        assert small[0][0] is m.resid_lambdas and small[1][0] is m.x0_lambdas
        self._ps_sm = tuple(x[0] for x in small)
        self._ms_sm = tuple(x[1] for x in small)
        self._vs_sm = tuple(x[2] for x in small)
        self._cols_sm = tuple(2 * x[3] for x in small)
        self._gates_bf = tuple(self.bf16_mirrors[id(p)] for p in self._ps_sm[2:])
        cs = self.anvil.cut_symm
        rest0 = cs.rest_start
        self._gs_sm = tuple(
            cs.small_reduced[self.cut.attention_layout.slices[id(p)].start - rest0 :
                             self.cut.attention_layout.slices[id(p)].stop - rest0]
            for p in self._ps_sm)

    def prepare_value_axes(self, weights):
        writers = torch.stack([weights[f'transformer.h.{layer}.attn.c_proj'] for layer in self.value_layers])
        panels = writers.reshape(4, 512, 8, 64).transpose(1, 2).reshape(32, 512, 64).float()
        gram = panels.mT @ panels
        diagonal = gram.diagonal(dim1=-2, dim2=-1)
        start = diagonal.argmax(dim=-1)
        unit = torch.zeros_like(diagonal).scatter_(1, start[:, None], 1.0).unsqueeze(-1)
        for _ in range(8):
            moved = gram @ unit
            unit = moved / moved.norm(dim=1, keepdim=True).clamp_min(1.0e-20)
        self.value_axes.copy_(unit.reshape(4, 512))

    def tensors(self):
        xs = list(self.cut.model.parameters())
        for _, state, *_ in self.anvil.batches:
            xs.extend(state.values())
        for _, m, v, _, _ in self.adam_meta:
            xs.extend((m, v))
        xs.extend(self.bf16_mirrors.values())
        xs.extend((self.lm_head_msq, self.common_m, self.common_v, self.common_step))
        xs.extend((self.anvil._scalars, self.clock, self.lm_clock, self.head_cross, self.word_clock, self.head_gram, self.head_metric))
        return xs

    def snapshot(self):
        return [x.clone() for x in self.tensors()]

    def restore(self, values):
        for x, value in zip(self.tensors(), values):
            x.copy_(value)

    def run_lm_head_sharded(self, cut_symm, use_lm_clock: bool = True):
        """1/8-sharded lm_head Adam + lm_head inverse-Gram head_metric + multimem.st (~28us on _lm_stream at _lm_ready -> 0us critical path!)."""
        p_lm_shard, m_lm, v_lm, col_lm = self._lm
        width = self.table.shape[1]
        clk = self.lm_clock if use_lm_clock else self.clock
        cut_symm.ld_reduce_lm_col()
        _common_adam_from_reduced_k[(8,)](
            cut_symm.lm_col_reduced, self.common_m, self.common_v, self.common_step,
            self.table, clk, self.lm_scalars,
            BC=64, C=width, COL=col_lm,
            BETA1=self._b1, BETA2=self._b2, EPS=self._eps, GAIN=0.125, num_warps=2)
        cut_symm.ld_reduce_lm_shard()
        torch.mm(cut_symm.lm_grad_shard, self.head_metric, out=self.lm_grad_pre)
        _adam_lm_head_shard_k[(512 // 2,)](
            p_lm_shard, self.lm_grad_pre, m_lm, v_lm, self.head_cross,
            cut_symm.lm_f32_shard, cut_symm.lm_bf_shard, cut_symm.lm_msq_shard,
            self.common_step, self.lm_scalars,
            self._b1, self._b2, self._eps, BR=2, num_warps=4)
        cut_symm.publish_lm_shard()
        if use_lm_clock:
            self.lm_clock.add_(1)

    def refresh_head_metric(self, cut_symm):
        """lm_head inverse-Gram exact odd-row Gram inverse every 32 steps from 1/8-sharded reduced lm_grad_shard (19x 1MB all_reduce = 0.28ms total!)."""
        row = cut_symm.lm_grad_shard[1::2].float()
        row = row * torch.rsqrt(row.square().mean(dim=1, keepdim=True) + 1.0e-18)
        cov = (row.T @ row) * (1.0 / 2048.0)
        dist.all_reduce(cov)
        self.head_gram.lerp_(cov, 0.65)
        damped = self.head_gram + 0.16 * self.head_eye
        scale = damped.norm().clamp_min(1.0e-6)
        y = damped / scale
        z = self.head_eye
        for _ in range(7):
            q = 1.5 * self.head_eye - 0.5 * (z @ y)
            y, z = y @ q, q @ z
        self.head_metric.copy_((z @ z) / scale)

    def run_lm_head_early(self, wire):
        """Runs on _early_stream right after MLP V4 (race-free own lm_clock -> 0 us post-est tail!)."""
        p_lm, m_lm, v_lm, col_lm = self._lm
        grad_lm = wire[self.cut.attention_layout.slices[id(p_lm)]]
        width = self.table.shape[1]
        _lm_sum_only_k[(256,)](grad_lm, self.lm_part, num_warps=4)
        _common_adam_stage_scalars[(8,)](
            self.lm_part, self.common_m, self.common_v, self.common_step,
            self.table, self.lm_clock, self.lm_scalars,
            N_PART=32, BC=64, C=width, COL=col_lm,
            BETA1=self._b1, BETA2=self._b2, EPS=self._eps, GAIN=0.125, num_warps=2)
        _adam_lm_head_only_kernel[(4096 // 2,)](
            p_lm, grad_lm, m_lm, v_lm, self.head_cross, self.bf16_mirrors[id(p_lm)],
            self.lm_head_msq, self.common_step, self.lm_scalars,
            self._b1, self._b2, self._eps, BR=2, num_warps=4)
        self.lm_clock.add_(1)

    def run_5tbl_sharded(self, cut_symm):
        """Sharded 5-table ld_reduce -> Adam -> multimem.st ('r02' on Ranks {0,2} or '8way')."""
        if not self.tbl5_active:
            return
        width = self.table.shape[1]
        cut_symm.ld_reduce_5tbl_shard()
        _adam_5tbl_shard_k[(self.tbl5_words // 4, 5)](
            self._ps_4, cut_symm.tbl5_grad_shard, cut_symm.tbl5_param_shard,
            self._ms_4, self._vs_4, self._p3, self._m3, self._v3,
            self.value_axes, self._axis_rows_4, self._axis_row3,
            self.table, self.clock, self.word_clock, width, self._cols_4, self._col3,
            self._b1, self._b2, self._eps, WORDS=self.tbl5_words, BLOCK=2048, num_warps=4)
        cut_symm.publish_5tbl_shard()

    def run_5tbl_fused_persist(self, cut_symm, c_per_tbl: int = None):
        """1-kernel persistent low-CTA fused multimem.ld_reduce -> 5tbl Adam -> multimem.st."""
        if not self.tbl5_active:
            return
        c_tbl = self.tbl5_c_per_tbl if c_per_tbl is None else c_per_tbl
        width = self.table.shape[1]
        _adam_5tbl_fused_persist_k[(c_tbl, 5)](
            self._ps_4, cut_symm.tables_mc, cut_symm.tbl5_mc,
            self._ms_4, self._vs_4, self._p3, self._m3, self._v3,
            self.value_axes, self._axis_rows_4, self._axis_row3,
            self.table, self.clock, self.word_clock, width, self._cols_4, self._col3,
            self._b1, self._b2, self._eps,
            W_START=self.tbl5_w_start, WORDS=self.tbl5_words,
            BLOCK=2048, C_PER_TBL=c_tbl, num_warps=4)

    def run_lm_head_fused_persist(self, cut_symm, c_lm: int = 32, use_lm_clock: bool = True):
        """2-kernel (1-CTA common + C_LM-CTA persistent fused) multimem.ld_reduce -> lm_head Adam -> multimem.st."""
        p_lm_shard, m_lm, v_lm, col_lm = self._lm
        width = self.table.shape[1]
        clk = self.lm_clock if use_lm_clock else self.clock
        _common_adam_fused_mm_k[(1,)](
            cut_symm.lm_col_f32_mc, self.common_m, self.common_v, self.common_step,
            self.table, clk, self.lm_scalars,
            C=width, COL=col_lm,
            BETA1=self._b1, BETA2=self._b2, EPS=self._eps, GAIN=0.125, num_warps=4)
        _adam_lm_head_fused_persist_k[(c_lm,)](
            p_lm_shard, cut_symm.lm_head_mc,
            m_lm, v_lm, self.head_cross,
            cut_symm.lm_w_f32_mc, cut_symm.lm_w_bf16_mc, cut_symm.lm_msq_f32_mc,
            self.common_step, self.lm_scalars,
            self._b1, self._b2, self._eps,
            R_START=self.rank * 512, N_ROWS=512, BR=2, C_LM=c_lm, num_warps=4)
        if use_lm_clock:
            self.lm_clock.add_(1)

    def run_small_and_clock(self, cut_symm):
        """Zero-barrier 1-CTA small ld_reduce + 1-CTA small Adam + Clock increment."""
        width = self.table.shape[1]
        cut_symm.reduce_small_local()
        _adam_small_and_clock_kernel[(1,)](
            self._ps_sm, self._gs_sm, self._ms_sm, self._vs_sm, self._gates_bf,
            self.table, self.clock, self._cols_sm, width, len(self._ps_sm),
            self._b1, self._b2, self._eps, num_warps=4)
