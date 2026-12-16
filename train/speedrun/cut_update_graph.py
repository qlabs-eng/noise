"""1/8-sharded 5-table Cut Adam + early lm_head common-mode reduction + zero-barrier small param update."""
import math
import numpy as np
import torch
import torch.distributed as dist

VE_BETA2 = 0.80
VE_LEVERAGE = 0.125
import triton
import triton.language as tl


@triton.jit
def _gather_cut_embeddings_kernel(Wte, Ids, LamR, Lam0, OutEmb, OutX0, OutBlk0, OutXn0,
                                  N_TOK: tl.constexpr, BT: tl.constexpr, WordPlan=None, WordInputs=None,
                                  WordBlk0=None, WRITE_BLK0: tl.constexpr = True):
    """Gather wte rows along with x0 = rms_norm(row), blk0 = (LamR[0] + Lam0[0]) * x0, and word-level B0 inputs."""
    tok_blk = tl.program_id(0)
    t = tok_blk * BT + tl.arange(0, BT)
    col = tl.arange(0, 512)
    ids = tl.load(Ids + t).to(tl.int64)
    row_off = ids[:, None] * 512 + col[None, :]
    dst_tok = t[:, None].to(tl.int64) * 512 + col[None, :]
    e = tl.load(Wte + row_off)
    if OutEmb is not None:
        tl.store(OutEmb + dst_tok, e)
    ef = e.to(tl.float32)
    inv0 = tl.rsqrt(tl.sum(ef * ef, 1) * (1.0 / 512.0) + 1.1920928955078125e-7)
    x0_bf = (ef * inv0[:, None]).to(tl.bfloat16)
    tl.store(OutX0 + dst_tok, x0_bf)
    x0_f = x0_bf.to(tl.float32)
    lr0 = tl.load(LamR).to(tl.float32)
    l00 = tl.load(Lam0).to(tl.float32)
    blk0 = lr0 * x0_f + l00 * x0_f
    blk0_bf = blk0.to(tl.bfloat16)
    if WRITE_BLK0:
        tl.store(OutBlk0 + dst_tok, blk0_bf)
    invb = tl.rsqrt(tl.sum(blk0 * blk0, 1) * (1.0 / 512.0) + 1.1920928955078125e-7)
    normalized = (blk0 * invb[:, None]).to(tl.bfloat16)
    if OutXn0 is not None:
        tl.store(OutXn0 + dst_tok, normalized)
    if WordPlan is not None:
        word_slot = tl.load(WordPlan + N_TOK + t).to(tl.int32)
        representative = tl.load(WordPlan + word_slot).to(tl.int32)
        is_rep = t[:, None] == representative[:, None]
        w_off = word_slot[:, None].to(tl.int64) * 512 + col[None, :]
        tl.store(WordInputs + w_off, normalized, mask=is_rep)
        if WordBlk0 is not None:
            tl.store(WordBlk0 + w_off, blk0_bf, mask=is_rep)


def gather_cut_embeddings(wte: torch.Tensor, ids: torch.Tensor,
                          lam_r: torch.Tensor, lam_0: torch.Tensor, xn0_out: torch.Tensor,
                          word_plan=None, word_inputs=None, word_blk0=None, write_blk0: bool = True):
    b, t = ids.shape
    n_tok = b * t
    emb = None  # The embedding probe gathers its own rows by token id.
    x0 = torch.empty((b, t, 512), device=wte.device, dtype=torch.bfloat16)
    blk0 = torch.empty((b, t, 512), device=wte.device, dtype=torch.bfloat16) if write_blk0 else x0
    _gather_cut_embeddings_kernel[(n_tok // 4,)](
        wte, ids.contiguous().view(-1), lam_r, lam_0,
        emb, x0, blk0, xn0_out, N_TOK=n_tok, BT=4, WordPlan=word_plan, WordInputs=word_inputs,
        WordBlk0=word_blk0, WRITE_BLK0=write_blk0, num_warps=4, enable_fp_fusion=True)
    return emb, x0, blk0, xn0_out


@triton.jit
def _lm_odd_row_norm_k(LmGradShard, OutRow):
    """Row-normalize all 512 rows of 512x512 lm_grad_shard scaled by 1/sqrt(4096)."""
    pid = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, 512).to(tl.int64)
    r = tl.load(LmGradShard + pid * 512 + col, eviction_policy='evict_first').to(tl.float32)
    inv = tl.rsqrt(tl.sum(r * r, axis=0) * (1.0 / 512.0) + 1.0e-18) * 0.015625
    tl.store(OutRow + pid * 512 + col, r * inv)


@triton.jit
def _lm_col_common_adam_fused_k(
    ColMc, M, V, Step, Table, Clock, LmScalars,
    C: tl.constexpr, COL: tl.constexpr,
    BETA1: tl.constexpr, BETA2: tl.constexpr, EPS: tl.constexpr, GAIN: tl.constexpr,
    INC_CLOCK: tl.constexpr = True,
):
    """1-CTA fused multimem.ld_reduce of 512 f32 lm_head col sums + common Adam + LmScalars + optional Clock+=1."""
    l128 = tl.arange(0, 128).to(tl.uint64) * 16
    r0, r1, r2, r3 = tl.inline_asm_elementwise(
        "{multimem.ld_reduce.relaxed.sys.global.add.v4.f32 {$0,$1,$2,$3}, [$4];}",
        "=f,=f,=f,=f,l", [ColMc.to(tl.uint64) + l128],
        dtype=(tl.float32, tl.float32, tl.float32, tl.float32), is_pure=False, pack=1)
    g = tl.reshape(tl.join(tl.join(r0, r2), tl.join(r1, r3)), (512,))
    col = tl.arange(0, 512).to(tl.int64)
    t = tl.load(Clock)
    rate = tl.load(Table + t * C + COL)
    correction = tl.load(Table + t * C + COL + 1)
    tl.store(LmScalars + 0, rate)
    tl.store(LmScalars + 1, tl.rsqrt(1.0 - tl.exp2((t + 17) * math.log2(BETA2))))
    m = BETA1 * tl.load(M + col) + (1.0 - BETA1) * g
    v = BETA2 * tl.load(V + col) + (1.0 - BETA2) * g * g
    delta = -GAIN * rate * m / (tl.sqrt(v) * correction + EPS)
    tl.store(M + col, m)
    tl.store(V + col, v)
    tl.store(Step + col, delta)
    if INC_CLOCK:
        tl.store(Clock, t + 1)


@triton.jit
def _small_reduce_adam_clock_k(
    SmallMc, SmallPs, SmallMs, SmallVs, GateBf, Table, Clock, LambdaCov,
    SM_OFFS: tl.constexpr, SMALL_COLS: tl.constexpr, C: tl.constexpr, SMALL_COUNT: tl.constexpr,
    beta1: tl.constexpr, beta2: tl.constexpr, eps: tl.constexpr,
    FREEZE_STEP0: tl.constexpr = 999999, FREEZE_MAX_BLK0: tl.constexpr = -1,
    FREEZE_STEP1: tl.constexpr = 999999, FREEZE_MAX_BLK1: tl.constexpr = -1,
):
    """1-CTA fused multimem.ld_reduce of 1040 bf16 small grads + small Adam + Clock+=1."""
    t = tl.load(Clock)
    smc = SmallMc.to(tl.uint64)
    i = tl.arange(0, 8)
    z1 = tl.zeros((1,), dtype=tl.uint64)
    rr0, rr1, rr2, rr3 = tl.inline_asm_elementwise(
        "{multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {$0,$1,$2,$3}, [$4];}",
        "=r,=r,=r,=r,l", [smc + SM_OFFS[0] * 2 + z1],
        dtype=(tl.uint32, tl.uint32, tl.uint32, tl.uint32), is_pure=False, pack=1)
    g_r = _unpack_v4_bf16_to_f32_1d(rr0, rr1, rr2, rr3, 8)
    rx0, rx1, rx2, rx3 = tl.inline_asm_elementwise(
        "{multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {$0,$1,$2,$3}, [$4];}",
        "=r,=r,=r,=r,l", [smc + SM_OFFS[1] * 2 + z1],
        dtype=(tl.uint32, tl.uint32, tl.uint32, tl.uint32), is_pure=False, pack=1)
    g_x = _unpack_v4_bf16_to_f32_1d(rx0, rx1, rx2, rx3, 8)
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
    rate_r = tl.load(Table + t * C + SMALL_COLS[0])
    rate_x = tl.load(Table + t * C + SMALL_COLS[1])
    trust_ratio = (rate_x / rate_r) * tl.where(i == 1, 1.75, 1.0)
    g_x = g_x * trust_ratio
    common, difference = (g_r + g_x) * scale, (g_r - g_x) * scale
    mu = beta1 * tl.load(SmallMs[0] + i) + (1.0 - beta1) * common
    vu = beta2 * tl.load(SmallVs[0] + i) + (1.0 - beta2) * common * common
    tl.store(SmallMs[0] + i, mu)
    tl.store(SmallVs[0] + i, vu)
    mv = beta1 * tl.load(SmallMs[1] + i) + (1.0 - beta1) * difference
    vv = beta2 * tl.load(SmallVs[1] + i) + (1.0 - beta2) * difference * difference
    tl.store(SmallMs[1] + i, mv)
    tl.store(SmallVs[1] + i, vv)
    cross = beta2 * tl.load(LambdaCov + i) + (1.0 - beta2) * common * difference
    tl.store(LambdaCov + i, cross)
    # Shrink correlation in the residual/skip axes, not the 45-degree basis.
    c = cross
    ridge = 0.025
    center = 0.5 * (vu + vv)
    eu = tl.sqrt(vu + ridge * (center - vu)) + eps / inv_bc2_sqrt
    ev = tl.sqrt(vv + ridge * (center - vv)) + eps / inv_bc2_sqrt
    a = eu * eu
    d = ev * ev
    root = tl.sqrt(tl.maximum(a * d - c * c, 1.e-36))
    rescale = 1. / (inv_bc2_sqrt * root * tl.sqrt(a + d + 2. * root))
    u = ((d + root) * mu - c * mv) * rescale
    v = ((a + root) * mv - c * mu) * rescale
    delta_r, delta_x = (u + v) * scale, (u - v) * scale
    frozen_l = (i == 2) | (i == 3) | ((t >= FREEZE_STEP0) & (i <= FREEZE_MAX_BLK0)) | ((t >= FREEZE_STEP1) & (i <= FREEZE_MAX_BLK1))
    new_r = tl.where(frozen_l, rv, tl.load(SmallPs[0] + i) - rate_r * delta_r)
    proposed_x = tl.where(frozen_l, xv, tl.load(SmallPs[1] + i) - rate_x * delta_x)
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
    new_r = tl.where(frozen_l, rv, new_r)
    new_x = tl.where(frozen_l, xv, new_x)
    tl.store(SmallPs[0] + i, new_r)
    tl.store(SmallPs[1] + i, new_x)
    offs = tl.arange(0, 256)
    v32 = tl.arange(0, 32).to(tl.uint64) * 16
    for j in tl.static_range(2, SMALL_COUNT):
        gate_layer = 2 * (j - 2) + 1
        gr0, gr1, gr2, gr3 = tl.inline_asm_elementwise(
            "{multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {$0,$1,$2,$3}, [$4];}",
            "=r,=r,=r,=r,l", [smc + SM_OFFS[j] * 2 + v32],
            dtype=(tl.uint32, tl.uint32, tl.uint32, tl.uint32), is_pure=False, pack=1)
        g = _unpack_v4_bf16_to_f32_1d(gr0, gr1, gr2, gr3, 256)
        m_old = tl.load(SmallMs[j] + offs)
        v_old = tl.load(SmallVs[j] + offs)
        p_old = tl.load(SmallPs[j] + offs)
        m = beta1 * m_old + (1.0 - beta1) * g
        v = beta2 * v_old + (1.0 - beta2) * g * g
        rate = tl.load(Table + t * C + SMALL_COLS[j])
        p = p_old - rate * m / (tl.sqrt(v) * inv_bc2_sqrt + eps)
        if gate_layer <= FREEZE_MAX_BLK0:
            keep_old = (t >= FREEZE_STEP0) | (t >= FREEZE_STEP1)
            m = tl.where(keep_old, m_old, m)
            v = tl.where(keep_old, v_old, v)
            p = tl.where(keep_old, p_old, p)
        elif gate_layer <= FREEZE_MAX_BLK1:
            keep_old = t >= FREEZE_STEP1
            m = tl.where(keep_old, m_old, m)
            v = tl.where(keep_old, v_old, v)
            p = tl.where(keep_old, p_old, p)
        tl.store(SmallMs[j] + offs, m)
        tl.store(SmallVs[j] + offs, v)
        tl.store(SmallPs[j] + offs, p)
        tl.store(GateBf[j - 2] + offs, p.to(tl.bfloat16))
    tl.store(Clock, t + 1)


@triton.jit
def _adam_lm_head_shard_k(
    PShard, GShard, MShard, VShard, CrossShard, LmWBF16Mc, LmMsqMc, CommonStep, LmScalars,
    beta1: tl.constexpr, beta2: tl.constexpr, eps: tl.constexpr,
    RANK: tl.constexpr, BR: tl.constexpr, C_LM: tl.constexpr,
):
    """Low-CTA persistent 1/8-sharded lm_head Adam with fused NVSwitch multimem.st of BF16 mirror & msq."""
    pid = tl.program_id(0)
    step_size = tl.load(LmScalars + 0)
    inv_bc2_sqrt = tl.load(LmScalars + 1)
    col = tl.arange(0, 512)
    cstep = tl.load(CommonStep + col)[None, :]
    N8: tl.constexpr = (BR * 512) // 8
    v8 = tl.arange(0, N8).to(tl.uint64) * 16
    bf_mc = LmWBF16Mc.to(tl.uint64)
    msq_mc = LmMsqMc.to(tl.uint64)
    n_blk: tl.constexpr = 512 // BR
    for blk in range(pid, n_blk, C_LM):
        row = blk * BR + tl.arange(0, BR)
        offs = row[:, None].to(tl.int64) * 512 + col[None, :]
        p = tl.load(PShard + offs).to(tl.float32)
        g = tl.load(GShard + offs, eviction_policy='evict_first').to(tl.float32)
        m = tl.load(MShard + offs, eviction_policy='evict_first').to(tl.float32)
        v = tl.load(VShard + offs, eviction_policy='evict_first').to(tl.float32)
        m_new = beta1 * m + (1.0 - beta1) * g
        v_new = beta2 * v + (1.0 - beta2) * g * g
        # Control the leverage of each current observation on its own scale,
        # without changing the historical second moments for following steps.
        leverage: tl.constexpr = 0.25
        v_now = beta2 * v + (leverage * (1.0 - beta2)) * (g * g)
        mass = (1.0 - beta2) * inv_bc2_sqrt * inv_bc2_sqrt
        weight_sum = 1.0 + (leverage - 1.0) * mass
        normalization = inv_bc2_sqrt * tl.rsqrt(weight_sum)
        # First-order Gaussian self-normalization correction. A fraction
        # 1-beta1**2 of stationary momentum energy is the newest sample.
        penalty = 2.0 * (1.0 - beta1 * beta1) * mass
        restore_rms = tl.sqrt((1.0 + penalty * leverage / weight_sum) / (1.0 + penalty))
        denom = tl.sqrt(v_now) * normalization + eps
        g0, g1 = tl.split(tl.reshape(g, (BR, 256, 2)))
        pa = row[:, None].to(tl.int64) * 256 + tl.arange(0, 256)[None, :]
        cov = beta2 * tl.load(CrossShard + pa).to(tl.float32) + (1.0 - beta2) * (g0 * g1)
        tl.store(CrossShard + pa, cov.to(tl.bfloat16))
        cov_now = cov + ((leverage - 1.0) * (1.0 - beta2)) * (g0 * g1)
        v0, v1 = tl.split(tl.reshape(v_now, (BR, 256, 2)))
        corr = cov_now * tl.rsqrt(tl.maximum(v0 * v1, 1.0e-36))
        rho = 0.75 * tl.minimum(1.0, tl.maximum(-1.0, corr))
        common = tl.rsqrt(1.0 + rho)
        diff = tl.rsqrt(1.0 - rho)
        row_mean = tl.sum(v_now, axis=1) * (1. / 512.)
        v_regular = 0.5 * v_now + 0.5 * row_mean[:, None]
        new_denom = tl.sqrt(v_regular) * normalization + eps
        a, b = tl.split(tl.reshape(m_new / new_denom, (BR, 256, 2)))
        along = 0.5 * (a + b) * common
        across = 0.5 * (a - b) * diff
        proposal = tl.reshape(tl.join(along + across, along - across), (BR, 512))
        base_norm2 = tl.sum((m_new / denom) * (m_new / denom), 1)
        moved_norm2 = tl.sum(proposal * proposal, 1)
        restore = tl.sqrt(base_norm2 / tl.maximum(moved_norm2, 1.0e-30))
        p_new = (p - (step_size * restore_rms) * proposal * restore[:, None]) + cstep
        tl.store(PShard + offs, p_new)
        tl.store(MShard + offs, m_new.to(tl.bfloat16), eviction_policy='evict_first')
        tl.store(VShard + offs, v_new.to(tl.bfloat16), eviction_policy='evict_first')
        wb0, wb1, wb2, wb3 = _pack_f32_1d_to_v4_bf16(tl.reshape(p_new, (BR * 512,)), N8)
        bf_addr = bf_mc + ((RANK * 512 + blk * BR).to(tl.uint64) * 512) * 2 + v8
        tl.inline_asm_elementwise(
            "{multimem.st.relaxed.sys.global.v4.f32 [$1], {$2,$3,$4,$5}; mov.u32 $0, 0;}",
            "=r,l,r,r,r,r", [bf_addr, wb0, wb1, wb2, wb3], dtype=tl.uint32, is_pure=False, pack=1)
        msq = tl.sum(p_new * p_new, axis=1) * (1.0 / 512.0)
        msq_addr = msq_mc + (RANK * 512 + row).to(tl.uint64) * 4
        tl.inline_asm_elementwise(
            "{multimem.st.relaxed.sys.global.f32 [$1], $2; mov.u32 $0, 0;}",
            "=r,l,f", [msq_addr, msq], dtype=tl.uint32, is_pure=False, pack=1)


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
def _copy_arc_transport(Contrast, Values, Axes, Drift, BLEND: tl.constexpr,
                        ROWS: tl.constexpr = 8):
    """Transport VE along the great-circle arc of its word/head copy axis."""
    h = tl.program_id(0) * ROWS + tl.arange(0, ROWS)
    ix = h[:, None] * 64 + tl.arange(0, 64)[None, :]
    v = tl.load(Values + ix).to(tl.float32)
    x = tl.load(Contrast + ix).to(tl.float32)
    old_axis = tl.load(Axes + ix).to(tl.float32)
    old_sq = tl.sum(old_axis * old_axis, 1)
    src = old_axis * tl.rsqrt(tl.maximum(old_sq, 1.e-30))[:, None]
    axis = x * tl.rsqrt(tl.maximum(tl.sum(x * x, 1), 1.e-30))[:, None]
    blend = src + BLEND * (axis - src)
    dst = blend * tl.rsqrt(tl.maximum(tl.sum(blend * blend, 1), 1.e-30))[:, None]

    # Rotate the parallel component with the axis; shortest-arc transport of its tangent.
    parallel = tl.sum(v * src, 1)
    tangent = v - src * parallel[:, None]
    cosine = tl.sum(src * dst, 1)
    correction = tl.sum(tangent * dst, 1) / tl.maximum(1.0 + cosine, 1.e-6)
    shift = parallel[:, None] * (dst - src) - correction[:, None] * (dst + src)
    tl.store(Drift + ix, tl.where(old_sq[:, None] > 0, shift, 0.0))
    tl.store(Axes + ix, axis)


@triton.jit
def _adam_5tbl_fused_persist_k(
    Ps, TblGradMc, TblParamMc, Ms, Vs, P3, M3, V3,
    Axes, SelfLogitAxes, CopyDrift, AXIS_ROWS: tl.constexpr, AXIS_ROW3: tl.constexpr,
    Table, Clock, WordClock, VeWordClock, Mobility, C: tl.constexpr, COLS: tl.constexpr, COL3: tl.constexpr,
    beta1: tl.constexpr, beta2: tl.constexpr, beta2_ve: tl.constexpr, ve_leverage: tl.constexpr, eps: tl.constexpr,
    W_START: tl.constexpr, WORDS: tl.constexpr, BLOCK: tl.constexpr,
    C_PER_TBL: tl.constexpr, FREEZE_VE1: tl.constexpr, K_OFF: tl.constexpr = 0,
):
    """Persistent low-CTA 1-kernel fused multimem.ld_reduce -> 5tbl Adam -> multimem.st. Grid: (C_PER_TBL, 5)."""
    pid = tl.program_id(0).to(tl.int64)
    k = tl.program_id(1) + K_OFF
    t = tl.load(Clock)
    g_mc = TblGradMc.to(tl.uint64)
    p_mc = TblParamMc.to(tl.uint64)
    N8: tl.constexpr = BLOCK // 8
    v8 = tl.arange(0, N8).to(tl.uint64)
    TBL_4MB: tl.constexpr = 4096 * 512 * 2

    # VE3 is permanently retired in Cut (grid.y <= 4); omit dead k==4 branch to reduce register/icache pressure.

    if (k == 0) & (t >= FREEZE_VE1):
        return
    n_blk: tl.constexpr = (WORDS * 512) // BLOCK
    for j in tl.static_range(4):
        if k == j:
            step_size = tl.load(Table + t * C + COLS[j])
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
                if AXIS_ROWS[j] < 0:
                    v_new = beta2 * v + (1.0 - beta2) * mean_square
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
                    word = blk * (BLOCK // 512) + tl.arange(0, BLOCK // 512)
                    msq_w = tl.reshape(mean_square, (BLOCK // 512, 8))
                    v_w = tl.reshape(v, (BLOCK // 512, 8))
                    hits = tl.max(msq_w, 1) > 0.0
                    old_age = tl.load(VeWordClock + j * WORDS + word)
                    age = old_age + hits.to(tl.int32)
                    tl.store(VeWordClock + j * WORDS + word, age)
                    age_index = tl.maximum(age - 1, 0)
                    local_corr = tl.load(Table + age_index * C + COLS[j] + 1)
                    v_upd = beta2_ve * v_w + (1.0 - beta2_ve) * msq_w
                    v_new_w = tl.where(hits[:, None], v_upd, v_w)
                    v_new = tl.reshape(v_new_w, (BLOCK // 64,))
                    use_adopt = (hits & (old_age > 0))[:, None] & (v_w > 0.0)
                    v_ad = beta2_ve * v_w + (ve_leverage * (1.0 - beta2_ve)) * msq_w
                    v_now_w = tl.where(use_adopt, v_ad, v_new_w)
                    mass = (1.0 - beta2_ve) * local_corr * local_corr
                    weight_sum = 1.0 + (ve_leverage - 1.0) * mass
                    norm_ad = local_corr * tl.rsqrt(weight_sum)
                    penalty = 2.0 * (1.0 - beta1 * beta1) * mass
                    restore_rms = tl.sqrt((1.0 + penalty * ve_leverage / weight_sum) / (1.0 + penalty))
                    eff_norm_w = tl.where(use_adopt, norm_ad[:, None], local_corr[:, None])
                    eff_rms_w = tl.where(use_adopt, restore_rms[:, None], 1.0)
                    denom_w = tl.sqrt(v_now_w) * eff_norm_w + eps
                    scale_g = tl.reshape((step_size * eff_rms_w) / denom_w, (BLOCK // 64,))
                    delta = tl.reshape(m_new, (BLOCK // 64, 64)) * scale_g[:, None]
                if AXIS_ROWS[j] >= 0:
                    axis = tl.reshape(tl.load(Axes + 512 * AXIS_ROWS[j] + offs % 512), (BLOCK // 64, 64))
                    along = tl.sum(delta * axis, 1)
                    original_squared = tl.sum(delta * delta, 1)
                    shaped = delta + along[:, None] * axis
                    if j == 1 or j == 2:
                        code = tl.load(SelfLogitAxes + (j - 1) * 512 * 512 + offs, eviction_policy='evict_first')
                        copy_axis = tl.reshape(code.to(tl.float32), (BLOCK // 64, 64))
                        self_logit = tl.sum(shaped * copy_axis, 1)
                        shaped = shaped + (4.0 - 1.0) * self_logit[:, None] * copy_axis
                    shaped_squared = tl.sum(shaped * shaped, 1)
                    restore_length = tl.sqrt(original_squared / tl.maximum(shaped_squared, 1.0e-30))
                    mobility = tl.load(Mobility + W_START + groups // 8)
                    delta = shaped * (restore_length * mobility)[:, None]
                p_new = p - tl.reshape(delta, (BLOCK,))
                if j == 1 or j == 2:
                    if (t == 4) | (t == 8) | ((t > 0) & (t % 16 == 0)):
                        drift = tl.load(CopyDrift + (j - 1) * 512 * 512 + offs, eviction_policy='evict_first')
                        p_new += drift.to(tl.float32)
                if AXIS_ROWS[j] < 0:
                    old_row = tl.reshape(p, (BLOCK // 512, 512))
                    update_row = tl.reshape(delta, (BLOCK // 512, 512))
                    old_sq = tl.sum(old_row * old_row, axis=1)
                    update_sq = tl.sum(update_row * update_row, axis=1)
                    target_sq = old_sq + (1.0) * update_sq
                    safe_sq = tl.maximum(old_sq, 1.0e-30)
                    radial_fraction = tl.sum(old_row * update_row, axis=1) / safe_sq
                    tangent = update_row - old_row * radial_fraction[:, None]
                    rotation = old_row * (tl.sqrt(target_sq / safe_sq)[:, None]) - tangent
                    actual_sq = tl.sum(rotation * rotation, axis=1)
                    scale = tl.sqrt(target_sq / tl.maximum(actual_sq, 1.0e-30))
                    p_new = tl.reshape(rotation * scale[:, None], (BLOCK,))
                wb0, wb1, wb2, wb3 = _pack_f32_1d_to_v4_bf16(p_new, N8)
                tl.inline_asm_elementwise(
                    "{multimem.st.relaxed.sys.global.v4.f32 [$1], {$2,$3,$4,$5}; mov.u32 $0, 0;}",
                    "=r,l,r,r,r,r", [p_mc + p_base + w_byte, wb0, wb1, wb2, wb3], dtype=tl.uint32, is_pure=False, pack=1)
                tl.store(Ms[j] + offs, m_new.to(tl.bfloat16), eviction_policy='evict_first')
                tl.store(Vs[j] + groups, v_new.to(tl.bfloat16), eviction_policy='evict_first')


class AdamGraphs:
    def __init__(self, cut, optimizer, schedule, settings, horizon, bf16_mirrors, lm_head_msq,
                 freeze_step0=999999, freeze_max_blk0=-1, freeze_step1=999999, freeze_max_blk1=-1):
        self.cut, self.optimizer = cut, optimizer
        self.freeze_step0, self.freeze_max_blk0 = int(freeze_step0), int(freeze_max_blk0)
        self.freeze_step1, self.freeze_max_blk1 = int(freeze_step1), int(freeze_max_blk1)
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
        self._hm_eye15 = 1.5 * self.head_eye
        self.head_gram = self.head_eye.clone()
        self.head_metric = a.cut_symm.head_metric_bf16
        self.head_metric.copy_(self.head_eye)
        self.head_metric_local = torch.empty((512, 512), device=self.device, dtype=torch.bfloat16)
        self._hm_row = torch.empty((512, 512), device=self.device, dtype=torch.float32)
        self._hm_q = torch.empty((512, 512), device=self.device, dtype=torch.float32)
        self._hm_y = torch.empty((512, 512), device=self.device, dtype=torch.float32)
        self._hm_z = torch.empty((512, 512), device=self.device, dtype=torch.float32)
        self._hm_y2 = torch.empty((512, 512), device=self.device, dtype=torch.float32)
        self._hm_z2 = torch.empty((512, 512), device=self.device, dtype=torch.float32)
        self._hm_graph = None
        self.lm_grad_pre = torch.empty((512, 512), device=self.device, dtype=torch.bfloat16)
        self.value_layers = (1, 3, 5, 7)
        self.value_axis_row = {id(cut.model.value_embeds[str(layer)].weight): row
                               for row, layer in enumerate(self.value_layers)}
        self.value_axes = torch.zeros(4, 512, device=self.device)
        self.self_logit_axes = torch.zeros(2, 512, 512, dtype=torch.bfloat16, device=self.device)
        self.copy_drift = torch.zeros_like(self.self_logit_axes)
        self.ve_mobility = torch.ones(4096, device=self.device)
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
        q_idx = 0
        for t, group_steps in enumerate(schedule, 1):
            step = sum(group_steps) / len(group_steps)
            factor = settings.final + (1 - settings.final) * (min(1.0,
                ((horizon - step + 1) / horizon) / settings.warmdown) ** 1.75)
            row = []
            if len(group_steps) > 2:
                frac_wide = min(1., (len(group_steps) - 2) / 2)
                frac = min(1.0, q_idx / 15.0)
                cap_ad = 1.1 + (1.44 - 1.1) * frac
                eff_mult = min(1.0 + (cap_ad - 1.0) * frac_wide, factor * (1.0 + 0.85 * frac_wide))
                sc_w = max(1., len(group_steps) / 4)
                if sc_w > 1.0:
                    p_f1 = max(0.0, min(1.0, (step - 721) / max(1.0, horizon - 721)))
                    eff_mult *= sc_w ** (0.85 - 0.50 * p_f1)
                q_idx += 1
            else:
                eff_mult = factor
            for group in self.adam.param_groups:
                b1, b2 = group['betas']
                is_ve_grp = all(id(p) in self.value_axis_row for p in group['params'])
                b2_eff = VE_BETA2 if is_ve_grp else b2
                lr = group['lr'] * eff_mult * settings.wide_lr_scale
                bc1 = float(np.float32(1 - b1 ** t))
                row += [float(np.float32(lr / bc1)), float(np.float32(1.0 / math.sqrt(1 - b2_eff ** t)))]
            rows.append(row)
        self.table = torch.tensor(rows, dtype=torch.float32, device=self.device)
        self.word_clock = torch.zeros(rows_tbl, device=self.device, dtype=torch.int32)
        self.ve_word_clock = torch.zeros((3, rows_tbl), device=self.device, dtype=torch.int32)
        self.lambda_cov = torch.zeros(8, device=self.device, dtype=torch.float32)
        self._bind_sharded_meta()

    def prepare_ve_mobility(self, confidence):
        mobility = (-0.1875 * confidence.flatten()).exp2()
        self.ve_mobility.copy_(mobility * torch.rsqrt(mobility.square().mean()))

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
        self._sm_offs = tuple(int(self.cut.attention_layout.slices[id(p)].start - rest0) for p in self._ps_sm)
        assert all(o % 8 == 0 for o in self._sm_offs)
        self._gs_sm = tuple(
            cs.small_reduced[self.cut.attention_layout.slices[id(p)].start - rest0 :
                             self.cut.attention_layout.slices[id(p)].stop - rest0]
            for p in self._ps_sm)

    def prepare_self_logit_axes(self, weights):
        start = self.tbl5_w_start
        head = weights['lm_head']
        centered = head[start:start + 512].float() - head.mean(dim=0, dtype=torch.float32)
        code = centered.to(torch.bfloat16)
        for i, layer in enumerate((5, 7)):
            writer = weights[f'transformer.h.{layer}.attn.c_proj']
            contrast = torch.mm(code, writer, out_dtype=torch.float32).view(512, 8, 64)
            _copy_arc_transport[(512,)](
                contrast, self._ps_4[i + 1], self.self_logit_axes[i], self.copy_drift[i], 0.5, num_warps=4)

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
        xs.extend((self.lambda_cov, self.lm_head_msq, self.common_m, self.common_v, self.common_step))
        xs.extend((self.anvil._scalars, self.clock, self.lm_clock, self.head_cross, self.word_clock, self.ve_word_clock, self.head_gram, self.head_metric))
        return xs

    def snapshot(self):
        return [x.clone() for x in self.tensors()]

    def restore(self, values):
        for x, value in zip(self.tensors(), values):
            x.copy_(value)

    def run_lm_head_sharded(self, cut_symm, use_lm_clock: bool = True):
        """Fast 1/8-sharded lm_head Adam: fused col+common+clk + c64 ld_reduce + BR=2/C128."""
        p_lm_shard, m_lm, v_lm, col_lm = self._lm
        width = self.table.shape[1]
        clk = self.lm_clock if use_lm_clock else self.clock
        _lm_col_common_adam_fused_k[(1,)](
            cut_symm.lm_col_f32_mc, self.common_m, self.common_v, self.common_step,
            self.table, clk, self.lm_scalars,
            C=width, COL=col_lm,
            BETA1=self._b1, BETA2=self._b2, EPS=self._eps, GAIN=0.125,
            INC_CLOCK=use_lm_clock, num_warps=4)
        cut_symm.ld_reduce_lm_shard()
        torch.mm(cut_symm.lm_grad_shard, self.head_metric, out=self.lm_grad_pre)
        _adam_lm_head_shard_k[(128,)](
            p_lm_shard, self.lm_grad_pre, m_lm, v_lm, self.head_cross,
            cut_symm.lm_w_bf16_mc, cut_symm.lm_msq_f32_mc,
            self.common_step, self.lm_scalars,
            self._b1, self._b2, self._eps, RANK=self.rank, BR=2, C_LM=128, num_warps=4)

    def run_hm_local_cov(self, cut_symm):
        """All-rank local 512x512 row-normalized lm_grad covariance (~12us on _lm_stream before bar4)."""
        _lm_odd_row_norm_k[(512,)](cut_symm.lm_grad_shard, self._hm_row, num_warps=4)
        torch.mm(self._hm_row.T, self._hm_row, out=cut_symm.head_cov_f32)

    def run_hm_rank3_solve_publish(self, cut_symm):
        """Idle Rank-3 only exact 11-iter IEEE FP32 NS via zero-alloc addmm + 0.5us multimem.st -> head_metric_mc."""
        cut_symm.ld_reduce_head_cov()
        self.head_gram.lerp_(cut_symm.head_cov_red, 0.35)
        torch.add(self.head_gram, self.head_eye, alpha=0.04, out=self._hm_y)
        scale = self._hm_y.norm().clamp_min(1.0e-6)
        self._hm_y.div_(scale)
        self._hm_z.copy_(self.head_eye)
        y, z, y2, z2, q = self._hm_y, self._hm_z, self._hm_y2, self._hm_z2, self._hm_q
        for _ in range(11):
            torch.addmm(self._hm_eye15, z, y, beta=1.0, alpha=-0.5, out=q)
            torch.mm(y, q, out=y2)
            torch.mm(q, z, out=z2)
            y, y2 = y2, y
            z, z2 = z2, z
        self.head_metric_local.copy_(z * scale.rsqrt())
        cut_symm.publish_bf16(self.head_metric_local, cut_symm.head_metric_mc, ctas=32)

    def run_5tbl_fused_persist(self, cut_symm, c_per_tbl: int = None, freeze_ve1_skip: bool = False):
        """1-kernel persistent low-CTA fused multimem.ld_reduce -> 5tbl Adam -> multimem.st."""
        if not self.tbl5_active:
            return
        c_tbl = (16 if self.tbl5_words == 512 else self.tbl5_c_per_tbl) if c_per_tbl is None else c_per_tbl
        nw_5 = 8 if self.tbl5_words == 512 else 4
        width = self.table.shape[1]
        k_off = 1 if freeze_ve1_skip else 0
        _adam_5tbl_fused_persist_k[(c_tbl, 4 - k_off)](
            self._ps_4, cut_symm.tables_mc, cut_symm.tbl5_mc,
            self._ms_4, self._vs_4, self._p3, self._m3, self._v3,
            self.value_axes, self.self_logit_axes, self.copy_drift, self._axis_rows_4, self._axis_row3,
            self.table, self.clock, self.word_clock, self.ve_word_clock, self.ve_mobility, width, self._cols_4, self._col3,
            self._b1, self._b2, VE_BETA2, VE_LEVERAGE, self._eps,
            W_START=self.tbl5_w_start, WORDS=self.tbl5_words,
            BLOCK=2048, C_PER_TBL=c_tbl, FREEZE_VE1=self.freeze_step1, K_OFF=k_off, num_warps=nw_5)

    def run_small_and_clock(self, cut_symm):
        """1-CTA fused multimem.ld_reduce + small Adam + Clock increment."""
        width = self.table.shape[1]
        _small_reduce_adam_clock_k[(1,)](
            cut_symm.small_mc, self._ps_sm, self._ms_sm, self._vs_sm, self._gates_bf,
            self.table, self.clock, self.lambda_cov, self._sm_offs, self._cols_sm, width, len(self._ps_sm),
            self._b1, self._b2, self._eps,
            FREEZE_STEP0=self.freeze_step0, FREEZE_MAX_BLK0=self.freeze_max_blk0,
            FREEZE_STEP1=self.freeze_step1, FREEZE_MAX_BLK1=self.freeze_max_blk1, num_warps=4)
