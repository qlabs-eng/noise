"""ANVIL's polar map as fp16 Triton kernels with fp32 accumulation, and the Cut's ANVIL steps for this rank's MLP, V/O
and Q/K matrices. Symmetric products are computed on the upper-triangle tiles and mirrored."""
import torch
import triton
import triton.language as tl


# The polar map's quintic steps (a, b, c): s = X @ X^T, X <- a X + (b s + c s @ s) @ X. With the degree-9 steps they
# take singular values in [0.0023, 1 / 1.1] into [0.968, 1.032]; the callers scale every input to Frobenius norm
# 1 / margin (1.1 in run.py).
QUINTIC_STEPS = (
    (8.235015700009, -26.935737500492, 22.573404946721),
    (4.040277833713, -3.303997180868, 0.696559392674),
)
# Degree-9 steps as (centre, q0, q1, p0, p1, p2): t = X@X^T / centre - I,
# X <- (q0 I + q1 t + t^2 (p0 I + p1 t + p2 t^2)) @ X.
NONIC_STEPS = (
    (1.674697974002, 1.031046131046, 1.061976891614, -3.192903157013, -3.629151671835, 5.577703722647),
    (1.267254633779, 0.888977334975, -0.296332600520, 0.238756551594, -0.863718847273, 0.680334060105),
)


@triton.jit
def _tile(pid, NN: tl.constexpr, BM: tl.constexpr):
    """The rows and columns of BM x BM tile pid in a grid with NN tiles a row."""
    return (pid // NN) * BM + tl.arange(0, BM), (pid % NN) * BM + tl.arange(0, BM)


@triton.jit
def _tri_tile(pid, NT: tl.constexpr, BM: tl.constexpr):
    """Upper-triangle tile (pm, pn) of program pid in an NT x NT grid, with its rows and columns."""
    pm = (pid >= NT).to(tl.int32)
    for i in tl.static_range(2, NT):
        pm += (pid >= i * NT - (i * (i - 1)) // 2).to(tl.int32)
    row_start = pm * NT - (pm * (pm - 1)) // 2
    pn = pm + (pid - row_start)
    return pm, pn, pm * BM + tl.arange(0, BM), pn * BM + tl.arange(0, BM)


@triton.jit
def _mm_tile(A, B, b, rm, rn, M: tl.constexpr, N: tl.constexpr, BM: tl.constexpr):
    """Rows rm and columns rn of A[b] @ B[b] in fp32; A: (B, M, M), B: (B, M, N)."""
    rk = tl.arange(0, 64)
    a_ptr = A + b * (M * M) + rm[:, None] * M + rk[None, :]
    b_ptr = B + b * (M * N) + rk[:, None] * N + rn[None, :]
    acc = tl.zeros((BM, BM), dtype=tl.float32)
    for _ in range(0, M, 64):
        acc = tl.dot(tl.load(a_ptr), tl.load(b_ptr), acc)
        a_ptr += 64
        b_ptr += 64 * N
    return acc


@triton.jit
def _bmm_xxt_sym_kernel(X, Out, M: tl.constexpr, K: tl.constexpr, BM: tl.constexpr, INV_C: tl.constexpr = 0.0):
    """Out[b] = X[b] @ X[b]^T, or X[b] @ X[b]^T * INV_C - I unless INV_C is 0; X: (B, M, K)."""
    b = tl.program_id(1).to(tl.int64)
    pm, pn, rm, rn = _tri_tile(tl.program_id(0), M // BM, BM)
    rk = tl.arange(0, 64)
    a_ptr = X + b * (M * K) + rm[:, None] * K + rk[None, :]
    b_ptr = X + b * (M * K) + rn[:, None] * K + rk[None, :]
    acc = tl.zeros((BM, BM), dtype=tl.float32)
    for _ in range(0, K, 64):
        acc = tl.dot(tl.load(a_ptr), tl.trans(tl.load(b_ptr)), acc)
        a_ptr += 64
        b_ptr += 64
    val = acc.to(tl.float16)
    if INV_C != 0.0:
        if pm == pn:
            eye = (rm[:, None] == rn[None, :]).to(tl.float32)
            val = (val.to(tl.float32) * INV_C - eye).to(tl.float16)
        else:
            val = (val.to(tl.float32) * INV_C).to(tl.float16)
    base = b * (M * M)
    tl.store(Out + base + rm[:, None] * M + rn[None, :], val)
    if pm != pn:
        tl.store(Out + base + rn[:, None] * M + rm[None, :], tl.trans(val))


@triton.jit
def _bmm_poly2_sym_kernel(R, Z, BETA: tl.constexpr, GAMMA: tl.constexpr, M: tl.constexpr, BM: tl.constexpr,
                          EYE: tl.constexpr = 0.0, R2=None, Q=None, ALPHA: tl.constexpr = 0.0):
    """Z = BETA * R + GAMMA * (R @ R) + EYE * I; if given, R2 = R @ R and Q = Z + ALPHA * I."""
    b = tl.program_id(1).to(tl.int64)
    pm, pn, rm, rn = _tri_tile(tl.program_id(0), M // BM, BM)
    r2 = _mm_tile(R, R, b, rm, rn, M, M, BM).to(tl.float16)
    base = b * (M * M)
    off = base + rm[:, None] * M + rn[None, :]
    r_tile = tl.load(R + off).to(tl.float32)
    if EYE != 0.0:
        if pm == pn:
            eye = (rm[:, None] == rn[None, :]).to(tl.float32)
            z_val = (EYE * eye + BETA * r_tile + GAMMA * r2.to(tl.float32)).to(tl.float16)
        else:
            z_val = (BETA * r_tile + GAMMA * r2.to(tl.float32)).to(tl.float16)
    else:
        z_val = (BETA * r_tile + GAMMA * r2.to(tl.float32)).to(tl.float16)
    tl.store(Z + off, z_val)
    if R2 is not None:
        tl.store(R2 + off, r2)
    if Q is not None:
        if pm == pn:
            eye = (rm[:, None] == rn[None, :]).to(tl.float32)
            q_val = (z_val.to(tl.float32) + ALPHA * eye).to(tl.float16)
        else:
            q_val = z_val
        tl.store(Q + off, q_val)
    if pm != pn:
        off_t = base + rn[:, None] * M + rm[None, :]
        z_t = tl.trans(z_val)
        tl.store(Z + off_t, z_t)
        if R2 is not None:
            tl.store(R2 + off_t, tl.trans(r2))
        if Q is not None:
            tl.store(Q + off_t, z_t)


@triton.jit
def _bmm_axpy_sym_kernel(A, B, C, Out, ALPHA: tl.constexpr, M: tl.constexpr, BM: tl.constexpr,
                         EYE: tl.constexpr = 0.0):
    """Out[b] = ALPHA * C[b] + A[b] @ B[b] + EYE * I for commuting symmetric A[b] and B[b]."""
    b = tl.program_id(1).to(tl.int64)
    pm, pn, rm, rn = _tri_tile(tl.program_id(0), M // BM, BM)
    ab = _mm_tile(A, B, b, rm, rn, M, M, BM).to(tl.float16).to(tl.float32)
    base = b * (M * M)
    off = base + rm[:, None] * M + rn[None, :]
    c_tile = tl.load(C + off).to(tl.float32)
    if EYE != 0.0:
        if pm == pn:
            eye = (rm[:, None] == rn[None, :]).to(tl.float32)
            val = (EYE * eye + ALPHA * c_tile + ab).to(tl.float16)
        else:
            val = (ALPHA * c_tile + ab).to(tl.float16)
    else:
        val = (ALPHA * c_tile + ab).to(tl.float16)
    tl.store(Out + off, val)
    if pm != pn:
        tl.store(Out + base + rn[:, None] * M + rm[None, :], tl.trans(val))


@triton.jit
def _bmm_axpy_kernel(A, B, Out, M: tl.constexpr, N: tl.constexpr, BM: tl.constexpr, ALPHA: tl.constexpr = 0.0,
                     PartSq=None):
    """Out[b] = A[b] @ B[b] + ALPHA * B[b]; PartSq[b], if given: the fp32 product's sum of squares by tile."""
    pid = tl.program_id(0)
    b = tl.program_id(1).to(tl.int64)
    rm, rn = _tile(pid, N // BM, BM)
    acc = _mm_tile(A, B, b, rm, rn, M, N, BM)
    out_off = b * (M * N) + rm[:, None] * N + rn[None, :]
    if ALPHA != 0.0:
        c_tile = tl.load(B + out_off).to(tl.float32)
        val = (ALPHA * c_tile + acc.to(tl.float16).to(tl.float32)).to(tl.float16)
    else:
        val = acc.to(tl.float16)
    tl.store(Out + out_off, val)
    if PartSq is not None:
        tl.store(PartSq + b * ((M // BM) * (N // BM)) + pid, tl.sum(tl.sum(acc * acc, axis=1), axis=0))


# Scalars: this update's row of run.py's scalar_schedule, (beta, fast beta, slow beta, fast weight, lane beta, lr, wd).

@triton.jit
def _sum_shards(G, offs, SENDER_STRIDE: tl.constexpr):
    """The eight ranks' bf16 gradient shards at offs, summed in fp32, and the sum of their squares."""
    g = tl.zeros(offs.shape, dtype=tl.float32)
    sq = tl.zeros(offs.shape, dtype=tl.float32)
    for sender in tl.static_range(8):
        xk = tl.load(G + sender * SENDER_STRIDE + offs, eviction_policy='evict_first').to(tl.float32)
        g += xk
        sq += xk * xk
    return g, sq


@triton.jit
def _clip(rv, row_ms):
    """The scale limiting a row's innovation to an RMS of 2 * sqrt(rv), and rv's update with its scaled mean square."""
    scale = tl.where(rv > 0.0, tl.minimum(1.0, 2.0 * tl.sqrt(rv) * tl.rsqrt(row_ms + 1e-24)), 1.0).to(tl.float32)
    ms_upd = row_ms * (scale * scale)
    return scale, tl.where(rv > 0.0, 0.90 * rv + 0.10 * ms_upd, ms_upd).to(tl.float32)


@triton.jit
def _average(f, s, r_eff, Scalars):
    """The new fast and slow averages of g' = f + r_eff, and the polar's input m."""
    beta = tl.load(Scalars + 0)
    fbeta = tl.load(Scalars + 1)
    sbeta = tl.load(Scalars + 2)
    wt = tl.load(Scalars + 3)
    g_eff = f + r_eff
    fn = f + (1.0 - fbeta) * r_eff
    sn = s + (1.0 - sbeta) * (g_eff - s)
    mix = wt * fn + (1.0 - wt) * sn
    return fn, sn, g_eff + beta * (mix - g_eff)


@triton.jit
def _agree_gain(PartGV, k, Ema, AgreeGain, NP: tl.constexpr):
    """k's step gain rho / (rho's average, updated at Ema) in [0.75, 1.30], rho its cross-rank coherence from PartGV."""
    p = tl.arange(0, NP)
    g_sq = tl.sum(tl.load(PartGV + (k * 2 + 0) * NP + p), axis=0)
    v_sq = tl.sum(tl.load(PartGV + (k * 2 + 1) * NP + p), axis=0)
    rho = tl.sqrt(tl.maximum(1.0 - v_sq / (g_sq + 1e-30), 0.04))
    ema = tl.load(Ema)
    ema_new = tl.where(g_sq > 0.0, tl.where(ema > 0.0, 0.96 * ema + 0.04 * rho, rho), ema).to(tl.float32)
    gain = tl.where(g_sq > 0.0, tl.minimum(tl.maximum(rho / tl.maximum(ema_new, 1e-6), 0.75), 1.30),
                    1.0).to(tl.float32)
    tl.store(Ema, ema_new)
    tl.store(AgreeGain + k, gain)


@triton.jit
def _mlp_momentum(G0, F0, S0, M0, RV0, G1, F1, S1, M1, RV1, Alpha, PartSq, PartGV, Scalars,
                  SENDER_STRIDE: tl.constexpr):
    """The polar's input m (_average) in fp32 for c_fc (k = 0) and mlp.c_proj (k = 1), from the summed gradient shards
    with each row's innovation g - F limited (_clip). F, S and RV0 are first carried over the last rescaling Alpha."""
    bid = tl.program_id(0)
    k = tl.program_id(1)
    if k == 0:
        rows = bid * 4 + tl.arange(0, 4)
        offs0 = rows[:, None].to(tl.int64) * 512 + tl.arange(0, 512)[None, :]
        inv_a0 = 1.0 / tl.load(Alpha + rows)
        g0, sq0 = _sum_shards(G0, offs0, SENDER_STRIDE)
        part_g = tl.sum(tl.sum(g0 * g0, axis=1), axis=0)
        part_v = tl.maximum(tl.sum(tl.sum(sq0, axis=1), axis=0) - 0.125 * part_g, 0.0) * (8.0 / 7.0)
        f0 = tl.load(F0 + offs0) * inv_a0[:, None]
        s0 = tl.load(S0 + offs0) * inv_a0[:, None]
        r0 = g0 - f0
        row_ms0 = tl.sum(r0 * r0, axis=1) * (1.0 / 512.0)
        scale0, rv_new0 = _clip(tl.load(RV0 + rows) * (inv_a0 * inv_a0), row_ms0)
        tl.store(RV0 + rows, rv_new0)
        fn0, sn0, m0 = _average(f0, s0, r0 * scale0[:, None], Scalars)
        tl.store(F0 + offs0, fn0)
        tl.store(S0 + offs0, sn0)
        tl.store(M0 + offs0, m0)
        part_sq = tl.sum(tl.sum(m0 * m0, axis=1), axis=0)
    else:
        cols1 = tl.arange(0, 2048)
        offs1 = bid.to(tl.int64) * 2048 + cols1
        a1 = tl.load(Alpha + cols1)
        a1_sq = a1 * a1
        g1, sq1 = _sum_shards(G1, offs1, SENDER_STRIDE)
        part_g = tl.sum(g1 * g1, axis=0)
        part_v = tl.maximum(tl.sum(sq1, axis=0) - 0.125 * part_g, 0.0) * (8.0 / 7.0)
        f1 = tl.load(F1 + offs1) * a1_sq
        s1 = tl.load(S1 + offs1) * a1_sq
        r1 = g1 - f1
        row_ms1 = tl.sum(r1 * r1, axis=0) * (1.0 / 2048.0)
        scale1, rv_new1 = _clip(tl.load(RV1 + bid), row_ms1)
        tl.store(RV1 + bid, rv_new1)
        fn1, sn1, m1 = _average(f1, s1, r1 * scale1, Scalars)
        tl.store(F1 + offs1, fn1)
        tl.store(S1 + offs1, sn1)
        tl.store(M1 + offs1, m1)
        part_sq = tl.sum(m1 * m1, axis=0)
    tl.store(PartSq + k * 512 + bid, part_sq)
    tl.store(PartGV + (k * 2 + 0) * 512 + bid, part_g)
    tl.store(PartGV + (k * 2 + 1) * 512 + bid, part_v)


@triton.jit
def _mlp_normalize(M0, M1, PartSq, PartGV, AgreeEma0, AgreeEma1, AgreeGain, OutX, MARGIN: tl.constexpr):
    """m / (MARGIN * its Frobenius norm + 1e-6) in fp16, c_fc's transposed; program 0 runs _agree_gain."""
    pid = tl.program_id(0)
    k = tl.program_id(1)
    sq = tl.sum(tl.load(PartSq + k * 512 + tl.arange(0, 512)), axis=0)
    if pid == 0:
        ema_ptr = AgreeEma0 if k == 0 else AgreeEma1
        _agree_gain(PartGV, k, ema_ptr, AgreeGain, 512)
    inv = 1.0 / (MARGIN * tl.sqrt(sq) + 1e-6)
    rm, rn = _tile(pid, 32, 64)
    if k == 0:
        tile = tl.load(M0 + rn[:, None].to(tl.int64) * 512 + rm[None, :])
        val = (tl.trans(tile) * inv).to(tl.float16)
    else:
        tile = tl.load(M1 + rm[:, None].to(tl.int64) * 2048 + rn[None, :])
        val = (tile * inv).to(tl.float16)
    tl.store(OutX + k.to(tl.int64) * (512 * 2048) + rm[:, None].to(tl.int64) * 2048 + rn[None, :], val)


@triton.jit
def _mlp_lane_gain(Polar, E0, E1, OutGain, OutNorms, OutWeightNorms, Alpha, Scalars, KAPPA: tl.constexpr):
    """Each matrix's 2,048 lanes (c_fc's rows, c_proj's columns): the energy, the polar's running lane mean square, and
    the gain energy^-0.75. k = 0 writes Alpha = (KAPPA * |c_proj column| / |c_fc row|)^(1/3), clamped to [0.5, 2]."""
    pid = tl.program_id(0)
    k = tl.program_id(1)
    lane_beta = tl.load(Scalars + 4)
    h = pid * 32 + tl.arange(0, 32)
    acc = tl.zeros((32,), dtype=tl.float32)
    base = Polar + k.to(tl.int64) * (512 * 2048)
    for d0 in range(0, 512, 64):
        d = d0 + tl.arange(0, 64)
        u = tl.load(base + d[:, None].to(tl.int64) * 2048 + h[None, :]).to(tl.float32)
        acc += tl.sum(u * u, axis=0)
    lm = acc * (1.0 / 512.0)
    e_ptr = E0 if k == 0 else E1
    e = tl.load(e_ptr + h)
    en = e + (1.0 - lane_beta) * (lm - e)
    tl.store(e_ptr + h, en)
    en_c = tl.maximum(en, 1e-6)
    g = tl.rsqrt(en_c) * tl.rsqrt(tl.sqrt(en_c))
    tl.store(OutGain + k * 2048 + h, g)
    tl.store(OutNorms + k * 2 * 64 + pid, tl.sum(lm, axis=0))
    tl.store(OutNorms + (k * 2 + 1) * 64 + pid, tl.sum(lm * g * g, axis=0))
    if k == 0:
        a_n = tl.load(OutWeightNorms + h)
        b_n = tl.load(OutWeightNorms + 2048 + h)
        valid = (a_n > 1e-6) & (a_n < 1e6) & (b_n > 1e-6) & (b_n < 1e6)
        ratio = (KAPPA * tl.maximum(b_n, 1e-8)) / tl.maximum(a_n, 1e-8)
        alpha_n = tl.where(valid, tl.exp(tl.log(ratio) * (1.0 / 3.0)), 1.0)
        alpha_n = tl.minimum(tl.maximum(alpha_n, 0.5), 2.0).to(tl.float32)
        tl.store(Alpha + h, alpha_n)


@triton.jit
def _mlp_weight_step(Polar, Gain, NormParts, AgreeGain, W0, S0, Send0, W1, S1, Send1, OutWeightNorms, Alpha,
                     Scalars, R0: tl.constexpr, R1: tl.constexpr):
    """w <- (w - lr * ratio * (u * agree_gain + decay)) * scale, its bf16 copy and route norms: u the lane-gained polar,
    decay = wd * lr * w where slow * w >= 0, scale = Alpha (c_fc's rows) or Alpha^-2 (c_proj's columns), which leaves
    the MLP's output unchanged up to rounding."""
    pid = tl.program_id(0)
    k = tl.program_id(1)
    lr = tl.load(Scalars + 5)
    wd = tl.load(Scalars + 6)
    p64 = tl.arange(0, 64)
    u_sum = tl.sum(tl.load(NormParts + k * 2 * 64 + p64), axis=0)
    g_sum = tl.sum(tl.load(NormParts + (k * 2 + 1) * 64 + p64), axis=0)
    u_norm = tl.sqrt(u_sum * 512.0)
    g_norm = tl.maximum(tl.sqrt(g_sum * 512.0), 1e-10)
    ratio = R0 if k == 0 else R1
    lr_r = lr * ratio
    wd_lr = wd * lr
    h = pid * 32 + tl.arange(0, 32)
    sc = tl.load(Gain + k * 2048 + h) * (u_norm / g_norm) * tl.load(AgreeGain + k)
    alpha = tl.load(Alpha + h)
    w_sq = tl.zeros((32,), dtype=tl.float32)
    p_base = Polar + k.to(tl.int64) * (512 * 2048)
    if k == 0:
        for d0 in range(0, 512, 64):
            d = d0 + tl.arange(0, 64)
            u = tl.trans(tl.load(p_base + d[:, None].to(tl.int64) * 2048 + h[None, :]).to(tl.float32))
            off = h[:, None].to(tl.int64) * 512 + d[None, :]
            w = tl.load(W0 + off)
            sl = tl.load(S0 + off)
            dc = tl.where(sl * w >= 0.0, w * wd_lr, 0.0)
            wn = (w - lr_r * (u * sc[:, None] + dc)) * alpha[:, None]
            tl.store(W0 + off, wn)
            tl.store(Send0 + off, wn.to(tl.bfloat16))
            w_sq += tl.sum(wn * wn, axis=1)
        tl.store(OutWeightNorms + h, tl.sqrt(w_sq))
    else:
        inv_a2 = 1.0 / (alpha * alpha)
        for d0 in range(0, 512, 64):
            d = d0 + tl.arange(0, 64)
            off = d[:, None].to(tl.int64) * 2048 + h[None, :]
            u = tl.load(p_base + off).to(tl.float32)
            w = tl.load(W1 + off)
            sl = tl.load(S1 + off)
            dc = tl.where(sl * w >= 0.0, w * wd_lr, 0.0)
            wn = (w - lr_r * (u * sc[None, :] + dc)) * inv_a2[None, :]
            tl.store(W1 + off, wn)
            tl.store(Send1 + off, wn.to(tl.bfloat16))
            w_sq += tl.sum(wn * wn, axis=0)
        tl.store(OutWeightNorms + 2048 + h, tl.sqrt(w_sq))


@triton.jit
def _attn_momentum(G, F, S, M, RV, PartSq, PartGV, Scalars, SENDER_STRIDE: tl.constexpr, ROWS: tl.constexpr):
    """_mlp_momentum's c_fc case without Alpha, for matrix k of c_v and attn.c_proj (ROWS = 512) or head k of c_q and
    c_k (ROWS = 128), where m is by head: (8, 128, 512), 64 c_q rows then 64 c_k rows."""
    bid = tl.program_id(0)
    k = tl.program_id(1)
    if ROWS == 512:
        mat = k
        rows = bid * 4 + tl.arange(0, 4)
    else:
        mat = bid // 16
        rows = k * 64 + (bid % 16) * 4 + tl.arange(0, 4)
    cols = tl.arange(0, 512)
    offs = mat.to(tl.int64) * 262144 + rows[:, None].to(tl.int64) * 512 + cols[None, :]
    g, sq = _sum_shards(G, offs, SENDER_STRIDE)
    part_g = tl.sum(tl.sum(g * g, axis=1), axis=0)
    part_v = tl.maximum(tl.sum(tl.sum(sq, axis=1), axis=0) - 0.125 * part_g, 0.0) * (8.0 / 7.0)
    tl.store(PartGV + (k * 2 + 0) * (ROWS // 4) + bid, part_g)
    tl.store(PartGV + (k * 2 + 1) * (ROWS // 4) + bid, part_v)
    f = tl.load(F + offs)
    s = tl.load(S + offs)
    r = g - f
    row_ms = tl.sum(r * r, axis=1) * (1.0 / 512.0)
    rv_off = mat * 512 + rows
    scale, rv_new = _clip(tl.load(RV + rv_off), row_ms)
    tl.store(RV + rv_off, rv_new)
    fn, sn, m = _average(f, s, r * scale[:, None], Scalars)
    tl.store(F + offs, fn)
    tl.store(S + offs, sn)
    m_rows = k * ROWS + bid * 4 + tl.arange(0, 4)
    tl.store(M + m_rows[:, None].to(tl.int64) * 512 + cols[None, :], m)
    tl.store(PartSq + k * (ROWS // 4) + bid, tl.sum(tl.sum(m * m, axis=1), axis=0))


@triton.jit
def _attn_normalize(M, PartSq, PartGV, AgreeEma, AgreeGain, OutX, MARGIN: tl.constexpr, ROWS: tl.constexpr):
    """As _mlp_normalize, for each k's (ROWS, 512) slice of m, without the transpose."""
    bid = tl.program_id(0)
    k = tl.program_id(1)
    sq = tl.sum(tl.load(PartSq + k * (ROWS // 4) + tl.arange(0, ROWS // 4)), axis=0)
    if bid == 0:
        _agree_gain(PartGV, k, AgreeEma + k, AgreeGain, ROWS // 4)
    inv = 1.0 / (MARGIN * tl.sqrt(sq) + 1e-6)
    offs = k.to(tl.int64) * (ROWS * 512) + bid.to(tl.int64) * 2048 + tl.arange(0, 2048)
    m = tl.load(M + offs)
    tl.store(OutX + offs, (m * inv).to(tl.float16))


# refresh_vo_metrics' inverse root: the degree-6 Chebyshev series of (x + 1)^(-1/2) on [0, 20], as the coefficients of
# t^0 to t^6 in t = 0.1 x - 1.
VO_INV_ROOT_C = (0.2977249, -0.1778298, 0.1974339, 0.1904316, -0.3546430, -0.3898429, 0.4603113)


@triton.jit
def _vo_weight_gram3_sym_kernel(W_vo, W_fc, OutG, DiagSum):
    """OutG = [W_V W_V^T, W_O^T W_O, W_fc^T W_fc] in fp32 (W_vo: c_v, attn.c_proj), with the diagonal tiles' traces."""
    b = tl.program_id(1).to(tl.int64)
    pm, pn, rm, rn = _tri_tile(tl.program_id(0), 8, 64)
    rk = tl.arange(0, 64)
    acc = tl.zeros((64, 64), dtype=tl.float32)
    if b == 0:
        a0_ptr = W_vo + rm[:, None].to(tl.int64) * 512 + rk[None, :]
        b0_ptr = W_vo + rn[:, None].to(tl.int64) * 512 + rk[None, :]
        for _ in range(0, 512, 64):
            acc = tl.dot(tl.load(a0_ptr), tl.trans(tl.load(b0_ptr)), acc)
            a0_ptr += 64
            b0_ptr += 64
    elif b == 1:
        a1_ptr = W_vo + 262144 + rk[:, None].to(tl.int64) * 512 + rm[None, :]
        b1_ptr = W_vo + 262144 + rk[:, None].to(tl.int64) * 512 + rn[None, :]
        for _ in range(0, 512, 64):
            acc = tl.dot(tl.trans(tl.load(a1_ptr)), tl.load(b1_ptr), acc)
            a1_ptr += 64 * 512
            b1_ptr += 64 * 512
    else:
        a2_ptr = W_fc + rk[:, None].to(tl.int64) * 512 + rm[None, :]
        b2_ptr = W_fc + rk[:, None].to(tl.int64) * 512 + rn[None, :]
        for _ in range(0, 2048, 64):
            acc = tl.dot(tl.trans(tl.load(a2_ptr)), tl.load(b2_ptr), acc)
            a2_ptr += 64 * 512
            b2_ptr += 64 * 512
    base = b * (512 * 512)
    tl.store(OutG + base + rm[:, None] * 512 + rn[None, :], acc)
    if pm != pn:
        tl.store(OutG + base + rn[:, None] * 512 + rm[None, :], tl.trans(acc))
    else:
        diag = tl.sum(tl.sum(tl.where(rm[:, None] == rn[None, :], acc, 0.0), axis=1), axis=0)
        tl.store(DiagSum + b * 64 + pm, diag)


@triton.jit
def _vo_gram_to_cheb_t_kernel(G, DiagSum, OutT):
    """The polynomial's argument T = 0.1 * G / mean - I in fp16; mean = trace / 512 is G's mean eigenvalue."""
    pid = tl.program_id(0)
    b = tl.program_id(1).to(tl.int64)
    rm, rn = _tile(pid, 8, 64)
    tr = tl.sum(tl.load(DiagSum + b * 64 + tl.arange(0, 8)), axis=0)
    scale = 0.1 / tl.maximum(tr * (1.0 / 512.0), 1e-12)
    off = b * (512 * 512) + rm[:, None] * 512 + rn[None, :]
    g = tl.load(G + off)
    if pid // 8 == pid % 8:
        eye = (rm[:, None] == rn[None, :]).to(tl.float32)
        t = g * scale - eye
    else:
        t = g * scale
    tl.store(OutT + off, t.to(tl.float16))


@triton.jit
def _vo_poly_combine_kernel(T, T2, T3, OutLo, OutHi, C: tl.constexpr):
    """The halves of p(T) = sum C[i] T^i = OutLo + T^3 @ OutHi, from T, T^2 and T^3."""
    pid = tl.program_id(0)
    b = tl.program_id(1).to(tl.int64)
    rm, rn = _tile(pid, 8, 64)
    off = b * (512 * 512) + rm[:, None] * 512 + rn[None, :]
    t = tl.load(T + off).to(tl.float32)
    t2 = tl.load(T2 + off).to(tl.float32)
    t3 = tl.load(T3 + off).to(tl.float32)
    lo = C[1] * t + C[2] * t2 + C[3] * t3
    if pid // 8 == pid % 8:
        lo += C[0] * (rm[:, None] == rn[None, :]).to(tl.float32)
    hi = C[4] * t + C[5] * t2 + C[6] * t3
    tl.store(OutLo + off, lo.to(tl.float16))
    tl.store(OutHi + off, hi.to(tl.float16))


@triton.jit
def _vo_frob_parts_kernel(PIn, PartSq):
    """PartSq[b, 0..63] = the 64 x 64 tiles' sums of squares of PIn[b]."""
    pid = tl.program_id(0)
    b = tl.program_id(1).to(tl.int64)
    rm, rn = _tile(pid, 8, 64)
    val = tl.load(PIn + b * (512 * 512) + rm[:, None] * 512 + rn[None, :]).to(tl.float32)
    tl.store(PartSq + b * 64 + pid, tl.sum(tl.sum(val * val, axis=1), axis=0))


@triton.jit
def _vo_frob_scale_kernel(PIn, PartSq, POut, TARGET: tl.constexpr):
    """POut = PIn scaled to Frobenius norm TARGET; PartSq holds PIn's partial sums of squares."""
    bid = tl.program_id(0)
    k = tl.program_id(1).to(tl.int64)
    sq = tl.sum(tl.load(PartSq + k * 64 + tl.arange(0, 64)), axis=0)
    sc = TARGET / tl.maximum(tl.sqrt(sq), 1e-12)
    offs = k * 262144 + bid.to(tl.int64) * 4096 + tl.arange(0, 4096)
    tl.store(POut + offs, (tl.load(PIn + offs).to(tl.float32) * sc).to(tl.float16))


@triton.jit
def _bmm_vo_weight_step_kernel(A, B, AgreeGain, W, S, Send, Scalars, R0: tl.constexpr, R1: tl.constexpr):
    """u = A @ B, then w <- w - lr * ratio * (u * agree_gain + decay) as in _mlp_weight_step, with w's bf16 copy."""
    b = tl.program_id(1).to(tl.int64)
    rm, rn = _tile(tl.program_id(0), 8, 64)
    u = _mm_tile(A, B, b, rm, rn, 512, 512, 64).to(tl.float16).to(tl.float32) * tl.load(AgreeGain + b)
    lr = tl.load(Scalars + 5)
    wd = tl.load(Scalars + 6)
    r_val = R0 if b == 0 else R1
    lr_r = lr * r_val
    wd_lr = wd * lr
    off = b * (512 * 512) + rm[:, None] * 512 + rn[None, :]
    w = tl.load(W + off)
    sl = tl.load(S + off)
    dc = tl.where(sl * w >= 0.0, w * wd_lr, 0.0)
    wn = w - lr_r * (u + dc)
    tl.store(W + off, wn)
    tl.store(Send + off, wn.to(tl.bfloat16))


@triton.jit
def _qk_column_gain(Polar, EC, GnC, HNorm, Scalars):
    """Per head and column: the energy, the polar's running mean square, and the gain energy^-0.5."""
    cb = tl.program_id(0)
    h = tl.program_id(1)
    lane_beta = tl.load(Scalars + 4)
    c = cb * 32 + tl.arange(0, 32)
    acc = tl.zeros((32,), dtype=tl.float32)
    p_base = Polar + h.to(tl.int64) * 65536
    for r0 in range(0, 128, 64):
        r = r0 + tl.arange(0, 64)
        u = tl.load(p_base + r[:, None].to(tl.int64) * 512 + c[None, :]).to(tl.float32)
        acc += tl.sum(u * u, axis=0)
    lm = acc * (1.0 / 128.0)
    ec_off = h * 512 + c
    ec = tl.load(EC + ec_off)
    en = ec + (1.0 - lane_beta) * (lm - ec)
    tl.store(EC + ec_off, en)
    gn = tl.rsqrt(tl.maximum(en, 1e-10))
    tl.store(GnC + ec_off, gn)
    tl.store(HNorm + h * 32 + cb, tl.sum(lm, axis=0))
    tl.store(HNorm + h * 32 + 16 + cb, tl.sum(lm * gn * gn, axis=0))


@triton.jit
def _qk_rows(rb, mat, Polar, W, S, GnC, HNorm, Scalars):
    """Eight rows of a head in matrix mat: the column-gained polar and the weights' rows, offsets, values and decay."""
    h = rb // 8
    p16 = tl.arange(0, 16)
    u_sum = tl.sum(tl.load(HNorm + h * 32 + p16), axis=0)
    g_sum = tl.sum(tl.load(HNorm + h * 32 + 16 + p16), axis=0)
    h_scale = tl.sqrt(u_sum) / tl.maximum(tl.sqrt(g_sum), 1e-10)
    col = tl.arange(0, 512)
    sc_c = tl.load(GnC + h * 512 + col) * h_scale
    local_r = (rb % 8) * 8 + tl.arange(0, 8)
    p_row = mat * 64 + local_r
    p_off = h.to(tl.int64) * 65536 + p_row[:, None].to(tl.int64) * 512 + col[None, :]
    u_col = tl.load(Polar + p_off).to(tl.float32) * sc_c[None, :]
    w_row = h * 64 + local_r
    w_off = mat.to(tl.int64) * 262144 + w_row[:, None].to(tl.int64) * 512 + col[None, :]
    w = tl.load(W + w_off)
    sl = tl.load(S + w_off)
    wd_lr = tl.load(Scalars + 6) * tl.load(Scalars + 5)
    return u_col, w_row, w_off, w, tl.where(sl * w >= 0.0, w * wd_lr, 0.0)


@triton.jit
def _qk_step_sums(Polar, W, S, GnC, HNorm, AgreeGain, Rg, RgNorm, Con, Scalars):
    """Sums for _qk_weight_step: the polar's norms before and after the row gain Rg, w . w, update . w and decay . w."""
    rb = tl.program_id(0)
    mat = tl.program_id(1)
    h = rb // 8
    sub = rb % 8
    u_col, w_row, _, w, dc = _qk_rows(rb, mat, Polar, W, S, GnC, HNorm, Scalars)
    lm0 = tl.sum(u_col * u_col, axis=1) * (1.0 / 512.0)
    rg = tl.load(Rg + mat * 512 + w_row)
    tl.store(RgNorm + mat * 128 + rb, tl.sum(lm0, axis=0))
    tl.store(RgNorm + mat * 128 + 64 + rb, tl.sum(lm0 * rg * rg, axis=0))
    ag = tl.load(AgreeGain + h)
    p_part = tl.sum(tl.sum(w * w, axis=1), axis=0)
    a_part = tl.sum(tl.sum((u_col * (rg * ag)[:, None]) * w, axis=1), axis=0)
    b_part = tl.sum(tl.sum(dc * w, axis=1), axis=0)
    hm = mat * 8 + h
    tl.store(Con + hm * 24 + sub, p_part)
    tl.store(Con + hm * 24 + 8 + sub, a_part)
    tl.store(Con + hm * 24 + 16 + sub, b_part)


@triton.jit
def _qk_weight_step(Polar, W, S, Send, GnC, HNorm, AgreeGain, Rg, RgNorm, Con, R0Ptr, Scalars):
    """w <- w + delta - (delta . w / w . w) w over each head's 64 rows of a matrix, a step tangent to their sphere, with
    its bf16 copy; delta = -lr * ratio * (u * agree_gain + decay), u the polar times the rescaled gains."""
    rb = tl.program_id(0)
    mat = tl.program_id(1)
    h = rb // 8
    u_col, w_row, w_off, w, dc = _qk_rows(rb, mat, Polar, W, S, GnC, HNorm, Scalars)
    p64 = tl.arange(0, 64)
    rg_u = tl.sum(tl.load(RgNorm + mat * 128 + p64), axis=0)
    rg_g = tl.sum(tl.load(RgNorm + mat * 128 + 64 + p64), axis=0)
    rg_scale = tl.sqrt(rg_u) / tl.maximum(tl.sqrt(rg_g), 1e-10)
    hm = mat * 8 + h
    p8 = tl.arange(0, 8)
    power = tl.sum(tl.load(Con + hm * 24 + p8), axis=0)
    a_dot = tl.sum(tl.load(Con + hm * 24 + 8 + p8), axis=0)
    b_dot = tl.sum(tl.load(Con + hm * 24 + 16 + p8), axis=0)
    lr_r = tl.load(Scalars + 5) * tl.load(R0Ptr + mat)
    radial = -lr_r * (rg_scale * a_dot + b_dot) / tl.maximum(power, 1e-30)
    rg = tl.load(Rg + mat * 512 + w_row) * (rg_scale * tl.load(AgreeGain + h))
    delta = -lr_r * (u_col * rg[:, None] + dc)
    wn = w + delta - radial * w
    tl.store(W + w_off, wn)
    tl.store(Send + w_off, wn.to(tl.bfloat16))


_SCRATCH = {}


def warm_scratch(device):
    """The Cut steps' and the V/O metrics' scratch, in the order each reader unpacks it. Allocated before the graph
    captures: under deterministic algorithms torch.empty fills new memory."""
    def empty(dtype, *shapes):
        return [torch.empty(shape, device=device, dtype=dtype) for shape in shapes]

    f16, f32 = torch.float16, torch.float32
    _SCRATCH['cheb'] = empty(f16, *[(3, 512, 512)] * 5) + empty(f32, (3, 512, 512), (3, 64))
    _SCRATCH['vo'] = empty(f16, *[(2, 512, 512)] * 6) + empty(f32, (2, 512, 512), (2, 128), (4, 128), (2,), (2, 64))
    _SCRATCH['qk'] = empty(f16, (8, 128, 512)) + empty(
        f32, (8, 128, 512), (8, 32), (16, 32), (8,), (8, 512), (8, 2, 16), (2, 2, 64), (16, 3, 8))
    _SCRATCH['qk_polar'] = empty(f16, *[(8, 128, 128)] * 3, *[(8, 128, 512)] * 2, (8, 128, 128))
    _SCRATCH['mlp'] = empty(f16, (2, 512, 2048)) + empty(
        f32, (2048, 512), (512, 2048), (2, 512), (4, 512), (2,), (2, 2048), (4, 64))
    _SCRATCH['mlp_polar'] = empty(f16, *[(2, 512, 512)] * 5, *[(2, 512, 2048)] * 2)


def refresh_vo_metrics(w1: torch.Tensor, w_fc: torch.Tensor, out_p: torch.Tensor):
    """The V/O metrics from this rank's block's weights, into out_p in fp16: (G / mean + I)^(-1/2) for G = W_V W_V^T,
    W_O^T W_O and W_fc^T W_fc, by a degree-6 polynomial, each scaled to Frobenius norm sqrt(512)."""
    s, p, q, buf0, buf1, g_f, diag = _SCRATCH['cheb']
    g_sym, g64 = (36, 3), (64, 3)
    _vo_weight_gram3_sym_kernel[g_sym](w1, w_fc, g_f, diag, num_warps=4, num_stages=2)
    _vo_gram_to_cheb_t_kernel[g64](g_f, diag, s, num_warps=4)
    _bmm_poly2_sym_kernel[g_sym](s, p, 0.0, 1.0, M=512, BM=64, num_warps=4, num_stages=4)
    _bmm_axpy_sym_kernel[g_sym](s, p, s, q, 0.0, M=512, BM=64, num_warps=4, num_stages=4)
    _vo_poly_combine_kernel[g64](s, p, q, buf0, buf1, VO_INV_ROOT_C, num_warps=4)
    _bmm_axpy_sym_kernel[g_sym](q, buf1, buf0, s, 1.0, M=512, BM=64, num_warps=4, num_stages=4)
    _vo_frob_parts_kernel[g64](s, diag, num_warps=4)
    _vo_frob_scale_kernel[g64](s, diag, out_p, TARGET=22.627416997969522, num_warps=4)


def _polar(cur, s, p, q, buf0, buf1, part=None):
    """The polar map of cur, (b, m, 512) fp16 with m = 512 or 128, in scratch (part for m = 128), into buf0 or buf1."""
    b, m = cur.shape[:2]
    bm, tiles = (64, 36) if m == 512 else (32, 10)
    g_sym, grid = (tiles, b), ((m // 64) * (512 // 64), b)
    for i, (a, bv, cv) in enumerate(QUINTIC_STEPS):
        dst = buf0 if (i & 1) == 0 else buf1
        _bmm_xxt_sym_kernel[g_sym](cur, s, M=m, K=512, BM=bm, num_warps=4, num_stages=4)
        _bmm_poly2_sym_kernel[g_sym](s, p, bv, cv, M=m, BM=bm, num_warps=4, num_stages=4)
        _bmm_axpy_kernel[grid](p, cur, dst, M=m, N=512, BM=64, ALPHA=a, num_warps=4, num_stages=4)
        cur = dst
    for centre, q0, q1, p0, p1, p2 in NONIC_STEPS:
        dst = buf0 if cur is buf1 else buf1
        t2p = dst if part is None else part
        _bmm_xxt_sym_kernel[g_sym](cur, s, M=m, K=512, BM=bm, INV_C=1.0 / centre, num_warps=4, num_stages=4)
        _bmm_poly2_sym_kernel[g_sym](s, t2p, p1, p2, M=m, BM=bm, EYE=p0, R2=p, num_warps=4, num_stages=4)
        _bmm_axpy_sym_kernel[g_sym](p, t2p, s, q, q1, M=m, BM=bm, EYE=q0, num_warps=4, num_stages=4)
        _bmm_axpy_kernel[grid](q, cur, dst, M=m, N=512, BM=64, num_warps=4, num_stages=4)
        cur = dst
    return cur


def run_vo_anvil(g1, w1, send1, f1, sl1, rv1, agree_ema1, vo_precond, scalars, r0: float, r1: float, margin: float):
    """The Cut's ANVIL step for this rank's c_v and attn.c_proj: u = P_L @ polar(P_L @ m @ P_R) @ P_R, with vo_precond =
    [I, P_V, P_O, P_fc] (refresh_vo_metrics): c_v takes P_L = P_O and P_R = I, attn.c_proj P_L = P_fc and P_R = P_V."""
    x_polar, s, p, q, buf0, buf1, m_buf, part_sq, part_gv, agree_gain, part_sq64 = _SCRATCH['vo']
    precond_r, precond_l = vo_precond[:2], vo_precond[2:]
    grid = (64, 2)
    assert g1.shape == (8, 2, 512, 512) and g1.stride()[1:] == (262144, 512, 1)
    _attn_momentum[(128, 2)](g1, f1, sl1, m_buf, rv1, part_sq, part_gv, scalars,
                             SENDER_STRIDE=g1.stride(0), ROWS=512, num_warps=8)
    _attn_normalize[(128, 2)](m_buf, part_sq, part_gv, agree_ema1, agree_gain, buf0, MARGIN=margin, ROWS=512,
                              num_warps=8)
    _bmm_axpy_kernel[grid](precond_l, buf0, buf1, M=512, N=512, BM=64, num_warps=4, num_stages=4)
    _bmm_axpy_kernel[grid](buf1, precond_r, buf0, M=512, N=512, BM=64, PartSq=part_sq64, num_warps=4, num_stages=4)
    _vo_frob_scale_kernel[(64, 2)](buf0, part_sq64, x_polar, TARGET=1.0 / margin, num_warps=4)
    cur = _polar(x_polar, s, p, q, buf0, buf1)
    dst1 = buf0 if cur is buf1 else buf1
    _bmm_axpy_kernel[grid](precond_l, cur, dst1, M=512, N=512, BM=64, num_warps=4, num_stages=4)
    _bmm_vo_weight_step_kernel[grid](dst1, precond_r, agree_gain, w1, sl1, send1, scalars, R0=r0, R1=r1,
                                     num_warps=4, num_stages=4)


def run_qk_anvil(g0, w0, send0, f0, sl0, rv0, agree_ema0, ec0, r0_ptr, rg0, scalars, margin: float):
    """The Cut's ANVIL step for this rank's c_q and c_k: each head's 64 c_q and 64 c_k rows are one polar input."""
    x_polar, m_h, part_sq, part_gv, agree_gain, gnc, hnorm, rgnorm, con = _SCRATCH['qk']
    assert g0.shape == (8, 2, 512, 512) and g0.stride()[1:] == (262144, 512, 1)
    _attn_momentum[(32, 8)](g0, f0, sl0, m_h, rv0, part_sq, part_gv, scalars,
                            SENDER_STRIDE=g0.stride(0), ROWS=128, num_warps=4)
    _attn_normalize[(32, 8)](m_h, part_sq, part_gv, agree_ema0, agree_gain, x_polar, MARGIN=margin, ROWS=128,
                             num_warps=4)
    p_out = _polar(x_polar, *_SCRATCH['qk_polar'])
    _qk_column_gain[(16, 8)](p_out, ec0, gnc, hnorm, scalars, num_warps=4)
    _qk_step_sums[(64, 2)](p_out, w0, sl0, gnc, hnorm, agree_gain, rg0, rgnorm, con, scalars, num_warps=4)
    _qk_weight_step[(64, 2)](p_out, w0, sl0, send0, gnc, hnorm, agree_gain, rg0, rgnorm, con, r0_ptr, scalars,
                             num_warps=4)


def run_mlp_anvil(g0, g1, w0, w1, send0, send1, f0, f1, s0, s1, rv0, rv1, agree_ema0, agree_ema1, gauge_alpha,
                  e0, e1, out_norms, scalars, r0: float, r1: float, margin: float):
    """The Cut's ANVIL step for this rank's c_fc and mlp.c_proj: their polar maps run as one batch, c_fc transposed."""
    x_polar, m0_buf, m1_buf, part_sq, part_gv, agree_gain, gain_buf, norm_parts = _SCRATCH['mlp']
    assert g0.shape == (8, 1, 2048, 512) and g1.shape == (8, 1, 512, 2048)
    assert g0.stride(0) == g1.stride(0) and g0.stride()[2:] == (512, 1) and g1.stride()[2:] == (2048, 1)
    _mlp_momentum[(512, 2)](g0, f0, s0, m0_buf, rv0, g1, f1, s1, m1_buf, rv1, gauge_alpha, part_sq, part_gv, scalars,
                            SENDER_STRIDE=g0.stride(0), num_warps=8)
    _mlp_normalize[((512 // 64) * (2048 // 64), 2)](
        m0_buf, m1_buf, part_sq, part_gv, agree_ema0, agree_ema1, agree_gain, x_polar, MARGIN=margin, num_warps=8)
    p_out = _mlp_polar(x_polar, *_SCRATCH['mlp_polar'])
    _mlp_lane_gain[(2048 // 32, 2)](p_out, e0, e1, gain_buf, norm_parts, out_norms, gauge_alpha, scalars,
                                    KAPPA=(2.0 ** 0.5) * (r0 / r1), num_warps=4)
    _mlp_weight_step[(2048 // 32, 2)](
        p_out, gain_buf, norm_parts, agree_gain, w0, s0, send0, w1, s1, send1, out_norms, gauge_alpha,
        scalars, R0=r0, R1=r1, num_warps=4)


def _mlp_polar(x_in, R, Z, Q0, Q, RZ, x_buf0, x_buf1):
    """The polar map of x_in, (b, 512, 2048) fp16, in scratch, into x_buf0; the quintic steps act on the Gram matrix."""
    g_sym, g2048 = (36, x_in.shape[0]), ((512 // 128) * (2048 // 128), x_in.shape[0])
    (a0, b0, c0), (a1, b1, c1) = QUINTIC_STEPS
    _bmm_xxt_sym_kernel[g_sym](x_in, R, M=512, K=2048, BM=64, num_warps=4, num_stages=4)
    _bmm_poly2_sym_kernel[g_sym](R, Z, b0, c0, M=512, BM=64, Q=Q0, ALPHA=a0, num_warps=4, num_stages=4)
    _bmm_axpy_sym_kernel[g_sym](R, Z, R, RZ, a0, M=512, BM=64, num_warps=4, num_stages=4)
    _bmm_axpy_sym_kernel[g_sym](Z, RZ, RZ, R, a0, M=512, BM=64, num_warps=4, num_stages=4)
    _bmm_poly2_sym_kernel[g_sym](R, Z, b1, c1, M=512, BM=64, num_warps=4, num_stages=4)
    _bmm_axpy_sym_kernel[g_sym](Q0, Z, Q0, Q, a1, M=512, BM=64, num_warps=4, num_stages=4)
    cur = x_in
    for (centre, q0, q1, p0, p1, p2), dst in zip(NONIC_STEPS, (x_buf0, x_buf1)):
        _bmm_axpy_kernel[g2048](Q, cur, dst, M=512, N=2048, BM=128, num_warps=8, num_stages=3)
        cur = dst
        _bmm_xxt_sym_kernel[g_sym](cur, R, M=512, K=2048, BM=64, INV_C=1.0 / centre, num_warps=4, num_stages=4)
        _bmm_poly2_sym_kernel[g_sym](R, RZ, p1, p2, M=512, BM=64, EYE=p0, R2=Z, num_warps=4, num_stages=4)
        _bmm_axpy_sym_kernel[g_sym](Z, RZ, R, Q, q1, M=512, BM=64, EYE=q0, num_warps=4, num_stages=4)
    _bmm_axpy_kernel[g2048](Q, cur, x_buf0, M=512, N=2048, BM=128, num_warps=8, num_stages=3)
    return x_buf0


@torch.library.custom_op('polar_kernels::square_polar', mutates_args=())
def square_polar(x_in: torch.Tensor) -> torch.Tensor:
    """The identity phase's polar map of x_in, (b, 512, 512) fp16, in new buffers."""
    s, p, q, buf0, buf1 = (torch.empty_like(x_in) for _ in range(5))
    return _polar(x_in, s, p, q, buf0, buf1)


@torch.library.custom_op('polar_kernels::mlp_polar', mutates_args=())
def mlp_polar(x_in: torch.Tensor) -> torch.Tensor:
    """The identity phase's polar map of x_in, (b, 512, 2048) fp16, in new buffers."""
    R = torch.empty((x_in.shape[0], 512, 512), device=x_in.device, dtype=torch.float16)
    Z, Q0, Q, RZ = (torch.empty_like(R) for _ in range(4))
    x_buf0, x_buf1 = torch.empty_like(x_in), torch.empty_like(x_in)
    return _mlp_polar(x_in, R, Z, Q0, Q, RZ, x_buf0, x_buf1)


@square_polar.register_fake
@mlp_polar.register_fake
def _(x_in):
    return torch.empty_like(x_in, dtype=torch.float16)
