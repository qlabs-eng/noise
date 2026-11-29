"""The attention replay's preparation (strong keys, their probabilities and value tables) for selected query rows.
The replay approximates a head's attention at a moved query by `count` strong keys, chosen by p * |v - y| (y: the
head's attention output), and the rest of its window as one key at their probability-weighted centroid."""
import torch
import triton
import triton.language as tl


@triton.jit
def _bitonic_stage(keys, vals, valid, lane, SIZE: tl.constexpr, STRIDE: tl.constexpr, FINAL: tl.constexpr):
    """One compare-exchange stage of ATen's small bitonic sort (SortUtils.cuh bitonicSort / bitonicSwap, descending:
    a pair swaps iff ((kA > kB and validA) or not validB) == dir; invalid entries sort to the end)."""
    is_a = (lane & STRIDE) == 0
    a = tl.where(is_a, lane, lane - STRIDE)
    b = a + STRIDE
    t = (a & (STRIDE - 1)) | ((a >> 1) & ~(STRIDE - 1))  # the thread that owns the pair
    if FINAL:
        flag = lane < 0
    else:
        flag = (t & (SIZE // 2)) != 0
    ka, kb = tl.gather(keys, a, 0), tl.gather(keys, b, 0)
    va, vb = tl.gather(vals, a, 0), tl.gather(vals, b, 0)
    oka, okb = tl.gather(valid, a, 0), tl.gather(valid, b, 0)
    swap = (((ka > kb) & (oka != 0)) | (okb == 0)) == flag
    keys = tl.where(is_a, tl.where(swap, kb, ka), tl.where(swap, ka, kb))
    vals = tl.where(is_a, tl.where(swap, vb, va), tl.where(swap, va, vb))
    valid = tl.where(is_a, tl.where(swap, okb, oka), tl.where(swap, oka, okb))
    return keys, vals, valid


@triton.jit
def _moments(Q, CleanY, Keys, Values, Packed, Pos, Maxima, Sums, OutV, OutK,
                     H: tl.constexpr, N: tl.constexpr, T: tl.constexpr, WINDOW: tl.constexpr,
                     CONTEXT: tl.constexpr, K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    """Per selected query, over its window within its context: its softmax's maximum and sum, its mean value and key,
    and K strong keys, the K largest of each lane's (index mod K) best two by p * |v - y|."""
    tile, rh = tl.program_id(0), tl.program_id(1)
    r = rh // H
    h = rh % H
    rr = tile * BM + tl.arange(0, BM)
    pos = tl.load(Pos + r * N + rr, rr < N, other=0).to(tl.int32)
    ds = tl.arange(0, 64)
    ns = tl.arange(0, BN)
    q = tl.load(Q + ((r * N + rr[:, None]) * H + h) * 64 + ds[None, :], rr[:, None] < N, other=0.0)
    y0 = tl.load(CleanY + ((r * N + rr[:, None]) * H + h) * 64 + ds[None, :], rr[:, None] < N, other=0.0)
    y0_f = y0.to(tl.float32)
    y_sq = tl.sum(y0_f * y0_f, 1)
    base = pos // CONTEXT * CONTEXT
    lo = tl.maximum(pos // 32 * 32 - WINDOW, base) // BN
    hi = tl.cdiv((pos // 32 + 1) * 32, BN)
    first = tl.min(tl.where(rr < N, lo, T // BN), 0)
    last = tl.max(tl.where(rr < N, hi, 0), 0)
    mx = tl.full((BM,), float('-inf'), tl.float32)
    den = tl.zeros((BM,), tl.float32)
    av = tl.zeros((BM, 64), tl.float32)
    ak = tl.zeros((BM, 64), tl.float32)
    winners = tl.full((BM, K), -2147483648, tl.int32)
    runners = tl.full((BM, K), -2147483648, tl.int32)
    log2e: tl.constexpr = 1.4426950408889634
    for block in range(first, last):
        kk = block * BN + ns
        active = (rr < N) & (block >= lo) & (block < hi)
        lag = pos[:, None] - kk[None, :]
        legal = (lag >= 0) & (lag <= WINDOW) & (kk[None, :] >= base[:, None]) & (rr[:, None] < N)
        key = tl.load(Keys + (rh * T + kk[:, None]) * 64 + ds[None, :])
        val = tl.load(Values + (rh * T + kk[:, None]) * 64 + ds[None, :])
        raw_f = tl.dot(q, tl.trans(key))
        raw = tl.where(legal, raw_f.to(tl.bfloat16), -float('inf')).to(tl.bfloat16)
        sc = raw.to(tl.float32) * 0.125
        val_f = val.to(tl.float32)
        v_sq = tl.sum(val_f * val_f, 1)
        dv_sq = tl.maximum(y_sq[:, None] + v_sq[None, :] - 2.0 * tl.dot(y0, tl.trans(val)), 1.0e-6)
        rank_sc = tl.where(legal, (sc + 0.5 * tl.log(dv_sq)).to(tl.bfloat16), -float('inf')).to(tl.bfloat16)
        bits = rank_sc.to(tl.int16, bitcast=True).to(tl.int32)
        ordered = tl.where(bits < 0, bits ^ 0x7fff, bits)
        pad = (pos[:, None] - base[:, None] < K - 1) & (kk[None, :] >= base[:, None]) & (kk[None, :] < base[:, None] + K)
        packed = tl.where(legal | pad, (ordered << 11) | (T - 1 - kk[None, :]), -2147483648)
        grouped = tl.reshape(packed, (BM, BN // K, K))
        best = tl.max(grouped, 1)
        second = tl.max(tl.where(grouped == best[:, None, :], -2147483648, grouped), 1)
        runners = tl.maximum(tl.maximum(runners, second), tl.minimum(winners, best))
        winners = tl.maximum(winners, best)
        new = tl.maximum(mx, tl.max(sc, 1))
        has_any = active & (new > float('-inf'))
        safe = tl.where(has_any, new, 0.0)
        alpha = tl.where(has_any, tl.exp2((mx - safe) * log2e), 1.0)
        pp = tl.where(has_any[:, None], tl.exp2((sc - safe[:, None]) * log2e), 0.0)
        den = tl.where(has_any, den * alpha + tl.sum(pp, 1), den)
        av = av * alpha[:, None] + tl.dot(pp.to(tl.bfloat16), val)
        ak = ak * alpha[:, None] + tl.dot(pp.to(tl.bfloat16), key)
        mx = tl.where(has_any, new, mx)
    av = av / den[:, None]
    ak = ak / den[:, None]
    off = (rh * N + rr[:, None]) * K + tl.arange(0, K)[None, :]
    pool = tl.reshape(tl.join(winners, runners), (BM, 2 * K))
    selected = tl.topk(pool, K)
    tl.store(Packed + off, selected, rr[:, None] < N)
    tl.store(Maxima + rh * N + rr, mx, rr < N)
    tl.store(Sums + rh * N + rr, den, rr < N)
    dst = (rh * N + rr[:, None]) * 64 + ds[None, :]
    tl.store(OutV + dst, av.to(tl.bfloat16).to(tl.float32), rr[:, None] < N)
    tl.store(OutK + dst, ak.to(tl.bfloat16).to(tl.float32), rr[:, None] < N)


@triton.jit
def _finish_keys(Packed, Probability, Indices,
                    H: tl.constexpr, M_SEL: tl.constexpr, N: tl.constexpr,
                    K: tl.constexpr, LOG_N: tl.constexpr):
    row = tl.program_id(0)
    rh = row // M_SEL
    ni = row % M_SEL
    r = rh // H
    h = rh % H
    lane = tl.arange(0, 32)
    top = tl.load(Packed + row * K + lane, lane < K, other=-2147483648)
    o = top >> LOG_N
    col = N - 1 - (top & (N - 1))
    kth = tl.sum(tl.where(lane == K - 1, o, 0), 0)
    tie = (o == kth).to(tl.int32)
    # gather order: (tie, index) ascending; invalid slots last
    order = tl.where(lane < K, (tie << 28) | (col << 16) | (o + 32768), 1 << 30)
    order = tl.sort(order)
    col = (order >> 16) & 0xFFF
    o = (order & 0xFFFF) - 32768
    keys = tl.where(o < 0, o ^ 0x7FFF, o).to(tl.int16).to(tl.bfloat16, bitcast=True).to(tl.float32)
    valid = (lane < K).to(tl.int32)
    vals = col
    keys, vals, valid = _bitonic_stage(keys, vals, valid, lane, 2, 1, False)
    keys, vals, valid = _bitonic_stage(keys, vals, valid, lane, 4, 2, False)
    keys, vals, valid = _bitonic_stage(keys, vals, valid, lane, 4, 1, False)
    keys, vals, valid = _bitonic_stage(keys, vals, valid, lane, 8, 4, False)
    keys, vals, valid = _bitonic_stage(keys, vals, valid, lane, 8, 2, False)
    keys, vals, valid = _bitonic_stage(keys, vals, valid, lane, 8, 1, False)
    keys, vals, valid = _bitonic_stage(keys, vals, valid, lane, 16, 8, False)
    keys, vals, valid = _bitonic_stage(keys, vals, valid, lane, 16, 4, False)
    keys, vals, valid = _bitonic_stage(keys, vals, valid, lane, 16, 2, False)
    keys, vals, valid = _bitonic_stage(keys, vals, valid, lane, 16, 1, False)
    keys, vals, valid = _bitonic_stage(keys, vals, valid, lane, 32, 16, True)
    keys, vals, valid = _bitonic_stage(keys, vals, valid, lane, 32, 8, True)
    keys, vals, valid = _bitonic_stage(keys, vals, valid, lane, 32, 4, True)
    keys, vals, valid = _bitonic_stage(keys, vals, valid, lane, 32, 2, True)
    keys, vals, valid = _bitonic_stage(keys, vals, valid, lane, 32, 1, True)
    out = lane < K
    tl.store(Indices + row * K + lane, vals.to(tl.int32), out)
    # 1 for a key of the window, 0 for padding (_query_tables writes the probability)
    prob_off = ((r * M_SEL + ni) * H + h) * K + lane
    tl.store(Probability + prob_off, tl.where(keys > -float('inf'), 1.0, 0.0), out)


@triton.jit
def _table(V, W, Table, T: tl.constexpr, H: tl.constexpr, D: tl.constexpr, O: tl.constexpr,
           TB: tl.constexpr, BO: tl.constexpr):
    rh, b = tl.program_id(0), tl.program_id(1)
    h = rh % H
    rr = b * TB + tl.arange(0, TB)
    dd = tl.arange(0, D)
    v = tl.load(V + (rh * T + rr[:, None]) * D + dd[None, :])
    for ob in tl.range(0, O // BO, num_stages=3):
        oo = ob * BO + tl.arange(0, BO)
        w = tl.load(W + (h * D + dd[:, None]) * O + oo[None, :])
        tl.store(Table + (rh * T + rr[:, None]) * O + oo[None, :], tl.dot(v, w).to(tl.bfloat16))


@triton.jit
def _query_tables(Origin, W, Idx, Corr, Rows, Keys, Q, Maxima, Sums, Prob, AllKeys, Shifted,
                          N: tl.constexpr, T: tl.constexpr, H: tl.constexpr, K: tl.constexpr,
                          D: tl.constexpr, O: tl.constexpr, TB: tl.constexpr, BO: tl.constexpr, TS: tl.constexpr):
    rh, b = tl.program_id(0), tl.program_id(1)
    r = rh // H
    h = rh % H
    rr = b * TB + tl.arange(0, TB)
    out_r = r * N + rr
    dd = tl.arange(0, D)
    origin = tl.load(Origin + (rh * N + rr[:, None]) * D + dd[None, :], rr[:, None] < N, other=0.)
    for ob in tl.range(0, O // BO, num_stages=3):
        oo = ob * BO + tl.arange(0, BO)
        w = tl.load(W + (h * D + dd[:, None]) * O + oo[None, :]).to(tl.float32)
        neg = -tl.dot(origin, w, input_precision='tf32')
        high = neg.to(tl.bfloat16)
        corr = Corr + (out_r[:, None] * (2 * H) + h) * O + oo[None, :]
        tl.store(corr, high, rr[:, None] < N)
        tl.store(corr + H * O, (neg - high.to(tl.float32)).to(tl.bfloat16), rr[:, None] < N)
    kk = tl.arange(0, K)
    for sb in tl.range(0, TB // TS, num_stages=3):
        ts = b * TB + sb * TS + tl.arange(0, TS)
        out_ts = r * N + ts
        hk = (rh * N + ts[:, None]) * K + kk[None, :]
        idx = tl.load(Idx + hk, ts[:, None] < N, other=0).to(tl.int32)
        tl.store(Rows + out_ts[:, None] * (H * K) + h * K + kk[None, :], idx + rh * T, ts[:, None] < N)
        top = tl.load(Keys + (rh * T + idx)[:, :, None] * D + dd[None, None, :]).to(tl.float32)
        q_ts = tl.load(Q + (out_ts[:, None] * H + h) * D + dd[None, :], ts[:, None] < N, other=0.0).to(tl.float32)
        peak = tl.load(Maxima + rh * N + ts, ts < N, other=0.0)
        den = tl.load(Sums + rh * N + ts, ts < N, other=1.0)
        prob_ptr = Prob + ((out_ts[:, None] * H + h) * K + kk[None, :])
        valid = tl.load(prob_ptr, ts[:, None] < N, other=0.0)
        raw_top = tl.sum(q_ts[:, None, :] * top, 2).to(tl.bfloat16).to(tl.float32)
        p = tl.where(valid != 0.0, tl.exp(raw_top * 0.125 - peak[:, None]) / den[:, None], 0.0)
        tl.store(prob_ptr, p, ts[:, None] < N)
        tail = tl.load(AllKeys + (rh * N + ts[:, None]) * D + dd[None, :], ts[:, None] < N, other=0.) - tl.sum(p[:, :,
            None] * top, 1)
        mass = tl.maximum(1 - tl.sum(p, 1), 0)[:, None]
        centroid = tl.where(mass > 1e-5, tail / tl.maximum(mass, 1e-5), 0)
        tl.store(Shifted + ((out_ts[:, None, None] * H + h) * K + kk[None, :, None]) * D + dd[None, None, :],
                 (top - centroid[:, None, :]).to(tl.bfloat16), ts[:, None, None] < N)


def selected_moments(q, clean_y, keys, values, positions, window, count, context_length):
    """q, clean_y: (rows, n, h, d), keys/values: (rows, h, t, d), positions: (rows, n). Returns prob (rows * n, h,
    count), 1 for a key and 0 for padding until selected_tables fills it, idx (rows * h, n, count) int32, the mean
    value and key (rows * h, n, d) and the softmax's maximum and sum (rows * h, n)."""
    rows, h, t, d = keys.shape
    n = q.shape[1]
    rh = rows * h
    idx = torch.empty((rh, n, count), device=q.device, dtype=torch.int32)
    prob = torch.empty((rows * n, h, count), device=q.device)
    ov = torch.empty((rh, n, d), device=q.device)
    ok = torch.empty_like(ov)
    packed = torch.empty((rh, n, count), device=q.device, dtype=torch.int32)
    maxima = torch.empty((rh, n), device=q.device)
    sums = torch.empty_like(maxima)
    _moments[(triton.cdiv(n, 64), rh)](q, clean_y, keys, values, packed, positions, maxima, sums, ov, ok,
            h, n, t, window, context_length, count, 64, 64, num_warps=4, num_stages=3)
    _finish_keys[(rh * n,)](packed, prob, idx, h, n, t, count, t.bit_length() - 1, num_warps=1)
    return prob, idx, ov, ok, maxima, sums


def value_table(values, w_proj_t):
    """Each head's values @ w_proj_t, (rows * h * t, o) bf16."""
    rows, h, t, d = values.shape
    rh = rows * h
    o = w_proj_t.shape[1]
    table = torch.empty((rh * t, o), device=values.device, dtype=torch.bfloat16)
    _table[(rh, t // 128)](values, w_proj_t, table, t, h, d, o, 128, 128, num_warps=4)
    return table


def selected_tables(values, origin, indices, w_proj_t, keys, q, maxima, sums, prob, all_keys, precomputed_table):
    """Writes each strong key's probability into prob; returns the strong keys minus the centroid of the rest of their
    window and the replay's value payload."""
    rows, h, t, d = values.shape
    rh = rows * h
    n, k = indices.shape[1:]
    o = w_proj_t.shape[1]
    corr = torch.empty((rows * n, 2 * h, o), device=values.device, dtype=torch.bfloat16)
    row_ix = torch.empty((rows * n, h * k), device=values.device, dtype=torch.int32)
    shifted = torch.empty((rows * n, h, k, d), device=values.device, dtype=keys.dtype)
    _query_tables[(rh, triton.cdiv(n, 32))](
        origin, w_proj_t, indices, corr, row_ix, keys, q, maxima, sums,
        prob, all_keys, shifted, n, t, h, k, d, o, 32, 128, 16, num_warps=4)
    return shifted, (precomputed_table, corr, row_ix)
