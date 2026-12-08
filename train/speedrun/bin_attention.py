"""Zero-copy block 5 strong keys, projected value table, and rotated key replay operands."""
import torch
import triton
import triton.language as tl


@triton.jit
def _keys_and_mean_direct(QWin, KWin, Idx, Pos, Lse, MeanKey,
                          H: tl.constexpr, N: tl.constexpr, T: tl.constexpr, WINDOW: tl.constexpr,
                          CONTEXT: tl.constexpr, K: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    """Read QWin and KWin directly in (rows*(T//CONTEXT), H, CONTEXT, 64) layout; zero copy, zero OutQ."""
    tile, rh = tl.program_id(0), tl.program_id(1)
    r = rh // H
    h = rh % H
    rr = tile * BM + tl.arange(0, BM)
    r_ok = rr < N
    pos = tl.load(Pos + r * N + rr, r_ok, other=0).to(tl.int32)
    ds = tl.arange(0, 64)
    ns = tl.arange(0, BN)
    base = pos // CONTEXT * CONTEXT
    ctx = pos // CONTEXT
    head = (r * (T // CONTEXT) + ctx) * H + h
    q_row = head * CONTEXT + (pos % CONTEXT)
    q = tl.load(QWin + q_row[:, None].to(tl.int64) * 64 + ds[None, :], r_ok[:, None], other=0.0)
    logz = tl.load(Lse + q_row, r_ok, other=0.0)
    key_mean = tl.zeros((BM, 64), tl.float32)
    lo = tl.maximum(pos // 32 * 32 - WINDOW, base) // BN
    hi = tl.cdiv((pos // 32 + 1) * 32, BN)
    first = tl.min(tl.where(r_ok, lo, T // BN), 0)
    last = tl.max(tl.where(r_ok, hi, 0), 0)
    winners = tl.full((BM, 2 * K), -2147483648, tl.int32)
    for block in range(first, last):
        b0 = block * BN
        kk = b0 + ns
        lag = pos[:, None] - kk[None, :]
        legal = (lag >= 0) & (lag <= WINDOW) & (kk[None, :] >= base[:, None]) & r_ok[:, None]
        k_head = (r * (T // CONTEXT) + (b0 // CONTEXT)) * H + h
        k_loc = (b0 % CONTEXT) + ns
        key = tl.load(KWin + (k_head * CONTEXT + k_loc[:, None]).to(tl.int64) * 64 + ds[None, :])
        raw_f = tl.dot(q, tl.trans(key))
        prob = tl.where(legal, tl.exp2((raw_f * 0.125 - logz[:, None]) * 1.4426950408889634), 0.0)
        key_mean += tl.dot(prob.to(tl.bfloat16), key)
        raw_bits = raw_f.to(tl.bfloat16).to(tl.int16, bitcast=True).to(tl.int32)
        ordered = tl.where(raw_bits < 0, raw_bits ^ 0x7fff, raw_bits)
        code = (ordered << 11) | (T - 1 - kk[None, :])
        tile_codes = tl.reshape(tl.where(legal, code, -2147483648), (BM, BN // (2 * K), 2 * K))
        winners = tl.maximum(winners, tl.max(tile_codes, 1))
    winners = tl.topk(winners, K)
    index = tl.where(winners != -2147483648, T - 1 - (winners & (T - 1)), -1)
    off = (rh * N + rr[:, None]) * K + tl.arange(0, K)[None, :]
    tl.store(Idx + off, index, r_ok[:, None])
    tl.store(MeanKey + (rh * N + rr[:, None]) * 64 + ds[None, :], key_mean, r_ok[:, None])


@triton.jit
def _table_from_vwin_cproj(VWin, WProj, Table,
                           T: tl.constexpr, H: tl.constexpr, D: tl.constexpr, O: tl.constexpr,
                           CTX: tl.constexpr, TB: tl.constexpr, BO: tl.constexpr):
    """Compute V @ c_proj.T directly from VWin (rows*(T//CTX), H, CTX, D) and c_proj (O, H*D) without copies."""
    rh, b = tl.program_id(0), tl.program_id(1)
    r = rh // H
    h = rh % H
    t0 = b * TB
    v_head = (r * (T // CTX) + (t0 // CTX)) * H + h
    v_loc = (t0 % CTX) + tl.arange(0, TB)
    dd = tl.arange(0, D)
    v = tl.load(VWin + (v_head * CTX + v_loc[:, None]).to(tl.int64) * D + dd[None, :])
    out_rr = t0 + tl.arange(0, TB)
    for ob in tl.range(0, O // BO, num_stages=3):
        oo = ob * BO + tl.arange(0, BO)
        w_t = tl.load(WProj + oo[:, None] * (H * D) + (h * D + dd)[None, :])
        tl.store(Table + (rh * T + out_rr[:, None]).to(tl.int64) * O + oo[None, :],
                 tl.dot(v, tl.trans(w_t)).to(tl.bfloat16))


@triton.jit
def _corr_from_ystack_kernel(YStack5, WProj, Pos, Corr,
                             N: tl.constexpr, T: tl.constexpr, H: tl.constexpr,
                             D: tl.constexpr, O: tl.constexpr, TB: tl.constexpr, BO: tl.constexpr):
    """Dedicated Tensor-Core GEMM for Corr = -YStack5_sel @ WProj.T (bf16 hi+lo)."""
    rh, b = tl.program_id(0), tl.program_id(1)
    r = rh // H
    h = rh % H
    rr = b * TB + tl.arange(0, TB)
    r_ok = rr < N
    out_r = r * N + rr
    dd = tl.arange(0, D)
    pos_b = tl.load(Pos + out_r, r_ok, other=0).to(tl.int32)
    take_b = (r * T + pos_b).to(tl.int64)
    origin = tl.load(YStack5 + (take_b[:, None] * H + h) * D + dd[None, :], r_ok[:, None], other=0.0).to(tl.bfloat16)
    for ob in tl.range(0, O // BO, num_stages=3):
        oo = ob * BO + tl.arange(0, BO)
        w_t = tl.load(WProj + oo[:, None] * (H * D) + (h * D + dd)[None, :])
        neg = -tl.dot(origin, tl.trans(w_t))
        high = neg.to(tl.bfloat16)
        corr = Corr + (out_r[:, None].to(tl.int64) * (2 * H) + h) * O + oo[None, :]
        tl.store(corr, high, r_ok[:, None])
        tl.store(corr + H * O, (neg - high.to(tl.float32)).to(tl.bfloat16), r_ok[:, None])


@triton.jit
def _rot_keys_lowreg_ts2_kernel(Idx, Rows, KWin, QWin, SqWin, Cos, Sin, Lse, MeanKey, Pos,
                                Prob, KR, RK, SQ,
                                N: tl.constexpr, T: tl.constexpr, H: tl.constexpr, K: tl.constexpr,
                                D: tl.constexpr, CTX: tl.constexpr, TS: tl.constexpr):
    """Low-register TS=2 key-gather, centroid, and RoPE kernel."""
    rh, b = tl.program_id(0), tl.program_id(1)
    r = rh // H
    h = rh % H
    ts = b * TS + tl.arange(0, TS)
    ok_t = ts < N
    out_ts = r * N + ts
    kk = tl.arange(0, K)
    HD: tl.constexpr = D // 2
    ii = tl.arange(0, HD)
    dd = tl.arange(0, D)
    log2e: tl.constexpr = 1.4426950408889634

    hk = (rh * N + ts[:, None]) * K + kk[None, :]
    idx = tl.load(Idx + hk, ok_t[:, None], other=0).to(tl.int32)
    pos = tl.load(Pos + out_ts, ok_t, other=0).to(tl.int32)
    head = (r * (T // CTX) + pos // CTX) * H + h
    query_row = (head * CTX + pos % CTX).to(tl.int64)
    valid = idx >= 0
    idx = tl.where(valid, idx, pos[:, None])
    tl.store(Rows + out_ts[:, None].to(tl.int64) * (H * K) + h * K + kk[None, :], idx + rh * T, ok_t[:, None])

    k_head = (r * (T // CTX) + idx // CTX) * H + h
    k_base = (k_head.to(tl.int64) * CTX + (idx % CTX).to(tl.int64))[:, :, None] * D
    top_a = tl.load(KWin + k_base + ii[None, None, :]).to(tl.float32)
    top_b = tl.load(KWin + k_base + HD + ii[None, None, :]).to(tl.float32)
    q_base = query_row[:, None] * D
    q_a = tl.load(QWin + q_base + ii[None, :], ok_t[:, None], other=0.0).to(tl.float32)
    q_b = tl.load(QWin + q_base + HD + ii[None, :], ok_t[:, None], other=0.0).to(tl.float32)
    logz = tl.load(Lse + query_row, ok_t, other=0.0)
    raw_top = tl.sum(q_a[:, None, :] * top_a + q_b[:, None, :] * top_b, 2)
    p = tl.where(valid, tl.exp2((raw_top * 0.125 - logz[:, None]) * log2e), 0.0)
    tl.store(Prob + ((out_ts[:, None].to(tl.int64) * H + h) * K + kk[None, :]), p, ok_t[:, None])

    mk_base = (rh * N + ts[:, None]).to(tl.int64) * D
    mk_a = tl.load(MeanKey + mk_base + ii[None, :], ok_t[:, None], other=0.0)
    mk_b = tl.load(MeanKey + mk_base + HD + ii[None, :], ok_t[:, None], other=0.0)
    tail_a = mk_a - tl.sum(p[:, :, None] * top_a, 1)
    tail_b = mk_b - tl.sum(p[:, :, None] * top_b, 1)
    mass = tl.maximum(1.0 - tl.sum(p, 1), 0.0)[:, None]
    inv_m = tl.where(mass > 1e-5, 1.0 / tl.maximum(mass, 1e-5), 0.0)
    cent_a = tail_a * inv_m
    cent_b = tail_b * inv_m
    ka = (top_a - cent_a[:, None, :]).to(tl.bfloat16).to(tl.float32)
    kb = (top_b - cent_b[:, None, :]).to(tl.bfloat16).to(tl.float32)

    sq_q = tl.load(SqWin + query_row, ok_t, other=0.0)
    rms = tl.sqrt(sq_q * (1.0 / 64.0) + 1.1920928955078125e-7)[:, None]
    r0a = q_a * rms
    r0b = q_b * rms
    pid_h = (out_ts * H + h).to(tl.int64)
    tl.store(RK + pid_h[:, None] * K + kk[None, :],
             tl.sum(ka * r0a[:, None, :] + kb * r0b[:, None, :], 2), ok_t[:, None])
    tl.store(SQ + pid_h, tl.sum(r0a * r0a + r0b * r0b, 1), ok_t)

    c = tl.load(Cos + pos[:, None].to(tl.int64) * HD + ii[None, :], ok_t[:, None], other=0.0)
    s = tl.load(Sin + pos[:, None].to(tl.int64) * HD + ii[None, :], ok_t[:, None], other=0.0)
    kp = tl.reshape(tl.join(c[:, None, :] * ka - s[:, None, :] * kb,
                            s[:, None, :] * ka + c[:, None, :] * kb), [TS, K, D])
    up = tl.reshape(tl.join(c * r0a - s * r0b, s * r0a + c * r0b), [TS, D])
    kr_base = pid_h * ((K + 1) * D)
    tl.store(KR + kr_base[:, None, None] + kk[None, :, None] * D + dd[None, None, :],
             kp.to(tl.bfloat16), ok_t[:, None, None])
    tl.store(KR + kr_base[:, None] + K * D + dd[None, :], up.to(tl.bfloat16), ok_t[:, None])


def value_table_direct(v_win, w_proj, rows, total_len):
    """Compute V @ c_proj.T directly from v_win (rows*(T//ctx), H, ctx, 64) and c_proj (O, H*64)."""
    _, h, ctx, d = v_win.shape
    rh = rows * h
    o = w_proj.shape[0]
    table = torch.empty((rh * total_len, o), device=v_win.device, dtype=torch.bfloat16)
    _table_from_vwin_cproj[(rh, total_len // 128)](
        v_win, w_proj, table, total_len, h, d, o, ctx, 128, 128, num_warps=8)
    return table


def selected_tables_direct_rot(q_win, sq_win, y_stack5, k_win, positions, w_proj, lse, cos, sin,
                               window, context, total_len, count, table):
    """Zero-copy strong keys + split low-register Corr GEMM & RoPE rotation directly from forward window buffers."""
    rows, n = positions.shape
    _, h, _, d = k_win.shape
    rh = rows * h
    dev = q_win.device
    idx = torch.empty((rh, n, count), device=dev, dtype=torch.int32)
    mean_key = torch.empty((rh, n, d), device=dev, dtype=torch.float32)
    bm, bn, stg = (32, 128, 3) if window >= 1024 else (64, 64, 5)
    _keys_and_mean_direct[(triton.cdiv(n, bm), rh)](
        q_win, k_win, idx, positions, lse, mean_key,
        h, n, total_len, window, context, count, bm, bn, num_warps=4, num_stages=stg)
    prob = torch.empty((rows * n, h, count), device=dev, dtype=torch.float32)
    o = w_proj.shape[0]
    corr = torch.empty((rows * n, 2 * h, o), device=dev, dtype=torch.bfloat16)
    row_ix = torch.empty((rows * n, h * count), device=dev, dtype=torch.int32)
    kr = torch.empty((rows * n, h, count + 1, d), device=dev, dtype=torch.bfloat16)
    rk = torch.empty((rows * n, h, count), device=dev, dtype=torch.float32)
    sq = torch.empty((rows * n, h), device=dev, dtype=torch.float32)
    _corr_from_ystack_kernel[(rh, triton.cdiv(n, 64))](
        y_stack5, w_proj, positions, corr, n, total_len, h, d, o, 64, 128, num_warps=8)
    _rot_keys_lowreg_ts2_kernel[(rh, triton.cdiv(n, 2))](
        idx, row_ix, k_win, q_win, sq_win, cos, sin, lse, mean_key, positions,
        prob, kr, rk, sq, n, total_len, h, count, d, context, 2, num_warps=1)
    return prob, (kr, rk, sq), (table, corr, row_ix)


@torch.compile(dynamic=False)
def project_weights(writer, frame, query_bf16):
    """writer @ query^T and frame @ query^T in bf16 with query's RoPE halves interleaved."""
    width = writer.shape[1]
    heads = width // 64
    c = query_bf16.shape[0]
    packed_query = query_bf16.to(torch.bfloat16).view(heads, 2, c // heads // 2, -1).transpose(1, 2).reshape(c, -1).contiguous()
    return torch.mm(writer, packed_query.T), torch.mm(frame.to(torch.bfloat16), packed_query.T)


def prepare_selected_direct_rot(raw_own, inside_rows, count, product, frame, context_length, total_len,
                                precomputed_table):
    """Fused block 5 replay inputs directly from forward window buffers."""
    _, _, k_win, _, w_proj, cos, sin, window, q_win5, sq_win5, _, y_stack5, lse = raw_own
    prob, rot_pack, payload = selected_tables_direct_rot(
        q_win5, sq_win5, y_stack5, k_win, inside_rows, w_proj, lse, cos, sin,
        window, context_length, total_len, count, precomputed_table)
    return rot_pack, payload, prob, (product, frame)


from triton.experimental import gluon as _qfg_gluon
from triton.experimental.gluon import language as _qgl
from triton.experimental.gluon.language.nvidia.hopper import (
    async_copy as _qcp, fence_async_shared as _qfence, mbarrier as _qmbar,
    tma as _qtma, warpgroup_mma as _qwmma, warpgroup_mma_wait as _qwmma_wait,
)
from visit_chain import _bf16 as _qbf16
import query_factored_gluon as _qfg_mod


@_qfg_gluon.jit
def _qf_rot_p64_lowreg_k(
    change_desc, Prod, Routes, frame_desc, Steps, Scale, KR, RK, SQ, Inv0, Inv, Prob, Out,
    P: _qgl.constexpr, C: _qgl.constexpr, H: _qgl.constexpr, D: _qgl.constexpr, K: _qgl.constexpr, R: _qgl.constexpr,
    BM: _qgl.constexpr, EPS_: _qgl.constexpr, num_warps: _qgl.constexpr,
):
    HP: _qgl.constexpr = H // 2
    WN: _qgl.constexpr = 2 * D
    KR_ROWS: _qgl.constexpr = K + 1
    pid = _qgl.program_id(0)
    pair = pid % HP
    token = pid // HP
    csm = _qgl.allocate_shared_memory(_qgl.bfloat16, [BM, R], change_desc.layout)
    asm = _qgl.allocate_shared_memory(_qgl.bfloat16, [R, WN], _qgl.NVMMASharedLayout.get_default_for([R, WN], _qgl.bfloat16))
    fsm = _qgl.allocate_shared_memory(_qgl.bfloat16, [BM, WN], frame_desc.layout)
    krh = _qgl.allocate_shared_memory(_qgl.bfloat16, [64, D], _qgl.NVMMASharedLayout.get_default_for([64, D], _qgl.bfloat16))
    bar = _qgl.allocate_shared_memory(_qgl.int64, [1], _qmbar.MBarrierLayout())
    _qmbar.init(bar, count=1)
    _qmbar.expect(bar, BM * (R + WN) * 2)
    _qtma.async_copy_global_to_shared(change_desc, [token * P, 0], bar, csm)
    _qtma.async_copy_global_to_shared(frame_desc, [0, pair * WN], bar, fsm)
    bl: _qgl.constexpr = _qgl.BlockedLayout([1, 8], [4, 8], [num_warps, 1], [1, 0])
    factor_r = _qgl.arange(0, R, _qgl.SliceLayout(1, bl))
    factor_c = _qgl.arange(0, WN, _qgl.SliceLayout(0, bl))
    chosen = _qgl.load(Routes + token * R + factor_r).to(_qgl.int64)
    _qcp.async_copy_global_to_shared(asm, Prod + chosen[:, None] * C + (pair * WN + factor_c)[None, :])
    kr = _qgl.arange(0, 64, _qgl.SliceLayout(1, bl))
    kc = _qgl.arange(0, D, _qgl.SliceLayout(0, bl))
    h_loc = kr // 32
    r_loc = kr % 32
    k_mask = (r_loc <= K)[:, None] & (kc < D)[None, :]
    k_off = ((2 * pair + h_loc) * KR_ROWS + _qgl.minimum(r_loc, K))[:, None] * D + kc[None, :]
    _qcp.async_copy_global_to_shared(krh, KR + token.to(_qgl.int64) * (H * KR_ROWS * D) + k_off, mask=k_mask)
    _qcp.commit_group()
    mma: _qgl.constexpr = _qgl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[num_warps, 1], instr_shape=[16, WN, 16])
    mmak32: _qgl.constexpr = _qgl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[num_warps, 1], instr_shape=[16, 32, 16])
    RL: _qgl.constexpr = _qgl.SliceLayout(1, mmak32)
    scale = _qgl.load(Scale).to(_qgl.float32)
    step = _qgl.load(Steps + token)
    q_inv0 = _qgl.load(Inv0 + token)
    rcp_q_inv0 = _qfg_mod._rcp_approx(q_inv0)
    sq0 = _qgl.load(SQ + token * H + 2 * pair)
    sq1 = _qgl.load(SQ + token * H + 2 * pair + 1)
    inv0_0 = _qgl.rsqrt(sq0 * (1.0 / D) + EPS_)
    inv0_1 = _qgl.rsqrt(sq1 * (1.0 / D) + EPS_)
    prow = token * P + _qgl.arange(0, BM, RL)
    g = _qgl.load(Inv + prow)
    shift0 = g * rcp_q_inv0 - 1.0
    _qcp.wait_group(0)
    _qmbar.wait(bar, 0)
    _qfence()
    _qgl.thread_barrier()
    acc = _qwmma(csm, asm, _qgl.zeros([BM, WN], _qgl.float32, mma), use_acc=False, is_async=True)
    acc = _qwmma_wait(0, deps=[acc])
    raw = scale * (acc + step * fsm.load(mma).to(_qgl.float32))
    x0, x1 = _qgl.split(_qgl.permute(_qgl.reshape(_qbf16(raw), [BM, 2, D]), (0, 2, 1)))
    a0 = _qgl.convert_layout(x0, _qgl.DotOperandLayout(operand_index=0, parent=mmak32, k_width=2))
    a1 = _qgl.convert_layout(x1, _qgl.DotOperandLayout(operand_index=0, parent=mmak32, k_width=2))
    z32 = _qgl.zeros([BM, 32], _qgl.float32, mmak32)
    sq0_all = _qwmma(a0, krh.slice(0, 32).permute((1, 0)), z32, use_acc=False, is_async=True)
    sq1_all = _qwmma(a1, krh.slice(32, 32).permute((1, 0)), z32, use_acc=False, is_async=True)
    f0 = x0.to(_qgl.float32)
    f1 = x1.to(_qgl.float32)
    m0 = _qgl.convert_layout(_qgl.sum(f0 * f0, 1), RL)
    m1 = _qgl.convert_layout(_qgl.sum(f1 * f1, 1), RL)
    sq0_all, sq1_all = _qwmma_wait(0, deps=[sq0_all, sq1_all, a0, a1])[:2]
    hk_base = (token * H + 2 * pair) * K
    _qfg_mod._head_weights_fused(sq0_all, m0, g, shift0, sq0, inv0_0, RK + hk_base, Prob + hk_base, Out, prow, pair, 0, H, K, D, BM, EPS_)
    _qfg_mod._head_weights_fused(sq1_all, m1, g, shift0, sq1, inv0_1, RK + hk_base + K, Prob + hk_base + K, Out, prow, pair, 1, H, K, D, BM, EPS_)
    _qmbar.invalidate(bar)
