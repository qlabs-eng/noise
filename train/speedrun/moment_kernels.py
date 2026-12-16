"""Finite attention moments for one-sided probes of reconstructed rotary coordinates. Identity queries
draw one position in each pair at weight 2. Cut queries use selected positions with inverse-probability weights.
Identity keys, raw values and gated value-table credits cover every position."""
import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import (
    async_copy as cp, fence_async_shared, mbarrier, tma, warpgroup_mma, warpgroup_mma_wait)
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor
from fixed_attention import _load_pair
from receiver_tiles import _axis_moment, _inverse_probability, _key_gluon_kernel, _raw_response, _rotary_coefficients
from ptx_helpers import _bf16

LOG2E = gl.constexpr(1.4426950408889634)
INV_LOG2E = gl.constexpr(0.6931471805599453)


@gluon.jit
def _rcp(x):
    return gl.inline_asm_elementwise("rcp.approx.ftz.f32 $0, $1;", "=f,f", [x], dtype=gl.float32, is_pure=True, pack=1)


@gluon.jit
def _normalized_move_fast(clean, inv_scale, sigma: gl.constexpr, eps: gl.constexpr):
    sq_eps = gl.sum(clean * clean, 1)[:, None] * (1.0 / 64.0) + eps * inv_scale * inv_scale
    inv = gl.rsqrt(sq_eps)
    inv_sq = inv * inv
    ratio = (2.0 * sigma * clean + sigma * sigma) * (1.0 / 64.0) * inv_sq
    root = gl.sqrt(1.0 + ratio)
    radial = -ratio * _rcp(root * (1.0 + root))
    return radial * inv, sigma * inv * (1.0 + radial), inv_scale * (1.0 / sigma)


@gluon.jit
def _pick_pos(step_i, row_i, p0, idx):
    """One position of each adjacent pair (2p, 2p + 1): the low bit of an integer hash of the pair, the head's row
    and the update's index."""
    p = (p0 + idx).to(gl.int32)
    z = p * 0x45D9F3B + row_i.to(gl.int32) * 0x1E35A7BD + step_i.to(gl.int32) * 0x2C1B3C6D + 71
    z = (z ^ (z >> 15)) * 0x2C1B3C6D
    z = (z ^ (z >> 12)) * 0x297A2D39
    bit = (z ^ (z >> 15)) & 1
    return p * 2 + bit


@gluon.jit
def _query_tile_sums(a, c, logits, asm, ktile, k2sm, n1, n2, d1, d2, l2, m2):
    """Accumulate one tile of the query numerator and denominator moments with keys, squared keys and logits.
    Used by the Identity and Cut query scans."""
    wn = a * c
    wnl = wn * logits
    al = a * logits
    asm.index(0).store(_bf16(wn))
    asm.index(1).store(_bf16(a))
    asm.index(2).store(_bf16(wnl))
    asm.index(3).store(_bf16(al))
    fence_async_shared()
    gl.thread_barrier()
    n1 = warpgroup_mma(asm.index(0), ktile, n1, is_async=True)
    n2 = warpgroup_mma(asm.index(0), k2sm, n2, is_async=True)
    d1 = warpgroup_mma(asm.index(1), ktile, d1, is_async=True)
    d2 = warpgroup_mma(asm.index(1), k2sm, d2, is_async=True)
    l2 = warpgroup_mma(asm.index(2), ktile, l2, is_async=True)
    m2 = warpgroup_mma(asm.index(3), ktile, m2, is_async=True)
    n1, n2, d1, d2, l2, m2 = warpgroup_mma_wait(0, deps=[n1, n2, d1, d2, l2, m2])
    return n1, n2, d1, d2, l2, m2


@gluon.jit
def _query_positions(Positions, step, row_hash, first, lanes, dense: gl.constexpr,
                     IdPos=None, row=0, id_slots: gl.constexpr = 0):
    if IdPos is not None:
        return gl.load(IdPos + row * id_slots + first + lanes)
    elif dense:
        return first + lanes
    elif Positions is None:
        return _pick_pos(step, row_hash, first, lanes)
    else:
        return gl.load(Positions + first + lanes)


@gluon.jit
def _pre_pack(n, slot, n_p, fbase, nbase, count, kd, vd, kp, vp, bar, ksm, vsm, BS:gl.constexpr):
    if n < n_p:
        _load_pair(kp, vp, bar, ksm, vsm, slot, fbase + n*BS, True, BS)
    else:
        _load_pair(kd, vd, bar, ksm, vsm, slot, nbase+(n-n_p)*BS, n<count, BS)


@gluon.jit
def _moment_queries_kernel(Q, Hub, k_desc, v_desc, InvScale, Cos, Sin, Lse, HubOut, Out, Step,
                       B: gl.constexpr, H: gl.constexpr, T: gl.constexpr,
                       BM: gl.constexpr, BS: gl.constexpr, STAGES: gl.constexpr,
                       Positions=None, Owners=None, Weights=None, OutMap=None, OUT_LAYER=None, OUT_TOKEN=None,
                       WINDOW: gl.constexpr = 0, SKIP_ROWS: gl.constexpr = 0, DENSE: gl.constexpr = False, Kpack=None, Vpack=None, PKidx=None, PKinv=None, ID_START: gl.constexpr = 0, ID_SKIP_THREE: gl.constexpr = False, ID_SKIP_SIX: gl.constexpr = False, ID_SKIP_TWO: gl.constexpr = False, IdPos=None, IdHT=None, DropPos=None, PPS_128: gl.constexpr = False, NO_Z0: gl.constexpr = False, ID_QUARTER: gl.constexpr = False):
    """Scan the keys of a sampled 64-query tile. Identity hashes each adjacent pair and doubles its kept response.
    The Cut reads its tile plan and inverse probabilities and limits receiver lags to its attention window."""
    id_stride: gl.constexpr = 4 if ID_QUARTER else 2
    if Positions is None and not DENSE:
        row = gl.program_id(0) + ID_START
        if ID_SKIP_TWO:
            row = gl.where(row >= 2 * B * H, row + 2 * B * H, row)
        elif ID_SKIP_THREE:
            row = gl.where(row >= 3 * B * H, row + B * H, row)
        if ID_SKIP_SIX:
            row = gl.where(row >= 6 * B * H, row + B * H, row)
        tile = T // id_stride // BM - 1 - gl.program_id(1)
        p0 = tile * BM
        s_min = p0 * id_stride
        s_max = s_min + id_stride * BM - 1
        block = row // (B * H)
        seq_idx, head = (row % (B * H)) // H, row % H
        row_hash = ((block * H + head) * B + seq_idx).to(gl.int32)
        step_i = gl.load(Step).to(gl.int32)
        hub_base, hub_col = (block * B + seq_idx) * T, head * 64
        start = 0
    elif DENSE:
        row = gl.program_id(0)
        if PPS_128:
            tile = T // 128 - 1 - gl.program_id(1)
            p0 = tile * BM
            s_min, s_max = tile * 128, tile * 128 + 127
        else:
            tile = T // BM - 1 - gl.program_id(1)
            p0 = tile * BM
            s_min, s_max = p0, p0 + BM - 1
        row_hash, step_i = 0, 0
        hub_base, hub_col = row * T, 0
        start = gl.maximum(s_min - WINDOW, 0) // BS
    else:
        tile = gl.num_programs(0) - 1 - gl.program_id(0)
        metadata = gl.load(Owners + tile)
        row = metadata >> 12
        if SKIP_ROWS:
            if row < SKIP_ROWS:
                return
        p0 = tile * BM
        s_min, s_max = ((metadata >> 6) & 63) * 64, ((metadata & 63) + 1) * 64 - 1
        row_hash, step_i = 0, 0
        hub_base, hub_col = row * T, 0
        start = gl.maximum(s_min - WINDOW, 0) // BS
    base = row * T
    hub_width: gl.constexpr = 512 if (Positions is None and not DENSE) else 64

    q_smem_lay: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BM, 64], gl.bfloat16)
    qsm = gl.allocate_shared_memory(gl.bfloat16, [BM, 64], q_smem_lay)
    hsm = gl.allocate_shared_memory(gl.bfloat16, [BM, 64], q_smem_lay)
    ksm = gl.allocate_shared_memory(gl.bfloat16, [STAGES, BS, 64], k_desc.layout)
    vsm = gl.allocate_shared_memory(gl.bfloat16, [STAGES, BS, 64], k_desc.layout)
    k2sm = gl.allocate_shared_memory(gl.bfloat16, [BS, 64], k_desc.layout)
    asm = gl.allocate_shared_memory(gl.bfloat16, [4, BM, BS], gl.NVMMASharedLayout.get_default_for([BM, BS], gl.bfloat16))

    bar = gl.allocate_shared_memory(gl.int64, [STAGES, 1], mbarrier.MBarrierLayout())
    for i in gl.static_range(STAGES):
        mbarrier.init(bar.index(i), count=1)

    last = s_max // BS + 1
    if DENSE:
        far_end = gl.maximum(start, last - (3 if PPS_128 else 2))
        npack = (far_end - start + 3) // 4
        count = npack + last - far_end
        fbase = (base + start * BS) // 4
        nbase = base + far_end * BS
        keep1 = gl.maximum(0, npack - 1)
        if NO_Z0:
            z0 = 0
        else:
            qseed = gl.load(Step + gl.load(OutMap + row // H)).to(gl.uint32)
            qh = (row.to(gl.uint32) * 0x1E35A7BD + tile.to(gl.uint32) * 0x4BBF3D15 + qseed * 0x2C1B3C6D + 0x51A3).to(gl.uint32)
            qh = (qh ^ (qh >> 16)) * 0x2C1B3C6D
            qh = (qh ^ (qh >> 12)) * 0x297A2D39
            qphase = ((qh ^ (qh >> 16)) & 3).to(gl.int32)
            z0 = gl.where(qphase < 2, keep1, 0)
    elif Positions is None:
        count = last - start
        qh = (row_hash.to(gl.uint32) * 0x1E35A7BD + tile.to(gl.uint32) * 0x4BBF3D15 + step_i.to(gl.uint32) * 0x2C1B3C6D + 0x7319).to(gl.uint32)
        qh = (qh ^ (qh >> 16)) * 0x2C1B3C6D
        qh = (qh ^ (qh >> 12)) * 0x297A2D39
        qphase = ((qh ^ (qh >> 16)) & 7).to(gl.int32)
        keep1 = gl.maximum(0, count - 2)
        keep2 = gl.maximum(0, count - 4)
        z0 = gl.where(qphase < 4, keep1, gl.where(qphase < 6, keep2, 0))
    else:
        count = last - start
        z0 = 0
    rem_count = count - z0
    for i in gl.static_range(STAGES):
        if DENSE:
            _pre_pack(z0 + i, i, npack, fbase, nbase, count, k_desc, v_desc, Kpack, Vpack, bar, ksm, vsm, BS)
        else:
            _load_pair(k_desc, v_desc, bar, ksm, vsm, i, base + (start + z0 + i) * BS, start + z0 + i < last, BS)

    g_lay: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [8, 1], [1, 0])
    gc = gl.arange(0, 64, gl.SliceLayout(0, g_lay))
    sel_g = _query_positions(Positions, step_i, row_hash, p0, gl.arange(0, BM, gl.SliceLayout(1, g_lay)), DENSE, IdPos, row, T // id_stride)
    cp.async_copy_global_to_shared(qsm, Q + (base + sel_g[:, None]).to(gl.int64) * 64 + gc[None, :])
    cp.async_copy_global_to_shared(hsm, Hub + (hub_base + sel_g[:, None]).to(gl.int64) * hub_width + hub_col + gc[None, :])
    cp.commit_group()

    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 2], instr_shape=[16, BS // 2, 16])
    mma_f: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 2], instr_shape=[16, 32, 16])

    offs_s = _query_positions(Positions, step_i, row_hash, p0, gl.arange(0, BM, gl.SliceLayout(1, mma_s)), DENSE, IdPos, row, T // id_stride)
    k_cols = gl.arange(0, BS, gl.SliceLayout(0, mma_s))
    lse = gl.load(Lse + base + offs_s) * LOG2E
    hub_out = gl.load(HubOut + base + offs_s)

    n1 = gl.zeros([BM, 64], gl.float32, mma_f)
    n2 = gl.zeros([BM, 64], gl.float32, mma_f)
    l2 = gl.zeros([BM, 64], gl.float32, mma_f)
    d1 = gl.zeros([BM, 64], gl.float32, mma_f)
    d2 = gl.zeros([BM, 64], gl.float32, mma_f)
    m2 = gl.zeros([BM, 64], gl.float32, mma_f)
    zero_s = gl.zeros([BM, BS], gl.float32, mma_s)

    cp.wait_group(0)
    fence_async_shared()
    gl.thread_barrier()
    SFU_SPLIT: gl.constexpr = True
    # Prologue tile 0 (zero-drain WGMMA pipeline + SFU split for ID & Short!)
    mbarrier.wait(bar.index(0), 0)
    kt0 = ksm.index(0)
    l0 = warpgroup_mma(qsm, kt0.permute((1, 0)), zero_s, use_acc=False, is_async=True)
    s0 = warpgroup_mma(hsm, vsm.index(0).permute((1, 0)), zero_s, use_acc=False, is_async=True)
    kl0 = kt0.load(g_lay).to(gl.float32)
    k2sm.store(_bf16(kl0 * kl0))
    if SFU_SPLIT:
        logits = warpgroup_mma_wait(1, deps=[l0])
        score_a = s0
    else:
        logits, score = warpgroup_mma_wait(0, deps=[l0, s0])

    n = 0
    for zi in range(rem_count - 1):
        ztile = z0 + zi
        it = start + ztile
        slot = n % STAGES
        nslot = (n + 1) % STAGES
        ktile = ksm.index(slot)
        logits = logits * (0.125 * LOG2E)
        if DENSE:
            if ztile < npack:
                packed_off = fbase + ztile * BS + k_cols
                valid_col = packed_off < (base + far_end * BS) // 4
                kp = gl.load(PKidx + packed_off, valid_col, other=0)
                lag = offs_s[:, None] - kp[None, :]
                ht_w = 4.0 if NO_Z0 else gl.where(ztile >= keep1, 4.0, 8.0)
                a = gl.where((lag >= 0) & (lag <= WINDOW) & valid_col[None, :], gl.exp2(logits - lse[:, None]) * ht_w, 0.0)
            else:
                kp = (far_end + ztile - npack) * BS + k_cols
                lag = offs_s[:, None] - kp[None, :]
                a = gl.where((lag >= 0) & (lag <= WINDOW), gl.exp2(logits - lse[:, None]), 0.0)
        elif Positions is None:
            id_ht = gl.where(ztile >= keep1, 1.0, gl.where(ztile >= keep2, 2.0, 4.0))
            if it * BS + BS - 1 > s_min:
                lag = offs_s[:, None] - (it * BS + k_cols)[None, :]
                a = gl.where(lag >= 0, gl.exp2(logits - lse[:, None]) * id_ht, 0.0)
            else:
                a = gl.exp2(logits - lse[:, None]) * id_ht
        else:
            if (it * BS + BS - 1 > s_min) | (s_max - it * BS > WINDOW):
                lag = offs_s[:, None] - (it * BS + k_cols)[None, :]
                a = gl.where((lag >= 0) & (lag <= WINDOW), gl.exp2(logits - lse[:, None]), 0.0)
            else:
                a = gl.exp2(logits - lse[:, None])
        asm.index(1).store(_bf16(a))
        asm.index(3).store(_bf16(a * logits))
        if SFU_SPLIT:
            score = warpgroup_mma_wait(0, deps=[score_a])
        c = score - hub_out[:, None]
        wn = a * c
        asm.index(0).store(_bf16(wn))
        asm.index(2).store(_bf16(wn * logits))
        fence_async_shared()
        gl.thread_barrier()
        n1_a = warpgroup_mma(asm.index(0), ktile, n1, is_async=True)
        n2_a = warpgroup_mma(asm.index(0), k2sm, n2, is_async=True)
        d1_a = warpgroup_mma(asm.index(1), ktile, d1, is_async=True)
        d2_a = warpgroup_mma(asm.index(1), k2sm, d2, is_async=True)
        l2_a = warpgroup_mma(asm.index(2), ktile, l2, is_async=True)
        m2_a = warpgroup_mma(asm.index(3), ktile, m2, is_async=True)
        mbarrier.wait(bar.index(nslot), ((n + 1) // STAGES) & 1)
        nkt = ksm.index(nslot)
        ln_a = warpgroup_mma(qsm, nkt.permute((1, 0)), zero_s, use_acc=False, is_async=True)
        sn_a = warpgroup_mma(hsm, vsm.index(nslot).permute((1, 0)), zero_s, use_acc=False, is_async=True)
        n1, n2, d1, d2, l2, m2 = warpgroup_mma_wait(2, deps=[n1_a, n2_a, d1_a, d2_a, l2_a, m2_a])
        gl.thread_barrier()
        if DENSE:
            _pre_pack(ztile + STAGES, slot, npack, fbase, nbase, count, k_desc, v_desc, Kpack, Vpack, bar, ksm, vsm, BS)
        else:
            nxt = it + STAGES
            _load_pair(k_desc, v_desc, bar, ksm, vsm, slot, base + nxt * BS, nxt < last, BS)
        klin_n = nkt.load(g_lay).to(gl.float32)
        k2sm.store(_bf16(klin_n * klin_n))
        if SFU_SPLIT:
            logits = warpgroup_mma_wait(1, deps=[ln_a])
            score_a = sn_a
        else:
            logits, score = warpgroup_mma_wait(0, deps=[ln_a, sn_a])
        n += 1

    # Epilogue tail tile (ztile = count - 1)
    if SFU_SPLIT:
        score = warpgroup_mma_wait(0, deps=[score_a])
    ztile = count - 1
    it = start + ztile
    slot = n % STAGES
    ktile = ksm.index(slot)
    logits = logits * (0.125 * LOG2E)
    c = score - hub_out[:, None]
    if DENSE:
        if ztile < npack:
            packed_off=fbase+ztile*BS+k_cols
            valid_col = packed_off < (base+far_end*BS)//4
            kp = gl.load(PKidx+packed_off, valid_col, other=0)
            lag=offs_s[:,None]-kp[None,:]
            a=gl.where((lag>=0) & (lag<=WINDOW) & valid_col[None,:], gl.exp2(logits-lse[:,None])*4.0, 0.)
        else:
            kp=(far_end+ztile-npack)*BS+k_cols
            lag=offs_s[:,None]-kp[None,:]
            a=gl.where((lag>=0)&(lag<=WINDOW),gl.exp2(logits-lse[:,None]),0.)
    elif Positions is None:
        if it * BS + BS - 1 > s_min:
            lag = offs_s[:, None] - (it * BS + k_cols)[None, :]
            a = gl.where(lag >= 0, gl.exp2(logits - lse[:, None]), 0.0)
        else:
            a = gl.exp2(logits - lse[:, None])
    else:
        if (it * BS + BS - 1 > s_min) | (s_max - it * BS > WINDOW):
            lag = offs_s[:, None] - (it * BS + k_cols)[None, :]
            a = gl.where((lag >= 0) & (lag <= WINDOW), gl.exp2(logits - lse[:, None]), 0.0)
        else:
            a = gl.exp2(logits - lse[:, None])
    n1, n2, d1, d2, l2, m2 = _query_tile_sums(
        a, c, logits, asm, ktile, k2sm, n1, n2, d1, d2, l2, m2)

    for i in gl.static_range(STAGES):
        mbarrier.invalidate(bar.index(i))

    pos_m = _query_positions(Positions, step_i, row_hash, p0, gl.arange(0, BM, gl.SliceLayout(1, mma_f)), DENSE, IdPos, row, T // id_stride)
    inv_m = gl.load(InvScale + base + pos_m)[:, None]
    eps: gl.constexpr = 1e-6 if (Positions is None and not DENSE) else 1.1920928955078125e-7
    logit_scale: gl.constexpr = 0.125 * INV_LOG2E
    clean = qsm.load(mma_f).to(gl.float32)
    a_m, b_m, inv_step = _normalized_move_fast(clean, inv_m, 0.003, eps)
    fn = n1 * 0.125
    mn = l2 * logit_scale
    zn = _axis_moment(a_m, b_m, fn, n2 * (0.5 / 64.0), mn,
                      gl.sum(clean * fn, 1), 0.5 * gl.sum(clean * mn, 1))
    fd = d1 * 0.125
    md = m2 * logit_scale
    zd = _axis_moment(a_m, b_m, fd, d2 * (0.5 / 64.0), md,
                      gl.sum(clean * fd, 1), 0.5 * gl.sum(clean * md, 1))
    out_l: gl.constexpr = gl.BlockedLayout([1, 1], [4, 8], [8, 1], [1, 0])
    ratio = gl.convert_layout(zn * _rcp(1.0 + zd) * inv_step, out_l)
    lanes = gl.arange(0, BM, gl.SliceLayout(1, out_l))
    pos = _query_positions(Positions, step_i, row_hash, p0, lanes, DENSE, IdPos, row, T // id_stride)
    d = gl.arange(0, 64, gl.SliceLayout(0, out_l))
    cs, sn = _rotary_coefficients(pos[:, None] * 32, Cos, Sin, d)
    credit = _raw_response(ratio, cs, sn)
    if Positions is None and not DENSE:
        gl.thread_barrier()
        if IdHT is None:
            response_weight = 2.0
        else:
            response_weight = gl.load(IdHT + row * (T // id_stride) + p0 + lanes)[:, None]
        qsm.store((response_weight * credit).to(gl.bfloat16))
        gl.thread_barrier()
        c_vec = qsm.load(g_lay)
        gl.store(Out + (hub_base + sel_g[:, None]).to(gl.int64) * 512 + hub_col + gc[None, :], c_vec)
        for offset in gl.static_range(1, id_stride):
            missed = sel_g ^ offset
            gl.store(Out + (hub_base + missed[:, None]).to(gl.int64) * 512 + hub_col + gc[None, :],
                     gl.zeros([BM, 64], gl.bfloat16, g_lay))
    else:
        layer = gl.load(OutMap + row // H)
        start_out = layer.to(gl.int64) * OUT_LAYER + (row % H) * 64
        if PPS_128:
            inv_prob = gl.load(IdHT + row * (T // 2) + p0 + lanes)[:, None]
        else:
            inv_prob = 1.0 if DENSE else gl.load(Weights + p0 + lanes)[:, None]
        gl.thread_barrier()
        qsm.store((credit.to(gl.bfloat16).to(gl.float32) * inv_prob).to(gl.bfloat16))
        gl.thread_barrier()
        gl.store(Out + start_out + sel_g[:, None].to(gl.int64) * OUT_TOKEN + gc[None, :], qsm.load(g_lay))
        if PPS_128:
            drop_g = gl.load(DropPos + row * (T // 2) + p0 + gl.arange(0, BM, gl.SliceLayout(1, g_lay)))
            gl.store(Out + start_out + drop_g[:, None].to(gl.int64) * OUT_TOKEN + gc[None, :], gl.zeros([BM, 64], gl.bfloat16, g_lay))


def _moment_query_scores(q_all, k_all, v_all, hub_tok, query_inv_scale,
                           cos, sin, lse_all, hub_out, out, step_t, skip0=False, skip3=False, skip6=False, skip2=False, query_positions=None, query_ht=None, quarter=False):
    """The Identity phase's query credits, into out (blocks, tokens, heads, 64); step_t: the update's index."""
    layers, b, h, t, _ = q_all.shape
    rows = layers * b * h
    bm, bs, stages = 64, 128, 2
    k_lay = gl.NVMMASharedLayout.get_default_for([bs, 64], gl.bfloat16)
    kd = TensorDescriptor.from_tensor(k_all.view(rows * t, 64), [bs, 64], k_lay)
    vd = TensorDescriptor.from_tensor(v_all.view(rows * t, 64), [bs, 64], k_lay)
    stride = 4 if quarter else 2
    assert query_positions.shape[-1] == query_ht.shape[-1] == t // stride
    _moment_queries_kernel[(rows - (int(skip0) + int(skip3) + int(skip6) + int(skip2)) * b * h, t // stride // bm)](
        q_all, hub_tok, kd, vd, query_inv_scale,
        cos, sin, lse_all, hub_out, out, step_t,
        B=b, H=h, T=t, BM=bm, BS=bs, STAGES=stages, ID_START=int(skip0) * b * h, ID_SKIP_THREE=skip3, ID_SKIP_SIX=skip6, ID_SKIP_TWO=skip2, IdPos=query_positions, IdHT=query_ht, ID_QUARTER=quarter, num_warps=8, enable_fp_fusion=True)


def moment_key_scores(q_all, k_all, v_all, hub_tok, key_inv_scale,
                         cos, sin, lse_all, hub_out, out, values, short_window, lexical, step_t=None, skip0=False, skip3=False, skip6=False, skip2=False):
    """The Identity phase's key credits (out) and value sums (values), both (blocks, tokens, heads, 64)."""
    layers, b, h, t, _ = q_all.shape
    rows = layers * b * h
    bt, bs, stages = 64, 64, 2
    gates, destinations, lexical_out = lexical
    kl = gl.NVMMASharedLayout.get_default_for([bt, 64], gl.bfloat16)
    ql = gl.NVMMASharedLayout.get_default_for([bs, 64], gl.bfloat16)
    sl = gl.NVMMASharedLayout(swizzle_byte_width=0, element_bitwidth=32, rank=2)
    kd = TensorDescriptor.from_tensor(k_all.view(rows * t, 64), [bt, 64], kl)
    vd = TensorDescriptor.from_tensor(v_all.view(rows * t, 64), [bt, 64], kl)
    qd = TensorDescriptor.from_tensor(q_all.view(rows * t, 64), [bs, 64], ql)
    hd = TensorDescriptor.from_tensor(hub_tok.view(layers * b * t, 512), [bs, 64], ql)
    ld = TensorDescriptor.from_tensor(lse_all.view(rows * t // bs, bs), [1, bs], sl)
    cd = TensorDescriptor.from_tensor(hub_out.view(rows * t // bs, bs), [1, bs], sl)
    _key_gluon_kernel[(rows - (int(skip0) + int(skip3) + int(skip6) + int(skip2)) * b * h, t // bt)](
        kd, vd, qd, hd, ld, cd, key_inv_scale, cos, sin, out, None, t * 512, 512, values,
        t * 512, 512, b, lexical_out, None, h, T=t, Window=short_window, Sigma=0.003,
        BT=bt, BS=bs, STAGES=stages, OUT_H=h, num_warps=4, enable_fp_fusion=True, Gates=gates, Destinations=destinations, StepT=step_t, ID_START=int(skip0) * b * h, ID_SKIP_THREE=skip3, ID_SKIP_SIX=skip6, ID_SKIP_TWO=skip2)



@gluon.jit
def _id_key_l1_only_k(
    k_desc, q_desc, h_desc, lse_desc, ValueOut,
    VALUE_LAYER, VALUE_TOKEN,
    ROWS: gl.constexpr, Lexical, Gates, Destinations, StepT,
    T: gl.constexpr, Window: gl.constexpr, BT: gl.constexpr, BS: gl.constexpr,
    STAGES: gl.constexpr, OUT_H: gl.constexpr, num_warps: gl.constexpr,
    ID_START: gl.constexpr = 0, ID_SKIP_THREE: gl.constexpr = False, ID_SKIP_SIX: gl.constexpr = False, ID_SKIP_TWO: gl.constexpr = False,
):
    """Exact 2-WGMMA linear Identity c_v + gated VE1/3/5/7 kernel (bit-exact to _key_gluon_kernel raw64/Lexical)."""
    head = gl.program_id(0) + ID_START
    if ID_SKIP_TWO:
        head = gl.where(head >= 2 * ROWS * OUT_H, head + 2 * ROWS * OUT_H, head)
    elif ID_SKIP_THREE:
        head = gl.where(head >= 3 * ROWS * OUT_H, head + ROWS * OUT_H, head)
    if ID_SKIP_SIX:
        head = gl.where(head >= 6 * ROWS * OUT_H, head + ROWS * OUT_H, head)
    t0 = gl.program_id(1) * BT
    base = head * T
    layer_row = head // OUT_H
    block = layer_row // ROWS
    hub_base, hub_col = layer_row * T, (head % OUT_H) * 64
    window = gl.where(block % 4 == 3, T, Window)

    ksm = gl.allocate_shared_memory(gl.bfloat16, [BT, 64], k_desc.layout)
    qsm = gl.allocate_shared_memory(gl.bfloat16, [STAGES, BS, 64], q_desc.layout)
    hsm = gl.allocate_shared_memory(gl.bfloat16, [STAGES, BS, 64], h_desc.layout)
    lsesm = gl.allocate_shared_memory(gl.float32, [STAGES, 1, BS], lse_desc.layout)
    kbar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    bar = gl.allocate_shared_memory(gl.int64, [STAGES, 1], mbarrier.MBarrierLayout())
    mbarrier.init(kbar, count=1)
    for st in gl.static_range(STAGES):
        mbarrier.init(bar.index(st), count=1)

    first = t0 // BS
    last_full = gl.minimum((t0 + BT - 1 + window) // BS + 1, T // BS)
    near_tiles: gl.constexpr = 128 // BS
    near = gl.minimum(last_full, first + near_tiles)
    b1 = gl.minimum(last_full, near + 2)
    b2 = gl.minimum(last_full, near + 6)
    step_i = gl.load(StepT).to(gl.int32)
    hz = (head * 0x45D9F3B + gl.program_id(1) * 0x1E35A7BD + step_i * 0x2C1B3C6D + 137).to(gl.int32)
    hz = (hz ^ (hz >> 15)) * 0x2C1B3C6D
    hz = (hz ^ (hz >> 12)) * 0x297A2D39
    phase = (hz ^ (hz >> 15)) & 7
    even_layer = ((block % 2) == 0) | (block % 4 == 3)
    stop_even = gl.where(phase < 4, near, gl.where(phase < 6, b1, gl.where(phase == 6, b2, last_full)))
    stop_odd = gl.where(phase < 4, b1, gl.where(phase < 6, b2, last_full))
    last = gl.where(even_layer, stop_even, stop_odd)

    mbarrier.expect(kbar, BT * 64 * 2)
    tma.async_copy_global_to_shared(k_desc, [base + t0, 0], kbar, ksm)
    for st in gl.static_range(STAGES - 1):
        r0 = base + (first + st) * BS
        hr0 = hub_base + (first + st) * BS
        pr = first + st < last
        mbarrier.expect(bar.index(st), 2 * BS * 64 * 2 + BS * 4, pred=pr)
        tma.async_copy_global_to_shared(q_desc, [r0, 0], bar.index(st), qsm.index(st), pred=pr)
        tma.async_copy_global_to_shared(h_desc, [hr0, hub_col], bar.index(st), hsm.index(st), pred=pr)
        tma.async_copy_global_to_shared(lse_desc, [r0 // BS, 0], bar.index(st), lsesm.index(st), pred=pr)

    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[num_warps, 1], instr_shape=[16, BS, 16])
    mma_f: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[num_warps, 1], instr_shape=[16, 64, 16])
    a_f: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mma_f, k_width=2)
    vec_lay: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [num_warps, 1], [1, 0])
    target = t0 + gl.arange(0, BT, gl.SliceLayout(1, mma_s))
    cols = gl.arange(0, BS, gl.SliceLayout(0, mma_s))
    raw64 = gl.zeros([BT, 64], gl.float32, mma_f)
    zero_s = gl.zeros([BT, BS], gl.float32, mma_s)
    lse_view = lsesm._reinterpret(gl.float32, [STAGES, BS], gl.SwizzledSharedLayout(1, 1, 1, [0]))
    mbarrier.wait(kbar, 0)

    n = 0
    for it in range(first, last):
        slot = n % STAGES
        ns = (n + STAGES - 1) % STAGES
        up = it + STAGES - 1
        r1 = base + up * BS
        hr1 = hub_base + up * BS
        pr1 = up < last
        gl.thread_barrier()
        mbarrier.expect(bar.index(ns), 2 * BS * 64 * 2 + BS * 4, pred=pr1)
        tma.async_copy_global_to_shared(q_desc, [r1, 0], bar.index(ns), qsm.index(ns), pred=pr1)
        tma.async_copy_global_to_shared(h_desc, [hr1, hub_col], bar.index(ns), hsm.index(ns), pred=pr1)
        tma.async_copy_global_to_shared(lse_desc, [r1 // BS, 0], bar.index(ns), lsesm.index(ns), pred=pr1)
        mbarrier.wait(bar.index(slot), (n // STAGES) & 1)
        logit = warpgroup_mma(ksm, qsm.index(slot).permute((1, 0)), zero_s, use_acc=False, is_async=True)
        lse = lse_view.index(slot).load(gl.SliceLayout(0, mma_s)) * LOG2E
        logit = warpgroup_mma_wait(0, deps=[logit])
        weights = gl.exp2(logit * (0.125 * LOG2E) - lse[None, :])
        if (it * BS < t0 + BT - 1) | (it * BS + BS - 1 - t0 > window):
            lag = (it * BS + cols)[None, :] - target[:, None]
            weights = gl.where((lag >= 0) & (lag <= window), weights, 0.0)
        inv_p = _inverse_probability(it, near, b1, b2, True, even_layer)
        prob = gl.convert_layout(_bf16(weights * inv_p), a_f)
        raw64 = warpgroup_mma(prob, hsm.index(slot), raw64, is_async=True)
        raw64, prob = warpgroup_mma_wait(0, deps=[raw64, prob])
        n += 1

    mbarrier.invalidate(kbar)
    for st in gl.static_range(STAGES):
        mbarrier.invalidate(bar.index(st))

    value_rows = t0 + gl.arange(0, BT, gl.SliceLayout(1, mma_f))
    value_cols = gl.arange(0, 64, gl.SliceLayout(0, mma_f))
    value = raw64.to(gl.bfloat16)
    if block % 2 == 1:
        table = block // 2
        pos_v = (layer_row % ROWS) * T + value_rows
        z = gl.load(Gates + (table * (ROWS * T) + pos_v) * OUT_H + head % OUT_H).to(gl.float32)
        gated = value.to(gl.float32) * (2.0 / (1.0 + gl.exp2(-z * LOG2E)))[:, None]
        dst = gl.load(Destinations + pos_v).to(gl.int32)
        offsets = (((dst * 4 + table) * OUT_H + head % OUT_H) * 64)[:, None].to(gl.int64) + value_cols[None, :]
        gl.store(Lexical + offsets, gated)

    v_rows = t0 + gl.arange(0, BT, gl.SliceLayout(1, vec_lay))
    v_cols = gl.arange(0, 64, gl.SliceLayout(0, vec_lay))
    gl.thread_barrier()
    ksm.store(value)
    gl.thread_barrier()
    gl.store(ValueOut + layer_row.to(gl.int64) * VALUE_LAYER + v_rows[:, None].to(gl.int64) * VALUE_TOKEN + v_cols[None, :] + (head % OUT_H) * 64, ksm.load(vec_lay))


def moment_key_l1_only(q_all, k_all, hub_tok, lse_all, values, short_window, lexical, step_t, id_start_blk: int = 1, num_blks: int = 7, skip3=False, skip6=False, skip2=False):
    """Exact 2-WGMMA linear Identity c_v + VE1/3/5/7 scan for num_blks starting at id_start_blk."""
    layers, b, h, t, _ = q_all.shape
    rows = layers * b * h
    bt, bs, stages = 64, 64, 3
    gates, destinations, lexical_out = lexical
    kl = gl.NVMMASharedLayout.get_default_for([bt, 64], gl.bfloat16)
    ql = gl.NVMMASharedLayout.get_default_for([bs, 64], gl.bfloat16)
    sl = gl.NVMMASharedLayout(swizzle_byte_width=0, element_bitwidth=32, rank=2)
    kd = TensorDescriptor.from_tensor(k_all.view(rows * t, 64), [bt, 64], kl)
    qd = TensorDescriptor.from_tensor(q_all.view(rows * t, 64), [bs, 64], ql)
    hd = TensorDescriptor.from_tensor(hub_tok.view(layers * b * t, 512), [bs, 64], ql)
    ld = TensorDescriptor.from_tensor(lse_all.view(rows * t // bs, bs), [1, bs], sl)
    _id_key_l1_only_k[((num_blks - int(skip2)) * b * h, t // bt)](
        kd, qd, hd, ld, values, t * 512, 512,
        b, lexical_out, gates, destinations, step_t,
        T=t, Window=short_window, BT=bt, BS=bs, STAGES=stages, OUT_H=h,
        num_warps=4, enable_fp_fusion=True, ID_START=id_start_blk * b * h, ID_SKIP_THREE=skip3, ID_SKIP_SIX=skip6, ID_SKIP_TWO=skip2,
    )


# =============================================================================
# K1-v2: Zero-Spill Multi-Stage (STAGES=3/4) SMEM-Aliased Dense Q4/5
# =============================================================================

@gluon.jit
def _moment_queries_madow_sN_0spill_k(
    Q, Hub, k_desc, v_desc, InvScale, Cos, Sin, Lse, HubOut, Out, Step,
    B: gl.constexpr, H: gl.constexpr, T: gl.constexpr,
    BM: gl.constexpr, BS: gl.constexpr, STAGES: gl.constexpr,
    OutMap, OUT_LAYER, OUT_TOKEN,
    WINDOW: gl.constexpr,
    IdPos, IdHT, DropPos, SelTile, SelCount,
    PPS_128: gl.constexpr = False,
    TAIL_START: gl.constexpr = 0, TAIL_KEEP: gl.constexpr = 8,
):
    """Zero-spill STAGES=3 (72KB) or STAGES=4 (80KB) Cut Q4/5 Madow kernel.
    Aliases tail k2sm & asm[0..3] onto statically dead hsm + vsm[0..3] -> ZERO extra registers!"""
    NT: gl.constexpr = T // BS
    NT_Q: gl.constexpr = (T // 128) if PPS_128 else (T // 64)
    row = gl.program_id(0)
    if TAIL_KEEP < H:
        if row >= TAIL_START:
            loc = row - TAIL_START
            row = TAIL_START + (loc // TAIL_KEEP) * H + (loc % TAIL_KEEP)
    tile = NT_Q - 1 - gl.program_id(1)
    p0 = tile * BM
    base = row * T
    hub_base = row * T
    cta = row * NT_Q + tile
    sel_base = cta.to(gl.int64) * NT
    count = gl.load(SelCount + cta)

    q_smem_lay: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BM, 64], gl.bfloat16)
    qsm = gl.allocate_shared_memory(gl.bfloat16, [BM, 64], q_smem_lay)
    hsm = gl.allocate_shared_memory(gl.bfloat16, [BM, 64], q_smem_lay)
    ksm = gl.allocate_shared_memory(gl.bfloat16, [STAGES, BS, 64], k_desc.layout)
    vsm = gl.allocate_shared_memory(gl.bfloat16, [STAGES, BS, 64], k_desc.layout)
    if STAGES < 4:
        k2sm_alloc = gl.allocate_shared_memory(gl.bfloat16, [BS, 64], k_desc.layout)

    bar = gl.allocate_shared_memory(gl.int64, [STAGES, 1], mbarrier.MBarrierLayout())
    for i in gl.static_range(STAGES):
        mbarrier.init(bar.index(i), count=1)

    first_visit = gl.load(SelTile + sel_base)
    for i in gl.static_range(STAGES):
        valid_i = i < count
        vi = first_visit if i == 0 else gl.load(SelTile + sel_base + i, mask=valid_i, other=0)
        _load_pair(k_desc, v_desc, bar, ksm, vsm, i, base + (vi & 31) * BS, valid_i, BS)

    g_lay: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [4, 1], [1, 0])
    gc = gl.arange(0, 64, gl.SliceLayout(0, g_lay))
    if PPS_128:
        sel_g = gl.load(IdPos + row * (T // 2) + p0 + gl.arange(0, BM, gl.SliceLayout(1, g_lay)))
    else:
        sel_g = p0 + gl.arange(0, BM, gl.SliceLayout(1, g_lay))
    cp.async_copy_global_to_shared(qsm, Q + (base + sel_g[:, None]).to(gl.int64) * 64 + gc[None, :])
    cp.async_copy_global_to_shared(hsm, Hub + (hub_base + sel_g[:, None]).to(gl.int64) * 64 + gc[None, :])
    cp.commit_group()

    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, BS, 16])
    mma_f: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 64, 16])
    a_f: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mma_f, k_width=2)

    if PPS_128:
        offs_s = gl.load(IdPos + row * (T // 2) + p0 + gl.arange(0, BM, gl.SliceLayout(1, mma_s)))
    else:
        offs_s = p0 + gl.arange(0, BM, gl.SliceLayout(1, mma_s))
    k_cols = gl.arange(0, BS, gl.SliceLayout(0, mma_s))
    lse = gl.load(Lse + base + offs_s) * LOG2E
    hub_out = gl.load(HubOut + base + offs_s)

    n1 = gl.zeros([BM, 64], gl.float32, mma_f)
    d1 = gl.zeros([BM, 64], gl.float32, mma_f)
    zero_s = gl.zeros([BM, BS], gl.float32, mma_s)

    cp.wait_group(0)
    fence_async_shared()
    gl.thread_barrier()
    mbarrier.wait(bar.index(0), 0)
    l0 = warpgroup_mma(qsm, ksm.index(0).permute((1, 0)), zero_s, use_acc=False, is_async=True)
    s0 = warpgroup_mma(hsm, vsm.index(0).permute((1, 0)), zero_s, use_acc=False, is_async=True)
    logits = warpgroup_mma_wait(1, deps=[l0])
    score_a = s0

    n = 0
    visit = first_visit
    for zi in range(count - 1):
        slot = n % STAGES
        nslot = (n + 1) % STAGES
        ktile = ksm.index(slot)
        logits = logits * (0.125 * LOG2E)
        kt = visit & 31
        inv_p = ((visit >> 5) + 0x3f800000).to(gl.float32, bitcast=True)
        kp = kt * BS + k_cols
        lag = offs_s[:, None] - kp[None, :]
        a = gl.where((lag >= 0) & (lag <= WINDOW), gl.exp2(logits - lse[:, None]) * inv_p, 0.0)
        ad = gl.convert_layout(_bf16(a), a_f)
        score = warpgroup_mma_wait(0, deps=[score_a])
        c = score - hub_out[:, None]
        wn = a * c
        wd = gl.convert_layout(_bf16(wn), a_f)
        n1_a = warpgroup_mma(wd, ktile, n1, is_async=True)
        d1_a = warpgroup_mma(ad, ktile, d1, is_async=True)
        mbarrier.wait(bar.index(nslot), ((n + 1) // STAGES) & 1)
        nkt = ksm.index(nslot)
        ln_a = warpgroup_mma(qsm, nkt.permute((1, 0)), zero_s, use_acc=False, is_async=True)
        sn_a = warpgroup_mma(hsm, vsm.index(nslot).permute((1, 0)), zero_s, use_acc=False, is_async=True)
        n1, d1, wd, ad = warpgroup_mma_wait(2, deps=[n1_a, d1_a, wd, ad])
        gl.thread_barrier()
        up = zi + STAGES
        valid_u = up < count
        visit = gl.load(SelTile + sel_base + zi + 1)
        up_v = gl.load(SelTile + sel_base + up, mask=valid_u, other=0)
        _load_pair(k_desc, v_desc, bar, ksm, vsm, slot, base + (up_v & 31) * BS, valid_u, BS)
        logits = warpgroup_mma_wait(1, deps=[ln_a])
        score_a = sn_a
        n += 1

    # Tail tile: score_a finishes -> hsm & ALL vsm[0..STAGES-1] are 100% STATICALLY DEAD!
    score = warpgroup_mma_wait(0, deps=[score_a])
    slot = n % STAGES
    ktile = ksm.index(slot)
    logits = logits * (0.125 * LOG2E)
    c = score - hub_out[:, None]
    kt = visit & 31
    inv_p = ((visit >> 5) + 0x3f800000).to(gl.float32, bitcast=True)
    kp = kt * BS + k_cols
    lag = offs_s[:, None] - kp[None, :]
    a = gl.where((lag >= 0) & (lag <= WINDOW), gl.exp2(logits - lse[:, None]) * inv_p, 0.0)
    gl.thread_barrier()
    key = ktile.load(g_lay).to(gl.float32)
    if STAGES >= 4:
        k2sm = hsm
        asm0 = vsm.index(0); asm1 = vsm.index(1); asm2 = vsm.index(2); asm3 = vsm.index(3)
    else:
        k2sm = k2sm_alloc
        asm0 = vsm.index(0); asm1 = vsm.index(1); asm2 = vsm.index(2); asm3 = hsm
    k2sm.store(_bf16(key * key))
    zero_f = gl.zeros([BM, 64], gl.float32, mma_f)
    ht = count.to(gl.float32)
    wn = a * c
    asm0.store(_bf16(wn))
    asm1.store(_bf16(a))
    asm2.store(_bf16(wn * logits))
    asm3.store(_bf16(a * logits))
    fence_async_shared()
    gl.thread_barrier()
    n1 = warpgroup_mma(asm0, ktile, n1, is_async=True)
    n2 = warpgroup_mma(asm0, k2sm, zero_f, use_acc=False, is_async=True)
    l2 = warpgroup_mma(asm2, ktile, zero_f, use_acc=False, is_async=True)
    n1, n2, l2 = warpgroup_mma_wait(0, deps=[n1, n2, l2])
    n2, l2 = n2 * ht, l2 * ht

    if PPS_128:
        pos_m = gl.load(IdPos + row * (T // 2) + p0 + gl.arange(0, BM, gl.SliceLayout(1, mma_f)))
    else:
        pos_m = p0 + gl.arange(0, BM, gl.SliceLayout(1, mma_f))
    inv_m = gl.load(InvScale + base + pos_m)[:, None]
    eps: gl.constexpr = 1.1920928955078125e-7
    logit_scale: gl.constexpr = 0.125 * INV_LOG2E
    clean = qsm.load(mma_f).to(gl.float32)
    a_m, b_m, inv_step = _normalized_move_fast(clean, inv_m, 0.003, eps)
    fn = n1 * 0.125
    mn = l2 * logit_scale
    zn = _axis_moment(a_m, b_m, fn, n2 * (0.5 / 64.0), mn, gl.sum(clean * fn, 1), 0.5 * gl.sum(clean * mn, 1))
    d1 = warpgroup_mma(asm1, ktile, d1, is_async=True)
    d2 = warpgroup_mma(asm1, k2sm, zero_f, use_acc=False, is_async=True)
    m2 = warpgroup_mma(asm3, ktile, zero_f, use_acc=False, is_async=True)
    d1, d2, m2 = warpgroup_mma_wait(0, deps=[d1, d2, m2])
    d2, m2 = d2 * ht, m2 * ht
    for i in gl.static_range(STAGES):
        mbarrier.invalidate(bar.index(i))
    fd = d1 * 0.125
    md = m2 * logit_scale
    zd = _axis_moment(a_m, b_m, fd, d2 * (0.5 / 64.0), md, gl.sum(clean * fd, 1), 0.5 * gl.sum(clean * md, 1))
    out_l: gl.constexpr = gl.BlockedLayout([1, 1], [4, 8], [4, 1], [1, 0])
    ratio = gl.convert_layout(zn * _rcp(1.0 + zd) * inv_step, out_l)
    lanes = gl.arange(0, BM, gl.SliceLayout(1, out_l))
    if PPS_128:
        pos = gl.load(IdPos + row * (T // 2) + p0 + lanes)
    else:
        pos = p0 + lanes
    d = gl.arange(0, 64, gl.SliceLayout(0, out_l))
    cs, sn = _rotary_coefficients(pos[:, None] * 32, Cos, Sin, d)
    credit = _raw_response(ratio, cs, sn)
    layer = gl.load(OutMap + row // H)
    start_out = layer.to(gl.int64) * OUT_LAYER + (row % H) * 64
    if PPS_128:
        inv_prob = gl.load(IdHT + row * (T // 2) + p0 + lanes)[:, None]
        gl.thread_barrier()
        qsm.store((credit.to(gl.bfloat16).to(gl.float32) * inv_prob).to(gl.bfloat16))
        gl.thread_barrier()
        gl.store(Out + start_out + sel_g[:, None].to(gl.int64) * OUT_TOKEN + gc[None, :], qsm.load(g_lay))
        drop_g = gl.load(DropPos + row * (T // 2) + p0 + gl.arange(0, BM, gl.SliceLayout(1, g_lay)))
        gl.store(Out + start_out + drop_g[:, None].to(gl.int64) * OUT_TOKEN + gc[None, :], gl.zeros([BM, 64], gl.bfloat16, g_lay))
    else:
        gl.thread_barrier()
        qsm.store(credit.to(gl.bfloat16))
        gl.thread_barrier()
        gl.store(Out + start_out + sel_g[:, None].to(gl.int64) * OUT_TOKEN + gc[None, :], qsm.load(g_lay))


# =============================================================================
# K2-v2: Zero-Spill 4-Warp SMEM-Aliased B7 SYM44 G=4 Q7 (88KB / 96KB = 2 CTA/SM!)
# =============================================================================

@gluon.jit
def _load_four_v(keys, values, barrier, ksm, vsm0, vsm1, vsm2, vsm3, slot, row, delta, active, BS: gl.constexpr):
    mbarrier.expect(barrier.index(slot), 5 * BS * 64 * 2, pred=active)
    tma.async_copy_global_to_shared(keys, [row, 0], barrier.index(slot), ksm.index(slot), pred=active)
    tma.async_copy_global_to_shared(values, [row, 0], barrier.index(slot), vsm0.index(slot), pred=active)
    tma.async_copy_global_to_shared(values, [row + delta, 0], barrier.index(slot), vsm1.index(slot), pred=active)
    tma.async_copy_global_to_shared(values, [row + 2 * delta, 0], barrier.index(slot), vsm2.index(slot), pred=active)
    tma.async_copy_global_to_shared(values, [row + 3 * delta, 0], barrier.index(slot), vsm3.index(slot), pred=active)


@gluon.jit
def _pair_dense_queries_madow_4w_0spill_k(
    Q, Hub, k_desc, v_desc, InvScale, Cos, Sin, Lse, HubOut, Out, Step,
    B: gl.constexpr, H: gl.constexpr, T: gl.constexpr,
    BM: gl.constexpr, BS: gl.constexpr,
    OutMap, OUT_LAYER, OUT_TOKEN,
    WINDOW: gl.constexpr,
    SelTile, SelCount,
    GROUPS: gl.constexpr,
    IdPos=None, IdHT=None, DropPos=None,
    PPS_128: gl.constexpr = True,
    K_STAGES: gl.constexpr = 2,
    V_STAGES: gl.constexpr = 1,
):
    """Zero-spill 4-warp Reg-A-in-loop + SMEM-aliased-epilogue SYM44 G=4 Q7 (88KB K2V1 / 96KB K3V1 = 2 CTA/SM!)."""
    NT: gl.constexpr = T // BS
    NT_Q: gl.constexpr = (T // 128) if PPS_128 else (T // 64)
    item = gl.program_id(0) // GROUPS
    gp = gl.program_id(0) % GROUPS
    dst_row = item * H + gp * 4
    p0_id = item * GROUPS + gp
    tile = NT_Q - 1 - gl.program_id(1)
    row = dst_row
    p0 = tile * BM
    base = row * T
    hub_base = row * T
    cta = p0_id * NT_Q + tile
    sel_base = cta.to(gl.int64) * NT
    count = gl.load(SelCount + cta)

    q_smem_lay: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BM, 64], gl.bfloat16)
    qsm = gl.allocate_shared_memory(gl.bfloat16, [BM, 64], q_smem_lay)
    hsm = gl.allocate_shared_memory(gl.bfloat16, [BM, 64], q_smem_lay)
    hsm_b = gl.allocate_shared_memory(gl.bfloat16, [BM, 64], q_smem_lay)
    hsm_c = gl.allocate_shared_memory(gl.bfloat16, [BM, 64], q_smem_lay)
    hsm_d = gl.allocate_shared_memory(gl.bfloat16, [BM, 64], q_smem_lay)
    ksm = gl.allocate_shared_memory(gl.bfloat16, [K_STAGES, BS, 64], k_desc.layout)
    gl.static_assert(K_STAGES == 2 and V_STAGES == 2)
    vsm = gl.allocate_shared_memory(gl.bfloat16, [2, BS, 64], k_desc.layout)
    vsm_b = gl.allocate_shared_memory(gl.bfloat16, [2, BS, 64], k_desc.layout)
    vsm_c = gl.allocate_shared_memory(gl.bfloat16, [2, BS, 64], k_desc.layout)
    vsm_d = gl.allocate_shared_memory(gl.bfloat16, [2, BS, 64], k_desc.layout)
    bar = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    mbarrier.init(bar.index(0), count=1)
    mbarrier.init(bar.index(1), count=1)

    first_visit = gl.load(SelTile + sel_base)
    second_visit = gl.load(SelTile + sel_base + 1, mask=count > 1, other=0)
    _load_four_v(k_desc, v_desc, bar, ksm, vsm, vsm_b, vsm_c, vsm_d, 0, base + (first_visit & 31) * BS, T, True, BS)
    _load_four_v(k_desc, v_desc, bar, ksm, vsm, vsm_b, vsm_c, vsm_d, 1, base + (second_visit & 31) * BS, T, count > 1, BS)

    g_lay: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [4, 1], [1, 0])
    gc = gl.arange(0, 64, gl.SliceLayout(0, g_lay))
    if PPS_128:
        id_base = p0_id.to(gl.int64) * (T // 2) + p0
        sel_g = gl.load(IdPos + id_base + gl.arange(0, BM, gl.SliceLayout(1, g_lay)))
    else:
        sel_g = p0 + gl.arange(0, BM, gl.SliceLayout(1, g_lay))
    cp.async_copy_global_to_shared(qsm, Q + (base + sel_g[:, None]).to(gl.int64) * 64 + gc[None, :])
    cp.async_copy_global_to_shared(hsm, Hub + (hub_base + sel_g[:, None]).to(gl.int64) * 64 + gc[None, :])
    cp.async_copy_global_to_shared(hsm_b, Hub + (hub_base + T + sel_g[:, None]).to(gl.int64) * 64 + gc[None, :])
    cp.async_copy_global_to_shared(hsm_c, Hub + (hub_base + 2 * T + sel_g[:, None]).to(gl.int64) * 64 + gc[None, :])
    cp.async_copy_global_to_shared(hsm_d, Hub + (hub_base + 3 * T + sel_g[:, None]).to(gl.int64) * 64 + gc[None, :])
    cp.commit_group()

    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, BS, 16])
    mma_f: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 64, 16])
    a_f: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mma_f, k_width=2)

    if PPS_128:
        offs_s = gl.load(IdPos + id_base + gl.arange(0, BM, gl.SliceLayout(1, mma_s)))
    else:
        offs_s = p0 + gl.arange(0, BM, gl.SliceLayout(1, mma_s))
    k_cols = gl.arange(0, BS, gl.SliceLayout(0, mma_s))
    lse = gl.load(Lse + base + offs_s) * LOG2E
    hub_out = (gl.load(HubOut + base + offs_s) + gl.load(HubOut + base + T + offs_s)
               + gl.load(HubOut + base + 2 * T + offs_s) + gl.load(HubOut + base + 3 * T + offs_s))

    n1 = gl.zeros([BM, 64], gl.float32, mma_f)
    d1 = gl.zeros([BM, 64], gl.float32, mma_f)
    zero_s = gl.zeros([BM, BS], gl.float32, mma_s)

    cp.wait_group(0)
    fence_async_shared()
    gl.thread_barrier()
    mbarrier.wait(bar.index(0), 0)
    l0 = warpgroup_mma(qsm, ksm.index(0).permute((1, 0)), zero_s, use_acc=False, is_async=True)
    s0 = warpgroup_mma(hsm, vsm.index(0).permute((1, 0)), zero_s, use_acc=False, is_async=True)
    s0 = warpgroup_mma(hsm_b, vsm_b.index(0).permute((1, 0)), s0, use_acc=True, is_async=True)
    s0 = warpgroup_mma(hsm_c, vsm_c.index(0).permute((1, 0)), s0, use_acc=True, is_async=True)
    s0 = warpgroup_mma(hsm_d, vsm_d.index(0).permute((1, 0)), s0, use_acc=True, is_async=True)
    logits = warpgroup_mma_wait(4, deps=[l0])
    score_a = s0

    n = 0
    visit = first_visit
    for zi in range(count - 1):
        slot = n % K_STAGES
        nslot = (n + 1) % K_STAGES
        ktile = ksm.index(slot)
        logits = logits * (0.125 * LOG2E)
        kt = visit & 31
        inv_p = ((visit >> 5) + 0x3f800000).to(gl.float32, bitcast=True)
        kp = kt * BS + k_cols
        lag = offs_s[:, None] - kp[None, :]
        a = gl.where((lag >= 0) & (lag <= WINDOW), gl.exp2(logits - lse[:, None]) * inv_p, 0.0)
        ad = gl.convert_layout(_bf16(a), a_f)
        score = warpgroup_mma_wait(0, deps=[score_a])
        nxt_visit = gl.load(SelTile + sel_base + zi + 1)
        c = 0.25 * (score - hub_out[:, None])
        wd = gl.convert_layout(_bf16(a * c), a_f)
        n1_a = warpgroup_mma(wd, ktile, n1, is_async=True)
        d1_a = warpgroup_mma(ad, ktile, d1, is_async=True)
        mbarrier.wait(bar.index(nslot), ((n + 1) >> 1) & 1)
        ln_a = warpgroup_mma(qsm, ksm.index(nslot).permute((1, 0)), zero_s, use_acc=False, is_async=True)
        sn_a = warpgroup_mma(hsm, vsm.index(nslot).permute((1, 0)), zero_s, use_acc=False, is_async=True)
        sn_a = warpgroup_mma(hsm_b, vsm_b.index(nslot).permute((1, 0)), sn_a, use_acc=True, is_async=True)
        sn_a = warpgroup_mma(hsm_c, vsm_c.index(nslot).permute((1, 0)), sn_a, use_acc=True, is_async=True)
        sn_a = warpgroup_mma(hsm_d, vsm_d.index(nslot).permute((1, 0)), sn_a, use_acc=True, is_async=True)
        n1, d1, wd, ad = warpgroup_mma_wait(5, deps=[n1_a, d1_a, wd, ad])
        gl.thread_barrier()
        up = zi + 2
        valid_u = up < count
        visit = nxt_visit
        up_v = gl.load(SelTile + sel_base + up, mask=valid_u, other=0)
        _load_four_v(k_desc, v_desc, bar, ksm, vsm, vsm_b, vsm_c, vsm_d, slot, base + (up_v & 31) * BS, T, valid_u, BS)
        logits = warpgroup_mma_wait(4, deps=[ln_a])
        score_a = sn_a
        n += 1

    # Tail tile: score_a finishes -> hsm, hsm_b, hsm_c, hsm_d AND vsm are ALL 100% STATICALLY DEAD!
    score = warpgroup_mma_wait(0, deps=[score_a])
    slot = n % K_STAGES
    ktile = ksm.index(slot)
    k2sm = vsm.index(0)
    logits = logits * (0.125 * LOG2E)
    c = 0.25 * (score - hub_out[:, None])
    kt = visit & 31
    inv_p = ((visit >> 5) + 0x3f800000).to(gl.float32, bitcast=True)
    kp = kt * BS + k_cols
    lag = offs_s[:, None] - kp[None, :]
    a = gl.where((lag >= 0) & (lag <= WINDOW), gl.exp2(logits - lse[:, None]) * inv_p, 0.0)
    gl.thread_barrier()
    key = ktile.load(g_lay).to(gl.float32)
    k2sm.store(_bf16(key * key))
    zero_f = gl.zeros([BM, 64], gl.float32, mma_f)
    ht = count.to(gl.float32)
    wn = a * c
    hsm.store(_bf16(wn))
    hsm_b.store(_bf16(a))
    hsm_c.store(_bf16(wn * logits))
    hsm_d.store(_bf16(a * logits))
    fence_async_shared()
    gl.thread_barrier()

    n1 = warpgroup_mma(hsm, ktile, n1, is_async=True)
    n2 = warpgroup_mma(hsm, k2sm, zero_f, use_acc=False, is_async=True)
    l2 = warpgroup_mma(hsm_c, ktile, zero_f, use_acc=False, is_async=True)
    n1, n2, l2 = warpgroup_mma_wait(0, deps=[n1, n2, l2])
    n2, l2 = n2 * ht, l2 * ht

    if PPS_128:
        pos_m = gl.load(IdPos + id_base + gl.arange(0, BM, gl.SliceLayout(1, mma_f)))
    else:
        pos_m = p0 + gl.arange(0, BM, gl.SliceLayout(1, mma_f))
    inv_m = gl.load(InvScale + base + pos_m)[:, None]
    eps: gl.constexpr = 1.1920928955078125e-7
    logit_scale: gl.constexpr = 0.125 * INV_LOG2E
    clean = qsm.load(mma_f).to(gl.float32)
    a_m, b_m, inv_step = _normalized_move_fast(clean, inv_m, 0.003, eps)
    fn = n1 * 0.125
    mn = l2 * logit_scale
    zn = _axis_moment(a_m, b_m, fn, n2 * (0.5 / 64.0), mn, gl.sum(clean * fn, 1), 0.5 * gl.sum(clean * mn, 1))

    d1 = warpgroup_mma(hsm_b, ktile, d1, is_async=True)
    d2 = warpgroup_mma(hsm_b, k2sm, zero_f, use_acc=False, is_async=True)
    m2 = warpgroup_mma(hsm_d, ktile, zero_f, use_acc=False, is_async=True)
    d1, d2, m2 = warpgroup_mma_wait(0, deps=[d1, d2, m2])
    d2, m2 = d2 * ht, m2 * ht

    mbarrier.invalidate(bar.index(0))
    mbarrier.invalidate(bar.index(1))

    fd = d1 * 0.125
    md = m2 * logit_scale
    zd = _axis_moment(a_m, b_m, fd, d2 * (0.5 / 64.0), md, gl.sum(clean * fd, 1), 0.5 * gl.sum(clean * md, 1))
    out_l: gl.constexpr = gl.BlockedLayout([1, 1], [4, 8], [4, 1], [1, 0])
    ratio = gl.convert_layout(zn * _rcp(1.0 + zd) * inv_step, out_l)
    lanes = gl.arange(0, BM, gl.SliceLayout(1, out_l))
    if PPS_128:
        pos = gl.load(IdPos + id_base + lanes)
    else:
        pos = p0 + lanes
    d = gl.arange(0, 64, gl.SliceLayout(0, out_l))
    cs, sn = _rotary_coefficients(pos[:, None] * 32, Cos, Sin, d)
    credit = _raw_response(ratio, cs, sn)
    layer = gl.load(OutMap + dst_row // H)
    start_out = layer.to(gl.int64) * OUT_LAYER + gp * 64
    if PPS_128:
        inv_prob = gl.load(IdHT + id_base + lanes)[:, None]
        gl.thread_barrier()
        qsm.store((credit.to(gl.bfloat16).to(gl.float32) * inv_prob).to(gl.bfloat16))
        gl.thread_barrier()
        gl.store(Out + start_out + sel_g[:, None].to(gl.int64) * OUT_TOKEN + gc[None, :], qsm.load(g_lay))
        drop_g = gl.load(DropPos + id_base + gl.arange(0, BM, gl.SliceLayout(1, g_lay)))
        gl.store(Out + start_out + drop_g[:, None].to(gl.int64) * OUT_TOKEN + gc[None, :], gl.zeros([BM, 64], gl.bfloat16, g_lay))
    else:
        gl.thread_barrier()
        qsm.store(credit.to(gl.bfloat16))
        gl.thread_barrier()
        gl.store(Out + start_out + sel_g[:, None].to(gl.int64) * OUT_TOKEN + gc[None, :], qsm.load(g_lay))





@triton.jit
def _transpose_writers_1pass_k(W, W_STRIDE: tl.constexpr, ScalesCh, OutF8, BN: tl.constexpr, SLOT_OFF: tl.constexpr = 0, SKIP_B6: tl.constexpr = False):
    ch_blk = tl.program_id(0)
    idx = tl.program_id(1) + SLOT_OFF
    layer = tl.where(idx == 0, 0, tl.where(SKIP_B6 and (idx == 3), 6, idx + 2)).to(tl.int64)
    rn = ch_blk * BN + tl.arange(0, BN)
    rk = tl.arange(0, 512)
    tile = tl.load(W + layer * W_STRIDE + rk[:, None].to(tl.int64) * 512 + rn[None, :]).to(tl.float32)
    t = tl.trans(tile)
    am = tl.maximum(tl.max(tl.abs(t), 1), 1.0e-12)
    tl.store(ScalesCh + layer * 512 + rn, am * (1.0 / 448.0))
    q = tl.minimum(tl.maximum(t * (448.0 / am)[:, None], -448.0), 448.0).to(tl.float8e4nv)
    tl.store(OutF8 + layer * (512 * 512) + rn[:, None].to(tl.int64) * 512 + rk[None, :], q)


def prepare_writers_fp8(writers: torch.Tensor, live3: int = 128, min_live_blk: int = 0, skip_b6: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    dev = writers.device
    sw_ch = torch.empty((7, 512), device=dev, dtype=torch.float32)
    wt_f8 = torch.empty((7, 512, 512), device=dev, dtype=torch.float8_e4m3fn)
    assert live3 == 0
    slot_off = 3 if min_live_blk >= 6 else (2 if min_live_blk >= 5 else (1 if min_live_blk >= 4 else 0))
    n_layers = (4 - slot_off) if (skip_b6 and slot_off <= 3) else (5 - slot_off)
    _transpose_writers_1pass_k[(512 // 16, n_layers)](writers, writers.stride(0), sw_ch, wt_f8, 16, SLOT_OFF=slot_off, SKIP_B6=skip_b6, num_warps=8)
    return wt_f8, sw_ch


@gluon.jit
def _window_hubs_fp8_kernel(
    a_desc, wt_desc, SA_ROW, SW_CH, AttnOuts, Hub, Center, Layers: gl.constexpr,
    ROWS: gl.constexpr, T: gl.constexpr,
    BM: gl.constexpr, BN: gl.constexpr, BK: gl.constexpr,
    STAGES: gl.constexpr, num_warps: gl.constexpr, PACKED: gl.constexpr = False,
    SKIP_L1_CENTER: gl.constexpr = False,
    HubSq=None, EMIT_NORM_SQ: gl.constexpr = False,
    B6_KEEP: gl.constexpr = 8,
):
    """Overlapped STAGES=3 (or STAGES=2 for M<=4096) Hopper FP8 TMA WGMMA for window hubs & centers."""
    pm = gl.program_id(0)
    if PACKED:
        group = gl.program_id(1)
        pn = gl.maximum(0, group - 1)
        g = (group != 0).to(gl.int32)
    else:
        pn = gl.program_id(1)
        g = gl.program_id(2)
    layer = gl.full((), Layers[0], gl.int32)
    for j in gl.static_range(1, len(Layers)):
        layer = gl.where(g == j, Layers[j], layer)
    if (B6_KEEP < 8) and (layer == 6) and (pn * 2 >= B6_KEEP):
        return
    m0 = pm * BM
    n0 = pn * BN
    op_idx = gl.maximum(layer - 4, 0)
    a_row0 = op_idx * (ROWS * T) + m0
    w_row0 = (layer - 1) * 512 + n0

    asm = gl.allocate_shared_memory(gl.float8e4nv, [STAGES, BM, BK], a_desc.layout)
    wsm = gl.allocate_shared_memory(gl.float8e4nv, [STAGES, BN, BK], wt_desc.layout)
    bar = gl.allocate_shared_memory(gl.int64, [STAGES, 1], mbarrier.MBarrierLayout())
    NBYTES: gl.constexpr = BM * BK + BN * BK
    for s in gl.static_range(STAGES):
        mbarrier.init(bar.index(s), count=1)
        mbarrier.expect(bar.index(s), NBYTES)
        tma.async_copy_global_to_shared(a_desc, [a_row0, s * BK], bar.index(s), asm.index(s))
        tma.async_copy_global_to_shared(wt_desc, [w_row0, s * BK], bar.index(s), wsm.index(s))

    mma_l: gl.constexpr = gl.NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=[num_warps, 1], instr_shape=[16, BN, 32])
    acc = gl.zeros([BM, BN], gl.float32, mma_l)
    mbarrier.wait(bar.index(0), 0)
    acc = warpgroup_mma(asm.index(0), wsm.index(0).permute((1, 0)), acc, use_acc=False, is_async=True)
    mbarrier.wait(bar.index(1), 0)
    acc = warpgroup_mma(asm.index(1), wsm.index(1).permute((1, 0)), acc, is_async=True)
    if STAGES == 3:
        # K=0,1,2 prefetched; wait K=0 done, prefetch K=3 into stage 0 overlapping K=2!
        acc = warpgroup_mma_wait(1, deps=[acc])
        gl.thread_barrier()
        mbarrier.expect(bar.index(0), NBYTES)
        tma.async_copy_global_to_shared(a_desc, [a_row0, 3 * BK], bar.index(0), asm.index(0))
        tma.async_copy_global_to_shared(wt_desc, [w_row0, 3 * BK], bar.index(0), wsm.index(0))
        mbarrier.wait(bar.index(2), 0)
        acc = warpgroup_mma(asm.index(2), wsm.index(2).permute((1, 0)), acc, is_async=True)
        mbarrier.wait(bar.index(0), 1)
        acc = warpgroup_mma(asm.index(0), wsm.index(0).permute((1, 0)), acc, is_async=True)
    else:
        for s in gl.static_range(2):
            acc = warpgroup_mma_wait(1, deps=[acc])
            gl.thread_barrier()
            mbarrier.expect(bar.index(s), NBYTES)
            tma.async_copy_global_to_shared(a_desc, [a_row0, (2 + s) * BK], bar.index(s), asm.index(s))
            tma.async_copy_global_to_shared(wt_desc, [w_row0, (2 + s) * BK], bar.index(s), wsm.index(s))
            mbarrier.wait(bar.index(s), 1)
            acc = warpgroup_mma(asm.index(s), wsm.index(s).permute((1, 0)), acc, is_async=True)

    ep_l: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [num_warps, 1], [1, 0])
    rm = m0 + gl.arange(0, BM, gl.SliceLayout(1, ep_l))
    rn = n0 + gl.arange(0, BN, gl.SliceLayout(0, ep_l))
    row_off = layer.to(gl.int64) * (ROWS * T) + rm.to(gl.int64)
    sa = gl.load(SA_ROW + row_off, eviction_policy='evict_first')
    sw = gl.load(SW_CH + (layer - 1).to(gl.int64) * 512 + rn)
    need_c = (layer != 1) if SKIP_L1_CENTER else True
    y = gl.load(AttnOuts + row_off[:, None] * 512 + rn[None, :], mask=need_c, other=0.0, eviction_policy='evict_first').to(gl.float32) if SKIP_L1_CENTER else gl.load(AttnOuts + row_off[:, None] * 512 + rn[None, :], eviction_policy='evict_first').to(gl.float32)

    acc = warpgroup_mma_wait(0, deps=[acc])
    for s in gl.static_range(STAGES):
        mbarrier.invalidate(bar.index(s))

    ep_sm_l: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BM, BN], gl.bfloat16)
    gl.thread_barrier()
    ep_sm = wsm._reinterpret(gl.bfloat16, [1, BM, BN], ep_sm_l).index(0)
    ep_sm.store(acc.to(gl.bfloat16))
    gl.thread_barrier()
    read = ep_sm.load(ep_l).to(gl.float32)
    hub_bf = (read * (sa[:, None] * sw[None, :])).to(gl.bfloat16)
    h_a, h_b = gl.split(gl.permute(gl.reshape(hub_bf, [BM, 2, 64]), (0, 2, 1)))
    row_l: gl.constexpr = gl.SliceLayout(1, ep_l)
    h_a_c = gl.convert_layout(h_a, ep_l)
    h_b_c = gl.convert_layout(h_b, ep_l)
    d = gl.arange(0, 64, gl.SliceLayout(0, ep_l))
    row_d = g.to(gl.int64) * ROWS + rm // T
    tok_d = rm % T
    h0 = pn * 2
    gl.store(Hub + ((row_d[:, None] * 8 + h0) * T + tok_d[:, None]) * 64 + d[None, :], h_a_c)
    gl.store(Hub + ((row_d[:, None] * 8 + h0 + 1) * T + tok_d[:, None]) * 64 + d[None, :], h_b_c)
    if (not SKIP_L1_CENTER) or (layer != 1):
        hf = hub_bf.to(gl.float32)
        prod = hf * y
        p_a, p_b = gl.split(gl.permute(gl.reshape(prod, [BM, 2, 64]), (0, 2, 1)))
        c_a = gl.convert_layout(gl.sum(p_a, 1), row_l)
        c_b = gl.convert_layout(gl.sum(p_b, 1), row_l)
        gl.store(Center + (row_d * 8 + h0) * T + tok_d, c_a)
        gl.store(Center + (row_d * 8 + h0 + 1) * T + tok_d, c_b)
        if EMIT_NORM_SQ:
            sq = hf * hf
            sq_a, sq_b = gl.split(gl.permute(gl.reshape(sq, [BM, 2, 64]), (0, 2, 1)))
            gl.store(HubSq + (row_d * 8 + h0) * T + tok_d, gl.convert_layout(gl.sum(sq_a, 1), row_l))
            gl.store(HubSq + (row_d * 8 + h0 + 1) * T + tok_d, gl.convert_layout(gl.sum(sq_b, 1), row_l))


def window_hubs(operands_e4, op_scales, writers_fp8, writer_scales, layers, attn_outs_stack, rows, t, buffers=None, packed=False, emit_norm_sq=False, b6_keep: int = 8, keep: int = 8):
    assert (operands_e4.is_contiguous() and op_scales.is_contiguous()
            and writers_fp8.is_contiguous() and writer_scales.is_contiguous()
            and attn_outs_stack.is_contiguous())
    m = rows * t
    if m >= 8192 and (not packed):
        bm, bn, bk, st, nw = 128, 128, 128, 3, 8
    else:
        bm, bn, bk, st, nw = 128, 128, 128, 2, 8
    ad = TensorDescriptor.from_tensor(operands_e4.view(-1, 512), [bm, bk],
                                      gl.NVMMASharedLayout.get_default_for([bm, bk], gl.float8e4nv))
    wd = TensorDescriptor.from_tensor(writers_fp8.view(-1, 512), [bn, bk],
                                      gl.NVMMASharedLayout.get_default_for([bn, bk], gl.float8e4nv))
    if buffers is None:
        hub = torch.empty((len(layers) * rows * 8, t, 64), dtype=torch.bfloat16, device=writers_fp8.device)
        center = torch.empty((len(layers) * rows * 8, t), dtype=torch.float32, device=writers_fp8.device)
    else:
        hub, center = buffers
    if packed:
        assert tuple(layers) == (3, 7) and buffers is not None
    grid = (m // bm, 5, 1) if packed else (m // bm, keep // 2, len(layers))
    hub_sq = (torch.zeros_like(center) if keep < 8 else torch.empty_like(center)) if emit_norm_sq else None
    _window_hubs_fp8_kernel[grid](
        ad, wd, op_scales, writer_scales, attn_outs_stack, hub, center, tuple(layers),
        rows, t, bm, bn, bk, st, num_warps=nw, maxnreg=128, PACKED=packed, SKIP_L1_CENTER=(1 in layers),
        HubSq=hub_sq, EMIT_NORM_SQ=emit_norm_sq, B6_KEEP=b6_keep, enable_fp_fusion=True)
    if emit_norm_sq:
        return hub, center, hub_sq
    return hub, center
