"""Finite attention moments for one-sided probes of reconstructed rotary coordinates. Identity queries
draw one position in each pair at weight 2. Cut queries use selected positions with inverse-probability weights.
Identity keys, raw values and gated value-table credits cover every position."""
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import (
    async_copy as cp, fence_async_shared, mbarrier, warpgroup_mma, warpgroup_mma_wait)
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor
from fixed_attention import _load_pair
from receiver_tiles import _axis_moment, _key_gluon_kernel, _raw_response, _rotary_coefficients
from visit_chain import _bf16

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
def _query_positions(Positions, step, row_hash, first, lanes, dense: gl.constexpr):
    if dense:
        return first + lanes
    elif Positions is None:
        return _pick_pos(step, row_hash, first, lanes)
    else:
        return gl.load(Positions + first + lanes)


@gluon.jit
def _thinner(seed, row, pos, STRIDE: gl.constexpr, STREAM: gl.constexpr):
    z = ((pos // STRIDE).to(gl.uint32) * 0x45D9F3B + row.to(gl.uint32) * 0x1E35A7BD + seed.to(gl.uint32) * 0x2C1B3C6D + STREAM).to(gl.uint32)
    z = (z ^ (z >> 16)) * 0x2C1B3C6D
    z = (z ^ (z >> 12)) * 0x297A2D39
    r = ((z ^ (z >> 16)) & (STRIDE - 1)).to(gl.int32)
    return gl.where(pos % STRIDE == r, STRIDE, 0)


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
                       WINDOW: gl.constexpr = 0, SKIP_ROWS: gl.constexpr = 0, DENSE: gl.constexpr = False, Kpack=None, Vpack=None, PKidx=None, PKinv=None, ID_START: gl.constexpr = 0):
    """Scan the keys of a sampled 64-query tile. Identity hashes each adjacent pair and doubles its kept response.
    The Cut reads its tile plan and inverse probabilities and limits receiver lags to its attention window."""
    if Positions is None and not DENSE:
        row = gl.program_id(0) + ID_START
        tile = T // 2 // BM - 1 - gl.program_id(1)
        p0 = tile * BM
        s_min, s_max = p0 * 2, p0 * 2 + 2 * BM - 1
        block = row // (B * H)
        seq_idx, head = (row % (B * H)) // H, row % H
        row_hash = ((block * H + head) * B + seq_idx).to(gl.int32)
        step_i = gl.load(Step).to(gl.int32)
        hub_base, hub_col = (block * B + seq_idx) * T, head * 64
        start = 0
    elif DENSE:
        row = gl.program_id(0)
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
        far_end = gl.maximum(start,last-2)
        npack = (far_end-start+3)//4
        count = npack+last-far_end
        fbase = (base+start*BS)//4
        nbase = base+far_end*BS
    else:
        count=last-start
    for i in gl.static_range(STAGES):
        if DENSE:
            _pre_pack(i,i,npack,fbase,nbase,count,k_desc,v_desc,Kpack,Vpack,bar,ksm,vsm,BS)
        else:
            _load_pair(k_desc, v_desc, bar, ksm, vsm, i, base + (start + i) * BS, start + i < last, BS)

    g_lay: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [8, 1], [1, 0])
    gc = gl.arange(0, 64, gl.SliceLayout(0, g_lay))
    sel_g = _query_positions(Positions, step_i, row_hash, p0, gl.arange(0, BM, gl.SliceLayout(1, g_lay)), DENSE)
    cp.async_copy_global_to_shared(qsm, Q + (base + sel_g[:, None]).to(gl.int64) * 64 + gc[None, :])
    cp.async_copy_global_to_shared(hsm, Hub + (hub_base + sel_g[:, None]).to(gl.int64) * hub_width + hub_col + gc[None, :])
    cp.commit_group()

    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 2], instr_shape=[16, BS // 2, 16])
    mma_f: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 2], instr_shape=[16, 32, 16])

    offs_s = _query_positions(Positions, step_i, row_hash, p0, gl.arange(0, BM, gl.SliceLayout(1, mma_s)), DENSE)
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
    SFU_SPLIT: gl.constexpr = (BS == 128) or (WINDOW <= 512)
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
    for ztile in range(count - 1):
        it = start + ztile
        slot = n % STAGES
        nslot = (n + 1) % STAGES
        ktile = ksm.index(slot)
        logits = logits * (0.125 * LOG2E)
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

    pos_m = _query_positions(Positions, step_i, row_hash, p0, gl.arange(0, BM, gl.SliceLayout(1, mma_f)), DENSE)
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
    pos = _query_positions(Positions, step_i, row_hash, p0, lanes, DENSE)
    d = gl.arange(0, 64, gl.SliceLayout(0, out_l))
    cs, sn = _rotary_coefficients(pos[:, None] * 32, Cos, Sin, d)
    credit = _raw_response(ratio, cs, sn)
    if Positions is None and not DENSE:
        gl.thread_barrier()
        qsm.store((2.0 * credit).to(gl.bfloat16))
        gl.thread_barrier()
        c_vec = qsm.load(g_lay)
        gl.store(Out + (hub_base + sel_g[:, None]).to(gl.int64) * 512 + hub_col + gc[None, :], c_vec)
        gl.store(Out + (hub_base + (sel_g ^ 1)[:, None]).to(gl.int64) * 512 + hub_col + gc[None, :],
                 gl.zeros([BM, 64], gl.bfloat16, g_lay))
    else:
        layer = gl.load(OutMap + row // H)
        start_out = layer.to(gl.int64) * OUT_LAYER + (row % H) * 64
        inv_prob = 1.0 if DENSE else gl.load(Weights + p0 + lanes)[:, None]
        gl.thread_barrier()
        qsm.store((credit.to(gl.bfloat16).to(gl.float32) * inv_prob).to(gl.bfloat16))
        gl.thread_barrier()
        gl.store(Out + start_out + sel_g[:, None].to(gl.int64) * OUT_TOKEN + gc[None, :], qsm.load(g_lay))


def _moment_query_scores(q_all, k_all, v_all, hub_tok, query_inv_scale,
                           cos, sin, lse_all, hub_out, out, step_t, skip0=False):
    """The Identity phase's query credits, into out (blocks, tokens, heads, 64); step_t: the update's index."""
    layers, b, h, t, _ = q_all.shape
    rows = layers * b * h
    bm, bs, stages = 64, 128, 2
    k_lay = gl.NVMMASharedLayout.get_default_for([bs, 64], gl.bfloat16)
    kd = TensorDescriptor.from_tensor(k_all.view(rows * t, 64), [bs, 64], k_lay)
    vd = TensorDescriptor.from_tensor(v_all.view(rows * t, 64), [bs, 64], k_lay)
    _moment_queries_kernel[(rows - int(skip0) * b * h, t // 2 // bm)](
        q_all, hub_tok, kd, vd, query_inv_scale,
        cos, sin, lse_all, hub_out, out, step_t,
        B=b, H=h, T=t, BM=bm, BS=bs, STAGES=stages, ID_START=int(skip0) * b * h, num_warps=8, enable_fp_fusion=True)


def moment_key_scores(q_all, k_all, v_all, hub_tok, key_inv_scale,
                         cos, sin, lse_all, hub_out, out, values, short_window, lexical, step_t=None, skip0=False):
    """The Identity phase's key credits (out) and value sums (values), both (blocks, tokens, heads, 64)."""
    layers, b, h, t, _ = q_all.shape
    rows = layers * b * h
    bt, bs, stages = 64, 64, 4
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
    _key_gluon_kernel[(rows - int(skip0) * b * h, t // bt)](
        kd, vd, qd, hd, ld, cd, key_inv_scale, cos, sin, out, None, t * 512, 512, values,
        t * 512, 512, b, lexical_out, None, h, T=t, Window=short_window, Sigma=0.003,
        BT=bt, BS=bs, STAGES=stages, OUT_H=h, num_warps=4, enable_fp_fusion=True, Gates=gates, Destinations=destinations, StepT=step_t, ID_START=int(skip0) * b * h)


from triton.experimental.gluon.language.nvidia.hopper import tma

@gluon.jit
def _load_two(keys, values, barrier, ksm, vsm, vsm_b, slot, row, delta, active, BS: gl.constexpr):
    mbarrier.expect(barrier.index(slot), 3 * BS * 64 * 2, pred=active)
    tma.async_copy_global_to_shared(keys, [row, 0], barrier.index(slot), ksm.index(slot), pred=active)
    tma.async_copy_global_to_shared(values, [row, 0], barrier.index(slot), vsm.index(slot), pred=active)
    tma.async_copy_global_to_shared(values, [row+delta, 0], barrier.index(slot), vsm_b.index(slot), pred=active)

@gluon.jit
def _pre_two(n, slot, n_p, fbase, nbase, count, kd, vd, kp, vp, bar, ksm, vsm, vsm_b, T:gl.constexpr, BS:gl.constexpr):
    if n < n_p:
        _load_two(kp, vp, bar, ksm, vsm, vsm_b, slot, fbase+n*BS, T//4, True, BS)
    else:
        _load_two(kd, vd, bar, ksm, vsm, vsm_b, slot, nbase+(n-n_p)*BS, T, n<count, BS)


@gluon.jit
def _pair_dense_queries(Q, Hub, k_desc, v_desc, InvScale, Cos, Sin, Lse, HubOut, Out, Step,
                       B: gl.constexpr, H: gl.constexpr, T: gl.constexpr,
                       BM: gl.constexpr, BS: gl.constexpr, STAGES: gl.constexpr,
                       Positions=None, Owners=None, Weights=None, OutMap=None, OUT_LAYER=None, OUT_TOKEN=None,
                       WINDOW: gl.constexpr = 0, SKIP_ROWS: gl.constexpr = 0, DENSE: gl.constexpr = False, Kpack=None, Vpack=None, PKidx=None, PKinv=None, GROUPS: gl.constexpr = 4, COMPACT: gl.constexpr = False):
    """Scan the keys of a sampled 64-query tile. Identity hashes each adjacent pair and doubles its kept response.
    The Cut reads its tile plan and inverse probabilities and limits receiver lags to its attention window."""
    row = 2 * gl.program_id(0)
    tile = T // BM - 1 - gl.program_id(1)
    if COMPACT:
        item=gl.program_id(0)//GROUPS
        gp=gl.program_id(0)%GROUPS
        dst_row=item*H+gp*(4 if GROUPS==2 else 2)
    else:
        dst_row=row
    if GROUPS<4:
        # Each receiving context/tile/quartet has an independent source-pair choice. Physical pairs within same quartet use same key sample and clean denominator.
        seed=gl.load(Step+gl.load(OutMap+dst_row//H)).to(gl.uint32)
        z=(dst_row//4).to(gl.uint32)*0x1e35a7bd+tile.to(gl.uint32)*0x4bbf3d15+seed*0x2c1b3c6d+0x1b27
        z=(z^(z>>16))*0x2c1b3c6d;z=(z^(z>>12))*0x297a2d39;offset=2*((z^(z>>16))&1).to(gl.int32)
        row=gl.where((GROUPS==2) | ((dst_row%H)>=4),dst_row//4*4+offset,dst_row)
    p0 = tile * BM
    s_min, s_max = p0, p0 + BM - 1
    row_hash, step_i = 0, 0
    hub_base, hub_col = row * T, 0
    start = gl.maximum(s_min - WINDOW, 0) // BS
    base = row * T
    hub_width: gl.constexpr = 512 if (Positions is None and not DENSE) else 64

    q_smem_lay: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BM, 64], gl.bfloat16)
    qsm = gl.allocate_shared_memory(gl.bfloat16, [BM, 64], q_smem_lay)
    hsm = gl.allocate_shared_memory(gl.bfloat16, [BM, 64], q_smem_lay)
    hsm_b = gl.allocate_shared_memory(gl.bfloat16, [BM, 64], q_smem_lay)
    ksm = gl.allocate_shared_memory(gl.bfloat16, [STAGES, BS, 64], k_desc.layout)
    vsm = gl.allocate_shared_memory(gl.bfloat16, [STAGES, BS, 64], k_desc.layout)
    vsm_b = gl.allocate_shared_memory(gl.bfloat16, [STAGES, BS, 64], k_desc.layout)
    k2sm = gl.allocate_shared_memory(gl.bfloat16, [BS, 64], k_desc.layout)
    asm = gl.allocate_shared_memory(gl.bfloat16, [4, BM, BS], gl.NVMMASharedLayout.get_default_for([BM, BS], gl.bfloat16))

    bar = gl.allocate_shared_memory(gl.int64, [STAGES, 1], mbarrier.MBarrierLayout())
    for i in gl.static_range(STAGES):
        mbarrier.init(bar.index(i), count=1)

    last = s_max // BS + 1
    if DENSE:
        far_end = gl.maximum(start,last-2)
        npack = (far_end-start+3)//4
        count = npack+last-far_end
        fbase = (base+start*BS)//4
        nbase = base+far_end*BS
    else:
        count=last-start
    for i in gl.static_range(STAGES):
        if DENSE:
            _pre_two(i,i,npack,fbase,nbase,count,k_desc,v_desc,Kpack,Vpack,bar,ksm,vsm,vsm_b,T,BS)
        else:
            _load_pair(k_desc, v_desc, bar, ksm, vsm, i, base + (start + i) * BS, start + i < last, BS)

    g_lay: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [8, 1], [1, 0])
    gc = gl.arange(0, 64, gl.SliceLayout(0, g_lay))
    sel_g = _query_positions(Positions, step_i, row_hash, p0, gl.arange(0, BM, gl.SliceLayout(1, g_lay)), DENSE)
    cp.async_copy_global_to_shared(qsm, Q + (base + sel_g[:, None]).to(gl.int64) * 64 + gc[None, :])
    cp.async_copy_global_to_shared(hsm, Hub + (hub_base + sel_g[:, None]).to(gl.int64) * hub_width + hub_col + gc[None, :])
    cp.async_copy_global_to_shared(hsm_b, Hub + (hub_base + T + sel_g[:, None]).to(gl.int64) * hub_width + hub_col + gc[None, :])
    cp.commit_group()

    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 2], instr_shape=[16, BS // 2, 16])
    mma_f: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 2], instr_shape=[16, 32, 16])

    offs_s = _query_positions(Positions, step_i, row_hash, p0, gl.arange(0, BM, gl.SliceLayout(1, mma_s)), DENSE)
    k_cols = gl.arange(0, BS, gl.SliceLayout(0, mma_s))
    lse = gl.load(Lse + base + offs_s) * LOG2E
    hub_out = gl.load(HubOut + base + offs_s) + gl.load(HubOut + base + T + offs_s)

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
    # Prologue tile 0 (zero-drain WGMMA pipeline!)
    mbarrier.wait(bar.index(0), 0)
    kt0 = ksm.index(0)
    l0 = warpgroup_mma(qsm, kt0.permute((1, 0)), zero_s, use_acc=False, is_async=True)
    s0 = warpgroup_mma(hsm, vsm.index(0).permute((1, 0)), zero_s, use_acc=False, is_async=True)
    s0 = warpgroup_mma(hsm_b, vsm_b.index(0).permute((1, 0)), s0, use_acc=True, is_async=True)
    kl0 = kt0.load(g_lay).to(gl.float32)
    k2sm.store(_bf16(kl0 * kl0))
    logits, score = warpgroup_mma_wait(0, deps=[l0, s0])

    n = 0
    for ztile in range(count - 1):
        it = start + ztile
        slot = n % STAGES
        nslot = (n + 1) % STAGES
        ktile = ksm.index(slot)
        logits = logits * (0.125 * LOG2E)
        c = 0.5 * (score - hub_out[:, None])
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
        asm.index(1).store(_bf16(a))
        asm.index(3).store(_bf16(a * logits))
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
        sn_a = warpgroup_mma(hsm_b, vsm_b.index(nslot).permute((1, 0)), sn_a, use_acc=True, is_async=True)
        n1, n2, d1, d2, l2, m2 = warpgroup_mma_wait(2, deps=[n1_a, n2_a, d1_a, d2_a, l2_a, m2_a])
        gl.thread_barrier()
        if DENSE:
            _pre_two(ztile + STAGES, slot, npack, fbase, nbase, count, k_desc, v_desc, Kpack, Vpack, bar, ksm, vsm, vsm_b, T, BS)
        else:
            nxt = it + STAGES
            _load_pair(k_desc, v_desc, bar, ksm, vsm, slot, base + nxt * BS, nxt < last, BS)
        klin_n = nkt.load(g_lay).to(gl.float32)
        k2sm.store(_bf16(klin_n * klin_n))
        logits, score = warpgroup_mma_wait(0, deps=[ln_a, sn_a])
        n += 1

    # Epilogue tail tile (ztile = count - 1)
    ztile = count - 1
    it = start + ztile
    slot = n % STAGES
    ktile = ksm.index(slot)
    logits = logits * (0.125 * LOG2E)
    c = 0.5 * (score - hub_out[:, None])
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

    pos_m = _query_positions(Positions, step_i, row_hash, p0, gl.arange(0, BM, gl.SliceLayout(1, mma_f)), DENSE)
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
    pos = _query_positions(Positions, step_i, row_hash, p0, lanes, DENSE)
    d = gl.arange(0, 64, gl.SliceLayout(0, out_l))
    cs, sn = _rotary_coefficients(pos[:, None] * 32, Cos, Sin, d)
    credit = _raw_response(ratio, cs, sn)
    if Positions is None and not DENSE:
        gl.thread_barrier()
        qsm.store((2.0 * credit).to(gl.bfloat16))
        gl.thread_barrier()
        c_vec = qsm.load(g_lay)
        gl.store(Out + (hub_base + sel_g[:, None]).to(gl.int64) * 512 + hub_col + gc[None, :], c_vec)
        gl.store(Out + (hub_base + (sel_g ^ 1)[:, None]).to(gl.int64) * 512 + hub_col + gc[None, :],
                 gl.zeros([BM, 64], gl.bfloat16, g_lay))
    else:
        layer = gl.load(OutMap + row // H)
        start_out = layer.to(gl.int64) * OUT_LAYER + (dst_row % H) * 64
        inv_prob = 1.0 if DENSE else gl.load(Weights + p0 + lanes)[:, None]
        gl.thread_barrier()
        qsm.store((credit.to(gl.bfloat16).to(gl.float32) * inv_prob).to(gl.bfloat16))
        gl.thread_barrier()
        gl.store(Out + start_out + sel_g[:, None].to(gl.int64) * OUT_TOKEN + gc[None, :], qsm.load(g_lay))
        gl.store(Out + start_out + 64 + sel_g[:, None].to(gl.int64) * OUT_TOKEN + gc[None, :], qsm.load(g_lay))
        if COMPACT:
            if (GROUPS==2) | ((dst_row%H)>=4):
                gl.store(Out + start_out + 128 + sel_g[:, None].to(gl.int64) * OUT_TOKEN + gc[None, :], qsm.load(g_lay))
                gl.store(Out + start_out + 192 + sel_g[:, None].to(gl.int64) * OUT_TOKEN + gc[None, :], qsm.load(g_lay))


