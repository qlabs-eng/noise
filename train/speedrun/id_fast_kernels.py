import math
import torch
import triton
import triton.language as tl
import cut_update_graph

_L2B1, _L2B2 = math.log2(0.7), math.log2(0.98)


@triton.jit
def _id_reduce_lm_shard_k(
    EW_MC, OutBF,
    RANK: tl.constexpr, C_CTA: tl.constexpr,
):
    """Low-CTA persistent multimem.ld_reduce of rank's 512x512 lm_g_t shard -> bf16."""
    pid = tl.program_id(0).to(tl.int64)
    v8 = tl.arange(0, 64).to(tl.int64)
    EW_LM_V4: tl.constexpr = 262144  # 4096*512 / 8
    SHARD_V4: tl.constexpr = 32768   # 512*512 / 8
    base_v4 = EW_LM_V4 + RANK * SHARD_V4
    out_u64 = OutBF.to(tl.uint64)
    ew_u64 = EW_MC.to(tl.uint64)
    for bid in range(pid, 128, C_CTA):
        rows = bid * 4 + tl.arange(0, 4).to(tl.int64)
        src = ew_u64 + ((base_v4 + rows[:, None] * 64 + v8[None, :]).to(tl.uint64)) * 16
        dst = out_u64 + ((rows[:, None] * 64 + v8[None, :]).to(tl.uint64)) * 16
        tl.inline_asm_elementwise(
            "{.reg .b32 r0,r1,r2,r3; multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {r0,r1,r2,r3},[$1]; st.global.v4.b32 [$2],{r0,r1,r2,r3}; mov.u32 $0,0;}",
            "=r,l,l",
            [src, dst],
            dtype=tl.uint32,
            is_pure=False,
            pack=1,
        )


@triton.jit
def _id_relative_axis_probe(w, c):
    # Evaluate all 512 finite, two-sided probes of c·RMSNorm(w).
    # Axis scale is chosen for the same perturbation norm as a Walsh move.
    sigma: tl.constexpr = 0.014 * 22.627416997969522
    w2 = tl.sum(w * w, 1)[:, None]
    dot = tl.sum(w * c, 1)[:, None]
    step = sigma * tl.sqrt(w2 * (1.0 / 512.0))
    plus = (dot + step * c) * tl.rsqrt((w2 + step * (step + 2.0 * w)) * (1.0 / 512.0) + 1.0e-6)
    minus = (dot - step * c) * tl.rsqrt((w2 + step * (step - 2.0 * w)) * (1.0 / 512.0) + 1.0e-6)
    return (plus - minus) * (0.5 / sigma)


@triton.jit
def _id_adam_wte_shard_mm_k(
    WteShard, EW_MC, WTE_MC, Projected, M0, V0, St,
    RANK: tl.constexpr, C_CTA: tl.constexpr,
    MIX: tl.constexpr, HAS_PROJ: tl.constexpr,
    INV_N: tl.constexpr, LRS: tl.constexpr, SH: tl.constexpr, WIDE: tl.constexpr,
    L2B1: tl.constexpr, L2B2: tl.constexpr,
):
    """Low-CTA persistent fused multimem.ld_reduce(wte_g) -> WTE Adam -> gate_energy -> multimem.st(wte_mc)."""
    pid = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, 512).to(tl.int64)
    v8 = tl.arange(0, 64).to(tl.int64)
    st = tl.load(St).to(tl.float32)
    eff = st + 0.5 if WIDE else st
    t = st + 1.0
    c1 = 1.0 - tl.exp2(t * L2B1)
    isc2 = tl.rsqrt(1.0 - tl.exp2(t * L2B2))
    sz = (1.8 * (0.85 + 0.15 * tl.minimum((255.0 - eff) * (1.0 / 90.0), 1.0)) * LRS) / c1
    SHARD_V4: tl.constexpr = 32768
    ew_u64 = EW_MC.to(tl.uint64)
    wte_u64 = WTE_MC.to(tl.uint64)
    for bid in range(pid, 128, C_CTA):
        rows = bid * 4 + tl.arange(0, 4).to(tl.int64)
        off = rows[:, None] * 512 + col[None, :]
        g_addr = ew_u64 + ((RANK * SHARD_V4 + rows[:, None] * 64 + v8[None, :]).to(tl.uint64)) * 16
        r0, r1, r2, r3 = tl.inline_asm_elementwise(
            "{multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {$0,$1,$2,$3}, [$4];}",
            "=r,=r,=r,=r,l",
            [g_addr],
            dtype=(tl.uint32, tl.uint32, tl.uint32, tl.uint32),
            is_pure=False,
            pack=1,
        )
        g0 = tl.reshape(
            cut_update_graph._unpack_v4_bf16_to_f32_1d(
                tl.reshape(r0, (256,)), tl.reshape(r1, (256,)),
                tl.reshape(r2, (256,)), tl.reshape(r3, (256,)), 2048
            ),
            (4, 512),
        )
        w = tl.load(WteShard + off).to(tl.float32)
        if HAS_PROJ and SH:
            # SH is only compiled for non-replay graphs; g0 is direct readout credit.
            relative = _id_relative_axis_probe(w, g0)
        else:
            relative = g0
        if HAS_PROJ:
            v0 = tl.load(Projected + off, eviction_policy="evict_first").to(tl.float32)
            a = tl.reshape(relative, (32, 64))
            b = tl.reshape(v0, (32, 64))
            an = tl.sum(a * a, axis=1)[:, None]
            bn = tl.sum(b * b, axis=1)[:, None]
            z = a + MIX * b * tl.sqrt(an / tl.maximum(bn, 1e-36))
            g = (tl.reshape(z, (4, 512)).to(tl.bfloat16).to(tl.float32) * INV_N).to(tl.bfloat16).to(tl.float32)
        else:
            g = (g0 * INV_N).to(tl.bfloat16).to(tl.float32)
        mn = 0.7 * tl.load(M0 + off) + 0.3 * g
        vn = 0.98 * tl.load(V0 + off) + 0.02 * (g * g)
        p = (w - sz * mn / (tl.sqrt(vn) * isc2 + 1e-8)).to(tl.bfloat16).to(tl.float32)
        if SH:
            if st < 195.0:
                sec = col[None, :] < 32
                p2 = p * p
                ins = tl.sum(tl.where(sec, p2, 0.0), 1)
                out = tl.sum(tl.where(sec, 0.0, p2), 1)
                tot = ins + out
                p = p * tl.where(sec, tl.sqrt(0.00390625 * tot / ins)[:, None], tl.sqrt(0.99609375 * tot / out)[:, None])
        tl.store(M0 + off, mn)
        tl.store(V0 + off, vn)
        w0, w1, w2, w3 = cut_update_graph._pack_f32_1d_to_v4_bf16(tl.reshape(p, (2048,)), 256)
        dst_addr = wte_u64 + ((RANK * SHARD_V4 + rows[:, None] * 64 + v8[None, :]).to(tl.uint64)) * 16
        tl.inline_asm_elementwise(
            "{multimem.st.relaxed.sys.global.v4.f32 [$1], {$2,$3,$4,$5}; mov.u32 $0, 0;}",
            "=r,l,r,r,r,r",
            [tl.reshape(dst_addr, (256,)), w0, w1, w2, w3],
            dtype=tl.uint32,
            is_pure=False,
            pack=1,
        )


@triton.jit
def _multimem_st_v4_f32_1d(x_1d, dst_v4_addr, N4: tl.constexpr):
    c = tl.reshape(x_1d, (N4, 2, 2))
    q0, q1 = tl.split(c)
    f0, f2 = tl.split(q0)
    f1, f3 = tl.split(q1)
    u0 = f0.to(tl.uint32, bitcast=True)
    u1 = f1.to(tl.uint32, bitcast=True)
    u2 = f2.to(tl.uint32, bitcast=True)
    u3 = f3.to(tl.uint32, bitcast=True)
    tl.inline_asm_elementwise(
        "{multimem.st.relaxed.sys.global.v4.f32 [$1], {$2,$3,$4,$5}; mov.u32 $0, 0;}",
        "=r,l,r,r,r,r",
        [dst_v4_addr, u0, u1, u2, u3],
        dtype=tl.uint32,
        is_pure=False,
        pack=1,
    )


@triton.jit
def _id_adam_lm_shard_mm_k(
    LmTShard, LmGShardBF, V1TShard, LM_BF_MC, LM_MSQ_MC, LM_F32_MC, V1_MEAN_MC, St,
    RANK: tl.constexpr, C_CTA: tl.constexpr, WRITE_F32: tl.constexpr,
    INV_N: tl.constexpr, LRS: tl.constexpr, WIDE: tl.constexpr, L2B2: tl.constexpr,
):
    """Low-CTA persistent sharded lm_head^T Adam -> multimem.st(lm_t_bf_mc, lm_msq_mc[, lm_t_f32_mc, v1_mean_mc])."""
    pid = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, 512).to(tl.int64)
    v8 = tl.arange(0, 64).to(tl.int64)
    v4 = tl.arange(0, 128).to(tl.int64)
    st = tl.load(St).to(tl.float32)
    eff = st + 0.5 if WIDE else st
    isc2 = tl.rsqrt(1.0 - tl.exp2((st + 1.0) * L2B2))
    lr = 0.006 * (0.85 + 0.15 * tl.minimum((255.0 - eff) * (1.0 / 90.0), 1.0)) * LRS
    SHARD_V4_BF: tl.constexpr = 32768  # 512*512 / 8
    SHARD_V4_F32: tl.constexpr = 65536  # 512*512 / 4
    bf_u64 = LM_BF_MC.to(tl.uint64)
    msq_u64 = LM_MSQ_MC.to(tl.uint64)
    f32_u64 = LM_F32_MC.to(tl.uint64)
    v1m_u64 = V1_MEAN_MC.to(tl.uint64)
    for bid in range(pid, 128, C_CTA):
        rows = bid * 4 + tl.arange(0, 4).to(tl.int64)
        off = rows[:, None] * 512 + col[None, :]
        g = tl.load(LmGShardBF + off, eviction_policy="evict_first").to(tl.float32) * INV_N
        vn = 0.98 * tl.load(V1TShard + off) + 0.02 * (g * g)
        w = tl.load(LmTShard + off)
        word_v = tl.sum(vn, axis=1)[:, None] * (1.0 / 512.0)
        ratio = (word_v - vn) / tl.maximum(word_v + vn, 1e-24)
        straight = g / (tl.sqrt(vn) * isc2 + 1e-8)
        tilted = straight * (1.0 + 0.25 * ratio)
        ref_sq = tl.sum(straight * straight, axis=1)
        new_sq = tl.sum(tilted * tilted, axis=1)
        scale = tl.sqrt(ref_sq / tl.maximum(new_sq, 1e-24))
        p = w - lr * tilted * scale[:, None]
        # Interpolate in log radius while keeping the proposal's direction.
        old_norm2 = tl.sum(w * w, axis=1)
        new_norm2 = tl.sum(p * p, axis=1)
        log_change = 0.5 * tl.log2(new_norm2 / tl.maximum(old_norm2, 1e-24))
        p = p * tl.exp2((1.17 - 1.0) * log_change)[:, None]
        tl.store(LmTShard + off, p)
        tl.store(V1TShard + off, vn)
        pb_f = p.to(tl.bfloat16).to(tl.float32)
        msq = tl.sum(pb_f * pb_f, axis=1) * (1.0 / 512.0)
        msq_addr = msq_u64 + ((RANK * 128 + bid).to(tl.uint64)) * 16
        _multimem_st_v4_f32_1d(msq, msq_addr + tl.zeros((1,), dtype=tl.uint64), 1)
        w0, w1, w2, w3 = cut_update_graph._pack_f32_1d_to_v4_bf16(tl.reshape(p, (2048,)), 256)
        dst_bf = bf_u64 + ((RANK * SHARD_V4_BF + rows[:, None] * 64 + v8[None, :]).to(tl.uint64)) * 16
        tl.inline_asm_elementwise(
            "{multimem.st.relaxed.sys.global.v4.f32 [$1], {$2,$3,$4,$5}; mov.u32 $0, 0;}",
            "=r,l,r,r,r,r",
            [tl.reshape(dst_bf, (256,)), w0, w1, w2, w3],
            dtype=tl.uint32,
            is_pure=False,
            pack=1,
        )
        if WRITE_F32:
            dst_f32 = f32_u64 + ((RANK * SHARD_V4_F32 + rows[:, None] * 128 + v4[None, :]).to(tl.uint64)) * 16
            _multimem_st_v4_f32_1d(tl.reshape(p, (2048,)), tl.reshape(dst_f32, (512,)), 512)
            v1m = tl.sum(vn, axis=1) * (1.0 / 512.0)
            v1m_addr = v1m_u64 + ((RANK * 128 + bid).to(tl.uint64)) * 16
            _multimem_st_v4_f32_1d(v1m, v1m_addr + tl.zeros((1,), dtype=tl.uint64), 1)


@triton.jit
def _id_publish_lm_f32_v1m_k(
    LmTShard, V1TShard, LM_F32_MC, V1_MEAN_MC,
    RANK: tl.constexpr, C_CTA: tl.constexpr,
):
    """One-shot publish of sharded lm_t_shard & v1_mean at SHAPING_END_STEP."""
    pid = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, 512).to(tl.int64)
    v4 = tl.arange(0, 128).to(tl.int64)
    SHARD_V4_F32: tl.constexpr = 65536
    f32_u64 = LM_F32_MC.to(tl.uint64)
    v1m_u64 = V1_MEAN_MC.to(tl.uint64)
    for bid in range(pid, 128, C_CTA):
        rows = bid * 4 + tl.arange(0, 4).to(tl.int64)
        off = rows[:, None] * 512 + col[None, :]
        p = tl.load(LmTShard + off)
        vn = tl.load(V1TShard + off)
        dst_f32 = f32_u64 + ((RANK * SHARD_V4_F32 + rows[:, None] * 128 + v4[None, :]).to(tl.uint64)) * 16
        _multimem_st_v4_f32_1d(tl.reshape(p, (2048,)), tl.reshape(dst_f32, (512,)), 512)
        v1m = tl.sum(vn, axis=1) * (1.0 / 512.0)
        v1m_addr = v1m_u64 + ((RANK * 128 + bid).to(tl.uint64)) * 16
        _multimem_st_v4_f32_1d(v1m, v1m_addr + tl.zeros((1,), dtype=tl.uint64), 1)



@triton.jit
def _id_adam_lm_s0_fused_part1_k(
    EW_MC, V1TShard, HsBuf, PartCommon, St,
    RANK: tl.constexpr, INV_N: tl.constexpr, LRS: tl.constexpr, WIDE: tl.constexpr, L2B2: tl.constexpr,
):
    """32-CTA fused multimem.ld_reduce(lm_g) + s0_32 part1 LM Adam (zero lm_g_shard_bf HBM round-trip)."""
    pid = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, 512).to(tl.int64)
    v64 = tl.arange(0, 64).to(tl.int64)
    st = tl.load(St).to(tl.float32)
    eff = st + 0.5 if WIDE else st
    isc2 = tl.rsqrt(1.0 - tl.exp2((st + 1.0) * L2B2))
    lr = 0.006 * (0.85 + 0.15 * tl.minimum((255.0 - eff) * (1.0 / 90.0), 1.0)) * LRS
    base_v4 = 262144 + RANK * 32768
    ew_u64 = EW_MC.to(tl.uint64)
    shs = tl.zeros((512,), dtype=tl.float32)
    sg1 = tl.zeros((512,), dtype=tl.float32)
    sv1 = tl.zeros((512,), dtype=tl.float32)
    for dr in range(16):
        row = pid * 16 + dr
        src = ew_u64 + ((base_v4 + row * 64 + v64).to(tl.uint64)) * 16
        r0, r1, r2, r3 = tl.inline_asm_elementwise(
            "{multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {$0,$1,$2,$3}, [$4];}",
            "=r,=r,=r,=r,l", [src],
            dtype=(tl.uint32, tl.uint32, tl.uint32, tl.uint32), is_pure=False, pack=1)
        g = cut_update_graph._unpack_v4_bf16_to_f32_1d(r0, r1, r2, r3, 512) * INV_N
        off = row * 512 + col
        vn = 0.98 * tl.load(V1TShard + off) + 0.02 * (g * g)
        hs = lr * g / (tl.sqrt(vn) * isc2 + 1e-8)
        tl.store(V1TShard + off, vn)
        tl.store(HsBuf + off, hs)
        shs += hs
        sg1 += g
        sv1 += vn
    base = pid * (3 * 512)
    tl.store(PartCommon + base + col, shs)
    tl.store(PartCommon + base + 512 + col, sg1)
    tl.store(PartCommon + base + 1024 + col, sv1)


@triton.jit
def _id_s0_sum_part_k(PartCommon, CommonSym):
    j = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, 512).to(tl.int64)
    acc = tl.zeros((512,), dtype=tl.float32)
    for p in tl.static_range(32):
        acc += tl.load(PartCommon + (p * 3 + j) * 512 + col)
    tl.store(CommonSym + j * 512 + col, acc)


@triton.jit
def _id_s0_common_reduce_k(CommonMc, DeltaCommon, St, L2B2: tl.constexpr):
    st = tl.load(St).to(tl.float32)
    isc2 = tl.rsqrt(1.0 - tl.exp2((st + 1.0) * L2B2))
    v4 = tl.arange(0, 128).to(tl.int64)
    mc_u64 = CommonMc.to(tl.uint64)
    # Reduce 3 x 512 fp32 vectors across 8 ranks via multimem.ld_reduce.add.v4.f32
    a0, a1, a2, a3 = tl.inline_asm_elementwise(
        "{multimem.ld_reduce.relaxed.sys.global.add.v4.f32 {$0,$1,$2,$3}, [$4];}",
        "=f,=f,=f,=f,l", [mc_u64 + v4 * 16],
        dtype=(tl.float32, tl.float32, tl.float32, tl.float32), is_pure=False, pack=1,
    )
    b0, b1, b2, b3 = tl.inline_asm_elementwise(
        "{multimem.ld_reduce.relaxed.sys.global.add.v4.f32 {$0,$1,$2,$3}, [$4];}",
        "=f,=f,=f,=f,l", [mc_u64 + (128 + v4) * 16],
        dtype=(tl.float32, tl.float32, tl.float32, tl.float32), is_pure=False, pack=1,
    )
    c0, c1, c2, c3 = tl.inline_asm_elementwise(
        "{multimem.ld_reduce.relaxed.sys.global.add.v4.f32 {$0,$1,$2,$3}, [$4];}",
        "=f,=f,=f,=f,l", [mc_u64 + (256 + v4) * 16],
        dtype=(tl.float32, tl.float32, tl.float32, tl.float32), is_pure=False, pack=1,
    )
    cs = tl.reshape(tl.join(tl.join(a0, a2), tl.join(a1, a3)), (512,)) * (1.0 / 4096.0)
    cg = tl.reshape(tl.join(tl.join(b0, b2), tl.join(b1, b3)), (512,)) * (1.0 / 4096.0)
    v1m = tl.reshape(tl.join(tl.join(c0, c2), tl.join(c1, c3)), (512,)) * (1.0 / 4096.0)
    pooled_rms = tl.sqrt(v1m) * isc2
    pooled_step = cg / (pooled_rms + 1e-8)
    cs_sq = tl.sum(cs * cs, 0)
    ps_sq = tl.sum(pooled_step * pooled_step, 0)
    matched = pooled_step * (tl.sqrt(cs_sq) / tl.maximum(tl.sqrt(ps_sq), 1e-16))
    axis_scale = tl.sum(matched * cs, 0) / tl.maximum(cs_sq, 1e-24)
    delta_common = (2.0 * axis_scale - 1.0) * cs - matched
    tl.store(DeltaCommon + tl.arange(0, 512), delta_common)


@triton.jit
def _id_adam_lm_s0_part2_mm_k(
    LmTShard, HsBuf, DeltaCommon, LM_BF_MC, LM_MSQ_MC,
    RANK: tl.constexpr, C_CTA: tl.constexpr,
):
    pid = tl.program_id(0).to(tl.int64)
    col = tl.arange(0, 512).to(tl.int64)
    v8 = tl.arange(0, 64).to(tl.int64)
    dc = tl.load(DeltaCommon + col)[None, :]
    SHARD_V4_BF: tl.constexpr = 32768
    bf_u64 = LM_BF_MC.to(tl.uint64)
    msq_u64 = LM_MSQ_MC.to(tl.uint64)
    for bid in range(pid, 128, C_CTA):
        rows = bid * 4 + tl.arange(0, 4).to(tl.int64)
        off = rows[:, None] * 512 + col[None, :]
        p = tl.load(LmTShard + off) - (tl.load(HsBuf + off) + dc)
        tl.store(LmTShard + off, p)
        pb_f = p.to(tl.bfloat16).to(tl.float32)
        msq = tl.sum(pb_f * pb_f, axis=1) * (1.0 / 512.0)
        msq_addr = msq_u64 + ((RANK * 128 + bid).to(tl.uint64)) * 16
        _multimem_st_v4_f32_1d(msq, msq_addr + tl.zeros((1,), dtype=tl.uint64), 1)
        w0, w1, w2, w3 = cut_update_graph._pack_f32_1d_to_v4_bf16(tl.reshape(p, (2048,)), 256)
        dst_bf = bf_u64 + ((RANK * SHARD_V4_BF + rows[:, None] * 64 + v8[None, :]).to(tl.uint64)) * 16
        tl.inline_asm_elementwise(
            "{multimem.st.relaxed.sys.global.v4.f32 [$1], {$2,$3,$4,$5}; mov.u32 $0, 0;}",
            "=r,l,r,r,r,r",
            [tl.reshape(dst_bf, (256,)), w0, w1, w2, w3],
            dtype=tl.uint32,
            is_pure=False,
            pack=1,
        )


def publish_lm_f32_and_v1m(model):
    p2p = model.owner_stats_p2p
    _id_publish_lm_f32_v1m_k[(32,)](
        model.lm_t_shard, model.v1_t_shard, p2p.lm_t_f32_mc, p2p.v1_mean_mc,
        RANK=model.rank, C_CTA=32, num_warps=8,
    )
    p2p.mm_pool.barrier(channel=3)


def id_adam_early_sharded_mm(model, n: int, shaping: bool, lr_scale: float, wide: bool, has_proj: bool, write_f32: bool):
    p2p = model.owner_stats_p2p
    r = model.rank
    r0, r1 = r * 512, (r + 1) * 512
    p2p.mm_pool.barrier(channel=3)
    if has_proj:
        _id_reduce_lm_shard_k[(32,)](p2p.ew_mc, p2p.lm_g_shard_bf, RANK=r, C_CTA=32, num_warps=4)
        torch.mm(p2p.lm_g_shard_bf, model.observed_frame, out=p2p.proj_shard_bf)
        _id_adam_wte_shard_mm_k[(32,)](
            model.wte[r0:r1], p2p.ew_mc, p2p.wte_mc, p2p.proj_shard_bf,
            model.m[0][r0:r1], model.v[0][r0:r1], model.step_t,
            RANK=r, C_CTA=32, MIX=0.5, HAS_PROJ=True,
            INV_N=1.0 / n, LRS=lr_scale, SH=shaping, WIDE=wide,
            L2B1=_L2B1, L2B2=_L2B2, num_warps=8,
        )
        _id_adam_lm_shard_mm_k[(32,)](
            model.lm_t_shard, p2p.lm_g_shard_bf, model.v1_t_shard,
            p2p.lm_t_bf_mc, p2p.lm_msq_mc, p2p.lm_t_f32_mc, p2p.v1_mean_mc, model.step_t,
            RANK=r, C_CTA=32, WRITE_F32=write_f32,
            INV_N=1.0 / n, LRS=lr_scale, WIDE=wide, L2B2=_L2B2, num_warps=8,
        )
    else:
        _id_adam_wte_shard_mm_k[(32,)](
            model.wte[r0:r1], p2p.ew_mc, p2p.wte_mc, p2p.proj_shard_bf,
            model.m[0][r0:r1], model.v[0][r0:r1], model.step_t,
            RANK=r, C_CTA=32, MIX=0.0, HAS_PROJ=False,
            INV_N=1.0 / n, LRS=lr_scale, SH=shaping, WIDE=wide,
            L2B1=_L2B1, L2B2=_L2B2, num_warps=8,
        )
        _id_adam_lm_s0_fused_part1_k[(32,)](
            p2p.ew_mc, model.v1_t_shard, p2p.s0_hs_buf, p2p.s0_part_common, model.step_t,
            RANK=r, INV_N=1.0 / n, LRS=lr_scale, WIDE=wide, L2B2=_L2B2, num_warps=4,
        )
        _id_s0_sum_part_k[(3,)](p2p.s0_part_common, p2p.common_sym, num_warps=4)
        p2p.mm_pool.barrier(channel=6)
        _id_s0_common_reduce_k[(1,)](p2p.common_mc, p2p.s0_delta_common, model.step_t, L2B2=_L2B2, num_warps=4)
        _id_adam_lm_s0_part2_mm_k[(32,)](
            model.lm_t_shard, p2p.s0_hs_buf, p2p.s0_delta_common,
            p2p.lm_t_bf_mc, p2p.lm_msq_mc,
            RANK=r, C_CTA=32, num_warps=8,
        )


@triton.jit
def _asm_one(P, GP, MP, VP, BP, offs, sz, isc2, INV_N: tl.constexpr, WBF: tl.constexpr):
    g = tl.load(GP + offs) * INV_N
    m, v = 0.7 * tl.load(MP + offs) + 0.3 * g, 0.98 * tl.load(VP + offs) + 0.02 * (g * g)
    p = tl.load(P + offs) - sz * m / (tl.sqrt(v) * isc2 + 1e-8)
    tl.store(P + offs, p)
    if WBF:
        tl.store(BP + offs, p.to(tl.bfloat16))
    tl.store(MP + offs, m)
    tl.store(VP + offs, v)


@triton.jit
def _id_adam_sm_k(
    LR, GLR, MLR, VLR, L0, GL0, ML0, VL0,
    G0, GG0, MG0, VG0, GB0, G1, GG1, MG1, VG1, GB1,
    G2, GG2, MG2, VG2, GB2, G3, GG3, MG3, VG3, GB3,
    St, INV_N: tl.constexpr, LRS: tl.constexpr, WIDE: tl.constexpr, L2B1: tl.constexpr, L2B2: tl.constexpr,
    SKIP3: tl.constexpr = False,
):
    st = tl.load(St).to(tl.float32)
    eff = st + 0.5 if WIDE else st
    t = st + 1.0
    sz = (0.006 * LRS * (0.85 + 0.15 * tl.minimum((255.0 - eff) * (1.0 / 90.0), 1.0))) / (1.0 - tl.exp2(t * L2B1))
    isc2 = tl.rsqrt(1.0 - tl.exp2(t * L2B2))
    i8, i256 = tl.arange(0, 8), tl.arange(0, 256)
    _asm_one(LR, GLR, MLR, VLR, GB0, i8, sz, isc2, INV_N, False)
    _asm_one(L0, GL0, ML0, VL0, GB0, i8, sz, isc2, INV_N, False)
    _asm_one(G0, GG0, MG0, VG0, GB0, i256, sz, isc2, INV_N, True)
    if not SKIP3:
        _asm_one(G1, GG1, MG1, VG1, GB1, i256, sz, isc2, INV_N, True)
    _asm_one(G2, GG2, MG2, VG2, GB2, i256, sz, isc2, INV_N, True)
    _asm_one(G3, GG3, MG3, VG3, GB3, i256, sz, isc2, INV_N, True)


def id_adam_small(ps, gs, gates_bf, n: int, ms, vs, step_t, lr_scale: float = 1.0, wide: bool = False, skip3: bool = False):
    _id_adam_sm_k[(1,)](
        ps[0], gs[0], ms[0], vs[0],
        ps[1], gs[1], ms[1], vs[1],
        ps[2], gs[2], ms[2], vs[2], gates_bf[0],
        ps[3], gs[3], ms[3], vs[3], gates_bf[1],
        ps[4], gs[4], ms[4], vs[4], gates_bf[2],
        ps[5], gs[5], ms[5], vs[5], gates_bf[3],
        step_t, INV_N=1.0 / n, LRS=lr_scale, WIDE=wide, L2B1=_L2B1, L2B2=_L2B2, SKIP3=skip3, num_warps=4,
    )
