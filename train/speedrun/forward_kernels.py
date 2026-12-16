"""Fused forward-pass kernels in Hopper Gluon and Triton: QKV projection + RoPE + RMSNorm + VE gate,
pipelined MLP fc + relu^2, residual mixing, and fused block-1/block-2 residual pass."""

import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import mbarrier, tma, warpgroup_mma, warpgroup_mma_wait
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor


@gluon.jit
def _qkv_epilogue_vec16_head(
    q_bf,
    k_bf,
    v_bf,
    z_gate,
    VE,
    GateOut,
    Cos,
    Sin,
    QW,
    KW,
    VW,
    QueryInv,
    KeyInv,
    QuerySq,
    head,
    row,
    t0,
    SLOT,
    HAS_VE: gl.constexpr,
    QUERY_ACTIVE: gl.constexpr,
    IDENTITY: gl.constexpr,
    B: gl.constexpr,
    T: gl.constexpr,
    EPS: gl.constexpr,
    BM: gl.constexpr,
    TokenIds,
):
    q0_b, q1_b = gl.split(gl.permute(gl.reshape(q_bf, [BM, 2, 32]), (0, 2, 1)))
    k0_b, k1_b = gl.split(gl.permute(gl.reshape(k_bf, [BM, 2, 32]), (0, 2, 1)))
    q0, q1 = q0_b.to(gl.float32), q1_b.to(gl.float32)
    k0, k1 = k0_b.to(gl.float32), k1_b.to(gl.float32)

    h_lay: gl.constexpr = q0.type.layout
    rm = gl.arange(0, BM, gl.SliceLayout(1, h_lay))
    rc = gl.arange(0, 32, gl.SliceLayout(0, h_lay))
    tt = t0 + rm
    c = gl.load(Cos + tt[:, None] * 32 + rc[None, :]).to(gl.float32)
    sn = gl.load(Sin + tt[:, None] * 32 + rc[None, :]).to(gl.float32)

    qr0 = q0 * c + q1 * sn
    qr1 = q1 * c - q0 * sn
    kr0 = k0 * c + k1 * sn
    kr1 = k1 * c - k0 * sn
    qi = gl.rsqrt(gl.sum(qr0 * qr0 + qr1 * qr1, axis=1) * (1.0 / 64.0) + EPS)
    ki = gl.rsqrt(gl.sum(kr0 * kr0 + kr1 * kr1, axis=1) * (1.0 / 64.0) + EPS)

    bh = row * 8 + head
    out_base = ((SLOT * (B * 8) + bh).to(gl.int64) * T + tt[:, None]) * 64
    gl.store(QW + out_base + rc[None, :], (qr0 * qi[:, None]).to(gl.bfloat16))
    gl.store(QW + out_base + 32 + rc[None, :], (qr1 * qi[:, None]).to(gl.bfloat16))
    gl.store(KW + out_base + rc[None, :], (kr0 * ki[:, None]).to(gl.bfloat16))
    gl.store(KW + out_base + 32 + rc[None, :], (kr1 * ki[:, None]).to(gl.bfloat16))

    v0_b, v1_b = gl.split(gl.permute(gl.reshape(v_bf, [BM, 2, 32]), (0, 2, 1)))
    if HAS_VE:
        z_h = gl.convert_layout(z_gate, gl.SliceLayout(1, h_lay))
        z_bf = z_h.to(gl.bfloat16)
        row_tok = (row * T + tt).to(gl.int64)
        gl.store(GateOut + row_tok * 8 + head, z_bf)
        g = 2.0 / (1.0 + gl.exp2(-z_bf.to(gl.float32) * 1.4426950408889634))
        if IDENTITY:
            g = g.to(gl.bfloat16).to(gl.float32)
        ve_row = gl.load(TokenIds + row_tok).to(gl.int32) if TokenIds is not None else row_tok
        ve_base = ve_row[:, None] * 512 + head * 64
        ve0 = gl.load(VE + ve_base + rc[None, :]).to(gl.float32)
        ve1 = gl.load(VE + ve_base + 32 + rc[None, :]).to(gl.float32)
        v0_out = (v0_b.to(gl.float32) + g[:, None] * ve0).to(gl.bfloat16)
        v1_out = (v1_b.to(gl.float32) + g[:, None] * ve1).to(gl.bfloat16)
    else:
        v0_out = v0_b
        v1_out = v1_b
    gl.store(VW + out_base + rc[None, :], v0_out)
    gl.store(VW + out_base + 32 + rc[None, :], v1_out)

    stat_off = (SLOT * (B * 8) + bh).to(gl.int64) * T + tt
    if QUERY_ACTIVE or IDENTITY:
        gl.store(KeyInv + stat_off, ki)
    if QUERY_ACTIVE:
        gl.store(QueryInv + stat_off, qi)
        if not IDENTITY:
            gl.store(QuerySq + stat_off, gl.sum(q0 * q0 + q1 * q1, axis=1))


@gluon.jit
def _qkv_cut_vec16_2h_s2_kernel(
    x_desc,
    w_desc,
    VE,
    WGate,
    GateOut,
    Cos,
    Sin,
    QW,
    KW,
    VW,
    QueryInv,
    KeyInv,
    QuerySq,
    SLOT,
    HAS_VE: gl.constexpr,
    B: gl.constexpr,
    T: gl.constexpr,
    EPS: gl.constexpr,
    GM: gl.constexpr = 8,
    TokenIds=None,
    N_PAIRS: gl.constexpr = 4,
):
    """Cut full-head 2-heads/CTA (BN=128 m64n128k16 WGMMA), STAGES=2 pipelined (112 KB, 2 CTAs/SM), 2D L2 swizzle."""
    BM: gl.constexpr = 64
    BN: gl.constexpr = 128
    BK: gl.constexpr = 64
    KS: gl.constexpr = 8
    STAGES: gl.constexpr = 2
    pid = gl.program_id(0)
    grp = pid // (N_PAIRS * GM)
    rem = pid % (N_PAIRS * GM)
    pid0 = grp * GM + (rem % GM)
    h0 = (rem // GM) * 2
    tiles_per_row: gl.constexpr = T // BM
    row = pid0 // tiles_per_row
    t0 = (pid0 % tiles_per_row) * BM
    m0 = pid0 * BM

    x_sm = gl.allocate_shared_memory(gl.bfloat16, [STAGES, BM, BK], x_desc.layout)
    wq_sm = gl.allocate_shared_memory(gl.bfloat16, [STAGES, BN, BK], w_desc.layout)
    wk_sm = gl.allocate_shared_memory(gl.bfloat16, [STAGES, BN, BK], w_desc.layout)
    wv_sm = gl.allocate_shared_memory(gl.bfloat16, [STAGES, BN, BK], w_desc.layout)
    bar = gl.allocate_shared_memory(gl.int64, [STAGES, 1], mbarrier.MBarrierLayout())
    nbytes: gl.constexpr = (BM + 3 * BN) * BK * 2
    hq0 = h0 * 64
    hk0 = 512 + h0 * 64
    hv0 = 1024 + h0 * 64

    for s in gl.static_range(STAGES):
        mbarrier.init(bar.index(s), count=1)
        mbarrier.expect(bar.index(s), nbytes)
        tma.async_copy_global_to_shared(x_desc, [m0, s * BK], bar.index(s), x_sm.index(s))
        tma.async_copy_global_to_shared(w_desc, [hq0, s * BK], bar.index(s), wq_sm.index(s))
        tma.async_copy_global_to_shared(w_desc, [hk0, s * BK], bar.index(s), wk_sm.index(s))
        tma.async_copy_global_to_shared(w_desc, [hv0, s * BK], bar.index(s), wv_sm.index(s))

    mma_lay: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, BN, 16])
    vec16_lay: gl.constexpr = gl.BlockedLayout([1, 8], [8, 4], [4, 1], [1, 0])

    acc_q = gl.zeros([BM, BN], gl.float32, mma_lay)
    acc_k = gl.zeros([BM, BN], gl.float32, mma_lay)
    acc_v = gl.zeros([BM, BN], gl.float32, mma_lay)

    mbarrier.wait(bar.index(0), 0)
    z_a = gl.zeros([BM], gl.float32, gl.SliceLayout(1, vec16_lay))
    z_b = z_a
    if HAS_VE:
        x_first, _ = gl.split(
            gl.permute(gl.reshape(x_sm.index(0).load(vec16_lay).to(gl.float32), [BM, 2, 32]), (0, 2, 1))
        )
        col32 = gl.arange(0, 32, gl.SliceLayout(0, x_first.type.layout))
        wga = gl.load(WGate + h0 * 32 + col32).to(gl.float32)
        wgb = gl.load(WGate + (h0 + 1) * 32 + col32).to(gl.float32)
        z_a = gl.sum(x_first * wga[None, :], axis=1)
        z_b = gl.sum(x_first * wgb[None, :], axis=1)

    xs0 = x_sm.index(0)
    acc_q = warpgroup_mma(xs0, wq_sm.index(0).permute((1, 0)), acc_q, use_acc=False, is_async=True)
    acc_k = warpgroup_mma(xs0, wk_sm.index(0).permute((1, 0)), acc_k, use_acc=False, is_async=True)
    acc_v = warpgroup_mma(xs0, wv_sm.index(0).permute((1, 0)), acc_v, use_acc=False, is_async=True)
    for k in gl.static_range(1, KS):
        s = k & 1
        prev = s ^ 1
        mbarrier.wait(bar.index(s), (k >> 1) & 1)
        xs = x_sm.index(s)
        acc_q = warpgroup_mma(xs, wq_sm.index(s).permute((1, 0)), acc_q, use_acc=True, is_async=True)
        acc_k = warpgroup_mma(xs, wk_sm.index(s).permute((1, 0)), acc_k, use_acc=True, is_async=True)
        acc_v = warpgroup_mma(xs, wv_sm.index(s).permute((1, 0)), acc_v, use_acc=True, is_async=True)
        acc_q, acc_k, acc_v = warpgroup_mma_wait(3, deps=[acc_q, acc_k, acc_v])
        nxt = k + 1
        if nxt < KS:
            gl.thread_barrier()
            mbarrier.expect(bar.index(prev), nbytes)
            k0 = nxt * BK
            tma.async_copy_global_to_shared(x_desc, [m0, k0], bar.index(prev), x_sm.index(prev))
            tma.async_copy_global_to_shared(w_desc, [hq0, k0], bar.index(prev), wq_sm.index(prev))
            tma.async_copy_global_to_shared(w_desc, [hk0, k0], bar.index(prev), wk_sm.index(prev))
            tma.async_copy_global_to_shared(w_desc, [hv0, k0], bar.index(prev), wv_sm.index(prev))
    acc_q, acc_k, acc_v = warpgroup_mma_wait(0, deps=[acc_q, acc_k, acc_v])

    for s in gl.static_range(STAGES):
        mbarrier.invalidate(bar.index(s))

    gl.thread_barrier()
    ep_sm_l: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BM, BN], gl.bfloat16)
    q_sm = wq_sm.index(0)._reinterpret(gl.bfloat16, [BM, BN], ep_sm_l)
    k_sm = wk_sm.index(0)._reinterpret(gl.bfloat16, [BM, BN], ep_sm_l)
    v_sm = wv_sm.index(0)._reinterpret(gl.bfloat16, [BM, BN], ep_sm_l)
    q_sm.store(acc_q.to(gl.bfloat16))
    k_sm.store(acc_k.to(gl.bfloat16))
    v_sm.store(acc_v.to(gl.bfloat16))
    gl.thread_barrier()
    q_a, q_b = gl.split(gl.permute(gl.reshape(q_sm.load(vec16_lay), [BM, 2, 64]), (0, 2, 1)))
    k_a, k_b = gl.split(gl.permute(gl.reshape(k_sm.load(vec16_lay), [BM, 2, 64]), (0, 2, 1)))
    v_a, v_b = gl.split(gl.permute(gl.reshape(v_sm.load(vec16_lay), [BM, 2, 64]), (0, 2, 1)))

    _qkv_epilogue_vec16_head(
        q_a,
        k_a,
        v_a,
        z_a,
        VE,
        GateOut,
        Cos,
        Sin,
        QW,
        KW,
        VW,
        QueryInv,
        KeyInv,
        QuerySq,
        h0,
        row,
        t0,
        SLOT,
        HAS_VE,
        True,
        False,
        B,
        T,
        EPS,
        BM,
        TokenIds,
    )
    _qkv_epilogue_vec16_head(
        q_b,
        k_b,
        v_b,
        z_b,
        VE,
        GateOut,
        Cos,
        Sin,
        QW,
        KW,
        VW,
        QueryInv,
        KeyInv,
        QuerySq,
        h0 + 1,
        row,
        t0,
        SLOT,
        HAS_VE,
        True,
        False,
        B,
        T,
        EPS,
        BM,
        TokenIds,
    )


def qkv_proj_prep_slot(
    xn_bf16: torch.Tensor,
    w_qkv: torch.Tensor,
    ve,
    w_gate,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_w: torch.Tensor,
    k_w: torch.Tensor,
    v_w: torch.Tensor,
    query_inv: torch.Tensor,
    key_inv: torch.Tensor,
    query_sq: torch.Tensor,
    slot: int,
    keep=8,
    token_ids=None,
    gate_out=None,
    clear_tail=True,
):
    b, t, _ = xn_bf16.shape
    has_ve = ve is not None
    assert xn_bf16.is_contiguous() and w_qkv.is_contiguous() and t % 64 == 0
    if gate_out is None:
        gate_out = torch.empty((b, t, 8), device=xn_bf16.device, dtype=torch.bfloat16) if has_ve else xn_bf16
    lay64 = gl.NVMMASharedLayout.get_default_for([64, 64], gl.bfloat16)
    x_desc = TensorDescriptor.from_tensor(xn_bf16.view(b * t, 512), [64, 64], lay64)
    if keep in (2, 4, 6, 8):
        n_pairs = keep // 2
        lay128 = gl.NVMMASharedLayout.get_default_for([128, 64], gl.bfloat16)
        w_desc = TensorDescriptor.from_tensor(w_qkv, [128, 64], lay128)
        n_mtiles = b * (t // 64)
        gm = 8 if has_ve else (32 if (n_mtiles % 32 == 0 and n_mtiles >= 64) else 8)
        if n_mtiles % gm != 0:
            gm = 1
        _qkv_cut_vec16_2h_s2_kernel[(n_mtiles * n_pairs,)](
            x_desc,
            w_desc,
            ve if has_ve else xn_bf16,
            w_gate if has_ve else xn_bf16,
            gate_out,
            cos,
            sin,
            q_w,
            k_w,
            v_w,
            query_inv,
            key_inv,
            query_sq,
            SLOT=slot,
            HAS_VE=has_ve,
            B=b,
            T=t,
            EPS=1.1920928955078125e-7,
            GM=gm,
            TokenIds=token_ids,
            N_PAIRS=n_pairs,
            num_warps=4,
        )
    else:
        raise AssertionError(f"Expected even keep for Cut QKV, got keep={keep}")
    return gate_out if has_ve else None




@gluon.jit
def _mlp_fc_tiled(
    x_desc,
    w_desc,
    Hid,
    Act,
    Cand,
    GainsSq,
    M: gl.constexpr,
    N: gl.constexpr,
    K: gl.constexpr,
    BM: gl.constexpr,
    BN: gl.constexpr,
    BK: gl.constexpr,
    STAGES: gl.constexpr,
    W_COLMAJOR: gl.constexpr,
    TILES: gl.constexpr,
    GROUP: gl.constexpr,
    HID_FP8: gl.constexpr = True,
    SAVE_HID: gl.constexpr = True,
    HAS_CAND: gl.constexpr = False,
    ROUTE_K: gl.constexpr = 32,
):
    """Persistent Hopper MLP reader. Tile order 2,0,1 in shared memory permits
    prefetch into stage 2 while stages 0 and 1 hold the output epilogue.
    Eight K panels visit buffers (2,0,1) respectively (3,3,2) times per tile."""
    NW: gl.constexpr = 8
    VEC: gl.constexpr = 8
    KS: gl.constexpr = K // BK
    NN: gl.constexpr = N // BN
    x_sm = gl.allocate_shared_memory(gl.bfloat16, [STAGES, BM, BK], x_desc.layout)
    if W_COLMAJOR:
        w_sm = gl.allocate_shared_memory(gl.bfloat16, [STAGES, BK, BN], w_desc.layout)
    else:
        w_sm = gl.allocate_shared_memory(gl.bfloat16, [STAGES, BN, BK], w_desc.layout)
    bar = gl.allocate_shared_memory(gl.int64, [STAGES, 1], mbarrier.MBarrierLayout())
    nbytes: gl.constexpr = (BM + BN) * BK * 2
    pid = gl.program_id(0)
    base = (pid // (GROUP * NN) * GROUP + (pid % GROUP)) * BM
    n0 = (pid // GROUP % NN) * BN
    for sb in gl.static_range(STAGES):
        mbarrier.init(bar.index(sb), count=1)
    mbarrier.expect(bar.index(2), nbytes)
    tma.async_copy_global_to_shared(x_desc, [base, 0], bar.index(2), x_sm.index(2))
    if W_COLMAJOR:
        tma.async_copy_global_to_shared(w_desc, [0, n0], bar.index(2), w_sm.index(2))
    else:
        tma.async_copy_global_to_shared(w_desc, [n0, 0], bar.index(2), w_sm.index(2))
    mma_lay: gl.constexpr = gl.NVMMADistributedLayout(
        version=[3,0], warps_per_cta=[8, 1], instr_shape=[16, 128, 16])
    for tile in range(TILES):
        m0 = base + tile * (M // TILES)
        for si in gl.static_range(2):
            k0 = (si + 1) * BK
            mbarrier.expect(bar.index(si), nbytes)
            tma.async_copy_global_to_shared(x_desc, [m0, k0], bar.index(si), x_sm.index(si))
            if W_COLMAJOR:
                tma.async_copy_global_to_shared(w_desc, [k0, n0], bar.index(si), w_sm.index(si))
            else:
                tma.async_copy_global_to_shared(w_desc, [n0, k0], bar.index(si), w_sm.index(si))
        acc = gl.zeros([BM, BN], gl.float32, mma_lay)
        mbarrier.wait(bar.index(2), tile & 1)
        bs0 = w_sm.index(2) if W_COLMAJOR else w_sm.index(2).permute((1, 0))
        acc = warpgroup_mma(x_sm.index(2), bs0, acc, use_acc=False, is_async=True)
        for k in gl.static_range(1, KS):
            s = (k + 2) % STAGES
            ps = (k + 1) % STAGES
            if k % STAGES == 2:
                mbarrier.wait(bar.index(s), (k // STAGES) & 1)
            else:
                mbarrier.wait(bar.index(s), (tile + k // STAGES) & 1)
            bs = w_sm.index(s) if W_COLMAJOR else w_sm.index(s).permute((1, 0))
            acc = warpgroup_mma(x_sm.index(s), bs, acc, is_async=True)
            acc = warpgroup_mma_wait(1, deps=[acc])
            nxt = k - 1 + STAGES
            if nxt < KS:
                gl.thread_barrier()
                mbarrier.expect(bar.index(ps), nbytes)
                tma.async_copy_global_to_shared(x_desc, [m0, nxt * BK], bar.index(ps), x_sm.index(ps))
                if W_COLMAJOR:
                    tma.async_copy_global_to_shared(w_desc, [nxt * BK, n0], bar.index(ps), w_sm.index(ps))
                else:
                    tma.async_copy_global_to_shared(w_desc, [n0, nxt * BK], bar.index(ps), w_sm.index(ps))
        acc = warpgroup_mma_wait(0, deps=[acc])
        gl.thread_barrier()
        if tile + 1 < TILES:
            mbarrier.expect(bar.index(2), nbytes)
            tma.async_copy_global_to_shared(x_desc, [m0 + M // TILES, 0], bar.index(2), x_sm.index(2))
            if W_COLMAJOR:
                tma.async_copy_global_to_shared(w_desc, [0, n0], bar.index(2), w_sm.index(2))
            else:
                tma.async_copy_global_to_shared(w_desc, [n0, 0], bar.index(2), w_sm.index(2))
        ep_sm_l: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BM, BN], gl.bfloat16)
        if W_COLMAJOR:
            ep_sm = x_sm._reinterpret(gl.bfloat16, [(STAGES * BK) // BN, BM, BN], ep_sm_l).index(0)
        else:
            ep_sm = w_sm._reinterpret(gl.bfloat16, [(STAGES * BK) // BM, BM, BN], ep_sm_l).index(0)
        ep_sm.store(acc.to(gl.bfloat16))
        gl.thread_barrier()
        CHUNK_R: gl.constexpr = NW * 32 * VEC // BN
        row_lay: gl.constexpr = gl.BlockedLayout([1, VEC], [32 * VEC // BN, BN // VEC], [NW, 1], [1, 0])
        rm = gl.arange(0, CHUNK_R, gl.SliceLayout(1, row_lay))
        rn = gl.arange(0, BN, gl.SliceLayout(0, row_lay))
        if HAS_CAND:
            WIDTH: gl.constexpr = 32 if ROUTE_K == 16 else 16
            G_TILE: gl.constexpr = BN // WIDTH
            C_W: gl.constexpr = 2 * G_TILE
            NCAND: gl.constexpr = 128 if ROUTE_K == 16 else 256
            g2 = gl.load(GainsSq + n0 + rn)
            c_sm_l: gl.constexpr = gl.SwizzledSharedLayout(1, 1, 1, [1, 0])
            c_sm = x_sm._reinterpret(gl.int32, [(STAGES * BK) // (2 * C_W), BM, C_W], c_sm_l).index(0)
        for c in gl.static_range(BM // CHUNK_R):
            rows = m0 + c * CHUNK_R + rm
            off = rows[:, None].to(gl.int64) * N + (n0 + rn[None, :])
            hid_st = ep_sm.slice(c * CHUNK_R, CHUNK_R).load(row_lay)
            u = hid_st.to(gl.float32)
            if SAVE_HID:
                if HID_FP8:
                    gl.store(Hid + off, u.to(gl.float8e4nv), eviction_policy="evict_first")
                else:
                    gl.store(Hid + off, hid_st, eviction_policy="evict_first")
            rect = gl.maximum(u, 0.0)
            act_bf = (rect * rect).to(gl.bfloat16)
            gl.store(Act + off, act_bf, eviction_policy="evict_last")
            if HAS_CAND:
                score = gl.minimum(act_bf.to(gl.float32) * g2[None, :], 1.0e30)
                packed = (score.to(gl.int32, bitcast=True) & -2048) | (2047 - (n0 + rn)[None, :])
                p3 = gl.reshape(packed, [CHUNK_R, G_TILE, WIDTH])
                first = gl.max(p3, axis=2)
                second = gl.max(gl.where(p3 < first[:, :, None], p3, -1), axis=2)
                pair = gl.reshape(gl.join(first, second), [CHUNK_R, C_W])
                c_sm.slice(c * CHUNK_R, CHUNK_R).store(pair)
        if HAS_CAND:
            gl.thread_barrier()
            cst_lay: gl.constexpr = gl.BlockedLayout([1, 4], [128 // C_W, C_W // 4], [NW, 1], [1, 0])
            pair_c = c_sm.load(cst_lay)
            crm = gl.arange(0, BM, gl.SliceLayout(1, cst_lay))
            crg = gl.arange(0, C_W, gl.SliceLayout(0, cst_lay))
            c_off = (m0 + crm[:, None]).to(gl.int64) * NCAND + (n0 // BN * C_W + crg[None, :])
            gl.store(Cand + c_off, pair_c, eviction_policy="evict_last")
        gl.thread_barrier()
    for sb in gl.static_range(STAGES):
        mbarrier.invalidate(bar.index(sb))


def mlp_fc_act(n2_bf16: torch.Tensor, w_fc: torch.Tensor, hid_out: torch.Tensor, act_out: torch.Tensor, ic_u: torch.Tensor = None, save_hid: bool = True):
    m = n2_bf16.numel() // 512
    n = w_fc.size(0)
    assert m % 128 == n % 128 == 0 and n2_bf16.is_contiguous() and w_fc.is_contiguous()
    assert hid_out.shape == act_out.shape == (m, n) and hid_out.is_contiguous() and act_out.is_contiguous()
    if ic_u is None and n % 256 == 0:
        x_desc = TensorDescriptor.from_tensor(
            n2_bf16, [128, 64], gl.NVMMASharedLayout.get_default_for([128, 64], gl.bfloat16)
        )
        w_desc = TensorDescriptor.from_tensor(w_fc, [128, 64], gl.NVMMASharedLayout.get_default_for([128, 64], gl.bfloat16))
        tiles = m // 2048 if m in (4096, 6144, 8192, 10240, 12288, 16384) else 1
        _mlp_fc_tiled[((m // 128) * (n // 128) // tiles,)](
            x_desc, w_desc, hid_out, act_out, act_out, act_out,
            m, n, 512, 128, 128, 64, 3, False, tiles, 4,
            HID_FP8=(hid_out.dtype == torch.float8_e4m3fn),
            SAVE_HID=save_hid, HAS_CAND=False, num_warps=8, maxnreg=128,
        )
        return
    raise AssertionError(f"Expected tiled MLP path, got ic_u={ic_u is not None}, m={m}")


def mlp_fc_act_cand(n2_bf16: torch.Tensor, w_fc: torch.Tensor, hid_out: torch.Tensor, act_out: torch.Tensor,
                    cand_out: torch.Tensor, gains_sq: torch.Tensor, route_k: int):
    m = n2_bf16.numel() // 512
    n = w_fc.size(0)
    assert m % 128 == 0 and n == 2048 and n2_bf16.is_contiguous() and w_fc.is_contiguous()
    assert hid_out.dtype == torch.float8_e4m3fn and cand_out.is_contiguous() and gains_sq.is_contiguous()
    x_desc = TensorDescriptor.from_tensor(
        n2_bf16, [128, 64], gl.NVMMASharedLayout.get_default_for([128, 64], gl.bfloat16)
    )
    w_desc = TensorDescriptor.from_tensor(w_fc, [128, 64], gl.NVMMASharedLayout.get_default_for([128, 64], gl.bfloat16))
    tiles = m // 2048 if m in (4096, 6144, 8192, 10240, 12288, 16384) else 1
    _mlp_fc_tiled[((m // 128) * (n // 128) // tiles,)](
        x_desc, w_desc, hid_out, act_out, cand_out, gains_sq,
        m, n, 512, 128, 128, 64, 3, False, tiles, 4,
        HID_FP8=True, SAVE_HID=True, HAS_CAND=True, ROUTE_K=route_k, num_warps=8, maxnreg=128,
    )

def id_mlp_fc_act(n2_bf16: torch.Tensor, w_fc: torch.Tensor, hid_out: torch.Tensor, act_out: torch.Tensor):
    m = n2_bf16.numel() // 512
    n = w_fc.size(1)
    assert m % 256 == 0 and n % 128 == 0 and n2_bf16.is_contiguous() and w_fc.is_contiguous()
    assert hid_out.shape == act_out.shape == (m, n) and hid_out.is_contiguous() and act_out.is_contiguous()
    x_desc = TensorDescriptor.from_tensor(
        n2_bf16, [128, 64], gl.NVMMASharedLayout.get_default_for([128, 64], gl.bfloat16)
    )
    w_desc = TensorDescriptor.from_tensor(w_fc, [64, 128], gl.NVMMASharedLayout.get_default_for([64, 128], gl.bfloat16))
    tiles = m // 2048 if m in (4096, 6144, 8192, 10240, 12288, 16384) else 1
    _mlp_fc_tiled[((m // 128) * (n // 128) // tiles,)](
        x_desc, w_desc, hid_out, act_out, act_out, act_out,
        m, n, 512, 128, 128, 64, 3, True, tiles, 4,
        HID_FP8=(hid_out.dtype == torch.float8_e4m3fn),
        SAVE_HID=True, HAS_CAND=False, num_warps=8, maxnreg=128,
    )


@triton.jit
def _add_and_norm_kernel(
    X, Delta, OutF32, NormBF16, XxOut, AuxScalar, V8Buf,
    SCALE_AUX: tl.constexpr, FLOOR_AUX: tl.constexpr,
    EPS: tl.constexpr, BR: tl.constexpr,
    HAS_XX: tl.constexpr = False, PACK_MODE: tl.constexpr = 0,
):
    row = tl.program_id(0) * BR + tl.arange(0, BR)
    col = tl.arange(0, 512)
    row64 = row[:, None].to(tl.int64)
    off = row64 * 512 + col[None, :]
    out = tl.load(X + off).to(tl.float32) + tl.load(Delta + off, eviction_policy="evict_first").to(tl.float32)
    tl.store(OutF32 + off, out)
    ss = tl.sum(out * out, 1)
    if HAS_XX:
        tl.store(XxOut + row, tl.maximum(ss, 1.0e-20))
    if PACK_MODE == 5:
        base_v = row64 * 1024 + col[None, :]
        tl.store(V8Buf + base_v, out.to(tl.bfloat16))
        sgn5 = 1.0 - 2.0 * ((row ^ (row >> 2)) & 1)
        tl.store(AuxScalar + row, tl.maximum(tl.sqrt(ss) * SCALE_AUX, FLOOR_AUX) * sgn5 * 0.35)
    elif PACK_MODE == 6:
        base_v = row64 * 1024 + col[None, :]
        tl.store(V8Buf + base_v, out.to(tl.bfloat16))
        sgn6 = 1.0 - 2.0 * ((row ^ (row >> 1) ^ (row >> 2)) & 1)
        tl.store(AuxScalar + row, tl.maximum(tl.sqrt(ss) * SCALE_AUX, FLOOR_AUX) * sgn6)
    elif PACK_MODE == 7:
        base_v = row64 * 1024 + 512 + col[None, :]
        tl.store(V8Buf + base_v, out.to(tl.bfloat16))
    inv = tl.rsqrt(ss * (1.0 / 512.0) + EPS)
    tl.store(NormBF16 + off, (out * inv[:, None]).to(tl.bfloat16))


@triton.jit
def _add_out_and_mix_norm_kernel(
    Mid,
    Delta,
    X0,
    LamR,
    Lam0,
    PrevOutF32,
    BlockOut,
    XnBF16,
    XnGateF32,
    NEXT_LAYER,
    WRITE_GATE: tl.constexpr,
    EPS: tl.constexpr,
    BR: tl.constexpr,
    RECONSTRUCT: tl.constexpr = False,
    WordSlots=None,
    GateSquares=None,
    XxOut=None,
):
    row = tl.program_id(0) * BR + tl.arange(0, BR)
    col = tl.arange(0, 512)
    off = row[:, None].to(tl.int64) * 512 + col[None, :]
    out = tl.load(Mid + off).to(tl.float32)
    lr = tl.load(LamR + NEXT_LAYER).to(tl.float32)
    if Delta is not None:
        delta_off = off
        if WordSlots is not None:
            slot = tl.load(WordSlots + row).to(tl.int32)
            delta_off = slot[:, None] * 512 + col[None, :]
        out += tl.load(Delta + delta_off, eviction_policy="evict_first").to(tl.float32)
        if not RECONSTRUCT:
            tl.store(PrevOutF32 + off, out)
        elif tl.abs(lr) < 0.03125:
            tl.store(PrevOutF32 + off, out)
    if X0 is not None:
        l0 = tl.load(Lam0 + NEXT_LAYER).to(tl.float32)
        x0 = tl.load(X0 + off).to(tl.float32)
        blk = lr * out + l0 * x0
    else:
        blk = lr * out
    tl.store(BlockOut + off, blk)
    ss = tl.sum(blk * blk, 1)
    if XxOut is not None:
        tl.store(XxOut + row, tl.maximum(ss, 1.0e-20))
    square = ss * (1.0 / 512.0)
    if GateSquares is not None:
        tail_square = tl.sum(tl.where(col[None, :] >= 32, blk * blk, 0.0), 1)
        tl.store(GateSquares + row, square)
        tl.store(GateSquares + tl.num_programs(0) * BR + row, tail_square)
    inv = tl.rsqrt(square + EPS)
    xn = blk * inv[:, None]
    tl.store(XnBF16 + off, xn.to(tl.bfloat16))
    if WRITE_GATE:
        g_off = row[:, None].to(tl.int64) * 32 + col[None, :]
        tl.store(XnGateF32 + g_off, xn, mask=col[None, :] < 32)


@triton.jit
def _fused_b1_b2_b3_mix_norm_kernel(
    Mid1, Delta1, X0, LamR, Lam0, PrevOut1, Blk2, Blk4, Xn4BF16, XX4,
    EPS: tl.constexpr, BR: tl.constexpr,
):
    row = tl.program_id(0) * BR + tl.arange(0, BR)
    col = tl.arange(0, 512)
    off = row[:, None].to(tl.int64) * 512 + col[None, :]
    out1 = tl.load(Mid1 + off, eviction_policy="evict_first").to(tl.float32) + tl.load(Delta1 + off, eviction_policy="evict_first").to(tl.float32)
    x0 = tl.load(X0 + off, eviction_policy="evict_first").to(tl.float32)
    lr4 = tl.load(LamR + 4).to(tl.float32)
    l04 = tl.load(Lam0 + 4).to(tl.float32)
    blk4 = lr4 * out1 + l04 * x0
    tl.store(Blk4 + off, blk4)
    sum_sq = tl.sum(blk4 * blk4, 1)
    tl.store(XX4 + row, sum_sq)
    square = sum_sq * (1.0 / 512.0)
    inv = tl.rsqrt(square + EPS)
    tl.store(Xn4BF16 + off, (blk4 * inv[:, None]).to(tl.bfloat16))


def fused_b1_b2_b3_mix_norm(mid1, delta1, x0, lam_r, lam_0, xn4_out, blk4, xx4):
    b, t, d = mid1.shape
    n = b * t
    assert d == 512 and n % 4 == 0 and mid1.is_contiguous() and delta1.is_contiguous() and x0.is_contiguous()
    prev_out1 = torch.empty_like(mid1)
    br_m = 4 if n >= 8192 else 2
    _fused_b1_b2_b3_mix_norm_kernel[(n // br_m,)](
        mid1, delta1, x0, lam_r, lam_0, prev_out1, blk4, blk4, xn4_out, xx4,
        EPS=1.1920928955078125e-7, BR=br_m, num_warps=2, enable_fp_fusion=True,
    )
    return prev_out1, blk4, blk4, blk4, xn4_out


def add_and_norm(
    x: torch.Tensor, delta: torch.Tensor, norm_out: torch.Tensor,
    xx_out: torch.Tensor = None, out: torch.Tensor = None,
    pack_mode: int = 0, aux_scalar: torch.Tensor = None, v8_buf: torch.Tensor = None,
    scale_aux: float = 0.0, floor_aux: float = 0.0,
):
    b, t, d = x.shape
    n = b * t
    assert d == 512 and n % 4 == 0 and x.is_contiguous() and delta.is_contiguous()
    mid = out if out is not None else torch.empty((b, t, d), device=x.device, dtype=torch.bfloat16)
    br = 4 if n >= 8192 else 2
    _add_and_norm_kernel[(n // br,)](
        x, delta, mid, norm_out,
        (xx_out if xx_out is not None else norm_out),
        (aux_scalar if aux_scalar is not None else norm_out),
        (v8_buf if v8_buf is not None else norm_out),
        SCALE_AUX=scale_aux, FLOOR_AUX=floor_aux,
        EPS=1.1920928955078125e-7, BR=br,
        HAS_XX=(xx_out is not None), PACK_MODE=pack_mode,
        num_warps=4, enable_fp_fusion=True,
    )
    return mid


def add_out_and_mix_norm(
    mid: torch.Tensor,
    delta: torch.Tensor,
    x0: torch.Tensor,
    lam_r: torch.Tensor,
    lam_0: torch.Tensor,
    next_layer: int,
    write_gate: bool,
    xn_out: torch.Tensor,
    word_slots=None,
    gate_squares=None,
    blk_out=None,
    xx_out=None,
):
    b, t, d = mid.shape
    n = b * t
    assert (
        d == 512
        and n % 4 == 0
        and mid.is_contiguous()
        and (delta is None or delta.is_contiguous())
        and x0.is_contiguous()
    )
    prev_out = mid if delta is None else torch.empty_like(mid)
    blk = blk_out if blk_out is not None else torch.empty((b, t, d), device=mid.device, dtype=torch.bfloat16)
    xn_gate = torch.empty((b, t, 32), device=mid.device, dtype=torch.float32) if write_gate else blk
    _add_out_and_mix_norm_kernel[(n // 2,)](
        mid,
        delta,
        None if next_layer in (1, 3, 5) else x0,
        lam_r,
        lam_0,
        prev_out,
        blk,
        xn_out,
        xn_gate,
        NEXT_LAYER=next_layer,
        WRITE_GATE=write_gate,
        RECONSTRUCT=True,
        WordSlots=word_slots,
        GateSquares=gate_squares,
        XxOut=xx_out,
        EPS=1.1920928955078125e-7,
        BR=2,
        num_warps=(1 if n >= 8192 else 2),
        enable_fp_fusion=True,
    )
    return prev_out, blk, xn_out, (xn_gate if write_gate else None)


@triton.jit
def _add_and_norm_fused_sq_kernel(
    X, Delta, OutF32, NormBF16, SqOut, InvOut, StepOut, EPS: tl.constexpr, RO_EPS: tl.constexpr, BR: tl.constexpr
):
    """OutF32 = X + Delta; NormBF16 = its RMS norm (EPS); also writes readout (SqOut, InvOut(RO_EPS), StepOut)."""
    row = tl.program_id(0) * BR + tl.arange(0, BR)
    col = tl.arange(0, 512)
    off = row[:, None].to(tl.int64) * 512 + col[None, :]
    out = tl.load(X + off).to(tl.float32) + tl.load(Delta + off, eviction_policy="evict_first").to(tl.float32)
    tl.store(OutF32 + off, out)
    sq = tl.sum(out * out, 1)
    msq = sq * (1.0 / 512.0)
    inv = tl.rsqrt(msq + EPS)
    tl.store(NormBF16 + off, (out * inv[:, None]).to(tl.bfloat16))
    tl.store(SqOut + row, sq)
    ro_inv = inv if EPS == RO_EPS else tl.rsqrt(msq + RO_EPS)
    tl.store(InvOut + row, ro_inv)
    tl.store(StepOut + row, 0.005 * tl.maximum(tl.sqrt(msq), 1.0e-6))


def add_out_and_norm(x: torch.Tensor, delta: torch.Tensor, ro_eps: float = 1.1920928955078125e-7):
    b, t, d = x.shape
    n = b * t
    assert d == 512 and n % 4 == 0 and x.is_contiguous() and delta.is_contiguous()
    out = torch.empty((b, t, d), device=x.device, dtype=torch.bfloat16)
    fn_bf16 = torch.empty((b, t, d), device=x.device, dtype=torch.bfloat16)
    sq = torch.empty((n, 1), device=x.device, dtype=torch.float32)
    inv = torch.empty((n, 1), device=x.device, dtype=torch.float32)
    steps = torch.empty((n, 1), device=x.device, dtype=torch.float32)
    _add_and_norm_fused_sq_kernel[(n // 2,)](
        x,
        delta,
        out,
        fn_bf16,
        sq,
        inv,
        steps,
        EPS=1.1920928955078125e-7,
        RO_EPS=ro_eps,
        BR=2,
        num_warps=(1 if n >= 8192 else 4),
        enable_fp_fusion=True,
    )
    return out, fn_bf16, (sq, inv, steps)


@triton.jit
def _id_b23_skip_mix_norm_kernel(
    Mid1, Delta1, X0, LamR, Lam0,
    Stream1, Stream2, Stream3, Mixed4, N1_4,
    EPS: tl.constexpr, BR: tl.constexpr,
):
    row = tl.program_id(0) * BR + tl.arange(0, BR)
    col = tl.arange(0, 512)
    off = row[:, None].to(tl.int64) * 512 + col[None, :]
    # Retain each residual/skip coefficient for Identity scalar updates.
    # The retired blocks' writes are zero; keep both intermediate BF16 rounds.
    s1 = tl.load(Mid1 + off).to(tl.float32) + tl.load(Delta1 + off, eviction_policy="evict_first").to(tl.float32)
    tl.store(Stream1 + off, s1)
    x0 = tl.load(X0 + off).to(tl.float32)
    lr2 = tl.load(LamR + 2).to(tl.float32)
    l02 = tl.load(Lam0 + 2).to(tl.float32)
    s2 = (lr2 * s1 + l02 * x0).to(tl.bfloat16)
    tl.store(Stream2 + off, s2)
    lr3 = tl.load(LamR + 3).to(tl.float32)
    l03 = tl.load(Lam0 + 3).to(tl.float32)
    s3 = (lr3 * s2.to(tl.float32) + l03 * x0).to(tl.bfloat16)
    tl.store(Stream3 + off, s3)
    lr4 = tl.load(LamR + 4).to(tl.float32)
    l04 = tl.load(Lam0 + 4).to(tl.float32)
    m4 = lr4 * s3.to(tl.float32) + l04 * x0
    tl.store(Mixed4 + off, m4)
    inv = tl.rsqrt(tl.sum(m4 * m4, 1) * (1.0 / 512.0) + EPS)
    tl.store(N1_4 + off, (m4 * inv[:, None]).to(tl.bfloat16))


def id_b23_skip_mix_and_norm(mid1, delta1, x0, lam_r, lam_0):
    m = mid1.shape[0]
    assert m % 4 == 0 and mid1.is_contiguous() and delta1.is_contiguous() and x0.is_contiguous()
    outputs = [torch.empty_like(mid1) for _ in range(5)]
    _id_b23_skip_mix_norm_kernel[(m // 2,)](
        mid1, delta1, x0, lam_r, lam_0, *outputs,
        EPS=1.0e-6, BR=2, num_warps=2, enable_fp_fusion=True,
    )
    return outputs


@triton.jit
def _id_b3_skip_mix_norm_kernel(
    X2, Pend2, X0, LamR, Lam0,
    Stream2, Stream3, Mixed4, N1_4,
    EPS: tl.constexpr, BR: tl.constexpr,
):
    """Bit-exact fused B2->B3(empty)->B4 mix+norm: skips dead n1_3 RMSNorm, o_all[3].zero_(), and s3/x0 reloads."""
    row = tl.program_id(0) * BR + tl.arange(0, BR)
    col = tl.arange(0, 512)
    off = row[:, None].to(tl.int64) * 512 + col[None, :]
    s2 = tl.load(X2 + off).to(tl.float32) + tl.load(Pend2 + off, eviction_policy="evict_first").to(tl.float32)
    tl.store(Stream2 + off, s2)
    x0 = tl.load(X0 + off).to(tl.float32)
    lr3 = tl.load(LamR + 3).to(tl.float32)
    l03 = tl.load(Lam0 + 3).to(tl.float32)
    s3_bf = (lr3 * s2 + l03 * x0).to(tl.bfloat16)
    tl.store(Stream3 + off, s3_bf)
    lr4 = tl.load(LamR + 4).to(tl.float32)
    l04 = tl.load(Lam0 + 4).to(tl.float32)
    m4 = lr4 * s3_bf.to(tl.float32) + l04 * x0
    tl.store(Mixed4 + off, m4)
    inv = tl.rsqrt(tl.sum(m4 * m4, 1) * (1.0 / 512.0) + EPS)
    tl.store(N1_4 + off, (m4 * inv[:, None]).to(tl.bfloat16))


def id_b3_skip_mix_and_norm(x2, pend2, x0, lam_r, lam_0):
    m = x2.shape[0]
    assert m % 4 == 0 and x2.is_contiguous() and pend2.is_contiguous() and x0.is_contiguous()
    stream2 = torch.empty((m, 512), device=x2.device, dtype=torch.bfloat16)
    stream3 = torch.empty((m, 512), device=x2.device, dtype=torch.bfloat16)
    mixed4 = torch.empty((m, 512), device=x2.device, dtype=torch.bfloat16)
    n1_4 = torch.empty((m, 512), device=x2.device, dtype=torch.bfloat16)
    _id_b3_skip_mix_norm_kernel[(m // 2,)](
        x2, pend2, x0, lam_r, lam_0, stream2, stream3, mixed4, n1_4,
        EPS=1.0e-6, BR=2, num_warps=2, enable_fp_fusion=True,
    )
    return stream2, stream3, mixed4, n1_4


def id_mix_and_norm(
    x: torch.Tensor,
    pending: torch.Tensor,
    x0: torch.Tensor,
    lam_r: torch.Tensor,
    lam_0: torch.Tensor,
    layer: int,
    prev_stream: torch.Tensor,
    norm_out: torch.Tensor = None,
):
    m = x.shape[0]
    assert m % 4 == 0 and x.is_contiguous() and x0.is_contiguous()
    mixed = torch.empty((m, 512), device=x.device, dtype=torch.bfloat16)
    n1 = torch.empty((m, 512), device=x.device, dtype=torch.bfloat16) if norm_out is None else norm_out
    _add_out_and_mix_norm_kernel[(m // 2,)](
        x,
        pending,
        x0,
        lam_r,
        lam_0,
        prev_stream,
        mixed,
        n1,
        mixed,
        NEXT_LAYER=layer,
        WRITE_GATE=False,
        EPS=1.0e-6,
        BR=2,
        num_warps=2,
        enable_fp_fusion=True,
    )
    return mixed, n1


def id_add_and_norm(x: torch.Tensor, delta: torch.Tensor, norm_out: torch.Tensor = None):
    m = x.shape[0]
    assert m % 4 == 0 and x.is_contiguous() and delta.is_contiguous()
    out_f32 = torch.empty((m, 512), device=x.device, dtype=torch.bfloat16)
    norm_bf16 = norm_out if norm_out is not None else torch.empty((m, 512), device=x.device, dtype=torch.bfloat16)
    _add_and_norm_kernel[(m // 2,)](x, delta, out_f32, norm_bf16, out_f32, out_f32, out_f32, SCALE_AUX=0.0, FLOOR_AUX=0.0, EPS=1.0e-6, BR=2, HAS_XX=False, PACK_MODE=0, num_warps=4, enable_fp_fusion=True)
    return out_f32, norm_bf16


def id_add_and_norm_ro(x: torch.Tensor, delta: torch.Tensor, ro_eps: float = 1.1920928955078125e-7):
    m = x.shape[0]
    assert m % 4 == 0 and x.is_contiguous() and delta.is_contiguous()
    out_f32 = torch.empty((m, 512), device=x.device, dtype=torch.bfloat16)
    norm_bf16 = torch.empty((m, 512), device=x.device, dtype=torch.bfloat16)
    sq = torch.empty((m, 1), device=x.device, dtype=torch.float32)
    inv = torch.empty((m, 1), device=x.device, dtype=torch.float32)
    steps = torch.empty((m, 1), device=x.device, dtype=torch.float32)
    _add_and_norm_fused_sq_kernel[(m // 2,)](
        x,
        delta,
        out_f32,
        norm_bf16,
        sq,
        inv,
        steps,
        EPS=1.0e-6,
        RO_EPS=ro_eps,
        BR=2,
        num_warps=4,
        enable_fp_fusion=True,
    )
    return out_f32, norm_bf16, (sq, inv, steps)


@gluon.jit
def _qkv_id_epilogue_pair_head(
    q_bf,
    k_bf,
    v_bf,
    z_gate,
    VE,
    GateOut,
    Cos,
    Sin,
    QW,
    KW,
    VW,
    QueryInv,
    KeyInv,
    head,
    row,
    t0,
    SLOT,
    HAS_VE: gl.constexpr,
    QUERY_ACTIVE: gl.constexpr,
    B: gl.constexpr,
    T: gl.constexpr,
    EPS: gl.constexpr,
    BM: gl.constexpr,
):
    q0_b, q1_b = gl.split(gl.permute(gl.reshape(q_bf, [BM, 2, 32]), (0, 2, 1)))
    k0_b, k1_b = gl.split(gl.permute(gl.reshape(k_bf, [BM, 2, 32]), (0, 2, 1)))
    q0, q1 = q0_b.to(gl.float32), q1_b.to(gl.float32)
    k0, k1 = k0_b.to(gl.float32), k1_b.to(gl.float32)

    h_lay: gl.constexpr = q0.type.layout
    rm = gl.arange(0, BM, gl.SliceLayout(1, h_lay))
    rc = gl.arange(0, 32, gl.SliceLayout(0, h_lay))
    tt = t0 + rm
    c = gl.load(Cos + tt[:, None] * 32 + rc[None, :]).to(gl.float32)
    sn = gl.load(Sin + tt[:, None] * 32 + rc[None, :]).to(gl.float32)

    qr0 = q0 * c + q1 * sn
    qr1 = q1 * c - q0 * sn
    kr0 = k0 * c + k1 * sn
    kr1 = k1 * c - k0 * sn
    qi = gl.rsqrt(gl.sum(qr0 * qr0 + qr1 * qr1, axis=1) * (1.0 / 64.0) + EPS)
    ki = gl.rsqrt(gl.sum(kr0 * kr0 + kr1 * kr1, axis=1) * (1.0 / 64.0) + EPS)

    bh = row * 8 + head
    out_base = ((SLOT * (B * 8) + bh).to(gl.int64) * T + tt[:, None]) * 64
    gl.store(QW + out_base + rc[None, :], (qr0 * qi[:, None]).to(gl.bfloat16))
    gl.store(QW + out_base + 32 + rc[None, :], (qr1 * qi[:, None]).to(gl.bfloat16))
    gl.store(KW + out_base + rc[None, :], (kr0 * ki[:, None]).to(gl.bfloat16))
    gl.store(KW + out_base + 32 + rc[None, :], (kr1 * ki[:, None]).to(gl.bfloat16))

    v0_b, v1_b = gl.split(gl.permute(gl.reshape(v_bf, [BM, 2, 32]), (0, 2, 1)))
    if HAS_VE:
        z_h = gl.convert_layout(z_gate, gl.SliceLayout(1, h_lay))
        z_bf = z_h.to(gl.bfloat16)
        row_tok = (row * T + tt).to(gl.int64)
        gl.store(GateOut + row_tok * 8 + head, z_bf)
        g = (2.0 / (1.0 + gl.exp2(-z_bf.to(gl.float32) * 1.4426950408889634))).to(gl.bfloat16).to(gl.float32)
        ve_base = row_tok[:, None] * 512 + head * 64
        ve0 = gl.load(VE + ve_base + rc[None, :]).to(gl.float32)
        ve1 = gl.load(VE + ve_base + 32 + rc[None, :]).to(gl.float32)
        v0_out = (v0_b.to(gl.float32) + g[:, None] * ve0).to(gl.bfloat16)
        v1_out = (v1_b.to(gl.float32) + g[:, None] * ve1).to(gl.bfloat16)
    else:
        v0_out, v1_out = v0_b, v1_b
    gl.store(VW + out_base + rc[None, :], v0_out)
    gl.store(VW + out_base + 32 + rc[None, :], v1_out)

    stat_off = (SLOT * (B * 8) + bh).to(gl.int64) * T + tt
    gl.store(KeyInv + stat_off, ki)
    if QUERY_ACTIVE:
        gl.store(QueryInv + stat_off, qi)


@gluon.jit
def _qkv_id_1h_s3_pair_kernel(
    x_desc,
    wq_desc,
    wk_desc,
    wv_desc,
    VE,
    WGate,
    GateOut,
    Cos,
    Sin,
    QW,
    KW,
    VW,
    QueryInv,
    KeyInv,
    SLOT,
    HAS_VE: gl.constexpr,
    QUERY_ACTIVE: gl.constexpr,
    B: gl.constexpr,
    T: gl.constexpr,
    EPS: gl.constexpr,
):
    """Identity 1-head/CTA STAGES=3 warpgroup_mma_wait(3) with SMEM epilogue reuse and exact pair_lay reduction."""
    BM: gl.constexpr = 64
    BK: gl.constexpr = 64
    KS: gl.constexpr = 8
    STAGES: gl.constexpr = 3
    pid0 = gl.program_id(0)
    head = gl.program_id(1)
    tiles_per_row: gl.constexpr = T // BM
    row = pid0 // tiles_per_row
    t0 = (pid0 % tiles_per_row) * BM
    m0 = pid0 * BM

    x_sm = gl.allocate_shared_memory(gl.bfloat16, [STAGES, BM, BK], x_desc.layout)
    wq_sm = gl.allocate_shared_memory(gl.bfloat16, [STAGES, 64, 64], wq_desc.layout)
    wk_sm = gl.allocate_shared_memory(gl.bfloat16, [STAGES, 64, 64], wk_desc.layout)
    wv_sm = gl.allocate_shared_memory(gl.bfloat16, [STAGES, 64, 64], wv_desc.layout)
    bar = gl.allocate_shared_memory(gl.int64, [STAGES, 1], mbarrier.MBarrierLayout())
    nbytes: gl.constexpr = 4 * 64 * BK * 2
    hq0 = head * 64

    for s in gl.static_range(STAGES):
        mbarrier.init(bar.index(s), count=1)
        mbarrier.expect(bar.index(s), nbytes)
        tma.async_copy_global_to_shared(x_desc, [m0, s * BK], bar.index(s), x_sm.index(s))
        tma.async_copy_global_to_shared(wq_desc, [s * BK, hq0], bar.index(s), wq_sm.index(s))
        tma.async_copy_global_to_shared(wk_desc, [s * BK, hq0], bar.index(s), wk_sm.index(s))
        tma.async_copy_global_to_shared(wv_desc, [s * BK, hq0], bar.index(s), wv_sm.index(s))

    mma_lay: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 64, 16])
    pair_lay: gl.constexpr = gl.BlockedLayout([1, 2], [4, 8], [4, 1], [1, 0])

    acc_q = gl.zeros([BM, 64], gl.float32, mma_lay)
    acc_k = gl.zeros([BM, 64], gl.float32, mma_lay)
    acc_v = gl.zeros([BM, 64], gl.float32, mma_lay)

    mbarrier.wait(bar.index(0), 0)
    z_gate = gl.zeros([BM], gl.float32, gl.SliceLayout(1, pair_lay))
    if HAS_VE:
        x_first, _ = gl.split(
            gl.permute(gl.reshape(x_sm.index(0).load(pair_lay).to(gl.float32), [BM, 2, 32]), (0, 2, 1))
        )
        col32 = gl.arange(0, 32, gl.SliceLayout(0, x_first.type.layout))
        wg = gl.load(WGate + col32 * 8 + head).to(gl.float32)
        z_gate = gl.sum(x_first * wg[None, :], axis=1)

    x0 = x_sm.index(0)
    acc_q = warpgroup_mma(x0, wq_sm.index(0), acc_q, use_acc=False, is_async=True)
    acc_k = warpgroup_mma(x0, wk_sm.index(0), acc_k, use_acc=False, is_async=True)
    acc_v = warpgroup_mma(x0, wv_sm.index(0), acc_v, use_acc=False, is_async=True)

    for k in gl.static_range(1, KS):
        s = k % STAGES
        mbarrier.wait(bar.index(s), (k // STAGES) & 1)
        xs = x_sm.index(s)
        acc_q = warpgroup_mma(xs, wq_sm.index(s), acc_q, is_async=True)
        acc_k = warpgroup_mma(xs, wk_sm.index(s), acc_k, is_async=True)
        acc_v = warpgroup_mma(xs, wv_sm.index(s), acc_v, is_async=True)
        acc_q, acc_k, acc_v = warpgroup_mma_wait(3, deps=[acc_q, acc_k, acc_v])
        nxt = k + STAGES - 1
        if nxt < KS:
            ps = (k - 1) % STAGES
            gl.thread_barrier()
            mbarrier.expect(bar.index(ps), nbytes)
            k0 = nxt * BK
            tma.async_copy_global_to_shared(x_desc, [m0, k0], bar.index(ps), x_sm.index(ps))
            tma.async_copy_global_to_shared(wq_desc, [k0, hq0], bar.index(ps), wq_sm.index(ps))
            tma.async_copy_global_to_shared(wk_desc, [k0, hq0], bar.index(ps), wk_sm.index(ps))
            tma.async_copy_global_to_shared(wv_desc, [k0, hq0], bar.index(ps), wv_sm.index(ps))

    acc_q, acc_k, acc_v = warpgroup_mma_wait(0, deps=[acc_q, acc_k, acc_v])
    for s in gl.static_range(STAGES):
        mbarrier.invalidate(bar.index(s))

    gl.thread_barrier()
    wq_sm.index(0).store(acc_q.to(gl.bfloat16))
    wk_sm.index(0).store(acc_k.to(gl.bfloat16))
    wv_sm.index(0).store(acc_v.to(gl.bfloat16))
    gl.thread_barrier()
    q_p = wq_sm.index(0).load(pair_lay)
    k_p = wk_sm.index(0).load(pair_lay)
    v_p = wv_sm.index(0).load(pair_lay)

    _qkv_id_epilogue_pair_head(
        q_p,
        k_p,
        v_p,
        z_gate,
        VE,
        GateOut,
        Cos,
        Sin,
        QW,
        KW,
        VW,
        QueryInv,
        KeyInv,
        head,
        row,
        t0,
        SLOT,
        HAS_VE,
        QUERY_ACTIVE,
        B,
        T,
        EPS,
        BM,
    )


@gluon.jit
def _qkv_id_2h_s2_kernel(
    x_desc,
    wq_desc,
    wk_desc,
    wv_desc,
    VE,
    WGate,
    GateOut,
    Cos,
    Sin,
    QW,
    KW,
    VW,
    QueryInv,
    KeyInv,
    SLOT,
    HAS_VE: gl.constexpr,
    QUERY_ACTIVE: gl.constexpr,
    B: gl.constexpr,
    T: gl.constexpr,
    EPS: gl.constexpr,
):
    """Identity 2-head/CTA (BN=128 m64n128k16 WGMMA), STAGES=2 pipelined (112 KB, 2 CTAs/SM), exact pair_lay norm."""
    BM: gl.constexpr = 64
    BN: gl.constexpr = 128
    BK: gl.constexpr = 64
    KS: gl.constexpr = 8
    STAGES: gl.constexpr = 2
    pid0 = gl.program_id(0)
    h0 = gl.program_id(1) * 2
    tiles_per_row: gl.constexpr = T // BM
    row = pid0 // tiles_per_row
    t0 = (pid0 % tiles_per_row) * BM
    m0 = pid0 * BM

    x_sm = gl.allocate_shared_memory(gl.bfloat16, [STAGES, BM, BK], x_desc.layout)
    wq_sm = gl.allocate_shared_memory(gl.bfloat16, [STAGES, BK, BN], wq_desc.layout)
    wk_sm = gl.allocate_shared_memory(gl.bfloat16, [STAGES, BK, BN], wk_desc.layout)
    wv_sm = gl.allocate_shared_memory(gl.bfloat16, [STAGES, BK, BN], wv_desc.layout)
    bar = gl.allocate_shared_memory(gl.int64, [STAGES, 1], mbarrier.MBarrierLayout())
    nbytes: gl.constexpr = (BM + 3 * BN) * BK * 2
    hc0 = h0 * 64

    for s in gl.static_range(STAGES):
        mbarrier.init(bar.index(s), count=1)
        mbarrier.expect(bar.index(s), nbytes)
        tma.async_copy_global_to_shared(x_desc, [m0, s * BK], bar.index(s), x_sm.index(s))
        tma.async_copy_global_to_shared(wq_desc, [s * BK, hc0], bar.index(s), wq_sm.index(s))
        tma.async_copy_global_to_shared(wk_desc, [s * BK, hc0], bar.index(s), wk_sm.index(s))
        tma.async_copy_global_to_shared(wv_desc, [s * BK, hc0], bar.index(s), wv_sm.index(s))

    mma_lay: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, BN, 16])
    pair2_lay: gl.constexpr = gl.BlockedLayout([1, 4], [4, 8], [4, 1], [1, 0])
    pair1_lay: gl.constexpr = gl.BlockedLayout([1, 2], [4, 8], [4, 1], [1, 0])

    acc_q = gl.zeros([BM, BN], gl.float32, mma_lay)
    acc_k = gl.zeros([BM, BN], gl.float32, mma_lay)
    acc_v = gl.zeros([BM, BN], gl.float32, mma_lay)

    mbarrier.wait(bar.index(0), 0)
    z_a = gl.zeros([BM], gl.float32, gl.SliceLayout(1, pair1_lay))
    z_b = z_a
    if HAS_VE:
        x_first, _ = gl.split(
            gl.permute(gl.reshape(x_sm.index(0).load(pair1_lay).to(gl.float32), [BM, 2, 32]), (0, 2, 1))
        )
        col32 = gl.arange(0, 32, gl.SliceLayout(0, x_first.type.layout))
        wga = gl.load(WGate + col32 * 8 + h0).to(gl.float32)
        wgb = gl.load(WGate + col32 * 8 + (h0 + 1)).to(gl.float32)
        z_a = gl.sum(x_first * wga[None, :], axis=1)
        z_b = gl.sum(x_first * wgb[None, :], axis=1)

    xs0 = x_sm.index(0)
    acc_q = warpgroup_mma(xs0, wq_sm.index(0), acc_q, use_acc=False, is_async=True)
    acc_k = warpgroup_mma(xs0, wk_sm.index(0), acc_k, use_acc=False, is_async=True)
    acc_v = warpgroup_mma(xs0, wv_sm.index(0), acc_v, use_acc=False, is_async=True)
    for k in gl.static_range(1, KS):
        s = k & 1
        prev = s ^ 1
        mbarrier.wait(bar.index(s), (k >> 1) & 1)
        xs = x_sm.index(s)
        acc_q = warpgroup_mma(xs, wq_sm.index(s), acc_q, use_acc=True, is_async=True)
        acc_k = warpgroup_mma(xs, wk_sm.index(s), acc_k, use_acc=True, is_async=True)
        acc_v = warpgroup_mma(xs, wv_sm.index(s), acc_v, use_acc=True, is_async=True)
        acc_q, acc_k, acc_v = warpgroup_mma_wait(3, deps=[acc_q, acc_k, acc_v])
        nxt = k + 1
        if nxt < KS:
            gl.thread_barrier()
            mbarrier.expect(bar.index(prev), nbytes)
            k0 = nxt * BK
            tma.async_copy_global_to_shared(x_desc, [m0, k0], bar.index(prev), x_sm.index(prev))
            tma.async_copy_global_to_shared(wq_desc, [k0, hc0], bar.index(prev), wq_sm.index(prev))
            tma.async_copy_global_to_shared(wk_desc, [k0, hc0], bar.index(prev), wk_sm.index(prev))
            tma.async_copy_global_to_shared(wv_desc, [k0, hc0], bar.index(prev), wv_sm.index(prev))
    acc_q, acc_k, acc_v = warpgroup_mma_wait(0, deps=[acc_q, acc_k, acc_v])

    for s in gl.static_range(STAGES):
        mbarrier.invalidate(bar.index(s))

    gl.thread_barrier()
    ep_sm_l: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BM, BN], gl.bfloat16)
    q_sm = wq_sm.index(0)._reinterpret(gl.bfloat16, [BM, BN], ep_sm_l)
    k_sm = wk_sm.index(0)._reinterpret(gl.bfloat16, [BM, BN], ep_sm_l)
    v_sm = wv_sm.index(0)._reinterpret(gl.bfloat16, [BM, BN], ep_sm_l)
    q_sm.store(acc_q.to(gl.bfloat16))
    k_sm.store(acc_k.to(gl.bfloat16))
    v_sm.store(acc_v.to(gl.bfloat16))
    gl.thread_barrier()
    q_a, q_b = gl.split(gl.permute(gl.reshape(q_sm.load(pair2_lay), [BM, 2, 64]), (0, 2, 1)))
    k_a, k_b = gl.split(gl.permute(gl.reshape(k_sm.load(pair2_lay), [BM, 2, 64]), (0, 2, 1)))
    v_a, v_b = gl.split(gl.permute(gl.reshape(v_sm.load(pair2_lay), [BM, 2, 64]), (0, 2, 1)))

    _qkv_id_epilogue_pair_head(
        q_a,
        k_a,
        v_a,
        z_a,
        VE,
        GateOut,
        Cos,
        Sin,
        QW,
        KW,
        VW,
        QueryInv,
        KeyInv,
        h0,
        row,
        t0,
        SLOT,
        HAS_VE,
        QUERY_ACTIVE,
        B,
        T,
        EPS,
        BM,
    )
    _qkv_id_epilogue_pair_head(
        q_b,
        k_b,
        v_b,
        z_b,
        VE,
        GateOut,
        Cos,
        Sin,
        QW,
        KW,
        VW,
        QueryInv,
        KeyInv,
        h0 + 1,
        row,
        t0,
        SLOT,
        HAS_VE,
        QUERY_ACTIVE,
        B,
        T,
        EPS,
        BM,
    )


def id_qkv_proj_prep_slot(
    n1: torch.Tensor,
    wq: torch.Tensor,
    wk: torch.Tensor,
    wv: torch.Tensor,
    ve,
    w_gate,
    cos: torch.Tensor,
    sin: torch.Tensor,
    q_all: torch.Tensor,
    k_all: torch.Tensor,
    v_all: torch.Tensor,
    query_inv: torch.Tensor,
    key_inv: torch.Tensor,
    slot: int,
    b: int,
    t: int,
    need_q: bool,
):
    has_ve = ve is not None
    assert n1.is_contiguous() and wq.is_contiguous() and wk.is_contiguous() and wv.is_contiguous() and t % 64 == 0
    lay64 = gl.NVMMASharedLayout.get_default_for([64, 64], gl.bfloat16)
    x_desc = TensorDescriptor.from_tensor(n1, [64, 64], lay64)
    gate_out = torch.empty((b * t, 8), device=n1.device, dtype=torch.bfloat16) if has_ve else n1
    if b * t >= 4096:
        lay128 = gl.NVMMASharedLayout.get_default_for([64, 128], gl.bfloat16)
        wq_desc = TensorDescriptor.from_tensor(wq, [64, 128], lay128)
        wk_desc = TensorDescriptor.from_tensor(wk, [64, 128], lay128)
        wv_desc = TensorDescriptor.from_tensor(wv, [64, 128], lay128)
        _qkv_id_2h_s2_kernel[(b * (t // 64), 4)](
            x_desc,
            wq_desc,
            wk_desc,
            wv_desc,
            ve if has_ve else n1,
            w_gate if has_ve else n1,
            gate_out,
            cos,
            sin,
            q_all,
            k_all,
            v_all,
            query_inv,
            key_inv,
            SLOT=slot,
            HAS_VE=has_ve,
            QUERY_ACTIVE=need_q,
            B=b,
            T=t,
            EPS=1.0e-6,
            num_warps=4,
        )
    else:
        wq_desc = TensorDescriptor.from_tensor(wq, [64, 64], lay64)
        wk_desc = TensorDescriptor.from_tensor(wk, [64, 64], lay64)
        wv_desc = TensorDescriptor.from_tensor(wv, [64, 64], lay64)
        _qkv_id_1h_s3_pair_kernel[(b * (t // 64), 8)](
            x_desc,
            wq_desc,
            wk_desc,
            wv_desc,
            ve if has_ve else n1,
            w_gate if has_ve else n1,
            gate_out,
            cos,
            sin,
            q_all,
            k_all,
            v_all,
            query_inv,
            key_inv,
            SLOT=slot,
            HAS_VE=has_ve,
            QUERY_ACTIVE=need_q,
            B=b,
            T=t,
            EPS=1.0e-6,
            num_warps=4,
        )
    return gate_out if has_ve else None



@gluon.jit
def _word_proj_bn128_k(
    x_desc, w_desc, Hid, Act,
    M: gl.constexpr, N: gl.constexpr, K: gl.constexpr,
    BM: gl.constexpr, BN: gl.constexpr, BK: gl.constexpr,
    STAGES: gl.constexpr, WordCount,
    HID_FP8: gl.constexpr = False, HAS_ACT: gl.constexpr = True, SAVE_HID: gl.constexpr = True,
):
    KS: gl.constexpr = K // BK
    NN: gl.constexpr = N // BN
    pid = gl.program_id(0)
    pm = pid // NN
    pn = pid % NN
    m0 = pm * BM
    n0 = pn * BN
    cnt = gl.load(WordCount).to(gl.int32)
    if m0 >= cnt:
        return
    x_sm = gl.allocate_shared_memory(gl.bfloat16, [STAGES, BM, BK], x_desc.layout)
    w_sm = gl.allocate_shared_memory(gl.bfloat16, [STAGES, BN, BK], w_desc.layout)
    bar = gl.allocate_shared_memory(gl.int64, [STAGES, 1], mbarrier.MBarrierLayout())
    nbytes: gl.constexpr = (BM + BN) * BK * 2
    for s in gl.static_range(STAGES):
        mbarrier.init(bar.index(s), count=1)
        mbarrier.expect(bar.index(s), nbytes)
        tma.async_copy_global_to_shared(x_desc, [m0, s * BK], bar.index(s), x_sm.index(s))
        tma.async_copy_global_to_shared(w_desc, [n0, s * BK], bar.index(s), w_sm.index(s))
    mma_lay: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, BN, 16])
    acc = gl.zeros([BM, BN], gl.float32, mma_lay)
    mbarrier.wait(bar.index(0), 0)
    acc = warpgroup_mma(x_sm.index(0), w_sm.index(0).permute((1, 0)), acc, use_acc=False, is_async=True)
    for k in gl.static_range(1, KS):
        s = k % STAGES
        ps = (k - 1) % STAGES
        mbarrier.wait(bar.index(s), (k // STAGES) & 1)
        acc = warpgroup_mma(x_sm.index(s), w_sm.index(s).permute((1, 0)), acc, is_async=True)
        acc = warpgroup_mma_wait(1, deps=[acc])
        nxt = k - 1 + STAGES
        if nxt < KS:
            gl.thread_barrier()
            mbarrier.expect(bar.index(ps), nbytes)
            tma.async_copy_global_to_shared(x_desc, [m0, nxt * BK], bar.index(ps), x_sm.index(ps))
            tma.async_copy_global_to_shared(w_desc, [n0, nxt * BK], bar.index(ps), w_sm.index(ps))
    acc = warpgroup_mma_wait(0, deps=[acc])
    for s in gl.static_range(STAGES):
        mbarrier.invalidate(bar.index(s))
    st_lay: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [4, 1], [1, 0])
    gl.thread_barrier()
    ep_sm_l: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BM, BN], gl.bfloat16)
    ep_sm = w_sm._reinterpret(gl.bfloat16, [(STAGES * BK) // BM, BM, BN], ep_sm_l).index(0)
    ep_sm.store(acc.to(gl.bfloat16))
    gl.thread_barrier()
    hid_st = ep_sm.load(st_lay)
    rm = m0 + gl.arange(0, BM, gl.SliceLayout(1, st_lay))
    rn = n0 + gl.arange(0, BN, gl.SliceLayout(0, st_lay))
    valid = rm < cnt
    off = rm[:, None].to(gl.int64) * N + rn[None, :].to(gl.int64)
    if HID_FP8:
        u = gl.where(valid[:, None], hid_st.to(gl.float32), 0.0)
        if SAVE_HID:
            gl.store(Hid + off, u.to(gl.float8e4nv), eviction_policy="evict_first")
        if HAS_ACT:
            rect = gl.maximum(u, 0.0)
            gl.store(Act + off, (rect * rect).to(gl.bfloat16), eviction_policy="evict_last")
    else:
        if SAVE_HID:
            gl.store(Hid + off, gl.where(valid[:, None], hid_st, gl.zeros([BM, BN], gl.bfloat16, st_lay)), eviction_policy="evict_first")
        if HAS_ACT:
            u = gl.where(valid[:, None], hid_st.to(gl.float32), 0.0)
            rect = gl.maximum(u, 0.0)
            gl.store(Act + off, (rect * rect).to(gl.bfloat16), eviction_policy="evict_last")


def _word_projection(x, weight, out, active, count, start, bm, bn, save_hid: bool = True):
    m, k = x.shape
    n = weight.shape[0]
    bk = 64
    assert start == 0 and m % 64 == 0 and n % 128 == 0
    bm2, bn2 = 64, 128
    xd = TensorDescriptor.from_tensor(x, [bm2, bk], gl.NVMMASharedLayout.get_default_for([bm2, bk], gl.bfloat16))
    wd = TensorDescriptor.from_tensor(weight, [bn2, bk], gl.NVMMASharedLayout.get_default_for([bn2, bk], gl.bfloat16))
    _word_proj_bn128_k[((m // bm2) * (n // bn2),)](
        xd, wd, out, (active if active is not None else out), m, n, k, bm2, bn2, bk, 3, count,
        HID_FP8=(out.dtype == torch.float8_e4m3fn), HAS_ACT=(active is not None), SAVE_HID=save_hid, num_warps=4
    )


def word_mlp_forward(inputs, reader, writer, hidden, active, count, save_hid: bool = True):
    delta = torch.empty_like(inputs)
    _word_projection(inputs, reader, hidden, active, count, 0, 64, 64, save_hid=save_hid)
    _word_projection(active, writer, delta, None, count, 0, 64, 64, save_hid=True)
    return delta





@triton.jit
def _make_plan(Ids, Plan, BS: tl.constexpr, RS: tl.constexpr, PS: tl.constexpr, REAL: tl.constexpr, N: tl.constexpr):
    batch = tl.program_id(0)
    pos = tl.arange(0, N)
    ids = tl.load(Ids + batch * BS + (pos // 2048) * RS + pos % 2048, mask=pos < REAL, other=4096).to(tl.int32)
    sorted_keys = tl.sort(ids * N + pos, descending=False)
    sorted_pos = sorted_keys % N
    word = sorted_keys // N
    prev = tl.gather(word, tl.maximum(pos - 1, 0), 0)
    first = (pos == 0) | (word != prev)
    slot = tl.cumsum(first.to(tl.int32), 0) - 1
    record = Plan + batch * PS
    tl.store(record + pos, sorted_pos.to(tl.int16), mask=pos < REAL)
    tl.store(record + REAL + slot, sorted_pos.to(tl.int16), mask=first & (pos < REAL))
    tl.store(record + 2 * REAL + sorted_pos, slot.to(tl.int16), mask=pos < REAL)
    tl.store(record + 3 * REAL, tl.sum((first & (pos < REAL)).to(tl.int32), 0).to(tl.int16))


def plans(ids, out=None):
    batches, rows, length = ids.shape
    assert 2 <= rows <= 8 and length == 2048 and ids.stride(-1) == 1
    if out is None:
        out = torch.empty((batches, 4, (rows * length)), device=ids.device, dtype=torch.int16)
    assert out.shape[1] == 4
    _make_plan[(batches,)](ids, out, ids.stride(0), ids.stride(1), out.stride(0), rows * length, triton.next_power_of_2(rows * length), num_warps=16 if rows > 4 else 8)
    return out





@gluon.jit
def _attn_proj_add_norm_nw16_s3_k(
    x_desc, w_desc,
    Blk, MidOut, NormOut, XxOut, AuxScalar, V8Buf,
    M: gl.constexpr,
    BM: gl.constexpr, BK: gl.constexpr,
    STAGES: gl.constexpr, NW: gl.constexpr, WN: gl.constexpr,
    EPS: gl.constexpr,
    HAS_XX: gl.constexpr = True,
    PACK_MODE: gl.constexpr = 0,
    SCALE_AUX: gl.constexpr = 0.0,
    FLOOR_AUX: gl.constexpr = 0.0,
    K_IN: gl.constexpr = 512,
):
    """1-pass full N=512 Hopper TMA WGMMA (warps_per_cta=[4, 4], 4 warpgroups, 216KB SMEM, r=90 sp=0)
    fused with residual add + RMSNorm + optional xx/v8/aux packing. Zero attn_out HBM traffic."""
    KS: gl.constexpr = K_IN // BK
    pid = gl.program_id(0)
    m0 = pid * BM

    w_lay: gl.constexpr = gl.NVMMASharedLayout.get_default_for([512, BK], gl.bfloat16)
    x_sm = gl.allocate_shared_memory(gl.bfloat16, [STAGES, BM, BK], x_desc.layout)
    w_sm = gl.allocate_shared_memory(gl.bfloat16, [STAGES, 512, BK], w_lay)
    bar = gl.allocate_shared_memory(gl.int64, [STAGES, 1], mbarrier.MBarrierLayout())
    nbytes: gl.constexpr = (BM + 512) * BK * 2

    for s in gl.static_range(STAGES):
        mbarrier.init(bar.index(s), count=1)
        mbarrier.expect(bar.index(s), nbytes)
        tma.async_copy_global_to_shared(x_desc, [m0, s * BK], bar.index(s), x_sm.index(s))
        tma.async_copy_global_to_shared(w_desc, [0, s * BK], bar.index(s), w_sm.index(s).slice(0, 256))
        tma.async_copy_global_to_shared(w_desc, [256, s * BK], bar.index(s), w_sm.index(s).slice(256, 256))

    BN_INST: gl.constexpr = 512 // WN
    mma_lay: gl.constexpr = gl.NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=[4, WN], instr_shape=[16, BN_INST, 16]
    )
    acc = gl.zeros([BM, 512], gl.float32, mma_lay)
    mbarrier.wait(bar.index(0), 0)
    acc = warpgroup_mma(x_sm.index(0), w_sm.index(0).permute((1, 0)), acc, use_acc=False, is_async=True)

    for k in gl.static_range(1, KS):
        s = k % STAGES
        ps = (k - 1) % STAGES
        mbarrier.wait(bar.index(s), (k // STAGES) & 1)
        acc = warpgroup_mma(x_sm.index(s), w_sm.index(s).permute((1, 0)), acc, is_async=True)
        acc = warpgroup_mma_wait(1, deps=[acc])
        nxt = k - 1 + STAGES
        if nxt < KS:
            gl.thread_barrier()
            mbarrier.expect(bar.index(ps), nbytes)
            tma.async_copy_global_to_shared(x_desc, [m0, nxt * BK], bar.index(ps), x_sm.index(ps))
            tma.async_copy_global_to_shared(w_desc, [0, nxt * BK], bar.index(ps), w_sm.index(ps).slice(0, 256))
            tma.async_copy_global_to_shared(w_desc, [256, nxt * BK], bar.index(ps), w_sm.index(ps).slice(256, 256))

    acc = warpgroup_mma_wait(0, deps=[acc])
    for s in gl.static_range(STAGES):
        mbarrier.invalidate(bar.index(s))

    gl.thread_barrier()
    ep_l: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BM, 512], gl.bfloat16)
    ep_sm = w_sm._reinterpret(gl.bfloat16, [(STAGES * BK) // BM, BM, 512], ep_l).index(0)
    ep_sm.store(acc.to(gl.bfloat16))
    gl.thread_barrier()

    CHUNK_R: gl.constexpr = NW
    row_lay: gl.constexpr = gl.BlockedLayout([1, 8], [1, 32], [NW, 1], [1, 0])
    rm = gl.arange(0, CHUNK_R, gl.SliceLayout(1, row_lay))
    cm = gl.arange(0, 512, gl.SliceLayout(0, row_lay))

    for c in gl.static_range(BM // CHUNK_R):
        rows = m0 + c * CHUNK_R + rm
        row64 = rows[:, None].to(gl.int64)
        off = row64 * 512 + cm[None, :]
        delta = ep_sm.slice(c * CHUNK_R, CHUNK_R).load(row_lay).to(gl.float32)
        out = gl.load(Blk + off, eviction_policy="evict_first").to(gl.float32) + delta
        out_bf = out.to(gl.bfloat16)
        gl.store(MidOut + off, out_bf, eviction_policy="evict_first")
        ss = gl.sum(out * out, 1)
        if HAS_XX:
            gl.store(XxOut + rows, gl.maximum(ss, 1.0e-20))
        if PACK_MODE == 5:
            gl.store(V8Buf + row64 * 1024 + cm[None, :], out_bf, eviction_policy="evict_first")
            sgn5 = 1.0 - 2.0 * ((rows ^ (rows >> 2)) & 1)
            gl.store(AuxScalar + rows, gl.maximum(gl.sqrt(ss) * SCALE_AUX, FLOOR_AUX) * sgn5 * 0.35)
        elif PACK_MODE == 6:
            gl.store(V8Buf + row64 * 1024 + cm[None, :], out_bf, eviction_policy="evict_first")
            sgn6 = 1.0 - 2.0 * ((rows ^ (rows >> 1) ^ (rows >> 2)) & 1)
            gl.store(AuxScalar + rows, gl.maximum(gl.sqrt(ss) * SCALE_AUX, FLOOR_AUX) * sgn6)
        elif PACK_MODE == 7:
            gl.store(V8Buf + row64 * 1024 + 512 + cm[None, :], out_bf, eviction_policy="evict_first")
        inv = gl.rsqrt(ss * (1.0 / 512.0) + EPS)
        gl.store(NormOut + off, (out * inv[:, None]).to(gl.bfloat16), eviction_policy="evict_last")


def attn_proj_add_norm(
    y: torch.Tensor,
    writer: torch.Tensor,
    blk: torch.Tensor,
    norm_out: torch.Tensor,
    xx_out: torch.Tensor = None,
    out: torch.Tensor = None,
    pack_mode: int = 0,
    aux_scalar: torch.Tensor = None,
    v8_buf: torch.Tensor = None,
    scale_aux: float = 0.0,
    floor_aux: float = 0.0,
    k_in: int = 512,
):
    b, t, d = blk.shape
    m = b * t
    assert d == 512 and m % 64 == 0 and y.is_contiguous() and writer.is_contiguous() and blk.is_contiguous()
    mid = out if out is not None else torch.empty((b, t, d), device=blk.device, dtype=torch.bfloat16)
    x_desc = TensorDescriptor.from_tensor(
        y.view(m, 512), [64, 64], gl.NVMMASharedLayout.get_default_for([64, 64], gl.bfloat16)
    )
    w_desc = TensorDescriptor.from_tensor(
        writer, [256, 64], gl.NVMMASharedLayout.get_default_for([256, 64], gl.bfloat16)
    )
    _attn_proj_add_norm_nw16_s3_k[(m // 64,)](
        x_desc, w_desc, blk, mid, norm_out,
        (xx_out if xx_out is not None else norm_out),
        (aux_scalar if aux_scalar is not None else norm_out),
        (v8_buf if v8_buf is not None else norm_out),
        M=m, BM=64, BK=64, STAGES=min(3, k_in // 64), NW=16, WN=4,
        EPS=1.1920928955078125e-7,
        HAS_XX=(xx_out is not None),
        PACK_MODE=pack_mode,
        SCALE_AUX=scale_aux,
        FLOOR_AUX=floor_aux,
        K_IN=k_in,
        num_warps=16,
    )
    return mid


@gluon.jit
def _attn_proj_add_mix_norm_b4_k(
    x_desc, w_desc,
    Blk, LamR, PrevOut, BlkOut, XnOut, XnGate, GateSq,
    M: gl.constexpr,
    BM: gl.constexpr, BK: gl.constexpr,
    STAGES: gl.constexpr, NW: gl.constexpr, WN: gl.constexpr,
    EPS: gl.constexpr,
):
    """Fused B4 attn c_proj + add + mix(lam_r[5], no x0) + RMSNorm + xn_gate + gate_squares[2] (90r/0sp, err=0)."""
    KS: gl.constexpr = 512 // BK
    pid = gl.program_id(0)
    m0 = pid * BM
    w_lay: gl.constexpr = gl.NVMMASharedLayout.get_default_for([512, BK], gl.bfloat16)
    x_sm = gl.allocate_shared_memory(gl.bfloat16, [STAGES, BM, BK], x_desc.layout)
    w_sm = gl.allocate_shared_memory(gl.bfloat16, [STAGES, 512, BK], w_lay)
    bar = gl.allocate_shared_memory(gl.int64, [STAGES, 1], mbarrier.MBarrierLayout())
    nbytes: gl.constexpr = (BM + 512) * BK * 2
    for s in gl.static_range(STAGES):
        mbarrier.init(bar.index(s), count=1)
        mbarrier.expect(bar.index(s), nbytes)
        tma.async_copy_global_to_shared(x_desc, [m0, s * BK], bar.index(s), x_sm.index(s))
        tma.async_copy_global_to_shared(w_desc, [0, s * BK], bar.index(s), w_sm.index(s).slice(0, 256))
        tma.async_copy_global_to_shared(w_desc, [256, s * BK], bar.index(s), w_sm.index(s).slice(256, 256))
    BN_INST: gl.constexpr = 512 // WN
    mma_lay: gl.constexpr = gl.NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=[4, WN], instr_shape=[16, BN_INST, 16]
    )
    acc = gl.zeros([BM, 512], gl.float32, mma_lay)
    mbarrier.wait(bar.index(0), 0)
    acc = warpgroup_mma(x_sm.index(0), w_sm.index(0).permute((1, 0)), acc, use_acc=False, is_async=True)
    for k in gl.static_range(1, KS):
        s = k % STAGES
        ps = (k - 1) % STAGES
        mbarrier.wait(bar.index(s), (k // STAGES) & 1)
        acc = warpgroup_mma(x_sm.index(s), w_sm.index(s).permute((1, 0)), acc, is_async=True)
        acc = warpgroup_mma_wait(1, deps=[acc])
        nxt = k - 1 + STAGES
        if nxt < KS:
            gl.thread_barrier()
            mbarrier.expect(bar.index(ps), nbytes)
            tma.async_copy_global_to_shared(x_desc, [m0, nxt * BK], bar.index(ps), x_sm.index(ps))
            tma.async_copy_global_to_shared(w_desc, [0, nxt * BK], bar.index(ps), w_sm.index(ps).slice(0, 256))
            tma.async_copy_global_to_shared(w_desc, [256, nxt * BK], bar.index(ps), w_sm.index(ps).slice(256, 256))
    acc = warpgroup_mma_wait(0, deps=[acc])
    for s in gl.static_range(STAGES):
        mbarrier.invalidate(bar.index(s))
    gl.thread_barrier()
    ep_l: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BM, 512], gl.bfloat16)
    ep_sm = w_sm._reinterpret(gl.bfloat16, [(STAGES * BK) // BM, BM, 512], ep_l).index(0)
    ep_sm.store(acc.to(gl.bfloat16))
    gl.thread_barrier()
    CHUNK_R: gl.constexpr = NW
    row_lay: gl.constexpr = gl.BlockedLayout([1, 8], [1, 32], [NW, 1], [1, 0])
    rm = gl.arange(0, CHUNK_R, gl.SliceLayout(1, row_lay))
    cm = gl.arange(0, 512, gl.SliceLayout(0, row_lay))
    lr = gl.load(LamR + 5).to(gl.float32)
    for c in gl.static_range(BM // CHUNK_R):
        rows = m0 + c * CHUNK_R + rm
        row64 = rows[:, None].to(gl.int64)
        off = row64 * 512 + cm[None, :]
        delta = ep_sm.slice(c * CHUNK_R, CHUNK_R).load(row_lay).to(gl.float32)
        out = gl.load(Blk + off, eviction_policy="evict_first").to(gl.float32) + delta
        if gl.abs(lr) < 0.03125:
            gl.store(PrevOut + off, out.to(gl.bfloat16), eviction_policy="evict_first")
        blk_n = lr * out
        gl.store(BlkOut + off, blk_n.to(gl.bfloat16), eviction_policy="evict_first")
        ss = gl.sum(blk_n * blk_n, 1)
        sq = ss * (1.0 / 512.0)
        tail_sq = gl.sum(gl.where(cm[None, :] >= 32, blk_n * blk_n, 0.0), 1)
        gl.store(GateSq + rows, sq)
        gl.store(GateSq + M + rows, tail_sq)
        inv = gl.rsqrt(sq + EPS)
        xn = blk_n * inv[:, None]
        gl.store(XnOut + off, xn.to(gl.bfloat16), eviction_policy="evict_last")
        g_off = row64 * 32 + cm[None, :]
        gl.store(XnGate + g_off, xn, mask=cm[None, :] < 32)


def attn_proj_add_mix_norm_b4(
    y: torch.Tensor,
    writer: torch.Tensor,
    blk: torch.Tensor,
    lam_r: torch.Tensor,
    xn_out: torch.Tensor,
    gate_squares: torch.Tensor,
):
    b, t, d = blk.shape
    m = b * t
    assert d == 512 and m % 64 == 0 and y.is_contiguous() and writer.is_contiguous() and blk.is_contiguous()
    prev_out = torch.empty((b, t, d), device=blk.device, dtype=torch.bfloat16)
    blk_out = torch.empty((b, t, d), device=blk.device, dtype=torch.bfloat16)
    xn_gate = torch.empty((b, t, 32), device=blk.device, dtype=torch.float32)
    x_desc = TensorDescriptor.from_tensor(
        y.view(m, 512), [64, 64], gl.NVMMASharedLayout.get_default_for([64, 64], gl.bfloat16)
    )
    w_desc = TensorDescriptor.from_tensor(
        writer, [256, 64], gl.NVMMASharedLayout.get_default_for([256, 64], gl.bfloat16)
    )
    _attn_proj_add_mix_norm_b4_k[(m // 64,)](
        x_desc, w_desc, blk, lam_r, prev_out, blk_out, xn_out, xn_gate, gate_squares,
        M=m, BM=64, BK=64, STAGES=3, NW=16, WN=4, EPS=1.1920928955078125e-7, num_warps=16,
    )
    return prev_out, blk_out, xn_out, xn_gate
