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
def _qkv_vec16_1h_s3_kernel(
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
    QuerySq,
    SLOT,
    HAS_VE: gl.constexpr,
    QUERY_ACTIVE: gl.constexpr,
    IDENTITY: gl.constexpr,
    B: gl.constexpr,
    T: gl.constexpr,
    EPS: gl.constexpr,
    TokenIds=None,
):
    """1 head/CTA, STAGES=3 warpgroup_mma_wait(3) (96 KB, 2 CTAs/SM), 16B-vec epilogue reusing SMEM."""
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
    hk0 = hq0 if IDENTITY else 512 + head * 64
    hv0 = hq0 if IDENTITY else 1024 + head * 64

    for s in gl.static_range(STAGES):
        mbarrier.init(bar.index(s), count=1)
        mbarrier.expect(bar.index(s), nbytes)
        tma.async_copy_global_to_shared(x_desc, [m0, s * BK], bar.index(s), x_sm.index(s))
        tma.async_copy_global_to_shared(
            wq_desc, [s * BK, hq0] if IDENTITY else [hq0, s * BK], bar.index(s), wq_sm.index(s)
        )
        tma.async_copy_global_to_shared(
            wk_desc, [s * BK, hk0] if IDENTITY else [hk0, s * BK], bar.index(s), wk_sm.index(s)
        )
        tma.async_copy_global_to_shared(
            wv_desc, [s * BK, hv0] if IDENTITY else [hv0, s * BK], bar.index(s), wv_sm.index(s)
        )

    mma_lay: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 64, 16])
    vec16_lay: gl.constexpr = gl.BlockedLayout([1, 8], [8, 4], [4, 1], [1, 0])

    acc_q = gl.zeros([BM, 64], gl.float32, mma_lay)
    acc_k = gl.zeros([BM, 64], gl.float32, mma_lay)
    acc_v = gl.zeros([BM, 64], gl.float32, mma_lay)

    mbarrier.wait(bar.index(0), 0)
    z_gate = gl.zeros([BM], gl.float32, gl.SliceLayout(1, vec16_lay))
    if HAS_VE:
        x_first, _ = gl.split(
            gl.permute(gl.reshape(x_sm.index(0).load(vec16_lay).to(gl.float32), [BM, 2, 32]), (0, 2, 1))
        )
        col32 = gl.arange(0, 32, gl.SliceLayout(0, x_first.type.layout))
        wg = gl.load((WGate + col32 * 8 + head) if IDENTITY else (WGate + head * 32 + col32)).to(gl.float32)
        z_gate = gl.sum(x_first * wg[None, :], axis=1)

    x0 = x_sm.index(0)
    acc_q = warpgroup_mma(
        x0, wq_sm.index(0) if IDENTITY else wq_sm.index(0).permute((1, 0)), acc_q, use_acc=False, is_async=True
    )
    acc_k = warpgroup_mma(
        x0, wk_sm.index(0) if IDENTITY else wk_sm.index(0).permute((1, 0)), acc_k, use_acc=False, is_async=True
    )
    acc_v = warpgroup_mma(
        x0, wv_sm.index(0) if IDENTITY else wv_sm.index(0).permute((1, 0)), acc_v, use_acc=False, is_async=True
    )

    for k in gl.static_range(1, KS):
        s = k % STAGES
        mbarrier.wait(bar.index(s), (k // STAGES) & 1)
        xs = x_sm.index(s)
        acc_q = warpgroup_mma(xs, wq_sm.index(s) if IDENTITY else wq_sm.index(s).permute((1, 0)), acc_q, is_async=True)
        acc_k = warpgroup_mma(xs, wk_sm.index(s) if IDENTITY else wk_sm.index(s).permute((1, 0)), acc_k, is_async=True)
        acc_v = warpgroup_mma(xs, wv_sm.index(s) if IDENTITY else wv_sm.index(s).permute((1, 0)), acc_v, is_async=True)
        acc_q, acc_k, acc_v = warpgroup_mma_wait(3, deps=[acc_q, acc_k, acc_v])
        nxt = k + STAGES - 1
        if nxt < KS:
            ps = (k - 1) % STAGES
            gl.thread_barrier()
            mbarrier.expect(bar.index(ps), nbytes)
            k0 = nxt * BK
            tma.async_copy_global_to_shared(x_desc, [m0, k0], bar.index(ps), x_sm.index(ps))
            tma.async_copy_global_to_shared(
                wq_desc, [k0, hq0] if IDENTITY else [hq0, k0], bar.index(ps), wq_sm.index(ps)
            )
            tma.async_copy_global_to_shared(
                wk_desc, [k0, hk0] if IDENTITY else [hk0, k0], bar.index(ps), wk_sm.index(ps)
            )
            tma.async_copy_global_to_shared(
                wv_desc, [k0, hv0] if IDENTITY else [hv0, k0], bar.index(ps), wv_sm.index(ps)
            )

    acc_q, acc_k, acc_v = warpgroup_mma_wait(0, deps=[acc_q, acc_k, acc_v])
    for s in gl.static_range(STAGES):
        mbarrier.invalidate(bar.index(s))

    gl.thread_barrier()
    wq_sm.index(0).store(acc_q.to(gl.bfloat16))
    wk_sm.index(0).store(acc_k.to(gl.bfloat16))
    wv_sm.index(0).store(acc_v.to(gl.bfloat16))
    gl.thread_barrier()
    q_p = wq_sm.index(0).load(vec16_lay)
    k_p = wk_sm.index(0).load(vec16_lay)
    v_p = wv_sm.index(0).load(vec16_lay)

    _qkv_epilogue_vec16_head(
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
        QuerySq,
        head,
        row,
        t0,
        SLOT,
        HAS_VE,
        QUERY_ACTIVE,
        IDENTITY,
        B,
        T,
        EPS,
        BM,
        TokenIds,
    )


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
    TokenIds=None,
):
    """Cut full-head 2-heads/CTA (BN=128 m64n128k16 WGMMA), STAGES=2 pipelined (112 KB, 2 CTAs/SM), 16B-vec epilogue."""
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

    for k in gl.static_range(KS):
        s = k & 1
        if k > 0:
            mbarrier.wait(bar.index(s), (k >> 1) & 1)
        xs = x_sm.index(s)
        acc_q = warpgroup_mma(xs, wq_sm.index(s).permute((1, 0)), acc_q, use_acc=(k > 0), is_async=True)
        acc_k = warpgroup_mma(xs, wk_sm.index(s).permute((1, 0)), acc_k, use_acc=(k > 0), is_async=True)
        acc_v = warpgroup_mma(xs, wv_sm.index(s).permute((1, 0)), acc_v, use_acc=(k > 0), is_async=True)
        acc_q, acc_k, acc_v = warpgroup_mma_wait(0, deps=[acc_q, acc_k, acc_v])
        nxt = k + 2
        if nxt < KS:
            gl.thread_barrier()
            mbarrier.expect(bar.index(s), nbytes)
            k0 = nxt * BK
            tma.async_copy_global_to_shared(x_desc, [m0, k0], bar.index(s), x_sm.index(s))
            tma.async_copy_global_to_shared(w_desc, [hq0, k0], bar.index(s), wq_sm.index(s))
            tma.async_copy_global_to_shared(w_desc, [hk0, k0], bar.index(s), wk_sm.index(s))
            tma.async_copy_global_to_shared(w_desc, [hv0, k0], bar.index(s), wv_sm.index(s))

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


@gluon.jit
def _mlp_fc_act_s2_pipe_kernel(
    x_desc,
    w_desc,
    Hid,
    Act,
    M: gl.constexpr,
    N: gl.constexpr,
    K: gl.constexpr,
    BM: gl.constexpr,
    BN: gl.constexpr,
    BK: gl.constexpr,
    NW: gl.constexpr,
    W_COLMAJOR: gl.constexpr,
    IcU=None,
    HID_FP8: gl.constexpr = False,
    HAS_IC_U: gl.constexpr = False,
):
    """Pipelined STAGES=2 fused MLP fc + ReLU^2 reusing w_sm SMEM (64 KB Cut 128x128 w8, 48 KB Id 64x128 w4)."""
    KS: gl.constexpr = K // BK
    NM: gl.constexpr = M // BM
    NN: gl.constexpr = N // BN
    pid = gl.program_id(0)
    GROUP: gl.constexpr = 4
    grp = pid // (GROUP * NN)
    first_m = grp * GROUP
    gsz = gl.minimum(NM - first_m, GROUP)
    pm = first_m + (pid % (GROUP * NN)) % gsz
    pn = (pid % (GROUP * NN)) // gsz
    m0 = pm * BM
    n0 = pn * BN

    x_sm = gl.allocate_shared_memory(gl.bfloat16, [2, BM, BK], x_desc.layout)
    if W_COLMAJOR:
        w_sm = gl.allocate_shared_memory(gl.bfloat16, [2, BK, BN], w_desc.layout)
    else:
        w_sm = gl.allocate_shared_memory(gl.bfloat16, [2, BN, BK], w_desc.layout)
    bar = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    nbytes: gl.constexpr = (BM + BN) * BK * 2
    for s in gl.static_range(2):
        mbarrier.init(bar.index(s), count=1)
        mbarrier.expect(bar.index(s), nbytes)
        tma.async_copy_global_to_shared(x_desc, [m0, s * BK], bar.index(s), x_sm.index(s))
        if W_COLMAJOR:
            tma.async_copy_global_to_shared(w_desc, [s * BK, n0], bar.index(s), w_sm.index(s))
        else:
            tma.async_copy_global_to_shared(w_desc, [n0, s * BK], bar.index(s), w_sm.index(s))

    mma_lay: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    acc = gl.zeros([BM, BN], gl.float32, mma_lay)

    for k in gl.static_range(KS):
        s = k & 1
        mbarrier.wait(bar.index(s), (k >> 1) & 1)
        bs = w_sm.index(s) if W_COLMAJOR else w_sm.index(s).permute((1, 0))
        acc = warpgroup_mma(x_sm.index(s), bs, acc, use_acc=(k > 0), is_async=True)
        acc = warpgroup_mma_wait(0, deps=[acc])
        nxt = k + 2
        if nxt < KS:
            gl.thread_barrier()
            mbarrier.expect(bar.index(s), nbytes)
            tma.async_copy_global_to_shared(x_desc, [m0, nxt * BK], bar.index(s), x_sm.index(s))
            if W_COLMAJOR:
                tma.async_copy_global_to_shared(w_desc, [nxt * BK, n0], bar.index(s), w_sm.index(s))
            else:
                tma.async_copy_global_to_shared(w_desc, [n0, nxt * BK], bar.index(s), w_sm.index(s))

    for s in gl.static_range(2):
        mbarrier.invalidate(bar.index(s))

    st_lay: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [NW, 1], [1, 0])
    gl.thread_barrier()
    ep_sm_l: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BM, BN], gl.bfloat16)
    if BM == 2 * BK:
        ep_sm = w_sm._reinterpret(gl.bfloat16, [BM, BN], ep_sm_l)
    else:
        ep_sm = w_sm.index(0) if W_COLMAJOR else w_sm.index(0)._reinterpret(gl.bfloat16, [BM, BN], ep_sm_l)
    ep_sm.store(acc.to(gl.bfloat16))
    gl.thread_barrier()
    hid_st = ep_sm.load(st_lay)

    rm = gl.arange(0, BM, gl.SliceLayout(1, st_lay))
    rn = gl.arange(0, BN, gl.SliceLayout(0, st_lay))
    off = (m0 + rm[:, None]).to(gl.int64) * N + (n0 + rn[None, :])
    u = hid_st.to(gl.float32)
    if HID_FP8:
        gl.store(Hid + off, u.to(gl.float8e4nv), eviction_policy="evict_first")
    else:
        gl.store(Hid + off, hid_st, eviction_policy="evict_first")
    if HAS_IC_U:
        gl.store(IcU + off, hid_st, eviction_policy="evict_first")
    rect = gl.maximum(u, 0.0)
    gl.store(Act + off, (rect * rect).to(gl.bfloat16), eviction_policy="evict_last")


@gluon.jit
def _mlp_fc_act_s3_w1_kernel(
    x_desc,
    w_desc,
    Hid,
    Act,
    M: gl.constexpr,
    N: gl.constexpr,
    K: gl.constexpr,
    BM: gl.constexpr,
    BN: gl.constexpr,
    BK: gl.constexpr,
    NW: gl.constexpr,
    W_COLMAJOR: gl.constexpr,
    STAGES: gl.constexpr = 2,
    IcU=None,
    HID_FP8: gl.constexpr = False,
    HAS_IC_U: gl.constexpr = False,
):
    """Pipelined wait(1) fused MLP fc + ReLU^2 reusing w_sm SMEM (STAGES=3 Cut 128x128 w8, STAGES=2 Id 64x128 w4)."""
    KS: gl.constexpr = K // BK
    NM: gl.constexpr = M // BM
    NN: gl.constexpr = N // BN
    pid = gl.program_id(0)
    GROUP: gl.constexpr = 4
    grp = pid // (GROUP * NN)
    first_m = grp * GROUP
    gsz = gl.minimum(NM - first_m, GROUP)
    pm = first_m + (pid % (GROUP * NN)) % gsz
    pn = (pid % (GROUP * NN)) // gsz
    m0 = pm * BM
    n0 = pn * BN

    x_sm = gl.allocate_shared_memory(gl.bfloat16, [STAGES, BM, BK], x_desc.layout)
    if W_COLMAJOR:
        w_sm = gl.allocate_shared_memory(gl.bfloat16, [STAGES, BK, BN], w_desc.layout)
    else:
        w_sm = gl.allocate_shared_memory(gl.bfloat16, [STAGES, BN, BK], w_desc.layout)
    bar = gl.allocate_shared_memory(gl.int64, [STAGES, 1], mbarrier.MBarrierLayout())
    nbytes: gl.constexpr = (BM + BN) * BK * 2
    for s in gl.static_range(STAGES):
        mbarrier.init(bar.index(s), count=1)
        mbarrier.expect(bar.index(s), nbytes)
        tma.async_copy_global_to_shared(x_desc, [m0, s * BK], bar.index(s), x_sm.index(s))
        if W_COLMAJOR:
            tma.async_copy_global_to_shared(w_desc, [s * BK, n0], bar.index(s), w_sm.index(s))
        else:
            tma.async_copy_global_to_shared(w_desc, [n0, s * BK], bar.index(s), w_sm.index(s))

    mma_lay: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 16])
    acc = gl.zeros([BM, BN], gl.float32, mma_lay)

    mbarrier.wait(bar.index(0), 0)
    bs0 = w_sm.index(0) if W_COLMAJOR else w_sm.index(0).permute((1, 0))
    acc = warpgroup_mma(x_sm.index(0), bs0, acc, use_acc=False, is_async=True)

    for k in gl.static_range(1, KS):
        s = k % STAGES
        ps = (k - 1) % STAGES
        mbarrier.wait(bar.index(s), (k // STAGES) & 1)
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
    for s in gl.static_range(STAGES):
        mbarrier.invalidate(bar.index(s))

    st_lay: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [NW, 1], [1, 0])
    gl.thread_barrier()
    ep_sm_l: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BM, BN], gl.bfloat16)
    if BM == 2 * BK:
        ep_sm = w_sm._reinterpret(gl.bfloat16, [STAGES * BK // BM if STAGES * BK >= BM else 1, BM, BN], ep_sm_l).index(0) if STAGES > 2 else w_sm._reinterpret(gl.bfloat16, [BM, BN], ep_sm_l)
    else:
        ep_sm = w_sm.index(0) if W_COLMAJOR else w_sm.index(0)._reinterpret(gl.bfloat16, [BM, BN], ep_sm_l)
    ep_sm.store(acc.to(gl.bfloat16))
    gl.thread_barrier()
    hid_st = ep_sm.load(st_lay)

    rm = gl.arange(0, BM, gl.SliceLayout(1, st_lay))
    rn = gl.arange(0, BN, gl.SliceLayout(0, st_lay))
    off = (m0 + rm[:, None]).to(gl.int64) * N + (n0 + rn[None, :])
    u = hid_st.to(gl.float32)
    if HID_FP8:
        gl.store(Hid + off, u.to(gl.float8e4nv), eviction_policy="evict_first")
    else:
        gl.store(Hid + off, hid_st, eviction_policy="evict_first")
    if HAS_IC_U:
        gl.store(IcU + off, hid_st, eviction_policy="evict_first")
    rect = gl.maximum(u, 0.0)
    gl.store(Act + off, (rect * rect).to(gl.bfloat16), eviction_policy="evict_last")


@gluon.jit
def _mlp_fc_act_gluon_kernel(
    x_desc,
    w_desc,
    Hid,
    Act,
    M: gl.constexpr,
    N: gl.constexpr,
    K: gl.constexpr,
    BM: gl.constexpr,
    BN: gl.constexpr,
    BK: gl.constexpr,
    STAGES: gl.constexpr,
    num_warps: gl.constexpr,
    WordCount=None,
    START: gl.constexpr = 0,
    HID_FP8: gl.constexpr = False,
):
    KS: gl.constexpr = K // BK
    NM: gl.constexpr = (M - START) // BM
    NN: gl.constexpr = N // BN
    pid = gl.program_id(0)
    GROUP: gl.constexpr = 4
    grp = pid // (GROUP * NN)
    first_m = grp * GROUP
    gsz = gl.minimum(NM - first_m, GROUP)
    pm = first_m + (pid % (GROUP * NN)) % gsz
    pn = (pid % (GROUP * NN)) // gsz
    m0 = START + pm * BM
    n0 = pn * BN
    if WordCount is not None:
        if m0 >= gl.load(WordCount).to(gl.int32):
            return

    x_sm = gl.allocate_shared_memory(gl.bfloat16, [STAGES, BM, BK], x_desc.layout)
    w_sm = gl.allocate_shared_memory(gl.bfloat16, [STAGES, BN, BK], w_desc.layout)
    bar = gl.allocate_shared_memory(gl.int64, [STAGES, 1], mbarrier.MBarrierLayout())
    for s in gl.static_range(STAGES):
        mbarrier.init(bar.index(s), count=1)

    nbytes: gl.constexpr = (BM + BN) * BK * 2
    for s in gl.static_range(STAGES - 1):
        mbarrier.expect(bar.index(s), nbytes)
        tma.async_copy_global_to_shared(x_desc, [m0, s * BK], bar.index(s), x_sm.index(s))
        tma.async_copy_global_to_shared(w_desc, [n0, s * BK], bar.index(s), w_sm.index(s))

    mma_lay: gl.constexpr = gl.NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=[num_warps, 1], instr_shape=[16, BN, 16]
    )
    acc = gl.zeros([BM, BN], gl.float32, mma_lay)

    for k in gl.static_range(KS):
        s = k % STAGES
        mbarrier.wait(bar.index(s), (k // STAGES) & 1)
        acc = warpgroup_mma(x_sm.index(s), w_sm.index(s).permute((1, 0)), acc, is_async=True)
        nxt = k + STAGES - 1
        if nxt < KS:
            ns = nxt % STAGES
            mbarrier.expect(bar.index(ns), nbytes)
            tma.async_copy_global_to_shared(x_desc, [m0, nxt * BK], bar.index(ns), x_sm.index(ns))
            tma.async_copy_global_to_shared(w_desc, [n0, nxt * BK], bar.index(ns), w_sm.index(ns))
        acc = warpgroup_mma_wait(0, deps=[acc])
        gl.thread_barrier()

    for s in gl.static_range(STAGES):
        mbarrier.invalidate(bar.index(s))

    hid_bf = acc.to(gl.bfloat16)
    u = hid_bf.to(gl.float32)
    rect = gl.maximum(u, 0.0)
    act_bf = (rect * rect).to(gl.bfloat16)

    st_lay: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [num_warps, 1], [1, 0])
    rm = gl.arange(0, BM, gl.SliceLayout(1, st_lay))
    rn = gl.arange(0, BN, gl.SliceLayout(0, st_lay))
    off = (m0 + rm[:, None]).to(gl.int64) * N + (n0 + rn[None, :])
    if HID_FP8:
        gl.store(Hid + off, gl.convert_layout(u.to(gl.float8e4nv), st_lay))
    else:
        gl.store(Hid + off, gl.convert_layout(hid_bf, st_lay))
    if Act is not None:
        gl.store(Act + off, gl.convert_layout(act_bf, st_lay))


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
    if keep == 8:
        lay128 = gl.NVMMASharedLayout.get_default_for([128, 64], gl.bfloat16)
        w_desc = TensorDescriptor.from_tensor(w_qkv, [128, 64], lay128)
        _qkv_cut_vec16_2h_s2_kernel[(b * (t // 64), 4)](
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
            TokenIds=token_ids,
            num_warps=4,
        )
    else:
        assert not clear_tail
        w_desc = TensorDescriptor.from_tensor(w_qkv, [64, 64], lay64)
        _qkv_vec16_1h_s3_kernel[(b * (t // 64), keep)](
            x_desc,
            w_desc,
            w_desc,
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
            QUERY_ACTIVE=True,
            IDENTITY=False,
            B=b,
            T=t,
            EPS=1.1920928955078125e-7,
            TokenIds=token_ids,
            num_warps=4,
        )
    return gate_out if has_ve else None


def mlp_fc_act(n2_bf16: torch.Tensor, w_fc: torch.Tensor, hid_out: torch.Tensor, act_out: torch.Tensor, ic_u: torch.Tensor = None):
    m = n2_bf16.numel() // 512
    n = w_fc.size(0)
    assert m % 128 == n % 128 == 0 and n2_bf16.is_contiguous() and w_fc.is_contiguous()
    assert hid_out.shape == act_out.shape == (m, n) and hid_out.is_contiguous() and act_out.is_contiguous()
    x_desc = TensorDescriptor.from_tensor(
        n2_bf16, [128, 64], gl.NVMMASharedLayout.get_default_for([128, 64], gl.bfloat16)
    )
    w_desc = TensorDescriptor.from_tensor(w_fc, [128, 64], gl.NVMMASharedLayout.get_default_for([128, 64], gl.bfloat16))
    _mlp_fc_act_s3_w1_kernel[((m // 128) * (n // 128),)](
        x_desc, w_desc, hid_out, act_out, m, n, 512, 128, 128, 64, 8, False, STAGES=3,
        IcU=(ic_u if ic_u is not None else act_out),
        HID_FP8=(hid_out.dtype == torch.float8_e4m3fn),
        HAS_IC_U=(ic_u is not None), num_warps=8
    )


def id_mlp_fc_act(n2_bf16: torch.Tensor, w_fc: torch.Tensor, hid_out: torch.Tensor, act_out: torch.Tensor):
    m = n2_bf16.numel() // 512
    n = w_fc.size(1)
    bm, nw = (128, 8) if m >= 4096 else (64, 4)
    assert m % bm == 0 and n % 128 == 0 and n2_bf16.is_contiguous() and w_fc.is_contiguous()
    assert hid_out.shape == act_out.shape == (m, n) and hid_out.is_contiguous() and act_out.is_contiguous()
    x_desc = TensorDescriptor.from_tensor(
        n2_bf16, [bm, 64], gl.NVMMASharedLayout.get_default_for([bm, 64], gl.bfloat16)
    )
    w_desc = TensorDescriptor.from_tensor(w_fc, [64, 128], gl.NVMMASharedLayout.get_default_for([64, 128], gl.bfloat16))
    _mlp_fc_act_s2_pipe_kernel[((m // bm) * (n // 128),)](
        x_desc, w_desc, hid_out, act_out, m, n, 512, bm, 128, 64, nw, True,
        IcU=act_out, HID_FP8=(hid_out.dtype == torch.float8_e4m3fn), HAS_IC_U=False, num_warps=nw
    )


@triton.jit
def _add_and_norm_kernel(X, Delta, OutF32, NormBF16, XxOut, EPS: tl.constexpr, BR: tl.constexpr, HAS_XX: tl.constexpr = False):
    row = tl.program_id(0) * BR + tl.arange(0, BR)
    col = tl.arange(0, 512)
    off = row[:, None].to(tl.int64) * 512 + col[None, :]
    out = tl.load(X + off).to(tl.float32) + tl.load(Delta + off, eviction_policy="evict_first").to(tl.float32)
    tl.store(OutF32 + off, out)
    ss = tl.sum(out * out, 1)
    if HAS_XX:
        tl.store(XxOut + row, tl.maximum(ss, 1.0e-20))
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
    square = tl.sum(blk * blk, 1) * (1.0 / 512.0)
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
def _fused_b1_b2_mix_norm_kernel(
    Mid1,
    Delta1,
    X0,
    LamR,
    Lam0,
    PrevOut1,
    Blk2,
    Blk3,
    Xn3BF16,
    XnGate3,
    GateSquares1,
    EPS: tl.constexpr,
    BR: tl.constexpr,
):
    """Fused Cut block-1 post-MLP mix and block-2 scalar residual pass (block 2 has zero attention and MLP)."""
    row = tl.program_id(0) * BR + tl.arange(0, BR)
    col = tl.arange(0, 512)
    off = row[:, None].to(tl.int64) * 512 + col[None, :]
    out1 = tl.load(Mid1 + off).to(tl.float32) + tl.load(Delta1 + off, eviction_policy="evict_first").to(tl.float32)
    lr2 = tl.load(LamR + 2).to(tl.float32)
    if tl.abs(lr2) < 0.03125:
        tl.store(PrevOut1 + off, out1)
    l02 = tl.load(Lam0 + 2).to(tl.float32)
    x0 = tl.load(X0 + off).to(tl.float32)
    blk2 = lr2 * out1 + l02 * x0
    tl.store(Blk2 + off, blk2)
    lr3 = tl.load(LamR + 3).to(tl.float32)
    blk3 = lr3 * blk2
    tl.store(Blk3 + off, blk3)
    square = tl.sum(blk3 * blk3, 1) * (1.0 / 512.0)
    tail_square = tl.sum(tl.where(col[None, :] >= 32, blk3 * blk3, 0.0), 1)
    tl.store(GateSquares1 + row, square)
    tl.store(GateSquares1 + tl.num_programs(0) * BR + row, tail_square)
    inv = tl.rsqrt(square + EPS)
    xn3 = blk3 * inv[:, None]
    tl.store(Xn3BF16 + off, xn3.to(tl.bfloat16))
    g_off = row[:, None].to(tl.int64) * 32 + col[None, :]
    tl.store(XnGate3 + g_off, xn3, mask=col[None, :] < 32)


def fused_b1_b2_mix_norm(
    mid1: torch.Tensor,
    delta1: torch.Tensor,
    x0: torch.Tensor,
    lam_r: torch.Tensor,
    lam_0: torch.Tensor,
    xn3_out: torch.Tensor,
    gate_squares1: torch.Tensor,
):
    b, t, d = mid1.shape
    n = b * t
    assert d == 512 and n % 4 == 0 and mid1.is_contiguous() and delta1.is_contiguous() and x0.is_contiguous()
    prev_out1 = torch.empty_like(mid1)
    blk2 = torch.empty((b, t, d), device=mid1.device, dtype=torch.bfloat16)
    blk3 = torch.empty((b, t, d), device=mid1.device, dtype=torch.bfloat16)
    xn_gate3 = torch.empty((b, t, 32), device=mid1.device, dtype=torch.float32)
    _fused_b1_b2_mix_norm_kernel[(n // 2,)](
        mid1,
        delta1,
        x0,
        lam_r,
        lam_0,
        prev_out1,
        blk2,
        blk3,
        xn3_out,
        xn_gate3,
        gate_squares1,
        EPS=1.1920928955078125e-7,
        BR=2,
        num_warps=2,
        enable_fp_fusion=True,
    )
    return prev_out1, blk2, blk3, xn3_out, xn_gate3


def add_and_norm(x: torch.Tensor, delta: torch.Tensor, norm_out: torch.Tensor, xx_out: torch.Tensor = None):
    b, t, d = x.shape
    n = b * t
    assert d == 512 and n % 4 == 0 and x.is_contiguous() and delta.is_contiguous()
    mid = torch.empty((b, t, d), device=x.device, dtype=torch.bfloat16)
    br = 4 if n >= 8192 else 2
    _add_and_norm_kernel[(n // br,)](
        x, delta, mid, norm_out, (xx_out if xx_out is not None else norm_out),
        EPS=1.1920928955078125e-7, BR=br, HAS_XX=(xx_out is not None), num_warps=4, enable_fp_fusion=True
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
    blk = torch.empty((b, t, d), device=mid.device, dtype=torch.bfloat16)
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
        num_warps=4,
        enable_fp_fusion=True,
    )
    return out, fn_bf16, (sq, inv, steps)


def id_mix_and_norm(
    x: torch.Tensor,
    pending: torch.Tensor,
    x0: torch.Tensor,
    lam_r: torch.Tensor,
    lam_0: torch.Tensor,
    layer: int,
    prev_stream: torch.Tensor,
):
    m = x.shape[0]
    assert m % 4 == 0 and x.is_contiguous() and x0.is_contiguous()
    mixed = torch.empty((m, 512), device=x.device, dtype=torch.bfloat16)
    n1 = torch.empty((m, 512), device=x.device, dtype=torch.bfloat16)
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


def id_add_and_norm(x: torch.Tensor, delta: torch.Tensor):
    m = x.shape[0]
    assert m % 4 == 0 and x.is_contiguous() and delta.is_contiguous()
    out_f32 = torch.empty((m, 512), device=x.device, dtype=torch.bfloat16)
    norm_bf16 = torch.empty((m, 512), device=x.device, dtype=torch.bfloat16)
    _add_and_norm_kernel[(m // 2,)](x, delta, out_f32, norm_bf16, out_f32, EPS=1.0e-6, BR=2, HAS_XX=False, num_warps=4, enable_fp_fusion=True)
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

    for k in gl.static_range(KS):
        s = k & 1
        if k > 0:
            mbarrier.wait(bar.index(s), (k >> 1) & 1)
        xs = x_sm.index(s)
        acc_q = warpgroup_mma(xs, wq_sm.index(s), acc_q, use_acc=(k > 0), is_async=True)
        acc_k = warpgroup_mma(xs, wk_sm.index(s), acc_k, use_acc=(k > 0), is_async=True)
        acc_v = warpgroup_mma(xs, wv_sm.index(s), acc_v, use_acc=(k > 0), is_async=True)
        acc_q, acc_k, acc_v = warpgroup_mma_wait(0, deps=[acc_q, acc_k, acc_v])
        nxt = k + 2
        if nxt < KS:
            gl.thread_barrier()
            mbarrier.expect(bar.index(s), nbytes)
            k0 = nxt * BK
            tma.async_copy_global_to_shared(x_desc, [m0, k0], bar.index(s), x_sm.index(s))
            tma.async_copy_global_to_shared(wq_desc, [k0, hc0], bar.index(s), wq_sm.index(s))
            tma.async_copy_global_to_shared(wk_desc, [k0, hc0], bar.index(s), wk_sm.index(s))
            tma.async_copy_global_to_shared(wv_desc, [k0, hc0], bar.index(s), wv_sm.index(s))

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


def _word_projection(x, weight, out, active, count, start, bm, bn):
    m, k = x.shape
    n = weight.shape[0]
    bk = 64
    xd = TensorDescriptor.from_tensor(x, [bm, bk], gl.NVMMASharedLayout.get_default_for([bm, bk], gl.bfloat16))
    wd = TensorDescriptor.from_tensor(weight, [bn, bk], gl.NVMMASharedLayout.get_default_for([bn, bk], gl.bfloat16))
    _mlp_fc_act_gluon_kernel[(((m - start) // bm) * (n // bn),)](
        xd, wd, out, active, m, n, k, bm, bn, bk, 3, num_warps=4, WordCount=count, START=start,
        HID_FP8=(out.dtype == torch.float8_e4m3fn)
    )


def word_mlp_forward(inputs, reader, writer, hidden, active, count):
    delta = torch.empty_like(inputs)
    _word_projection(inputs, reader, hidden, active, count, 0, 64, 128)
    _word_projection(active, writer, delta, None, count, 0, 64, 64)
    return delta
