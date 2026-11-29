"""Fused kernels of the Cut's forward (capture_forward) and the Identity's (forward_impl): a block's q, k and v, the
MLP's activation, and the residual additions with their norms."""
import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import (
    mbarrier, tma, warpgroup_mma, warpgroup_mma_wait)
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor


@gluon.jit
def _qkv_proj_prep_gluon_kernel(
    x_desc, wq_desc, wk_desc, wv_desc, VE, WGate, GateOut, Cos, Sin,
    QW, KW, VW, QRW, KRW, SqW, StW, SqKW, StKW,
    SLOT: gl.constexpr, ASLOT: gl.constexpr,
    HAS_VE: gl.constexpr, WRITE_RAW: gl.constexpr, IDENTITY: gl.constexpr,
    B: gl.constexpr, T: gl.constexpr, SIGMA: gl.constexpr, EPS: gl.constexpr, STAGES: gl.constexpr,
):
    """One head's q, k and v of 64 tokens, head-major at SLOT: q and k rotated (RoPE) and RMS-normed, v plus the gated
    value embedding when HAS_VE (gate logits to GateOut). When WRITE_RAW, at ASLOT: the unrotated q and k, q's sum of
    squares and its step SIGMA * max(rms, 1e-6). IDENTITY: input-major weights; the unrotated k is always written,
    with its sum of squares and step."""
    BM: gl.constexpr = 64
    BK: gl.constexpr = 64
    KS: gl.constexpr = 512 // BK
    pid0 = gl.program_id(0)
    head = gl.program_id(1)
    tiles_per_row: gl.constexpr = T // BM
    row = pid0 // tiles_per_row
    t0 = (pid0 % tiles_per_row) * BM
    m0 = pid0 * BM
    bh = row * 8 + head

    x_sm = gl.allocate_shared_memory(gl.bfloat16, [STAGES, BM, BK], x_desc.layout)
    wq_sm = gl.allocate_shared_memory(gl.bfloat16, [STAGES, 64, 64], wq_desc.layout)
    wk_sm = gl.allocate_shared_memory(gl.bfloat16, [STAGES, 64, 64], wk_desc.layout)
    wv_sm = gl.allocate_shared_memory(gl.bfloat16, [STAGES, 64, 64], wv_desc.layout)
    bar = gl.allocate_shared_memory(gl.int64, [STAGES, 1], mbarrier.MBarrierLayout())
    for s in gl.static_range(STAGES):
        mbarrier.init(bar.index(s), count=1)

    nbytes: gl.constexpr = 4 * 64 * BK * 2
    hq0 = head * 64
    hk0 = hq0 if IDENTITY else 512 + head * 64
    hv0 = hq0 if IDENTITY else 1024 + head * 64

    for s in gl.static_range(STAGES - 1):
        mbarrier.expect(bar.index(s), nbytes)
        tma.async_copy_global_to_shared(x_desc, [m0, s * BK], bar.index(s), x_sm.index(s))
        tma.async_copy_global_to_shared(wq_desc, [s * BK, hq0] if IDENTITY else [hq0, s * BK], bar.index(s), wq_sm.index(s))
        tma.async_copy_global_to_shared(wk_desc, [s * BK, hk0] if IDENTITY else [hk0, s * BK], bar.index(s), wk_sm.index(s))
        tma.async_copy_global_to_shared(wv_desc, [s * BK, hv0] if IDENTITY else [hv0, s * BK], bar.index(s), wv_sm.index(s))

    mma_lay: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 64, 16])
    pair_lay: gl.constexpr = gl.BlockedLayout([1, 2], [4, 8], [4, 1], [1, 0])
    half_lay: gl.constexpr = gl.BlockedLayout([1, 1], [4, 8], [4, 1], [1, 0])

    acc_q = gl.zeros([BM, 64], gl.float32, mma_lay)
    acc_k = gl.zeros([BM, 64], gl.float32, mma_lay)
    acc_v = gl.zeros([BM, 64], gl.float32, mma_lay)

    mbarrier.wait(bar.index(0), 0)
    if HAS_VE:
        x_first, _ = gl.split(gl.permute(gl.reshape(x_sm.index(0).load(pair_lay).to(gl.float32), [BM, 2, 32]), (0, 2, 1)))
        col32 = gl.arange(0, 32, gl.SliceLayout(0, x_first.type.layout))
        wg = gl.load((WGate + col32 * 8 + head) if IDENTITY else (WGate + head * 32 + col32)).to(gl.float32)
        z_gate = gl.convert_layout(gl.sum(x_first * wg[None, :], axis=1), gl.SliceLayout(1, half_lay))

    for k in gl.static_range(KS):
        s = k % STAGES
        if k > 0:
            mbarrier.wait(bar.index(s), (k // STAGES) & 1)
        x_s = x_sm.index(s)
        acc_q = warpgroup_mma(x_s, wq_sm.index(s) if IDENTITY else wq_sm.index(s).permute((1, 0)), acc_q, is_async=True)
        acc_k = warpgroup_mma(x_s, wk_sm.index(s) if IDENTITY else wk_sm.index(s).permute((1, 0)), acc_k, is_async=True)
        acc_v = warpgroup_mma(x_s, wv_sm.index(s) if IDENTITY else wv_sm.index(s).permute((1, 0)), acc_v, is_async=True)
        nxt = k + STAGES - 1
        if nxt < KS:
            ns = nxt % STAGES
            mbarrier.expect(bar.index(ns), nbytes)
            k0 = nxt * BK
            tma.async_copy_global_to_shared(x_desc, [m0, k0], bar.index(ns), x_sm.index(ns))
            tma.async_copy_global_to_shared(wq_desc, [k0, hq0] if IDENTITY else [hq0, k0], bar.index(ns), wq_sm.index(ns))
            tma.async_copy_global_to_shared(wk_desc, [k0, hk0] if IDENTITY else [hk0, k0], bar.index(ns), wk_sm.index(ns))
            tma.async_copy_global_to_shared(wv_desc, [k0, hv0] if IDENTITY else [hv0, k0], bar.index(ns), wv_sm.index(ns))
        acc_q, acc_k, acc_v = warpgroup_mma_wait(0, deps=[acc_q, acc_k, acc_v])
        gl.thread_barrier()

    for s in gl.static_range(STAGES):
        mbarrier.invalidate(bar.index(s))

    q_bf = acc_q.to(gl.bfloat16)
    k_bf = acc_k.to(gl.bfloat16)
    v_bf = acc_v.to(gl.bfloat16)

    q_p = gl.convert_layout(q_bf, pair_lay)
    k_p = gl.convert_layout(k_bf, pair_lay)
    q0_b, q1_b = gl.split(gl.permute(gl.reshape(q_p, [BM, 2, 32]), (0, 2, 1)))
    k0_b, k1_b = gl.split(gl.permute(gl.reshape(k_p, [BM, 2, 32]), (0, 2, 1)))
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

    out_base = ((SLOT * (B * 8) + bh).to(gl.int64) * T + tt[:, None]) * 64
    gl.store(QW + out_base + rc[None, :], (qr0 * qi[:, None]).to(gl.bfloat16))
    gl.store(QW + out_base + 32 + rc[None, :], (qr1 * qi[:, None]).to(gl.bfloat16))
    gl.store(KW + out_base + rc[None, :], (kr0 * ki[:, None]).to(gl.bfloat16))
    gl.store(KW + out_base + 32 + rc[None, :], (kr1 * ki[:, None]).to(gl.bfloat16))

    v_p = gl.convert_layout(v_bf, pair_lay)
    v0_b, v1_b = gl.split(gl.permute(gl.reshape(v_p, [BM, 2, 32]), (0, 2, 1)))
    if HAS_VE:
        z_h = gl.convert_layout(z_gate, gl.SliceLayout(1, h_lay))
        z_bf = z_h.to(gl.bfloat16)
        row_tok = (row * T + tt).to(gl.int64)
        gl.store(GateOut + row_tok * 8 + head, z_bf)
        g = 2.0 / (1.0 + gl.exp2(-z_bf.to(gl.float32) * 1.4426950408889634))
        if IDENTITY:
            g = g.to(gl.bfloat16).to(gl.float32)
        ve_base = row_tok[:, None] * 512 + head * 64
        ve0 = gl.load(VE + ve_base + rc[None, :]).to(gl.float32)
        ve1 = gl.load(VE + ve_base + 32 + rc[None, :]).to(gl.float32)
        v0_out = (v0_b.to(gl.float32) + g[:, None] * ve0).to(gl.bfloat16)
        v1_out = (v1_b.to(gl.float32) + g[:, None] * ve1).to(gl.bfloat16)
    else:
        v0_out = v0_b
        v1_out = v1_b
    gl.store(VW + out_base + rc[None, :], v0_out)
    gl.store(VW + out_base + 32 + rc[None, :], v1_out)

    raw_base = ((ASLOT * (B * 8) + bh).to(gl.int64) * T + tt[:, None]) * 64
    stat_off = (ASLOT * (B * 8) + bh).to(gl.int64) * T + tt
    if WRITE_RAW or IDENTITY:
        gl.store(KRW + raw_base + rc[None, :], k0_b)
        gl.store(KRW + raw_base + 32 + rc[None, :], k1_b)
    if IDENTITY:
        sq_k = gl.sum(k0 * k0 + k1 * k1, axis=1)
        gl.store(SqKW + stat_off, sq_k)
        gl.store(StKW + stat_off, SIGMA * gl.maximum(gl.sqrt(sq_k * (1.0 / 64.0)), 1e-6))
    if WRITE_RAW:
        gl.store(QRW + raw_base + rc[None, :], q0_b)
        gl.store(QRW + raw_base + 32 + rc[None, :], q1_b)
        sq_q = gl.sum(q0 * q0 + q1 * q1, axis=1)
        gl.store(SqW + stat_off, sq_q)
        gl.store(StW + stat_off, SIGMA * gl.maximum(gl.sqrt(sq_q * (1.0 / 64.0)), 1e-6))


@gluon.jit
def _mlp_fc_act_rms_gluon_kernel(
    x_desc, w_desc, Hid, Act, PartSq,
    M: gl.constexpr, N: gl.constexpr, K: gl.constexpr,
    BM: gl.constexpr, BN: gl.constexpr, BK: gl.constexpr,
    STAGES: gl.constexpr, num_warps: gl.constexpr,
):
    """Hid = bf16(x @ W_fc^T), Act = bf16(relu(Hid)^2), PartSq[row, tile] = the sum of Hid^2 over the tile's columns."""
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
        version=[3, 0], warps_per_cta=[num_warps, 1], instr_shape=[16, BN, 16])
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
    psq = gl.sum(u * u, axis=1)
    rect = gl.maximum(u, 0.0)
    act_bf = (rect * rect).to(gl.bfloat16)

    rm_s = gl.arange(0, BM, gl.SliceLayout(1, mma_lay))
    gl.store(PartSq + (m0 + rm_s).to(gl.int64) * NN + pn, psq)

    st_lay: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [num_warps, 1], [1, 0])
    rm = gl.arange(0, BM, gl.SliceLayout(1, st_lay))
    rn = gl.arange(0, BN, gl.SliceLayout(0, st_lay))
    off = (m0 + rm[:, None]).to(gl.int64) * N + (n0 + rn[None, :])
    gl.store(Hid + off, gl.convert_layout(hid_bf, st_lay))
    gl.store(Act + off, gl.convert_layout(act_bf, st_lay))


def qkv_proj_prep_slot(xn_bf16: torch.Tensor, w_qkv: torch.Tensor, ve, w_gate, cos: torch.Tensor, sin: torch.Tensor,
                       q_w: torch.Tensor, k_w: torch.Tensor, v_w: torch.Tensor,
                       qr_w: torch.Tensor, kr_w: torch.Tensor, sq_w: torch.Tensor, st_w: torch.Tensor,
                       slot: int, aslot: int, sigma: float):
    b, t, _ = xn_bf16.shape
    has_ve = ve is not None
    write_raw = aslot >= 0
    assert xn_bf16.is_contiguous() and w_qkv.is_contiguous() and t % 64 == 0
    lay = gl.NVMMASharedLayout.get_default_for([64, 64], gl.bfloat16)
    x_desc = TensorDescriptor.from_tensor(xn_bf16.view(b * t, 512), [64, 64], lay)
    w_desc = TensorDescriptor.from_tensor(w_qkv, [64, 64], lay)
    gate_out = torch.empty((b, t, 8), device=xn_bf16.device, dtype=torch.bfloat16) if has_ve else xn_bf16
    _qkv_proj_prep_gluon_kernel[(b * (t // 64), 8)](
        x_desc, w_desc, w_desc, w_desc, ve if has_ve else xn_bf16, w_gate if has_ve else xn_bf16, gate_out, cos, sin,
        q_w, k_w, v_w, qr_w, kr_w, sq_w, st_w, sq_w, st_w,
        SLOT=slot, ASLOT=aslot if write_raw else 0, HAS_VE=has_ve, WRITE_RAW=write_raw, IDENTITY=False,
        B=b, T=t, SIGMA=sigma, EPS=1.1920928955078125e-7, STAGES=3, num_warps=4)
    return gate_out if has_ve else None


def mlp_fc_act_rms(n2_bf16: torch.Tensor, w_fc: torch.Tensor,
                   hid_out: torch.Tensor, act_out: torch.Tensor, psq_out: torch.Tensor):
    m = n2_bf16.numel() // 512
    assert m % 128 == 0 and n2_bf16.is_contiguous() and w_fc.is_contiguous()
    x_desc = TensorDescriptor.from_tensor(n2_bf16, [128, 64], gl.NVMMASharedLayout.get_default_for([128, 64], gl.bfloat16))
    w_desc = TensorDescriptor.from_tensor(w_fc, [128, 64], gl.NVMMASharedLayout.get_default_for([128, 64], gl.bfloat16))
    _mlp_fc_act_rms_gluon_kernel[((m // 128) * 16,)](
        x_desc, w_desc, hid_out, act_out, psq_out, m, 2048, 512, 128, 128, 64, 3, num_warps=8)


@triton.jit
def _add_and_norm_kernel(X, Delta, OutF32, NormF32, NormBF16,
                         NORM_F32: tl.constexpr, EPS: tl.constexpr, BR: tl.constexpr):
    """OutF32 = X + Delta; NormBF16 = its RMS norm, also in fp32 to NormF32 when NORM_F32."""
    row = tl.program_id(0) * BR + tl.arange(0, BR)
    col = tl.arange(0, 512)
    off = row[:, None].to(tl.int64) * 512 + col[None, :]
    out = tl.load(X + off).to(tl.float32) + tl.load(Delta + off, eviction_policy='evict_first').to(tl.float32)
    tl.store(OutF32 + off, out)
    inv = tl.rsqrt(tl.sum(out * out, 1) * (1.0 / 512.0) + EPS)
    fn = out * inv[:, None]
    if NORM_F32:
        tl.store(NormF32 + off, fn)
    tl.store(NormBF16 + off, fn.to(tl.bfloat16))


@triton.jit
def _add_out_and_mix_norm_kernel(
    Mid, Delta, X0, LamR, Lam0, PrevOutF32, BlockOut, XnBF16, XnGateF32,
    NEXT_LAYER: tl.constexpr, WRITE_GATE: tl.constexpr, EPS: tl.constexpr, BR: tl.constexpr,
):
    """PrevOutF32 = Mid + Delta, BlockOut = LamR[NEXT_LAYER] * PrevOutF32 + Lam0[NEXT_LAYER] * X0, XnBF16 = BlockOut's
    RMS norm; when WRITE_GATE, XnGateF32 = its first 32 channels."""
    row = tl.program_id(0) * BR + tl.arange(0, BR)
    col = tl.arange(0, 512)
    off = row[:, None].to(tl.int64) * 512 + col[None, :]
    out = tl.load(Mid + off).to(tl.float32) + tl.load(Delta + off, eviction_policy='evict_first').to(tl.float32)
    tl.store(PrevOutF32 + off, out)
    lr = tl.load(LamR + NEXT_LAYER).to(tl.float32)
    l0 = tl.load(Lam0 + NEXT_LAYER).to(tl.float32)
    x0 = tl.load(X0 + off).to(tl.float32)
    blk = lr * out + l0 * x0
    tl.store(BlockOut + off, blk)
    inv = tl.rsqrt(tl.sum(blk * blk, 1) * (1.0 / 512.0) + EPS)
    xn = blk * inv[:, None]
    tl.store(XnBF16 + off, xn.to(tl.bfloat16))
    if WRITE_GATE:
        g_off = row[:, None].to(tl.int64) * 32 + col[None, :]
        tl.store(XnGateF32 + g_off, xn, mask=col[None, :] < 32)


def add_and_norm(x: torch.Tensor, delta: torch.Tensor, norm_out: torch.Tensor):
    b, t, d = x.shape
    n = b * t
    assert d == 512 and n % 4 == 0 and x.is_contiguous() and delta.is_contiguous()
    mid = torch.empty((b, t, d), device=x.device, dtype=torch.float32)
    _add_and_norm_kernel[(n // 4,)](
        x, delta, mid, mid, norm_out, NORM_F32=False, EPS=1.1920928955078125e-7, BR=4, num_warps=4, enable_fp_fusion=True)
    return mid


def add_out_and_mix_norm(mid: torch.Tensor, delta: torch.Tensor, x0: torch.Tensor,
                         lam_r: torch.Tensor, lam_0: torch.Tensor, next_layer: int, write_gate: bool,
                         xn_out: torch.Tensor):
    b, t, d = mid.shape
    n = b * t
    assert d == 512 and n % 4 == 0 and mid.is_contiguous() and delta.is_contiguous() and x0.is_contiguous()
    prev_out = torch.empty((b, t, d), device=mid.device, dtype=torch.float32)
    blk = torch.empty((b, t, d), device=mid.device, dtype=torch.float32)
    xn_gate = torch.empty((b, t, 32), device=mid.device, dtype=torch.float32) if write_gate else blk
    _add_out_and_mix_norm_kernel[(n // 4,)](
        mid, delta, x0, lam_r, lam_0, prev_out, blk, xn_out, xn_gate,
        NEXT_LAYER=next_layer, WRITE_GATE=write_gate, EPS=1.1920928955078125e-7, BR=4, num_warps=4, enable_fp_fusion=True)
    return prev_out, blk, xn_out, (xn_gate if write_gate else None)


def add_out_and_norm(x: torch.Tensor, delta: torch.Tensor):
    b, t, d = x.shape
    n = b * t
    assert d == 512 and n % 4 == 0 and x.is_contiguous() and delta.is_contiguous()
    out = torch.empty((b, t, d), device=x.device, dtype=torch.float32)
    fn_f32 = torch.empty((b, t, d), device=x.device, dtype=torch.float32)
    fn_bf16 = torch.empty((b, t, d), device=x.device, dtype=torch.bfloat16)
    _add_and_norm_kernel[(n // 4,)](
        x, delta, out, fn_f32, fn_bf16, NORM_F32=True, EPS=1.1920928955078125e-7, BR=4, num_warps=4, enable_fp_fusion=True)
    return out, fn_f32, fn_bf16


@triton.jit
def _id_act_step_kernel(U, Act, StepOut, SIGMA: tl.constexpr, N: tl.constexpr, BR: tl.constexpr):
    rows = tl.program_id(0) * BR + tl.arange(0, BR)
    cols = tl.arange(0, N)
    off = rows[:, None].to(tl.int64) * N + cols[None, :]
    u = tl.load(U + off, eviction_policy='evict_first').to(tl.float32)
    rms = tl.maximum(tl.sqrt(tl.sum(u * u, 1) * (1.0 / N)), 1.0e-6)
    r = tl.maximum(u, 0.0)
    tl.store(Act + off, (r * r).to(tl.bfloat16))
    tl.store(StepOut + rows, SIGMA * rms)


def id_mix_and_norm(x: torch.Tensor, pending: torch.Tensor, x0: torch.Tensor, lam_r: torch.Tensor,
                    lam_0: torch.Tensor, layer: int, prev_stream: torch.Tensor):
    m = x.shape[0]
    assert m % 4 == 0 and x.is_contiguous() and x0.is_contiguous()
    mixed = torch.empty((m, 512), device=x.device, dtype=torch.float32)
    n1 = torch.empty((m, 512), device=x.device, dtype=torch.bfloat16)
    _add_out_and_mix_norm_kernel[(m // 4,)](
        x, pending, x0, lam_r, lam_0, prev_stream, mixed, n1, mixed,
        NEXT_LAYER=layer, WRITE_GATE=False, EPS=1.0e-6, BR=4, num_warps=4, enable_fp_fusion=True)
    return mixed, n1


def id_add_and_norm(x: torch.Tensor, delta: torch.Tensor):
    m = x.shape[0]
    assert m % 4 == 0 and x.is_contiguous() and delta.is_contiguous()
    out_f32 = torch.empty((m, 512), device=x.device, dtype=torch.float32)
    norm_bf16 = torch.empty((m, 512), device=x.device, dtype=torch.bfloat16)
    _add_and_norm_kernel[(m // 4,)](
        x, delta, out_f32, out_f32, norm_bf16, NORM_F32=False, EPS=1.0e-6, BR=4, num_warps=4, enable_fp_fusion=True)
    return out_f32, norm_bf16


def id_act_and_step(u: torch.Tensor, step_out: torch.Tensor, sigma: float) -> torch.Tensor:
    m, n = u.shape
    assert n == 2048 and m % 2 == 0 and u.is_contiguous() and step_out.is_contiguous()
    act = torch.empty_like(u)
    _id_act_step_kernel[(m // 2,)](u, act, step_out, SIGMA=sigma, N=n, BR=2, num_warps=4, enable_fp_fusion=True)
    return act


def id_qkv_proj_prep_slot(n1: torch.Tensor, wq: torch.Tensor, wk: torch.Tensor, wv: torch.Tensor,
                          ve, w_gate, cos: torch.Tensor, sin: torch.Tensor,
                          q_all: torch.Tensor, k_all: torch.Tensor, v_all: torch.Tensor,
                          qr_all: torch.Tensor, kr_all: torch.Tensor,
                          sq_q_all: torch.Tensor, st_q_all: torch.Tensor,
                          sq_k_all: torch.Tensor, st_k_all: torch.Tensor,
                          slot: int, b: int, t: int, sigma: float, need_q: bool):
    has_ve = ve is not None
    assert n1.is_contiguous() and wq.is_contiguous() and wk.is_contiguous() and wv.is_contiguous() and t % 64 == 0
    lay = gl.NVMMASharedLayout.get_default_for([64, 64], gl.bfloat16)
    x_desc = TensorDescriptor.from_tensor(n1, [64, 64], lay)
    wq_desc = TensorDescriptor.from_tensor(wq, [64, 64], lay)
    wk_desc = TensorDescriptor.from_tensor(wk, [64, 64], lay)
    wv_desc = TensorDescriptor.from_tensor(wv, [64, 64], lay)
    gate_out = torch.empty((b * t, 8), device=n1.device, dtype=torch.bfloat16) if has_ve else n1
    _qkv_proj_prep_gluon_kernel[(b * (t // 64), 8)](
        x_desc, wq_desc, wk_desc, wv_desc, ve if has_ve else n1, w_gate if has_ve else n1, gate_out, cos, sin,
        q_all, k_all, v_all, qr_all, kr_all, sq_q_all, st_q_all, sq_k_all, st_k_all,
        SLOT=slot, ASLOT=slot, HAS_VE=has_ve, WRITE_RAW=need_q, IDENTITY=True,
        B=b, T=t, SIGMA=sigma, EPS=1.0e-6, STAGES=3, num_warps=4)
    return gate_out if has_ve else None
