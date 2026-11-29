"""Two statistics of the forward's attention used as sampling weights, from one Gluon (Hopper) kernel that rebuilds
each query's attention probabilities p on up to three 64-key tiles: the Cut's score variance (variance_from_lse) and
root 4's dispersion factor from block 5 (root4_fwd_disp_factor)."""
import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import (
    mbarrier, tma, warpgroup_mma, warpgroup_mma_wait)
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor
from fixed_attention import _load_pair

LOG2E = gl.constexpr(1.4426950408889634)


@gluon.jit
def _tile_moments(logits, scores, lse_log2, cen, v_sq, query, cols, blk,
                  Window: gl.constexpr, BN: gl.constexpr, FWD_DISP: gl.constexpr):
    """One key tile's sums per query: (sum p, sum p d, sum p d^2) for d = score - center, or with FWD_DISP the sum of
    p^2 |v - y|^2 max(1 - cos(q, k)^2, 0) (cen: |y|^2, v_sq: |v|^2, scores: y . v), returned three times."""
    src = blk * BN + cols
    allowed = (src[None, :] <= query[:, None]) & (query[:, None] - src[None, :] <= Window)
    prob = gl.where(allowed, gl.exp2(gl.fma(logits, 0.125 * LOG2E, -lse_log2[:, None])), 0.0)
    if FWD_DISP:
        dv_sq = gl.maximum(cen[:, None] + v_sq[None, :] - 2.0 * scores, 0.0)
        cos_q = logits * 0.015625
        wt = prob * prob * gl.maximum(1.0 - cos_q * cos_q, 0.0)
        v = gl.sum(wt * dv_sq, 1)
        return v, v, v
    d = scores - cen[:, None]
    pd = prob * d
    return gl.sum(prob, 1), gl.sum(pd, 1), gl.sum(pd * d, 1)


@gluon.jit
def _variance_three_tile(q_desc, h_desc, k_desc, v_desc, LSE, Center, VSq, Variance,
                         T: gl.constexpr, Window: gl.constexpr, FWD_DISP: gl.constexpr):
    BT: gl.constexpr = 64
    BN: gl.constexpr = 64
    tile = gl.program_id(0)
    head = gl.program_id(1)
    q0 = tile * BT
    h_base = head * T

    qsm = gl.allocate_shared_memory(gl.bfloat16, [BT, 64], q_desc.layout)
    hsm = gl.allocate_shared_memory(gl.bfloat16, [BT, 64], h_desc.layout)
    ksm = gl.allocate_shared_memory(gl.bfloat16, [3, BN, 64], k_desc.layout)
    vsm = gl.allocate_shared_memory(gl.bfloat16, [3, BN, 64], v_desc.layout)
    qbar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    bar = gl.allocate_shared_memory(gl.int64, [3, 1], mbarrier.MBarrierLayout())
    mbarrier.init(qbar, count=1)
    for s in gl.static_range(3):
        mbarrier.init(bar.index(s), count=1)

    has_b1 = tile >= 1
    has_b2 = tile >= 2
    b0 = tile
    b1 = gl.maximum(tile - 1, 0)
    b2 = gl.maximum(tile - 2, 0) if FWD_DISP else gl.where(q0 + BT - 1 <= Window, 0, gl.maximum(tile - 2, 0))

    mbarrier.expect(qbar, 2 * BT * 64 * 2)
    tma.async_copy_global_to_shared(q_desc, [h_base + q0, 0], qbar, qsm)
    tma.async_copy_global_to_shared(h_desc, [h_base + q0, 0], qbar, hsm)
    _load_pair(k_desc, v_desc, bar, ksm, vsm, 0, h_base + b0 * BN, True, BN)
    _load_pair(k_desc, v_desc, bar, ksm, vsm, 1, h_base + b1 * BN, has_b1, BN)
    _load_pair(k_desc, v_desc, bar, ksm, vsm, 2, h_base + b2 * BN, has_b2, BN)

    mma: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, BN, 16])
    row_l: gl.constexpr = gl.SliceLayout(1, mma)
    col_l: gl.constexpr = gl.SliceLayout(0, mma)
    query = q0 + gl.arange(0, BT, row_l)
    cols = gl.arange(0, BN, col_l)
    zero_s = gl.zeros([BT, BN], gl.float32, mma)
    lse_log2 = gl.load(LSE + h_base + query) * LOG2E
    cen = gl.load(Center + h_base + query)

    mbarrier.wait(qbar, 0)
    mbarrier.wait(bar.index(0), 0)
    logits0 = warpgroup_mma(qsm, ksm.index(0).permute((1, 0)), zero_s, use_acc=False, is_async=True)
    scores0 = warpgroup_mma(hsm, vsm.index(0).permute((1, 0)), zero_s, use_acc=False, is_async=True)
    vsq0 = gl.load(VSq + h_base + b0 * BN + cols) if FWD_DISP else cols.to(gl.float32)
    logits0, scores0 = warpgroup_mma_wait(0, deps=[logits0, scores0])

    if has_b1:
        mbarrier.wait(bar.index(1), 0)
        logits1 = warpgroup_mma(qsm, ksm.index(1).permute((1, 0)), zero_s, use_acc=False, is_async=True)
        scores1 = warpgroup_mma(hsm, vsm.index(1).permute((1, 0)), zero_s, use_acc=False, is_async=True)
        vsq1 = gl.load(VSq + h_base + b1 * BN + cols) if FWD_DISP else cols.to(gl.float32)
        p0, m0, v0 = _tile_moments(logits0, scores0, lse_log2, cen, vsq0, query, cols, b0, Window, BN, FWD_DISP)
        logits1, scores1 = warpgroup_mma_wait(0, deps=[logits1, scores1])
        if has_b2:
            mbarrier.wait(bar.index(2), 0)
            logits2 = warpgroup_mma(qsm, ksm.index(2).permute((1, 0)), zero_s, use_acc=False, is_async=True)
            scores2 = warpgroup_mma(hsm, vsm.index(2).permute((1, 0)), zero_s, use_acc=False, is_async=True)
            vsq2 = gl.load(VSq + h_base + b2 * BN + cols) if FWD_DISP else cols.to(gl.float32)
            p1, m1, v1 = _tile_moments(logits1, scores1, lse_log2, cen, vsq1, query, cols, b1, Window, BN, FWD_DISP)
            logits2, scores2 = warpgroup_mma_wait(0, deps=[logits2, scores2])
            p2, m2, v2 = _tile_moments(logits2, scores2, lse_log2, cen, vsq2, query, cols, b2, Window, BN, FWD_DISP)
            v_seen = v0 + v1 + v2
            if FWD_DISP or tile == 2:
                var_out = gl.maximum(v_seen, 0.0)
            else:
                p_seen = p0 + p1 + p2
                m_seen = m0 + m1 + m2
                p_s = gl.maximum(p_seen, 0.02)
                p_u = gl.maximum(1.0 - p_seen, 0.0)
                var_between = gl.where(p_u > 0.01, (m_seen * m_seen) / (p_u + 0.02), 0.0)
                mu_s = m_seen / p_s
                var_in_s = gl.maximum(v_seen / p_s - mu_s * mu_s, 0.0)
                var_out = gl.maximum(v_seen + var_between + p_u * var_in_s, 0.0)
        else:
            _, _, v1 = _tile_moments(logits1, scores1, lse_log2, cen, vsq1, query, cols, b1, Window, BN, FWD_DISP)
            var_out = gl.maximum(v0 + v1, 0.0)
    else:
        _, _, v0 = _tile_moments(logits0, scores0, lse_log2, cen, vsq0, query, cols, b0, Window, BN, FWD_DISP)
        var_out = gl.maximum(v0, 0.0)

    gl.store(Variance + h_base + query, var_out)
    mbarrier.invalidate(qbar)
    for s in gl.static_range(3):
        mbarrier.invalidate(bar.index(s))


def variance_from_lse(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
                      hub: torch.Tensor, lse: torch.Tensor, center: torch.Tensor,
                      window: int, v_sq: torch.Tensor = None) -> torch.Tensor:
    """q, k, v, hub: (heads, T, 64) bf16; lse, center: (heads, T). Returns (heads, T) fp32: the variance at p of hub . v
    around center over the query's window, approximate past a context's first 192 queries (the keys not read get the
    read keys' variance and the mean that centers the window); or with v_sq (|v|^2; hub and center are then y and
    |y|^2) _tile_moments' dispersion sum over the keys within `window`."""
    h_tot, t, _ = q.shape
    variance = torch.empty((h_tot, t), device=q.device, dtype=torch.float32)
    tile = 64
    layout = gl.NVMMASharedLayout.get_default_for([tile, 64], gl.bfloat16)
    qd = TensorDescriptor.from_tensor(q.view(h_tot * t, 64), [tile, 64], layout)
    hd = TensorDescriptor.from_tensor(hub.view(h_tot * t, 64), [tile, 64], layout)
    kd = TensorDescriptor.from_tensor(k.view(h_tot * t, 64), [tile, 64], layout)
    vd = TensorDescriptor.from_tensor(v.view(h_tot * t, 64), [tile, 64], layout)
    fwd_disp = v_sq is not None
    vsq_arg = v_sq if fwd_disp else center
    _variance_three_tile[(t // tile, h_tot)](
        qd, hd, kd, vd, lse, center, vsq_arg, variance,
        T=t, Window=min(window, t), FWD_DISP=fwd_disp, num_warps=4)
    return variance


@torch.compile(dynamic=False)
def _prep_yv_sq(y5, v5, b: int, t: int):
    y_hm = y5.view(b, t, 8, 64).transpose(1, 2).contiguous()
    y_sq = y_hm.float().square().sum(dim=-1).reshape(-1, t).contiguous()
    v_sq = v5.float().square().sum(dim=-1).reshape(-1, t).contiguous()
    return y_hm, y_sq, v_sq


@triton.jit
def _fwd_disp_factor_kernel(Disp5, SqQ5, Out, T: tl.constexpr, CTX_PER_ROW: tl.constexpr):
    r = tl.program_id(0)
    pos = tl.arange(0, 2048)
    ctx = r * CTX_PER_ROW + pos // T
    tok = pos % T
    f_sq = tl.zeros((2048,), dtype=tl.float32)
    for h in tl.static_range(8):
        off = (ctx * 8 + h) * T + tok
        sq = tl.load(SqQ5 + off)
        f_sq += tl.load(Disp5 + off) / (sq * (1.0 / 64.0) + 1.0e-4)
    f_amp = tl.sqrt(tl.maximum(f_sq, 0.0))
    f_mean = tl.maximum(tl.sum(f_amp, 0) * (1.0 / 2048.0), 1.0e-12)
    fn = f_amp / f_mean
    tl.store(Out + r * 2048 + pos, tl.sqrt(fn * fn + 0.09))


def root4_fwd_disp_factor(q5, k5, v5, lse5, sq_q5, y5, rows: int) -> torch.Tensor:
    """Root 4's dispersion factor per position, (rows * 2048,) fp32: sqrt((f / the row's mean f)^2 + 0.09), f^2 the
    sum over block 5's heads of the dispersion sum on the keys at most 128 positions back (y: the head's attention
    output, from y5) divided by the query's mean square before its norm plus 1e-4 (sq_q5 / 64 + 1e-4)."""
    b, h, t, _ = q5.shape
    h_tot = b * h
    y_hm, y_sq, v_sq = _prep_yv_sq(y5, v5, b, t)
    disp5 = variance_from_lse(q5.view(h_tot, t, 64), k5.view(h_tot, t, 64), v5.view(h_tot, t, 64),
                              y_hm.view(h_tot, t, 64), lse5.view(h_tot, t), y_sq, 128, v_sq=v_sq)
    factor = torch.empty((rows * 2048,), device=q5.device, dtype=torch.float32)
    _fwd_disp_factor_kernel[(rows,)](disp5, sq_q5, factor, T=t, CTX_PER_ROW=2048 // t, num_warps=8)
    return factor
