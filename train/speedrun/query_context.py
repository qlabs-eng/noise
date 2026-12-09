"""Directional value-score estimates for the Cut query draw, and the position factor for Root 4."""
import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import (
    mbarrier, tma, warpgroup_mma, warpgroup_mma_wait)
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

LOG2E = gl.constexpr(1.4426950408889634)


@gluon.jit
def _score_variance_gluon(q_desc, k_desc, v_desc, h_desc, Lse, Center, Variance,
                          T: gl.constexpr, W: gl.constexpr, ROWS: gl.constexpr, FIRST: gl.constexpr,
                          Square=None, GroupA=None, GroupE=None):
    """Estimate unseen score dispersion from the current and preceding 64-key tiles via Hopper TMA + WGMMA,
    and optionally accumulate per-(head, 64-token group) L1 and L2 importance sums for polar-support allocation."""
    head = gl.program_id(0)
    row = head * T
    start = gl.program_id(1) * 64

    qsm = gl.allocate_shared_memory(gl.bfloat16, [64, 64], q_desc.layout)
    hsm = gl.allocate_shared_memory(gl.bfloat16, [64, 64], h_desc.layout)
    ksm = gl.allocate_shared_memory(gl.bfloat16, [2, 64, 64], k_desc.layout)
    vsm = gl.allocate_shared_memory(gl.bfloat16, [2, 64, 64], v_desc.layout)
    qbar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    pbar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    mbarrier.init(qbar, count=1)
    mbarrier.init(pbar, count=1)

    mma_l: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 64, 16])
    r = gl.arange(0, 64, gl.SliceLayout(1, mma_l))
    k_col = gl.arange(0, 64, gl.SliceLayout(0, mma_l))
    diag_ok = r[:, None] >= k_col[None, :]
    zero64 = gl.zeros([64, 64], gl.float32, mma_l)

    if start > 0:
        mbarrier.expect(pbar, 2 * 64 * 64 * 2)
        tma.async_copy_global_to_shared(k_desc, [row + start - 64, 0], pbar, ksm.index(0))
        tma.async_copy_global_to_shared(v_desc, [row + start - 64, 0], pbar, vsm.index(0))

    mbarrier.expect(qbar, 4 * 64 * 64 * 2)
    tma.async_copy_global_to_shared(q_desc, [row + start, 0], qbar, qsm)
    tma.async_copy_global_to_shared(h_desc, [row + start, 0], qbar, hsm)
    tma.async_copy_global_to_shared(k_desc, [row + start, 0], qbar, ksm.index(1))
    tma.async_copy_global_to_shared(v_desc, [row + start, 0], qbar, vsm.index(1))
    qpos = start + r
    lse_l2 = gl.load(Lse + row + qpos) * LOG2E
    cen = gl.load(Center + row + qpos)
    mbarrier.wait(qbar, 0)

    ld = warpgroup_mma(qsm, ksm.index(1).permute((1, 0)), zero64, use_acc=False, is_async=True)
    sd = warpgroup_mma(hsm, vsm.index(1).permute((1, 0)), zero64, use_acc=False, is_async=True)
    ld, sd = warpgroup_mma_wait(0, deps=[ld, sd])
    p = gl.where(diag_ok, gl.exp2(gl.fma(ld, 0.125 * LOG2E, -lse_l2[:, None])), 0.0)
    d = sd - cen[:, None]
    pd = p * d
    seen = gl.sum(p, 1)
    m1 = gl.sum(pd, 1)
    m2 = gl.sum(pd * d, 1)

    if start > 0:
        mbarrier.wait(pbar, 0)
        lp = warpgroup_mma(qsm, ksm.index(0).permute((1, 0)), zero64, use_acc=False, is_async=True)
        sp = warpgroup_mma(hsm, vsm.index(0).permute((1, 0)), zero64, use_acc=False, is_async=True)
        lp, sp = warpgroup_mma_wait(0, deps=[lp, sp])
        pp = gl.exp2(gl.fma(lp, 0.125 * LOG2E, -lse_l2[:, None]))
        if W < 128:
            lag = (r[:, None] + 64) - k_col[None, :]
            pp = gl.where(lag <= W, pp, 0.0)
        dp = sp - cen[:, None]
        pdp = pp * dp
        seen += gl.sum(pp, 1)
        m1 += gl.sum(pdp, 1)
        m2 += gl.sum(pdp * dp, 1)

    mbarrier.invalidate(qbar)
    mbarrier.invalidate(pbar)
    tail = gl.maximum(1.0 - seen, 0.0)
    inv = 1.0 / gl.maximum(seen, 0.02)
    within = gl.maximum(m2 * inv - (m1 * inv) * (m1 * inv), 0.0)
    between = gl.where(tail > 0.01, m1 * m1 / (tail + 0.02), 0.0)
    var = m2 + tail * within + between
    gl.store(Variance + row + qpos, var)
    if GroupA is not None:
        sq_v = gl.load(Square + row + qpos)
        ok = ((var >= 0.0) & (var <= 3.402823466e38) & (sq_v >= 0.0) & (sq_v <= 3.402823466e38))
        c_var = gl.where(ok, var, 0.0)
        c_sq = gl.where(ok, sq_v, 0.0)
        a2 = c_var / gl.maximum(c_sq + 6.4e-5, 1.0e-20)
        a = gl.sqrt(a2)
        g_off = head * (T // 64) + gl.program_id(1)
        gl.store(GroupA + g_off, gl.sum(a, 0))
        gl.store(GroupE + g_off, gl.sum(a2, 0))


def variance_from_lse(q, k, v, hub, lse, center, window, out=None, rows=0, first=8, square=None, group_s=None):
    """Estimate the directional score variance used in the inclusion masses for each head's queries."""
    heads, t, _ = q.shape
    variance = torch.empty_like(lse) if out is None else out
    lay = gl.NVMMASharedLayout.get_default_for([64, 64], gl.bfloat16)
    qd = TensorDescriptor.from_tensor(q.view(heads * t, 64), [64, 64], lay)
    kd = TensorDescriptor.from_tensor(k.view(heads * t, 64), [64, 64], lay)
    vd = TensorDescriptor.from_tensor(v.view(heads * t, 64), [64, 64], lay)
    hd = TensorDescriptor.from_tensor(hub.view(heads * t, 64), [64, 64], lay)
    ga = group_s[0] if group_s is not None else None
    ge = group_s[1] if group_s is not None else None
    _score_variance_gluon[(heads - rows * (8 - first), t // 64)](
        qd, kd, vd, hd, lse, center, variance, t, min(window, t), rows, first,
        Square=square, GroupA=ga, GroupE=ge, num_warps=4)
    return variance


@torch.compile(dynamic=False)
def root4_position_factor(concentration, raw_query_sq):
    """Scale Root 4's position draw by each head's attention concentration divided by its raw query mean square plus 0.0001."""
    amplitude = (concentration / (raw_query_sq * (1 / 64) + 0.0001)).sum(dim=1).clamp_min(0).sqrt().view(-1, 2048)
    relative = amplitude / amplitude.mean(dim=1, keepdim=True).clamp_min(1e-12)
    return (relative.square() + 0.09).sqrt().flatten()
