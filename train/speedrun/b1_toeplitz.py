"""Rank-one B1 attention with token/head-specific signed epsilon-normalization.
Per-64-token-block exact unit-factor bitmasks allow every clean causal window
and every clean (query_block, key_block) pair to execute on pipelined Hopper
TMA+WGMMA tables while computing exact signed/epsilon-scaled attention on any
block containing a non-unit factor, with LSE written consistently everywhere."""
import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import (
    fence_async_shared, mbarrier, tma, warpgroup_mma, warpgroup_mma_wait)
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor
from ptx_helpers import _bf16


@torch.no_grad()
def prepare_b1_tables(c_q: torch.Tensor, c_k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                      window: int = 1024, max_t: int = 2048, out: dict = None):
    """Extract exact rank-1 axis, head RMS norms, log2-score table L_tab[8, W+1], and 17-block BF16 Toeplitz tables."""
    dev = c_q.device
    row_norms = c_q.float().square().sum(1)
    best_mask = (row_norms == row_norms.max()).float()
    axis = best_mask @ c_q.float()
    axis = axis / axis.norm().clamp_min(1e-12)
    q_dir = (c_q.float() @ axis).view(8, 64)
    k_dir = (c_k.float() @ axis).view(8, 64)
    q_rms = q_dir.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-12)
    k_rms = k_dir.square().mean(-1, keepdim=True).sqrt().clamp_min(1e-12)
    q_u = q_dir / q_rms
    k_u = k_dir / k_rms
    q0, q1 = q_u[:, :32], q_u[:, 32:]
    k0, k1 = k_u[:, :32], k_u[:, 32:]
    c_coeff = q0 * k0 + q1 * k1
    s_coeff = q1 * k0 - q0 * k1
    c_tab = cos[:window + 1].float()
    s_tab = sin[:window + 1].float()
    L_tab = ((c_coeff @ c_tab.T + s_coeff @ s_tab.T) * (0.125 * 1.4426950408889634)).contiguous()
    E_pos = torch.exp2(L_tab)

    n_blk = window // 64 + 1  # 17
    d_idx = torch.arange(n_blk, device=dev)[:, None, None]
    i_idx = torch.arange(64, device=dev)[None, :, None]
    j_idx = torch.arange(64, device=dev)[None, None, :]
    lag = 64 * d_idx + i_idx - j_idx
    valid = (lag >= 0) & (lag <= window)
    safe_lag = lag.clamp(0, window)
    M_pos_f32 = torch.where(valid[None], E_pos[:, safe_lag], torch.zeros(1, device=dev))
    M_pos = M_pos_f32.to(torch.bfloat16).contiguous()
    M_pos_rowsum = M_pos_f32.sum(dim=-1).contiguous()  # [8, 17, 64] exact FP32 block row sums!
    MT_pos1024 = M_pos.transpose(-2, -1).contiguous()

    d2 = torch.arange(2, device=dev)[:, None, None]
    lag_tv = 64 * d2 + j_idx - i_idx
    val_tv = (lag_tv >= 0) & (lag_tv <= 64)
    sl_tv = lag_tv.clamp(0, 64)
    MT_pos64 = torch.where(val_tv[None], E_pos[:, sl_tv], torch.zeros(1, device=dev)).to(torch.bfloat16).contiguous()

    cs_pos = torch.cumsum(E_pos, dim=1)
    pos_idx = torch.arange(max_t, device=dev).clamp(max=window)
    denom_pos = cs_pos[:, pos_idx]
    inv_denom_pos = (1.0 / denom_pos).contiguous()
    lse_pos = torch.log(denom_pos).contiguous()
    min_rms = torch.minimum(q_rms.min(), k_rms.min()).reshape(1).contiguous()

    if out is not None:
        out['axis_f32'].copy_(axis)
        out['q_rms'].copy_(q_rms.squeeze(-1))
        out['k_rms'].copy_(k_rms.squeeze(-1))
        out['min_rms'].copy_(min_rms)
        out['L_tab'].copy_(L_tab)
        out['M_pos'].copy_(M_pos)
        out['M_pos_rowsum'].copy_(M_pos_rowsum)
        out['MT_pos1024'].copy_(MT_pos1024)
        out['MT_pos64'].copy_(MT_pos64)
        out['inv_denom_pos'].copy_(inv_denom_pos)
        out['lse_pos'].copy_(lse_pos)
        return out
    return dict(
        axis_f32=axis.contiguous(), q_rms=q_rms.squeeze(-1).contiguous(), k_rms=k_rms.squeeze(-1).contiguous(),
        min_rms=min_rms, L_tab=L_tab, M_pos=M_pos, M_pos_rowsum=M_pos_rowsum,
        MT_pos1024=MT_pos1024, MT_pos64=MT_pos64,
        inv_denom_pos=inv_denom_pos, lse_pos=lse_pos,
    )


@triton.jit
def _normalized_scale(amplitude):
    square = amplitude * amplitude + 1.1920928955078125e-7
    return tl.inline_asm_elementwise(
        "{ .reg .f32 r; sqrt.rn.f32 r, $2; div.rn.f32 $0, $1, r; }", "=f,f,f",
        [amplitude, square], dtype=tl.float32, is_pure=True, pack=1)


@gluon.jit
def _rcp_approx(x):
    return gl.inline_asm_elementwise("rcp.approx.ftz.f32 $0, $1;", "=f,f", [x], dtype=gl.float32, is_pure=True, pack=1)


@gluon.jit
def _b1_toeplitz_exact_gseq_gluon(
    mpos_desc, v_desc, MPosRowSum, InvDenPos, LsePos, L_tab, Factors, NonUnitMask, Out, LSE,
    B: gl.constexpr, T: gl.constexpr, W: gl.constexpr, N_BLK: gl.constexpr,
    G: gl.constexpr, STAGES: gl.constexpr,
):
    """Exact Rank-1 Block-1 Attention in Hopper Gluon with per-64-token-block bitmasks.
    Always stores exact LSE for every sequence/tile so downstream key_l1/tv_exact are 100% consistent."""
    gh = gl.program_id(0)
    tile = T // 64 - 1 - gl.program_id(1)
    start = tile * 64
    grp = gh // 8
    h = gh % 8
    v_base = gh * T
    m_head_base = h * N_BLK * 64
    N_DIM: gl.constexpr = G * 64

    first = gl.maximum(0, (start - W) // 64)
    stop = tile + 1
    n_iter = stop - first

    # Exact bitmask for causal blocks [first, stop) (note T <= 2048 -> stop <= 32)
    hi_mask = gl.where(stop < 32, (1 << stop) - 1, -1)
    lo_mask = ~((1 << first) - 1)
    win_mask = hi_mask & lo_mask

    msm = gl.allocate_shared_memory(gl.bfloat16, [STAGES, 64, 64], mpos_desc.layout)
    vsm = gl.allocate_shared_memory(gl.bfloat16, [STAGES, 64, N_DIM], v_desc.layout)
    bar = gl.allocate_shared_memory(gl.int64, [STAGES, 1], mbarrier.MBarrierLayout())
    st_lay: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [4, 1], [1, 0])

    is_fast = (gl.load(NonUnitMask + grp * G * 8 + h) & win_mask) == 0
    for sub_id in gl.static_range(1, G):
        is_fast = is_fast & ((gl.load(NonUnitMask + (grp * G + sub_id) * 8 + h) & win_mask) == 0)

    if is_fast:
        NBYTES: gl.constexpr = (64 * 64 + 64 * N_DIM) * 2
        for j in gl.static_range(STAGES):
            mbarrier.init(bar.index(j), count=1)
        for j in gl.static_range(STAGES):
            blk = first + j
            act = blk < stop
            safe_blk = gl.minimum(blk, stop - 1)
            mbarrier.expect(bar.index(j), NBYTES, pred=act)
            tma.async_copy_global_to_shared(mpos_desc, [m_head_base + (tile - safe_blk) * 64, 0], bar.index(j), msm.index(j), pred=act)
            tma.async_copy_global_to_shared(v_desc, [v_base + safe_blk * 64, 0], bar.index(j), vsm.index(j), pred=act)

        o_lay: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, N_DIM, 16])
        numer = gl.full([64, N_DIM], 0.0, gl.float32, o_lay)

        if STAGES == 3:
            for idx in range(n_iter):
                blk = first + idx
                slot = idx % 3
                phase = (idx // 3) & 1
                mbarrier.wait(bar.index(slot), phase)
                numer = warpgroup_mma(msm.index(slot), vsm.index(slot), numer, use_acc=(idx > 0), is_async=True)
                numer = warpgroup_mma_wait(1, deps=[numer])
                if idx >= 1:
                    prev_slot = (idx - 1) % 3
                    nxt_blk = blk - 1 + 3
                    if nxt_blk < stop:
                        gl.thread_barrier()
                        mbarrier.expect(bar.index(prev_slot), NBYTES)
                        tma.async_copy_global_to_shared(mpos_desc, [m_head_base + (tile - nxt_blk) * 64, 0], bar.index(prev_slot), msm.index(prev_slot))
                        tma.async_copy_global_to_shared(v_desc, [v_base + nxt_blk * 64, 0], bar.index(prev_slot), vsm.index(prev_slot))
            numer = warpgroup_mma_wait(0, deps=[numer])
        else:
            for idx in range(n_iter):
                blk = first + idx
                slot = idx & 1
                phase = (idx >> 1) & 1
                mbarrier.wait(bar.index(slot), phase)
                numer = warpgroup_mma(msm.index(slot), vsm.index(slot), numer, use_acc=(idx > 0), is_async=True)
                numer = warpgroup_mma_wait(0, deps=[numer])
                gl.thread_barrier()
                nxt_blk = blk + 2
                if nxt_blk < stop:
                    mbarrier.expect(bar.index(slot), NBYTES)
                    tma.async_copy_global_to_shared(mpos_desc, [m_head_base + (tile - nxt_blk) * 64, 0], bar.index(slot), msm.index(slot))
                    tma.async_copy_global_to_shared(v_desc, [v_base + nxt_blk * 64, 0], bar.index(slot), vsm.index(slot))

        for j in gl.static_range(STAGES):
            mbarrier.invalidate(bar.index(j))

        qpos_o = start + gl.arange(0, 64, gl.SliceLayout(1, o_lay))
        inv_d = gl.load(InvDenPos + h.to(gl.int64) * 2048 + qpos_o)
        lse_p = gl.load(LsePos + h.to(gl.int64) * 2048 + qpos_o)
        for sub_id in gl.static_range(G):
            gl.store(LSE + ((grp * G + sub_id).to(gl.int64) * 8 + h) * T + qpos_o, lse_p)
        gl.thread_barrier()
        vsm.index(0).store(_bf16(numer * inv_d[:, None]))
        gl.thread_barrier()
        out_bf = vsm.index(0).load(st_lay)
        rm = start + gl.arange(0, 64, gl.SliceLayout(1, st_lay))
        cn = gl.arange(0, N_DIM, gl.SliceLayout(0, st_lay))
        sub = cn // 64
        d_col = cn % 64
        seq = grp * G + sub
        gl.store(Out + (seq[None, :].to(gl.int64) * T + rm[:, None].to(gl.int64)) * 512 + (h * 64 + d_col)[None, :], out_bf)
    else:
        VBYTES: gl.constexpr = 64 * N_DIM * 2
        MVBYTES: gl.constexpr = (64 * 64 + 64 * N_DIM) * 2
        s_lay: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 64, 16])
        v_left: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=s_lay, k_width=2)
        qoff_s = gl.arange(0, 64, gl.SliceLayout(1, s_lay))
        qpos = start + qoff_s
        kpos = gl.arange(0, 64, gl.SliceLayout(0, s_lay))
        tab_off = h.to(gl.int64) * (W + 1)
        rm_s = start + gl.arange(0, 64, gl.SliceLayout(1, st_lay))
        cn64 = gl.arange(0, 64, gl.SliceLayout(0, st_lay))
        for sub_i in gl.static_range(G):
            seq_i = grp * G + sub_i
            mask_i = gl.load(NonUnitMask + seq_i * 8 + h)
            sub_clean = (mask_i & win_mask) == 0
            num_i = gl.full([64, 64], 0.0, gl.float32, s_lay)
            if sub_clean:
                for j in gl.static_range(2):
                    mbarrier.init(bar.index(j), count=1)
                for j in gl.static_range(2):
                    blk = first + j
                    act = blk < stop
                    safe_blk = gl.minimum(blk, stop - 1)
                    mbarrier.expect(bar.index(j), MVBYTES, pred=act)
                    tma.async_copy_global_to_shared(mpos_desc, [m_head_base + (tile - safe_blk) * 64, 0], bar.index(j), msm.index(j), pred=act)
                    tma.async_copy_global_to_shared(v_desc, [v_base + safe_blk * 64, 0], bar.index(j), vsm.index(j), pred=act)
                for idx in range(n_iter):
                    blk = first + idx
                    slot = idx & 1
                    phase = (idx >> 1) & 1
                    mbarrier.wait(bar.index(slot), phase)
                    v_sub = vsm.index(slot).slice(sub_i * 64, 64, dim=1)
                    num_i = warpgroup_mma(msm.index(slot), v_sub, num_i, use_acc=(idx > 0), is_async=True)
                    num_i = warpgroup_mma_wait(0, deps=[num_i])
                    gl.thread_barrier()
                    nxt_blk = blk + 2
                    if nxt_blk < stop:
                        mbarrier.expect(bar.index(slot), MVBYTES)
                        tma.async_copy_global_to_shared(mpos_desc, [m_head_base + (tile - nxt_blk) * 64, 0], bar.index(slot), msm.index(slot))
                        tma.async_copy_global_to_shared(v_desc, [v_base + nxt_blk * 64, 0], bar.index(slot), vsm.index(slot))
                for j in gl.static_range(2):
                    mbarrier.invalidate(bar.index(j))
                gl.store(LSE + (seq_i.to(gl.int64) * 8 + h) * T + qpos, gl.load(LsePos + h.to(gl.int64) * 2048 + qpos))
                inv_i = gl.load(InvDenPos + h.to(gl.int64) * 2048 + qpos)
            else:
                q_clean = ((mask_i >> tile) & 1) == 0
                sq_v = gl.load(Factors + ((seq_i.to(gl.int64) * 8 + h) * 2) * T + qpos)
                denom = gl.full([64], 0.0, gl.float32, gl.SliceLayout(1, s_lay))
                mbarrier.init(bar.index(0), count=1)
                for idx in range(n_iter):
                    blk = first + idx
                    k_start = blk * 64
                    blk_clean = q_clean & (((mask_i >> blk) & 1) == 0)
                    if blk_clean:
                        d_blk = tile - blk
                        mbarrier.expect(bar.index(0), MVBYTES)
                        tma.async_copy_global_to_shared(mpos_desc, [m_head_base + d_blk * 64, 0], bar.index(0), msm.index(0))
                        tma.async_copy_global_to_shared(v_desc, [v_base + k_start, 0], bar.index(0), vsm.index(0))
                        denom += gl.load(MPosRowSum + (h.to(gl.int64) * N_BLK + d_blk) * 64 + qoff_s)
                        mbarrier.wait(bar.index(0), idx & 1)
                        v_sub = vsm.index(0).slice(sub_i * 64, 64, dim=1)
                        num_i = warpgroup_mma(msm.index(0), v_sub, num_i, use_acc=(idx > 0), is_async=True)
                        num_i = warpgroup_mma_wait(0, deps=[num_i])
                        gl.thread_barrier()
                    else:
                        mbarrier.expect(bar.index(0), VBYTES)
                        tma.async_copy_global_to_shared(v_desc, [v_base + k_start, 0], bar.index(0), vsm.index(0))
                        sk_v = gl.load(Factors + ((seq_i.to(gl.int64) * 8 + h) * 2) * T + T + k_start + kpos)
                        lag = qpos[:, None] - (k_start + kpos)[None, :]
                        valid = (lag >= 0) & (lag <= W)
                        safe_lag = gl.where(valid, lag, 0)
                        l_val = gl.load(L_tab + tab_off + safe_lag, mask=valid, other=0.0)
                        mass = gl.where(valid, gl.exp2((sq_v[:, None] * sk_v[None, :]) * l_val), 0.0)
                        denom += gl.sum(mass, axis=1)
                        prob = gl.convert_layout(mass.to(gl.bfloat16), v_left)
                        mbarrier.wait(bar.index(0), idx & 1)
                        v_sub = vsm.index(0).slice(sub_i * 64, 64, dim=1)
                        num_i = warpgroup_mma(prob, v_sub, num_i, use_acc=(idx > 0), is_async=True)
                        num_i, prob = warpgroup_mma_wait(0, deps=[num_i, prob])
                        gl.thread_barrier()
                mbarrier.invalidate(bar.index(0))
                lg2_d = gl.inline_asm_elementwise(
                    "{ .reg .f32 f0, f1; mov.b32 f1, $1; lg2.approx.f32 f0, f1; mov.b32 $0, f0; }",
                    "=r,r", [denom], dtype=gl.float32, is_pure=True, pack=1)
                gl.store(LSE + (seq_i.to(gl.int64) * 8 + h) * T + qpos, lg2_d * 0.6931471805599453)
                inv_i = _rcp_approx(denom)
            gl.thread_barrier()
            msm.index(0).store(_bf16(num_i * inv_i[:, None]))
            gl.thread_barrier()
            out_i = msm.index(0).load(st_lay)
            gl.store(Out + (seq_i.to(gl.int64) * T + rm_s[:, None].to(gl.int64)) * 512 + (h * 64 + cn64)[None, :], out_i)


def b1_toeplitz_exact_gseq(v_packed, tbl, factors, non_unit_mask, lse_b1, window, out, g_seq: int = 2, stages: int = 3):
    bg, h, t, ndim = v_packed.shape
    b = bg * g_seq
    mlay = gl.NVMMASharedLayout.get_default_for([64, 64], gl.bfloat16)
    vlay = gl.NVMMASharedLayout.get_default_for([64, ndim], gl.bfloat16)
    n_blk = window // 64 + 1
    mdesc = TensorDescriptor.from_tensor(tbl['M_pos'].view(h * n_blk * 64, 64), [64, 64], mlay)
    vdesc = TensorDescriptor.from_tensor(v_packed.view(bg * h * t, ndim), [64, ndim], vlay)
    if t >= 2048:
        stages = 2
    _b1_toeplitz_exact_gseq_gluon[(bg * h, t // 64)](
        mdesc, vdesc, tbl['M_pos_rowsum'], tbl['inv_denom_pos'], tbl['lse_pos'], tbl['L_tab'],
        factors, non_unit_mask, out, lse_b1,
        B=b, T=t, W=window, N_BLK=n_blk, G=g_seq, STAGES=stages, num_warps=4)
    return out


@gluon.jit
def _b1_toeplitz_key_l1_gluon(
    mt_desc, h_desc, InvDenPos, L_tab, Factors, NonUnitMask, LSE,
    OutMap, ValueOut, VALUE_LAYER: gl.constexpr, VALUE_TOKEN: gl.constexpr,
    ROWS: gl.constexpr, VE1, Dots, T: gl.constexpr, Window: gl.constexpr, N_BLK: gl.constexpr,
    ReceiverSeeds=None, TokenIds=None,
):
    """Exact Block-1 Receiver with exact causal bitmask [max(0, first-16), last) + clean-pair MT_pos TMA WGMMA."""
    head = gl.program_id(0)
    tile = gl.program_id(1)
    k0 = tile * 64
    base = head * T
    seq = head // 8
    h = head % 8
    layer_row = gl.load(OutMap + seq)
    mt_head_base = h * N_BLK * 64

    first = tile
    last = gl.minimum((k0 + 63 + Window) // 64 + 1, T // 64)
    near = gl.minimum(last, first + 2)
    b1 = gl.minimum(last, near + 2)
    b2 = gl.minimum(last, near + 6)
    if ReceiverSeeds is not None:
        idx_s = (layer_row * 29 + (h + 7 * tile) % 29) % 256
        ph = (gl.load(ReceiverSeeds + idx_s).to(gl.int32) >> 21) & 7
        last = gl.where(ph < 4, b1, gl.where(ph < 6, b2, last))

    mt_sm = gl.allocate_shared_memory(gl.bfloat16, [2, 64, 64], mt_desc.layout)
    hsm = gl.allocate_shared_memory(gl.bfloat16, [2, 64, 64], h_desc.layout)
    bar = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    o_lay: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 64, 16])
    st_lay: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [4, 1], [1, 0])
    rq_s = gl.arange(0, 64, gl.SliceLayout(1, st_lay))
    raw64 = gl.full([64, 64], 0.0, gl.float32, o_lay)

    # Query blocks [first, last) have denominators depending on key blocks [max(0, first - W//64), last).
    kl_first = gl.maximum(0, first - (Window // 64))
    kl_hi = gl.where(last < 32, (1 << last) - 1, -1)
    kl_lo = ~((1 << kl_first) - 1)
    mask_i = gl.load(NonUnitMask + seq * 8 + h)
    is_fast = (mask_i & (kl_hi & kl_lo)) == 0

    if is_fast:
        for j in gl.static_range(2):
            mbarrier.init(bar.index(j), count=1)
        for j in gl.static_range(2):
            it0 = first + j
            act = it0 < last
            safe_it = gl.minimum(it0, last - 1)
            mbarrier.expect(bar.index(j), 2 * 64 * 64 * 2, pred=act)
            tma.async_copy_global_to_shared(mt_desc, [mt_head_base + (safe_it - tile) * 64, 0], bar.index(j), mt_sm.index(j), pred=act)
            tma.async_copy_global_to_shared(h_desc, [base + safe_it * 64, 0], bar.index(j), hsm.index(j), pred=act)

        for it in range(first, last):
            n = it - first
            slot = n & 1
            phase = (n >> 1) & 1
            mbarrier.wait(bar.index(slot), phase)
            ht_w = (gl.where(it < b1, 1.0, gl.where(it < b2, 2.0, 4.0)) if ReceiverSeeds is not None else 1.0)
            inv_d = gl.load(InvDenPos + h.to(gl.int64) * 2048 + it * 64 + rq_s) * ht_w
            h_sc = _bf16(hsm.index(slot).load(st_lay).to(gl.float32) * inv_d[:, None])
            gl.thread_barrier()
            hsm.index(slot).store(h_sc)
            fence_async_shared()
            gl.thread_barrier()
            raw64 = warpgroup_mma(mt_sm.index(slot), hsm.index(slot), raw64, use_acc=(n > 0), is_async=True)
            raw64 = warpgroup_mma_wait(0, deps=[raw64])
            gl.thread_barrier()
            nxt = it + 2
            if nxt < last:
                mbarrier.expect(bar.index(slot), 2 * 64 * 64 * 2)
                tma.async_copy_global_to_shared(mt_desc, [mt_head_base + (nxt - tile) * 64, 0], bar.index(slot), mt_sm.index(slot))
                tma.async_copy_global_to_shared(h_desc, [base + nxt * 64, 0], bar.index(slot), hsm.index(slot))
        for j in gl.static_range(2):
            mbarrier.invalidate(bar.index(j))
    else:
        LOG2E: gl.constexpr = 1.4426950408889634
        a_left: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=o_lay, k_width=2)
        kpos = k0 + gl.arange(0, 64, gl.SliceLayout(1, o_lay))
        qoff = gl.arange(0, 64, gl.SliceLayout(0, o_lay))
        sk_v = gl.load(Factors + ((seq.to(gl.int64) * 8 + h) * 2) * T + T + kpos)
        tab_off = h.to(gl.int64) * (Window + 1)
        mbarrier.init(bar.index(0), count=1)
        for it in range(first, last):
            n = it - first
            q_start = it * 64
            mbarrier.expect(bar.index(0), 64 * 64 * 2)
            tma.async_copy_global_to_shared(h_desc, [base + q_start, 0], bar.index(0), hsm.index(0))
            qpos = q_start + qoff
            sq_v = gl.load(Factors + ((seq.to(gl.int64) * 8 + h) * 2) * T + qpos)
            lse_q = gl.load(LSE + head.to(gl.int64) * T + qpos) * LOG2E
            lag = qpos[None, :] - kpos[:, None]
            valid = (lag >= 0) & (lag <= Window)
            safe_lag = gl.where(valid, lag, 0)
            l_val = gl.load(L_tab + tab_off + safe_lag, mask=valid, other=0.0)
            ht_w = (gl.where(it < b1, 1.0, gl.where(it < b2, 2.0, 4.0)) if ReceiverSeeds is not None else 1.0)
            w_m = gl.where(valid, gl.exp2((sk_v[:, None] * sq_v[None, :]) * l_val - lse_q[None, :]) * ht_w, 0.0)
            prob = gl.convert_layout(_bf16(w_m), a_left)
            mbarrier.wait(bar.index(0), n & 1)
            raw64 = warpgroup_mma(prob, hsm.index(0), raw64, use_acc=(n > 0), is_async=True)
            raw64, prob = warpgroup_mma_wait(0, deps=[raw64, prob])
            gl.thread_barrier()
        mbarrier.invalidate(bar.index(0))

    rows_o = k0 + gl.arange(0, 64, gl.SliceLayout(1, o_lay))
    dims_o = gl.arange(0, 64, gl.SliceLayout(0, o_lay))
    row_g = (layer_row % ROWS).to(gl.int64) * T + rows_o.to(gl.int64)
    table_row = gl.load(TokenIds + row_g).to(gl.int64)
    lexical = gl.load(VE1 + table_row[:, None] * 512 + h * 64 + dims_o[None, :])
    projection = gl.sum(raw64 * lexical.to(gl.float32), axis=1)
    gl.store(Dots + row_g * 8 + h, projection)

    gl.thread_barrier()
    hsm.index(0).store(raw64.to(gl.bfloat16))
    gl.thread_barrier()
    v_rows = k0 + gl.arange(0, 64, gl.SliceLayout(1, st_lay))
    v_cols = gl.arange(0, 64, gl.SliceLayout(0, st_lay))
    gl.store(ValueOut + layer_row.to(gl.int64) * VALUE_LAYER + v_rows[:, None].to(gl.int64) * VALUE_TOKEN + v_cols[None, :] + h * 64, hsm.index(0).load(st_lay))


def b1_toeplitz_key_l1(hub, tbl, factors, non_unit_mask, lse_b1, layers, packed, batch_rows, gate_args, t, window, receiver_seeds=None):
    l1_h = batch_rows * 8
    lay = gl.NVMMASharedLayout.get_default_for([64, 64], gl.bfloat16)
    n_blk = 17
    mt_desc = TensorDescriptor.from_tensor(tbl['MT_pos1024'].view(8 * n_blk * 64, 64), [64, 64], lay)
    h_desc = TensorDescriptor.from_tensor(hub[:l1_h].contiguous().view(l1_h * t, 64), [64, 64], lay)
    gate_sources, dots, token_ids = gate_args[0], gate_args[1], gate_args[2]
    _b1_toeplitz_key_l1_gluon[(l1_h, t // 64)](
        mt_desc, h_desc, tbl['inv_denom_pos'], tbl['L_tab'], factors, non_unit_mask, lse_b1,
        layers, packed, packed.stride(0), packed.stride(1),
        batch_rows, gate_sources[0], dots, T=t, Window=min(window, t), N_BLK=n_blk,
        ReceiverSeeds=receiver_seeds, TokenIds=token_ids, num_warps=4, enable_fp_fusion=True)


@gluon.jit
def _b1_toeplitz_tv_exact_gluon(
    mt_desc, proj_desc, InvDenPos, L_tab, Factors, NonUnitMask, LSE,
    Out, OutMap, OUT_LAYER: gl.constexpr, OUT_TOKEN: gl.constexpr,
    Gates, Ids, Dest,
    ROWS: gl.constexpr, T: gl.constexpr, HAS_LEX: gl.constexpr = True, WRITE_OUT: gl.constexpr = True,
):
    """Exact W=64 Block-1 Token-Value with exact causal bitmask [max(0, tile-16), min(tile+2, T//64))."""
    bh = gl.program_id(0)
    tile = gl.program_id(1)
    k0 = tile * 64
    seq = bh // 8
    h = bh % 8
    layer = gl.load(OutMap + seq)
    has_next = (k0 + 64) < T
    k1_safe = gl.minimum(k0 + 64, T - 64)
    mt_base = h * 128

    mt_sm = gl.allocate_shared_memory(gl.bfloat16, [2, 64, 64], mt_desc.layout)
    psm = gl.allocate_shared_memory(gl.bfloat16, [2, 64, 64], proj_desc.layout)
    bar = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    o_lay: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 64, 16])
    st_lay: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [4, 1], [1, 0])
    rq_s = gl.arange(0, 64, gl.SliceLayout(1, st_lay))
    acc = gl.full([64, 64], 0.0, gl.float32, o_lay)
    LOG2E: gl.constexpr = 1.4426950408889634

    tv_first = gl.maximum(0, tile - 16)
    tv_stop = gl.minimum(tile + 2, T // 64)
    tv_hi = gl.where(tv_stop < 32, (1 << tv_stop) - 1, -1)
    tv_lo = ~((1 << tv_first) - 1)
    mask_i = gl.load(NonUnitMask + seq * 8 + h)
    is_fast = (mask_i & (tv_hi & tv_lo)) == 0

    if is_fast:
        for j in gl.static_range(2):
            mbarrier.init(bar.index(j), count=1)
        mbarrier.expect(bar.index(0), 2 * 64 * 64 * 2)
        tma.async_copy_global_to_shared(mt_desc, [mt_base, 0], bar.index(0), mt_sm.index(0))
        tma.async_copy_global_to_shared(proj_desc, [seq * T + k0, h * 64], bar.index(0), psm.index(0))
        mbarrier.expect(bar.index(1), 2 * 64 * 64 * 2, pred=has_next)
        tma.async_copy_global_to_shared(mt_desc, [mt_base + 64, 0], bar.index(1), mt_sm.index(1), pred=has_next)
        tma.async_copy_global_to_shared(proj_desc, [seq * T + k1_safe, h * 64], bar.index(1), psm.index(1), pred=has_next)

        mbarrier.wait(bar.index(0), 0)
        inv0 = gl.load(InvDenPos + h.to(gl.int64) * 2048 + k0 + rq_s)
        p0_scaled = _bf16(psm.index(0).load(st_lay).to(gl.float32) * inv0[:, None])
        gl.thread_barrier()
        psm.index(0).store(p0_scaled)
        fence_async_shared()
        gl.thread_barrier()
        acc = warpgroup_mma(mt_sm.index(0), psm.index(0), acc, use_acc=False, is_async=True)
        acc = warpgroup_mma_wait(0, deps=[acc])

        if has_next:
            mbarrier.wait(bar.index(1), 0)
            inv1 = gl.load(InvDenPos + h.to(gl.int64) * 2048 + k0 + 64 + rq_s)
            p1_scaled = _bf16(psm.index(1).load(st_lay).to(gl.float32) * inv1[:, None])
            gl.thread_barrier()
            psm.index(1).store(p1_scaled)
            fence_async_shared()
            gl.thread_barrier()
            acc = warpgroup_mma(mt_sm.index(1), psm.index(1), acc, is_async=True)
            acc = warpgroup_mma_wait(0, deps=[acc])
        for j in gl.static_range(2):
            mbarrier.invalidate(bar.index(j))
    else:
        a_left: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=o_lay, k_width=2)
        kpos = k0 + gl.arange(0, 64, gl.SliceLayout(1, o_lay))
        qoff = gl.arange(0, 64, gl.SliceLayout(0, o_lay))
        sk_v = gl.load(Factors + ((seq.to(gl.int64) * 8 + h) * 2) * T + T + kpos)
        tab_off = h.to(gl.int64) * 1025
        for j in gl.static_range(2):
            mbarrier.init(bar.index(j), count=1)
        mbarrier.expect(bar.index(0), 64 * 64 * 2)
        tma.async_copy_global_to_shared(proj_desc, [seq * T + k0, h * 64], bar.index(0), psm.index(0))
        mbarrier.expect(bar.index(1), 64 * 64 * 2, pred=has_next)
        tma.async_copy_global_to_shared(proj_desc, [seq * T + k1_safe, h * 64], bar.index(1), psm.index(1), pred=has_next)

        qpos0 = k0 + qoff
        sq0 = gl.load(Factors + ((seq.to(gl.int64) * 8 + h) * 2) * T + qpos0)
        lse0 = gl.load(LSE + bh.to(gl.int64) * T + qpos0) * LOG2E
        lag0 = qpos0[None, :] - kpos[:, None]
        v0 = (lag0 >= 0) & (lag0 <= 64)
        l0 = gl.load(L_tab + tab_off + gl.where(v0, lag0, 0), mask=v0, other=0.0)
        p0 = gl.convert_layout(_bf16(gl.where(v0, gl.exp2((sk_v[:, None] * sq0[None, :]) * l0 - lse0[None, :]), 0.0)), a_left)
        mbarrier.wait(bar.index(0), 0)
        acc = warpgroup_mma(p0, psm.index(0), acc, use_acc=False, is_async=True)
        acc, p0 = warpgroup_mma_wait(0, deps=[acc, p0])

        if has_next:
            qpos1 = k0 + 64 + qoff
            sq1 = gl.load(Factors + ((seq.to(gl.int64) * 8 + h) * 2) * T + qpos1)
            lse1 = gl.load(LSE + bh.to(gl.int64) * T + qpos1) * LOG2E
            lag1 = qpos1[None, :] - kpos[:, None]
            v1 = (lag1 >= 0) & (lag1 <= 64)
            l1 = gl.load(L_tab + tab_off + gl.where(v1, lag1, 0), mask=v1, other=0.0)
            p1 = gl.convert_layout(_bf16(gl.where(v1, gl.exp2((sk_v[:, None] * sq1[None, :]) * l1 - lse1[None, :]), 0.0)), a_left)
            mbarrier.wait(bar.index(1), 0)
            acc = warpgroup_mma(p1, psm.index(1), acc, is_async=True)
            acc, p1 = warpgroup_mma_wait(0, deps=[acc, p1])
        for j in gl.static_range(2):
            mbarrier.invalidate(bar.index(j))

    if WRITE_OUT:
        gl.thread_barrier()
        psm.index(0).store(_bf16(acc))
        gl.thread_barrier()
        out_bf = psm.index(0).load(st_lay)
        start = (layer - ROWS).to(gl.int64) * OUT_LAYER + h * 64
        rk = k0 + gl.arange(0, 64, gl.SliceLayout(1, st_lay))
        rc = gl.arange(0, 64, gl.SliceLayout(0, st_lay))
        gl.store(Out + start + rk[:, None].to(gl.int64) * OUT_TOKEN + rc[None, :], out_bf)

    if HAS_LEX:
        rows_o = k0 + gl.arange(0, 64, gl.SliceLayout(1, o_lay))
        dims_o = gl.arange(0, 64, gl.SliceLayout(0, o_lay))
        tok = (layer % ROWS).to(gl.int64) * T + rows_o.to(gl.int64)
        z = gl.load(Gates + tok * 8 + h).to(gl.float32)
        gate = 2.0 * _rcp_approx(1.0 + gl.exp2(-z * LOG2E))
        contribution = acc * gate[:, None]
        word = gl.load(Ids + tok).to(gl.int32)
        offset = (word[:, None].to(gl.int64) * 8 + h) * 64 + dims_o[None, :]
        gl.atomic_add(Dest + offset, contribution, sem='relaxed')


def b1_toeplitz_tv_exact(proj1, tbl, factors, non_unit_mask, lse_b1, out, out_map, lexical=None, write_out: bool = True):
    b, t, w = proj1.shape
    lay = gl.NVMMASharedLayout.get_default_for([64, 64], gl.bfloat16)
    mtdesc = TensorDescriptor.from_tensor(tbl['MT_pos64'].view(8 * 2 * 64, 64), [64, 64], lay)
    pdesc = TensorDescriptor.from_tensor(proj1.view(b * t, 512), [64, 64], lay)
    has_lex = lexical is not None
    gates, ids, dest = lexical if has_lex else (proj1, proj1, proj1)
    _b1_toeplitz_tv_exact_gluon[(b * 8, t // 64)](
        mtdesc, pdesc, tbl['inv_denom_pos'], tbl['L_tab'], factors, non_unit_mask, lse_b1,
        out, out_map, out.stride(0), out.stride(1),
        gates[0] if has_lex else proj1, ids, dest,
        ROWS=b, T=t, HAS_LEX=has_lex, WRITE_OUT=write_out, num_warps=4)


@triton.jit
def _b0_mix_norm_word_gate_axis_k(
    WordBlk0, Delta, LamR, WordBlk1, WordXn1, WordXnGate, WordSq, WordTailSq, WordCount,
    WGate, GateWord, Axis, WordA, EPS: tl.constexpr, BR: tl.constexpr, COMPUTE_GATE_SQ: tl.constexpr,
):
    """Bit-exact word-level B0 residual add + lam_r[1] + RMSNorm + exact 1-thread B1 GateWord + B1 Axis dot."""
    w0 = tl.program_id(0) * BR
    cnt = tl.load(WordCount).to(tl.int32)
    if w0 >= cnt:
        return
    rows = w0 + tl.arange(0, BR)
    valid = rows < cnt
    col = tl.arange(0, 512)
    off = rows[:, None].to(tl.int64) * 512 + col[None, :]
    out = tl.load(WordBlk0 + off, mask=valid[:, None], other=0.0).to(tl.float32) + tl.load(Delta + off, mask=valid[:, None], other=0.0).to(tl.float32)
    lr = tl.load(LamR + 1).to(tl.float32)
    blk = lr * out
    tl.store(WordBlk1 + off, blk.to(tl.bfloat16), mask=valid[:, None])
    sq = tl.sum(blk * blk, 1) * (1.0 / 512.0)
    if COMPUTE_GATE_SQ:
        tsq = tl.sum(tl.where(col[None, :] >= 32, blk * blk, 0.0), 1)
        tl.store(WordSq + rows, sq, mask=valid)
        tl.store(WordTailSq + rows, tsq, mask=valid)
    inv = tl.rsqrt(sq + EPS)
    xn = blk * inv[:, None]
    xn_bf = xn.to(tl.bfloat16)
    tl.store(WordXn1 + off, xn_bf, mask=valid[:, None])
    if COMPUTE_GATE_SQ:
        g_off = rows[:, None].to(tl.int64) * 32 + col[None, :]
        tl.store(WordXnGate + g_off, xn, mask=valid[:, None] & (col[None, :] < 32))
    xn_f = xn_bf.to(tl.float32)
    ax = tl.load(Axis + col).to(tl.float32)
    tl.store(WordA + rows, tl.sum(xn_f * ax[None, :], 1), mask=valid)
    # Exact 32-col gate dot for all 8 heads directly from xn_f in registers (zero RAW hazard, zero HBM load!)
    c32_m = col < 32
    for h in tl.static_range(8):
        wg = tl.load(WGate + h * 32 + col, mask=c32_m, other=0.0).to(tl.float32)
        g_bf = tl.sum(xn_f * wg[None, :], axis=1).to(tl.bfloat16)
        tl.store(GateWord + rows * 8 + h, g_bf, mask=valid)


@gluon.jit
def _word_b1_v_ve_fused_k(
    x_desc, w_desc, GateWord, VE, Ids, Reps, WordCount, VWord,
    M: gl.constexpr, BM: gl.constexpr, BK: gl.constexpr, STAGES: gl.constexpr,
):
    """Fused BM=64 BN=64 (1 head/CTA) B1 V-proj + precomputed-gate VE1 combine on U unique words (zero raw_v HBM!)."""
    KS: gl.constexpr = 512 // BK
    pid = gl.program_id(0)
    pm = pid // 8
    h = pid % 8
    m0 = pm * BM
    cnt = gl.load(WordCount).to(gl.int32)
    if m0 >= cnt:
        return
    x_sm = gl.allocate_shared_memory(gl.bfloat16, [STAGES, BM, BK], x_desc.layout)
    w_sm = gl.allocate_shared_memory(gl.bfloat16, [STAGES, 64, BK], w_desc.layout)
    bar = gl.allocate_shared_memory(gl.int64, [STAGES, 1], mbarrier.MBarrierLayout())
    nbytes: gl.constexpr = (BM + 64) * BK * 2
    for s in gl.static_range(STAGES):
        mbarrier.init(bar.index(s), count=1)
        mbarrier.expect(bar.index(s), nbytes)
        tma.async_copy_global_to_shared(x_desc, [m0, s * BK], bar.index(s), x_sm.index(s))
        tma.async_copy_global_to_shared(w_desc, [h * 64, s * BK], bar.index(s), w_sm.index(s))
    mma_lay: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 64, 16])
    acc = gl.zeros([BM, 64], gl.float32, mma_lay)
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
            tma.async_copy_global_to_shared(w_desc, [h * 64, nxt * BK], bar.index(ps), w_sm.index(ps))
    acc = warpgroup_mma_wait(0, deps=[acc])
    for s in gl.static_range(STAGES):
        mbarrier.invalidate(bar.index(s))
    st_lay: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [4, 1], [1, 0])
    gl.thread_barrier()
    ep_sm_l: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BM, 64], gl.bfloat16)
    ep_sm = x_sm._reinterpret(gl.bfloat16, [STAGES * BK // 64, BM, 64], ep_sm_l).index(0)
    ep_sm.store(acc.to(gl.bfloat16))
    gl.thread_barrier()
    rv = ep_sm.load(st_lay).to(gl.float32)
    rm = gl.arange(0, BM, gl.SliceLayout(1, st_lay))
    rd = gl.arange(0, 64, gl.SliceLayout(0, st_lay))
    rows = m0 + rm
    valid = rows < cnt
    g_bf = gl.load(GateWord + rows * 8 + h, mask=valid, other=0.0)
    gain = 2.0 / (1.0 + gl.exp2(-g_bf.to(gl.float32) * 1.4426950408889634))
    pos = gl.load(Reps + rows, mask=valid, other=0).to(gl.int32)
    word = gl.load(Ids + pos, mask=valid, other=0).to(gl.int32)
    ve = gl.load(VE + word[:, None].to(gl.int64) * 512 + h * 64 + rd[None, :], mask=valid[:, None], other=0.0).to(gl.float32)
    out = (rv + gain[:, None] * ve).to(gl.bfloat16)
    gl.store(VWord + (rows[:, None].to(gl.int64) * 8 + h) * 64 + rd[None, :], out, mask=valid[:, None])


@triton.jit
def _scatter_b1_all_k(
    WordBlk1, WordXn1, WordXnGate, WordSq, WordTailSq, VWord, GateWord, AWord, Slots,
    Blk1Out, Xn1Out, XnGateOut, GateSqOut, VOut, GateOut, Factors, NonUnitMask, QRms, KRms,
    B: tl.constexpr, T: tl.constexpr, G: tl.constexpr, BM: tl.constexpr,
    WRITE_XN_FULL: tl.constexpr, WRITE_GATE: tl.constexpr,
):
    """Single fused token-level scatter for B1: blk1 + v_packed + factors + non_unit_mask (+ optional xn1/gate)."""
    tile = tl.program_id(0)
    h = tl.program_id(1)
    pos = tile * BM + tl.arange(0, BM)
    seq = pos // T
    time = pos % T
    grp = seq // G
    sub = seq % G
    ws = tl.load(Slots + pos).to(tl.int32)
    d = tl.arange(0, 64)
    w_h_off = (ws[:, None].to(tl.int64) * 8 + h) * 64 + d[None, :]
    v = tl.load(VWord + w_h_off)
    dst_row = ((grp * 8 + h) * T + time).to(tl.int64)
    tl.store(VOut + dst_row[:, None] * (G * 64) + sub[:, None] * 64 + d[None, :], v)
    tok_h_off = (pos[:, None].to(tl.int64) * 8 + h) * 64 + d[None, :]
    tl.store(Blk1Out + tok_h_off, tl.load(WordBlk1 + w_h_off))
    if WRITE_XN_FULL:
        tl.store(Xn1Out + tok_h_off, tl.load(WordXn1 + w_h_off))
        if h == 0:
            d32 = d < 32
            xg = tl.load(WordXnGate + ws[:, None].to(tl.int64) * 32 + d[None, :], mask=d32[None, :], other=0.0)
            tl.store(XnGateOut + pos[:, None].to(tl.int64) * 32 + d[None, :], xg, mask=d32[None, :])
            tl.store(GateSqOut + pos, tl.load(WordSq + ws))
            tl.store(GateSqOut + (B * T) + pos, tl.load(WordTailSq + ws))
    if WRITE_GATE:
        g = tl.load(GateWord + ws * 8 + h)
        tl.store(GateOut + pos * 8 + h, g)
    amplitude = tl.load(AWord + ws)
    sq = _normalized_scale(amplitude * tl.load(QRms + h))
    sk = _normalized_scale(amplitude * tl.load(KRms + h))
    off = ((seq * 8 + h) * 2) * T + time
    tl.store(Factors + off, sq)
    tl.store(Factors + off + T, sk)
    if tl.max(((sq != 1.0) | (sk != 1.0)).to(tl.int32), axis=0) != 0:
        blk_id = ((tile * BM) % T) >> 6
        tl.atomic_or(NonUnitMask + (tile * BM // T) * 8 + h, 1 << blk_id)


def b0_mix_and_proj_v_b1_word(
    word_blk0, delta_word, lam_r, xn1_out, w_v, ve, w_gate, tbl, token_ids, word_plan, b, t,
    gate_squares=None, g_seq: int = 2, write_xn_full: bool = True, write_gate: bool = True, pre_v_wait=None,
):
    """Bit-exact collapsed word-level B0 mix_norm + B1 V/VE proj + fused token scatter."""
    m = b * t
    dev = word_blk0.device
    reps, slots, count = word_plan[0], word_plan[1], word_plan[2]
    w_blk1 = torch.empty((m, 512), dtype=word_blk0.dtype, device=dev)
    w_xn1 = torch.empty((m, 512), dtype=word_blk0.dtype, device=dev)
    w_xng = torch.empty((m, 32), dtype=torch.float32, device=dev) if write_xn_full else w_blk1
    w_sq = torch.empty((m,), dtype=torch.float32, device=dev) if write_xn_full else w_blk1
    w_tsq = torch.empty((m,), dtype=torch.float32, device=dev) if write_xn_full else w_blk1
    w_gate_out = torch.empty((m, 8), dtype=torch.bfloat16, device=dev)
    w_a = torch.empty((m,), dtype=torch.float32, device=dev)
    _b0_mix_norm_word_gate_axis_k[(m // 2,)](
        word_blk0, delta_word, lam_r, w_blk1, w_xn1, w_xng, w_sq, w_tsq, count,
        w_gate, w_gate_out, tbl['axis_f32'], w_a,
        EPS=1.1920928955078125e-7, BR=2, COMPUTE_GATE_SQ=write_xn_full, num_warps=2, enable_fp_fusion=True)
    if pre_v_wait is not None:
        pre_v_wait()
    v_word = torch.empty((m, 8, 64), dtype=word_blk0.dtype, device=dev)
    l64 = gl.NVMMASharedLayout.get_default_for([64, 64], gl.bfloat16)
    x_desc = TensorDescriptor.from_tensor(w_xn1, [64, 64], l64)
    w_desc = TensorDescriptor.from_tensor(w_v, [64, 64], l64)
    _word_b1_v_ve_fused_k[((m // 64) * 8,)](
        x_desc, w_desc, w_gate_out, ve, token_ids.view(-1), reps, count, v_word,
        M=m, BM=64, BK=64, STAGES=3, num_warps=4)
    blk1 = torch.empty((b, t, 512), dtype=word_blk0.dtype, device=dev)
    xn_gate = torch.empty((b, t, 32), dtype=torch.float32, device=dev) if write_xn_full else blk1
    v_packed = torch.empty((b // g_seq, 8, t, g_seq * 64), dtype=word_blk0.dtype, device=dev)
    gate_tok = torch.empty((b, t, 8), dtype=torch.bfloat16, device=dev)
    factors = torch.empty((b, 8, 2, t), dtype=torch.float32, device=dev)
    non_unit_mask = torch.zeros((b, 8), dtype=torch.int32, device=dev)
    _scatter_b1_all_k[(m // 32, 8)](
        w_blk1, w_xn1, w_xng, w_sq, w_tsq, v_word, w_gate_out, w_a, slots,
        blk1, xn1_out, xn_gate, (gate_squares if gate_squares is not None else blk1),
        v_packed, gate_tok, factors, non_unit_mask, tbl['q_rms'], tbl['k_rms'],
        B=b, T=t, G=g_seq, BM=32, WRITE_XN_FULL=write_xn_full, WRITE_GATE=write_gate, num_warps=4)
    return blk1, (xn_gate if write_xn_full else torch.empty((1,), device=dev, dtype=torch.float32)), v_packed, gate_tok, factors, non_unit_mask
