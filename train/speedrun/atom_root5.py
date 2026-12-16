"""Forward-measured 1-hop Atom Root-6/Root-5 replay kernel."""
import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import (
    async_copy as cp, fence_async_shared, warpgroup_mma, warpgroup_mma_wait)

@gluon.jit
def _cap(z):
    return 15.0 * gl.inline_asm_elementwise(
        "tanh.approx.f32 $0, $1;", "=r,r", [z * (1.0 / 15.0)],
        dtype=gl.float32, is_pure=True, pack=1)


@gluon.jit
def _rcp_approx(x):
    return gl.inline_asm_elementwise(
        "rcp.approx.ftz.f32 $0, $1;", "=r,r", [x],
        dtype=gl.float32, is_pure=True, pack=1)


@gluon.jit
def _atom_lc_pre_gl(dots, tdot, mudot, dsqL,
                    m_sq, m_inv0, m_base_y, m_b1, m_b2, m_valid, m_clean_y, m_cap_clean, m_cw, m_kp, inv_msq, resvar,
                    eps: gl.constexpr):
    nudot = m_cw * tdot + m_kp * dots
    inv_out = gl.rsqrt(gl.maximum(m_sq + 2.0 * dots + dsqL, 1.0e-12) * (1.0 / 512.0) + eps)
    a_out = inv_out - m_inv0
    lin_out = a_out * m_b1 + inv_out * mudot
    alpha_proj = dots * inv_msq
    reslen = gl.maximum(dsqL - alpha_proj * dots, 0.0)
    quad_delta = resvar * reslen + alpha_proj * (2.0 * nudot - alpha_proj * m_b2)
    chg = (
        lin_out
        + (a_out * a_out) * m_b2
        + (2.0 * a_out * inv_out) * nudot
        + (inv_out * inv_out) * quad_delta
        - 0.5 * (lin_out * lin_out)
    )
    moved_y = m_clean_y + (a_out * m_base_y + inv_out * tdot)
    return (chg - (_cap(moved_y) - m_cap_clean)) * m_valid


@gluon.jit
def _hop1_move_gl(h_val, n_val, sq, inv0, sq_rt, s_val, scale_u, eps: gl.constexpr):
    denom = n_val * inv0 * sq_rt
    c_raw = h_val * _rcp_approx(gl.maximum(denom, 1.0e-12))
    valid_p = (gl.abs(c_raw) < 0.98) & (sq > 1.0e-12) & (n_val > 1.0e-12)
    c_k = gl.where(valid_p, c_raw, 0.0)
    sin_k = gl.sqrt(gl.maximum(1.0 - c_k * c_k, 1.0e-6))
    inv_p = gl.rsqrt((sq + s_val * s_val) * (1.0 / 512.0) + eps)
    dh = gl.where(valid_p, (s_val * n_val * sin_k) * inv_p + (inv_p * _rcp_approx(inv0) - 1.0) * h_val, 0.0)
    hp = gl.maximum(h_val + dh, 0.0)
    hm = gl.maximum(h_val, 0.0)
    gate = gl.where(valid_p, (hp - hm) * (hp + hm), 0.0)
    u = scale_u * gate
    return valid_p, c_k, sin_k, u



@gluon.jit
def _atom_1hop_r765_k(
    W5_F8, W6_F8, W7_F8, SC9, WCP5_SQ, WCP67_SQ,
    RR5, RR6, RR7,
    R5, C5, R6, C6, R7, C7,
    Lam6, Lam7, MeanDiag, SQ5, SQ6, SQ7,
    X_BF, LM_BF, MU_BF, Y_IDX, Meta8,
    Beta67Out, Rad67Out, Beta5Out, Rad5Out,
    S_SCALE_R6: gl.constexpr, S_FLOOR_R6: gl.constexpr,
    S_SCALE_R5: gl.constexpr, S_FLOOR_R5: gl.constexpr,
    K: gl.constexpr = 32,
):
    """Uniform-K (32 or 16) 1-hop Atom Root-6/5 WGMMA kernel (64/K tokens/CTA)."""
    NT_CTA: gl.constexpr = 64 // K
    N_MMA: gl.constexpr = 4 * NT_CTA
    pid = gl.program_id(0).to(gl.int64)
    tok0 = pid * NT_CTA
    eps: gl.constexpr = 1.1920928955078125e-7

    lay64_f8: gl.constexpr = gl.NVMMASharedLayout.get_default_for([64, 256], gl.float8e4nv)
    layv_f8: gl.constexpr = gl.NVMMASharedLayout.get_default_for([N_MMA, 256], gl.float8e4nv)
    w_stage = gl.allocate_shared_memory(gl.float8e4nv, [2, 64, 256], lay64_f8)
    v_stage = gl.allocate_shared_memory(gl.float8e4nv, [2, N_MMA, 256], layv_f8)
    sc_sm = gl.allocate_shared_memory(gl.float32, [N_MMA], gl.SwizzledSharedLayout(1, 1, 1, [0]))

    cp_f8: gl.constexpr = gl.BlockedLayout([1, 16], [4, 8], [4, 1], [1, 0])
    v_l: gl.constexpr = gl.BlockedLayout([1, 8], [1, 32], [4, 1], [1, 0])

    r64 = gl.arange(0, 64, gl.SliceLayout(1, cp_f8))
    cols = gl.arange(0, 256, gl.SliceLayout(0, cp_f8))
    off0 = cols[None, :]
    off1 = (256 + cols)[None, :]

    idx0 = gl.load(R5 + pid * 64 + r64).to(gl.int64)
    cp.async_copy_global_to_shared(w_stage.index(0), W5_F8 + idx0[:, None] * 512 + off0)
    cp.async_copy_global_to_shared(w_stage.index(1), W5_F8 + idx0[:, None] * 512 + off1)
    cp.commit_group()

    vr = gl.arange(0, N_MMA, gl.SliceLayout(1, v_l))
    vc = gl.arange(0, 256, gl.SliceLayout(0, v_l))
    tok_v = tok0 + (vr >> 2).to(gl.int64)
    vk = vr & 3
    tgt_v = gl.maximum(gl.load(Y_IDX + tok_v), 0).to(gl.int64)
    vp = gl.where(vk == 0, X_BF + tok_v * 512,
                  gl.where(vk == 1, LM_BF + tgt_v * 512, MU_BF + tok_v * 512))
    act = (vk < 3)[:, None]
    v0 = gl.load(vp[:, None] + vc[None, :], mask=act, other=0.0, eviction_policy="evict_first").to(gl.float32)
    v1 = gl.load(vp[:, None] + (256 + vc)[None, :], mask=act, other=0.0, eviction_policy="evict_first").to(gl.float32)
    am = gl.maximum(gl.maximum(gl.max(gl.abs(v0), 1), gl.max(gl.abs(v1), 1)), 1.0e-12)
    sc = gl.where(vk < 3, am * (1.0 / 448.0), 0.0)
    inv = 448.0 * _rcp_approx(am)
    v_stage.index(0).store(gl.minimum(gl.maximum(v0 * inv[:, None], -448.0), 448.0).to(gl.float8e4nv))
    v_stage.index(1).store(gl.minimum(gl.maximum(v1 * inv[:, None], -448.0), 448.0).to(gl.float8e4nv))
    sc_sm.store(sc)

    cp.wait_group(0)
    fence_async_shared()
    gl.thread_barrier()

    mma_f8: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, N_MMA, 32])
    row_l: gl.constexpr = gl.SliceLayout(1, mma_f8)
    col_l: gl.constexpr = gl.SliceLayout(0, mma_f8)
    rm = gl.arange(0, 64, row_l)
    cm = gl.arange(0, N_MMA, col_l)
    t_r = rm // K
    k_r = (rm % K).to(gl.int64)
    tok = tok0 + t_r.to(gl.int64)
    col_base = t_r * 4
    sc_v = sc_sm.load(col_l)

    lam6 = gl.load(Lam6); lam7 = gl.load(Lam7); lam67 = lam6 * lam7
    sc_w5 = gl.load(SC9 + 5); sc_w6 = gl.load(SC9 + 6); sc_w7 = gl.load(SC9 + 7)

    coeff = Meta8 + tok * 8
    m_sq = gl.load(coeff)
    m_inv0 = gl.rsqrt(m_sq * (1.0 / 512.0) + eps)
    m_base_y = gl.load(coeff + 1)
    m_b1 = gl.load(coeff + 2)
    m_b2 = gl.load(coeff + 3)
    m_valid = gl.load(coeff + 4)
    m_clean_y = gl.load(coeff + 5)
    m_cw = gl.load(coeff + 6)
    m_kp = gl.load(coeff + 7)
    m_cap_clean = _cap(m_clean_y)
    mean_diag = gl.load(MeanDiag + tok)
    inv_msq = _rcp_approx(gl.maximum(m_sq, 1.0e-10))
    resvar = (512.0 * mean_diag - m_b2 * inv_msq) * (1.0 / 511.0)

    # Tile 0: B5
    p0_q = warpgroup_mma(w_stage.index(0), v_stage.index(0).permute((1, 0)),
                         gl.zeros([64, N_MMA], gl.float32, mma_f8), use_acc=False, is_async=True)
    p0_q = warpgroup_mma(w_stage.index(1), v_stage.index(1).permute((1, 0)), p0_q, use_acc=True, is_async=True)
    r5_idx = gl.load(R5 + pid * 64 + rm).to(gl.int64)
    h5 = gl.load(C5 + pid * 64 + rm).to(gl.float32)
    n5 = gl.sqrt(gl.maximum(gl.load(RR5 + r5_idx), 1.0e-20))
    w5_sq = gl.load(WCP5_SQ + r5_idx)
    sq5 = gl.load(SQ5 + tok); inv0_5 = gl.rsqrt(sq5 * (1.0 / 512.0) + eps); sq5_rt = gl.sqrt(gl.maximum(sq5, 1.0e-12))
    sgn5 = 1.0 - 2.0 * (((tok ^ (tok >> 2)) & 1).to(gl.float32))
    s5 = gl.maximum(sq5_rt * S_SCALE_R5, S_FLOOR_R5) * sgn5
    vp5, ck5, sink5, u5 = _hop1_move_gl(h5, n5, sq5, inv0_5, sq5_rt, s5, lam67, eps)
    p0_q = warpgroup_mma_wait(0, deps=[p0_q]); gl.thread_barrier()

    idx1 = gl.load(R6 + pid * 64 + r64).to(gl.int64)
    cp.async_copy_global_to_shared(w_stage.index(0), W6_F8 + idx1[:, None] * 512 + off0)
    cp.async_copy_global_to_shared(w_stage.index(1), W6_F8 + idx1[:, None] * 512 + off1)
    cp.commit_group()

    p0 = p0_q * (sc_w5 * sc_v)[None, :]
    p_xL = gl.sum(gl.where(cm[None, :] == (col_base + 0)[:, None], p0, 0.0), 1)
    p_wy = gl.sum(gl.where(cm[None, :] == (col_base + 1)[:, None], p0, 0.0), 1)
    p_mu = gl.sum(gl.where(cm[None, :] == (col_base + 2)[:, None], p0, 0.0), 1)
    dL5 = _atom_lc_pre_gl(u5 * p_xL, u5 * p_wy, u5 * p_mu, (u5 * u5) * w5_sq,
                          m_sq, m_inv0, m_base_y, m_b1, m_b2, m_valid, m_clean_y, m_cap_clean, m_cw, m_kp, inv_msq, resvar, eps)
    al5 = gl.where(vp5, dL5 * _rcp_approx(s5), 0.0); is5 = _rcp_approx(sink5)
    gl.store(Beta5Out + pid * 64 + rm, gl.where(vp5, (al5 * _rcp_approx(gl.maximum(n5, 1.0e-12))) * is5, 0.0))
    rad5_s = gl.where(vp5, (al5 * ck5) * is5, 0.0) * _rcp_approx(sq5_rt)
    r5_0 = gl.sum(gl.where(t_r == 0, rad5_s, 0.0), 0)
    r5_1 = gl.sum(gl.where(t_r == 1, rad5_s, 0.0), 0)
    if NT_CTA == 2:
        gl.store(Rad5Out + tok0 + rm, gl.where(rm == 0, r5_0, r5_1), mask=(rm < 2))
    else:
        r5_2 = gl.sum(gl.where(t_r == 2, rad5_s, 0.0), 0)
        r5_3 = gl.sum(gl.where(t_r == 3, rad5_s, 0.0), 0)
        r5_v = gl.where(rm == 0, r5_0, gl.where(rm == 1, r5_1, gl.where(rm == 2, r5_2, r5_3)))
        gl.store(Rad5Out + tok0 + rm, r5_v, mask=(rm < 4))

    # Tile 1: B6
    sq6 = gl.load(SQ6 + tok); inv0_6 = gl.rsqrt(sq6 * (1.0 / 512.0) + eps); sq6_rt = gl.sqrt(gl.maximum(sq6, 1.0e-12))
    sgn6 = 1.0 - 2.0 * (((tok ^ (tok >> 1) ^ (tok >> 2)) & 1).to(gl.float32))
    s6 = gl.maximum(sq6_rt * S_SCALE_R6, S_FLOOR_R6) * sgn6
    cp.wait_group(0); fence_async_shared(); gl.thread_barrier()
    p1_q = warpgroup_mma(w_stage.index(0), v_stage.index(0).permute((1, 0)),
                         gl.zeros([64, N_MMA], gl.float32, mma_f8), use_acc=False, is_async=True)
    p1_q = warpgroup_mma(w_stage.index(1), v_stage.index(1).permute((1, 0)), p1_q, use_acc=True, is_async=True)
    r6_idx = gl.load(R6 + pid * 64 + rm).to(gl.int64)
    h6 = gl.load(C6 + pid * 64 + rm).to(gl.float32)
    n6 = gl.sqrt(gl.maximum(gl.load(RR6 + r6_idx), 1.0e-20))
    w6_sq = gl.load(WCP67_SQ + r6_idx)
    vp6, ck6, sink6, u6 = _hop1_move_gl(h6, n6, sq6, inv0_6, sq6_rt, s6, lam7, eps)
    p1_q = warpgroup_mma_wait(0, deps=[p1_q]); gl.thread_barrier()

    idx2 = gl.load(R7 + pid * 64 + r64).to(gl.int64)
    cp.async_copy_global_to_shared(w_stage.index(0), W7_F8 + idx2[:, None] * 512 + off0)
    cp.async_copy_global_to_shared(w_stage.index(1), W7_F8 + idx2[:, None] * 512 + off1)
    cp.commit_group()

    p1 = p1_q * (sc_w6 * sc_v)[None, :]
    p_xL = gl.sum(gl.where(cm[None, :] == (col_base + 0)[:, None], p1, 0.0), 1)
    p_wy = gl.sum(gl.where(cm[None, :] == (col_base + 1)[:, None], p1, 0.0), 1)
    p_mu = gl.sum(gl.where(cm[None, :] == (col_base + 2)[:, None], p1, 0.0), 1)
    dL6 = _atom_lc_pre_gl(u6 * p_xL, u6 * p_wy, u6 * p_mu, (u6 * u6) * w6_sq,
                          m_sq, m_inv0, m_base_y, m_b1, m_b2, m_valid, m_clean_y, m_cap_clean, m_cw, m_kp, inv_msq, resvar, eps)
    al6 = gl.where(vp6, dL6 * _rcp_approx(s6), 0.0); is6 = _rcp_approx(sink6)
    gl.store(Beta67Out + tok * (2 * K) + k_r, gl.where(vp6, (al6 * _rcp_approx(gl.maximum(n6, 1.0e-12))) * is6, 0.0))
    rad6_s = gl.where(vp6, (al6 * ck6) * is6, 0.0) * _rcp_approx(sq6_rt)
    r6_0 = gl.sum(gl.where(t_r == 0, rad6_s, 0.0), 0)
    r6_1 = gl.sum(gl.where(t_r == 1, rad6_s, 0.0), 0)
    r6_2 = gl.sum(gl.where(t_r == 2, rad6_s, 0.0), 0) if NT_CTA == 4 else r6_0
    r6_3 = gl.sum(gl.where(t_r == 3, rad6_s, 0.0), 0) if NT_CTA == 4 else r6_1

    # Tile 2: B7
    sq7 = gl.load(SQ7 + tok); inv0_7 = gl.rsqrt(sq7 * (1.0 / 512.0) + eps); sq7_rt = gl.sqrt(gl.maximum(sq7, 1.0e-12))
    sgn7 = 1.0 - 2.0 * (((tok ^ (tok >> 1) ^ (tok >> 3)) & 1).to(gl.float32))
    s7 = gl.maximum(sq7_rt * S_SCALE_R6, S_FLOOR_R6) * sgn7
    cp.wait_group(0); fence_async_shared(); gl.thread_barrier()
    p2_q = warpgroup_mma(w_stage.index(0), v_stage.index(0).permute((1, 0)),
                         gl.zeros([64, N_MMA], gl.float32, mma_f8), use_acc=False, is_async=True)
    p2_q = warpgroup_mma(w_stage.index(1), v_stage.index(1).permute((1, 0)), p2_q, use_acc=True, is_async=True)
    r7_idx = gl.load(R7 + pid * 64 + rm).to(gl.int64)
    h7 = gl.load(C7 + pid * 64 + rm).to(gl.float32)
    n7 = gl.sqrt(gl.maximum(gl.load(RR7 + r7_idx), 1.0e-20))
    w7_sq = gl.load(WCP67_SQ + 2048 + r7_idx)
    vp7, ck7, sink7, u7 = _hop1_move_gl(h7, n7, sq7, inv0_7, sq7_rt, s7, 1.0, eps)
    p2_q = warpgroup_mma_wait(0, deps=[p2_q])

    p2 = p2_q * (sc_w7 * sc_v)[None, :]
    p_xL = gl.sum(gl.where(cm[None, :] == (col_base + 0)[:, None], p2, 0.0), 1)
    p_wy = gl.sum(gl.where(cm[None, :] == (col_base + 1)[:, None], p2, 0.0), 1)
    p_mu = gl.sum(gl.where(cm[None, :] == (col_base + 2)[:, None], p2, 0.0), 1)
    dL7 = _atom_lc_pre_gl(u7 * p_xL, u7 * p_wy, u7 * p_mu, (u7 * u7) * w7_sq,
                          m_sq, m_inv0, m_base_y, m_b1, m_b2, m_valid, m_clean_y, m_cap_clean, m_cw, m_kp, inv_msq, resvar, eps)
    al7 = gl.where(vp7, dL7 * _rcp_approx(s7), 0.0); is7 = _rcp_approx(sink7)
    gl.store(Beta67Out + tok * (2 * K) + (K + k_r), gl.where(vp7, (al7 * _rcp_approx(gl.maximum(n7, 1.0e-12))) * is7, 0.0))
    rad7_s = gl.where(vp7, (al7 * ck7) * is7, 0.0) * _rcp_approx(sq7_rt)
    r7_0 = gl.sum(gl.where(t_r == 0, rad7_s, 0.0), 0)
    r7_1 = gl.sum(gl.where(t_r == 1, rad7_s, 0.0), 0)
    if NT_CTA == 2:
        rad67_val = gl.where(rm == 0, r6_0, gl.where(rm == 1, r7_0, gl.where(rm == 2, r6_1, r7_1)))
        gl.store(Rad67Out + tok0 * 2 + rm, rad67_val, mask=(rm < 4))
    else:
        r7_2 = gl.sum(gl.where(t_r == 2, rad7_s, 0.0), 0)
        r7_3 = gl.sum(gl.where(t_r == 3, rad7_s, 0.0), 0)
        rad67_val = gl.where(rm == 0, r6_0, gl.where(rm == 1, r7_0,
                    gl.where(rm == 2, r6_1, gl.where(rm == 3, r7_1,
                    gl.where(rm == 4, r6_2, gl.where(rm == 5, r7_2,
                    gl.where(rm == 6, r6_3, r7_3)))))))
        gl.store(Rad67Out + tok0 * 2 + rm, rad67_val, mask=(rm < 8))


def compute_atom_betas_r65(
    packed6, packed5, rr5, rr6, rr7,
    routes5, clean5, routes6, clean6, lam6, lam7, routes7, clean7,
    mean_diag, meta8, root5_inputs,
    chain_sigma: float = 0.014, s_mult_r6: float = 0.175, s_mult_r5: float = 0.175,
):
    f6_f8, wcp67_sq, wa_f8, wb_f8, fb_f8, sc9 = packed6
    f5_f8, wcp5_sq, w5_f8, _ = packed5
    x_bf, mid7_bf, lm_bf, mu_bf, y_idx, sq5, sq6, sq7 = root5_inputs
    n = sq6.shape[0]
    dev = sq6.device

    k5 = int(routes5.shape[1])
    k6 = int(routes6.shape[1])
    k7 = int(routes7.shape[1])
    beta67 = torch.empty((n, k6 + k7), device=dev, dtype=torch.float32)
    rad67 = torch.empty((n, 2), device=dev, dtype=torch.float32)
    beta5 = torch.empty((n, k5), device=dev, dtype=torch.float32)
    rad5 = torch.empty((n,), device=dev, dtype=torch.float32)

    assert k5 == k6 == k7 and k5 in (16, 32), f"expected uniform route width 16 or 32, got {(k5, k6, k7)}"
    _atom_1hop_r765_k[(n // (64 // k5),)](
        w5_f8, wa_f8, wb_f8, sc9, wcp5_sq, wcp67_sq,
        rr5, rr6, rr7,
        routes5, clean5, routes6, clean6, routes7, clean7,
        lam6, lam7, mean_diag, sq5, sq6, sq7,
        x_bf, lm_bf, mu_bf, y_idx, meta8,
        beta67, rad67, beta5, rad5,
        S_SCALE_R6=chain_sigma * s_mult_r6,
        S_FLOOR_R6=chain_sigma * 1.0e-6 * (512.0 ** 0.5) * s_mult_r6,
        S_SCALE_R5=chain_sigma * s_mult_r5,
        S_FLOOR_R5=chain_sigma * 1.0e-6 * (512.0 ** 0.5) * s_mult_r5,
        K=k5, num_warps=4, maxnreg=96, enable_fp_fusion=True,
    )
    return beta67, rad67, beta5, rad5, f5_f8, f6_f8, fb_f8, sc9
