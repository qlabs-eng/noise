"""Root 6's replay, blocks 6 and 7 in one Gluon (Hopper) kernel: each token's frame moves through the two blocks'
routed MLP neurons to the readout, whose curvature term is approximated by its mean."""
import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import (
    async_copy as cp, fence_async_shared, warpgroup_mma, warpgroup_mma_wait)
from visit_chain import _bf16
import fwht

EPS = torch.finfo(torch.float32).eps


@triton.jit
def _prepare_vectors(X6, Steps, XB, V, Frame, VP, XH, SQ, I0, I1, F, EPS_: tl.constexpr, BR: tl.constexpr):
    """Per token: the four readout vectors and MLP 7's input xb as bf16 rows of VP, their Walsh-Hadamard transforms
    under the frame's signs (F, XH), xb's squared norm, and MLP 6's inverse input RMS, clean and after each move."""
    row = tl.program_id(0) * BR + tl.arange(0, BR)
    col = tl.arange(0, 512)
    off = row[:, None] * 512 + col[None, :]
    sign = tl.load(Frame + col).to(tl.float32)[None, :]
    x6 = tl.load(X6 + off).to(tl.float32)
    sq6 = tl.sum(x6 * x6, 1)
    step = tl.load(Steps + row)
    xh6 = fwht._butterfly(x6 * sign, BR)
    inv0 = tl.rsqrt(sq6 * (1.0 / 512.0) + EPS_)
    inv1 = tl.rsqrt((sq6[:, None] + (2.0 * step[:, None]) * xh6 + (step * step * 512.0)[:, None]) * (1.0 / 512.0) + EPS_)
    tl.store(I0 + row, inv0)
    tl.store(I1 + off, inv1)
    xb = tl.load(XB + off).to(tl.float32)
    tl.store(SQ + row, tl.sum(xb * xb, 1))
    tl.store(XH + off, fwht._butterfly(xb * sign, BR))
    vp_base = row[:, None] * (5 * 512) + col[None, :]
    tl.store(VP + vp_base + 4 * 512, xb.to(tl.bfloat16))
    for s in tl.static_range(4):
        v = tl.load(V[s] + off).to(tl.float32)
        tl.store(VP + vp_base + s * 512, v.to(tl.bfloat16))
        tl.store(F[s] + off, fwht._butterfly(v * sign, BR))


@gluon.jit
def _cap(z):
    """15 * tanh(z / 15)."""
    decay = gl.exp2((-2.0 * 1.4426950408889634 / 15.0) * gl.abs(z))
    magnitude = 15.0 * ((1.0 - decay) / (1.0 + decay))
    return gl.where(z < 0.0, -magnitude, magnitude)


@gluon.jit
def _store_lin_u(buf, product, return_u: gl.constexpr):
    """Stores a (64, 8) product's even columns (the four readout vectors') as bf16 high and low parts; returns the
    odd columns' sum (xb's) if return_u."""
    ll: gl.constexpr = gl.BlockedLayout([1, 2], [4, 8], [4, 1], [1, 0])
    lin4, xb4 = gl.split(gl.reshape(gl.convert_layout(product, ll), [64, 4, 2]))
    hi = lin4.to(gl.bfloat16)
    lo = (lin4 - hi.to(gl.float32)).to(gl.bfloat16)
    parts = gl.permute(gl.reshape(gl.join(hi, lo), [64, 8]), (1, 0))
    buf.store(parts)
    if return_u:
        return gl.sum(xb4, 1)


@gluon.jit
def _compose_joint(WA, WB, FB, RA, RB, VP, token, maps, norm_maps, panels, vectors, sm6, sm7, mma1: gl.constexpr):
    """From a token's 64 routed rows of block 6's writer (WA) and block 7's reader (FB) and writer (WB): maps[0] =
    WA @ [WA; FB]^T, norm_maps[0] = WB @ [WB; WA]^T, panels = WA's and WB's products with the readout vectors.
    Returns WA @ xb."""
    layout: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [4, 1], [1, 0])
    r = gl.arange(0, 64, gl.SliceLayout(1, layout))
    cols = gl.arange(0, 64, gl.SliceLayout(0, layout))
    fw_stage = sm6._reinterpret(gl.bfloat16, [2, 128, 64],
                                gl.NVMMASharedLayout.get_default_for([128, 64], gl.bfloat16))
    wb_stage = sm7.index(0)._reinterpret(gl.bfloat16, [2, 64, 64],
                                         gl.NVMMASharedLayout.get_default_for([64, 64], gl.bfloat16))
    vec_stage = vectors._reinterpret(gl.bfloat16, [2, 8, 64],
                                     gl.NVMMASharedLayout.get_default_for([8, 64], gl.bfloat16))
    z8 = gl.zeros([8, 64], gl.bfloat16, layout)
    vec_stage.index(0).store(z8)
    vec_stage.index(1).store(z8)
    gl.thread_barrier()
    a = gl.load(RA + token * 64 + r).to(gl.int32)
    b = gl.load(RB + token * 64 + r).to(gl.int32)
    mma: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 128, 16])
    mma64: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 64, 16])
    small: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 8, 16])
    pa = gl.zeros([64, 8], gl.float32, small)
    pb = gl.zeros([64, 8], gl.float32, small)
    vrows = gl.arange(0, 8, gl.SliceLayout(1, layout))
    src_r = gl.where(vrows == 1, 4, vrows >> 1)
    vmask = ((vrows == 0) | (vrows == 1) | (vrows == 2) | (vrows == 4) | (vrows == 6))[:, None] & (cols < 64)[None, :]
    first = gl.zeros([64, 128], gl.float32, mma)
    bb = gl.zeros([64, 64], gl.float32, mma64)
    ba = gl.zeros([64, 64], gl.float32, mma64)
    off0 = cols[None, :]
    cp.async_copy_global_to_shared(wb_stage.index(0), WB + b[:, None] * 512 + off0)
    cp.async_copy_global_to_shared(fw_stage.index(0).slice(0, 64), WA + a[:, None] * 512 + off0)
    cp.async_copy_global_to_shared(fw_stage.index(0).slice(64, 64), FB + b[:, None] * 512 + off0)
    cp.async_copy_global_to_shared(vec_stage.index(0), VP + token * 2560 + src_r[:, None] * 512 + off0, mask=vmask)
    cp.commit_group()
    for slab in gl.static_range(8):
        s = slab & 1
        ns = (slab + 1) & 1
        if slab + 1 < 8:
            offn = ((slab + 1) * 64 + cols)[None, :]
            cp.async_copy_global_to_shared(wb_stage.index(ns), WB + b[:, None] * 512 + offn)
            cp.async_copy_global_to_shared(fw_stage.index(ns).slice(0, 64), WA + a[:, None] * 512 + offn)
            cp.async_copy_global_to_shared(fw_stage.index(ns).slice(64, 64), FB + b[:, None] * 512 + offn)
            cp.async_copy_global_to_shared(vec_stage.index(ns), VP + token * 2560 + src_r[:, None] * 512 + offn, mask=vmask)
            cp.commit_group()
            cp.wait_group(1)
        else:
            cp.wait_group(0)
        fence_async_shared()
        gl.thread_barrier()
        fw_s = fw_stage.index(s)
        wb_s = wb_stage.index(s)
        vs_s = vec_stage.index(s)
        first = warpgroup_mma(fw_s.slice(0, 64), fw_s.permute((1, 0)), first, is_async=True)
        bb = warpgroup_mma(wb_s, wb_s.permute((1, 0)), bb, is_async=True)
        ba = warpgroup_mma(wb_s, fw_s.slice(0, 64).permute((1, 0)), ba, is_async=True)
        pa = warpgroup_mma(fw_s.slice(0, 64), vs_s.permute((1, 0)), pa, is_async=True)
        pb = warpgroup_mma(wb_s, vs_s.permute((1, 0)), pb, is_async=True)
        first, bb, ba, pa, pb = warpgroup_mma_wait(0, deps=[first, bb, ba, pa, pb])
        gl.thread_barrier()
    u_vec = _store_lin_u(panels.index(0), pa, True)
    _store_lin_u(panels.index(1), pb, False)
    maps.index(0).store(_bf16(first))
    bb_b = gl.convert_layout(_bf16(bb), layout)
    ba_b = gl.convert_layout(_bf16(ba), layout)
    norm_maps.index(0).store(gl.reshape(gl.permute(gl.join(bb_b, ba_b), (0, 2, 1)), [64, 128]))
    fence_async_shared()
    gl.thread_barrier()
    return gl.convert_layout(u_vec, gl.SliceLayout(0, mma1))


@gluon.jit
def _kernel(WA, RA, CA, SCALE, WB, RB, CB, MEAN_DIAG, OUT, S, PROJ, I0, I1, FB, HF, XH, SQB, MP,
            F0, F2, F3, F4, META, P: gl.constexpr):
    """One token's 512 moves. OUT[token, move] = the loss model's change: a degree-2 expansion in the output's change,
    its curvature term the squared change times MEAN_DIAG, minus the capped target logit's change."""
    BM: gl.constexpr = 64
    BK: gl.constexpr = 128
    GROUP_PROBES: gl.constexpr = 8
    R: gl.constexpr = 64
    TILE: gl.constexpr = 8
    token = gl.program_id(0)
    map_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for([64, 128], gl.bfloat16)
    maps = gl.allocate_shared_memory(gl.bfloat16, [1, 64, 128], map_layout)
    norm_maps = gl.allocate_shared_memory(gl.bfloat16, [1, 64, 128], map_layout)
    vl: gl.constexpr = gl.NVMMASharedLayout.get_default_for([TILE, 64], gl.bfloat16)
    lbuf = gl.allocate_shared_memory(gl.bfloat16, [2, TILE, 64], vl)
    vectors = gl.allocate_shared_memory(gl.bfloat16, [8, 128], gl.NVMMASharedLayout.get_default_for([8, 128], gl.bfloat16))
    mma1: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, R, 16])
    mma2: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, BK, 16])
    mmax: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, TILE, 16])
    copy_layout: gl.constexpr = gl.BlockedLayout([1, 4], [2, 16], [4, 1], [1, 0])
    route7 = gl.arange(0, R, gl.SliceLayout(1, copy_layout))
    dir7 = gl.arange(0, BM, gl.SliceLayout(0, copy_layout))
    sm6 = gl.allocate_shared_memory(gl.int32, [2, R, BM], gl.SwizzledSharedLayout(4, 1, 8, [1, 0]))
    sm7 = gl.allocate_shared_memory(gl.int32, [2, R, BM], gl.SwizzledSharedLayout(4, 1, 8, [1, 0]))
    scale = gl.load(SCALE)
    u = _compose_joint(WA, WB, FB, RA, RB, MP, token, maps, norm_maps, lbuf, vectors, sm6, sm7, mma1)
    step = gl.load(S + token)
    mean_diag = gl.load(MEAN_DIAG + token)
    src6 = gl.load(RA + token * R + route7).to(gl.int32)
    src7 = gl.load(RB + token * R + route7).to(gl.int32)
    cp.async_copy_global_to_shared(sm6.index(0), PROJ + (src6[:, None] * P + dir7[None, :]))
    cp.commit_group()
    cp.async_copy_global_to_shared(sm7.index(0), HF + (src7[:, None] * P + dir7[None, :]))
    cp.commit_group()
    eps: gl.constexpr = 1.1920928955078125e-7
    inv0 = gl.load(I0 + token)
    sqb = gl.load(SQB + token)
    coeff = META + token * 6
    m_sq = gl.load(coeff)
    m_inv0 = gl.rsqrt(m_sq * (1. / 512.) + eps)
    m_base_y = gl.load(coeff + 1)
    m_b1 = gl.load(coeff + 2)
    m_b2 = gl.load(coeff + 3)
    m_valid = gl.load(coeff + 4)
    m_clean_y = gl.load(coeff + 5)
    m_cap_clean = _cap(m_clean_y)
    amp = step * scale
    row_layout: gl.constexpr = gl.SliceLayout(1, mma2)
    mr = gl.arange(0, BM, gl.SliceLayout(1, mma1))
    mc = gl.arange(0, R, gl.SliceLayout(0, mma1))
    mr2 = gl.arange(0, BM, row_layout)
    cols_out = gl.arange(0, TILE, gl.SliceLayout(0, mmax))
    rcp_inv0 = 1.0 / inv0
    inv0_b = gl.rsqrt(sqb * (1. / 512.) + eps)
    rcp_inv0_b = 1.0 / inv0_b
    step2_512 = step * step * 512.
    scale2 = scale * scale
    two_step = 2. * step
    for probe in range(GROUP_PROBES):
        cur = probe & 1
        nxt = cur ^ 1
        move = probe * BM
        row0 = token * P + move
        inv = gl.load(I1 + row0 + mr)
        h = gl.load(CA + token * R + mc)
        cp.wait_group(1)
        gl.thread_barrier()
        if probe + 1 < GROUP_PROBES:
            cp.async_copy_global_to_shared(sm6.index(nxt), PROJ + (src6[:, None] * P + (move + BM + dir7)[None, :]))
        cp.commit_group()
        bits6 = sm6.index(cur).permute((1, 0)).load(mma1).to(gl.uint32, bitcast=True)
        q = bits6.to(gl.uint16).to(gl.float16, bitcast=True).to(gl.float32)
        j = (bits6 >> 16).to(gl.uint16).to(gl.float16, bitcast=True).to(gl.float32)
        dh = (inv * step)[:, None] * q + (inv * rcp_inv0 - 1.)[:, None] * h[None, :]
        up = gl.maximum(h[None, :] + dh, 0)
        down = gl.maximum(h, 0)
        response = _bf16((up - down[None, :]) * (up + down[None, :]))
        c2 = gl.convert_layout(response, gl.DotOperandLayout(operand_index=0, parent=mma2, k_width=2))
        cv = response.to(gl.float32)
        la = gl.convert_layout(c2, gl.DotOperandLayout(operand_index=0, parent=mmax, k_width=2))
        p1 = warpgroup_mma(c2, maps.index(0), gl.zeros([64, 128], gl.float32, mma2), use_acc=False, is_async=True)
        a4 = warpgroup_mma(la, lbuf.index(0).permute((1, 0)), gl.zeros([BM, TILE], gl.float32, mmax), use_acc=False, is_async=True)
        xh = gl.load(XH + token * P + move + mr)
        dot = scale * (step * xh + gl.sum(cv * u[None, :], 1))
        j_term = two_step * gl.sum(cv * j, 1)
        p1, a4, c2, la = warpgroup_mma_wait(0, deps=[p1, a4, c2, la])
        gram_r, acc_r = gl.split(gl.permute(gl.reshape(p1, [64, 2, 64]), (0, 2, 1)))
        gram = gl.convert_layout(gram_r, mma1)
        acc = gl.convert_layout(acc_r, mma1)
        dsq = scale2 * (step2_512 + j_term + gl.sum(gram * cv, 1))
        hb = gl.load(CB + token * R + mc)
        cp.wait_group(1)
        gl.thread_barrier()
        if probe + 1 < GROUP_PROBES:
            cp.async_copy_global_to_shared(sm7.index(nxt), HF + (src7[:, None] * P + (move + BM + dir7)[None, :]))
            cp.commit_group()
        bits = sm7.index(cur).permute((1, 0)).load(mma1).to(gl.uint32, bitcast=True)
        hf = bits.to(gl.uint16).to(gl.float16, bitcast=True).to(gl.float32)
        writer7_tile = (bits >> 16).to(gl.uint16).to(gl.float16, bitcast=True).to(gl.float32)
        acc = (acc + step * hf) * scale
        inv_m = gl.rsqrt((sqb + 2. * dot + dsq) * (1. / 512.) + eps)
        inv_b = gl.convert_layout(inv_m, gl.SliceLayout(1, mma1))
        ratio_b = gl.convert_layout(inv_m * rcp_inv0_b - 1., gl.SliceLayout(1, mma1))
        dh_b = inv_b[:, None] * acc + ratio_b[:, None] * hb[None, :]
        up_b = gl.maximum(hb[None, :] + dh_b, 0.)
        down_b = gl.maximum(hb, 0.)
        chgb_bf = _bf16((up_b - down_b[None, :]) * (up_b + down_b[None, :]))
        changeb = gl.convert_layout(chgb_bf, gl.DotOperandLayout(operand_index=0, parent=mma2, k_width=2))
        bcoef = chgb_bf.to(gl.float32)
        lb = gl.convert_layout(changeb, gl.DotOperandLayout(operand_index=0, parent=mmax, k_width=2))
        p2 = warpgroup_mma(changeb, norm_maps.index(0), gl.zeros([64, 128], gl.float32, mma2), use_acc=False, is_async=True)
        b4 = warpgroup_mma(lb, lbuf.index(1).permute((1, 0)), gl.zeros([BM, TILE], gl.float32, mmax), use_acc=False, is_async=True)
        bh_term = step * bcoef * writer7_tile
        dst = row0 + mr2
        f0v = gl.load(F0 + dst)
        f2v = gl.load(F2 + dst)
        f3v = gl.load(F3 + dst)
        f4v = gl.load(F4 + dst)
        p2, b4, changeb, lb = warpgroup_mma_wait(0, deps=[p2, b4, changeb, lb])
        bb_r, ba_r = gl.split(gl.permute(gl.reshape(p2, [64, 2, 64]), (0, 2, 1)))
        bb = gl.convert_layout(bb_r, mma1)
        ba = gl.convert_layout(ba_r, mma1)
        last_norm = gl.sum(bcoef * bb, 1)
        incoming_last = scale * gl.sum(cv * ba + bh_term, 1)
        terminal_norm = dsq + 2. * incoming_last + last_norm
        accr = a4 * scale + b4
        s0 = gl.convert_layout(gl.sum(gl.where((cols_out // 2 == 0)[None, :], accr, 0.), 1), row_layout)
        s2 = gl.convert_layout(gl.sum(gl.where((cols_out // 2 == 1)[None, :], accr, 0.), 1), row_layout)
        s3 = gl.convert_layout(gl.sum(gl.where((cols_out // 2 == 2)[None, :], accr, 0.), 1), row_layout)
        s4 = gl.convert_layout(gl.sum(gl.where((cols_out // 2 == 3)[None, :], accr, 0.), 1), row_layout)
        known = gl.convert_layout(terminal_norm, row_layout)
        inv_out = gl.rsqrt((m_sq + 2. * (s0 + amp * f0v) + gl.maximum(known, 0.)) * (1. / 512.) + eps)
        a_out = inv_out - m_inv0
        lin_out = a_out * m_b1 + inv_out * (s3 + amp * f3v)
        chg = (lin_out + (a_out * a_out) * m_b2 + (2. * a_out * inv_out) * (s4 + amp * f4v)
               + (inv_out * inv_out) * (known * mean_diag) - .5 * (lin_out * lin_out))
        moved_y = m_clean_y + (a_out * m_base_y + inv_out * (s2 + amp * f2v))
        gl.store(OUT + dst, (chg - (_cap(moved_y) - m_cap_clean)) * m_valid)


def root_stats(steps, basis, projection, x_a, wo_a, routes_a, clean_a, scale_a, x_b, fc_b, wo_b, routes_b, clean_b,
               xl, target, mu, nu, mean_diag, meta, weight_maps):
    """Root 6's replay: (n, p), each token's loss change per frame move."""
    n, p = steps.shape[0], basis.shape[0]
    out = steps.new_empty((n, p))
    sq = torch.empty((n,), device=steps.device)
    i0 = torch.empty((n,), device=steps.device)
    i1 = torch.empty((n, 512), device=steps.device)
    vp = torch.empty((n, 5, 512), device=steps.device, dtype=torch.bfloat16)
    xh = torch.empty((n, 512), device=steps.device, dtype=torch.float32)
    f0, f2, f3, f4 = (torch.empty_like(xh) for _ in range(4))
    _prepare_vectors[(n // 2,)](x_a, steps, x_b, (xl, target, mu, nu), basis, vp, xh, sq, i0, i1, (f0, f2, f3, f4),
                                EPS, 2, num_warps=2, enable_fp_fusion=True)
    _kernel[(n,)](wo_a, routes_a, clean_a, scale_a, wo_b, routes_b, clean_b, mean_diag, out, steps, projection, i0, i1,
                  fc_b, weight_maps[1], xh, sq, vp, f0, f2, f3, f4, meta, p, num_warps=4)
    return out
