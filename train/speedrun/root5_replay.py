"""Root 5's credit on every position, along 16 directions per token: its 16 routed rows of block 5's c_fc,
approximately orthonormalised.

Block 5's stream after its attention moves along each direction by the token's signed step, and the move runs
through MLP 5, 6 and 7 on 16 routed units each and the readout's second-order moment model. The credit is the control
(root 6's credit times lam[6]) plus, along each direction, the measured loss change per unit step minus the control's
component."""
import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import (
    async_copy as cp, fence_async_shared, warpgroup_mma, warpgroup_mma_wait)
import fwht
from visit_chain import _bf16, _rbf16
from terminal_panels import _cap


@triton.jit
def _norm_rows_bf16_with_norms(Src, Dst, Norms, BR: tl.constexpr):
    row = tl.program_id(0) * BR + tl.arange(0, BR)
    col = tl.arange(0, 512)
    off = row[:, None] * 512 + col[None, :]
    x = tl.load(Src + off).to(tl.float32)
    nrm = tl.sqrt(tl.maximum(tl.sum(x * x, 1), 1.0e-24))
    tl.store(Norms + row, nrm)
    tl.store(Dst + off, (x * (1.0 / nrm)[:, None]).to(tl.bfloat16))


def normalize_fc5_rows(w_fc5):
    """c_fc[5]'s rows normalised, in bf16, and their norms."""
    out = torch.empty_like(w_fc5, dtype=torch.bfloat16)
    norms = torch.empty((w_fc5.shape[0],), device=w_fc5.device, dtype=torch.float32)
    _norm_rows_bf16_with_norms[(w_fc5.shape[0] // 4,)](w_fc5.contiguous(), out, norms, 4, num_warps=4)
    return out, norms


@triton.jit
def _pack_inputs_kernel(M5, M6, M7, XL, Target, Mu, Nu, Sign5, V8A, V8M, V8B0, V8B1, SQ5, SQ6, SQ7, SUnit,
                        SIGMA: tl.constexpr, FLOOR: tl.constexpr, BR: tl.constexpr):
    """Four tokens' vectors per 8-row buffer (token k's in rows 2 k, 2 k + 1), sums of squares and steps."""
    row = tl.program_id(0) * BR + tl.arange(0, BR)
    col = tl.arange(0, 512)
    off = row[:, None] * 512 + col[None, :]
    base_v = row[:, None] * 1024 + col[None, :]

    m5 = tl.load(M5 + off).to(tl.float32)
    sq5 = tl.sum(m5 * m5, 1)
    tl.store(SQ5 + row, sq5)
    tl.store(V8A + base_v + 0 * 512, m5.to(tl.bfloat16))

    sgn = tl.load(Sign5 + row).to(tl.float32)
    tl.store(SUnit + row, tl.maximum(tl.sqrt(sq5) * SIGMA, FLOOR) * sgn * 0.35)

    m6 = tl.load(M6 + off).to(tl.float32)
    tl.store(SQ6 + row, tl.sum(m6 * m6, 1))
    tl.store(V8M + base_v + 0 * 512, m6.to(tl.bfloat16))

    m7 = tl.load(M7 + off).to(tl.float32)
    tl.store(SQ7 + row, tl.sum(m7 * m7, 1))
    tl.store(V8M + base_v + 1 * 512, m7.to(tl.bfloat16))

    tl.store(V8B0 + base_v + 0 * 512, tl.load(XL + off).to(tl.bfloat16))
    tl.store(V8B0 + base_v + 1 * 512, tl.load(Target + off).to(tl.bfloat16))
    tl.store(V8B1 + base_v + 0 * 512, tl.load(Mu + off).to(tl.bfloat16))
    tl.store(V8B1 + base_v + 1 * 512, tl.load(Nu + off).to(tl.bfloat16))


def pack_inputs(sign5, m5, m6, m7, xL, target_w, mu, nu, chain_sigma):
    """Root 5's inputs that do not wait for root 6's credit."""
    n = m5.shape[0]
    v8a, v8m, v8b0, v8b1 = (torch.empty((n // 4, 8, 512), device=m5.device, dtype=torch.bfloat16) for _ in range(4))
    sq5, sq6, sq7, sunit = (torch.empty((n,), device=m5.device, dtype=torch.float32) for _ in range(4))
    _pack_inputs_kernel[(n // 2,)](
        m5, m6, m7, xL, target_w, mu, nu, sign5, v8a, v8m, v8b0, v8b1, sq5, sq6, sq7, sunit,
        chain_sigma, chain_sigma * 1.0e-6 * (512.0 ** 0.5), 2, num_warps=2)
    return v8a, v8m, v8b0, v8b1, sq5, sq6, sq7, sunit


@triton.jit
def _root6_credits_and_control_kernel(LossChange, Steps, GTop, LamR, FrameSign, Out6, V8A, BR: tl.constexpr):
    row = tl.program_id(0) * BR + tl.arange(0, BR)
    col = tl.arange(0, 512)
    off = row[:, None] * 512 + col[None, :]
    sign = tl.load(FrameSign + col)[None, :]
    step = tl.load(Steps + row)[:, None]
    lam7 = tl.load(LamR + 7)
    lam6 = tl.load(LamR + 6)
    ctrl = tl.load(GTop + off).to(tl.float32) * lam7
    lc = tl.load(LossChange + off).to(tl.float32)
    ctrl_h = fwht._butterfly(ctrl * sign, BR)
    res = (lc - step * ctrl_h) / step
    grad = fwht._butterfly(res, BR) * sign * (1.0 / 512.0)
    c6 = ctrl + grad
    tl.store(Out6 + off, c6)
    c5 = c6 * lam6
    tl.store(V8A + row[:, None] * 1024 + 512 + col[None, :], c5.to(tl.bfloat16))


def root6_credits_and_control(loss_change, steps, g_top, lam_r, frame, v8a):
    """Root 6's credits out6: the control g_top * lam[7] plus its replay's residuals against it, carried back through
    its signed Walsh frame. Writes root 5's control, out6 * lam[6], into v8a."""
    out6 = torch.empty_like(g_top, dtype=torch.float32)
    _root6_credits_and_control_kernel[(loss_change.shape[0] // 2,)](
        loss_change, steps, g_top, lam_r, frame[0], out6, v8a, 2, num_warps=2, enable_fp_fusion=False)
    return out6


@gluon.jit
def _col_extract_quad(mat, k: gl.constexpr, small_l: gl.constexpr, dst_l: gl.constexpr):
    """Per row of a [64, 8] accumulator, its own token's k-th column (2 * (row // 16) + k)."""
    vc = gl.arange(0, 8, gl.SliceLayout(0, small_l))
    vr = gl.arange(0, 64, gl.SliceLayout(1, small_l))
    tgt = (vr >> 4) * 2 + k
    v = gl.sum(gl.where(vc[None, :] == tgt[:, None], mat, 0.0), 1)
    return gl.convert_layout(v, dst_l)


@gluon.jit
def _change_bd4(acc, sq_x, dots, moved_sq, h, D: gl.constexpr, EPSILON: gl.constexpr,
                mma_l: gl.constexpr, dst_mma: gl.constexpr):
    """visit_chain._change for four tokens' 16 x 16 blocks: zero off the block diagonal."""
    inv0 = gl.rsqrt(sq_x / D + EPSILON)
    inv_moved = gl.rsqrt((sq_x + 2.0 * dots + moved_sq) / D + EPSILON)
    ratio = inv_moved / inv0 - 1.0
    dh = inv_moved[:, None] * _rbf16(acc) + ratio[:, None] * h[None, :]
    up = gl.maximum(h[None, :] + dh, 0.0)
    down = gl.maximum(h, 0.0)
    mr = gl.arange(0, 64, gl.SliceLayout(1, mma_l))
    mc = gl.arange(0, 64, gl.SliceLayout(0, mma_l))
    val = gl.where((mr >> 4)[:, None] == (mc >> 4)[None, :], (up - down[None, :]) * (up + down[None, :]), 0.0)
    return gl.convert_layout(_bf16(val), gl.DotOperandLayout(operand_index=0, parent=dst_mma, k_width=2))


@gluon.jit
def _block_stage(dx_sm, z_sm, s_u, c_op, lam, w0, wo_rows, buf_a, rows_a, buf_b, rows_b, cols, BLOCK: gl.constexpr,
                 NA: gl.constexpr, mma_a: gl.constexpr, mma2: gl.constexpr, small: gl.constexpr):
    """The move after block BLOCK's MLP: dx = the move in dx_sm (block 5: Z @ it times the step) + c_op @ Wo[routes],
    times lam and stored back for blocks 5 and 6. Returns dx's products with buf_a and buf_b and its sum of squares
    per row. The caller issues slab 0's copies."""
    acc_a = gl.zeros([64, NA], gl.float32, mma_a)
    acc_b = gl.zeros([64, 8], gl.float32, small)
    dsq = gl.zeros([64], gl.float32, gl.SliceLayout(1, mma2))
    for slab in gl.static_range(4):
        off = (slab * 128 + cols)[None, :]
        ds = dx_sm.index(slab)
        if slab > 0:
            cp.async_copy_global_to_shared(buf_a, rows_a + off)
            cp.async_copy_global_to_shared(buf_b, rows_b + off)
            cp.commit_group()
        if BLOCK == 5:
            dx = warpgroup_mma(z_sm, ds, gl.zeros([64, 128], gl.float32, mma2), use_acc=False, is_async=True)
            cp.wait_group(1)
            fence_async_shared()
            dx = warpgroup_mma_wait(0, deps=[dx])
            gl.thread_barrier()
            dx = dx * s_u[:, None]
        else:
            dx = ds.load(mma2).to(gl.float32)
            cp.wait_group(1)
            fence_async_shared()
            gl.thread_barrier()
        dx = warpgroup_mma(c_op, w0, dx, is_async=True)
        dx, c_op = warpgroup_mma_wait(0, deps=[dx, c_op])
        if slab + 1 < 4:
            gl.thread_barrier()
            cp.async_copy_global_to_shared(w0, wo_rows + ((slab + 1) * 128 + cols)[None, :])
            cp.commit_group()
        if BLOCK < 7:
            dx = dx * lam
        dsq = dsq + gl.sum(dx * dx, 1)
        dx_bf = _bf16(dx)
        op_a = gl.convert_layout(dx_bf, gl.DotOperandLayout(operand_index=0, parent=mma_a, k_width=2))
        op_b = gl.convert_layout(dx_bf, gl.DotOperandLayout(operand_index=0, parent=small, k_width=2))
        if slab + 1 < 4:
            cp.wait_group(1)
        else:
            cp.wait_group(0)
        fence_async_shared()
        gl.thread_barrier()
        acc_a = warpgroup_mma(op_a, buf_a.permute((1, 0)), acc_a, is_async=True)
        acc_b = warpgroup_mma(op_b, buf_b.permute((1, 0)), acc_b, is_async=True)
        if BLOCK < 7:
            ds.store(dx_bf)
        acc_a, acc_b, op_a, op_b = warpgroup_mma_wait(0, deps=[acc_a, acc_b, op_a, op_b])
        gl.thread_barrier()
    return acc_a, acc_b, dsq


@gluon.jit
def _root5_kernel(F5_NORM, NORM5, W5, F6, W6, F7, W7, R5, R6, R7, C5, C6, C7,
                  L6, L7, MEAN_DIAG, SUNIT, SQ5, SQ6, SQ7, V8A, V8M, V8B0, V8B1, META, ALPHA):
    """Four tokens' replays. ALPHA = Z^T (each direction's residual against the control)."""
    pid = gl.program_id(0)
    tok0 = pid * 4
    eps: gl.constexpr = 1.1920928955078125e-7

    map_l: gl.constexpr = gl.NVMMASharedLayout.get_default_for([64, 128], gl.bfloat16)
    mat64_l: gl.constexpr = gl.NVMMASharedLayout.get_default_for([64, 64], gl.bfloat16)
    vec_l: gl.constexpr = gl.NVMMASharedLayout.get_default_for([8, 128], gl.bfloat16)
    av_l: gl.constexpr = gl.NVMMASharedLayout.get_default_for([8, 64], gl.bfloat16)

    dx_sm = gl.allocate_shared_memory(gl.bfloat16, [4, 64, 128], map_l)
    w0 = gl.allocate_shared_memory(gl.bfloat16, [64, 128], map_l)
    w1 = gl.allocate_shared_memory(gl.bfloat16, [64, 128], map_l)
    z_sm = gl.allocate_shared_memory(gl.bfloat16, [64, 64], mat64_l)
    v_ring = gl.allocate_shared_memory(gl.bfloat16, [2, 8, 128], vec_l)
    vectors = v_ring.index(0)
    vec2_sm = v_ring.index(1)

    w0_pair = w0._reinterpret(gl.bfloat16, [2, 64, 64], mat64_l)
    w0_a = w0_pair.index(0)
    w0_b = w0_pair.index(1)
    w1_b = w1._reinterpret(gl.bfloat16, [2, 64, 64], mat64_l).index(1)
    av_sm = vectors._reinterpret(gl.bfloat16, [2, 8, 64], av_l).index(0)

    cp_l: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [4, 1], [1, 0])
    r = gl.arange(0, 64, gl.SliceLayout(1, cp_l))
    cols = gl.arange(0, 128, gl.SliceLayout(0, cp_l))
    vrows = gl.arange(0, 8, gl.SliceLayout(1, cp_l))

    mma64: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 64, 16])
    mma2: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 128, 16])
    small: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 8, 16])
    row1: gl.constexpr = gl.SliceLayout(1, mma64)
    row2: gl.constexpr = gl.SliceLayout(1, mma2)
    col1: gl.constexpr = gl.SliceLayout(0, mma64)

    a5 = gl.load(R5 + pid * 64 + r).to(gl.int32)
    va_tok = V8A + pid * 4096

    # Stage 1a: the 4 x 16 normalised rows A into dx_sm; their Gram and their products with [m5, ctrl5]
    gAA = gl.zeros([64, 64], gl.float32, mma64)
    av = gl.zeros([64, 8], gl.float32, small)
    cp.async_copy_global_to_shared(dx_sm.index(0), F5_NORM + a5[:, None] * 512 + cols[None, :])
    cp.async_copy_global_to_shared(v_ring.index(0), va_tok + vrows[:, None] * 512 + cols[None, :])
    cp.commit_group()
    for slab in gl.static_range(4):
        if slab + 1 < 4:
            off_n = ((slab + 1) * 128 + cols)[None, :]
            cp.async_copy_global_to_shared(dx_sm.index(slab + 1), F5_NORM + a5[:, None] * 512 + off_n)
            cp.async_copy_global_to_shared(v_ring.index((slab + 1) & 1), va_tok + vrows[:, None] * 512 + off_n)
            cp.commit_group()
            cp.wait_group(1)
        else:
            cp.wait_group(0)
        fence_async_shared()
        gl.thread_barrier()
        ds = dx_sm.index(slab)
        gAA = warpgroup_mma(ds, ds.permute((1, 0)), gAA, is_async=True)
        av = warpgroup_mma(ds, v_ring.index(slab & 1).permute((1, 0)), av, is_async=True)
        gAA, av = warpgroup_mma_wait(0, deps=[gAA, av])
        gl.thread_barrier()

    mr64 = gl.arange(0, 64, row1)
    mc64 = gl.arange(0, 64, col1)
    blk_r = mr64 >> 4
    gAA = gl.where(blk_r[:, None] == (mc64 >> 4)[None, :], gAA, 0.0)
    w0_a.store(_bf16(gAA))
    av_sm.store(gl.permute(gl.convert_layout(_bf16(av), gl.BlockedLayout([1, 2], [4, 8], [4, 1], [1, 0])), (1, 0)))

    # Stage 1b: Z ~ G^(-1/2) per token, two Newton-Schulz steps on the scaled Gram M. Directions: Z A.
    row_abs = gl.sum(gl.abs(gAA), 1)
    row_sq = gl.sum(gAA * gAA, 1)
    scale_row = gl.zeros([64], gl.float32, row1)
    for k in gl.static_range(4):
        s_k = gl.maximum(gl.minimum(gl.max(gl.where(blk_r == k, row_abs, 0.0), 0),
                                    gl.sqrt(gl.sum(gl.where(blk_r == k, row_sq, 0.0), 0))) * 0.55, 1.0e-6)
        scale_row = gl.where(blk_r == k, s_k, scale_row)
    inv_s = gl.rsqrt(scale_row)
    M = gAA / scale_row[:, None]
    m_bf = _bf16(M)
    w1_b.store(m_bf)
    fence_async_shared()
    gl.thread_barrier()
    m_op = gl.convert_layout(m_bf, gl.DotOperandLayout(operand_index=0, parent=mma64, k_width=2))
    M2 = warpgroup_mma(m_op, w1_b.permute((1, 0)), gl.zeros([64, 64], gl.float32, mma64), use_acc=False, is_async=True)
    M2, m_op = warpgroup_mma_wait(0, deps=[M2, m_op])
    A_ps = -0.5625 * M + 0.0625 * M2
    B_ps = gl.where(mr64[:, None] == mc64[None, :], 2.25, 0.0) - 2.4375 * M + 1.6875 * M2
    w0_b.store(_bf16(M2))
    a_op = gl.convert_layout(_bf16(A_ps), gl.DotOperandLayout(operand_index=0, parent=mma64, k_width=2))
    fence_async_shared()
    gl.thread_barrier()
    Y = warpgroup_mma(a_op, w0_b.permute((1, 0)), B_ps, is_async=True)
    Y, a_op = warpgroup_mma_wait(0, deps=[Y, a_op])
    Y = Y * inv_s[:, None]
    y_bf = _bf16(Y)
    z_sm.store(y_bf)
    y_op64 = gl.convert_layout(y_bf, gl.DotOperandLayout(operand_index=0, parent=mma64, k_width=2))
    y_op8 = gl.convert_layout(y_bf, gl.DotOperandLayout(operand_index=0, parent=small, k_width=2))
    qg = warpgroup_mma(y_op64, w0_a, gl.zeros([64, 64], gl.float32, mma64), use_acc=False, is_async=True)
    qv = warpgroup_mma(y_op8, av_sm.permute((1, 0)), gl.zeros([64, 8], gl.float32, small), use_acc=False, is_async=True)
    qg, qv, y_op64, y_op8 = warpgroup_mma_wait(0, deps=[qg, qv, y_op64, y_op8])
    fence_async_shared()
    gl.thread_barrier()

    a6 = gl.load(R6 + (tok0 + (r >> 4)) * 64 + (r & 15)).to(gl.int32)
    vm_tok = V8M + pid * 4096
    cp.async_copy_global_to_shared(w0, W5 + a5[:, None] * 512 + cols[None, :])
    cp.commit_group()
    cp.async_copy_global_to_shared(w1, F6 + a6[:, None] * 512 + cols[None, :])
    cp.async_copy_global_to_shared(vectors, vm_tok + vrows[:, None] * 512 + cols[None, :])
    cp.commit_group()

    n5 = gl.load(NORM5 + gl.load(R5 + pid * 64 + mc64).to(gl.int32))
    qf5 = qg * n5[None, :]
    sq5 = gl.load(SQ5 + tok0 + blk_r)
    s_u1 = gl.load(SUNIT + tok0 + blk_r)
    inv5_0 = gl.rsqrt(sq5 * (1.0 / 512.0) + eps)
    qm5 = _col_extract_quad(qv, 0, small, row1)
    qctrl = _col_extract_quad(qv, 1, small, row2)
    inv5 = gl.rsqrt((sq5 + 2.0 * s_u1 * qm5 + s_u1 * s_u1) * (1.0 / 512.0) + eps)
    h5 = gl.load(C5 + pid * 64 + mc64)
    dh5 = inv5[:, None] * _rbf16(qf5 * s_u1.to(gl.bfloat16).to(gl.float32)[:, None]) + (inv5 / inv5_0 - 1.0)[:, None] * h5[None, :]
    up5 = gl.maximum(h5[None, :] + dh5, 0.0)
    down5 = gl.maximum(h5, 0.0)
    c5_val = gl.where(blk_r[:, None] == (mc64 >> 4)[None, :], (up5 - down5[None, :]) * (up5 + down5[None, :]), 0.0)
    c5_op = gl.convert_layout(_bf16(c5_val), gl.DotOperandLayout(operand_index=0, parent=mma2, k_width=2))

    # Stage 2: the move plus MLP 5's change, times lam[6]: dx6, and block 6's gate
    l6 = gl.load(L6).to(gl.float32)
    tok_r2 = tok0 + (gl.arange(0, 64, row2) >> 4)
    s_u2 = gl.load(SUNIT + tok_r2)
    acc6, dot6_v, dsq6 = _block_stage(
        dx_sm, z_sm, s_u2, c5_op, l6, w0, W5 + a5[:, None] * 512, w1, F6 + a6[:, None] * 512,
        vectors, vm_tok + vrows[:, None] * 512, cols, 5, 64, mma64, mma2, small)

    a7 = gl.load(R7 + (tok0 + (r >> 4)) * 64 + (r & 15)).to(gl.int32)
    cp.async_copy_global_to_shared(w0, W6 + a6[:, None] * 512 + cols[None, :])
    cp.commit_group()
    cp.async_copy_global_to_shared(w1, F7 + a7[:, None] * 512 + cols[None, :])
    cp.async_copy_global_to_shared(vectors, vm_tok + vrows[:, None] * 512 + cols[None, :])
    cp.commit_group()
    sq6 = gl.load(SQ6 + tok0 + blk_r)
    h6 = gl.load(C6 + (tok0 + (mc64 >> 4)) * 64 + (mc64 & 15))
    dot6 = _col_extract_quad(dot6_v, 0, small, row1)
    c6_op = _change_bd4(acc6, sq6, dot6, gl.convert_layout(dsq6, row1), h6, 512, eps, mma64, mma2)

    # Stage 3: plus MLP 6's change, times lam[7]: dx7, and block 7's gate
    l7 = gl.load(L7).to(gl.float32)
    acc7, dot7_v, dsq7 = _block_stage(
        dx_sm, z_sm, s_u2, c6_op, l7, w0, W6 + a6[:, None] * 512, w1, F7 + a7[:, None] * 512,
        vectors, vm_tok + vrows[:, None] * 512, cols, 6, 64, mma64, mma2, small)

    vb0_tok = V8B0 + pid * 4096
    vb1_tok = V8B1 + pid * 4096
    cp.async_copy_global_to_shared(w0, W7 + a7[:, None] * 512 + cols[None, :])
    cp.commit_group()
    cp.async_copy_global_to_shared(vectors, vb0_tok + vrows[:, None] * 512 + cols[None, :])
    cp.async_copy_global_to_shared(vec2_sm, vb1_tok + vrows[:, None] * 512 + cols[None, :])
    cp.commit_group()
    sq7 = gl.load(SQ7 + tok0 + blk_r)
    h7 = gl.load(C7 + (tok0 + (mc64 >> 4)) * 64 + (mc64 & 15))
    dot7 = _col_extract_quad(dot7_v, 1, small, row1)
    c7_op = _change_bd4(acc7, sq7, dot7, gl.convert_layout(dsq7, row1), h7, 512, eps, mma64, mma2)

    # Stage 4: plus MLP 7's change: dxL, and its products with xL, target, mu and nu
    lin0, lin1, dsqL = _block_stage(
        dx_sm, z_sm, s_u2, c7_op, 1.0, w0, W7 + a7[:, None] * 512, vectors, vb0_tok + vrows[:, None] * 512,
        vec2_sm, vb1_tok + vrows[:, None] * 512, cols, 7, 8, small, mma2, small)

    dots = _col_extract_quad(lin0, 0, small, row2)
    tdot = _col_extract_quad(lin0, 1, small, row2)
    mudot = _col_extract_quad(lin1, 0, small, row2)
    nudot = _col_extract_quad(lin1, 1, small, row2)

    # the loss change by the readout's moment model, its residual against the control, and alpha = Z^T residual
    coeff = META + tok_r2 * 6
    m_sq = gl.load(coeff)
    m_inv0 = gl.rsqrt(m_sq * (1.0 / 512.0) + eps)
    m_base_y = gl.load(coeff + 1)
    m_b1 = gl.load(coeff + 2)
    m_b2 = gl.load(coeff + 3)
    m_valid = gl.load(coeff + 4)
    m_clean_y = gl.load(coeff + 5)
    m_cap_clean = _cap(m_clean_y)
    mean_diag = gl.load(MEAN_DIAG + tok_r2)

    inv_out = gl.rsqrt((m_sq + 2.0 * dots + dsqL) * (1.0 / 512.0) + eps)
    a_out = inv_out - m_inv0
    lin_out = a_out * m_b1 + inv_out * mudot
    chg = (lin_out + (a_out * a_out) * m_b2 + (2.0 * a_out * inv_out) * nudot
           + (inv_out * inv_out) * (dsqL * mean_diag) - 0.5 * (lin_out * lin_out))
    moved_y = m_clean_y + (a_out * m_base_y + inv_out * tdot)
    lc = (chg - (_cap(moved_y) - m_cap_clean)) * m_valid

    res_q = gl.convert_layout(lc / s_u2 - qctrl, row1)
    z_mat = z_sm.load(mma64).to(gl.float32)
    alpha = gl.sum(res_q[:, None] * z_mat, 0)
    gl.store(ALPHA + pid * 64 + mc64, alpha)


@triton.jit
def _root5_credits_kernel(Alpha, R5, F5Norm, Out6, Lam6, Lam5, F5Factor, Out5, Out4, Sizes4):
    tok = tl.program_id(0)
    col = tl.arange(0, 512)
    off = tok * 512 + col
    acc = tl.load(Out6 + off, eviction_policy='evict_first').to(tl.float32) * tl.load(Lam6)
    r5_base = R5 + tok * 16
    al_base = Alpha + tok * 16
    for k in tl.static_range(16):
        idx = tl.load(r5_base + k).to(tl.int64)
        al = tl.load(al_base + k).to(tl.float32)
        acc += al * tl.load(F5Norm + idx * 512 + col, eviction_policy='evict_last').to(tl.float32)
    tl.store(Out5 + off, acc, eviction_policy='evict_first')
    c4 = acc * tl.load(Lam5)
    tl.store(Out4 + off, c4)
    tl.store(Sizes4 + tok, (tl.sqrt(tl.sum(c4 * c4, 0)) * tl.load(F5Factor + tok)).to(tl.float64))


def replay_root5(v8a, v8m, v8b0, v8b1, sq5, sq6, sq7, sunit,
                 f5_norm, norm5, w_out_t5, w_fc6, w_out_t6, w_fc7, w_out_t7,
                 r5, r6, r7, h5, h6, h7, lam5, lam6, lam7,
                 mean_diag, meta, out6, f5_factor, rows):
    """Root 5's replay: (its credits out5, root 4's control out5 * lam[5], root 4's sampling sizes (rows, n / rows)
    float64: that control's norm per token times f5_factor). Blocks 6 and 7 use the first 16 of their routes."""
    n = sq5.shape[0]
    alpha = torch.empty((n, 16), device=sq5.device, dtype=torch.float32)
    _root5_kernel[(n // 4,)](
        f5_norm, norm5, w_out_t5, w_fc6, w_out_t6, w_fc7, w_out_t7, r5, r6, r7, h5, h6, h7, lam6, lam7,
        mean_diag, sunit, sq5, sq6, sq7, v8a, v8m, v8b0, v8b1, meta, alpha, num_warps=4)
    out5, out4 = (torch.empty((n, 512), device=sq5.device, dtype=torch.float32) for _ in range(2))
    sizes4 = torch.empty((rows, n // rows), device=sq5.device, dtype=torch.float64)
    _root5_credits_kernel[(n,)](alpha, r5, f5_norm, out6, lam6, lam5, f5_factor, out5, out4, sizes4, num_warps=4)
    return out5, out4, sizes4
