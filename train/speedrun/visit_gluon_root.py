"""Gluon (Hopper) kernel for Root 4's visit of block 4 on the shared (P, 512) frame.

Each move is the signed step along a frame row, so the routed gate change comes from the precomputed projection of
the c_fc rows on the frame. The visit's output, (step * frame row + change @ Wo[routes]) * scale, is not formed
here (visit_chain3 rebuilds it per chunk). The kernel writes the change (n, P, 64) bf16 and the inverse RMS of the
next block's input, clean (q_inv0: (n,)) and moved by the output (q_inv: (n, P)). The moved one needs the output's
dot product with that input and its sum of squares; they come from the token's 64 x 64 Gram of the routed writer
rows (bf16), those rows' products with the input (u) and with the frame (j4, bf16), and the input's product with
the frame (xh5), taking each frame row's squared norm as 512.
"""
import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import (
    async_copy as cp, fence_async_shared, tma, warpgroup_mma, warpgroup_mma_wait)
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

from visit_chain import _bf16


@gluon.jit
def _root_kernel(change_desc, Proj, J4, Wo, Routes, Clean, Inv0, Inv, Steps, Scale, NextX, XH5, QInv0, QInv,
    P: gl.constexpr):
    """One CTA per token: the Gram, u and the input's sum of squares in 4 slabs of 128 columns, then P // 64 tiles of
    64 moves, each tile's fp32 projections (in w_stage's memory, free by then) and bf16 j4 columns loaded by cp.async
    a tile ahead."""
    BM: gl.constexpr = 64
    GROUP_PROBES: gl.constexpr = P // BM
    token = gl.program_id(0)

    w_stage = gl.allocate_shared_memory(gl.bfloat16, [64, 128],
      gl.NVMMASharedLayout.get_default_for([64, 128], gl.bfloat16))
    gram_sm = gl.allocate_shared_memory(gl.bfloat16, [64, 64],
      gl.NVMMASharedLayout.get_default_for([64, 64], gl.bfloat16))
    csm = gl.allocate_shared_memory(gl.bfloat16, [2, 64, 64], change_desc.layout)
    nx_sm = gl.allocate_shared_memory(gl.bfloat16, [8, 128],
      gl.NVMMASharedLayout.get_default_for([8, 128], gl.bfloat16))
    sm_q = w_stage._reinterpret(gl.float32, [64, 64], gl.SwizzledSharedLayout(4, 1, 8, [1, 0]))
    sm_j = gl.allocate_shared_memory(gl.bfloat16, [64, 64],
      gl.NVMMASharedLayout.get_default_for([64, 64], gl.bfloat16))

    layout: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [4, 1], [1, 0])
    copy_q: gl.constexpr = gl.BlockedLayout([1, 4], [2, 16], [4, 1], [1, 0])
    mma1: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 64, 16])
    small: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 8, 16])
    r = gl.arange(0, 64, gl.SliceLayout(1, layout))
    cols = gl.arange(0, 128, gl.SliceLayout(0, layout))
    vrows = gl.arange(0, 8, gl.SliceLayout(1, layout))
    jcols = gl.arange(0, 64, gl.SliceLayout(0, layout))
    rq = gl.arange(0, 64, gl.SliceLayout(1, copy_q))
    dq = gl.arange(0, 64, gl.SliceLayout(0, copy_q))
    mr = gl.arange(0, 64, gl.SliceLayout(1, mma1))
    mc = gl.arange(0, 64, gl.SliceLayout(0, mma1))
    u_cols = gl.arange(0, 8, gl.SliceLayout(0, small))
    z8 = gl.zeros([8, 128], gl.bfloat16, layout)
    zero64 = gl.zeros([64, 64], gl.float32, mma1)
    scale = gl.load(Scale).to(gl.float32)
    scale2 = scale * scale
    sq_nx = scale * 0.0

    a = gl.load(Routes + token * 64 + r).to(gl.int32)
    src_q = gl.load(Routes + token * 64 + rq).to(gl.int32)
    gram = gl.zeros([64, 64], gl.float32, mma1)
    u_acc = gl.zeros([64, 8], gl.float32, small)
    for slab in gl.static_range(4):
        offset = (slab * 128 + cols)[None, :]
        cp.async_copy_global_to_shared(w_stage, Wo + a[:, None] * 512 + offset)
        cp.commit_group()
        nx_f = gl.load(NextX + token * 512 + slab * 128 + cols)
        sq_nx += gl.sum(nx_f * nx_f, 0)
        nx_hi = nx_f.to(gl.bfloat16)
        nx_lo = (nx_f - nx_hi.to(gl.float32)).to(gl.bfloat16)
        nx_mat = gl.where((vrows == 0)[:, None], nx_hi[None, :],
                 gl.where((vrows == 1)[:, None], nx_lo[None, :], z8))
        nx_sm.store(nx_mat)
        cp.wait_group(0)
        fence_async_shared()
        gl.thread_barrier()
        gram = warpgroup_mma(w_stage, w_stage.permute((1, 0)), gram, is_async=True)
        u_acc = warpgroup_mma(w_stage, nx_sm.permute((1, 0)), u_acc, is_async=True)
        gram, u_acc = warpgroup_mma_wait(0, deps=[gram, u_acc])
        gl.thread_barrier()

    eps: gl.constexpr = 1.1920928955078125e-7
    q_inv0 = gl.rsqrt(sq_nx * (1.0 / 512.0) + eps)
    gl.store(QInv0 + token, q_inv0)

    gram_sm.store(_bf16(gram))
    u_row = gl.sum(gl.where((u_cols < 2)[None, :], u_acc, 0.0), 1)
    u_vec = gl.convert_layout(u_row, gl.SliceLayout(0, mma1))

    cp.async_copy_global_to_shared(sm_q, Proj + (src_q[:, None] * P + dq[None, :]))
    cp.async_copy_global_to_shared(sm_j, J4 + (a[:, None] * P + jcols[None, :]))
    cp.commit_group()

    step = gl.load(Steps + token)
    inv0 = gl.load(Inv0 + token)
    rcp_inv0 = 1.0 / inv0
    two_step = 2.0 * step
    h = gl.load(Clean + token * 64 + mc).to(gl.float32)
    down = gl.maximum(h, 0.0)
    step2_512 = step * step * 512.0

    for probe in range(GROUP_PROBES):
        move = probe * BM
        row0 = token * P + move
        inv = gl.load(Inv + row0 + mr)
        cp.wait_group(0)
        fence_async_shared()
        gl.thread_barrier()
        q = sm_q.permute((1, 0)).load(mma1)
        j = sm_j.permute((1, 0)).load(mma1).to(gl.float32)
        gl.thread_barrier()
        if probe + 1 < GROUP_PROBES:
            cp.async_copy_global_to_shared(sm_q, Proj + (src_q[:, None] * P + (move + BM + dq)[None, :]))
            cp.async_copy_global_to_shared(sm_j, J4 + (a[:, None] * P + (move + BM + jcols)[None, :]))
            cp.commit_group()
        dh = (inv * step)[:, None] * q + (inv * rcp_inv0 - 1.0)[:, None] * h[None, :]
        up = gl.maximum(h[None, :] + dh, 0.0)
        resp_f = (up - down[None, :]) * (up + down[None, :])
        response = _bf16(resp_f)
        slot = probe & 1
        csm.index(slot).store(response)
        fence_async_shared()
        gl.thread_barrier()
        tma.async_copy_shared_to_global(change_desc, [row0, 0], csm.index(slot))
        g_c = warpgroup_mma(csm.index(slot), gram_sm, zero64, use_acc=False, is_async=True)
        xh = gl.load(XH5 + row0 + mr)
        q0 = scale * (step * xh + gl.sum(resp_f * u_vec[None, :], 1))
        j_term = two_step * gl.sum(resp_f * j, 1)
        g_c = warpgroup_mma_wait(0, deps=[g_c])
        q1 = scale2 * (step2_512 + j_term + gl.sum(resp_f * g_c, 1))
        q_inv = gl.rsqrt((sq_nx + 2.0 * q0 + q1) * (1.0 / 512.0) + eps)
        gl.store(QInv + (row0 + mr).to(gl.int64), q_inv)
        tma.store_wait(1)
    tma.store_wait(0)


def fused_root_visit_change(steps, projection, j4, wo, routes, clean, inv0, inv, scale, next_x, xh5):
    """Root 4's visit of block 4: (change (n, P, 64) bf16, q_inv0 (n,), q_inv (n, P)), the last two the inverse RMS
    of next_x and of next_x moved by each move's output. projection = c_fc @ frame.T (fp32), j4 = c_proj.T @
    frame.T (bf16), xh5 = next_x @ frame.T."""
    n, p, d, r = steps.shape[0], projection.shape[1], wo.shape[1], routes.shape[1]
    assert p % 64 == 0 and d == 512 and r == 64
    change = torch.empty((n, p, r), device=wo.device, dtype=torch.bfloat16)
    q_inv0 = torch.empty((n,), device=wo.device, dtype=torch.float32)
    q_inv = torch.empty((n, p), device=wo.device, dtype=torch.float32)
    change_desc = TensorDescriptor.from_tensor(change.view(n * p, r), [64, r],
      gl.NVMMASharedLayout.get_default_for([64, r], gl.bfloat16))
    _root_kernel[(n,)](change_desc, projection, j4, wo, routes, clean, inv0, inv, steps, scale, next_x, xh5,
      q_inv0, q_inv, p, num_warps=4, maxnreg=128)
    return change, q_inv0, q_inv
