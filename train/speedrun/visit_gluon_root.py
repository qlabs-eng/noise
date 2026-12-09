"""Hopper Gluon 2-slab BK=256 dynamic-unclamped E4M3 FP8 kernel for Root 4's visit of block 4 (P=64).

Reuses mlp_replicas Out8F8[4] and Scales8[4] directly in a double-buffered 2-slab BK=256 FP8 WGMMA pipeline
(56 KB SMEM, 4 CTAs/SM) with overlapped slab-0/1 cp.async and in-CTA hi+lo E4M3 quantization of NextX.
"""

import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import (
    async_copy as cp,
    fence_async_shared,
    tma,
    warpgroup_mma,
    warpgroup_mma_wait,
)
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

from visit_chain import _bf16
from terminal_panels import _f16x2_lo, _f16x2_hi


@gluon.jit
def _rcp_approx(x):
    return gl.inline_asm_elementwise("rcp.approx.ftz.f32 $0, $1;", "=f,f", [x], dtype=gl.float32, is_pure=True, pack=1)


@gluon.jit
def _root_kernel_p64_fp8(
    change_desc, Proj, J4, WoF8, ScWo4, Routes, Clean, Inv0, Inv, Steps, Scale, NextX, XH5, QInv0, QInv
):
    BM: gl.constexpr = 64
    token = gl.program_id(0)

    # 32 KB (2x64x256 fp8) + 8 KB (gram bf16) + 8 KB (2x16x256 fp8 nx) + 8 KB (sm_j) = 56 KB -> 4 CTAs/SM
    w_stage = gl.allocate_shared_memory(
        gl.float8e4nv, [2, 64, 256], gl.NVMMASharedLayout.get_default_for([64, 256], gl.float8e4nv)
    )
    gram_sm = gl.allocate_shared_memory(
        gl.bfloat16, [64, 64], gl.NVMMASharedLayout.get_default_for([64, 64], gl.bfloat16)
    )
    nx_sm = gl.allocate_shared_memory(
        gl.float8e4nv, [2, 16, 256], gl.NVMMASharedLayout.get_default_for([16, 256], gl.float8e4nv)
    )
    sm_q = w_stage.index(0)._reinterpret(gl.float32, [64, 64], gl.SwizzledSharedLayout(4, 1, 8, [1, 0]))
    sm_j = gl.allocate_shared_memory(gl.bfloat16, [64, 64], change_desc.layout)

    cp_f8: gl.constexpr = gl.BlockedLayout([1, 16], [4, 8], [4, 1], [1, 0])
    j_lay: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [4, 1], [1, 0])
    nx_l: gl.constexpr = gl.BlockedLayout([1, 8], [1, 32], [4, 1], [1, 0])
    copy_q: gl.constexpr = gl.BlockedLayout([1, 4], [2, 16], [4, 1], [1, 0])
    mma64_f8: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 64, 32])
    small16_f8: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 16, 32])
    mma1: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 64, 16])

    r = gl.arange(0, 64, gl.SliceLayout(1, cp_f8))
    cols256 = gl.arange(0, 256, gl.SliceLayout(0, cp_f8))
    rj = gl.arange(0, 64, gl.SliceLayout(1, j_lay))
    jcols = gl.arange(0, 64, gl.SliceLayout(0, j_lay))
    rq = gl.arange(0, 64, gl.SliceLayout(1, copy_q))
    dq = gl.arange(0, 64, gl.SliceLayout(0, copy_q))
    mr = gl.arange(0, 64, gl.SliceLayout(1, mma1))
    mc = gl.arange(0, 64, gl.SliceLayout(0, mma1))

    # 1. Launch slab-0 Wo4 FP8 + sm_j cp.async FIRST to hide latency behind NextX hi+lo E4M3 quantization
    a = gl.load(Routes + token * 64 + r).to(gl.int32)
    aj = gl.load(Routes + token * 64 + rj).to(gl.int32)
    src_q = gl.load(Routes + token * 64 + rq).to(gl.int32)
    cp.async_copy_global_to_shared(sm_j, J4 + (aj[:, None] * BM + jcols[None, :]))
    cp.async_copy_global_to_shared(w_stage.index(0), WoF8 + a[:, None] * 512 + cols256[None, :])
    cp.commit_group()

    # 2. Load NextX (512 fp32) once -> sq_nx + hi+lo E4M3 into nx_sm[0..1] (overlapped behind slab-0).
    vr = gl.arange(0, 16, gl.SliceLayout(1, nx_l))
    vc = gl.arange(0, 256, gl.SliceLayout(0, nx_l))
    nx0 = gl.load(NextX + token * 512 + vc)
    nx1 = gl.load(NextX + token * 512 + 256 + vc)
    sq_nx = gl.sum(nx0 * nx0 + nx1 * nx1, 0)
    am_hi = gl.maximum(gl.maximum(gl.max(gl.abs(nx0), 0), gl.max(gl.abs(nx1), 0)), 1.0e-12) * 1.000001
    sc_hi = am_hi * (1.0 / 448.0)
    inv_hi = 448.0 * _rcp_approx(am_hi)
    pk = gl.inline_asm_elementwise(
        "cvt.rn.satfinite.e4m3x2.f32 $0, $2, $1;",
        "=h,f,f",
        [nx0 * inv_hi, nx1 * inv_hi],
        dtype=gl.uint16,
        is_pure=True,
        pack=1,
    )
    h2 = gl.inline_asm_elementwise("cvt.rn.f16x2.e4m3x2 $0, $1;", "=r,h", [pk], dtype=gl.uint32, is_pure=True, pack=1)
    vq0 = _f16x2_lo(h2)
    vq1 = _f16x2_hi(h2)
    res0 = nx0 - vq0 * sc_hi
    res1 = nx1 - vq1 * sc_hi
    am_lo = gl.maximum(gl.maximum(gl.max(gl.abs(res0), 0), gl.max(gl.abs(res1), 0)), 1.0e-12) * 1.000001
    sc_lo = am_lo * (1.0 / 448.0)
    inv_lo = 448.0 * _rcp_approx(am_lo)
    ql0 = gl.minimum(gl.maximum(res0 * inv_lo, -448.0), 448.0).to(gl.float8e4nv)
    ql1 = gl.minimum(gl.maximum(res1 * inv_lo, -448.0), 448.0).to(gl.float8e4nv)
    z16 = gl.zeros([16, 256], gl.float8e4nv, nx_l)
    nx_sm.index(0).store(
        gl.where((vr == 0)[:, None], vq0.to(gl.float8e4nv)[None, :], gl.where((vr == 1)[:, None], ql0[None, :], z16))
    )
    nx_sm.index(1).store(
        gl.where((vr == 0)[:, None], vq1.to(gl.float8e4nv)[None, :], gl.where((vr == 1)[:, None], ql1[None, :], z16))
    )

    # 3. Issue slab-1 Wo4 FP8, wait for slab-0, pipeline FP8 WGMMAs across slabs 0 -> 1
    cp.async_copy_global_to_shared(w_stage.index(1), WoF8 + a[:, None] * 512 + (256 + cols256)[None, :])
    cp.commit_group()
    cp.wait_group(1)
    fence_async_shared()
    gl.thread_barrier()

    w0_s = w_stage.index(0)
    gram_q = warpgroup_mma(
        w0_s, w0_s.permute((1, 0)), gl.zeros([64, 64], gl.float32, mma64_f8), use_acc=False, is_async=True
    )
    u_q = warpgroup_mma(
        w0_s, nx_sm.index(0).permute((1, 0)), gl.zeros([64, 16], gl.float32, small16_f8), use_acc=False, is_async=True
    )

    cp.wait_group(0)
    fence_async_shared()
    gl.thread_barrier()

    w1_s = w_stage.index(1)
    gram_q = warpgroup_mma(w1_s, w1_s.permute((1, 0)), gram_q, is_async=True)
    u_q = warpgroup_mma(w1_s, nx_sm.index(1).permute((1, 0)), u_q, is_async=True)
    gram_q, u_q = warpgroup_mma_wait(0, deps=[gram_q, u_q])
    gl.thread_barrier()

    # 4. w_stage[0] is now free for sm_q; sm_j completed during slab-0.
    cp.async_copy_global_to_shared(sm_q, Proj + (src_q[:, None] * BM + dq[None, :]))
    cp.commit_group()

    sc_wo = gl.load(ScWo4)
    scale = gl.load(Scale).to(gl.float32)
    scale2 = scale * scale
    eps: gl.constexpr = 1.1920928955078125e-7
    q_inv0 = gl.rsqrt(sq_nx * (1.0 / 512.0) + eps)
    gl.store(QInv0 + token, q_inv0)

    gram_f = gl.convert_layout(gram_q * (sc_wo * sc_wo), mma1)
    gram_sm.store(_bf16(gram_f))
    u_cols = gl.arange(0, 16, gl.SliceLayout(0, small16_f8))
    u_w = gl.where(u_cols == 0, sc_hi * sc_wo, gl.where(u_cols == 1, sc_lo * sc_wo, 0.0))
    u_row = gl.sum(u_q * u_w[None, :], 1)
    u_vec = gl.convert_layout(u_row, gl.SliceLayout(0, mma1))

    step = gl.load(Steps + token)
    inv0 = gl.load(Inv0 + token)
    rcp_inv0 = _rcp_approx(inv0)
    two_step = 2.0 * step
    h = gl.load(Clean + token * 64 + mc).to(gl.float32)
    down = gl.maximum(h, 0.0)
    step2_512 = step * step * 512.0

    row0 = token * BM
    inv = gl.load(Inv + row0 + mr)
    j = sm_j.permute((1, 0)).load(mma1).to(gl.float32)
    cp.wait_group(0)
    fence_async_shared()
    gl.thread_barrier()
    q = sm_q.permute((1, 0)).load(mma1)

    dh = (inv * step)[:, None] * q + (inv * rcp_inv0 - 1.0)[:, None] * h[None, :]
    up = gl.maximum(h[None, :] + dh, 0.0)
    resp_f = (up - down[None, :]) * (up + down[None, :])
    response = _bf16(resp_f)
    sm_j.store(response)
    fence_async_shared()
    gl.thread_barrier()
    tma.async_copy_shared_to_global(change_desc, [row0, 0], sm_j)
    zero64 = gl.zeros([64, 64], gl.float32, mma1)
    g_c = warpgroup_mma(sm_j, gram_sm, zero64, use_acc=False, is_async=True)
    xh = gl.load(XH5 + row0 + mr)
    q0 = scale * (step * xh + gl.sum(resp_f * u_vec[None, :], 1))
    j_term = two_step * gl.sum(resp_f * j, 1)
    g_c = warpgroup_mma_wait(0, deps=[g_c])
    q1 = scale2 * (step2_512 + j_term + gl.sum(resp_f * g_c, 1))
    q_inv = gl.rsqrt((sq_nx + 2.0 * q0 + q1) * (1.0 / 512.0) + eps)
    gl.store(QInv + (row0 + mr).to(gl.int64), q_inv)
    tma.store_wait(0)


def fused_root_visit_change_fp8(
    steps, projection, j4, wo_f8, sc_wo4, routes, clean, inv0, inv, scale, next_x, xh5, maxnreg=128
):
    n, p, d, r = steps.shape[0], projection.shape[1], wo_f8.shape[1], routes.shape[1]
    assert p == 64 and d == 512 and r == 64
    change = torch.empty((n, p, r), device=wo_f8.device, dtype=torch.bfloat16)
    q_inv0 = torch.empty((n,), device=wo_f8.device, dtype=torch.float32)
    q_inv = torch.empty((n, p), device=wo_f8.device, dtype=torch.float32)
    change_desc = TensorDescriptor.from_tensor(
        change.view(n * p, r), [64, r], gl.NVMMASharedLayout.get_default_for([64, r], gl.bfloat16)
    )
    _root_kernel_p64_fp8[(n,)](
        change_desc,
        projection,
        j4,
        wo_f8,
        sc_wo4,
        routes,
        clean,
        inv0,
        inv,
        steps,
        scale,
        next_x,
        xh5,
        q_inv0,
        q_inv,
        num_warps=4,
        maxnreg=maxnreg,
    )
    return change, q_inv0, q_inv
