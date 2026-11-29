"""MLP credits: the Cut's pre-activation RMS of each token, and the hidden credits with measured finite responses for
the Cut and the Identity phase. The product credit @ c_proj takes 8-bit (E4M3) operands, each credit row and each
layer's c_proj scaled to a maximum magnitude of 448, and accumulates in fp32: an approximation of the bf16 product."""
import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import (
    mbarrier, tma, warpgroup_mma, warpgroup_mma_wait)
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor


@triton.jit
def _finalize_psq_rms_kernel(PartSq, Rms, NP: tl.constexpr, N: tl.constexpr, BR: tl.constexpr):
    layer = tl.program_id(1).to(tl.int64)
    row = tl.program_id(0) * BR + tl.arange(0, BR)
    col = tl.arange(0, NP)
    M: tl.constexpr = 4096
    psq = tl.load(PartSq + (layer * M + row[:, None]) * NP + col[None, :], eviction_policy='evict_first')
    rms = tl.maximum(tl.sqrt(tl.sum(psq, axis=1) * (1.0 / N)), 1.0e-6)
    tl.store(Rms + layer * M + row, rms)


def finalize_psq_rms(psq_stack: torch.Tensor) -> torch.Tensor:
    """Each token's RMS over its 2,048 pre-activations, (layers, 4096), from their partial sums of squares psq_stack."""
    layers, m, np_cols = psq_stack.shape
    rms = torch.empty((layers, m), device=psq_stack.device, dtype=torch.float32)
    _finalize_psq_rms_kernel[(m // 16, layers)](psq_stack, rms, NP=np_cols, N=2048, BR=16, num_warps=4)
    return rms


@gluon.jit
def _hidden_credits_fp8_kernel(
    a_desc, wt_desc, SA_ROW, S8, SW, U, RmsOrStep, Out,
    M: gl.constexpr, N: gl.constexpr, K: gl.constexpr,
    Sigma: gl.constexpr, BM: gl.constexpr, BN: gl.constexpr, BK: gl.constexpr,
    GROUP: gl.constexpr, IS_CUT: gl.constexpr, num_warps: gl.constexpr,
):
    """Out[l] = bf16(read * response) for layer l. read: BM credit rows times BN rows of layer l's c_proj transpose,
    rounded to bf16, times their scales. response: the activation's finite response to its pre-activation moved by
    +-step. IS_CUT: block l's MLP reads block l + 1's credit times the residual scalar S8[l + 1] (block 7's: the top
    credit); otherwise every layer reads the top credit times S8[l]."""
    pid, layer = gl.program_id(0), gl.program_id(1)
    NM: gl.constexpr = M // BM
    NN: gl.constexpr = N // BN
    grp = pid // (GROUP * NN)
    first = grp * GROUP
    gsz = gl.minimum(NM - first, GROUP)
    pm = first + (pid % (GROUP * NN)) % gsz
    pn = (pid % (GROUP * NN)) // gsz
    m0 = pm * BM
    n0 = pn * BN
    a_row0 = (gl.minimum(gl.maximum(layer - 3, 0), 3) * M + m0) if IS_CUT else m0
    w_row0 = layer * N + n0
    gl.static_assert(K // BK == 4)

    asm = gl.allocate_shared_memory(gl.float8e4nv, [2, BM, BK], a_desc.layout)
    wsm = gl.allocate_shared_memory(gl.float8e4nv, [2, BN, BK], wt_desc.layout)
    bar = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    NBYTES: gl.constexpr = BM * BK + BN * BK
    for s in gl.static_range(2):
        mbarrier.init(bar.index(s), count=1)
        mbarrier.expect(bar.index(s), NBYTES)
        tma.async_copy_global_to_shared(a_desc, [a_row0, s * BK], bar.index(s), asm.index(s))
        tma.async_copy_global_to_shared(wt_desc, [w_row0, s * BK], bar.index(s), wsm.index(s))

    mma_l: gl.constexpr = gl.NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=[num_warps, 1], instr_shape=[16, BN, 32])
    acc = gl.zeros([BM, BN], gl.float32, mma_l)
    mbarrier.wait(bar.index(0), 0)
    acc = warpgroup_mma(asm.index(0), wsm.index(0).permute((1, 0)), acc, use_acc=False, is_async=True)
    mbarrier.wait(bar.index(1), 0)
    acc = warpgroup_mma(asm.index(1), wsm.index(1).permute((1, 0)), acc, is_async=True)
    acc = warpgroup_mma_wait(1, deps=[acc])
    gl.thread_barrier()
    mbarrier.expect(bar.index(0), NBYTES)
    tma.async_copy_global_to_shared(a_desc, [a_row0, 2 * BK], bar.index(0), asm.index(0))
    tma.async_copy_global_to_shared(wt_desc, [w_row0, 2 * BK], bar.index(0), wsm.index(0))
    mbarrier.wait(bar.index(0), 1)
    acc = warpgroup_mma(asm.index(0), wsm.index(0).permute((1, 0)), acc, is_async=True)
    acc = warpgroup_mma_wait(1, deps=[acc])
    gl.thread_barrier()
    mbarrier.expect(bar.index(1), NBYTES)
    tma.async_copy_global_to_shared(a_desc, [a_row0, 3 * BK], bar.index(1), asm.index(1))
    tma.async_copy_global_to_shared(wt_desc, [w_row0, 3 * BK], bar.index(1), wsm.index(1))
    mbarrier.wait(bar.index(1), 1)
    acc = warpgroup_mma(asm.index(1), wsm.index(1).permute((1, 0)), acc, is_async=True)
    acc = warpgroup_mma_wait(0, deps=[acc])
    for s in gl.static_range(2):
        mbarrier.invalidate(bar.index(s))

    ep_l: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [num_warps, 1], [1, 0])
    ep_sm_l: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BM, BN], gl.bfloat16)
    gl.thread_barrier()
    N_REP: gl.constexpr = (2 * BK) // (2 * BM)
    ep_sm = wsm._reinterpret(gl.bfloat16, [N_REP, BM, BN], ep_sm_l).index(0)
    ep_sm.store(acc.to(gl.bfloat16))
    gl.thread_barrier()
    read = ep_sm.load(ep_l).to(gl.float32)

    rm = m0 + gl.arange(0, BM, gl.SliceLayout(1, ep_l))
    rn = n0 + gl.arange(0, BN, gl.SliceLayout(0, ep_l))
    row_off = layer.to(gl.int64) * M + rm.to(gl.int64)
    off = row_off[:, None] * N + rn[None, :]
    if IS_CUT:
        sc_idx = gl.where(layer < 4, layer, gl.minimum(layer + 1, 7))
        sc_off = sc_idx.to(gl.int64) * M + rm.to(gl.int64)
        gain = gl.where((layer >= 4) & (layer < 7),
                        gl.load(S8 + gl.minimum(layer + 1, 7)),
                        gl.full((), 1.0, gl.float32))
        scale_row = gl.load(SA_ROW + sc_off, eviction_policy='evict_first') * (gain * gl.load(SW + layer))
        step = (Sigma * gl.load(RmsOrStep + row_off, eviction_policy='evict_first'))[:, None]
    else:
        scale_row = gl.load(SA_ROW + rm) * (gl.load(S8 + layer) * gl.load(SW + layer))
        step = gl.load(RmsOrStep + row_off, eviction_policy='evict_first')[:, None]
    u = gl.load(U + off, eviction_policy='evict_first').to(gl.float32)
    inv_2step = 0.5 / step
    up = gl.maximum(u + step, 0.0)
    down = gl.maximum(u - step, 0.0)
    response = ((up - down) * (up + down)) * inv_2step
    gl.store(Out + off, ((read * scale_row[:, None]) * response).to(gl.bfloat16), eviction_policy='evict_first')


def hidden_credits_rms(u_stack: torch.Tensor, a_e4: torch.Tensor, a_scales: torch.Tensor,
                       resid_lambdas: torch.Tensor, wt_f8: torch.Tensor, s_w: torch.Tensor,
                       rms_stack: torch.Tensor, sigma: float, is_cut: bool = True) -> torch.Tensor:
    """The hidden credits, (8, m, 2048) bf16. Cut: a_e4 and a_scales are root_carry's operands and scales, rms_stack
    finalize_psq_rms's. Identity (is_cut False): a_e4, a_scales and resid_lambdas are
    id_kernels.block_and_scalar_credits' top credit, row scales and layer scalars; rms_stack holds the finite steps."""
    layers, m, n = u_stack.shape
    k = a_e4.shape[-1]
    assert layers == 8 and k == 512 and n == 2048
    assert a_e4.shape == ((4, m, 512) if is_cut else (m, 512)) and a_scales.shape == ((8, m) if is_cut else (m,))
    assert (a_e4.is_contiguous() and a_scales.is_contiguous() and resid_lambdas.is_contiguous()
            and wt_f8.is_contiguous() and u_stack.is_contiguous() and rms_stack.is_contiguous())
    bm, bn, bk = 128, 128, 128
    ad = TensorDescriptor.from_tensor(a_e4.view(-1, k), [bm, bk],
                                      gl.NVMMASharedLayout.get_default_for([bm, bk], gl.float8e4nv))
    wd = TensorDescriptor.from_tensor(wt_f8.view(-1, k), [bn, bk],
                                      gl.NVMMASharedLayout.get_default_for([bn, bk], gl.float8e4nv))
    output = torch.empty((layers, m, n), device=a_e4.device, dtype=torch.bfloat16)
    _hidden_credits_fp8_kernel[((m // bm) * (n // bn), layers)](
        ad, wd, a_scales, resid_lambdas, s_w, u_stack, rms_stack, output,
        m, n, k, sigma, bm, bn, bk, 8, IS_CUT=is_cut, num_warps=4)
    return output
