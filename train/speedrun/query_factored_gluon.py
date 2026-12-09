"""Single-iteration P=64 Hopper Gluon factored query replay."""

import bin_attention
import torch
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import (
    async_copy as cp,
    fence_async_shared,
    mbarrier,
    tma,
    warpgroup_mma,
    warpgroup_mma_wait,
)
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

EPS = torch.finfo(torch.float32).eps
from visit_chain import _bf16


@gluon.jit
def _rcp_approx(x):
    return gl.inline_asm_elementwise("rcp.approx.ftz.f32 $0, $1;", "=f,f", [x], dtype=gl.float32, is_pure=True, pack=1)


@gluon.jit
def _head_weights_fused(
    sq_all,
    moved,
    g,
    shift0,
    sq,
    inv0,
    rk_base,
    pr_base,
    Out,
    prow,
    pair,
    h_idx: gl.constexpr,
    H: gl.constexpr,
    K: gl.constexpr,
    D: gl.constexpr,
    BM: gl.constexpr,
    EPS_: gl.constexpr,
):
    """Extract [64, 16] scores and col-16 dot from [64, 32] WGMMA output, compute replay weights, store bf16."""
    sc, q_pad = gl.split(gl.permute(gl.reshape(sq_all, [BM, 2, K]), (0, 2, 1)))
    sc_lay: gl.constexpr = sc.type.layout
    rl_sc: gl.constexpr = gl.SliceLayout(1, sc_lay)
    kl_sc: gl.constexpr = gl.SliceLayout(0, sc_lay)
    dots = gl.convert_layout(gl.sum(q_pad, 1), rl_sc)
    g_c = gl.convert_layout(g, rl_sc)
    sh_c = gl.convert_layout(shift0, rl_sc)
    mv_c = gl.convert_layout(moved, rl_sc)
    qdots = g_c * dots + sh_c * sq
    qmoved = g_c * (g_c * mv_c + 2.0 * sh_c * dots) + sh_c * sh_c * sq
    inv = gl.rsqrt((sq + 2.0 * qdots + qmoved) * (1.0 / D) + EPS_)
    alpha = gl.expand_dims(g_c * inv, 1)
    beta = gl.expand_dims(sh_c * inv + (inv - inv0), 1)
    kk = gl.arange(0, K, kl_sc)
    rk = gl.load(rk_base + kk)
    prob = gl.load(pr_base + kk)
    ds = (alpha * sc + beta * rk[None, :]) * ((D**-0.5) * 1.4426950408889634)
    pu = prob[None, :] * (gl.exp2(ds) - 1.0)
    inv_den = _rcp_approx(1.0 + gl.sum(pu, 1))
    prow_c = gl.convert_layout(prow, rl_sc)
    orow = gl.expand_dims(prow_c.to(gl.int64) * (H * K), 1) + ((2 * pair + h_idx) * K + kk)[None, :]
    gl.store(Out + orow, _bf16(pu * gl.expand_dims(inv_den, 1)))


@gluon.jit
def _qf_rot_p64_kernel(
    change_desc,
    Prod,
    Routes,
    frame_desc,
    Steps,
    Scale,
    KR,
    RK,
    SQ,
    Inv0,
    Inv,
    Prob,
    Out,
    P: gl.constexpr,
    C: gl.constexpr,
    H: gl.constexpr,
    D: gl.constexpr,
    K: gl.constexpr,
    R: gl.constexpr,
    BM: gl.constexpr,
    EPS_: gl.constexpr,
    num_warps: gl.constexpr,
):
    HP: gl.constexpr = H // 2
    WN: gl.constexpr = 2 * D
    KR_ROWS: gl.constexpr = K + 1
    gl.static_assert(BM == 64 and P == 64 and K == 16 and D == 64 and num_warps == 4)
    pid = gl.program_id(0)
    pair = pid % HP
    token = pid // HP

    # 8 + 16 + 16 + 8 = 48 KB SMEM -> 4 CTAs/SM (12.00 exact waves at N=1584)
    csm = gl.allocate_shared_memory(gl.bfloat16, [BM, R], change_desc.layout)
    asm = gl.allocate_shared_memory(gl.bfloat16, [R, WN], gl.NVMMASharedLayout.get_default_for([R, WN], gl.bfloat16))
    fsm = gl.allocate_shared_memory(gl.bfloat16, [BM, WN], frame_desc.layout)
    krh = gl.allocate_shared_memory(gl.bfloat16, [64, D], gl.NVMMASharedLayout.get_default_for([64, D], gl.bfloat16))
    bar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    mbarrier.init(bar, count=1)

    # Issue all four async loads immediately.
    mbarrier.expect(bar, BM * (R + WN) * 2)
    tma.async_copy_global_to_shared(change_desc, [token * P, 0], bar, csm)
    tma.async_copy_global_to_shared(frame_desc, [0, pair * WN], bar, fsm)

    bl: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [num_warps, 1], [1, 0])
    factor_r = gl.arange(0, R, gl.SliceLayout(1, bl))
    factor_c = gl.arange(0, WN, gl.SliceLayout(0, bl))
    chosen = gl.load(Routes + token * R + factor_r).to(gl.int64)
    cp.async_copy_global_to_shared(asm, Prod + chosen[:, None] * C + (pair * WN + factor_c)[None, :])

    kr = gl.arange(0, 64, gl.SliceLayout(1, bl))
    kc = gl.arange(0, D, gl.SliceLayout(0, bl))
    h_loc = kr // 32
    r_loc = kr % 32
    k_mask = (r_loc <= K)[:, None] & (kc < D)[None, :]
    k_off = ((2 * pair + h_loc) * KR_ROWS + gl.minimum(r_loc, K))[:, None] * D + kc[None, :]
    cp.async_copy_global_to_shared(krh, KR + token.to(gl.int64) * (H * KR_ROWS * D) + k_off, mask=k_mask)
    cp.commit_group()

    mma: gl.constexpr = gl.NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=[num_warps, 1], instr_shape=[16, WN, 16]
    )
    mmak32: gl.constexpr = gl.NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=[num_warps, 1], instr_shape=[16, 32, 16]
    )
    RL: gl.constexpr = gl.SliceLayout(1, mmak32)

    scale = gl.load(Scale).to(gl.float32)
    step = gl.load(Steps + token)
    q_inv0 = gl.load(Inv0 + token)
    rcp_q_inv0 = _rcp_approx(q_inv0)
    sq0 = gl.load(SQ + token * H + 2 * pair)
    sq1 = gl.load(SQ + token * H + 2 * pair + 1)
    inv0_0 = gl.rsqrt(sq0 * (1.0 / D) + EPS_)
    inv0_1 = gl.rsqrt(sq1 * (1.0 / D) + EPS_)
    prow = token * P + gl.arange(0, BM, RL)
    g = gl.load(Inv + prow)
    shift0 = g * rcp_q_inv0 - 1.0

    cp.wait_group(0)
    mbarrier.wait(bar, 0)
    fence_async_shared()
    gl.thread_barrier()

    acc = warpgroup_mma(csm, asm, gl.zeros([BM, WN], gl.float32, mma), use_acc=False, is_async=True)
    f_reg = fsm.load(mma).to(gl.float32)
    acc = warpgroup_mma_wait(0, deps=[acc])
    raw = scale * (acc + step * f_reg)
    x0, x1 = gl.split(gl.permute(gl.reshape(_bf16(raw), [BM, 2, D]), (0, 2, 1)))
    a0 = gl.convert_layout(x0, gl.DotOperandLayout(operand_index=0, parent=mmak32, k_width=2))
    a1 = gl.convert_layout(x1, gl.DotOperandLayout(operand_index=0, parent=mmak32, k_width=2))
    z32 = gl.zeros([BM, 32], gl.float32, mmak32)
    sq0_all = warpgroup_mma(a0, krh.slice(0, 32).permute((1, 0)), z32, use_acc=False, is_async=True)
    sq1_all = warpgroup_mma(a1, krh.slice(32, 32).permute((1, 0)), z32, use_acc=False, is_async=True)
    f0 = x0.to(gl.float32)
    f1 = x1.to(gl.float32)
    m0 = gl.convert_layout(gl.sum(f0 * f0, 1), RL)
    m1 = gl.convert_layout(gl.sum(f1 * f1, 1), RL)
    sq0_all, sq1_all = warpgroup_mma_wait(0, deps=[sq0_all, sq1_all, a0, a1])[:2]

    hk_base = (token * H + 2 * pair) * K
    _head_weights_fused(
        sq0_all, m0, g, shift0, sq0, inv0_0, RK + hk_base, Prob + hk_base, Out, prow, pair, 0, H, K, D, BM, EPS_
    )
    _head_weights_fused(
        sq1_all, m1, g, shift0, sq1, inv0_1, RK + hk_base + K, Prob + hk_base + K, Out, prow, pair, 1, H, K, D, BM, EPS_
    )
    mbarrier.invalidate(bar)


def fused_query_replay_factored_rot(
    change: torch.Tensor,
    steps: torch.Tensor,
    scale: torch.Tensor,
    at: torch.Tensor,
    f: torch.Tensor,
    kr: torch.Tensor,
    rk: torch.Tensor,
    sq: torch.Tensor,
    inv0: torch.Tensor,
    inv: torch.Tensor,
    prob: torch.Tensor,
    routes: torch.Tensor,
) -> torch.Tensor:
    n, p, r = change.shape
    _, heads, count = prob.shape
    width = kr.shape[-1]
    c = heads * width
    bm = 64
    f32 = lambda z: z.float().contiguous()
    out = torch.empty((n, p, heads * count), device=change.device, dtype=torch.bfloat16)
    change_desc = TensorDescriptor.from_tensor(
        change.contiguous().view(n * p, r), [bm, r], gl.NVMMASharedLayout.get_default_for([bm, r], gl.bfloat16)
    )
    frame_desc = TensorDescriptor.from_tensor(
        f.contiguous(), [bm, 2 * width], gl.NVMMASharedLayout.get_default_for([bm, 2 * width], gl.bfloat16)
    )
    grid = (n * (heads // 2),)
    bin_attention._qf_rot_p64_lowreg_k[grid](
        change_desc,
        at.contiguous(),
        routes.contiguous(),
        frame_desc,
        f32(steps),
        scale,
        kr,
        rk,
        sq,
        f32(inv0).reshape(-1),
        f32(inv),
        f32(prob),
        out,
        p,
        c,
        heads,
        width,
        count,
        r,
        BM=bm,
        EPS_=EPS,
        num_warps=4,
        maxnreg=128,
    )
    return out
