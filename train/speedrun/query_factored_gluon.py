"""Factored query replay with one token/head-pair per CTA.

Each CTA gathers its token's factors directly from the small weight product once,
keeps them and the rotated keys resident, and iterates over all probe tiles.
Probe-specific changes and frame tiles arrive by TMA.
"""
import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import (
    async_copy as cp, fence_async_shared, mbarrier, tma, warpgroup_mma, warpgroup_mma_wait)
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

EPS = torch.finfo(torch.float32).eps
from visit_chain import _bf16


@gluon.jit
def _head_keys_issue(kh, rh, kt, k_off, r_off, rmask):
    """cp.async of a token's rotated keys / r0' (KR rows at kt) for both heads of the pair: kh rows 16 h + key, rh
    row 8 h (the other rows stay zero)."""
    cp.async_copy_global_to_shared(kh, kt + k_off)
    cp.async_copy_global_to_shared(rh, kt + r_off, mask=rmask)
    cp.commit_group()


@gluon.jit
def _head_scores(a, kh, rh, h: gl.constexpr, K: gl.constexpr, BM: gl.constexpr, mmak: gl.constexpr,
    mmad: gl.constexpr):
    """Head h's raw . k' and raw . r0' (column 0) wgmmas, in flight."""
    ak = gl.convert_layout(a, gl.DotOperandLayout(operand_index=0, parent=mmak, k_width=2))
    ad = gl.convert_layout(a, gl.DotOperandLayout(operand_index=0, parent=mmad, k_width=2))
    sc = warpgroup_mma(ak, kh.slice(h * K, K).permute((1, 0)), gl.zeros([BM, K], gl.float32, mmak), use_acc=False,
      is_async=True)
    q = warpgroup_mma(ad, rh.slice(h * 8, 8).permute((1, 0)), gl.zeros([BM, 8], gl.float32, mmad), use_acc=False,
      is_async=True)
    return sc, q, ak, ad


@gluon.jit
def _head_weights(sc, q, moved, g, shift0, sq, inv0, rk, prob, optr, D: gl.constexpr, EPS_: gl.constexpr):
    """One head's replay weights from raw . k' (sc), raw . r0' (q), |raw|^2 (moved) and the token's operands."""
    dots = gl.convert_layout(gl.sum(q, 1), g.type.layout)  # q's only nonzero column
    qdots = g * dots + shift0 * sq
    qmoved = g * (g * moved + 2 * shift0 * dots) + shift0 * shift0 * sq
    inv = gl.rsqrt((sq + 2 * qdots + qmoved) / D + EPS_)
    alpha = gl.expand_dims(g * inv, 1)
    beta = gl.expand_dims(shift0 * inv + (inv - inv0), 1)
    ds = (alpha * sc + beta * rk[None, :]) * ((D ** -.5) * 1.4426950408889634)
    pu = prob[None, :] * (gl.exp2(ds) - 1.0)
    gl.store(optr, _bf16(pu * gl.expand_dims(1.0 / (1.0 + gl.sum(pu, 1)), 1)))


@gluon.jit
def _issue_moves(change_desc, frame_desc, bar, csm, fsm, token, pair, pos0,
    P: gl.constexpr, R: gl.constexpr, BM: gl.constexpr, WN: gl.constexpr):
    mbarrier.expect(bar, BM * (R + WN) * 2)
    tma.async_copy_global_to_shared(change_desc, [token * P + pos0, 0], bar, csm)
    tma.async_copy_global_to_shared(frame_desc, [pos0, pair * WN], bar, fsm)


@gluon.jit
def _qf_rot_kernel(change_desc, Prod, Routes, frame_desc, Steps, Scale, KR, RK, SQ, Inv0, Inv, Prob, Out,
    P: gl.constexpr, C: gl.constexpr, H: gl.constexpr, D: gl.constexpr, K: gl.constexpr, R: gl.constexpr,
    BM: gl.constexpr, EPS_: gl.constexpr, num_warps: gl.constexpr):
    HP: gl.constexpr = H // 2
    WN: gl.constexpr = 2 * D
    KR_ROWS: gl.constexpr = K + 1
    gl.static_assert(BM == 16 * num_warps)
    pid = gl.program_id(0)
    pair = pid % HP
    token = pid // HP
    csm = gl.allocate_shared_memory(gl.bfloat16, [BM, R], change_desc.layout)
    asm = gl.allocate_shared_memory(gl.bfloat16, [R, WN],
      gl.NVMMASharedLayout.get_default_for([R, WN], gl.bfloat16))
    fsm = gl.allocate_shared_memory(gl.bfloat16, [BM, WN], frame_desc.layout)
    klay: gl.constexpr = gl.NVMMASharedLayout.get_default_for([2 * K, D], gl.bfloat16)
    rlay: gl.constexpr = gl.NVMMASharedLayout.get_default_for([16, D], gl.bfloat16)
    kh = gl.allocate_shared_memory(gl.bfloat16, [2 * K, D], klay)
    rh = gl.allocate_shared_memory(gl.bfloat16, [16, D], rlay)
    bars = gl.allocate_shared_memory(gl.int64, [1, 1], mbarrier.MBarrierLayout())
    mbarrier.init(bars.index(0), count=1)
    factor_layout: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [num_warps, 1], [1, 0])
    factor_r = gl.arange(0, R, gl.SliceLayout(1, factor_layout))
    factor_c = gl.arange(0, WN, gl.SliceLayout(0, factor_layout))
    chosen = gl.load(Routes + token * R + factor_r).to(gl.int64)
    cp.async_copy_global_to_shared(asm, Prod + chosen[:, None] * C + (pair * WN + factor_c)[None, :])
    cp.commit_group()
    _issue_moves(change_desc, frame_desc, bars.index(0), csm, fsm, token, pair, 0, P, R, BM, WN)

    mma: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[num_warps, 1],
      instr_shape=[16, WN, 16])
    mmak: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[num_warps, 1],
      instr_shape=[16, K, 16])
    mmad: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[num_warps, 1],
      instr_shape=[16, 8, 16])
    RL: gl.constexpr = gl.SliceLayout(1, mmak)
    KLY: gl.constexpr = gl.SliceLayout(0, mmak)
    bl: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [num_warps, 1], [1, 0])
    kr = gl.arange(0, 2 * K, gl.SliceLayout(1, bl))
    kc = gl.arange(0, D, gl.SliceLayout(0, bl))
    k_off = ((2 * pair + kr // K) * KR_ROWS + kr % K)[:, None] * D + kc[None, :]
    rr = gl.arange(0, 16, gl.SliceLayout(1, bl))
    r_off = ((2 * pair + rr // 8) * KR_ROWS + K)[:, None] * D + kc[None, :]
    rmask = (rr % 8 == 0)[:, None] & (kc < D)[None, :]
    rh.store(gl.zeros([16, D], gl.bfloat16, bl))
    gl.thread_barrier()
    _head_keys_issue(kh, rh, KR + token.to(gl.int64) * (H * KR_ROWS * D), k_off, r_off, rmask)
    scale = gl.load(Scale).to(gl.float32)
    step = gl.load(Steps + token)
    q_inv0 = gl.load(Inv0 + token)
    rcp_q_inv0 = 1.0 / q_inv0
    zero = gl.zeros([BM, WN], gl.float32, mma)
    rows = gl.arange(0, BM, RL)
    kk = gl.arange(0, K, KLY)
    hk = (token * H + 2 * pair) * K + kk
    rk0 = gl.load(RK + hk)
    rk1 = gl.load(RK + K + hk)
    pr0 = gl.load(Prob + hk)
    pr1 = gl.load(Prob + K + hk)
    sq0 = gl.load(SQ + token * H + 2 * pair)
    sq1 = gl.load(SQ + token * H + 2 * pair + 1)
    inv0_0 = gl.rsqrt(sq0 / D + EPS_)
    inv0_1 = gl.rsqrt(sq1 / D + EPS_)
    cp.wait_group(0)
    fence_async_shared()
    gl.thread_barrier()
    for pos0 in range(0, P, BM):
        mbarrier.wait(bars.index(0), (pos0 // BM) & 1)
        acc = warpgroup_mma(csm, asm, zero, use_acc=False, is_async=True)
        acc = warpgroup_mma_wait(0, deps=[acc])
        raw = scale * (acc + step * fsm.load(mma).to(gl.float32))
        gl.thread_barrier()
        if pos0 + BM < P:
            _issue_moves(change_desc, frame_desc, bars.index(0), csm, fsm, token, pair, pos0 + BM, P, R, BM, WN)
        x0, x1 = gl.split(gl.permute(gl.reshape(_bf16(raw), [BM, 2, D]), (0, 2, 1)))
        s0, q0, a0, d0 = _head_scores(x0, kh, rh, 0, K, BM, mmak, mmad)
        s1, q1, a1, d1 = _head_scores(x1, kh, rh, 1, K, BM, mmak, mmad)
        prow = token * P + pos0 + rows
        g = gl.load(Inv + prow)
        shift0 = g * rcp_q_inv0 - 1.0
        f0 = x0.to(gl.float32)
        f1 = x1.to(gl.float32)
        m0 = gl.convert_layout(gl.sum(f0 * f0, 1), RL)
        m1 = gl.convert_layout(gl.sum(f1 * f1, 1), RL)
        s0, q0, s1, q1 = warpgroup_mma_wait(0, deps=[s0, q0, s1, q1, a0, d0, a1, d1])[:4]
        orow = gl.expand_dims(prow.to(gl.int64) * (H * K), 1) + (2 * pair * K + kk)[None, :]
        _head_weights(s0, q0, m0, g, shift0, sq0, inv0_0, rk0, pr0, Out + orow, D, EPS_)
        _head_weights(s1, q1, m1, g, shift0, sq1, inv0_1, rk1, pr1, Out + orow + K, D, EPS_)
    mbarrier.invalidate(bars.index(0))

@triton.jit
def _rot_keys_kernel(Keys, R0, Cos, Sin, Pos, KR, RK, SQ, H: tl.constexpr, K: tl.constexpr, D: tl.constexpr):
    """Per (token, head): the keys and r0 rotated back by the token's RoPE angles (k' with rope(x) . k = x . k'; the
    Cos/Sin rows at Pos[token]), w_q-interleaved columns, as bf16: KR rows [k' (K), r0' (1)]; RK = r0 . k and
    SQ = |r0|^2 (fp32)."""
    pid = tl.program_id(0).to(tl.int64)
    token = pid // H
    pos = tl.load(Pos + token).to(tl.int64)
    HD: tl.constexpr = D // 2
    kk = tl.arange(0, K)
    ii = tl.arange(0, HD)
    rows = Keys + pid * (K * D) + kk[:, None] * D
    ka = tl.load(rows + ii[None, :]).to(tl.float32)
    kb = tl.load(rows + HD + ii[None, :]).to(tl.float32)
    c = tl.load(Cos + pos * HD + ii)
    s = tl.load(Sin + pos * HD + ii)
    r0a = tl.load(R0 + pid * D + ii)
    r0b = tl.load(R0 + pid * D + HD + ii)
    tl.store(RK + pid * K + kk, tl.sum(ka * r0a[None, :] + kb * r0b[None, :], 1))
    tl.store(SQ + pid, tl.sum(r0a * r0a + r0b * r0b, 0))
    kp = tl.reshape(tl.join(c[None, :] * ka - s[None, :] * kb, s[None, :] * ka + c[None, :] * kb), [K, D])
    up = tl.reshape(tl.join(c * r0a - s * r0b, s * r0a + c * r0b), [D])
    out = KR + pid * ((K + 1) * D)
    dd = tl.arange(0, D)
    tl.store(out + kk[:, None] * D + dd[None, :], kp.to(tl.bfloat16))
    tl.store(out + K * D + dd, up.to(tl.bfloat16))


ROT_CONFIG = dict(BM=64, num_warps=4, maxnreg=128)  # no spills at 128


def rotate_keys(keys: torch.Tensor, r0: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                pos: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The selected tokens' strong keys and reference queries rotated back by each token's RoPE angles
    (_rot_keys_kernel): kr, rk and sq for fused_query_replay_factored_rot."""
    n, heads, count, width = keys.shape
    kr = torch.empty((n, heads, count + 1, width), device=keys.device, dtype=torch.bfloat16)
    rk = torch.empty((n, heads, count), device=keys.device, dtype=torch.float32)
    sq = torch.empty((n, heads), device=keys.device, dtype=torch.float32)
    _rot_keys_kernel[(n * heads,)](keys, r0, cos, sin, pos, kr, rk, sq, heads, count, width, num_warps=1)
    return kr, rk, sq


def fused_query_replay_factored_rot(change: torch.Tensor, steps: torch.Tensor, scale: torch.Tensor,
    at: torch.Tensor, f: torch.Tensor, kr: torch.Tensor, rk: torch.Tensor, sq: torch.Tensor,
    inv0: torch.Tensor, inv: torch.Tensor, prob: torch.Tensor, routes: torch.Tensor) -> torch.Tensor:
    """The factored query replay by _qf_rot_kernel (the scores against rotate_keys' kr, rk and sq, no per-element
    RoPE); the kernel forms the norm's shift inv / inv0 - 1 itself."""
    n, p, r = change.shape
    _, heads, count = prob.shape
    width = kr.shape[-1]
    c = heads * width
    cfg = dict(ROT_CONFIG)
    bm = cfg.pop('BM')
    f32 = lambda z: z.float().contiguous()
    out = torch.empty((n, p, heads * count), device=change.device, dtype=torch.bfloat16)
    change_desc = TensorDescriptor.from_tensor(change.contiguous().view(n * p, r), [bm, r],
      gl.NVMMASharedLayout.get_default_for([bm, r], gl.bfloat16))
    frame_desc = TensorDescriptor.from_tensor(f.contiguous(), [bm, 2 * width],
      gl.NVMMASharedLayout.get_default_for([bm, 2 * width], gl.bfloat16))
    grid = (n * (heads // 2),)
    _qf_rot_kernel[grid](change_desc, at.contiguous(), routes.contiguous(), frame_desc, f32(steps), scale, kr, rk, sq,
        f32(inv0).reshape(-1), f32(inv), f32(prob), out, p, c, heads, width, count, r, BM=bm, EPS_=EPS, **cfg)
    return out
