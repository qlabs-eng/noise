import math
import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.ampere import async_copy as cp
from triton.experimental.gluon.language.nvidia.hopper import (
    fence_async_shared,
    warpgroup_mma,
    warpgroup_mma_wait,
)

EPS = torch.finfo(torch.float32).eps
_WALSH_CACHE = {}
COMPACT_TAU = 0.008
Q_FP8_SCALE = 56.0


def warm_constants(device: torch.device) -> None:
    for k in (16, 32, 64, 128):
        key = (k, device)
        if key not in _WALSH_CACHE:
            h = torch.tensor([[1.0]], device=device, dtype=torch.float32)
            while h.shape[0] < k:
                h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
            _WALSH_CACHE[key] = (h / math.sqrt(k)).contiguous()


def _walsh(k: int, device: torch.device) -> torch.Tensor:
    key = (k, device)
    if key not in _WALSH_CACHE:
        warm_constants(device)
    return _WALSH_CACHE[key]


def _orthonormal_rows_2d(rows: torch.Tensor) -> torch.Tensor:
    chol, _ = torch.linalg.cholesky_ex(rows @ rows.mT, check_errors=False)
    return torch.linalg.solve_triangular(chol, rows, upper=False)


def rotary_covariance_moments(device, window):
    lag = torch.arange(window, dtype=torch.float64)
    freq = torch.pow(10000.0, -torch.arange(0, 64, 2, dtype=torch.float64) / 64.0)
    phase = lag[:, None] * freq
    c = torch.cat((phase.cos(), phase.cos()), dim=1)
    s = torch.cat((phase.sin(), -phase.sin()), dim=1)
    mass = 1.0 / (lag + 1.0)
    mass /= mass.sum()
    return tuple(
        ((left.T * mass) @ right).to(device=device, dtype=torch.float32) for left, right in ((c, c), (s, c), (s, s))
    )


def score_gram(k_w, q_w, head_w, moments):
    q_cov = torch.bmm(q_w, q_w.mT)
    q_cov = q_cov / q_cov.diagonal(dim1=1, dim2=2).mean(1).clamp_min(1.0e-12)[:, None, None]
    cc, sc, ss = moments
    cross = sc * q_cov.roll(32, 1)
    rotary_cov = cc * q_cov + cross + cross.mT + ss * q_cov.roll((32, 32), (1, 2))
    wk = (k_w * head_w.sqrt()[:, None, None]).reshape(512, 512)
    scored_keys = torch.bmm(rotary_cov, wk.view(8, 64, 512)).reshape(512, 512)
    raw = wk.T @ wk
    weighted = wk.T @ scored_keys
    weighted = 0.5 * (weighted + weighted.T)
    return raw / raw.trace().clamp_min(1.0e-12), weighted / weighted.trace().clamp_min(1.0e-12)


class SharedKVFrame:
    def __init__(self, device: torch.device, seed: int, rank: int, layer: int = 5, n_probes: int = 32):
        warm_constants(device)
        self.rotary_moments = rotary_covariance_moments(device, 128)
        self.layer = layer
        self.n_probes = n_probes
        self._rng = torch.Generator(device=device).manual_seed(seed + 19007 + 1009 * layer + 104729 * rank)
        self._walsh = _walsh(n_probes, device).to(torch.float64)
        eye = torch.eye(512, device=device, dtype=torch.float64)
        self._top = eye[:n_probes].clone()
        self._fresh_top = torch.empty_like(self._top)
        self._next_top = torch.empty_like(self._top)
        self._gram = torch.zeros_like(eye)
        self._frame = self._mixed_frame(self._top).to(torch.bfloat16)
        self._next_frame = torch.empty_like(self._frame)
        self._signed = torch.empty_like(self._frame)
        self._gram_graph = None
        self._warm_graph = None
        self._fresh_graph = None

    def _mixed_frame(self, top: torch.Tensor) -> torch.Tensor:
        return self._walsh @ top

    def sample_frame_in_graph(self, signs: torch.Tensor) -> torch.Tensor:
        torch.mul(self._frame, signs[: self.n_probes, None].to(torch.bfloat16), out=self._signed)
        return self._signed

    def prepare_gram(self, bf16_weights: dict) -> None:
        j = self.layer
        o_w = bf16_weights[f"transformer.h.{j}.attn.c_proj"].float().view(512, 8, 64)
        head_w = o_w.square().sum(dim=(0, 2))
        head_w = head_w / head_w.sum().clamp_min(1.0e-12)
        k_w = bf16_weights[f"transformer.h.{j}.attn.c_k"].float().view(8, 64, 512)
        q_w = bf16_weights[f"transformer.h.{j}.attn.c_q"].float().view(8, 64, 512)
        raw, scored = score_gram(k_w, q_w, head_w, self.rotary_moments)
        gk = torch.lerp(raw, scored, 0.75)
        square = gk @ gk
        square.div_(square.diagonal().sum().clamp_min(1.0e-12))
        square.diagonal().add_(0.05 / 512.0)
        self._gram.copy_(square)

    def _solve_from_top(self, top: torch.Tensor, iters: int) -> None:
        for _ in range(iters):
            top = _orthonormal_rows_2d(top @ self._gram)
        self._next_top.copy_(top)
        self._next_frame.copy_(self._mixed_frame(top))

    def run_gram(self, bf16_weights: dict) -> None:
        if self._gram_graph is not None:
            self._gram_graph.replay()
        else:
            self.prepare_gram(bf16_weights)

    def run_solve(self, fresh_q0: bool) -> None:
        if fresh_q0:
            torch.randn(
                self._top.shape,
                dtype=self._top.dtype,
                device=self._top.device,
                generator=self._rng,
                out=self._fresh_top,
            )
            if self._fresh_graph is not None:
                self._fresh_graph.replay()
            else:
                self._solve_from_top(self._fresh_top, 4)
        else:
            if self._warm_graph is not None:
                self._warm_graph.replay()
            else:
                self._solve_from_top(self._top, 1)

    def commit_staged(self) -> None:
        self._top.copy_(self._next_top)
        self._frame.copy_(self._next_frame)

    def init_from_weights(self, bf16_weights: dict) -> None:
        self.run_gram(bf16_weights)
        self.run_solve(fresh_q0=True)
        self.commit_staged()

    def capture_graphs(self, bf16_weights: dict, stream: torch.cuda.Stream, pool=None):
        rng = self._rng.get_state()
        top0 = self._top.clone()
        f0 = self._frame.clone()
        eye = torch.eye(512, device=self._gram.device, dtype=self._gram.dtype)
        cur = torch.cuda.current_stream()
        stream.wait_stream(cur)
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.prepare_gram(bf16_weights)
        cur.wait_stream(stream)
        torch.cuda.synchronize()
        self._gram_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self._gram_graph, pool=pool, stream=stream):
            self.prepare_gram(bf16_weights)
        if pool is None:
            pool = self._gram_graph.pool()
        with torch.cuda.stream(stream):
            self._gram_graph.replay()
        torch.cuda.synchronize()
        self._gram.copy_(eye)
        self._fresh_top.copy_(self._top)
        torch.cuda.synchronize()
        try:
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self._solve_from_top(self._top, 1)
                    self._solve_from_top(self._fresh_top, 4)
            cur.wait_stream(stream)
            torch.cuda.synchronize()
            wg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(wg, pool=pool, stream=stream):
                self._solve_from_top(self._top, 1)
            fg = torch.cuda.CUDAGraph()
            with torch.cuda.graph(fg, pool=pool, stream=stream):
                self._solve_from_top(self._fresh_top, 4)
            with torch.cuda.stream(stream):
                wg.replay()
                fg.replay()
            self._warm_graph = wg
            self._fresh_graph = fg
        except RuntimeError:
            self._warm_graph = None
            self._fresh_graph = None
        torch.cuda.synchronize()
        self._top.copy_(top0)
        self._frame.copy_(f0)
        self._gram.zero_()
        self._next_top.zero_()
        self._next_frame.zero_()
        self._fresh_top.zero_()
        self._rng.set_state(rng)
        torch.cuda.synchronize()
        return pool


@triton.jit
def _rcp_approx(x):
    return tl.inline_asm_elementwise(
        "rcp.approx.ftz.f32 $0, $1;", constraints="=f,f", args=[x], dtype=tl.float32, is_pure=True, pack=1
    )


@triton.jit
def _tanh_approx(x):
    return tl.inline_asm_elementwise(
        "tanh.approx.f32 $0, $1;", constraints="=f,f", args=[x], dtype=tl.float32, is_pure=True, pack=1
    )


@gluon.jit
def _gl_rcp(x):
    return gl.inline_asm_elementwise("rcp.approx.ftz.f32 $0, $1;", "=f,f", [x], dtype=gl.float32, is_pure=True, pack=1)


@gluon.jit
def _gl_tanh(x):
    return gl.inline_asm_elementwise("tanh.approx.f32 $0, $1;", "=f,f", [x], dtype=gl.float32, is_pure=True, pack=1)


@gluon.jit
def _gl_log2(x):
    return gl.inline_asm_elementwise("lg2.approx.ftz.f32 $0, $1;", "=f,f", [x], dtype=gl.float32, is_pure=True, pack=1)




@triton.jit
def _wo1_col_sq_kernel(Wo0, WoColSq0):
    h = tl.program_id(0)
    cols = h * 64 + tl.arange(0, 64)
    rows = tl.arange(0, 64)
    acc0 = tl.zeros((64,), dtype=tl.float32)
    for r0 in tl.static_range(0, 512, 64):
        r = r0 + rows[:, None]
        w0 = tl.load(Wo0 + r * 512 + cols[None, :]).to(tl.float32)
        acc0 += tl.sum(w0 * w0, 0)
    tl.store(WoColSq0 + cols, acc0)




@triton.jit
def _prep_rot_u_kernel(UwkBf16, Cos, Sin, RotU, T: tl.constexpr, P: tl.constexpr, BT_U: tl.constexpr):
    """Precompute RoPE-rotated probe keys RotU[s_pos, h, p, 64] (bf16) once per position s_pos (shared across all B contexts)."""
    t0 = tl.program_id(0) * BT_U
    h = tl.program_id(1)
    ps = tl.arange(0, P)
    d32 = tl.arange(0, 32)
    src = (ps[:, None] * 8 + h) * 64
    u0 = tl.load(UwkBf16 + src + d32[None, :]).to(tl.float32)
    u1 = tl.load(UwkBf16 + src + 32 + d32[None, :]).to(tl.float32)
    for k in tl.static_range(BT_U):
        s_pos = t0 + k
        cs = tl.load(Cos + s_pos * 32 + d32)
        sn = tl.load(Sin + s_pos * 32 + d32)
        r0 = (u0 * cs[None, :] + u1 * sn[None, :]).to(tl.bfloat16)
        r1 = (u1 * cs[None, :] - u0 * sn[None, :]).to(tl.bfloat16)
        dst = (((s_pos * 8 + h) * P + ps[:, None]) * 64).to(tl.int64)
        tl.store(RotU + dst + d32[None, :], r0)
        tl.store(RotU + dst + 32 + d32[None, :], r1)






@triton.jit
def _prep_key_moves_fused_bh_kernel(
    Blk,
    FrameBf16,
    K,
    KeyInv,
    Cos,
    Sin,
    UwkBf16,
    AlphaC,
    AlphaU,
    StepOut,
    T: tl.constexpr,
    P: tl.constexpr,
    BT: tl.constexpr,
    SIGMA: tl.constexpr,
    FLOOR: tl.constexpr,
):
    ctx = tl.program_id(0)
    tile = tl.program_id(1)
    s_pos = tile * BT + tl.arange(0, BT)
    s_glob = ctx * T + s_pos
    ps = tl.arange(0, P)
    d32 = tl.arange(0, 32)
    d64 = tl.arange(0, 64)
    eps: tl.constexpr = 1.1920928955078125e-7
    SCALE_LOG2E: tl.constexpr = 0.18033688011112042
    xsq = tl.zeros((BT,), dtype=tl.float32)
    usq = tl.zeros((P,), dtype=tl.float32)
    xu = tl.zeros((BT, P), dtype=tl.float32)
    for c0 in tl.static_range(0, 512, 64):
        x_c = tl.load(Blk + s_glob[:, None] * 512 + (c0 + d64)[None, :]).to(tl.float32)
        xsq += tl.sum(x_c * x_c, 1)
        f_c = tl.load(FrameBf16 + ps[:, None] * 512 + (c0 + d64)[None, :])
        f_f = f_c.to(tl.float32)
        usq += tl.sum(f_f * f_f, 1)
        xu += tl.dot(x_c.to(tl.bfloat16), tl.trans(f_c))
    inv0 = tl.rsqrt(xsq * (1.0 / 512.0) + eps)
    sgn = 1.0 - 2.0 * ((s_glob ^ (s_glob >> 1)) & 1).to(tl.float32)
    step = tl.maximum(tl.sqrt(xsq) * SIGMA, FLOOR) * sgn
    tl.store(StepOut + s_glob, step)
    x_p_sq = xsq[:, None] + 2.0 * step[:, None] * xu + (step * step)[:, None] * usq[None, :]
    inv_p = tl.rsqrt(tl.maximum(x_p_sq * (1.0 / 512.0), 0.0) + eps)
    scale_c = inv_p / inv0[:, None]
    scale_u = inv_p * step[:, None]
    cs = tl.load(Cos + s_pos[:, None] * 32 + d32[None, :])
    sn = tl.load(Sin + s_pos[:, None] * 32 + d32[None, :])
    for h in tl.static_range(8):
        ch = ctx * 8 + h
        k_base = (ch * T + s_pos[:, None]) * 64
        kc0 = tl.load(K + k_base + d32[None, :]).to(tl.float32)
        kc1 = tl.load(K + k_base + 32 + d32[None, :]).to(tl.float32)
        ki = tl.load(KeyInv + ch * T + s_pos)
        inv_ki = 1.0 / tl.maximum(ki, 1.0e-12)
        k0_e = (kc0 * cs - kc1 * sn) * inv_ki[:, None]
        k1_e = (kc1 * cs + kc0 * sn) * inv_ki[:, None]
        ke_sq = tl.sum(k0_e * k0_e + k1_e * k1_e, 1)
        inv_kc_e = tl.rsqrt(ke_sq * (1.0 / 64.0) + eps)
        uwk_base = (ps[:, None] * 8 + h) * 64
        uwk0_bf = tl.load(UwkBf16 + uwk_base + d32[None, :])
        uwk1_bf = tl.load(UwkBf16 + uwk_base + 32 + d32[None, :])
        uwk0 = uwk0_bf.to(tl.float32)
        uwk1 = uwk1_bf.to(tl.float32)
        uwk_sq = tl.sum(uwk0 * uwk0 + uwk1 * uwk1, 1)
        ke_uwk = tl.dot(k0_e.to(tl.bfloat16), tl.trans(uwk0_bf)) + tl.dot(k1_e.to(tl.bfloat16), tl.trans(uwk1_bf))
        kp_sq = (
            (scale_c * scale_c) * ke_sq[:, None]
            + 2.0 * (scale_c * scale_u) * ke_uwk
            + (scale_u * scale_u) * uwk_sq[None, :]
        )
        inv_kp = tl.rsqrt(tl.maximum(kp_sq * (1.0 / 64.0), 0.0) + eps)
        ac = (inv_kp / inv_kc_e[:, None]) * scale_c - 1.0
        au = (inv_kp * scale_u) * SCALE_LOG2E
        off = (ch * T + s_pos[:, None]) * P + ps[None, :]
        tl.store(AlphaC + off, ac.to(tl.bfloat16))
        tl.store(AlphaU + off, au.to(tl.bfloat16))




@triton.jit
def _compact_1p_bits_kernel(
    HeadBits,
    ActSlots,
    ActCount,
    HeadMask0,
    chunk_s0,
    S_CHUNK: tl.constexpr,
    W_LOCAL: tl.constexpr,
    BS: tl.constexpr = 32,
):
    s = tl.program_id(0) * BS + tl.arange(0, BS)
    ci = tl.program_id(1)
    out_idx = ci * S_CHUNK + s
    s_pos = chunk_s0 + s
    s_rem = s_pos & (W_LOCAL - 1)
    N_WORDS: tl.constexpr = W_LOCAL // 32
    u0 = tl.zeros((BS,), dtype=tl.int32)
    u1 = tl.zeros((BS,), dtype=tl.int32)
    if W_LOCAL >= 128:
        u2 = tl.zeros((BS,), dtype=tl.int32)
        u3 = tl.zeros((BS,), dtype=tl.int32)
    if W_LOCAL == 256:
        u4 = tl.zeros((BS,), dtype=tl.int32)
        u5 = tl.zeros((BS,), dtype=tl.int32)
        u6 = tl.zeros((BS,), dtype=tl.int32)
        u7 = tl.zeros((BS,), dtype=tl.int32)
    for h in tl.static_range(8):
        hb = ((ci * 8 + h) * N_WORDS) * S_CHUNK + s
        u0 = u0 | tl.load(HeadBits + hb)
        u1 = u1 | tl.load(HeadBits + hb + S_CHUNK)
        if W_LOCAL >= 128:
            u2 = u2 | tl.load(HeadBits + hb + 2 * S_CHUNK)
            u3 = u3 | tl.load(HeadBits + hb + 3 * S_CHUNK)
        if W_LOCAL == 256:
            u4 = u4 | tl.load(HeadBits + hb + 4 * S_CHUNK)
            u5 = u5 | tl.load(HeadBits + hb + 5 * S_CHUNK)
            u6 = u6 | tl.load(HeadBits + hb + 6 * S_CHUNK)
            u7 = u7 | tl.load(HeadBits + hb + 7 * S_CHUNK)
    lags = tl.arange(0, W_LOCAL)[None, :]
    slots_ord = (s_rem[:, None] + lags) & (W_LOCAL - 1)
    wi = slots_ord >> 5
    bi = slots_ord & 31
    if W_LOCAL == 64:
        u_sel = tl.where(wi == 0, u0[:, None], u1[:, None])
    elif W_LOCAL == 256:
        u_lo = tl.where(wi == 0, u0[:, None], tl.where(wi == 1, u1[:, None], tl.where(wi == 2, u2[:, None], u3[:, None])))
        u_hi = tl.where(wi == 4, u4[:, None], tl.where(wi == 5, u5[:, None], tl.where(wi == 6, u6[:, None], u7[:, None])))
        u_sel = tl.where(wi < 4, u_lo, u_hi)
    else:
        u_sel = tl.where(wi == 0, u0[:, None], tl.where(wi == 1, u1[:, None], tl.where(wi == 2, u2[:, None], u3[:, None])))
    act = ((u_sel >> bi) & 1) != 0
    act_i32 = act.to(tl.int32)
    n_act = tl.sum(act_i32, axis=1)
    pos = tl.cumsum(act_i32, axis=1) - 1
    keep = act & (pos < 64)
    pos_safe = tl.minimum(tl.maximum(pos, 0), 63)
    tl.store(ActSlots + out_idx[:, None] * 64 + pos_safe, slots_ord.to(tl.int16), mask=keep)
    tl.store(ActCount + out_idx, tl.minimum(n_act, 64).to(tl.int16))
    hm = tl.zeros((BS,), dtype=tl.int32)
    if W_LOCAL == 64:
        for h in tl.static_range(8):
            hb = ((ci * 8 + h) * N_WORDS) * S_CHUNK + s
            m_h = (tl.load(HeadBits + hb) | tl.load(HeadBits + hb + S_CHUNK)) != 0
            hm = hm | tl.where(m_h, 1 << h, 0)
    else:
        bit32 = tl.full((1, 1), 1, dtype=tl.int32) << bi
        z32 = tl.full((1, 1), 0, dtype=tl.int32)
        k0 = tl.sum(tl.where(keep & (wi == 0), bit32, z32), axis=1)
        k1 = tl.sum(tl.where(keep & (wi == 1), bit32, z32), axis=1)
        k2 = tl.sum(tl.where(keep & (wi == 2), bit32, z32), axis=1)
        k3 = tl.sum(tl.where(keep & (wi == 3), bit32, z32), axis=1)
        if W_LOCAL == 256:
            k4 = tl.sum(tl.where(keep & (wi == 4), bit32, z32), axis=1)
            k5 = tl.sum(tl.where(keep & (wi == 5), bit32, z32), axis=1)
            k6 = tl.sum(tl.where(keep & (wi == 6), bit32, z32), axis=1)
            k7 = tl.sum(tl.where(keep & (wi == 7), bit32, z32), axis=1)
        for h in tl.static_range(8):
            hb = ((ci * 8 + h) * N_WORDS) * S_CHUNK + s
            bits = (
                (tl.load(HeadBits + hb) & k0)
                | (tl.load(HeadBits + hb + S_CHUNK) & k1)
                | (tl.load(HeadBits + hb + 2 * S_CHUNK) & k2)
                | (tl.load(HeadBits + hb + 3 * S_CHUNK) & k3)
            )
            if W_LOCAL == 256:
                bits = (
                    bits
                    | (tl.load(HeadBits + hb + 4 * S_CHUNK) & k4)
                    | (tl.load(HeadBits + hb + 5 * S_CHUNK) & k5)
                    | (tl.load(HeadBits + hb + 6 * S_CHUNK) & k6)
                    | (tl.load(HeadBits + hb + 7 * S_CHUNK) & k7)
                )
            hm = hm | tl.where(bits != 0, 1 << h, 0)
    tl.store(HeadMask0 + out_idx, hm.to(tl.int16))






@triton.jit
def _recon_bf16_f32_kernel(Res, Frame, Out, N: tl.constexpr, P: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    m = pid_m * BM + tl.arange(0, BM)
    n = pid_n * BN + tl.arange(0, BN)
    p = tl.arange(0, P)
    r = tl.load(Res + m[:, None].to(tl.int64) * P + p[None, :])
    f = tl.load(Frame + p[:, None].to(tl.int64) * 512 + n[None, :])
    tl.store(Out + m[:, None].to(tl.int64) * 512 + n[None, :], tl.dot(r, f))





def prep_shared_z_proj_v3(
    mu_bf: torch.Tensor,
    wo_cat: torch.Tensor,
):
    """Post-readout v3.1 z-proj: RoNuPack is fused into _finish_gluon_fused, z0/z1 hoisted into hidden prep_kv_early,
    and z3 is algebraically eliminated. One (N, 512)@(512, 512) BF16 GEMM!"""
    return torch.mm(mu_bf.view(-1, 512), wo_cat)


@triton.jit
def _prep_qv_v3_kernel(
    Y,
    V,
    Z0,
    Z1,
    Z2,
    WoColSq,
    YZ,
    Y2w,
    V2w,
    YW,
    T: tl.constexpr,
):
    """v3 contiguous stride-512 3-vector (z0, z1, z2) prep_qv (eliminates z3 & 2x denser L2 layout)."""
    ch = tl.program_id(0)
    tile = tl.program_id(1)
    ctx = ch // 8
    h = ch % 8
    pos = tile * 32 + tl.arange(0, 32)
    glob = ctx * T + pos
    d64 = tl.arange(0, 64)
    wc = tl.load(WoColSq + h * 64 + d64)
    y_h = tl.load(Y + (glob[:, None] * 8 + h) * 64 + d64[None, :]).to(tl.float32)
    v_h = tl.load(V + (ch * T + pos[:, None]) * 64 + d64[None, :]).to(tl.float32)
    tl.store(Y2w + ch * T + pos, tl.sum(y_h * y_h * wc[None, :], 1))
    tl.store(V2w + ch * T + pos, tl.sum(v_h * v_h * wc[None, :], 1))
    tl.store(YW + (ch * T + pos[:, None]) * 64 + d64[None, :], (y_h * wc[None, :]).to(tl.bfloat16))
    z_off = glob[:, None] * 512 + h * 64 + d64[None, :]
    z0 = tl.load(Z0 + z_off).to(tl.float32)
    z1 = tl.load(Z1 + z_off).to(tl.float32)
    z2 = tl.load(Z2 + z_off).to(tl.float32)
    tl.store(YZ + (ch * 3 + 0) * T + pos, tl.sum(y_h * z0, 1))
    tl.store(YZ + (ch * 3 + 1) * T + pos, tl.sum(y_h * z1, 1))
    tl.store(YZ + (ch * 3 + 2) * T + pos, tl.sum(y_h * z2, 1))


@triton.jit
def _pair_proj_ring_v3_kernel(
    Q,
    K,
    V,
    Lse,
    Z0,
    Z1,
    Z2,
    YW,
    YZ,
    Y2w,
    V2w,
    PairBuf,
    HeadBits,
    ctx0,
    chunk_s0,
    T: tl.constexpr,
    W_LOCAL: tl.constexpr,
    S_CHUNK: tl.constexpr,
    BT: tl.constexpr,
    BQ: tl.constexpr,
    TAU: tl.constexpr,
    NUM_STAGES: tl.constexpr = 3,
):
    """v3 ring projection: contiguous stride-512 Z0/Z1/Z2, 4 tl.dots (no z3!), 5-channel PairBuf (-16.7% HBM),
    and scalar nested-if int32 bitmask accumulation."""
    tile_s = tl.program_id(0)
    h = tl.program_id(1)
    ci = tl.program_id(2)
    ctx = ctx0 + ci
    ch = ctx * 8 + h
    s_local = tile_s * BT + tl.arange(0, BT)
    s_pos = chunk_s0 + s_local
    d64 = tl.arange(0, 64)
    q_offs = tl.arange(0, BQ)
    if BQ == 32:
        w_bit32 = tl.full((BQ,), 1, dtype=tl.int32) << q_offs
        z_bt = tl.zeros((BT,), dtype=tl.int32)
    else:
        w_bit32 = tl.full((BQ,), 1, dtype=tl.int32) << (q_offs & 31)
    z32 = tl.full((1, 1), 0, dtype=tl.int32)
    LOG2E: tl.constexpr = 1.4426950408889634
    h_base = (ci * 8 + h) * (S_CHUNK * 5 * W_LOCAL)
    k_h = tl.load(K + (ch * T + s_pos[:, None]) * 64 + d64[None, :])
    v_h = tl.load(V + (ch * T + s_pos[:, None]) * 64 + d64[None, :])
    v2w_s = tl.load(V2w + ch * T + s_pos)
    N_WORDS: tl.constexpr = W_LOCAL // 32
    b0 = tl.zeros((BT,), dtype=tl.int32)
    b1 = tl.zeros((BT,), dtype=tl.int32)
    if W_LOCAL >= 128:
        b2 = tl.zeros((BT,), dtype=tl.int32)
        b3 = tl.zeros((BT,), dtype=tl.int32)
    s0 = chunk_s0 + tile_s * BT
    q_start_tile = s0 // BQ
    q_end_tile = tl.minimum((s0 + BT + W_LOCAL - 2) // BQ + 1, T // BQ)
    for qt in tl.range(q_start_tile, q_end_tile, num_stages=NUM_STAGES):
        q0 = qt * BQ
        q_pos = q0 + q_offs
        q_glob = ctx * T + q_pos
        slots = (q0 & (W_LOCAL - 1)) + q_offs
        pair_off = h_base + (s_local[:, None] * 5) * W_LOCAL + slots[None, :]
        all_valid = (q0 >= s0 + BT - 1) & (q0 + BQ - 1 < s0 + W_LOCAL)
        q_h = tl.load(Q + (ch * T + q_pos[:, None]) * 64 + d64[None, :])
        lse_q = tl.load(Lse + ch * T + q_pos)
        a_f = tl.exp2(tl.minimum(tl.dot(k_h, tl.trans(q_h)) * 0.125 - lse_q[None, :], 0.0) * LOG2E)
        a_h = a_f.to(tl.bfloat16)
        z_off = q_glob[:, None] * 512 + h * 64 + d64[None, :]
        z0 = tl.load(Z0 + z_off)
        yz0 = tl.load(YZ + (ch * 3 + 0) * T + q_pos)
        l0 = (tl.dot(v_h, tl.trans(z0)) - yz0[None, :]).to(tl.bfloat16)
        z1 = tl.load(Z1 + z_off)
        yz1 = tl.load(YZ + (ch * 3 + 1) * T + q_pos)
        l1 = (tl.dot(v_h, tl.trans(z1)) - yz1[None, :]).to(tl.bfloat16)
        z2 = tl.load(Z2 + z_off)
        yz2 = tl.load(YZ + (ch * 3 + 2) * T + q_pos)
        l2 = (tl.dot(v_h, tl.trans(z2)) - yz2[None, :]).to(tl.bfloat16)
        yw_h = tl.load(YW + (ch * T + q_pos[:, None]) * 64 + d64[None, :])
        y2w_q = tl.load(Y2w + ch * T + q_pos)
        vsq = tl.maximum(v2w_s[:, None] + y2w_q[None, :] - 2.0 * tl.dot(v_h, tl.trans(yw_h)), 0.0).to(tl.bfloat16)
        if all_valid:
            act = a_f >= TAU
            tl.store(PairBuf + pair_off, a_h)
            tl.store(PairBuf + pair_off + W_LOCAL, l0)
            tl.store(PairBuf + pair_off + 2 * W_LOCAL, l1)
            tl.store(PairBuf + pair_off + 3 * W_LOCAL, l2)
            tl.store(PairBuf + pair_off + 4 * W_LOCAL, vsq)
        else:
            lag = q_pos[None, :] - s_pos[:, None]
            valid = (lag >= 0) & (lag < W_LOCAL)
            act = (a_f >= TAU) & valid
            tl.store(PairBuf + pair_off, a_h, mask=valid)
            tl.store(PairBuf + pair_off + W_LOCAL, l0, mask=valid)
            tl.store(PairBuf + pair_off + 2 * W_LOCAL, l1, mask=valid)
            tl.store(PairBuf + pair_off + 3 * W_LOCAL, l2, mask=valid)
            tl.store(PairBuf + pair_off + 4 * W_LOCAL, vsq, mask=valid)
        if BQ == 32:
            w_word = tl.sum(tl.where(act, w_bit32[None, :], z32), axis=1)
            q_mod = q0 & (W_LOCAL - 1)
            b0 = b0 | tl.where(q_mod == 0, w_word, z_bt)
            b1 = b1 | tl.where(q_mod == 32, w_word, z_bt)
            if W_LOCAL >= 128:
                b2 = b2 | tl.where(q_mod == 64, w_word, z_bt)
                b3 = b3 | tl.where(q_mod == 96, w_word, z_bt)
        else:
            w_lo = tl.sum(tl.where(act & (q_offs[None, :] < 32), w_bit32[None, :], z32), axis=1)
            w_hi = tl.sum(tl.where(act & (q_offs[None, :] >= 32), w_bit32[None, :], z32), axis=1)
            if W_LOCAL == 64:
                b0 = b0 | w_lo
                b1 = b1 | w_hi
            else:
                z_bt = tl.zeros((BT,), dtype=tl.int32)
                q_mod = q0 & (W_LOCAL - 1)
                b0 = b0 | tl.where(q_mod == 0, w_lo, z_bt)
                b1 = b1 | tl.where(q_mod == 0, w_hi, z_bt)
                b2 = b2 | tl.where(q_mod == 64, w_lo, z_bt)
                b3 = b3 | tl.where(q_mod == 64, w_hi, z_bt)
    hb_base = ((ci * 8 + h) * N_WORDS) * S_CHUNK + s_local
    tl.store(HeadBits + hb_base, b0)
    tl.store(HeadBits + hb_base + S_CHUNK, b1)
    if W_LOCAL >= 128:
        tl.store(HeadBits + hb_base + 2 * S_CHUNK, b2)
        tl.store(HeadBits + hb_base + 3 * S_CHUNK, b3)


@gluon.jit
def _pair_eval_gluon_bf16_v3_kernel(
    Q,
    Lse,
    RotU,
    AlphaC,
    AlphaU,
    Step,
    PairBuf,
    ActSlots,
    ActCount,
    HeadMask0,
    STail,
    RoNuPack,
    ResOut,
    ctx0,
    chunk_s0,
    T: gl.constexpr,
    W_LOCAL: gl.constexpr,
    S_CHUNK: gl.constexpr,
    OUT_SCALE,
    P: gl.constexpr = 32,
    SWAP_GRID: gl.constexpr = True,
):
    """v3 Zero-lin3 BF16 WGMMA eval: drops the [64, 32] FP32 lin3 accumulator (-16 live regs/thread across n_h loop!)
    and reads 5-channel PairBuf (-16.7% HBM). Reconstructs exact nudot = c_w * tdot + c_x * dots after the head loop."""
    if SWAP_GRID:
        ci = gl.program_id(0)
        s_in_chunk = gl.program_id(1)
    else:
        s_in_chunk = gl.program_id(0)
        ci = gl.program_id(1)
    ctx = ctx0 + ci
    s_pos = chunk_s0 + s_in_chunk
    s_glob = ctx * T + s_pos
    bl_16: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [4, 1], [1, 0])
    mma_p: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, P, 16])
    q_sm_lay: gl.constexpr = gl.NVMMASharedLayout.get_default_for([64, 64], gl.bfloat16)
    u_sm_lay: gl.constexpr = gl.NVMMASharedLayout.get_default_for([P, 64], gl.bfloat16)
    u_sm = gl.allocate_shared_memory(gl.bfloat16, [2, P, 64], u_sm_lay)
    q_sm = gl.allocate_shared_memory(gl.bfloat16, [2, 64, 64], q_sm_lay)
    rl: gl.constexpr = gl.SliceLayout(1, mma_p)
    cl: gl.constexpr = gl.SliceLayout(0, mma_p)
    ps_out = gl.arange(0, P, cl)
    res_acc = gl.full([P], 0.0, gl.float32, cl)
    step = gl.load(Step + s_glob)
    key_idx = ci * S_CHUNK + s_in_chunk
    n_act = gl.load(ActCount + key_idx).to(gl.int32)
    hm = gl.load(HeadMask0 + key_idx).to(gl.int32)
    if (n_act > 0) & (hm != 0):
        s_base = (s_pos // W_LOCAL) * W_LOCAL
        s_rem = s_pos & (W_LOCAL - 1)
        q_r_16 = gl.arange(0, 64, gl.SliceLayout(1, bl_16))
        d64_16 = gl.arange(0, 64, gl.SliceLayout(0, bl_16))
        p_u = gl.arange(0, P, gl.SliceLayout(1, bl_16))
        base_act = key_idx * 64
        v_16 = q_r_16 < n_act
        slots_16 = gl.load(ActSlots + base_act + q_r_16, mask=v_16, other=0).to(gl.int32)
        q_pos_16 = s_base + slots_16 + gl.where(slots_16 < s_rem, W_LOCAL, 0)
        q_safe_16 = gl.minimum(q_pos_16, T - 1)
        m1 = (hm & 0x55) + ((hm >> 1) & 0x55)
        m2 = (m1 & 0x33) + ((m1 >> 2) & 0x33)
        n_h = (m2 & 0x0F) + (m2 >> 4)
        lsb0 = hm & (0 - hm)
        h_cur = (
            gl.where((lsb0 & 0xAA) != 0, 1, 0) | gl.where((lsb0 & 0xCC) != 0, 2, 0) | gl.where((lsb0 & 0xF0) != 0, 4, 0)
        )
        rem = hm & (hm - 1)
        cp.async_copy_global_to_shared(
            q_sm.index(0), Q + (((ctx * 8 + h_cur) * T + q_safe_16[:, None]) * 64 + d64_16[None, :]).to(gl.int64)
        )
        cp.async_copy_global_to_shared(
            u_sm.index(0), RotU + (((s_pos * 8 + h_cur) * P + p_u[:, None]) * 64 + d64_16[None, :]).to(gl.int64)
        )
        cp.commit_group()
        stail = gl.load(STail)
        stail2 = stail * stail
        CLAMP_L2E: gl.constexpr = 28.853900817779268
        LOG2E: gl.constexpr = 1.4426950408889634
        eps: gl.constexpr = 1.1920928955078125e-7
        q_r_m = gl.arange(0, 64, rl)
        z_p = gl.zeros([64, P], gl.float32, mma_p)
        v_m = q_r_m < n_act
        slots = gl.load(ActSlots + base_act + q_r_m, mask=v_m, other=0).to(gl.int32)
        q_pos = s_base + slots + gl.where(slots < s_rem, W_LOCAL, 0)
        q_in = v_m & (q_pos < T)
        q_safe = gl.minimum(q_pos, T - 1)
        q_glob = ctx * T + q_safe
        lin0 = gl.zeros([64, P], gl.float32, mma_p)
        lin1 = gl.zeros([64, P], gl.float32, mma_p)
        lin2 = gl.zeros([64, P], gl.float32, mma_p)
        dsq = gl.zeros([64, P], gl.float32, mma_p)
        for it in range(n_h):
            cur = it & 1
            nxt = cur ^ 1
            if it + 1 < n_h:
                lsb_n = rem & (0 - rem)
                h_nxt = (
                    gl.where((lsb_n & 0xAA) != 0, 1, 0)
                    | gl.where((lsb_n & 0xCC) != 0, 2, 0)
                    | gl.where((lsb_n & 0xF0) != 0, 4, 0)
                )
                rem = rem & (rem - 1)
                cp.async_copy_global_to_shared(
                    q_sm.index(nxt),
                    Q + (((ctx * 8 + h_nxt) * T + q_safe_16[:, None]) * 64 + d64_16[None, :]).to(gl.int64),
                )
                cp.async_copy_global_to_shared(
                    u_sm.index(nxt),
                    RotU + (((s_pos * 8 + h_nxt) * P + p_u[:, None]) * 64 + d64_16[None, :]).to(gl.int64),
                )
                cp.commit_group()
                cp.wait_group(1)
            else:
                h_nxt = h_cur
                cp.wait_group(0)
            fence_async_shared()
            gl.thread_barrier()
            dz_u = warpgroup_mma(q_sm.index(cur), u_sm.index(cur).permute((1, 0)), z_p, use_acc=False, is_async=True)
            a_off = ((ctx * 8 + h_cur) * T + s_pos) * P + ps_out
            ac_h = gl.load(AlphaC + a_off).to(gl.float32)
            au_h = gl.load(AlphaU + a_off).to(gl.float32)
            lse_q = gl.load(Lse + (ctx * 8 + h_cur) * T + q_safe, mask=q_in, other=0.0)
            p_base = (((ci * 8 + h_cur) * S_CHUNK + s_in_chunk) * 5) * W_LOCAL + slots
            a_h = gl.load(PairBuf + p_base, mask=q_in, other=0.0).to(gl.float32)
            l0_h = gl.load(PairBuf + p_base + W_LOCAL, mask=q_in, other=0.0).to(gl.float32)
            l1_h = gl.load(PairBuf + p_base + 2 * W_LOCAL, mask=q_in, other=0.0).to(gl.float32)
            l2_h = gl.load(PairBuf + p_base + 3 * W_LOCAL, mask=q_in, other=0.0).to(gl.float32)
            vsq_h = gl.load(PairBuf + p_base + 4 * W_LOCAL, mask=q_in, other=0.0).to(gl.float32)
            qk_l2e = gl.where(a_h > 0.0, lse_q * LOG2E + _gl_log2(gl.maximum(a_h, 1.0e-30)), 0.0)
            dz_u = warpgroup_mma_wait(0, deps=[dz_u])
            dz = gl.minimum(gl.maximum(qk_l2e[:, None] * ac_h[None, :] + dz_u * au_h[None, :], -CLAMP_L2E), CLAMP_L2E)
            ae = a_h[:, None] * (gl.exp2(dz) - 1.0)
            w_h = ae * _gl_rcp(gl.maximum(1.0 + ae, 1.0e-6))
            lin0 += w_h * l0_h[:, None]
            lin1 += w_h * l1_h[:, None]
            lin2 += w_h * l2_h[:, None]
            dsq += (w_h * w_h) * vsq_h[:, None]
            h_cur = h_nxt
            gl.thread_barrier()
        dots = lin0 * stail
        tdot = lin1 * stail
        mudot = lin2 * stail
        dsq = dsq * stail2
        ro_o = q_glob * 10
        sq_v = gl.load(RoNuPack + ro_o + 0)[:, None]
        raw = gl.load(RoNuPack + ro_o + 1)[:, None]
        clean = gl.load(RoNuPack + ro_o + 2)[:, None]
        inv0_r = gl.load(RoNuPack + ro_o + 3)[:, None]
        cap_c = gl.load(RoNuPack + ro_o + 4)[:, None]
        b1 = gl.load(RoNuPack + ro_o + 5)[:, None]
        b2 = gl.load(RoNuPack + ro_o + 6)[:, None]
        md = gl.load(RoNuPack + ro_o + 7)[:, None]
        c_w = gl.load(RoNuPack + ro_o + 8)[:, None]
        c_x = gl.load(RoNuPack + ro_o + 9)[:, None]
        nudot = c_w * tdot + c_x * dots
        inv = gl.rsqrt(gl.maximum((sq_v + 2.0 * dots + dsq) * (1.0 / 512.0), 0.0) + eps)
        a_r = inv - inv0_r
        lin = a_r * b1 + inv * mudot
        change = lin + (a_r * a_r) * b2 + 2.0 * a_r * inv * nudot + (inv * inv) * (dsq * md) - 0.5 * (lin * lin)
        moved = clean + (a_r * raw + inv * tdot)
        cap_m = 15.0 * _gl_tanh(moved * (1.0 / 15.0))
        valid_q = (sq_v >= 0.0) & q_in[:, None]
        lc_q = gl.where(valid_q, change - (cap_m - cap_c), 0.0)
        res_acc = gl.sum(lc_q, 0)
    res_s = (OUT_SCALE * res_acc) / step
    gl.store(ResOut + s_glob * P + ps_out, res_s.to(gl.bfloat16))





@triton.jit
def _prep_token_scales_k(
    Blk, FrameBf16, ScaleC, ScaleU, StepOut,
    T: tl.constexpr, P: tl.constexpr, BT: tl.constexpr,
    SIGMA: tl.constexpr, FLOOR: tl.constexpr,
):
    ctx = tl.program_id(0)
    tile = tl.program_id(1)
    s_pos = tile * BT + tl.arange(0, BT)
    s_glob = ctx * T + s_pos
    ps = tl.arange(0, P)
    d64 = tl.arange(0, 64)
    eps: tl.constexpr = 1.1920928955078125e-7
    xsq = tl.zeros((BT,), dtype=tl.float32)
    usq = tl.zeros((P,), dtype=tl.float32)
    xu = tl.zeros((BT, P), dtype=tl.float32)
    for c0 in tl.static_range(0, 512, 64):
        x_c = tl.load(Blk + s_glob[:, None] * 512 + (c0 + d64)[None, :]).to(tl.float32)
        xsq += tl.sum(x_c * x_c, 1)
        f_c = tl.load(FrameBf16 + ps[:, None] * 512 + (c0 + d64)[None, :])
        f_f = f_c.to(tl.float32)
        usq += tl.sum(f_f * f_f, 1)
        xu += tl.dot(x_c.to(tl.bfloat16), tl.trans(f_c))
    inv0 = tl.rsqrt(xsq * (1.0 / 512.0) + eps)
    sgn = 1.0 - 2.0 * ((s_glob ^ (s_glob >> 1)) & 1).to(tl.float32)
    step = tl.maximum(tl.sqrt(xsq) * SIGMA, FLOOR) * sgn
    tl.store(StepOut + s_glob, step)
    x_p_sq = xsq[:, None] + 2.0 * step[:, None] * xu + (step * step)[:, None] * usq[None, :]
    inv_p = tl.rsqrt(tl.maximum(x_p_sq * (1.0 / 512.0), 0.0) + eps)
    sc = inv_p / inv0[:, None]
    su = inv_p * step[:, None]
    off = s_glob[:, None] * P + ps[None, :]
    tl.store(ScaleC + off, sc)
    tl.store(ScaleU + off, su)


@triton.jit
def _prep_key_moves_8x_k(
    K, KeyInv, Cos, Sin, UwkBf16, ScaleC, ScaleU, AlphaC, AlphaU,
    T: tl.constexpr, P: tl.constexpr, BT: tl.constexpr,
):
    tile = tl.program_id(0)
    h = tl.program_id(1)
    ctx = tl.program_id(2)
    ch = ctx * 8 + h
    s_pos = tile * BT + tl.arange(0, BT)
    s_glob = ctx * T + s_pos
    ps = tl.arange(0, P)
    d32 = tl.arange(0, 32)
    eps: tl.constexpr = 1.1920928955078125e-7
    SCALE_LOG2E: tl.constexpr = 0.18033688011112042
    uwk_base = (ps[:, None] * 8 + h) * 64
    uwk0_bf = tl.load(UwkBf16 + uwk_base + d32[None, :])
    uwk1_bf = tl.load(UwkBf16 + uwk_base + 32 + d32[None, :])
    uwk0 = uwk0_bf.to(tl.float32)
    uwk1 = uwk1_bf.to(tl.float32)
    uwk_sq = tl.sum(uwk0 * uwk0 + uwk1 * uwk1, 1)
    k_base = (ch * T + s_pos[:, None]) * 64
    kc0 = tl.load(K + k_base + d32[None, :]).to(tl.float32)
    kc1 = tl.load(K + k_base + 32 + d32[None, :]).to(tl.float32)
    ki = tl.load(KeyInv + ch * T + s_pos)
    inv_ki = 1.0 / tl.maximum(ki, 1.0e-12)
    cs = tl.load(Cos + s_pos[:, None] * 32 + d32[None, :])
    sn = tl.load(Sin + s_pos[:, None] * 32 + d32[None, :])
    k0_e = (kc0 * cs - kc1 * sn) * inv_ki[:, None]
    k1_e = (kc1 * cs + kc0 * sn) * inv_ki[:, None]
    ke_sq = tl.sum(k0_e * k0_e + k1_e * k1_e, 1)
    inv_kc_e = tl.rsqrt(ke_sq * (1.0 / 64.0) + eps)
    sc_off = s_glob[:, None] * P + ps[None, :]
    scale_c = tl.load(ScaleC + sc_off)
    scale_u = tl.load(ScaleU + sc_off)
    ke_uwk = tl.dot(k0_e.to(tl.bfloat16), tl.trans(uwk0_bf)) + tl.dot(k1_e.to(tl.bfloat16), tl.trans(uwk1_bf))
    kp_sq = (scale_c * scale_c) * ke_sq[:, None] + 2.0 * (scale_c * scale_u) * ke_uwk + (scale_u * scale_u) * uwk_sq[None, :]
    inv_kp = tl.rsqrt(tl.maximum(kp_sq * (1.0 / 64.0), 0.0) + eps)
    ac = (inv_kp / inv_kc_e[:, None]) * scale_c - 1.0
    au = (inv_kp * scale_u) * SCALE_LOG2E
    off = (ch * T + s_pos[:, None]) * P + ps[None, :]
    tl.store(AlphaC + off, ac.to(tl.bfloat16))
    tl.store(AlphaU + off, au.to(tl.bfloat16))


def prep_kv_early(
    blk_j: torch.Tensor,
    k_j: torch.Tensor,
    key_inv_j: torch.Tensor,
    w_k: torch.Tensor,
    frame_bf16: torch.Tensor,
    wo: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    chain_sigma: float,
    xL: torch.Tensor = None,
    lm_head_bf16: torch.Tensor = None,
    labels: torch.Tensor = None,
):
    dev = wo.device
    wo_sq = torch.empty((512,), device=dev, dtype=torch.float32)
    _wo1_col_sq_kernel[(8,)](wo, wo_sq, num_warps=4, enable_fp_fusion=True)
    floor = chain_sigma * 1.0e-6 * math.sqrt(512.0)
    b, h, t, hd = k_j.shape
    n_tok = b * t
    p = frame_bf16.shape[0]
    u_wk_bf16 = torch.mm(frame_bf16, w_k.T)
    rot_u = torch.empty((t, 8, p, 64), device=dev, dtype=torch.bfloat16)
    _prep_rot_u_kernel[(t // 8, 8)](u_wk_bf16, cos, sin, rot_u, t, p, 8, num_warps=4, enable_fp_fusion=True)
    alpha_c = torch.empty((b * 8, t, p), device=dev, dtype=torch.bfloat16)
    alpha_u = torch.empty((b * 8, t, p), device=dev, dtype=torch.bfloat16)
    step_out = torch.empty((n_tok,), device=dev, dtype=torch.float32)
    if t >= 2048:
        _prep_key_moves_fused_bh_kernel[(b, t // 32)](
            blk_j.view(n_tok, 512), frame_bf16, k_j, key_inv_j, cos, sin, u_wk_bf16,
            alpha_c, alpha_u, step_out, t, p, 32, chain_sigma, floor,
            num_warps=4, enable_fp_fusion=True,
        )
    else:
        sc_buf = torch.empty((n_tok, p), device=dev, dtype=torch.float32)
        su_buf = torch.empty((n_tok, p), device=dev, dtype=torch.float32)
        _prep_token_scales_k[(b, t // 32)](
            blk_j.view(n_tok, 512), frame_bf16, sc_buf, su_buf, step_out,
            t, p, 32, chain_sigma, floor, num_warps=4, enable_fp_fusion=True,
        )
        _prep_key_moves_8x_k[(t // 32, 8, b)](
            k_j, key_inv_j, cos, sin, u_wk_bf16, sc_buf, su_buf, alpha_c, alpha_u,
            t, p, 32, num_warps=4, enable_fp_fusion=True,
        )
    if xL is not None and lm_head_bf16 is not None and labels is not None:
        x_in = xL.reshape(n_tok, 512)
        if x_in.dtype != torch.bfloat16:
            x_in = x_in.to(torch.bfloat16)
        z0 = torch.mm(x_in, wo)
        lm_wo = torch.mm(lm_head_bf16, wo)
        z1 = torch.index_select(lm_wo, 0, labels.clamp_min(0))
        kv_pack_a = (rot_u, z0, z1)
    else:
        kv_pack_a = rot_u
    kv_pack_b = (alpha_c, alpha_u)
    return wo, wo_sq, kv_pack_a, kv_pack_b, step_out, frame_bf16


def cross_key_query_stream_post_v3(
    q_j: torch.Tensor,
    k_j: torch.Tensor,
    v_j: torch.Tensor,
    lse_j: torch.Tensor,
    y_j: torch.Tensor,
    wo_col_sq: torch.Tensor,
    frame_bf16: torch.Tensor,
    kv_pack_a,
    kv_pack_b,
    step_out: torch.Tensor,
    lam_r: torch.Tensor,
    z2: torch.Tensor,
    ro_nu_pack: torch.Tensor,
    *,
    w_local: int = 128,
    out_scale: float = 1.0,
    s_tail: torch.Tensor = None,
    target_tok_override: int = 0,
    swap_grid: bool = True,
    cmp_bs: int = 16,
    proj_stages: int = 0,
    proj_warps: int = 4,
    eval_maxnreg: int = 128,
    out_dtype: torch.dtype = torch.float32,
):
    """fused exact post-readout Cross-KV replay:
    - Uses hoisted z0, z1 from hidden prep_kv_early + single z2 GEMM
    - 3-vector contiguous stride-512 prep_qv & proj (4 tl.dots, 5-ch PairBuf)
    - Pure int32 BS=16 compact
    - Zero-lin3 (-16 regs/thread) 5-ch _pair_eval_gluon_bf16_v3_kernel w/ L2-broadcast RotU
    - Single-chunk target_tok=8192 (0 chunk-loop overhead)."""
    b, h, t, hd = q_j.shape
    n_tok = b * t
    p = frame_bf16.shape[0]
    dev = q_j.device
    rot_u, z0, z1 = kv_pack_a
    alpha_c, alpha_u = kv_pack_b
    target_tok = target_tok_override if target_tok_override > 0 else 8192
    s_chunk = min(target_tok, t)
    n_ctx_chunk = min(b, max(1, target_tok // s_chunk))

    yz = torch.empty((b, h, 3, t), device=dev, dtype=torch.float32)
    y2w = torch.empty((b, h, t), device=dev, dtype=torch.float32)
    v2w = torch.empty((b, h, t), device=dev, dtype=torch.float32)
    yw = torch.empty((b, h, t, 64), device=dev, dtype=torch.bfloat16)
    _prep_qv_v3_kernel[(b * 8, t // 32)](
        y_j.reshape(n_tok, 512),
        v_j,
        z0,
        z1,
        z2,
        wo_col_sq,
        yz,
        y2w,
        v2w,
        yw,
        t,
        num_warps=4,
        enable_fp_fusion=True,
    )

    pair_buf = torch.empty((n_ctx_chunk, 8, s_chunk, 5, w_local), device=dev, dtype=torch.bfloat16)
    head_bits = torch.empty((n_ctx_chunk, 8, w_local // 32, s_chunk), device=dev, dtype=torch.int32)
    act_slots = torch.empty((n_ctx_chunk, s_chunk, 64), device=dev, dtype=torch.int16)
    act_count = torch.empty((n_ctx_chunk, s_chunk), device=dev, dtype=torch.int16)
    hmask0 = torch.empty((n_ctx_chunk, s_chunk), device=dev, dtype=torch.int16)
    res_bf16 = torch.empty((n_tok, p), device=dev, dtype=torch.bfloat16)
    s_tail_t = (lam_r[6] * lam_r[7]) if s_tail is None else s_tail
    bt_proj = 64
    bq_proj = 32
    eff_proj_stages = proj_stages if proj_stages > 0 else (4 if t <= 1024 else 3)
    eval_grid = (n_ctx_chunk, s_chunk) if swap_grid else (s_chunk, n_ctx_chunk)

    for ctx0 in range(0, b, n_ctx_chunk):
        for cs0 in range(0, t, s_chunk):
            _pair_proj_ring_v3_kernel[(s_chunk // bt_proj, 8, n_ctx_chunk)](
                q_j,
                k_j,
                v_j,
                lse_j,
                z0,
                z1,
                z2,
                yw,
                yz,
                y2w,
                v2w,
                pair_buf,
                head_bits,
                ctx0,
                cs0,
                t,
                w_local,
                s_chunk,
                bt_proj,
                bq_proj,
                COMPACT_TAU,
                eff_proj_stages,
                num_warps=proj_warps,
                enable_fp_fusion=True,
            )
            _compact_1p_bits_kernel[(s_chunk // cmp_bs, n_ctx_chunk)](
                head_bits,
                act_slots,
                act_count,
                hmask0,
                cs0,
                s_chunk,
                w_local,
                cmp_bs,
                num_warps=4,
                enable_fp_fusion=True,
            )
            ev_kw = {'num_warps': 4}
            if eval_maxnreg and eval_maxnreg > 0:
                ev_kw['maxnreg'] = eval_maxnreg
            _pair_eval_gluon_bf16_v3_kernel[eval_grid](
                q_j,
                lse_j,
                rot_u,
                alpha_c,
                alpha_u,
                step_out,
                pair_buf,
                act_slots,
                act_count,
                hmask0,
                s_tail_t,
                ro_nu_pack,
                res_bf16,
                ctx0,
                cs0,
                t,
                w_local,
                s_chunk,
                out_scale,
                p,
                swap_grid,
                **ev_kw,
            )

    out = torch.empty((n_tok, 512), device=dev, dtype=out_dtype)
    _recon_bf16_f32_kernel[(n_tok // 64, 512 // 64)](
        res_bf16,
        frame_bf16,
        out,
        n_tok,
        p,
        64,
        64,
        num_warps=4,
        enable_fp_fusion=True,
    )
    return out




