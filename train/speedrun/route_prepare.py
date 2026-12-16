"""Sensitivity-weighted approximate top-K MLP route selector with asynchronous weight-norm gains.
- K=16 (Root 5 block 5): 2 finalists per 32 units (128 candidates -> top 16).
- K=64 (Roots 4/6 and Identity blocks 6-7): 2 finalists per 16 units (256 candidates -> top 64).
- Per-unit weight sensitivity gains g_i = in_norm_i * ||W_lm_centered @ w_proj[:, i]||_2 (using the Root-4 frame
  projection norm ||w_fc[4][i] @ F_4^T||_2 for block 4 and ||w_fc[i]||_2 for blocks 5-7), refreshed asynchronously on
  _refresh_stream alongside Root-4 frame refreshes."""

import torch
import triton
import triton.language as tl


@triton.jit
def _routes(
    Inputs,
    Indices,
    Clean,
    Gains,
    IN_ROWS: tl.constexpr,
    ROWS: tl.constexpr,
    K: tl.constexpr,
    RowIds,
    PartnerIds,
    T: tl.constexpr,
    USE_GAINS: tl.constexpr,
    ActStack=None,
    HAS_ACT: tl.constexpr = False,
):
    N: tl.constexpr = 2048
    GROUPS: tl.constexpr = 64 if K == 16 else 128
    WIDTH: tl.constexpr = N // GROUPS
    row = tl.program_id(0)
    layer = tl.program_id(1)
    src = row
    if PartnerIds is None and RowIds is not None:
        src = tl.load(RowIds + row).to(tl.int32)
    if PartnerIds is not None:
        if row < ROWS // 2:
            src = tl.load(RowIds + row).to(tl.int32)
        else:
            src = tl.load(PartnerIds + row - ROWS // 2).to(tl.int32) + T
    cols = tl.arange(0, GROUPS)[:, None] * WIDTH + tl.arange(0, WIDTH)[None, :]
    base = Inputs + (layer * IN_ROWS + src) * N
    if HAS_ACT:
        act_base = ActStack + (layer * IN_ROWS + src) * N
        a = tl.load(act_base + cols).to(tl.float32)
        score = tl.maximum(a, 0.0)
        if USE_GAINS:
            g = tl.load(Gains + layer * N + cols)
            score = tl.minimum(score * (g * g), 1.0e30)
    else:
        h = tl.load(base + cols).to(tl.float32)
        score = tl.maximum(h, 0.0)
        if USE_GAINS:
            g = tl.load(Gains + layer * N + cols)
            score = tl.minimum(score * g, 1.0e30)
    packed = (score.to(tl.int32, bitcast=True) & -2048) | (N - 1 - cols)
    first = tl.max(packed, 1)
    second = tl.max(tl.where(packed < first[:, None], packed, -1), 1)
    cand = tl.reshape(tl.join(first, second), (2 * GROUPS,))
    top = tl.topk(cand, K)
    index = N - 1 - (top & (N - 1)).to(tl.int32)
    out = (layer * ROWS + row) * K + tl.arange(0, K)
    tl.store(Indices + out, index)
    h_win = tl.load(base + index).to(tl.float32)
    if HAS_ACT:
        a_win = tl.load(act_base + index).to(tl.float32)
        h_win = tl.where(a_win > 0.0, tl.sqrt(a_win), h_win)
    tl.store(Clean + out, h_win)


def prepare_routes(
    inputs_stack: torch.Tensor, count: int, row_ids=None, partner_ids=None, row_length=0, gains: torch.Tensor = None,
    act_stack: torch.Tensor = None
):
    layers, in_rows, n = inputs_stack.shape
    rows = 2 * row_ids.numel() if partner_ids is not None else row_ids.numel() if row_ids is not None else in_rows
    assert n == 2048 and inputs_stack.is_contiguous()
    if gains is not None:
        assert gains.shape == (layers, 2048) and gains.is_contiguous()
    indices = torch.empty((layers, rows, count), device=inputs_stack.device, dtype=torch.int32)
    clean = torch.empty_like(indices, dtype=torch.float32)
    _routes[(rows, layers)](
        inputs_stack,
        indices,
        clean,
        gains if gains is not None else inputs_stack,
        in_rows,
        rows,
        count,
        row_ids,
        partner_ids,
        row_length,
        USE_GAINS=(gains is not None),
        ActStack=act_stack if act_stack is not None else inputs_stack,
        HAS_ACT=(act_stack is not None and inputs_stack.dtype == torch.float8_e4m3fn),
        num_warps=1,
        enable_fp_fusion=True,
    )
    return indices, clean




def _centered_lm_gram(lm_weight_vxd: torch.Tensor, eye512: torch.Tensor = None) -> torch.Tensor:
    """Trace-normalized centered classifier covariance (512, 512) fp32 from (vocab, 512) weights."""
    lm_bf = lm_weight_vxd if lm_weight_vxd.dtype == torch.bfloat16 else lm_weight_vxd.to(torch.bfloat16)
    g_raw = torch.mm(lm_bf.T, lm_bf, out_dtype=torch.float32)
    mu = lm_bf.mean(dim=0, dtype=torch.float32)
    g_lm = g_raw - float(lm_bf.shape[0]) * torch.outer(mu, mu)
    g_lm.diagonal().clamp_min_(0.0)
    tr = g_lm.diagonal().sum()
    if eye512 is None:
        eye512 = torch.eye(512, device=lm_bf.device, dtype=torch.float32)
    return torch.where(tr > 1.0e-10, g_lm * (512.0 / tr.clamp_min(1.0e-10)), eye512)


@triton.jit
def _vocab_participation_k(Projection, Factors, N: tl.constexpr, WIDTH: tl.constexpr,
                           BLOCK: tl.constexpr, TILE: tl.constexpr):
    """Exact vocabulary participation-ratio sqrt(3 * E[q^2]^2 / E[q^4]) over all V=4096 classes."""
    unit = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    offsets = tl.arange(0, TILE)
    acc2 = tl.zeros((TILE, BLOCK), dtype=tl.float32)
    acc4 = tl.zeros((TILE, BLOCK), dtype=tl.float32)
    for j in range(0, N, TILE):
        q = tl.load(Projection + (j + offsets)[:, None] * WIDTH + unit[None, :]).to(tl.float32)
        q2 = q * q
        acc2 += q2
        acc4 += q2 * q2
    m2 = tl.sum(acc2, 0) * (1.0 / N)
    m4 = tl.sum(acc4, 0) * (1.0 / N)
    # Effective vocabulary coverage fraction (scaled so Gaussian = 1.0): pr = 3 * m2^2 / m4
    # Since selection uses score = act * g^2, multiplying g by sqrt(pr) scales score linearly by N_eff / V.
    pr = (3.0 * m2 * m2) / tl.maximum(m4, 1.0e-30)
    tl.store(Factors + unit, tl.sqrt(tl.minimum(tl.maximum(pr, 1.0 / 64.0), 4.0)))


def _vocab_participation_sqrt(lm: torch.Tensor, writers: torch.Tensor) -> torch.Tensor:
    centered = (lm.float() - lm.float().mean(dim=0, keepdim=True)).to(torch.bfloat16)
    proj = torch.mm(centered, writers)
    n, width = proj.shape
    factors = torch.empty((3, 2048), device=lm.device, dtype=torch.float32)
    _vocab_participation_k[(width // 32,)](proj, factors, n, width, BLOCK=32, TILE=128, num_warps=4)
    return factors


class RouteSensitivityTracker:
    """Graph-bound double-buffered (4, 2048) per-unit sensitivity gains for Cut blocks 4..7."""

    def __init__(self, device: torch.device):
        self.device = device
        self.gains = torch.ones((4, 2048), device=device, dtype=torch.float32)
        self._next_gains = torch.ones((4, 2048), device=device, dtype=torch.float32)
        self.gains_sq = torch.ones((4, 2048), device=device, dtype=torch.float32)
        self.inv_gains_sq = torch.ones((4, 2048), device=device, dtype=torch.float32)
        self._eye512 = torch.eye(512, device=device, dtype=torch.float32)
        self._graphs = None
        self._bf16_ref = None

    @torch.no_grad()
    def compute_staged(self, bf16_weights: dict) -> None:
        g_lm = _centered_lm_gram(bf16_weights["lm_head"], eye512=self._eye512)
        g_lm_bf = g_lm.to(torch.bfloat16)
        cp_all = torch.cat([bf16_weights[f"transformer.h.{b}.mlp.c_proj"] for b in (5, 6, 7)], dim=1)
        lm_wn = (
            (torch.mm(g_lm_bf, cp_all, out_dtype=torch.float32) * cp_all.float())
            .sum(dim=0)
            .view(3, 2048)
            .clamp_min(1.0e-24)
            .sqrt()
        )
        fc57 = torch.stack([bf16_weights[f"transformer.h.{b}.mlp.c_fc"] for b in (5, 6, 7)], dim=0).float()
        in_all = fc57.square().sum(dim=2).clamp_min(1.0e-24).sqrt()
        link = torch.mm(bf16_weights['transformer.h.7.mlp.c_fc'],
                        bf16_weights['transformer.h.6.mlp.c_proj'], out_dtype=torch.float32)
        energy = link.square()
        into_seven = (energy * in_all[1].pow(4)[None, :]).sum(dim=1)
        via_seven = (energy * lm_wn[2].square()[:, None]).sum(dim=0)

        def combine(direct, bridge):
            power = direct.square()
            mix = power + bridge * (power.sum() / bridge.sum().clamp_min(1.0e-20))
            return mix.sqrt()

        g = in_all * lm_wn
        g[1] = in_all[1] * combine(lm_wn[1], via_seven)
        g[2] = lm_wn[2] * combine(in_all[2], into_seven)
        pr_sqrt = _vocab_participation_sqrt(bf16_weights["lm_head"], cp_all)
        g = g * pr_sqrt
        self._next_gains[1:].copy_(g / g.mean(dim=1, keepdim=True).clamp_min(1.0e-12))

    @torch.no_grad()
    def commit_staged(self) -> None:
        self.gains.copy_(self._next_gains)
        self.gains_sq.copy_(self._next_gains * self._next_gains)
        self.inv_gains_sq.copy_(self.gains_sq.clamp_min(1.0e-24).reciprocal())

    @torch.no_grad()
    def capture_graphs(self, bf16_weights: dict, stream: torch.cuda.Stream, pool=None):
        """Capture and pre-replay compute_staged CUDA graph on fixed bf16_weights."""
        self._bf16_ref = bf16_weights
        cur = torch.cuda.current_stream()
        stream.wait_stream(cur)
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.compute_staged(bf16_weights)
        cur.wait_stream(stream)
        torch.cuda.synchronize()
        try:
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g, pool=pool, stream=stream):
                self.compute_staged(bf16_weights)
            if pool is None:
                pool = g.pool()
            with torch.cuda.stream(stream):
                g.replay()
            self._graphs = g
        except RuntimeError:
            self._graphs = None
        with torch.cuda.stream(stream):
            self.gains.fill_(1.0)
            self._next_gains.fill_(1.0)
            self.gains_sq.fill_(1.0)
            self.inv_gains_sq.fill_(1.0)
        cur.wait_stream(stream)
        torch.cuda.synchronize()
        return pool

    @torch.no_grad()
    def run_staged(self) -> None:
        if self._graphs is not None:
            self._graphs.replay()
        else:
            self.compute_staged(self._bf16_ref)


@triton.jit
def _routes_fused_3L_k(
    Cand67, Hid67, Act67, InvG67, Idx67, Cln67,
    Cand5, Hid5, Act5, InvG5, Idx5, Cln5,
    ROWS: tl.constexpr,
    NC_A: tl.constexpr = 256,
    K_LATE: tl.constexpr = 32,
    NC_B: tl.constexpr = 128,
    K_R5: tl.constexpr = 16,
):
    """Exact 2-stage top-K exploiting strict pair order Cand[2g] > Cand[2g+1], fused across B6, B7 (K_LATE) & B5 (K_R5)."""
    N: tl.constexpr = 2048
    NG_A: tl.constexpr = NC_A // 2
    GW_A: tl.constexpr = N // NG_A
    NG_B: tl.constexpr = NC_B // 2
    GW_B: tl.constexpr = N // NG_B
    row = tl.program_id(0)
    layer = tl.program_id(1)
    if layer < 2:
        ki_a = tl.arange(0, K_LATE)
        g2_a = tl.arange(0, NG_A)[:, None] * 2 + tl.arange(0, 2)[None, :]
        cr_a = Cand67 + (layer * ROWS + row).to(tl.int64) * NC_A
        f_a, _s_a = tl.split(tl.load(cr_a + g2_a, eviction_policy='evict_first'))
        tf_a = tl.topk(f_a, K_LATE)
        gf_a = (N - 1 - (tf_a & (N - 1)).to(tl.int32)) // GW_A
        sec_a = tl.load(cr_a + gf_a * 2 + 1)
        top_a = tl.topk(tl.reshape(tl.join(tf_a, sec_a), (2 * K_LATE,)), K_LATE)
        idx_a = N - 1 - (top_a & (N - 1)).to(tl.int32)
        out_a = (layer * ROWS + row).to(tl.int64) * K_LATE + ki_a
        tl.store(Idx67 + out_a, idx_a)
        sh_a = (top_a & -2048).to(tl.float32, bitcast=True)
        ig_a = tl.load(InvG67 + layer * N + idx_a)
        hw_a = tl.sqrt(tl.maximum((sh_a * ig_a).to(tl.bfloat16).to(tl.float32), 0.0))
        if tl.min(top_a, 0) < 2048:
            iz_a = sh_a <= 0.0
            hn_a = tl.load(Hid67 + (layer * ROWS + row).to(tl.int64) * N + idx_a, mask=iz_a, other=0.0, eviction_policy='evict_first').to(tl.float32)
            hw_a = tl.where(iz_a, hn_a, hw_a)
        if tl.max(sh_a, 0) >= 0.99e30:
            ic_a = sh_a >= 0.99e30
            ac_a = tl.load(Act67 + (layer * ROWS + row).to(tl.int64) * N + idx_a, mask=ic_a, other=0.0, eviction_policy='evict_first').to(tl.float32)
            hw_a = tl.where(ic_a, tl.sqrt(tl.maximum(ac_a, 0.0)), hw_a)
        tl.store(Cln67 + out_a, hw_a)
    else:
        ki_b = tl.arange(0, K_R5)
        g2_b = tl.arange(0, NG_B)[:, None] * 2 + tl.arange(0, 2)[None, :]
        cr_b = Cand5 + row.to(tl.int64) * NC_B
        f_b, _s_b = tl.split(tl.load(cr_b + g2_b, eviction_policy='evict_first'))
        tf_b = tl.topk(f_b, K_R5)
        gf_b = (N - 1 - (tf_b & (N - 1)).to(tl.int32)) // GW_B
        sec_b = tl.load(cr_b + gf_b * 2 + 1)
        top_b = tl.topk(tl.reshape(tl.join(tf_b, sec_b), (2 * K_R5,)), K_R5)
        idx_b = N - 1 - (top_b & (N - 1)).to(tl.int32)
        out_b = row.to(tl.int64) * K_R5 + ki_b
        tl.store(Idx5 + out_b, idx_b)
        sh_b = (top_b & -2048).to(tl.float32, bitcast=True)
        ig_b = tl.load(InvG5 + idx_b)
        hw_b = tl.sqrt(tl.maximum((sh_b * ig_b).to(tl.bfloat16).to(tl.float32), 0.0))
        if tl.min(top_b, 0) < 2048:
            iz_b = sh_b <= 0.0
            hn_b = tl.load(Hid5 + row.to(tl.int64) * N + idx_b, mask=iz_b, other=0.0, eviction_policy='evict_first').to(tl.float32)
            hw_b = tl.where(iz_b, hn_b, hw_b)
        if tl.max(sh_b, 0) >= 0.99e30:
            ic_b = sh_b >= 0.99e30
            ac_b = tl.load(Act5 + row.to(tl.int64) * N + idx_b, mask=ic_b, other=0.0, eviction_policy='evict_first').to(tl.float32)
            hw_b = tl.where(ic_b, tl.sqrt(tl.maximum(ac_b, 0.0)), hw_b)
        tl.store(Cln5 + out_b, hw_b)




@triton.jit
def _routes_fused_3L_br2_k(
    Cand67, Hid67, Act67, InvG67, Idx67, Cln67,
    Cand5, Hid5, Act5, InvG5, Idx5, Cln5,
    ROWS: tl.constexpr,
    NC_A: tl.constexpr = 128,
    K_LATE: tl.constexpr = 16,
    NC_B: tl.constexpr = 128,
    K_R5: tl.constexpr = 16,
):
    N: tl.constexpr = 2048
    NG_A: tl.constexpr = NC_A // 2
    GW_A: tl.constexpr = N // NG_A
    NG_B: tl.constexpr = NC_B // 2
    GW_B: tl.constexpr = N // NG_B
    base_row = tl.program_id(0) * 2
    layer = tl.program_id(1)
    if layer < 2:
        ki_a = tl.arange(0, K_LATE)
        g2_a = tl.arange(0, NG_A)[:, None] * 2 + tl.arange(0, 2)[None, :]
        for r_off in tl.static_range(2):
            row = base_row + r_off
            cr_a = Cand67 + (layer * ROWS + row).to(tl.int64) * NC_A
            f_a, _s_a = tl.split(tl.load(cr_a + g2_a, eviction_policy='evict_first'))
            tf_a = tl.topk(f_a, K_LATE)
            gf_a = (N - 1 - (tf_a & (N - 1)).to(tl.int32)) // GW_A
            sec_a = tl.load(cr_a + gf_a * 2 + 1)
            top_a = tl.topk(tl.reshape(tl.join(tf_a, sec_a), (2 * K_LATE,)), K_LATE)
            idx_a = N - 1 - (top_a & (N - 1)).to(tl.int32)
            out_a = (layer * ROWS + row).to(tl.int64) * K_LATE + ki_a
            tl.store(Idx67 + out_a, idx_a)
            sh_a = (top_a & -2048).to(tl.float32, bitcast=True)
            ig_a = tl.load(InvG67 + layer * N + idx_a)
            hw_a = tl.sqrt(tl.maximum((sh_a * ig_a).to(tl.bfloat16).to(tl.float32), 0.0))
            if tl.min(top_a, 0) < 2048:
                iz_a = sh_a <= 0.0
                hn_a = tl.load(Hid67 + (layer * ROWS + row).to(tl.int64) * N + idx_a, mask=iz_a, other=0.0, eviction_policy='evict_first').to(tl.float32)
                hw_a = tl.where(iz_a, hn_a, hw_a)
            if tl.max(sh_a, 0) >= 0.99e30:
                ic_a = sh_a >= 0.99e30
                ac_a = tl.load(Act67 + (layer * ROWS + row).to(tl.int64) * N + idx_a, mask=ic_a, other=0.0, eviction_policy='evict_first').to(tl.float32)
                hw_a = tl.where(ic_a, tl.sqrt(tl.maximum(ac_a, 0.0)), hw_a)
            tl.store(Cln67 + out_a, hw_a)
    else:
        ki_b = tl.arange(0, K_R5)
        g2_b = tl.arange(0, NG_B)[:, None] * 2 + tl.arange(0, 2)[None, :]
        for r_off in tl.static_range(2):
            row = base_row + r_off
            cr_b = Cand5 + row.to(tl.int64) * NC_B
            f_b, _s_b = tl.split(tl.load(cr_b + g2_b, eviction_policy='evict_first'))
            tf_b = tl.topk(f_b, K_R5)
            gf_b = (N - 1 - (tf_b & (N - 1)).to(tl.int32)) // GW_B
            sec_b = tl.load(cr_b + gf_b * 2 + 1)
            top_b = tl.topk(tl.reshape(tl.join(tf_b, sec_b), (2 * K_R5,)), K_R5)
            idx_b = N - 1 - (top_b & (N - 1)).to(tl.int32)
            out_b = row.to(tl.int64) * K_R5 + ki_b
            tl.store(Idx5 + out_b, idx_b)
            sh_b = (top_b & -2048).to(tl.float32, bitcast=True)
            ig_b = tl.load(InvG5 + idx_b)
            hw_b = tl.sqrt(tl.maximum((sh_b * ig_b).to(tl.bfloat16).to(tl.float32), 0.0))
            if tl.min(top_b, 0) < 2048:
                iz_b = sh_b <= 0.0
                hn_b = tl.load(Hid5 + row.to(tl.int64) * N + idx_b, mask=iz_b, other=0.0, eviction_policy='evict_first').to(tl.float32)
                hw_b = tl.where(iz_b, hn_b, hw_b)
            if tl.max(sh_b, 0) >= 0.99e30:
                ic_b = sh_b >= 0.99e30
                ac_b = tl.load(Act5 + row.to(tl.int64) * N + idx_b, mask=ic_b, other=0.0, eviction_policy='evict_first').to(tl.float32)
                hw_b = tl.where(ic_b, tl.sqrt(tl.maximum(ac_b, 0.0)), hw_b)
            tl.store(Cln5 + out_b, hw_b)


def prepare_routes_fused_3L(
    cand67: torch.Tensor, hid67: torch.Tensor, inv_g67: torch.Tensor, act67: torch.Tensor,
    cand5: torch.Tensor, hid5: torch.Tensor, inv_g5: torch.Tensor, act5: torch.Tensor,
):
    l67, rows, nc67 = cand67.shape
    l5, rows5, nc5 = cand5.shape
    k_late = nc67 // 8
    k_r5 = nc5 // 8
    assert l67 == 2 and nc67 in (128, 256, 512) and l5 == 1 and nc5 in (128, 256, 512) and rows == rows5
    assert cand67.is_contiguous() and hid67.is_contiguous() and inv_g67.is_contiguous() and act67.is_contiguous()
    assert cand5.is_contiguous() and hid5.is_contiguous() and inv_g5.is_contiguous() and act5.is_contiguous()
    idx67 = torch.empty((2, rows, k_late), device=cand67.device, dtype=torch.int32)
    cln67 = torch.empty((2, rows, k_late), device=cand67.device, dtype=torch.float32)
    idx5 = torch.empty((1, rows, k_r5), device=cand5.device, dtype=torch.int32)
    cln5 = torch.empty((1, rows, k_r5), device=cand5.device, dtype=torch.float32)
    nw = 2 if max(k_late, k_r5) >= 64 else 1
    if rows >= 16384 and k_late == 16 and k_r5 == 16 and (rows % 2 == 0):
        _routes_fused_3L_br2_k[(rows // 2, 3)](
            cand67, hid67, act67, inv_g67, idx67, cln67,
            cand5, hid5, act5, inv_g5, idx5, cln5,
            ROWS=rows, NC_A=nc67, K_LATE=k_late, NC_B=nc5, K_R5=k_r5, num_warps=nw, enable_fp_fusion=True,
        )
    else:
        _routes_fused_3L_k[(rows, 3)](
            cand67, hid67, act67, inv_g67, idx67, cln67,
            cand5, hid5, act5, inv_g5, idx5, cln5,
            ROWS=rows, NC_A=nc67, K_LATE=k_late, NC_B=nc5, K_R5=k_r5, num_warps=nw, enable_fp_fusion=True,
        )
    return (idx67, cln67), (idx5, cln5)
