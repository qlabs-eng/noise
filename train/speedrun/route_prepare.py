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
    GROUPS: tl.constexpr = 64 if K == 16 else 2 * K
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
        act_base = ActStack + (layer * IN_ROWS + src) * N
        a_win = tl.load(act_base + index).to(tl.float32)
        h_win = tl.where(h_win > 0.0, tl.sqrt(tl.maximum(a_win, 0.0)), h_win)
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


class RouteSensitivityTracker:
    """Graph-bound double-buffered (4, 2048) per-unit sensitivity gains for Cut blocks 4..7."""

    def __init__(self, device: torch.device):
        self.device = device
        self.gains = torch.ones((4, 2048), device=device, dtype=torch.float32)
        self._next_gains = torch.ones((4, 2048), device=device, dtype=torch.float32)
        self._eye512 = torch.eye(512, device=device, dtype=torch.float32)
        self._graphs = None
        self._bf16_ref = None

    @torch.no_grad()
    def compute_staged(self, bf16_weights: dict, r4_frame_bf16: torch.Tensor = None) -> None:
        g_lm = _centered_lm_gram(bf16_weights["lm_head"], eye512=self._eye512)
        g_lm_bf = g_lm.to(torch.bfloat16)
        cp_all = torch.cat([bf16_weights[f"transformer.h.{b}.mlp.c_proj"] for b in (4, 5, 6, 7)], dim=1)
        lm_wn = (
            (torch.mm(g_lm_bf, cp_all, out_dtype=torch.float32) * cp_all.float())
            .sum(dim=0)
            .view(4, 2048)
            .clamp_min(1.0e-24)
            .sqrt()
        )
        fc4 = bf16_weights["transformer.h.4.mlp.c_fc"]
        if r4_frame_bf16 is not None:
            in4 = torch.mm(fc4, r4_frame_bf16.T, out_dtype=torch.float32).square().sum(dim=1).clamp_min(1.0e-24).sqrt()
        else:
            in4 = fc4.float().square().sum(dim=1).clamp_min(1.0e-24).sqrt()
        fc57 = torch.stack([bf16_weights[f"transformer.h.{b}.mlp.c_fc"] for b in (5, 6, 7)], dim=0).float()
        in57 = fc57.square().sum(dim=2).clamp_min(1.0e-24).sqrt()
        in_all = torch.cat((in4.unsqueeze(0), in57), dim=0)
        g = in_all * lm_wn
        self._next_gains.copy_(g / g.mean(dim=1, keepdim=True).clamp_min(1.0e-12))

    @torch.no_grad()
    def commit_staged(self) -> None:
        self.gains.copy_(self._next_gains)

    @torch.no_grad()
    def capture_graphs(self, bf16_weights: dict, frames: tuple, stream: torch.cuda.Stream, pool=None):
        """Capture and pre-replay compute_staged CUDA graphs on fixed bf16_weights and committed _frame buffers."""
        self._bf16_ref = bf16_weights
        cur = torch.cuda.current_stream()
        stream.wait_stream(cur)
        with torch.cuda.stream(stream):
            for _ in range(3):
                self.compute_staged(bf16_weights, frames[0]._frame)
                self.compute_staged(bf16_weights, None)
        cur.wait_stream(stream)
        torch.cuda.synchronize()
        try:
            graphs = {}
            for key, f_buf in [(id(rf), rf._frame) for rf in frames] + [(None, None)]:
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g, pool=pool, stream=stream):
                    self.compute_staged(bf16_weights, f_buf)
                if pool is None:
                    pool = g.pool()
                graphs[key] = g
            with torch.cuda.stream(stream):
                for g in graphs.values():
                    g.replay()
            self._graphs = graphs
        except RuntimeError:
            self._graphs = None
        with torch.cuda.stream(stream):
            self.gains.fill_(1.0)
            self._next_gains.fill_(1.0)
        cur.wait_stream(stream)
        torch.cuda.synchronize()
        return pool

    @torch.no_grad()
    def run_staged(self, rf=None) -> None:
        if self._graphs is not None:
            self._graphs[id(rf) if rf is not None else None].replay()
        else:
            self.compute_staged(self._bf16_ref, rf._frame if rf is not None else None)
