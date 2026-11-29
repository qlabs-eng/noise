"""The Cut update's AdamW part as captured CUDA graphs, one per packed gradient wire, and the gather of the five token
tables for the forward pass."""
import math
import numpy as np
import torch
import triton
import triton.language as tl


@triton.jit
def _gather_cut_embeddings_kernel(Wte, Ves, Ids, LamR, Lam0, OutEmb5, OutX0, OutBlk0, OutXn0,
                                 N_TOK: tl.constexpr, BT: tl.constexpr):
    tok_blk = tl.program_id(0)
    tbl = tl.program_id(1)
    t = tok_blk * BT + tl.arange(0, BT)
    col = tl.arange(0, 512)
    ids = tl.load(Ids + t).to(tl.int64)
    row_off = ids[:, None] * 512 + col[None, :]
    dst_tok = t[:, None].to(tl.int64) * 512 + col[None, :]
    if tbl == 0:
        e = tl.load(Wte + row_off)
        tl.store(OutEmb5 + dst_tok, e)
        ef = e.to(tl.float32)
        inv0 = tl.rsqrt(tl.sum(ef * ef, 1) * (1.0 / 512.0) + 1.1920928955078125e-7)
        x0_bf = (ef * inv0[:, None]).to(tl.bfloat16)
        tl.store(OutX0 + dst_tok, x0_bf)
        x0_f = x0_bf.to(tl.float32)
        lr0 = tl.load(LamR).to(tl.float32)
        l00 = tl.load(Lam0).to(tl.float32)
        blk0 = lr0 * x0_f + l00 * x0_f
        tl.store(OutBlk0 + dst_tok, blk0)
        invb = tl.rsqrt(tl.sum(blk0 * blk0, 1) * (1.0 / 512.0) + 1.1920928955078125e-7)
        tl.store(OutXn0 + dst_tok, (blk0 * invb[:, None]).to(tl.bfloat16))
    for j in tl.static_range(4):
        if tbl == j + 1:
            tl.store(OutEmb5 + (j + 1) * (N_TOK * 512) + dst_tok, tl.load(Ves[j] + row_off))


def gather_cut_embeddings(wte: torch.Tensor, ve1: torch.Tensor, ve3: torch.Tensor,
                         ve5: torch.Tensor, ve7: torch.Tensor, ids: torch.Tensor,
                         lam_r: torch.Tensor, lam_0: torch.Tensor, xn0_out: torch.Tensor):
    """Returns the five gathered tables, x0, block 0's input, and xn0_out, which receives that input's rms_norm."""
    b, t = ids.shape
    n_tok = b * t
    emb5 = torch.empty((5, b, t, 512), device=wte.device, dtype=wte.dtype)
    x0 = torch.empty((b, t, 512), device=wte.device, dtype=torch.bfloat16)
    blk0 = torch.empty((b, t, 512), device=wte.device, dtype=torch.float32)
    _gather_cut_embeddings_kernel[(n_tok // 4, 5)](
        wte, (ve1, ve3, ve5, ve7), ids.contiguous().view(-1), lam_r, lam_0,
        emb5, x0, blk0, xn0_out, N_TOK=n_tok, BT=4, num_warps=4, enable_fp_fusion=True)
    return emb5, x0, blk0, xn0_out


@triton.jit
def _adam_graph_lm_head(P, G, M, V, P_BF, OutMsq, Table, Clock,
                        C: tl.constexpr, COL: tl.constexpr,
                        beta1: tl.constexpr, beta2: tl.constexpr, eps: tl.constexpr,
                        BR: tl.constexpr):
    """AdamW with no decay for lm_head, (4096, 512) fp32, the step size and bias correction from this update's row of
    Table. Also writes the new weights' bf16 copy and row mean squares."""
    t = tl.load(Clock)
    step_size = tl.load(Table + t * C + COL)
    inv_bc2_sqrt = tl.load(Table + t * C + COL + 1)
    row = tl.program_id(0) * BR + tl.arange(0, BR)
    col = tl.arange(0, 512)
    offs = row[:, None].to(tl.int64) * 512 + col[None, :]
    p = tl.load(P + offs).to(tl.float32)
    g = tl.load(G + offs, eviction_policy='evict_first').to(tl.float32)
    m = tl.load(M + offs, eviction_policy='evict_first').to(tl.float32)
    v = tl.load(V + offs, eviction_policy='evict_first').to(tl.float32)
    m_new = beta1 * m + (1.0 - beta1) * g
    v_new = beta2 * v + (1.0 - beta2) * g * g
    denom = tl.sqrt(v_new) * inv_bc2_sqrt + eps
    p_new = p - step_size * m_new / denom
    tl.store(P + offs, p_new)
    tl.store(M + offs, m_new, eviction_policy='evict_first')
    tl.store(V + offs, v_new, eviction_policy='evict_first')
    tl.store(P_BF + offs, p_new.to(tl.bfloat16))
    tl.store(OutMsq + row, tl.sum(p_new * p_new, axis=1) * (1.0 / 512.0))


@triton.jit
def _adam_graph_group(Ps, Gs, Ms, Vs, Table, Clock, C: tl.constexpr,
                      COLS: tl.constexpr, beta1: tl.constexpr, beta2: tl.constexpr,
                      eps: tl.constexpr, COUNT: tl.constexpr,
                      BLOCK: tl.constexpr):
    """The same step for wte and the four value tables, stored in bf16 with their moments: one second moment per token
    and 64 adjacent channels, from their mean squared gradient."""
    t = tl.load(Clock)
    block = tl.program_id(0).to(tl.int64)
    offs = block * BLOCK + tl.arange(0, BLOCK)
    groups = block * (BLOCK // 64) + tl.arange(0, BLOCK // 64)
    k = tl.program_id(1)
    for j in tl.static_range(COUNT):
        if k == j:
            step_size = tl.load(Table + t * C + COLS[j])
            inv_bc2_sqrt = tl.load(Table + t * C + COLS[j] + 1)
            p = tl.load(Ps[j] + offs).to(tl.float32)
            g = tl.load(Gs[j] + offs, eviction_policy='evict_first').to(tl.float32)
            m = tl.load(Ms[j] + offs, eviction_policy='evict_first').to(tl.float32)
            v = tl.load(Vs[j] + groups, eviction_policy='evict_first').to(tl.float32)
            m_new = beta1 * m + (1.0 - beta1) * g
            squares = tl.reshape(g * g, (BLOCK // 64, 64))
            mean_square = tl.sum(squares, axis=1) * (1.0 / 64)
            v_new = beta2 * v + (1.0 - beta2) * mean_square
            denom = tl.sqrt(v_new) * inv_bc2_sqrt + eps
            delta = tl.reshape(step_size * m_new, (BLOCK // 64, 64)) / denom[:, None]
            p_new = p - tl.reshape(delta, (BLOCK,))
            tl.store(Ps[j] + offs, p_new.to(tl.bfloat16))
            tl.store(Ms[j] + offs, m_new.to(tl.bfloat16), eviction_policy='evict_first')
            tl.store(Vs[j] + groups, v_new.to(tl.bfloat16), eviction_policy='evict_first')


@triton.jit
def _adam_small_and_clock(Ps, Gs, Ms, Vs, P_BFs, Table, Clock,
                          NS: tl.constexpr, COLS: tl.constexpr, HAS_BFS: tl.constexpr,
                          C: tl.constexpr, beta1: tl.constexpr, beta2: tl.constexpr,
                          eps: tl.constexpr, COUNT: tl.constexpr, BLOCK: tl.constexpr):
    """The update graph's last kernel: the same step for the small fp32 parameters (the ve_gate weights and the
    lambdas), the ve_gate weights' bf16 copies, and Clock += 1 once the graph's other kernels have read it."""
    t = tl.load(Clock)
    offs = tl.arange(0, BLOCK)
    for j in tl.static_range(COUNT):
        step_size = tl.load(Table + t * C + COLS[j])
        inv_bc2_sqrt = tl.load(Table + t * C + COLS[j] + 1)
        mask = offs < NS[j]
        p = tl.load(Ps[j] + offs, mask=mask).to(tl.float32)
        g = tl.load(Gs[j] + offs, mask=mask).to(tl.float32)
        m = tl.load(Ms[j] + offs, mask=mask).to(tl.float32)
        v = tl.load(Vs[j] + offs, mask=mask).to(tl.float32)
        m_new = beta1 * m + (1.0 - beta1) * g
        v_new = beta2 * v + (1.0 - beta2) * g * g
        denom = tl.sqrt(v_new) * inv_bc2_sqrt + eps
        p_new = p - step_size * m_new / denom
        tl.store(Ps[j] + offs, p_new, mask=mask)
        tl.store(Ms[j] + offs, m_new, mask=mask)
        tl.store(Vs[j] + offs, v_new, mask=mask)
        if HAS_BFS[j] == 1:
            tl.store(P_BFs[j] + offs, p_new.to(tl.bfloat16), mask=mask)
    tl.store(Clock + offs, tl.zeros((BLOCK,), dtype=tl.int64) + (t + 1), mask=offs == 0)


class AdamGraphs:
    def __init__(self, cut, optimizer, schedule, settings, horizon, bf16_mirrors, lm_head_msq):
        self.cut, self.optimizer = cut, optimizer
        self.anvil, self.adam = optimizer.optimizers
        a = self.anvil
        self.device = a.rank_stores[0].device
        self.bf16_mirrors = bf16_mirrors
        self.lm_head_msq = lm_head_msq
        self._dummy_bf16 = torch.empty(1, dtype=torch.bfloat16, device=self.device)
        self.clock = torch.zeros(1, dtype=torch.int64, device=self.device)
        self.side = torch.cuda.Stream()  # (unused, like check: kept so that later streams get the same pool slots)
        self.check = torch.cuda.Stream()
        self.capture_stream = torch.cuda.Stream()
        self.graphs = {}
        self.offsets = {}
        offset = 0
        for _, p in cut._wire_order:  # (the wire's layout)
            self.offsets[id(p)] = offset
            offset += p.numel()
        self.adam_meta = []
        for gi, group in enumerate(self.adam.param_groups):
            for p in group['params']:
                state = self.adam.state[p]
                variance_shape = (p.size(0), p.size(1) // 64) if p.dtype == torch.bfloat16 else p.shape
                state.update(exp_avg=torch.zeros_like(p, memory_format=torch.preserve_format),
                             exp_avg_sq=p.new_zeros(variance_shape))
                self.adam_meta.append((p, state['exp_avg'], state['exp_avg_sq'], gi, group))
        rows = []
        for t, group_steps in enumerate(schedule, 1):
            step = sum(group_steps) / len(group_steps)
            factor = settings.final + (1 - settings.final) * (min(1.0,
                ((horizon - step + 1) / horizon) / settings.warmdown) ** 1.75)
            row = []
            for group in self.adam.param_groups:
                b1, b2 = group['betas']
                lr = group['lr'] * factor * settings.wide_lr_scale
                bc1 = float(np.float32(1 - b1 ** t))
                row += [float(np.float32(lr / bc1)), float(np.float32(1.0 / math.sqrt(1 - b2 ** t)))]
            rows.append(row)
        self.table = torch.tensor(rows, dtype=torch.float32, device=self.device)

    def tensors(self):
        xs = list(self.cut.model.parameters())
        for _, state, *_ in self.anvil.batches:
            xs.extend(state.values())
        for _, m, v, _, _ in self.adam_meta:
            xs.extend((m, v))
        xs.extend(self.bf16_mirrors.values())
        xs.append(self.lm_head_msq)
        xs.extend((self.anvil._scalars, self.clock))
        return xs

    def snapshot(self):
        return [x.clone() for x in self.tensors()]

    def restore(self, values):
        for x, value in zip(self.tensors(), values):
            x.copy_(value)

    def capture(self, packed_buffers):
        saved = self.snapshot()
        enabled = torch.are_deterministic_algorithms_enabled()
        warn = torch.is_deterministic_algorithms_warn_only_enabled()
        try:
            torch.use_deterministic_algorithms(True)
            for wire in packed_buffers:
                if wire.data_ptr() in self.graphs:
                    continue
                original_wire = wire.clone()
                self.capture_stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(self.capture_stream):
                    for _ in range(3):
                        self.restore(saved)
                        wire.copy_(original_wire)
                        self.body(wire)
                torch.cuda.current_stream().wait_stream(self.capture_stream)
                torch.cuda.synchronize()
                self.restore(saved)
                wire.copy_(original_wire)
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, stream=self.capture_stream):
                    self.body(wire)
                self.graphs[wire.data_ptr()] = graph
                self.restore(saved)
                wire.copy_(original_wire)
            torch.cuda.synchronize()
        finally:
            self.restore(saved)
            torch.use_deterministic_algorithms(enabled, warn_only=warn)

    def body(self, wire):
        tables, small = [], []
        for p, m, v, gi, group in self.adam_meta:
            offset = self.offsets[id(p)]
            grad = wire[offset:offset + p.numel()]
            b1, b2 = group['betas']
            if p.dtype == torch.bfloat16:
                tables.append((p, grad, m, v, 2 * gi))
            elif p.numel() <= 256:
                small.append((p, grad, m, v, 2 * gi))
            else:
                head = (p, grad, m, v, 2 * gi)
        eps, width = group['eps'], self.table.shape[1]
        ps, gs, ms, vs, cols = zip(*tables)
        _adam_graph_group[(triton.cdiv(ps[0].numel(), 2048), len(ps))](
            ps, gs, ms, vs, self.table, self.clock, width, cols, b1, b2, eps, len(ps), BLOCK=2048, num_warps=8)
        p, grad, m, v, col = head
        _adam_graph_lm_head[(4096 // 4,)](
            p, grad, m, v, self.bf16_mirrors[id(p)], self.lm_head_msq, self.table, self.clock,
            width, col, b1, b2, eps, BR=4, num_warps=8)
        ps, gs, ms, vs, cols = zip(*small)
        p_bfs = tuple(self.bf16_mirrors.get(id(p), self._dummy_bf16) for p in ps)
        has_bfs = tuple(int(id(p) in self.bf16_mirrors) for p in ps)
        _adam_small_and_clock[(1,)](
            ps, gs, ms, vs, p_bfs, self.table, self.clock, tuple(p.numel() for p in ps), cols, has_bfs,
            width, b1, b2, eps, len(ps), BLOCK=256, num_warps=4)
