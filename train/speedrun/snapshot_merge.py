import torch
import triton
import triton.language as tl


@triton.jit
def _snapshot_lerp_kernel(Avgs, Currs, Sizes, N_TENS: tl.constexpr, KnotScalars, KnotIdx, BLOCK: tl.constexpr):
    pid, tid = tl.program_id(0), tl.program_id(1)
    alpha = tl.load(KnotScalars + tl.load(KnotIdx))
    offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    for j in tl.static_range(N_TENS):
        if tid == j:
            mask = offs < tl.load(Sizes + j)
            a = tl.load(Avgs[j] + offs, mask=mask, other=0.0, eviction_policy='evict_first')
            c = tl.load(Currs[j] + offs, mask=mask, other=0.0, eviction_policy='evict_first').to(tl.float32)
            tl.store(Avgs[j] + offs, a + alpha * (c - a), mask=mask, eviction_policy='evict_first')


@triton.jit
def _snapshot_lerp_small_kernel(Avgs, Currs, Sizes, N_TENS: tl.constexpr, KnotScalars, KnotIdx):
    k = tl.load(KnotIdx)
    alpha = tl.load(KnotScalars + k)
    offs = tl.arange(0, 256)
    for j in tl.static_range(N_TENS):
        mask = offs < tl.load(Sizes + j)
        a = tl.load(Avgs[j] + offs, mask=mask, other=0.0)
        c = tl.load(Currs[j] + offs, mask=mask, other=0.0).to(tl.float32)
        tl.store(Avgs[j] + offs, a + alpha * (c - a), mask=mask)
    tl.store(KnotIdx, k + 1)


@triton.jit
def _end_merge_replicated_kernel(Params, Avgs, Sizes, Weights, N_TENS: tl.constexpr, IS_BF16: tl.constexpr, BLOCK: tl.constexpr):
    pid, tid = tl.program_id(0), tl.program_id(1)
    offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    for j in tl.static_range(N_TENS):
        if tid == j:
            sz = tl.load(Sizes + j)
            if pid.to(tl.int64) * BLOCK >= sz:
                return
            mask = offs < sz
            w = tl.load(Weights + j)
            p = tl.load(Params[j] + offs, mask=mask, other=0.0, eviction_policy='evict_first').to(tl.float32)
            a = tl.load(Avgs[j] + offs, mask=mask, other=0.0, eviction_policy='evict_first')
            out = p + w * (a - p)
            tl.store(Params[j] + offs, out.to(tl.bfloat16) if IS_BF16 else out, mask=mask, eviction_policy='evict_first')


@triton.jit
def _end_merge_owned_kernel(
    Master0, Avg0, Send0, SZ0: tl.constexpr, Master1, Avg1, Send1, SZ1: tl.constexpr,
    MLP_WRITER_OFF: tl.constexpr, W_RANK: tl.constexpr, W_MLP_WRITER: tl.constexpr, BLOCK: tl.constexpr,
):
    pid, gid = tl.program_id(0), tl.program_id(1)
    offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    if gid == 0:
        mask = offs < SZ0
        m = tl.load(Master0 + offs, mask=mask, other=0.0, eviction_policy='evict_first')
        a = tl.load(Avg0 + offs, mask=mask, other=0.0, eviction_policy='evict_first')
        out = m + W_RANK * (a - m)
        tl.store(Master0 + offs, out, mask=mask, eviction_policy='evict_first')
        tl.store(Send0 + offs, out, mask=mask, eviction_policy='evict_first')
    else:
        mask = offs < SZ1
        is_writer = offs >= MLP_WRITER_OFF
        m = tl.load(Master1 + offs, mask=mask, other=0.0, eviction_policy='evict_first')
        a = tl.load(Avg1 + offs, mask=mask, other=0.0, eviction_policy='evict_first')
        out = m + tl.where(is_writer, W_MLP_WRITER, W_RANK) * (a - m)
        tl.store(Master1 + offs, out, mask=mask, eviction_policy='evict_first')
        tl.store(Send1 + offs, out, mask=mask, eviction_policy='evict_first')


class SnapshotMerger:
    def __init__(self, replicated_params, owned_masters, mlp_writer_off, average_steps, rank, last_block,
                 mlp_writer_blend, device):
        self.device, self.mlp_writer_off = device, mlp_writer_off
        self.w_rank = float(1.0 - 0.5 * rank / last_block)
        self.w_mlp_writer = float(self.w_rank * mlp_writer_blend)
        self.avg_targets = [p for _, p in replicated_params] + list(owned_masters)
        self.averages = [torch.zeros(p.shape, device=device, dtype=torch.float32) for p in self.avg_targets]
        f32_g, bf_g, sm_g = [], [], []
        for a, c in zip(self.averages, self.avg_targets):
            (sm_g if c.numel() <= 256 else (bf_g if c.dtype == torch.bfloat16 else f32_g)).append((a, c, c.numel()))
        self.f32_avgs, self.f32_currs = tuple(x[0] for x in f32_g), tuple(x[1] for x in f32_g)
        self.f32_sizes = torch.tensor([x[2] for x in f32_g], device=device, dtype=torch.int64)
        self.max_f32 = max(x[2] for x in f32_g)
        self.bf_avgs, self.bf_currs = tuple(x[0] for x in bf_g), tuple(x[1] for x in bf_g)
        self.bf_sizes = torch.tensor([x[2] for x in bf_g], device=device, dtype=torch.int64)
        self.max_bf = max(x[2] for x in bf_g)
        self.sm_avgs, self.sm_currs = tuple(x[0] for x in sm_g), tuple(x[1] for x in sm_g)
        self.sm_sizes = torch.tensor([x[2] for x in sm_g], device=device, dtype=torch.int64)
        self.knot_scalars = torch.tensor([average_steps[s] for s in sorted(average_steps)], device=device, dtype=torch.float32)
        self.knot_idx = torch.zeros(1, device=device, dtype=torch.int32)
        self.owned_masters = list(owned_masters)
        self.owned_avgs = self.averages[len(replicated_params):]
        self.send_bufs = [torch.empty_like(m) for m in owned_masters]
        rf, rb = [], []
        for idx, (name, p) in enumerate(replicated_params):
            block = next((int(part) for part in name.split('.') if part.isdecimal()), last_block / 2)
            w = float(1.0 - 0.5 * block / last_block)
            (rb if p.dtype == torch.bfloat16 else rf).append((p, self.averages[idx], p.numel(), w))
        self.rep_f32_p, self.rep_f32_a = tuple(x[0] for x in rf), tuple(x[1] for x in rf)
        self.rep_f32_sz = torch.tensor([x[2] for x in rf], device=device, dtype=torch.int64)
        self.rep_f32_w = torch.tensor([x[3] for x in rf], device=device, dtype=torch.float32)
        self.rep_f32_max = max(x[2] for x in rf)
        self.rep_bf_p, self.rep_bf_a = tuple(x[0] for x in rb), tuple(x[1] for x in rb)
        self.rep_bf_sz = torch.tensor([x[2] for x in rb], device=device, dtype=torch.int64)
        self.rep_bf_w = torch.tensor([x[3] for x in rb], device=device, dtype=torch.float32)
        self.rep_bf_max = max(x[2] for x in rb)

    def warmup(self):
        d_f32_a = tuple(torch.zeros_like(t) for t in self.f32_avgs)
        d_bf_a = tuple(torch.zeros_like(t) for t in self.bf_avgs)
        d_sm_a = tuple(torch.zeros_like(t) for t in self.sm_avgs)
        d_idx = torch.zeros(1, device=self.device, dtype=torch.int32)
        _snapshot_lerp_kernel[(triton.cdiv(self.max_f32, 2048), len(d_f32_a))](
            d_f32_a, self.f32_currs, self.f32_sizes, len(d_f32_a), self.knot_scalars, d_idx, BLOCK=2048, num_warps=8)
        _snapshot_lerp_kernel[(triton.cdiv(self.max_bf, 2048), len(d_bf_a))](
            d_bf_a, self.bf_currs, self.bf_sizes, len(d_bf_a), self.knot_scalars, d_idx, BLOCK=2048, num_warps=8)
        _snapshot_lerp_small_kernel[(1,)](d_sm_a, self.sm_currs, self.sm_sizes, len(d_sm_a), self.knot_scalars, d_idx, num_warps=4)
        d_m0, d_m1 = torch.zeros_like(self.owned_masters[0]), torch.zeros_like(self.owned_masters[1])
        d_a0, d_a1 = torch.zeros_like(self.owned_avgs[0]), torch.zeros_like(self.owned_avgs[1])
        d_s0, d_s1 = torch.empty_like(d_m0), torch.empty_like(d_m1)
        _end_merge_owned_kernel[(triton.cdiv(max(d_m0.numel(), d_m1.numel()), 2048), 2)](
            d_m0, d_a0, d_s0, d_m0.numel(), d_m1, d_a1, d_s1, d_m1.numel(),
            self.mlp_writer_off, self.w_rank, self.w_mlp_writer, BLOCK=2048, num_warps=8)
        d_rf = tuple(torch.zeros_like(p) for p in self.rep_f32_p)
        d_rb = tuple(torch.zeros_like(p) for p in self.rep_bf_p)
        _end_merge_replicated_kernel[(triton.cdiv(self.rep_f32_max, 2048), len(d_rf))](
            d_rf, tuple(torch.zeros_like(a) for a in self.rep_f32_a), self.rep_f32_sz, self.rep_f32_w,
            len(d_rf), IS_BF16=False, BLOCK=2048, num_warps=8)
        _end_merge_replicated_kernel[(triton.cdiv(self.rep_bf_max, 2048), len(d_rb))](
            d_rb, tuple(torch.zeros_like(a) for a in self.rep_bf_a), self.rep_bf_sz, self.rep_bf_w,
            len(d_rb), IS_BF16=True, BLOCK=2048, num_warps=8)
        torch.cuda.synchronize()

    def record_knot(self):
        _snapshot_lerp_kernel[(triton.cdiv(self.max_f32, 2048), len(self.f32_avgs))](
            self.f32_avgs, self.f32_currs, self.f32_sizes, len(self.f32_avgs), self.knot_scalars, self.knot_idx, BLOCK=2048, num_warps=8)
        _snapshot_lerp_kernel[(triton.cdiv(self.max_bf, 2048), len(self.bf_avgs))](
            self.bf_avgs, self.bf_currs, self.bf_sizes, len(self.bf_avgs), self.knot_scalars, self.knot_idx, BLOCK=2048, num_warps=8)
        _snapshot_lerp_small_kernel[(1,)](self.sm_avgs, self.sm_currs, self.sm_sizes, len(self.sm_avgs), self.knot_scalars, self.knot_idx, num_warps=4)

    def end_merge_owned(self):
        (m0, m1), (a0, a1), (s0, s1) = self.owned_masters, self.owned_avgs, self.send_bufs
        _end_merge_owned_kernel[(triton.cdiv(max(m0.numel(), m1.numel()), 2048), 2)](
            m0, a0, s0, m0.numel(), m1, a1, s1, m1.numel(),
            self.mlp_writer_off, self.w_rank, self.w_mlp_writer, BLOCK=2048, num_warps=8)
        return self.send_bufs

    def end_merge_replicated(self):
        _end_merge_replicated_kernel[(triton.cdiv(self.rep_f32_max, 2048), len(self.rep_f32_p))](
            self.rep_f32_p, self.rep_f32_a, self.rep_f32_sz, self.rep_f32_w,
            len(self.rep_f32_p), IS_BF16=False, BLOCK=2048, num_warps=8)
        _end_merge_replicated_kernel[(triton.cdiv(self.rep_bf_max, 2048), len(self.rep_bf_p))](
            self.rep_bf_p, self.rep_bf_a, self.rep_bf_sz, self.rep_bf_w,
            len(self.rep_bf_p), IS_BF16=True, BLOCK=2048, num_warps=8)
