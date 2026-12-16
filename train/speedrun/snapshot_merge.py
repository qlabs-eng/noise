import torch
import triton
import triton.language as tl


@triton.jit
def _mm_pub_f32_bf16_k(Src, McDst, OFF_V4, N_V4: tl.constexpr, C: tl.constexpr, T: tl.constexpr):
    """Multicast N_V4 raw 16-byte vectors from Src to symmetric McDst at runtime offset OFF_V4 (zero JIT!)."""
    pid, ln = tl.program_id(0), tl.arange(0, T)
    a, b = Src.to(tl.uint64), McDst.to(tl.uint64) + OFF_V4.to(tl.uint64) * 16
    for k in range(pid, N_V4 // T, C):
        i = (k * T + ln).to(tl.uint64)
        tl.inline_asm_elementwise(
            "{.reg .b32 x,y,z,w; ld.global.v4.b32 {x,y,z,w},[$1]; multimem.st.relaxed.sys.global.v4.f32 [$2],{x,y,z,w}; mov.u32 $0,0;}",
            "=r,l,l",
            [a + i * 16, b + i * 16],
            tl.uint32,
            False,
            1,
        )


@triton.jit
def _snapshot_lerp_kernel(Avgs, Currs, Sizes, N_TENS: tl.constexpr, KnotScalars, KnotIdx, BLOCK: tl.constexpr, SKIP_FROM: tl.constexpr = 999):
    pid, tid = tl.program_id(0), tl.program_id(1)
    if tid >= SKIP_FROM:
        return
    alpha = tl.load(KnotScalars + tl.load(KnotIdx))
    offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    for j in tl.static_range(N_TENS):
        if tid == j:
            sz = tl.load(Sizes + j)
            if pid.to(tl.int64) * BLOCK >= sz:
                return
            mask = offs < sz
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
def _mlp_r_lerp_norm_k(AvgR, CurrR, QnTmp, alpha, BR: tl.constexpr):
    """Single-pass fused c_fc (2048, 512) SWA lerp + per-row squared norm -> QnTmp (2048,)."""
    row = tl.program_id(0).to(tl.int64) * BR + tl.arange(0, BR)
    col = tl.arange(0, 512)
    off = row[:, None] * 512 + col[None, :]
    r = tl.load(CurrR + off, eviction_policy='evict_first')
    ar = tl.load(AvgR + off, eviction_policy='evict_first')
    tl.store(AvgR + off, ar + alpha * (r - ar), eviction_policy='evict_first')
    tl.store(QnTmp + row, tl.sum(r * r, axis=1))


@triton.jit
def _mlp_w_lerp_qm_k(AvgW, CurrW, QnTmp, QmC, alpha, BC: tl.constexpr):
    """Single-pass fused c_proj (512, 2048) SWA lerp + quadratic-moment writer lerp."""
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1).to(tl.int64) * BC + tl.arange(0, BC)
    off = row * 2048 + col
    qn = tl.load(QnTmp + col)
    w = tl.load(CurrW + off, eviction_policy='evict_first')
    aw = tl.load(AvgW + off, eviction_policy='evict_first')
    c = tl.load(QmC + off, eviction_policy='evict_first')
    tl.store(AvgW + off, aw + alpha * (w - aw), eviction_policy='evict_first')
    tl.store(QmC + off, c + alpha * (w * qn - c), eviction_policy='evict_first')


@triton.jit
def _frz_small_k(FrzLR, LamR, FrzL0, Lam0, FrzG1, Gate1, alpha, N_LAM: tl.constexpr, DO_G1: tl.constexpr):
    """Single-CTA fused lerp of freeze-window lambdas and optional gate1."""
    i8 = tl.arange(0, 8)
    ml = i8 < N_LAM
    alr = tl.load(FrzLR + i8, mask=ml, other=0.0)
    clr = tl.load(LamR + i8, mask=ml, other=0.0)
    tl.store(FrzLR + i8, alr + alpha * (clr - alr), mask=ml)
    al0 = tl.load(FrzL0 + i8, mask=ml, other=0.0)
    cl0 = tl.load(Lam0 + i8, mask=ml, other=0.0)
    tl.store(FrzL0 + i8, al0 + alpha * (cl0 - al0), mask=ml)
    if DO_G1:
        i256 = tl.arange(0, 256)
        ag = tl.load(FrzG1 + i256)
        cg = tl.load(Gate1 + i256)
        tl.store(FrzG1 + i256, ag + alpha * (cg - ag))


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


@triton.jit
def _frz_bf16_lerp_k(AvgF32, CurrBF16, alpha, SZ: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid.to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    m = offs < SZ
    a = tl.load(AvgF32 + offs, mask=m, other=0.0, eviction_policy="evict_first")
    c = tl.load(CurrBF16 + offs, mask=m, other=0.0, eviction_policy="evict_first").to(tl.float32)
    tl.store(AvgF32 + offs, a + alpha * (c - a), mask=m, eviction_policy="evict_first")


# --- Fused Triton kernels for bit-exact WS->Long copy handoff (initialize_long_copy) ---

@triton.jit
def _lc_col_mean_k(X, MeanOut, BC: tl.constexpr, ROWS_PER_CTA: tl.constexpr, BR: tl.constexpr):
    """Split-row column mean over (4096, 512) BF16 -> FP32 MeanOut (512,)."""
    cid = tl.program_id(0)
    rid = tl.program_id(1)
    cols = cid * BC + tl.arange(0, BC)
    r_base = rid * ROWS_PER_CTA
    acc = tl.zeros((BC,), dtype=tl.float32)
    for k in tl.static_range(0, ROWS_PER_CTA, BR):
        rows = (r_base + k + tl.arange(0, BR)).to(tl.int64)
        x = tl.load(X + rows[:, None] * 512 + cols[None, :]).to(tl.float32)
        acc += tl.sum(x, axis=0)
    tl.atomic_add(MeanOut + cols, acc * (1.0 / 4096.0))


@triton.jit
def _lc_center_unit_k(X, MeanIn, UnitOut, RadOut, SAVE_RAD: tl.constexpr, BR: tl.constexpr):
    """Center (4096, 512) BF16 by MeanIn (512,) and row-normalize -> FP32 UnitOut & optional RadOut."""
    rows = tl.program_id(0).to(tl.int64) * BR + tl.arange(0, BR)
    cols = tl.arange(0, 512)
    m = tl.load(MeanIn + cols)
    x = tl.load(X + rows[:, None] * 512 + cols[None, :]).to(tl.float32)
    d = x - m[None, :]
    r = tl.maximum(tl.sqrt(tl.sum(d * d, axis=1)), 1e-12)
    tl.store(UnitOut + rows[:, None] * 512 + cols[None, :], d / r[:, None])
    if SAVE_RAD:
        tl.store(RadOut + rows, r)


@triton.jit
def _lc_align_k(Copy, Unit, AlignOut, BR: tl.constexpr):
    """Mean per-head cosine similarity over (4096, 8, 64) -> AlignOut (8,)."""
    rows = tl.program_id(0).to(tl.int64) * BR + tl.arange(0, BR)
    cols = tl.arange(0, 512)
    c = tl.reshape(tl.load(Copy + rows[:, None] * 512 + cols[None, :]), (BR, 8, 64))
    u = tl.reshape(tl.load(Unit + rows[:, None] * 512 + cols[None, :]), (BR, 8, 64))
    dot = tl.sum(c * u, axis=2)
    nc = tl.sqrt(tl.sum(c * c, axis=2))
    nu = tl.sqrt(tl.sum(u * u, axis=2))
    cos = dot / tl.maximum(nc * nu, 1e-8)
    tl.atomic_add(AlignOut + tl.arange(0, 8), tl.sum(cos, axis=0) * (1.0 / 4096.0))


@triton.jit
def _lc_tangent_rms_k(Copy, Unit, AlignIn, MobIn, TanOut, RmsOut, BR: tl.constexpr):
    """Compute mobility-scaled unit-tangent projection and accumulate mean squared norm -> RmsOut (1,)."""
    rows = tl.program_id(0).to(tl.int64) * BR + tl.arange(0, BR)
    cols = tl.arange(0, 512)
    al = tl.maximum(tl.load(AlignIn + tl.arange(0, 8)), 0.0)
    mob = tl.load(MobIn + rows)
    c = tl.reshape(tl.load(Copy + rows[:, None] * 512 + cols[None, :]), (BR, 8, 64))
    pref = tl.reshape(c * al[None, :, None], (BR, 512))
    npref = tl.maximum(tl.sqrt(tl.sum(pref * pref, axis=1)), 1e-12)
    ref = pref * (mob / npref)[:, None]
    u = tl.load(Unit + rows[:, None] * 512 + cols[None, :])
    dot_ur = tl.sum(u * ref, axis=1)
    tan = ref - u * dot_ur[:, None]
    tl.store(TanOut + rows[:, None] * 512 + cols[None, :], tan)
    tl.atomic_add(RmsOut, tl.sum(tan * tan) * (1.0 / 4096.0))


@triton.jit
def _lc_apply_k(Unit, TanIn, CenterIn, RadIn, RmsIn, ValOut, strength, BR: tl.constexpr):
    """Apply normalized tangent step and write BF16 (center + radius * moved) into ValOut."""
    rows = tl.program_id(0).to(tl.int64) * BR + tl.arange(0, BR)
    cols = tl.arange(0, 512)
    rms = tl.sqrt(tl.maximum(tl.load(RmsIn), 1e-12))
    sc = strength / rms
    u = tl.load(Unit + rows[:, None] * 512 + cols[None, :])
    tan = tl.load(TanIn + rows[:, None] * 512 + cols[None, :])
    raw = u + sc * tan
    nraw = tl.maximum(tl.sqrt(tl.sum(raw * raw, axis=1)), 1e-12)
    moved = raw / nraw[:, None]
    ctr = tl.load(CenterIn + cols)
    rad = tl.load(RadIn + rows)
    tl.store(ValOut + rows[:, None] * 512 + cols[None, :], (ctr[None, :] + rad[:, None] * moved).to(tl.bfloat16))


class LongCopyInitializer:
    """Bit-exact, CUDA-graphed fused Triton WS->Long VE[5,7] copy initializer."""

    def __init__(self, device, strength=0.35):
        self.device = device
        self.strength = float(strength)
        self.scratch = torch.zeros((528,), device=device, dtype=torch.float32)  # [0:512]=mean, [512:520]=align, [520:521]=rms
        self.mean_buf = self.scratch[:512]
        self.align_buf = self.scratch[512:520]
        self.rms_buf = self.scratch[520:521]
        self.code_buf = torch.empty((4096, 512), device=device, dtype=torch.float32)
        self.unit_buf = torch.empty((4096, 512), device=device, dtype=torch.float32)
        self.copy_buf = torch.empty((4096, 512), device=device, dtype=torch.float32)
        self.tan_buf = torch.empty((4096, 512), device=device, dtype=torch.float32)
        self.rad_buf = torch.empty((4096,), device=device, dtype=torch.float32)
        self.w_f32 = torch.empty((512, 512), device=device, dtype=torch.float32)
        self.mobility = torch.empty((4096,), device=device, dtype=torch.float32)
        self.graph = None
        self._ptrs = None

    def set_mobility(self, head_second_moment):
        log_power = head_second_moment.float().clamp_min(1.0e-30).log2()
        ordered = log_power.sort().values
        width = (ordered[3072] - ordered[1024]).clamp_min(1.0e-6)
        confidence = ((log_power - ordered[2048]) / width).clamp(-2.5, 2.5)
        self.mobility.copy_(torch.sigmoid(-1.5 * confidence))

    def _launch(self, lm_head, ve5, w5, ve7, w7):
        self.mean_buf.zero_()
        _lc_col_mean_k[(512 // 32, 8)](lm_head, self.mean_buf, BC=32, ROWS_PER_CTA=512, BR=64, num_warps=4)
        _lc_center_unit_k[(4096 // 8,)](lm_head, self.mean_buf, self.code_buf, self.rad_buf, SAVE_RAD=False, BR=8, num_warps=4)
        for values, writer in ((ve5, w5), (ve7, w7)):
            self.scratch.zero_()
            _lc_col_mean_k[(512 // 32, 8)](values, self.mean_buf, BC=32, ROWS_PER_CTA=512, BR=64, num_warps=4)
            _lc_center_unit_k[(4096 // 8,)](values, self.mean_buf, self.unit_buf, self.rad_buf, SAVE_RAD=True, BR=8, num_warps=4)
            self.w_f32.copy_(writer)
            torch.mm(self.code_buf, self.w_f32, out=self.copy_buf)
            _lc_align_k[(4096 // 16,)](self.copy_buf, self.unit_buf, self.align_buf, BR=16, num_warps=4)
            _lc_tangent_rms_k[(4096 // 8,)](self.copy_buf, self.unit_buf, self.align_buf, self.mobility, self.tan_buf, self.rms_buf, BR=8, num_warps=4)
            _lc_apply_k[(4096 // 8,)](self.unit_buf, self.tan_buf, self.mean_buf, self.rad_buf, self.rms_buf, values, self.strength, BR=8, num_warps=4)

    def warmup_and_capture(self, model, bf16_weights):
        lm_head = bf16_weights['lm_head']
        ve5, w5 = model.value_embeds['5'].weight, bf16_weights['transformer.h.5.attn.c_proj']
        ve7, w7 = model.value_embeds['7'].weight, bf16_weights['transformer.h.7.attn.c_proj']
        ve5_bak, ve7_bak = ve5.clone(), ve7.clone()
        self.mobility.fill_(0.5)
        # Warm JIT on dummy copy first, then capture graph on exact static pointers
        s = torch.cuda.Stream(device=self.device)
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            self._launch(lm_head, ve5, w5, ve7, w7)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=s):
            self._launch(lm_head, ve5, w5, ve7, w7)
        torch.cuda.synchronize()
        ve5.copy_(ve5_bak)
        ve7.copy_(ve7_bak)
        self._ptrs = (lm_head.data_ptr(), ve5.data_ptr(), w5.data_ptr(), ve7.data_ptr(), w7.data_ptr())

    def run(self, model, bf16_weights, head_second_moment=None):
        if head_second_moment is not None:
            self.set_mobility(head_second_moment)
        lm_head = bf16_weights['lm_head']
        ve5, w5 = model.value_embeds['5'].weight, bf16_weights['transformer.h.5.attn.c_proj']
        ve7, w7 = model.value_embeds['7'].weight, bf16_weights['transformer.h.7.attn.c_proj']
        cur_ptrs = (lm_head.data_ptr(), ve5.data_ptr(), w5.data_ptr(), ve7.data_ptr(), w7.data_ptr())
        if self.graph is not None and cur_ptrs == self._ptrs:
            self.graph.replay()
        else:
            self._launch(lm_head, ve5, w5, ve7, w7)


def fused_frz_ve1_step(frz_ve1, ve1_sh, alpha: float):
    sz = frz_ve1.numel()
    _frz_bf16_lerp_k[(triton.cdiv(sz, 2048),)](frz_ve1, ve1_sh, alpha, SZ=sz, BLOCK=2048, num_warps=8)


def fused_mlp_lerp_qm(avg_r, curr_r, avg_w, curr_w, qn_tmp, qm_c, alpha: float):
    """Single-pass fused MLP c_fc/c_proj SWA lerp + quadratic-moment writer lerp (1x HBM read, zero dead qm_n)."""
    _mlp_r_lerp_norm_k[(2048 // 4,)](avg_r, curr_r, qn_tmp, alpha, BR=4, num_warps=4)
    _mlp_w_lerp_qm_k[(512, 2048 // 512)](avg_w, curr_w, qn_tmp, qm_c, alpha, BC=512, num_warps=4)


def fused_frz_step(frz_lr, lam_r, frz_l0, lam_0, frz_g1, gate1, alpha: float, n_lam: int, do_g1: bool,
                   frz_avg=None, owned_masters=None, qm_r=None, qm_w=None, qn_tmp=None, frz_q_c=None):
    _frz_small_k[(1,)](frz_lr, lam_r, frz_l0, lam_0, frz_g1, gate1, alpha, N_LAM=n_lam, DO_G1=do_g1, num_warps=4)
    if frz_avg is not None:
        m0, m1 = owned_masters
        a0, a1 = frz_avg
        assert m0 is None
        mlp_off = qm_r.numel()
        fused_mlp_lerp_qm(a1[:mlp_off].view(2048, 512), qm_r, a1[mlp_off:].view(512, 2048), qm_w, qn_tmp, frz_q_c, alpha)


DEPTH_SLOPE = 0.625


class SnapshotMerger:
    """Bit-exact 8-way NVSwitch-sharded SWA snapshot merger with single-pass fused MLP+QM and attn-slice lerps."""

    def __init__(self, replicated_params, owned_masters, mlp_writer_off, average_steps, rank, last_block,
                 mlp_writer_blend, device, cut_symm=None, owned_attn_slices=None):
        self.device, self.mlp_writer_off, self.rank = device, mlp_writer_off, rank
        self.cut_symm = cut_symm
        self.w_rank = float(1.0 - DEPTH_SLOPE * rank / last_block)
        self.w_mlp_writer = float(self.w_rank * mlp_writer_blend)
        r0, r1 = rank * 512, (rank + 1) * 512
        _tbl5_slot = {
            'value_embeds.1.weight': 0,
            'value_embeds.5.weight': 2,
            'value_embeds.7.weight': 3,
            'transformer.wte.weight': 4,
        }

        self.averages = []
        self._sharded_pub = []
        f32_rep, bf_g, sm_g = [], [], []
        rf, rb = [], []

        for name, p in replicated_params:
            block = next((int(part) for part in name.split('.') if part.isdecimal()), last_block / 2)
            w = float(1.0 - DEPTH_SLOPE * block / last_block)
            if name == 'value_embeds.3.weight':
                self.averages.append(torch.zeros((1,), device=device, dtype=torch.float32))
                continue
            if cut_symm is not None and p.ndim == 2 and p.shape[0] == 4096 and (name == 'lm_head.weight' or name in _tbl5_slot):
                p_sh = p[r0:r1]
                avg_sh = torch.zeros(p_sh.shape, device=device, dtype=torch.float32)
                self.averages.append(avg_sh)
                if p.dtype == torch.bfloat16:
                    bf_g.append((avg_sh, p_sh, p_sh.numel(), name))
                    rb.append((p_sh, avg_sh, p_sh.numel(), w))
                    slot = _tbl5_slot[name]
                    off_v4 = (slot * 4096 * 512 + r0 * 512) // 8
                    self._sharded_pub.append((p_sh, cut_symm.tbl5_mc, off_v4, (512 * 512) // 8))
                else:
                    f32_rep.append((avg_sh, p_sh, p_sh.numel(), 999))
                    rf.append((p_sh, avg_sh, p_sh.numel(), w))
                    off_v4 = (r0 * 512) // 4
                    self._sharded_pub.append((p_sh, cut_symm.lm_w_f32_mc, off_v4, (512 * 512) // 4))
            else:
                avg = torch.zeros(p.shape, device=device, dtype=torch.float32)
                self.averages.append(avg)
                if p.numel() <= 256:
                    sm_g.append((avg, p, p.numel()))
                elif p.dtype == torch.bfloat16:
                    bf_g.append((avg, p, p.numel(), name))
                else:
                    f32_rep.append((avg, p, p.numel(), 999))
                (rb if p.dtype == torch.bfloat16 else rf).append((p, avg, p.numel(), w))

        self.owned_masters = list(owned_masters)
        self.owned_avgs = []
        self.owned_attn_slices = []
        self.rebal_attn = (owned_attn_slices is not None)
        f32_attn = []
        if self.rebal_attn:
            for blk, is_vo, m_sl, w_blk in owned_attn_slices:
                avg_sl = torch.zeros(m_sl.shape, device=device, dtype=torch.float32)
                self.owned_attn_slices.append((blk, is_vo, m_sl, avg_sl, w_blk))
                f32_attn.append((avg_sl, m_sl, m_sl.numel(), blk))
            dummy_a0 = torch.zeros((1,), device=device, dtype=torch.float32)
            self.owned_avgs.append(dummy_a0)
            avg1 = torch.zeros(self.owned_masters[1].shape, device=device, dtype=torch.float32)
            self.averages.append(avg1)
            self.owned_avgs.append(avg1)
        else:
            for m in self.owned_masters:
                avg = torch.zeros(m.shape, device=device, dtype=torch.float32)
                self.averages.append(avg)
                self.owned_avgs.append(avg)

        # Sort f32_rep (blk=999) + f32_attn (descending blk!) so SKIP_FROM cleanly skips frozen attn slices!
        f32_all = sorted(f32_rep + f32_attn, key=lambda x: -x[3])
        self._f32_blks = [x[3] for x in f32_all]
        self.f32_avgs, self.f32_currs = tuple(x[0] for x in f32_all), tuple(x[1] for x in f32_all)
        self.f32_sizes = torch.tensor([x[2] for x in f32_all], device=device, dtype=torch.int64)
        self._f32_max_prefix = [max((x[2] for x in f32_all[:k]), default=1) for k in range(len(f32_all) + 1)]

        bf_ve1 = [x for x in bf_g if x[3] == "value_embeds.1.weight"]
        bf_other = [x for x in bf_g if x[3] != "value_embeds.1.weight"]
        bf_g = bf_other + bf_ve1
        self._bf_skip_ve1_from = len(bf_other) if bf_ve1 else 999
        self.bf_avgs, self.bf_currs = tuple(x[0] for x in bf_g), tuple(x[1] for x in bf_g)
        self.bf_sizes = torch.tensor([x[2] for x in bf_g], device=device, dtype=torch.int64)
        self.max_bf = max(x[2] for x in bf_g)
        self.max_bf_nove1 = max((x[2] for x in bf_other), default=1)
        self.sm_avgs, self.sm_currs = tuple(x[0] for x in sm_g), tuple(x[1] for x in sm_g)
        self.sm_sizes = torch.tensor([x[2] for x in sm_g], device=device, dtype=torch.int64)
        self.knot_scalars = torch.tensor([average_steps[s] for s in sorted(average_steps)], device=device, dtype=torch.float32)
        self.knot_idx = torch.zeros(1, device=device, dtype=torch.int32)
        self.send_bufs = [torch.empty_like(m) for m in owned_masters]
        self.qn_tmp = torch.empty((2048,), device=device, dtype=torch.float32)

        self.rep_f32_p, self.rep_f32_a = tuple(x[0] for x in rf), tuple(x[1] for x in rf)
        self.rep_f32_sz = torch.tensor([x[2] for x in rf], device=device, dtype=torch.int64)
        self.rep_f32_w = torch.tensor([x[3] for x in rf], device=device, dtype=torch.float32)
        self.rep_f32_max = max(x[2] for x in rf)
        self.rep_bf_p, self.rep_bf_a = tuple(x[0] for x in rb), tuple(x[1] for x in rb)
        self.rep_bf_sz = torch.tensor([x[2] for x in rb], device=device, dtype=torch.int64)
        self.rep_bf_w = torch.tensor([x[3] for x in rb], device=device, dtype=torch.float32)
        self.rep_bf_max = max(x[2] for x in rb)

    def _f32_live_count(self, frozen_max_blk: int) -> int:
        n = 0
        for b in self._f32_blks:
            if b > frozen_max_blk:
                n += 1
            else:
                break
        return n

    def warmup(self):
        d_f32_a = tuple(torch.zeros_like(t) for t in self.f32_avgs)
        d_bf_a = tuple(torch.zeros_like(t) for t in self.bf_avgs)
        d_sm_a = tuple(torch.zeros_like(t) for t in self.sm_avgs)
        d_idx = torch.zeros(1, device=self.device, dtype=torch.int32)
        for fmax in (-1, 1, 4):
            n_live = self._f32_live_count(fmax)
            if n_live > 0:
                sf = 999 if n_live == len(d_f32_a) else n_live
                _snapshot_lerp_kernel[(triton.cdiv(self._f32_max_prefix[n_live], 2048), n_live)](
                    d_f32_a, self.f32_currs, self.f32_sizes, len(d_f32_a), self.knot_scalars, d_idx, BLOCK=2048, SKIP_FROM=sf, num_warps=8)
        _snapshot_lerp_kernel[(triton.cdiv(self.max_bf, 2048), len(d_bf_a))](
            d_bf_a, self.bf_currs, self.bf_sizes, len(d_bf_a), self.knot_scalars, d_idx, BLOCK=2048, SKIP_FROM=999, num_warps=8)
        if self._bf_skip_ve1_from < len(d_bf_a):
            _snapshot_lerp_kernel[(triton.cdiv(self.max_bf_nove1, 2048), self._bf_skip_ve1_from)](
                d_bf_a, self.bf_currs, self.bf_sizes, len(d_bf_a), self.knot_scalars, d_idx, BLOCK=2048, SKIP_FROM=self._bf_skip_ve1_from, num_warps=8)
            fused_frz_ve1_step(torch.zeros_like(d_bf_a[-1]), self.bf_currs[-1], 0.5)
        _snapshot_lerp_small_kernel[(1,)](d_sm_a, self.sm_currs, self.sm_sizes, len(d_sm_a), self.knot_scalars, d_idx, num_warps=4)
        d_m0, d_m1 = torch.zeros_like(self.owned_masters[0]), torch.zeros_like(self.owned_masters[1])
        d_a0, d_a1 = torch.zeros_like(self.owned_masters[0]), torch.zeros_like(self.owned_avgs[1])
        d_s0, d_s1 = torch.empty_like(d_m0), torch.empty_like(d_m1)
        _end_merge_owned_kernel[(triton.cdiv(max(d_m0.numel(), d_m1.numel()), 2048), 2)](
            d_m0, d_a0, d_s0, d_m0.numel(), d_m1, d_a1, d_s1, d_m1.numel(),
            self.mlp_writer_off, self.w_rank, self.w_mlp_writer, BLOCK=2048, num_warps=8)
        _end_merge_owned_kernel[(triton.cdiv(d_m1.numel(), 2048), 2)](
            d_m0, d_m0, d_s0, 0, d_m1, d_a1, d_s1, d_m1.numel(),
            self.mlp_writer_off, self.w_rank, self.w_mlp_writer, BLOCK=2048, num_warps=8)
        d_rf = tuple(torch.zeros_like(p) for p in self.rep_f32_p)
        d_rb = tuple(torch.zeros_like(p) for p in self.rep_bf_p)
        _end_merge_replicated_kernel[(triton.cdiv(self.rep_f32_max, 2048), len(d_rf))](
            d_rf, tuple(torch.zeros_like(a) for a in self.rep_f32_a), self.rep_f32_sz, self.rep_f32_w,
            len(d_rf), IS_BF16=False, BLOCK=2048, num_warps=8)
        _end_merge_replicated_kernel[(triton.cdiv(self.rep_bf_max, 2048), len(d_rb))](
            d_rb, tuple(torch.zeros_like(a) for a in self.rep_bf_a), self.rep_bf_sz, self.rep_bf_w,
            len(d_rb), IS_BF16=True, BLOCK=2048, num_warps=8)
        # Warm single-pass fused MLP+QM & frz Triton kernels on dummy tensors (zero model mutation)
        d_qmr = torch.zeros((2048, 512), device=self.device, dtype=torch.float32)
        d_qmw = torch.zeros((512, 2048), device=self.device, dtype=torch.float32)
        d_qmc = torch.zeros((512, 2048), device=self.device, dtype=torch.float32)
        d_lr = torch.zeros((8,), device=self.device, dtype=torch.float32)
        d_g1 = torch.zeros((256,), device=self.device, dtype=torch.float32)
        fused_mlp_lerp_qm(d_qmr, d_qmr, d_qmw, d_qmw, self.qn_tmp, d_qmc, 0.5)
        fused_frz_step(d_lr, d_lr, d_lr, d_lr, d_g1, d_g1, 0.5, 2, True, (None, d_a1), (None, d_m1), d_qmr, d_qmw, self.qn_tmp, d_qmc)
        fused_frz_step(d_lr, d_lr, d_lr, d_lr, d_g1, d_g1, 0.5, 5, False, None, None)
        if self._sharded_pub:
            dummy_bf = torch.zeros((512, 512), device=self.device, dtype=torch.bfloat16)
            dummy_f32 = torch.zeros((512, 512), device=self.device, dtype=torch.float32)
            saved_ve3 = self.cut_symm.tbl5_views['3'].clone()
            saved_lm = self.cut_symm.lm_w_f32.clone()
            saved_ar = self.cut_symm.attn_recv[0, :2].clone()
            self.cut_symm.pool.barrier(channel=3)
            _mm_pub_f32_bf16_k[(16,)](dummy_bf, self.cut_symm.tbl5_mc, (1 * 4096 * 512 + self.rank * 512 * 512) // 8, (512 * 512) // 8, 16, 256, num_warps=8)
            _mm_pub_f32_bf16_k[(16,)](dummy_f32, self.cut_symm.lm_w_f32_mc, (self.rank * 512 * 512) // 4, (512 * 512) // 4, 16, 256, num_warps=8)
            if self.rank == 0:
                self.cut_symm.publish_attn_slice_f32(torch.zeros((2, 512, 512), device=self.device, dtype=torch.float32), self.cut_symm.attn_recv_mc_qk[0])
            self.cut_symm.pool.barrier(channel=3)
            self.cut_symm.tbl5_views['3'].copy_(saved_ve3)
            self.cut_symm.attn_recv[0, :2].copy_(saved_ar)
            self.cut_symm.lm_w_f32.copy_(saved_lm)
            del saved_ve3, saved_ar, saved_lm
        torch.cuda.synchronize()

    def record_knot(self, skip_owned: bool = False, alpha_val: float = None, frozen_max_blk: int = -1,
                    skip_ve1: bool = False, qm_c=None):
        n_live = self._f32_live_count(frozen_max_blk)
        if n_live > 0:
            sf = 999 if n_live == len(self.f32_avgs) else n_live
            _snapshot_lerp_kernel[(triton.cdiv(self._f32_max_prefix[n_live], 2048), n_live)](
                self.f32_avgs, self.f32_currs, self.f32_sizes, len(self.f32_avgs), self.knot_scalars, self.knot_idx, BLOCK=2048, SKIP_FROM=sf, num_warps=8)
        if not skip_owned:
            a1, m1, off = self.owned_avgs[1], self.owned_masters[1], self.mlp_writer_off
            fused_mlp_lerp_qm(a1[:off].view(2048, 512), m1[:off].view(2048, 512),
                              a1[off:].view(512, 2048), m1[off:].view(512, 2048),
                              self.qn_tmp, qm_c, float(alpha_val))
        if skip_ve1 and self._bf_skip_ve1_from < len(self.bf_avgs):
            _snapshot_lerp_kernel[(triton.cdiv(self.max_bf_nove1, 2048), self._bf_skip_ve1_from)](
                self.bf_avgs, self.bf_currs, self.bf_sizes, len(self.bf_avgs), self.knot_scalars, self.knot_idx, BLOCK=2048, SKIP_FROM=self._bf_skip_ve1_from, num_warps=8)
        else:
            _snapshot_lerp_kernel[(triton.cdiv(self.max_bf, 2048), len(self.bf_avgs))](
                self.bf_avgs, self.bf_currs, self.bf_sizes, len(self.bf_avgs), self.knot_scalars, self.knot_idx, BLOCK=2048, SKIP_FROM=999, num_warps=8)
        _snapshot_lerp_small_kernel[(1,)](self.sm_avgs, self.sm_currs, self.sm_sizes, len(self.sm_avgs), self.knot_scalars, self.knot_idx, num_warps=4)

    def end_merge_owned(self):
        (m0, m1), (a0, a1), (s0, s1) = self.owned_masters, self.owned_avgs, self.send_bufs
        if self.rebal_attn:
            _end_merge_owned_kernel[(triton.cdiv(m1.numel(), 2048), 2)](
                m0, m0, s0, 0, m1, a1, s1, m1.numel(),
                self.mlp_writer_off, self.w_rank, self.w_mlp_writer, BLOCK=2048, num_warps=8)
        else:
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
        if self._sharded_pub:
            self.cut_symm.pool.barrier(channel=3)
            for p_sh, mc_ptr, off_v4, n_v4 in self._sharded_pub:
                _mm_pub_f32_bf16_k[(16,)](p_sh, mc_ptr, off_v4, n_v4, 16, 256, num_warps=8)
            self.cut_symm.pool.barrier(channel=3)
