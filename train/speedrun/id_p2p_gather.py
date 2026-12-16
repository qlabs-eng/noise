import math
import torch
import torch.distributed as dist
import torch.distributed._symmetric_memory as symm_mem
import triton
import triton.language as tl
import polar_kernels
import cut_update_graph
import id_kernels
from attention_wire import _pick

_L2B1, _L2B2 = math.log2(0.7), math.log2(0.95)


@triton.jit
def _lexical_compact(Starts, Words, Sizes, V: tl.constexpr, N: tl.constexpr):
    step = tl.program_id(0)
    word = tl.arange(0, V)
    ptr = Starts + step * (V + 1) + word
    present = tl.load(ptr + 1) > tl.load(ptr)
    index = tl.cumsum(present.to(tl.int32), 0) - 1
    tl.store(Words + step * N + index, word, present)
    tl.store(Sizes + step, tl.sum(present.to(tl.int32), 0))


@triton.jit
def _lexical_publish(
    Source,
    Starts,
    Words,
    Sizes,
    Step,
    Send,
    N: tl.constexpr,
    FEATURES: tl.constexpr,
    BLOCK: tl.constexpr,
    K: tl.constexpr,
    SKIP_VE3: tl.constexpr,
):
    slot = tl.program_id(0)
    step = tl.load(Step).to(tl.int32)
    if slot < tl.load(Sizes + step):
        word = tl.load(Words + step * N + slot)
        first = tl.load(Starts + word)
        last = tl.load(Starts + word + 1)
        j = tl.program_id(1)
        if SKIP_VE3:
            j = tl.where(j == 1, 3, j)
        x = j * BLOCK + tl.arange(0, BLOCK)
        if last - first == 1:
            v0 = tl.load(Source + first.to(tl.int64) * FEATURES + x, eviction_policy='evict_first').to(tl.float32)
            tl.store(Send + word.to(tl.int64) * FEATURES + x, v0 * 32.0)
            return
        rows = tl.arange(0, K)
        total = tl.full((BLOCK,), 0, tl.float32)
        for i in range(first, last, K):
            pos = i + rows
            values = tl.load(Source + pos[:, None].to(tl.int64) * FEATURES + x[None, :], pos[:, None] < last, 0.0, eviction_policy='evict_first')
            total += tl.sum(values, 0)
        tl.store(Send + word.to(tl.int64) * FEATURES + x, total * 32.0)


def bind_value_row_owners(model, rates):
    """Bind per-rank value-table ownership slices and rates onto the Identity model."""
    blocks = tuple(model.ve)
    values = torch.stack([model.ve[i] for i in blocks], dim=1).contiguous()
    vocab = values.shape[0]
    model.owner_bank = values
    model.owner_stream = torch.cuda.Stream()
    model.owner_rates = rates
    model.owner_slice = slice(model.rank * (vocab // 8), (model.rank + 1) * (vocab // 8))
    model.owner_early_end = model.wte.numel() + model.lm_head.numel()
    model.owner_ve_start = model.flat_grad.numel() - values.numel()
    for k, block in enumerate(blocks):
        param = values[:, k]
        model.ve[block] = param
        _, grad, lr = model.adam[8 + k]
        model.adam[8 + k] = param, grad, lr


@triton.jit
def _mm_bf16_k(A, B, OFF: tl.constexpr, N: tl.constexpr, C: tl.constexpr, T: tl.constexpr, MODE: tl.constexpr):
    pid, ln, a, b = tl.program_id(0), tl.arange(0, T), A.to(tl.uint64), B.to(tl.uint64)
    for k in range(pid, N // T, C):
        i = (k * T + ln).to(tl.uint64)
        if MODE == 0:
            tl.inline_asm_elementwise(
                "{.reg .b32 r0,r1,r2,r3; multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {r0,r1,r2,r3},[$1]; st.global.v4.b32 [$2],{r0,r1,r2,r3}; mov.u32 $0,0;}",
                "=r,l,l",
                [a + (OFF + i) * 16, b + i * 16],
                tl.uint32,
                False,
                1,
            )
        elif MODE == 1:
            tl.inline_asm_elementwise(
                "{.reg .b32 x,y,z,w; ld.global.v4.b32 {x,y,z,w},[$1]; multimem.st.relaxed.sys.global.v4.f32 [$2],{x,y,z,w}; mov.u32 $0,0;}",
                "=r,l,l",
                [a + i * 16, b + (OFF + i) * 16],
                tl.uint32,
                False,
                1,
            )
        else:
            tl.inline_asm_elementwise(
                "{.reg .b32 r0,r1,r2,r3; multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {r0,r1,r2,r3},[$1]; multimem.st.relaxed.sys.global.v4.f32 [$1],{r0,r1,r2,r3}; mov.u32 $0,0;}",
                "=r,l",
                [a + (OFF + i) * 16],
                tl.uint32,
                False,
                1,
            )


@triton.jit
def _mm_f32_1040_k(Mc, Out):
    s, d = Mc.to(tl.uint64), Out.to(tl.uint64)
    l0 = tl.arange(0, 256).to(tl.uint64) * 16
    tl.inline_asm_elementwise(
        "{.reg .f32 r0,r1,r2,r3; multimem.ld_reduce.relaxed.sys.global.add.v4.f32 {r0,r1,r2,r3},[$1]; st.global.v4.f32 [$2],{r0,r1,r2,r3}; mov.u32 $0,0;}",
        "=r,l,l",
        [s + l0, d + l0],
        tl.uint32,
        False,
        1,
    )
    l1 = (256 + tl.arange(0, 4)).to(tl.uint64) * 16
    tl.inline_asm_elementwise(
        "{.reg .f32 r0,r1,r2,r3; multimem.ld_reduce.relaxed.sys.global.add.v4.f32 {r0,r1,r2,r3},[$1]; st.global.v4.f32 [$2],{r0,r1,r2,r3}; mov.u32 $0,0;}",
        "=r,l,l",
        [s + l1, d + l1],
        tl.uint32,
        False,
        1,
    )


@triton.jit
def _pack_present_bits_k(Starts, OutBits, ST_OFF: tl.constexpr, STRIDE: tl.constexpr):
    st, ow = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    b64 = tl.arange(0, 64)
    acc = tl.zeros((64,), dtype=tl.int32)
    base = st * 4097 + ow * 512
    for bit in tl.static_range(8):
        w = b64 * 8 + bit
        acc = acc | ((tl.load(Starts + base + w + 1) > tl.load(Starts + base + w)).to(tl.int32) << bit)
    tl.store(OutBits + (ow * STRIDE + (ST_OFF + st)) * 64 + b64, acc.to(tl.uint8))


@triton.jit
def _unpack_masks_p2p_k(Srcs, Masks, RANK: tl.constexpr, ST_OFF: tl.constexpr, STRIDE: tl.constexpr):
    st, w = tl.program_id(0).to(tl.int64), tl.arange(0, 512)
    off = (RANK * STRIDE + (ST_OFF + st)) * 64 + (w >> 3)
    bit = w & 7
    mask = tl.zeros((512,), dtype=tl.int32)
    for r in tl.static_range(8):
        mask = mask | (((tl.load(Srcs[r] + off).to(tl.int32) >> bit) & 1) << r)
    tl.store(Masks + st * 512 + w, mask.to(tl.uint8))


class LexicalExchange:
    def __init__(self, model, p2p_group):
        self.rank, dev = model.rank, model.device
        self.send = symm_mem.empty((8, 512, 2048), dtype=torch.float16, device=dev)
        self.p2p_pool = symm_mem.rendezvous(self.send, group=p2p_group)
        self.p2p_src = tuple(self.p2p_pool.get_buffer(r, (8, 512, 2048), torch.float16) for r in range(8))
        n_nar = len(model.lexical_plan[1])
        self.stride = max(n_nar, len(model.wide_lexical_plan[1]) if hasattr(model, "wide_lexical_plan") else 0)
        self.plan_sym = symm_mem.empty((8, self.stride, 64), dtype=torch.uint8, device=dev)
        self.plan_pool = symm_mem.rendezvous(self.plan_sym, group=p2p_group)
        self.plan_src = tuple(self.plan_pool.get_buffer(r, (8, self.stride, 64), torch.uint8) for r in range(8))
        self.plan = (
            torch.empty((n_nar, 2048), device=dev, dtype=torch.int32),
            torch.empty((n_nar,), device=dev, dtype=torch.int32),
            torch.empty((n_nar, 512), device=dev, dtype=torch.uint8),
        )
        self.bind_range(model.lexical_plan[1], self.plan, 0, 2048)
        self.wide_plan = None
        if hasattr(model, "wide_lexical_plan"):
            n_w = len(model.wide_lexical_plan[1])
            self.wide_plan = (
                torch.empty((n_w, 4096), device=dev, dtype=torch.int32),
                torch.empty((n_w,), device=dev, dtype=torch.int32),
                torch.empty((n_w, 512), device=dev, dtype=torch.uint8),
            )
            self.bind_range(model.wide_lexical_plan[1], self.wide_plan, 0, 4096)

    def prep_local(self, starts, plan, st_off: int, n_tok: int):
        steps = len(starts)
        _lexical_compact[(steps,)](starts, plan[0][st_off:], plan[1][st_off:], 4096, n_tok, num_warps=8)
        _pack_present_bits_k[(steps, 8)](starts, self.plan_sym, ST_OFF=st_off, STRIDE=self.stride, num_warps=4)

    def finish_masks(self, plan, st_off: int, steps: int):
        self.plan_pool.barrier(channel=0)
        _unpack_masks_p2p_k[(steps,)](
            self.plan_src, plan[2][st_off:], RANK=self.rank, ST_OFF=st_off, STRIDE=self.stride, num_warps=4
        )

    def bind_range(self, starts, plan, st_off: int, n_tok: int):
        self.prep_local(starts, plan, st_off, n_tok)
        self.finish_masks(plan, st_off, len(starts))

    def prep_wide_local(self, wide_starts):
        if wide_starts is not None and self.wide_plan is not None:
            self.prep_local(wide_starts, self.wide_plan, 0, 4096)

    def finish_wide_masks(self):
        if self.wide_plan is not None:
            self.finish_masks(self.wide_plan, 0, len(self.wide_plan[1]))


@triton.jit
def _p2p_ar_coeffs_k(Ss, Coeffs, Bias, Previous, V: tl.constexpr, GAIN: tl.constexpr, TR: tl.constexpr):
    r, c = tl.program_id(0).to(tl.int64), tl.arange(0, 512)
    base = r * 1027
    od, ob = base + c, base + 512 + c
    mu = tl.zeros((512,), dtype=tl.float32)
    bm = tl.zeros((512,), dtype=tl.float32)
    tot = tl.full((), 0.0, dtype=tl.float32)
    bt = tl.full((), 0.0, dtype=tl.float32)
    cr = tl.full((), 0.0, dtype=tl.float32)
    for k in tl.static_range(8):
        sk = Ss[k]
        mu += tl.load(sk + od)
        bm += tl.load(sk + ob)
        tot += tl.load(sk + base + 1024)
        bt += tl.load(sk + base + 1025)
        cr += tl.load(sk + base + 1026)
    mu *= 1.0 / V
    bm *= 1.0 / V
    msq, bsq, mb = tl.sum(mu * mu, 0), tl.sum(bm * bm, 0), tl.sum(mu * bm, 0)
    c2, b2, cb = tl.maximum(tot - V * msq, 0.0), tl.maximum(bt - V * bsq, 0.0), cr - V * mb
    s = tl.sqrt(tot / tl.maximum(tot + (GAIN * GAIN - 1.0) * (V * msq), 1.0e-30))
    en = (s * s) * c2
    b = tl.sqrt(en / tl.maximum(b2, 1.0e-30))
    sc = tl.sqrt(en / tl.maximum((1.0 + TR * TR) * en + (2.0 * TR) * s * b * cb, 1.0e-30))
    al, be = sc * s, sc * TR * b
    tl.store(Coeffs + r * 2, al)
    tl.store(Coeffs + r * 2 + 1, be)
    past = tl.load(Previous + r * 512 + c)
    tl.store(Previous + r * 512 + c, mu)
    lead = mu + (0.25) * (mu - past)
    dc_gain = GAIN * s * tl.sqrt(msq / tl.maximum(tl.sum(lead * lead, 0), 1.0e-30))
    bias = dc_gain * lead - al * mu - be * bm
    tl.store(Bias + r * 512 + c, bias)


@triton.jit
def _p2p_recv_adam_k(
    Ss,
    Masks,
    LStep,
    Ms,
    Vs,
    Rates,
    AStep,
    Delta,
    Vals,
    OB_MC,
    RANK: tl.constexpr,
    SHARD: tl.constexpr,
    C_PER_J: tl.constexpr,
    INV_N: tl.constexpr,
    SHAPING: tl.constexpr,
    L2B1: tl.constexpr,
    L2B2: tl.constexpr,
    SKIP_VE3: tl.constexpr,
):
    pid, j = tl.program_id(0).to(tl.int64), tl.program_id(1)
    if SKIP_VE3:
        j = tl.where(j == 1, 3, j)
    j64, col = j.to(tl.int64), tl.arange(0, 512).to(tl.int64)
    v8 = tl.arange(0, 64).to(tl.int64)
    ls = tl.load(LStep).to(tl.int32)
    t = tl.load(AStep).to(tl.float32) + 1.0
    t = tl.minimum(t, 0.5 * (t + 100.0))
    c1, isc2 = 1.0 - tl.exp2(t * L2B1), tl.rsqrt(1.0 - tl.exp2(t * L2B2))
    rate_c1 = tl.load(Rates + ls) / c1
    mp, vp = _pick(Ms, j), _pick(Vs, j)
    ob_u64 = OB_MC.to(tl.uint64)
    base_v4 = RANK * 131072
    for w in range(pid, SHARD, C_PER_J):
        mask = tl.load(Masks + ls.to(tl.int64) * SHARD + w).to(tl.int32)
        tot = tl.zeros((512,), dtype=tl.float32)
        os_ = ((RANK * SHARD + w) * 4 + j64) * 512 + col
        for k in tl.static_range(8):
            if (mask & (1 << k)) != 0:
                tot += tl.load(Ss[k] + os_, eviction_policy="evict_first").to(tl.float32)
        g = ((tot.to(tl.float16).to(tl.float32) * 0.03125) * INV_N).to(tl.bfloat16).to(tl.float32)
        mo = w * 512 + col
        mn = 0.7 * tl.load(mp + mo) + 0.3 * g
        vn = 0.95 * tl.load(vp + mo) + 0.05 * (g * g)
        dl = rate_c1 * mn / (tl.sqrt(vn) * isc2 + 1.0e-8)
        tl.store(mp + mo, mn)
        tl.store(vp + mo, vn)
        if SHAPING:
            tl.store(Delta + (j64 * SHARD + w) * 512 + col, dl)
        else:
            vo = (w * 4 + j64) * 512 + col
            p = tl.load(Vals + vo, eviction_policy="evict_first").to(tl.float32) - dl
            w0, w1, w2, w3 = cut_update_graph._pack_f32_1d_to_v4_bf16(p, 64)
            dst = ob_u64 + ((base_v4 + (w * 4 + j64) * 64 + v8).to(tl.uint64)) * 16
            tl.inline_asm_elementwise(
                "{multimem.st.relaxed.sys.global.v4.f32 [$1], {$2,$3,$4,$5}; mov.u32 $0, 0;}",
                "=r,l,r,r,r,r",
                [dst, w0, w1, w2, w3],
                dtype=tl.uint32,
                is_pure=False,
                pack=1,
            )


@triton.jit
def _stats_part_k(Delta, Sent, Part, SHARD: tl.constexpr):
    bid, j = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    jp, col = j ^ 2, tl.arange(0, 512)
    sd = tl.zeros((512,), dtype=tl.float32)
    sb = tl.zeros((512,), dtype=tl.float32)
    qd = tl.full((), 0.0, dtype=tl.float32)
    qb = tl.full((), 0.0, dtype=tl.float32)
    cr = tl.full((), 0.0, dtype=tl.float32)
    for dr in tl.static_range(4):
        rows = bid * 16 + dr * 4 + tl.arange(0, 4)
        d = tl.load(Delta + (j * SHARD + rows[:, None]) * 512 + col[None, :])
        b = tl.load(Sent + (jp * SHARD + rows[:, None]) * 512 + col[None, :])
        sd += tl.sum(d, 0)
        sb += tl.sum(b, 0)
        qd += tl.sum(tl.sum(d * d, 1), 0)
        qb += tl.sum(tl.sum(b * b, 1), 0)
        cr += tl.sum(tl.sum(d * b, 1), 0)
    dst = Part + (j * 32 + bid) * 1027
    tl.store(dst + col, sd)
    tl.store(dst + 512 + col, sb)
    tl.store(dst + 1024, qd)
    tl.store(dst + 1025, qb)
    tl.store(dst + 1026, cr)


@triton.jit
def _stats_fin_k(Part, Staged):
    j, c = tl.program_id(0).to(tl.int64), tl.arange(0, 1024)
    acc = tl.zeros((1024,), dtype=tl.float32)
    t0 = tl.full((), 0.0, dtype=tl.float32)
    t1 = tl.full((), 0.0, dtype=tl.float32)
    t2 = tl.full((), 0.0, dtype=tl.float32)
    base = Part + j * (32 * 1027)
    for k in tl.static_range(32):
        row = base + k * 1027
        acc += tl.load(row + c)
        t0 += tl.load(row + 1024)
        t1 += tl.load(row + 1025)
        t2 += tl.load(row + 1026)
    dst = Staged + j * 1027
    tl.store(dst + c, acc)
    tl.store(dst + 1024, t0)
    tl.store(dst + 1025, t1)
    tl.store(dst + 1026, t2)


@triton.jit
def _owner_apply_mm_k(Vals, Delta, Sent, Coeffs, Bias, OB_MC, RANK: tl.constexpr, SHARD: tl.constexpr, C_PER_J: tl.constexpr, SKIP_VE3: tl.constexpr):
    pid, j = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    if SKIP_VE3:
        j = tl.where(j == 1, 3, j)
    cols = tl.arange(0, 512).to(tl.int64)
    v8 = tl.arange(0, 64).to(tl.int64)
    al, be, bi = tl.load(Coeffs + j * 2), tl.load(Coeffs + j * 2 + 1), tl.load(Bias + j * 512 + cols)
    ob_u64 = OB_MC.to(tl.uint64)
    base_v4 = RANK * 131072
    for bid in range(pid, SHARD // 4, C_PER_J):
        rows = bid * 4 + tl.arange(0, 4).to(tl.int64)
        d = tl.load(Delta + (j * SHARD + rows[:, None]) * 512 + cols[None, :], eviction_policy="evict_first")
        b = tl.load(Sent + ((j ^ 2) * SHARD + rows[:, None]) * 512 + cols[None, :], eviction_policy="evict_first")
        vo = (rows[:, None] * 4 + j) * 512 + cols[None, :]
        v = tl.load(Vals + vo, eviction_policy="evict_first").to(tl.float32)
        vn = v - (al * d + be * b + bi[None, :])
        w0, w1, w2, w3 = cut_update_graph._pack_f32_1d_to_v4_bf16(tl.reshape(vn, (2048,)), 256)
        dst = ob_u64 + ((base_v4 + (rows[:, None] * 4 + j) * 64 + v8[None, :]).to(tl.uint64)) * 16
        tl.inline_asm_elementwise(
            "{multimem.st.relaxed.sys.global.v4.f32 [$1], {$2,$3,$4,$5}; mov.u32 $0, 0;}",
            "=r,l,r,r,r,r",
            [tl.reshape(dst, (256,)), w0, w1, w2, w3],
            dtype=tl.uint32,
            is_pure=False,
            pack=1,
        )


@triton.jit
def _id_anorm_k(M, PS, Out, N: tl.constexpr, NP: tl.constexpr, BLK: tl.constexpr):
    bid, b = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    inv = 1.0 / (1.1 * tl.sqrt(tl.sum(tl.load(PS + b * NP + tl.arange(0, NP)), 0)) + 1e-6)
    offs = b * (512 * N) + bid * BLK + tl.arange(0, BLK)
    tl.store(Out + offs, (tl.load(M + offs, eviction_policy="evict_first").to(tl.float32) * (inv * (1.0 / 256.0))).to(tl.float16))


ID_READER_RADIAL_ALPHA = 0.5773502691896258


@triton.jit
def _id_reader_coef_reduce_k(PartDot, Coef, PS0, ALPHA: tl.constexpr, BC: tl.constexpr):
    pid = tl.program_id(0).to(tl.int64)
    cols = pid * BC + tl.arange(0, BC).to(tl.int64)
    rr = tl.zeros((BC,), dtype=tl.float32)
    rm = tl.zeros((BC,), dtype=tl.float32)
    mm = tl.zeros((BC,), dtype=tl.float32)
    for p in range(32):
        base = p * 6144 + cols
        rr += tl.load(PartDot + base)
        rm += tl.load(PartDot + base + 2048)
        mm += tl.load(PartDot + base + 4096)
    denom = tl.maximum(rr, 1.0e-20)
    coef = ((ALPHA - 1.0) * rm) / denom
    new_sq = tl.maximum(mm + ((ALPHA * ALPHA - 1.0) * (rm * rm)) / denom, 0.0)
    tl.store(Coef + cols, coef)
    tl.store(PS0 + pid, tl.sum(new_sq, axis=0))


@triton.jit
def _id_anorm_wide_hermite_k(
    M, Wbf, Coef, PS0, PS, Out,
    NP: tl.constexpr, NP0: tl.constexpr, BC: tl.constexpr, BR: tl.constexpr,
):
    pid = tl.program_id(0)
    b = tl.program_id(1)
    col_blk = pid & 31
    row_blk = pid >> 5
    cols = col_blk * BC + tl.arange(0, BC)
    r_start = row_blk * 64
    if b == 0:
        inv = 1.0 / (1.1 * tl.sqrt(tl.sum(tl.load(PS0 + tl.arange(0, NP0)), 0)) + 1e-6)
        c = tl.load(Coef + cols)[None, :]
        for dr in range(0, 64, BR):
            rows = r_start + dr + tl.arange(0, BR)
            offs = rows[:, None] * 2048 + cols[None, :]
            m = tl.load(M + offs, eviction_policy="evict_first").to(tl.float32) * (1.0 / 256.0)
            r = tl.load(Wbf + offs).to(tl.float32)
            tl.store(Out + offs, ((m + c * r) * inv).to(tl.float16))
    else:
        inv_s = (1.0 / (1.1 * tl.sqrt(tl.sum(tl.load(PS + NP + tl.arange(0, NP)), 0)) + 1e-6)) * (1.0 / 256.0)
        for dr in range(0, 64, BR):
            rows = r_start + dr + tl.arange(0, BR)
            offs = 1048576 + rows[:, None] * 2048 + cols[None, :]
            m = tl.load(M + offs, eviction_policy="evict_first").to(tl.float32)
            tl.store(Out + offs, (m * inv_s).to(tl.float16))


@triton.jit
def _id_again_k(PC, E, CS, N: tl.constexpr, NP: tl.constexpr):
    b, col = tl.program_id(0).to(tl.int64), tl.arange(0, N)
    acc = tl.zeros((N,), dtype=tl.float32)
    base = PC + b * (NP * N)
    for r in tl.static_range(NP):
        acc += tl.load(base + r * N + col)
    lm = acc * (1.0 / 512.0)
    e = tl.load(E + b * N + col)
    en = e + 0.1 * (lm - e)
    tl.store(E + b * N + col, en)
    gn = tl.rsqrt(tl.maximum(en, 1e-10))
    un = tl.sqrt(tl.sum(lm, 0) * 512.0)
    gnn = tl.maximum(tl.sqrt(tl.sum(lm * gn * gn, 0) * 512.0), 1e-10)
    tl.store(CS + b * N + col, gn * (un / gnn))


@triton.jit
def _id_aprep_mm_persist_k(
    G_MC, F, S, M, PS, St, S8Ptr, Wbf, PartDot,
    OFF_V4: tl.constexpr, INV_N: tl.constexpr, WIDE: tl.constexpr,
    N: tl.constexpr, BR: tl.constexpr, NP: tl.constexpr, C_PER_B: tl.constexpr,
    B0: tl.constexpr = -1, B1: tl.constexpr = -1, B2: tl.constexpr = -1,
    G_STRIDE: tl.constexpr = 4, G_SLOT: tl.constexpr = 0,
    SCALE_B: tl.constexpr = -1, RANK_IDX: tl.constexpr = 0,
    HAS_HERMITE: tl.constexpr = False,
):
    pid, b = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    st = tl.load(St).to(tl.float32)
    beta = 0.85 + 0.08 * tl.minimum((st + 0.5 if WIDE else st) * (1.0 / 368.0), 1.0)
    N8: tl.constexpr = N // 8
    v8 = tl.arange(0, N8).to(tl.int64)
    cols = tl.arange(0, N).to(tl.int64)
    if B0 >= 0:
        blk = tl.where(b == 0, B0, tl.where(b == 1, B1, B2)).to(tl.int64)
        mat_off_v4 = (blk * G_STRIDE + G_SLOT) * (512 * N8)
    else:
        mat_off_v4 = OFF_V4 + b * (512 * N8)
    g_scale = INV_N
    if SCALE_B >= 0:
        if b == SCALE_B:
            g_scale = INV_N * tl.load(S8Ptr + RANK_IDX).to(tl.float32)
    if HAS_HERMITE:
        rr_acc = tl.zeros((BR, N), dtype=tl.float32)
        rm_acc = tl.zeros((BR, N), dtype=tl.float32)
        mm_acc = tl.zeros((BR, N), dtype=tl.float32)
    for bid in range(pid, NP, C_PER_B):
        rows = bid * BR + tl.arange(0, BR).to(tl.int64)
        g_base = G_MC.to(tl.uint64) + ((mat_off_v4 + rows[:, None] * N8 + v8[None, :]).to(tl.uint64)) * 16
        r0, r1, r2, r3 = tl.inline_asm_elementwise(
            "{multimem.ld_reduce.relaxed.sys.global.add.acc::f32.v4.bf16x2 {$0,$1,$2,$3}, [$4];}",
            "=r,=r,=r,=r,l", [g_base],
            dtype=(tl.uint32, tl.uint32, tl.uint32, tl.uint32), is_pure=False, pack=1)
        g = cut_update_graph._unpack_v4_bf16_to_f32_1d(
            tl.reshape(r0, (BR * N8,)), tl.reshape(r1, (BR * N8,)),
            tl.reshape(r2, (BR * N8,)), tl.reshape(r3, (BR * N8,)), BR * N)
        g = tl.reshape(g, (BR, N)) * g_scale
        off = b * (512 * N) + rows[:, None] * N + cols[None, :]
        f, sl = (tl.load(F + off).to(tl.float32) * (1.0 / 256.0)), (tl.load(S + off).to(tl.float32) * (1.0 / 256.0))
        fn, sn = f + (1.0 - beta) * (g - f), sl + 0.02 * (g - sl)
        x = g + beta * (fn - g)
        tl.store(F + off, fn * 256.0)
        tl.store(S + off, sn * 256.0)
        packed = (x * 256.0).to(tl.float16)
        tl.store(M + off, packed)
        x = packed.to(tl.float32) * (1.0 / 256.0)
        if HAS_HERMITE:
            if b == 0:
                r_w = tl.load(Wbf + off).to(tl.float32)
                rr_acc += r_w * r_w
                rm_acc += r_w * x
                mm_acc += x * x
            else:
                tl.store(PS + b * NP + bid, tl.sum(tl.sum(x * x, 1), 0))
        else:
            tl.store(PS + b * NP + bid, tl.sum(tl.sum(x * x, 1), 0))
    if HAS_HERMITE:
        if b == 0:
            pbase = pid * (3 * N) + cols
            tl.store(PartDot + pbase, tl.sum(rr_acc, axis=0))
            tl.store(PartDot + pbase + N, tl.sum(rm_acc, axis=0))
            tl.store(PartDot + pbase + 2 * N, tl.sum(mm_acc, axis=0))


@triton.jit
def _id_astep_mm_persist_k(
    P, CS, W, S, OUT_MC, St, Rt,
    OFF_V4: tl.constexpr, LRS: tl.constexpr, WIDE: tl.constexpr,
    N: tl.constexpr, BR: tl.constexpr, NP: tl.constexpr, C_PER_B: tl.constexpr,
    B0: tl.constexpr = -1, B1: tl.constexpr = -1, B2: tl.constexpr = -1,
    O_STRIDE: tl.constexpr = 4, O_SLOT: tl.constexpr = 0,
):
    pid, b = tl.program_id(0).to(tl.int64), tl.program_id(1).to(tl.int64)
    st = tl.load(St).to(tl.float32)
    eff = st + 0.5 if WIDE else st
    lr = (0.04 * LRS) * (0.85 + 0.15 * tl.minimum((255.0 - eff) * (1.0 / 90.0), 1.0)) * tl.load(Rt + b)
    cols = tl.arange(0, N).to(tl.int64)
    sc = tl.load(CS + b * N + cols)
    N8: tl.constexpr = N // 8
    v8 = tl.arange(0, N8).to(tl.int64)
    if B0 >= 0:
        blk = tl.where(b == 0, B0, tl.where(b == 1, B1, B2)).to(tl.int64)
        mat_off_v4 = (blk * O_STRIDE + O_SLOT) * (512 * N8)
    else:
        mat_off_v4 = OFF_V4 + b * (512 * N8)
    for bid in range(pid, NP, C_PER_B):
        rows = bid * BR + tl.arange(0, BR).to(tl.int64)
        off = b * (512 * N) + rows[:, None] * N + cols[None, :]
        u = tl.load(P + off, eviction_policy="evict_first").to(tl.float32)
        w, sl = tl.load(W + off), (tl.load(S + off).to(tl.float32) * (1.0 / 256.0))
        wn = w - lr * (u * sc[None, :] + tl.where(sl * w >= 0.0, w * 0.09, 0.0))
        tl.store(W + off, wn)
        w0, w1, w2, w3 = cut_update_graph._pack_f32_1d_to_v4_bf16(tl.reshape(wn, (BR * N,)), BR * N8)
        out_base = OUT_MC.to(tl.uint64) + ((mat_off_v4 + rows[:, None] * N8 + v8[None, :]).to(tl.uint64)) * 16
        tl.inline_asm_elementwise(
            "{multimem.st.relaxed.sys.global.v4.f32 [$1], {$2,$3,$4,$5}; mov.u32 $0, 0;}",
            "=r,l,r,r,r,r",
            [tl.reshape(out_base, (BR * N8,)), w0, w1, w2, w3],
            dtype=tl.uint32, is_pure=False, pack=1)


class OwnerStatsP2P:
    def __init__(self, dev, grp):
        self.stats_staged = symm_mem.empty((4, 1027), dtype=torch.float32, device=dev)
        self.stats_pool = symm_mem.rendezvous(self.stats_staged, group=grp)
        self.stats_src = tuple(self.stats_pool.get_buffer(r, (4, 1027), torch.float32) for r in range(8))
        em = lambda s, dt=torch.float32: torch.empty(s, dtype=dt, device=dev)
        self.dc_previous = torch.zeros((4, 512), device=dev, dtype=torch.float32)
        self.coeffs, self.bias, self.delta, self.tmp, self.sent, self.part = (
            em((4, 2)),
            em((4, 512)),
            em((4, 512, 512)),
            em((4, 512, 256)),
            em((4, 512, 512)),
            em((4, 32, 1027)),
        )
        self.pub = em((512, 4, 512), torch.bfloat16)
        self.sq_s = [em((4, 512, 512), torch.float16) for _ in range(6)] + [
            em((4, 512, 512), torch.float16),
            em((4, 128)),
            em((4, 8, 512)),
            em((4, 512)),
            em((4, 512, 512), torch.bfloat16),
        ]
        self.w_s = (
            [em((2, 512, 512), torch.float16) for _ in range(5)]
            + [em((2, 512, 2048), torch.float16) for _ in range(3)]
            + [em((2, 512, 2048), torch.float16), em((2, 512)), em((2, 4, 2048)), em((2, 2048)), em((2, 512, 2048), torch.bfloat16)]
        )
        self.w_part_dot = em((32, 3, 2048))
        self.w_coef = em((2048,))
        self.w_ps0 = em((32,))
        szs = (
            8 * 4 * 512 * 512,
            8 * 4 * 512 * 512,
            8 * 3 * 512 * 512,
            8 * 2 * 512 * 2048,
            16 * 512 * 2048,
            4096 * 4 * 512,
            2 * 4096 * 512,
            8192,
            4096 * 512,
            4096 * 512,
            4096 * 2,
            4096 * 2,
            4096 * 512 * 2,
        )
        self.slab = symm_mem.empty((sum(szs),), dtype=torch.bfloat16, device=dev)
        self.slab.zero_()
        self.mm_pool = symm_mem.rendezvous(self.slab, group=grp)
        mc = self.mm_pool.multicast_ptr
        if not mc:
            raise RuntimeError("NVSwitch multicast (cuMulticast) is required for Identity symmetric-memory collectives")
        o = 0
        bs = []
        ms = []
        for sz in szs:
            bs.append(self.slab[o : o + sz])
            ms.append(mc + o * 2)
            o += sz
        self.sq_grad, self.sqg_mc = bs[0].view(8, 4, 512, 512), ms[0]
        self.square_bf, self.sqbf_mc = bs[1].view(8, 4, 512, 512), ms[1]
        self.square_bf_plain, self.sqbfp_mc = bs[2].view(8, 3, 512, 512), ms[2]
        self.wide_grad, self.wg_mc = bs[3].view(8, 2, 512, 2048), ms[3]
        self.wide_bf, self.wbf_mc = bs[4].view(16, 512, 2048), ms[4]
        self.owner_bank, self.ob_mc = bs[5].view(4096, 4, 512), ms[5]
        self.early_wire, self.ew_mc = bs[6], ms[6]
        self.small_sym, self.sm_mc = bs[7].view(torch.float32), ms[7]
        self.common_sym = self.small_sym[1088 : 1088 + 1536].view(3, 512)
        self.common_mc = ms[7] + 1088 * 4
        self.wte_sym, self.wte_mc = bs[8].view(4096, 512), ms[8]
        self.lm_t_bf_sym, self.lm_t_bf_mc = bs[9].view(4096, 512), ms[9]
        self.lm_msq_sym, self.lm_msq_mc = bs[10].view(torch.float32), ms[10]
        self.v1_mean_sym, self.v1_mean_mc = bs[11].view(torch.float32), ms[11]
        self.lm_t_f32_sym, self.lm_t_f32_mc = bs[12].view(torch.float32).view(4096, 512), ms[12]
        self.lm_g_shard_bf = em((512, 512), torch.bfloat16)
        self.proj_shard_bf = em((512, 512), torch.bfloat16)
        self.s0_hs_buf = em((512, 512), torch.float32)
        self.s0_delta_common = em((512,), torch.float32)
        self.s0_part_common = em((32, 3, 512), torch.float32)
        off_wg = szs[0] + szs[1] + szs[2]
        n_b2_bf = 3 * 4 * 512 * 512 * 2
        self.local_b2_f32 = self.slab[off_wg : off_wg + n_b2_bf].view(torch.float32).view(3, 4, 512, 512)
        self.rank2_b2_f32 = self.mm_pool.get_buffer(2, (sum(szs),), torch.bfloat16)[off_wg : off_wg + n_b2_bf].view(torch.float32).view(3, 4, 512, 512)
        n_mig_bf = 10 * 512 * 512 * 2
        self.sq_mig_peers = tuple(
            self.mm_pool.get_buffer(r, (sum(szs),), torch.bfloat16)[off_wg : off_wg + n_mig_bf].view(torch.float32).view(10, 512, 512)
            for r in range(8)
        )
        self.sq_mig_local = self.sq_mig_peers[dist.get_rank(grp)]
        self.local_b2_lane = self.slab[:4096].view(torch.float32).view(4, 1, 512)
        self.rank2_b2_lane = self.mm_pool.get_buffer(2, (sum(szs),), torch.bfloat16)[:4096].view(torch.float32).view(4, 1, 512)
        self.lm_share_f32 = self.slab[:4096 * 512 * 2].view(torch.float32).view(4096, 512)

    def bind_model(self, m):
        for k in ("square_bf", "square_bf_plain", "wide_bf", "owner_bank"):
            t = getattr(self, k)
            t.copy_(getattr(m, k))
            setattr(m, k, t)
        self.wte_sym.copy_(m.wte)
        m.wte = self.wte_sym
        _, wg, wlr = m.adam[0]
        m.adam[0] = (m.wte, wg, wlr)
        self.lm_t_bf_sym.copy_(m.lm_head_t_bf)
        m.lm_head_t_bf = self.lm_t_bf_sym
        self.lm_msq_sym.copy_(m.lm_msq)
        m.lm_msq = self.lm_msq_sym
        self.v1_mean_sym.copy_(m.v1_mean)
        m.v1_mean = self.v1_mean_sym
        self.lm_t_f32_sym.copy_(m.lm_head_t_f32)
        m.lm_head_t_f32 = self.lm_t_f32_sym
        for k, b in enumerate(tuple(m.ve)):
            p = self.owner_bank[:, k]
            m.ve[b] = p
            _, g, lr = m.adam[8 + k]
            m.adam[8 + k] = (p, g, lr)
        m.owner_early_wire = self.early_wire
        assert m.owner_ve_start - m.owner_early_end == 1040

    def barrier_and_coeffs(self, vocab: int, gain: float, transfer: float):
        self.stats_pool.barrier(channel=0)
        _p2p_ar_coeffs_k[(4,)](self.stats_src, self.coeffs, self.bias, self.dc_previous, V=vocab, GAIN=gain, TR=transfer, num_warps=4)
        return self.coeffs, self.bias


def pair_axis_update(frames, start):
    gram = torch.bmm(frames.transpose(1, 2), frames)
    gram = gram / gram.diagonal(dim1=1, dim2=2).sum(-1)[:, None, None].clamp_min(1e-20)
    joint = gram[:2] + gram[2:]
    basis = start
    for _ in range(2):
        moved = torch.bmm(joint, basis)
        chol = torch.linalg.cholesky_ex(torch.bmm(moved.mT, moved), check_errors=False)[0]
        basis = torch.linalg.solve_triangular(chol, moved.mT, upper=False).mT.contiguous()
    return basis


def precompute_frame_mat(model, reduced: bool):
    if 3 in model.retired:
        frames = model.square_bf[1::4, 3].float()
        pm = torch.bmm(frames, model.pair_axis[:1].expand(2, -1, -1))
        return pm, torch.cat((pm[1:], pm[:1]), dim=0).transpose(1, 2).contiguous()
    frames = model.square_bf[1::2, 3].float()
    if reduced:
        pm = torch.bmm(frames, model.pair_axis.repeat(2, 1, 1))
        return pm, torch.cat((pm[2:], pm[:2]), dim=0).transpose(1, 2).contiguous()
    return torch.bmm(frames, torch.cat((frames[2:], frames[:2]), dim=0).transpose(1, 2)), None


def _bind_narrow_slice(m, il, s0: int, s1: int):
    for dst, src in zip(m.lexical_plan, il.make_plan(m.rows[s0:s1, m.rank, :2048])):
        dst[s0:s1].copy_(src)


def capture_init_graphs(m, side, il, prep_stream):
    n_tot = len(m.rows)
    npfx = 4
    m.pair_axis_cur.copy_(m.square_bf[1::2, 3])
    with torch.cuda.stream(m.owner_stream):
        for _ in range(2):
            m.pair_axis.copy_(pair_axis_update(m.pair_axis_cur, m.pair_axis))
    torch.cuda.synchronize()
    pa_g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(pa_g, stream=m.owner_stream):
        m.pair_axis.copy_(pair_axis_update(m.pair_axis_cur, m.pair_axis))
    with torch.cuda.stream(m.owner_stream):
        pa_g.replay()

    nmid = 32
    def _do_pfx():
        m.pair_axis_cur.copy_(m.square_bf[1::2, 3])
        _bind_narrow_slice(m, il, 0, npfx)
        m.lexical_peers.bind_range(m.lexical_plan[1][:npfx], m.lexical_peers.plan, 0, 2048)
        m.lexical_peers.send.zero_()

    def _do_tail_prep_early():
        _bind_narrow_slice(m, il, npfx, nmid)
        m.lexical_peers.prep_local(m.lexical_plan[1][npfx:nmid], m.lexical_peers.plan, npfx, 2048)
        m.pair_axis.copy_(pair_axis_update(m.pair_axis_cur, m.pair_axis))

    def _do_tail_fin_early():
        m.lexical_peers.finish_masks(m.lexical_peers.plan, npfx, nmid - npfx)

    def _do_tail_prep_late():
        import identity_batches
        narrow = m.rows[nmid:]
        max_ew = min(160 - len(narrow), getattr(m, 'used_tail_batches', 160 - len(narrow)))
        n_pool = ((len(narrow) + max_ew) // 32) * 32
        early_wide = m.tail_rows[:n_pool - len(narrow)]
        assert len(early_wide) <= getattr(m, 'used_tail_batches', len(early_wide))
        pool = torch.cat((narrow, early_wide), dim=0)
        identity_batches.reorder(pool)
        narrow.copy_(pool[:len(narrow)])
        m.rows_local[nmid:].copy_(narrow[:, m.rank])
        early_wide.copy_(pool[len(narrow):])
        _bind_narrow_slice(m, il, nmid, n_tot)
        m.lexical_peers.prep_local(m.lexical_plan[1][nmid:n_tot], m.lexical_peers.plan, nmid, 2048)

    def _do_tail_fin_late():
        m.lexical_peers.finish_masks(m.lexical_peers.plan, nmid, n_tot - nmid)

    with torch.cuda.stream(side):
        for _ in range(2):
            _do_pfx()
            _do_tail_prep_early()
            _do_tail_fin_early()
            _do_tail_prep_late()
            _do_tail_fin_late()
        if hasattr(m, "wide_lexical_plan"):
            m.lexical_peers.prep_wide_local(m.wide_lexical_plan[1])
            m.lexical_peers.finish_wide_masks()
    torch.cuda.synchronize()
    dist.barrier()
    init_pfx_g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(init_pfx_g):
        _do_pfx()
    tail_prep_early_g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(tail_prep_early_g, stream=prep_stream):
        _do_tail_prep_early()
    tail_fin_early_g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(tail_fin_early_g):
        _do_tail_fin_early()
    tail_prep_late_g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(tail_prep_late_g, stream=prep_stream):
        _do_tail_prep_late()
    tail_fin_late_g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(tail_fin_late_g):
        _do_tail_fin_late()
    init_pfx_g.replay()
    with torch.cuda.stream(prep_stream):
        tail_prep_early_g.replay()
    torch.cuda.current_stream().wait_stream(prep_stream)
    tail_fin_early_g.replay()
    with torch.cuda.stream(prep_stream):
        tail_prep_late_g.replay()
    torch.cuda.current_stream().wait_stream(prep_stream)
    tail_fin_late_g.replay()
    torch.cuda.synchronize()
    m.pair_axis.copy_(m.pair_axis_seed)
    return pa_g, init_pfx_g, tail_prep_early_g, tail_fin_early_g, tail_prep_late_g, tail_fin_late_g


def exchange_and_advance(m, src, starts, lstep, n, pre_pair, api, wide=False):
    peers, p2p = m.lexical_peers, m.owner_stats_p2p
    w, sz, masks = peers.wide_plan if wide else peers.plan
    nt = 4096 if wide else 2048
    skip_ve3 = 3 in m.retired
    live = 4 - int(skip_ve3)
    _lexical_publish[(nt, live)](src, starts, w, sz, lstep, peers.send, nt, 2048, 512, 16, skip_ve3, num_warps=4)
    peers.p2p_pool.barrier(channel=0)
    rows, shd = m.owner_slice, m.owner_bank.shape[0] // 8
    vals, sh = m.owner_bank[rows], bool(api.SHAPING_ON)
    c_recv = shd if sh else 32
    _p2p_recv_adam_k[(c_recv, live)](
        peers.p2p_src,
        masks,
        lstep,
        tuple(x[rows] for x in m.m[8:]),
        tuple(x[rows] for x in m.v[8:]),
        m.wide_owner_rates if wide else m.owner_rates,
        m.step_t,
        p2p.delta,
        vals,
        p2p.ob_mc,
        RANK=m.rank,
        SHARD=shd,
        C_PER_J=c_recv,
        INV_N=1.0 / n,
        SHAPING=sh,
        L2B1=_L2B1,
        L2B2=_L2B2,
        SKIP_VE3=skip_ve3,
        num_warps=4,
    )
    if sh:
        pm, pm_pt = pre_pair
        if skip_ve3:
            torch.bmm(p2p.delta[::2], pm, out=p2p.tmp[:2])
            torch.bmm(p2p.tmp[:2], pm_pt, out=p2p.sent[::2])
        elif pm_pt is not None:
            torch.bmm(p2p.delta, pm, out=p2p.tmp)
            torch.bmm(p2p.tmp, pm_pt, out=p2p.sent)
        else:
            torch.bmm(p2p.delta, pm, out=p2p.sent)
        _stats_part_k[(32, 4)](p2p.delta, p2p.sent, p2p.part, SHARD=shd, num_warps=4)
        _stats_fin_k[(4,)](p2p.part, p2p.stats_staged, num_warps=8)
        co, bi = p2p.barrier_and_coeffs(m.owner_bank.shape[0], api.VE_COMMON_GAIN, api.VE_PARTNER_GAIN)
        _owner_apply_mm_k[(16, live)](vals, p2p.delta, p2p.sent, co, bi, p2p.ob_mc, RANK=m.rank, SHARD=shd, C_PER_J=16, SKIP_VE3=skip_ve3, num_warps=8)


def run_id_anvil_persist(w, g_mc, out_mc, off_v4: int, n: int, fast, slow, energy, step_t, rates, p2p,
                         lr_scale: float = 1.0, wide: bool = False, out_off_v4: int = -1,
                         blk_map=(-1, -1, -1), g_stride: int = 4, g_slot: int = 0,
                         o_stride: int = 4, o_slot: int = 0, s8_ptr=None, scale_b: int = -1, rank_idx: int = 0,
                         w_bf=None):
    b, _, cn = w.shape
    o_off = off_v4 if out_off_v4 < 0 else out_off_v4
    s8_arg = s8_ptr if s8_ptr is not None else step_t
    if cn == 512:
        x_in, s, p, q, b0, b1, mb, ps, pc, cs, _ = (t[:b] for t in p2p.sq_s)
        cp = 16
        cs_cta = 8
        bm0, bm1, bm2 = blk_map
        _id_aprep_mm_persist_k[(cp, b)](
            g_mc, fast, slow, mb, ps, step_t, s8_arg, fast, ps, OFF_V4=off_v4, INV_N=1.0 / n, WIDE=wide,
            N=512, BR=4, NP=128, C_PER_B=cp, B0=bm0, B1=bm1, B2=bm2,
            G_STRIDE=g_stride, G_SLOT=g_slot, SCALE_B=scale_b, RANK_IDX=rank_idx, HAS_HERMITE=False, num_warps=8)
        _id_anorm_k[(128, b)](mb, ps, x_in, N=512, NP=128, BLK=2048, num_warps=4)
        po = polar_kernels._polar512(x_in, s, p, q, b0, b1, part_colsq=pc)
        _id_again_k[(b,)](pc, energy, cs, N=512, NP=8, num_warps=4)
        _id_astep_mm_persist_k[(cs_cta, b)](
            po, cs, w, slow, out_mc, step_t, rates, OFF_V4=o_off, LRS=lr_scale, WIDE=wide,
            N=512, BR=4, NP=128, C_PER_B=cs_cta, B0=bm0, B1=bm1, B2=bm2,
            O_STRIDE=o_stride, O_SLOT=o_slot, num_warps=8)
        return
    R, Z, Q0, Q, RZ, x_in, xb0, xb1, mb, ps, pc, cs, _ = p2p.w_s
    w_src = w_bf if w_bf is not None else w
    _id_aprep_mm_persist_k[(32, 2)](
        g_mc, fast, slow, mb, ps, step_t, s8_arg, w_src, p2p.w_part_dot, OFF_V4=off_v4, INV_N=1.0 / n, WIDE=wide,
        N=2048, BR=1, NP=512, C_PER_B=32, SCALE_B=scale_b, RANK_IDX=rank_idx, HAS_HERMITE=True, num_warps=8)
    _id_reader_coef_reduce_k[(32,)](p2p.w_part_dot, p2p.w_coef, p2p.w_ps0, ALPHA=ID_READER_RADIAL_ALPHA, BC=64, num_warps=4)
    _id_anorm_wide_hermite_k[(256, 2)](mb, w_src, p2p.w_coef, p2p.w_ps0, ps, x_in, NP=512, NP0=32, BC=64, BR=8, num_warps=4)
    po = polar_kernels._mlp_polar(x_in, R, Z, Q0, Q, RZ, xb0, xb1, part_colsq=pc)
    _id_again_k[(2,)](pc, energy, cs, N=2048, NP=4, num_warps=8)
    _id_astep_mm_persist_k[(16, 2)](po, cs, w, slow, out_mc, step_t, rates, OFF_V4=off_v4, LRS=lr_scale, WIDE=wide, N=2048, BR=2, NP=256, C_PER_B=16, num_warps=8)


def mm_wide_step(m, n, h, e4, sc, s8, n2s, cb, ac, ret, api, lr_scale=1.0, wide=False, n2_f8_t=None, shared_ct=None):
    p = m.owner_stats_p2p
    lv = tuple(i for i in range(api.L) if i not in ret)
    id_kernels.id_hidden_and_reader_fp8(
        h, e4, sc, s8, m.id_cproj_f8, m.id_cproj_sc, n2_f8_t, p.wide_grad, retired=ret)
    api.id_kernels.at_b_layers(
        ([shared_ct for _ in lv] if shared_ct is not None else [cb[i] for i in lv]),
        [ac[i] for i in lv],
        [p.wide_grad[i, 1] for i in lv],
    )
    p.mm_pool.barrier(channel=0)
    if m.rank not in ret:
        sl, st = m.shard["wide"], m.anvil["wide"]
        run_id_anvil_persist(
            m.wide[sl], p.wg_mc, p.wbf_mc, m.rank * 262144, n,
            st["fast"][sl], st["slow"][sl], st["energy"][sl],
            m.step_t, m.rates["wide"][sl], p, lr_scale, wide,
            s8_ptr=(s8 if shared_ct is not None else None),
            scale_b=(1 if shared_ct is not None else -1),
            rank_idx=m.rank,
            w_bf=m.wide_bf[sl],
        )



_SQ_Q_OWNER_BLKS = {0: (1, 2, 4), 3: (5, 7)}
_SQ_Q_RETURN_SRC = {1: (0, 0), 2: (0, 1), 4: (0, 2), 5: (3, 0), 7: (3, 1)}
_SQ_K64_OWNER_BLKS = {2: (1, 4), 6: (5, 7)}
_SQ_K64_RETURN_SRC = {1: (2, 0), 4: (2, 1), 5: (6, 0), 7: (6, 1)}
_SQ_K46_OWNER_BLKS = {2: (4,), 3: (5,)}
_SQ_K46_RETURN_SRC = {4: (2, 0), 5: (3, 0)}


def migrate_sq_q_to_idle_stage1(m, no_two=False):
    r = m.rank
    if r in _SQ_Q_RETURN_SRC and not (no_two and r == 2):
        st = m.anvil["square"]
        loc = m.owner_stats_p2p.sq_mig_local
        loc[0].copy_(m.square[r, 0])
        loc[1].copy_(st["fast"][r, 0])
        loc[2].copy_(st["slow"][r, 0])
        loc[9, 0].copy_(st["energy"][r, 0].view(-1))
        if no_two and r in _SQ_K64_RETURN_SRC:
            loc[3].copy_(m.square[r, 1])
            loc[4].copy_(st["fast"][r, 1])
            loc[5].copy_(st["slow"][r, 1])
            loc[9, 1].copy_(st["energy"][r, 1].view(-1))


def migrate_sq_q_to_idle_stage2(m, no_two=False):
    r = m.rank
    p = m.owner_stats_p2p
    if r in _SQ_Q_OWNER_BLKS:
        active = (1, 4) if no_two and r == 0 else _SQ_Q_OWNER_BLKS[r]
        for slot, src_r in enumerate(active):
            peer = p.sq_mig_peers[src_r]
            m.sq_q_w[slot].copy_(peer[0])
            m.sq_q_fast[slot].copy_(peer[1])
            m.sq_q_slow[slot].copy_(peer[2])
            m.sq_q_energy[slot].view(-1).copy_(peer[9, 0])
    elif no_two and r in _SQ_K64_OWNER_BLKS:
        for slot, src_r in enumerate(_SQ_K64_OWNER_BLKS[r]):
            peer = p.sq_mig_peers[src_r]
            m.sq_k_w[slot].copy_(peer[3])
            m.sq_k_fast[slot].copy_(peer[4])
            m.sq_k_slow[slot].copy_(peer[5])
            m.sq_k_energy[slot].view(-1).copy_(peer[9, 1])
    p.mm_pool.barrier(channel=4)


def return_sq_q_from_idle(m, no_two=False):
    r = m.rank
    p = m.owner_stats_p2p
    if r in _SQ_Q_OWNER_BLKS:
        loc = p.sq_mig_local
        active = (1, 4) if no_two and r == 0 else _SQ_Q_OWNER_BLKS[r]
        for slot in range(len(active)):
            loc[slot * 3 + 0].copy_(m.sq_q_w[slot])
            loc[slot * 3 + 1].copy_(m.sq_q_fast[slot])
            loc[slot * 3 + 2].copy_(m.sq_q_slow[slot])
            loc[9, slot].copy_(m.sq_q_energy[slot].view(-1))
    elif no_two and r in _SQ_K64_OWNER_BLKS:
        loc = p.sq_mig_local
        for slot in range(len(_SQ_K64_OWNER_BLKS[r])):
            loc[slot * 3 + 0].copy_(m.sq_k_w[slot])
            loc[slot * 3 + 1].copy_(m.sq_k_fast[slot])
            loc[slot * 3 + 2].copy_(m.sq_k_slow[slot])
            loc[9, slot].copy_(m.sq_k_energy[slot].view(-1))
    p.mm_pool.barrier(channel=0)
    if r in _SQ_Q_RETURN_SRC and not (no_two and r == 2):
        owner_r, slot = _SQ_Q_RETURN_SRC[r]
        if no_two and r == 4:
            slot = 1
        peer = p.sq_mig_peers[owner_r]
        st = m.anvil["square"]
        m.square[r, 0].copy_(peer[slot * 3 + 0])
        st["fast"][r, 0].copy_(peer[slot * 3 + 1])
        st["slow"][r, 0].copy_(peer[slot * 3 + 2])
        st["energy"][r, 0].view(-1).copy_(peer[9, slot])
        if no_two and r in _SQ_K64_RETURN_SRC:
            k_owner, k_slot = _SQ_K64_RETURN_SRC[r]
            k_peer = p.sq_mig_peers[k_owner]
            m.square[r, 1].copy_(k_peer[k_slot * 3 + 0])
            st["fast"][r, 1].copy_(k_peer[k_slot * 3 + 1])
            st["slow"][r, 1].copy_(k_peer[k_slot * 3 + 2])
            st["energy"][r, 1].view(-1).copy_(k_peer[9, k_slot])
    p.mm_pool.barrier(channel=1)


def migrate_sq_k46_to_idle(m):
    r = m.rank
    p = m.owner_stats_p2p
    st = m.anvil["square"]
    if r in _SQ_K46_RETURN_SRC:
        loc = p.sq_mig_local
        loc[0].copy_(m.square[r, 1])
        loc[1].copy_(st["fast"][r, 1])
        loc[2].copy_(st["slow"][r, 1])
        loc[9, 0].copy_(st["energy"][r, 1].view(-1))
    p.mm_pool.barrier(channel=2)
    if r in _SQ_K46_OWNER_BLKS:
        for slot, src_r in enumerate(_SQ_K46_OWNER_BLKS[r]):
            peer = p.sq_mig_peers[src_r]
            m.sq_k_w[slot].copy_(peer[0])
            m.sq_k_fast[slot].copy_(peer[1])
            m.sq_k_slow[slot].copy_(peer[2])
            m.sq_k_energy[slot].view(-1).copy_(peer[9, 0])
    p.mm_pool.barrier(channel=3)


def return_sq_k46_from_idle(m):
    r = m.rank
    p = m.owner_stats_p2p
    if r in _SQ_K46_OWNER_BLKS:
        loc = p.sq_mig_local
        for slot in range(len(_SQ_K46_OWNER_BLKS[r])):
            loc[slot * 3 + 0].copy_(m.sq_k_w[slot])
            loc[slot * 3 + 1].copy_(m.sq_k_fast[slot])
            loc[slot * 3 + 2].copy_(m.sq_k_slow[slot])
            loc[9, slot].copy_(m.sq_k_energy[slot].view(-1))
    p.mm_pool.barrier(channel=0)
    if r in _SQ_K46_RETURN_SRC:
        owner_r, slot = _SQ_K46_RETURN_SRC[r]
        peer = p.sq_mig_peers[owner_r]
        st = m.anvil["square"]
        m.square[r, 1].copy_(peer[slot * 3 + 0])
        st["fast"][r, 1].copy_(peer[slot * 3 + 1])
        st["slow"][r, 1].copy_(peer[slot * 3 + 2])
        st["energy"][r, 1].view(-1).copy_(peer[9, slot])
    p.mm_pool.barrier(channel=1)


def mm_sq_step(m, n, sh, lr_scale, wide, wide_ck_freeze: bool = False, train_q: bool = True, lock_k: bool = False, s8_o=None, skip6: bool = False):
    p = m.owner_stats_p2p
    r, st = m.rank, m.anvil["square"]
    if sh and (3 in m.retired) and train_q and (not wide):
        no_two = (2 in m.retired)
        if r in _SQ_Q_OWNER_BLKS:
            blks = (1, 4) if no_two and r == 0 else _SQ_Q_OWNER_BLKS[r]
            nb = len(blks)
            bm = (blks[0], blks[1], blks[2]) if nb == 3 else (blks[0], blks[1], blks[1])
            run_id_anvil_persist(
                m.sq_q_w[:nb], p.sqg_mc, p.sqbf_mc, 0, n,
                m.sq_q_fast[:nb], m.sq_q_slow[:nb], m.sq_q_energy[:nb], m.step_t, m.sq_q_rates[:nb],
                p, lr_scale, wide, out_off_v4=0,
                blk_map=bm, g_stride=4, g_slot=0, o_stride=4, o_slot=0,
            )
            return
        if no_two and r in _SQ_K64_OWNER_BLKS:
            blks = _SQ_K64_OWNER_BLKS[r]
            run_id_anvil_persist(
                m.sq_k_w[:2], p.sqg_mc, p.sqbf_mc, 0, n,
                m.sq_k_fast[:2], m.sq_k_slow[:2], m.sq_k_energy[:2], m.step_t, m.sq_k_rates[:2],
                p, lr_scale, wide, out_off_v4=0,
                blk_map=(blks[0], blks[1], blks[1]), g_stride=4, g_slot=1, o_stride=4, o_slot=1,
            )
            return
        if (skip6 and r == 6) or (no_two and r == 2):
            return
        f_slot = 2 if no_two else 1
        g_off = (r * 4 + f_slot) * 32768
        run_id_anvil_persist(
            m.square[r, f_slot:], p.sqg_mc, p.sqbf_mc, g_off, n,
            st["fast"][r, f_slot:], st["slow"][r, f_slot:], st["energy"][r, f_slot:], m.step_t, m.rates["square"][r, f_slot:],
            p, lr_scale, wide, out_off_v4=g_off,
            s8_ptr=s8_o, scale_b=((3 - f_slot) if s8_o is not None else -1), rank_idx=r,
        )
        return
    if sh and (3 in m.retired) and wide and (not train_q):
        # s2w: K4 -> R2 (ZERO MLP!), K5 -> R3 (ZERO MLP!), R0 & R6 idle on side_stream, VO -> R1,4,5,7 (b=2)!
        if r in _SQ_K46_OWNER_BLKS:
            blks = _SQ_K46_OWNER_BLKS[r]
            nb = len(blks)
            bm = (blks[0], blks[1], blks[1]) if nb == 2 else (blks[0], blks[0], blks[0])
            run_id_anvil_persist(
                m.sq_k_w[:nb], p.sqg_mc, p.sqbf_mc, 0, n,
                m.sq_k_fast[:nb], m.sq_k_slow[:nb], m.sq_k_energy[:nb], m.step_t, m.sq_k_rates[:nb],
                p, lr_scale, wide, out_off_v4=0,
                blk_map=bm, g_stride=3, g_slot=0, o_stride=4, o_slot=1,
            )
            return
        if r == 0 or (skip6 and r == 6) or (2 in m.retired and r == 2):
            return
        g_off = (r * 3 + 1) * 32768
        out_off = (r * 4 + 2) * 32768
        run_id_anvil_persist(
            m.square[r, 2:], p.sqg_mc, p.sqbf_mc, g_off, n,
            st["fast"][r, 2:], st["slow"][r, 2:], st["energy"][r, 2:], m.step_t, m.rates["square"][r, 2:],
            p, lr_scale, wide, out_off_v4=out_off,
            s8_ptr=s8_o, scale_b=(1 if s8_o is not None else -1), rank_idx=r,
        )
        return
    if (skip6 and r == 6) or (2 in m.retired and r == 2):
        return
    if (r == 0 or r == 3) and (3 in m.retired):
        return
    if not sh and wide_ck_freeze:
        f = 2
        g_off = r * (2 * 32768)
        out_off = (r * 3 + 1) * 32768
        out_mc = p.sqbfp_mc
    else:
        f = 0 if sh and train_q else 1
        g_off = r * ((4 - f) * 32768)
        if lock_k:
            f = 2
            g_off += 32768
        out_off = (r * 4 + f) * 32768 if sh else g_off
        out_mc = p.sqbf_mc if sh else p.sqbfp_mc
    n_mats = 4 - f
    run_id_anvil_persist(
        m.square[r, f:], p.sqg_mc, out_mc, g_off, n,
        st["fast"][r, f:], st["slow"][r, f:], st["energy"][r, f:], m.step_t, m.rates["square"][r, f:],
        p, lr_scale, wide, out_off_v4=out_off,
        s8_ptr=s8_o, scale_b=(n_mats - 1 if s8_o is not None else -1), rank_idx=r,
    )
