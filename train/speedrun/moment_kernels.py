"""Softmax moment responses for the Identity phase as Gluon (Hopper) kernels: query credits on half of the positions
at weight 2; key credits, raw value credits and gated value-table credits on every position. A response is the
softmax's degree-2 expansion in the logit changes for a finite one-sided step of one raw (pre-RoPE) coordinate through
RoPE and the norm."""
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import (
    async_copy as cp, fence_async_shared, mbarrier, tma, warpgroup_mma, warpgroup_mma_wait)
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor
from fixed_attention import _load_pair
from receiver_tiles import _issue, _tile_products, _tile_squares, _tile_sums
from visit_chain import _bf16

LOG2E = gl.constexpr(1.4426950408889634)
INV_LOG2E = gl.constexpr(0.6931471805599453)


@gluon.jit
def _pick_pos(step_i, row_i, p0, idx):
    """One position of each adjacent pair (2p, 2p + 1): the low bit of an integer hash of the pair, the head's row
    and the update's index."""
    p = (p0 + idx).to(gl.int32)
    z = p * 0x45D9F3B + row_i.to(gl.int32) * 0x1E35A7BD + step_i.to(gl.int32) * 0x2C1B3C6D + 71
    z = (z ^ (z >> 15)) * 0x2C1B3C6D
    z = (z ^ (z >> 12)) * 0x297A2D39
    bit = (z ^ (z >> 15)) & 1
    return p * 2 + bit


@gluon.jit
def _pair_halves(x, ROWS: gl.constexpr, pair_layout: gl.constexpr, out_layout: gl.constexpr):
    """x's columns j and 32 + j (a RoPE pair) as two (ROWS, 32) tensors."""
    a, b = gl.split(gl.permute(gl.reshape(gl.convert_layout(x, pair_layout), [ROWS, 2, 32]), (0, 2, 1)))
    return gl.convert_layout(a, out_layout), gl.convert_layout(b, out_layout)


@gluon.jit
def _query_tile_sums(a, c, logits, asm, ktile, k2sm, xysm, n1, n2, nxy, d1, d2, dxy, l2, m2):
    """Adds one key tile's terms to a query tile's eight moment sums. a: the attention probabilities; c: the centered
    scores."""
    wn = a * c
    wnl = wn * logits
    al = a * logits
    asm.index(0).store(_bf16(wn))
    asm.index(1).store(_bf16(a))
    asm.index(2).store(_bf16(wnl))
    asm.index(3).store(_bf16(al))
    fence_async_shared()
    gl.thread_barrier()
    n1 = warpgroup_mma(asm.index(0), ktile, n1, is_async=True)
    n2 = warpgroup_mma(asm.index(0), k2sm, n2, is_async=True)
    nxy = warpgroup_mma(asm.index(0), xysm, nxy, is_async=True)
    d1 = warpgroup_mma(asm.index(1), ktile, d1, is_async=True)
    d2 = warpgroup_mma(asm.index(1), k2sm, d2, is_async=True)
    dxy = warpgroup_mma(asm.index(1), xysm, dxy, is_async=True)
    l2 = warpgroup_mma(asm.index(2), ktile, l2, is_async=True)
    m2 = warpgroup_mma(asm.index(3), ktile, m2, is_async=True)
    n1, n2, nxy, d1, d2, dxy, l2, m2 = warpgroup_mma_wait(0, deps=[n1, n2, nxy, d1, d2, dxy, l2, m2])
    return n1, n2, nxy, d1, d2, dxy, l2, m2


@gluon.jit
def _moment_queries_kernel(Q, Hub, k_desc, v_desc, RawQ, Sq, Steps, Cos, Sin, Lse, HubOut, Out, Step,
                       B: gl.constexpr, H: gl.constexpr, T: gl.constexpr,
                       BM: gl.constexpr, BS: gl.constexpr, STAGES: gl.constexpr):
    """The query responses: a program takes one head of one context and 64 adjacent pairs of positions, keeps one
    position of each pair (_pick_pos) and sums its moments over the causal keys. The kept position's response is
    doubled; the other position gets zero. The mask is lag >= 0 only: every block's attention window must cover the
    context."""
    row = gl.program_id(0)
    pair_tile = T // 2 // BM - 1 - gl.program_id(1)
    p0 = pair_tile * BM
    s_min = p0 * 2
    s_max = s_min + 2 * BM - 1
    BH: gl.constexpr = B * H
    local_blk = row // BH
    rem = row % BH
    seq_idx = rem // H
    head_idx = rem % H
    row_hash = ((local_blk * H + head_idx) * B + seq_idx).to(gl.int32)
    base = row * T
    seq_base = (local_blk * B + seq_idx) * T
    hcol = head_idx * 64
    step_i = gl.load(Step).to(gl.int32)

    q_smem_lay: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BM, 64], gl.bfloat16)
    qsm = gl.allocate_shared_memory(gl.bfloat16, [BM, 64], q_smem_lay)
    hsm = gl.allocate_shared_memory(gl.bfloat16, [BM, 64], q_smem_lay)
    ksm = gl.allocate_shared_memory(gl.bfloat16, [STAGES, BS, 64], k_desc.layout)
    vsm = gl.allocate_shared_memory(gl.bfloat16, [STAGES, BS, 64], k_desc.layout)
    k2sm = gl.allocate_shared_memory(gl.bfloat16, [BS, 64], k_desc.layout)
    xysm = gl.allocate_shared_memory(gl.bfloat16, [BS, 32], gl.NVMMASharedLayout.get_default_for([BS, 32], gl.bfloat16))
    asm = gl.allocate_shared_memory(gl.bfloat16, [4, BM, BS], gl.NVMMASharedLayout.get_default_for([BM, BS], gl.bfloat16))

    bar = gl.allocate_shared_memory(gl.int64, [STAGES, 1], mbarrier.MBarrierLayout())
    for i in gl.static_range(STAGES):
        mbarrier.init(bar.index(i), count=1)

    last = s_max // BS + 1
    for i in gl.static_range(STAGES - 1):
        _load_pair(k_desc, v_desc, bar, ksm, vsm, i, base + i * BS, i < last, BS)

    g_lay: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [8, 1], [1, 0])
    gc = gl.arange(0, 64, gl.SliceLayout(0, g_lay))
    sel_g = _pick_pos(step_i, row_hash, p0, gl.arange(0, BM, gl.SliceLayout(1, g_lay)))
    cp.async_copy_global_to_shared(qsm, Q + (base + sel_g[:, None]).to(gl.int64) * 64 + gc[None, :])
    cp.async_copy_global_to_shared(hsm, Hub + (seq_base + sel_g[:, None]).to(gl.int64) * 512 + hcol + gc[None, :])
    cp.commit_group()

    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 2], instr_shape=[16, BS // 2, 16])
    mma_f: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 2], instr_shape=[16, 32, 16])
    mma_x: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 2], instr_shape=[16, 16, 16])
    pair_lay: gl.constexpr = gl.BlockedLayout([1, 2], [4, 8], [8, 1], [1, 0])

    offs_s = _pick_pos(step_i, row_hash, p0, gl.arange(0, BM, gl.SliceLayout(1, mma_s)))
    k_cols = gl.arange(0, BS, gl.SliceLayout(0, mma_s))
    lse_l2 = gl.load(Lse + base + offs_s) * LOG2E
    hub_out = gl.load(HubOut + base + offs_s)

    n1 = gl.zeros([BM, 64], gl.float32, mma_f)
    n2 = gl.zeros([BM, 64], gl.float32, mma_f)
    l2 = gl.zeros([BM, 64], gl.float32, mma_f)
    d1 = gl.zeros([BM, 64], gl.float32, mma_f)
    d2 = gl.zeros([BM, 64], gl.float32, mma_f)
    m2 = gl.zeros([BM, 64], gl.float32, mma_f)
    nxy = gl.zeros([BM, 32], gl.float32, mma_x)
    dxy = gl.zeros([BM, 32], gl.float32, mma_x)
    zero_s = gl.zeros([BM, BS], gl.float32, mma_s)

    cp.wait_group(0)
    fence_async_shared()
    gl.thread_barrier()
    n = 0
    for it in range(0, last):
        slot = n % STAGES
        gl.thread_barrier()
        nxt = it + STAGES - 1
        _load_pair(k_desc, v_desc, bar, ksm, vsm, (n + STAGES - 1) % STAGES, base + nxt * BS, nxt < last, BS)
        mbarrier.wait(bar.index(slot), (n // STAGES) & 1)
        ktile = ksm.index(slot)
        logits = warpgroup_mma(qsm, ktile.permute((1, 0)), zero_s, use_acc=False, is_async=True)
        score = warpgroup_mma(hsm, vsm.index(slot).permute((1, 0)), zero_s, use_acc=False, is_async=True)
        klin = ktile.load(pair_lay).to(gl.float32)
        kx_t, ky_t = gl.split(gl.permute(gl.reshape(klin, [BS, 2, 32]), (0, 2, 1)))
        k2sm.store(_bf16(klin * klin))
        xysm.store(_bf16(kx_t * ky_t))
        logits, score = warpgroup_mma_wait(0, deps=[logits, score])

        logits = logits * (0.125 * LOG2E)
        c = score - hub_out[:, None]
        if it * BS + BS - 1 > s_min:
            lag = offs_s[:, None] - (it * BS + k_cols)[None, :]
            a = gl.where(lag >= 0, gl.exp2(logits - lse_l2[:, None]), 0.0)
        else:
            a = gl.exp2(logits - lse_l2[:, None])
        n1, n2, nxy, d1, d2, dxy, l2, m2 = _query_tile_sums(
            a, c, logits, asm, ktile, k2sm, xysm, n1, n2, nxy, d1, d2, dxy, l2, m2)
        n += 1

    for i in gl.static_range(STAGES):
        mbarrier.invalidate(bar.index(i))

    out_l: gl.constexpr = gl.BlockedLayout([1, 1], [4, 8], [8, 1], [1, 0])
    nx0, ny0 = _pair_halves(n1 * 0.125, BM, pair_lay, out_l)
    nx1, ny1 = _pair_halves(n2 * 0.015625, BM, pair_lay, out_l)
    lx0, ly0 = _pair_halves(l2 * (0.125 * INV_LOG2E), BM, pair_lay, out_l)
    dx0, dy0 = _pair_halves(d1 * 0.125, BM, pair_lay, out_l)
    dx1, dy1 = _pair_halves(d2 * 0.015625, BM, pair_lay, out_l)
    mx0, my0 = _pair_halves(m2 * (0.125 * INV_LOG2E), BM, pair_lay, out_l)
    nxy_o = gl.convert_layout(nxy * 0.015625, out_l)
    dxy_o = gl.convert_layout(dxy * 0.015625, out_l)

    qx_q, qy_q = _pair_halves(qsm.load(pair_lay).to(gl.float32), BM, pair_lay, out_l)
    s1n = gl.sum(qx_q * nx0 + qy_q * ny0, 1)
    s2n = gl.sum(qx_q * lx0 + qy_q * ly0, 1)
    s1d = gl.sum(qx_q * dx0 + qy_q * dy0, 1)
    s2d = gl.sum(qx_q * mx0 + qy_q * my0, 1)

    rows_o = _pick_pos(step_i, row_hash, p0, gl.arange(0, BM, gl.SliceLayout(1, out_l)))
    j = gl.arange(0, 32, gl.SliceLayout(0, out_l))
    pos_o = seq_base + rows_o
    sq = gl.load(Sq + base + rows_o)[:, None] / 64.0
    step = gl.load(Steps + base + rows_o)[:, None]
    cs = gl.load(Cos + rows_o[:, None] * 32 + j[None, :])
    sn = gl.load(Sin + rows_o[:, None] * 32 + j[None, :])
    inv_base = gl.rsqrt(sq + 1e-6)
    inv_sq64 = (1.0 / 64.0) / (sq + 1e-6)
    inv_step = 1.0 / step
    zero_bf = gl.zeros([BM, 32], gl.bfloat16, out_l)

    for half in gl.static_range(2):
        d = half * 32 + j
        raw_j = gl.load(RawQ + (base + rows_o[:, None]).to(gl.int64) * 64 + d[None, :]).to(gl.float32)
        ratio = (2.0 * step * raw_j + step * step) * inv_sq64
        root = gl.sqrt(1.0 + ratio)
        ca = -ratio / (root * (1.0 + root))
        cb = step * inv_base * (1.0 + ca)
        if half == 0:
            bu, bw = cb * cs, -cb * sn
        else:
            bu, bw = cb * sn, cb * cs
        zn = (nx0 * bu + ny0 * bw + 0.5 * (nx1 * bu * bu + ny1 * bw * bw) + nxy_o * bu * bw
              + ca * (lx0 * bu + ly0 * bw) + s1n[:, None] * ca + s2n[:, None] * (0.5 * ca * ca))
        zd = (dx0 * bu + dy0 * bw + 0.5 * (dx1 * bu * bu + dy1 * bw * bw) + dxy_o * bu * bw
              + ca * (mx0 * bu + my0 * bw) + s1d[:, None] * ca + s2d[:, None] * (0.5 * ca * ca))
        z = ((2.0 * zn) / (1.0 + zd)) * inv_step
        gl.store(Out + pos_o[:, None].to(gl.int64) * 512 + hcol + d[None, :], z.to(gl.bfloat16))
        gl.store(Out + (pos_o ^ 1)[:, None].to(gl.int64) * 512 + hcol + d[None, :], zero_bf)


def _moment_query_scores(q_all, k_all, v_all, hub_tok, qr_all, sq_q_all, st_q_all,
                           cos, sin, lse_all, hub_out, out, step_t):
    """The Identity phase's query credits, into out (blocks, tokens, heads, 64); step_t: the update's index."""
    layers, b, h, t, _ = q_all.shape
    rows = layers * b * h
    bm, bs, stages = 64, 64, 2
    k_lay = gl.NVMMASharedLayout.get_default_for([bs, 64], gl.bfloat16)
    kd = TensorDescriptor.from_tensor(k_all.view(rows * t, 64), [bs, 64], k_lay)
    vd = TensorDescriptor.from_tensor(v_all.view(rows * t, 64), [bs, 64], k_lay)
    _moment_queries_kernel[(rows, t // 2 // bm)](
        q_all, hub_tok, kd, vd, qr_all, sq_q_all, st_q_all,
        cos, sin, lse_all, hub_out, out, step_t,
        B=b, H=h, T=t, BM=bm, BS=bs, STAGES=stages, num_warps=8)


@gluon.jit
def _moment_keys_kernel(k_desc, v_desc, q_desc, h_desc, lse_desc, cen_desc,
                     RawK, Sq, Steps, Cos, Sin, Out, ValueOut,
                     B: gl.constexpr, H: gl.constexpr, T: gl.constexpr,
                     SHORT_WINDOW: gl.constexpr, Gates, Destinations, Lexical,
                     BT: gl.constexpr, BS: gl.constexpr, STAGES: gl.constexpr):
    """The key responses: a program takes one head of one context and 64 keys and walks the 32-query tiles of their
    window. It also writes the raw value credits and, on odd blocks, those credits times the gate into the value
    tables' credits (Lexical)."""
    row = gl.program_id(0)
    t0 = gl.program_id(1) * BT
    BH: gl.constexpr = B * H
    blk = row // BH
    rem = row % BH
    seq_idx = rem // H
    head_idx = rem % H
    base = row * T
    seq_base = (blk * B + seq_idx) * T
    hcol = head_idx * 64
    window = gl.where(blk % 4 == 3, T, SHORT_WINDOW)

    ksm = gl.allocate_shared_memory(gl.bfloat16, [BT, 64], k_desc.layout)
    vsm = gl.allocate_shared_memory(gl.bfloat16, [BT, 64], k_desc.layout)
    qsm = gl.allocate_shared_memory(gl.bfloat16, [STAGES, BS, 64], q_desc.layout)
    hsm = gl.allocate_shared_memory(gl.bfloat16, [STAGES, BS, 64], q_desc.layout)
    lsm = gl.allocate_shared_memory(gl.float32, [STAGES, 1, BS], lse_desc.layout)
    csm = gl.allocate_shared_memory(gl.float32, [STAGES, 1, BS], lse_desc.layout)
    g2sm = gl.allocate_shared_memory(gl.bfloat16, [2, BS, 64], q_desc.layout)
    xysm = gl.allocate_shared_memory(gl.bfloat16, [2, BS, 32], gl.NVMMASharedLayout.get_default_for([BS, 32], gl.bfloat16))

    kbar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    bar = gl.allocate_shared_memory(gl.int64, [STAGES, 1], mbarrier.MBarrierLayout())
    mbarrier.init(kbar, count=1)
    for i in gl.static_range(STAGES):
        mbarrier.init(bar.index(i), count=1)

    first = t0 // BS
    last = gl.minimum((t0 + BT - 1 + window) // BS + 1, T // BS)
    mbarrier.expect(kbar, 2 * BT * 64 * 2)
    tma.async_copy_global_to_shared(k_desc, [base + t0, 0], kbar, ksm)
    tma.async_copy_global_to_shared(v_desc, [base + t0, 0], kbar, vsm)
    for i in gl.static_range(STAGES - 1):
        _issue(q_desc, h_desc, lse_desc, cen_desc, bar, qsm, hsm, lsm, csm, i,
               base + (first + i) * BS, seq_base + (first + i) * BS, hcol, first + i < last, BS)

    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, BS, 16])
    mma_f: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 64, 16])
    mma_x: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 32, 16])
    a_f: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mma_f, k_width=2)
    a_x: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mma_x, k_width=2)
    pair_layout: gl.constexpr = gl.BlockedLayout([1, 2], [4, 8], [4, 1], [1, 0])
    lse_view = lsm._reinterpret(gl.float32, [STAGES, BS], gl.SwizzledSharedLayout(1, 1, 1, [0]))
    cen_view = csm._reinterpret(gl.float32, [STAGES, BS], gl.SwizzledSharedLayout(1, 1, 1, [0]))

    target = t0 + gl.arange(0, BT, gl.SliceLayout(1, mma_s))
    cols = gl.arange(0, BS, gl.SliceLayout(0, mma_s))
    p2 = gl.zeros([BT, 64], gl.float32, mma_f)
    q2 = gl.zeros([BT, 64], gl.float32, mma_f)
    r2 = gl.zeros([BT, 64], gl.float32, mma_f)
    qxy = gl.zeros([BT, 32], gl.float32, mma_x)
    raw64 = gl.zeros([BT, 64], gl.float32, mma_f)
    zero_s = gl.zeros([BT, BS], gl.float32, mma_s)

    mbarrier.wait(kbar, 0)
    logit, score, lse, center = _tile_products(bar, ksm, vsm, qsm, hsm, lse_view, cen_view, zero_s, 0, 0, mma_s)
    _tile_squares(qsm, g2sm, xysm, 0, 0, BS, pair_layout)
    fence_async_shared()
    logit, score = warpgroup_mma_wait(0, deps=[logit, score])
    gl.thread_barrier()
    n = 0
    for it in range(first, last - 1):
        nxt = (n + 1) % STAGES
        upcoming = it + STAGES - 1
        _issue(q_desc, h_desc, lse_desc, cen_desc, bar, qsm, hsm, lsm, csm, (n + STAGES - 1) % STAGES,
               base + upcoming * BS, seq_base + upcoming * BS, hcol, upcoming < last, BS)
        logit_n, score_n, lse_n, center_n = _tile_products(
            bar, ksm, vsm, qsm, hsm, lse_view, cen_view, zero_s, nxt, ((n + 1) // STAGES) & 1, mma_s)
        logit = logit * (0.125 * LOG2E)
        p2, raw64, q2, qxy, r2, w1d, prob_d, w2d, w2x, w2ld = _tile_sums(
            gl.exp2(logit - lse[None, :]), logit, score, center, target, cols, t0, it, window,
            qsm, hsm, g2sm, xysm, n % STAGES, n & 1, p2, raw64, q2, qxy, r2, BT, BS, a_f, a_x)
        _tile_squares(qsm, g2sm, xysm, nxt, (n + 1) & 1, BS, pair_layout)
        fence_async_shared()
        logit, score, p2, raw64, q2, qxy, r2, w1d, prob_d, w2d, w2x, w2ld = warpgroup_mma_wait(
            0, deps=[logit_n, score_n, p2, raw64, q2, qxy, r2, w1d, prob_d, w2d, w2x, w2ld])
        gl.thread_barrier()
        lse = lse_n
        center = center_n
        n += 1
    logit = logit * (0.125 * LOG2E)
    p2, raw64, q2, qxy, r2, w1d, prob_d, w2d, w2x, w2ld = _tile_sums(
        gl.exp2(logit - lse[None, :]), logit, score, center, target, cols, t0, last - 1, window,
        qsm, hsm, g2sm, xysm, n % STAGES, n & 1, p2, raw64, q2, qxy, r2, BT, BS, a_f, a_x)
    p2, raw64, q2, qxy, r2, w1d, prob_d, w2d, w2x, w2ld = warpgroup_mma_wait(
        0, deps=[p2, raw64, q2, qxy, r2, w1d, prob_d, w2d, w2x, w2ld])

    mbarrier.invalidate(kbar)
    for i in gl.static_range(STAGES):
        mbarrier.invalidate(bar.index(i))

    value_rows = t0 + gl.arange(0, BT, gl.SliceLayout(1, mma_f))
    value_cols = gl.arange(0, 64, gl.SliceLayout(0, mma_f))
    pos_v = seq_idx * T + value_rows
    raw64_bf = raw64.to(gl.bfloat16)
    gl.store(ValueOut + (seq_base + value_rows)[:, None].to(gl.int64) * 512 + hcol + value_cols[None, :], raw64_bf)

    if blk % 2 == 1:
        table = blk // 2
        z = gl.load(Gates + (table * (B * T) + pos_v) * 8 + head_idx).to(gl.float32)
        gated = raw64_bf.to(gl.float32) * (2.0 / (1.0 + gl.exp2(-z * LOG2E)))[:, None]
        dst = gl.load(Destinations + pos_v).to(gl.int32)
        lex_off = (((dst * 4 + table) * 8 + head_idx) * 64)[:, None].to(gl.int64) + value_cols[None, :]
        gl.store(Lexical + lex_off, gated)

    out_l: gl.constexpr = gl.BlockedLayout([1, 1], [4, 8], [4, 1], [1, 0])
    px, py = _pair_halves(p2 * 0.125, BT, pair_layout, out_l)
    qx, qy = _pair_halves(q2, BT, pair_layout, out_l)
    rx, ry = _pair_halves(r2 * (0.125 * INV_LOG2E), BT, pair_layout, out_l)
    kx, ky = _pair_halves(ksm.load(pair_layout).to(gl.float32), BT, pair_layout, out_l)
    qxy = gl.convert_layout(qxy, out_l)
    s1 = gl.sum(kx * px + ky * py, 1)
    s2 = gl.sum(kx * rx + ky * ry, 1)

    rows_o = t0 + gl.arange(0, BT, gl.SliceLayout(1, out_l))
    j = gl.arange(0, 32, gl.SliceLayout(0, out_l))
    sq = gl.load(Sq + base + rows_o)[:, None] / 64.0
    step = gl.load(Steps + base + rows_o)[:, None]
    cs = gl.load(Cos + rows_o[:, None] * 32 + j[None, :])
    sn = gl.load(Sin + rows_o[:, None] * 32 + j[None, :])
    inv_base = gl.rsqrt(sq + 1e-6)
    inv_sq = 1.0 / (sq + 1e-6)
    inv_step = 1.0 / step

    for half in gl.static_range(2):
        d = half * 32 + j
        raw_j = gl.load(RawK + (base + rows_o[:, None]).to(gl.int64) * 64 + d[None, :]).to(gl.float32)
        ratio = (2.0 * step * raw_j + step * step) * (1.0 / 64.0) * inv_sq
        root = gl.sqrt(1.0 + ratio)
        ca = -ratio / (root * (1.0 + root))
        cb = step * inv_base * (1.0 + ca)
        if half == 0:
            bu, bw = cb * cs, -cb * sn
        else:
            bu, bw = cb * sn, cb * cs
        resp = (px * bu + py * bw + qx * bu * bu + qy * bw * bw + 2.0 * qxy * bu * bw
                + 2.0 * ca * (rx * bu + ry * bw) + s1[:, None] * ca + s2[:, None] * (ca * ca)) * inv_step
        gl.store(Out + (seq_base + rows_o)[:, None].to(gl.int64) * 512 + hcol + d[None, :], resp.to(gl.bfloat16))


def moment_key_scores(q_all, k_all, v_all, hub_tok, kr_all, sq_k_all, st_k_all,
                         cos, sin, lse_all, hub_out, out, values, short_window, lexical):
    """The Identity phase's key credits (out) and value sums (values), both (blocks, tokens, heads, 64)."""
    layers, b, h, t, _ = q_all.shape
    rows = layers * b * h
    bt, bs, stages = 64, 32, 3
    gates, destinations, lexical_out = lexical
    kl = gl.NVMMASharedLayout.get_default_for([bt, 64], gl.bfloat16)
    ql = gl.NVMMASharedLayout.get_default_for([bs, 64], gl.bfloat16)
    sl = gl.NVMMASharedLayout(swizzle_byte_width=0, element_bitwidth=32, rank=2)
    kd = TensorDescriptor.from_tensor(k_all.view(rows * t, 64), [bt, 64], kl)
    vd = TensorDescriptor.from_tensor(v_all.view(rows * t, 64), [bt, 64], kl)
    qd = TensorDescriptor.from_tensor(q_all.view(rows * t, 64), [bs, 64], ql)
    hd = TensorDescriptor.from_tensor(hub_tok.view(layers * b * t, 512), [bs, 64], ql)
    ld = TensorDescriptor.from_tensor(lse_all.view(rows * t // bs, bs), [1, bs], sl)
    cd = TensorDescriptor.from_tensor(hub_out.view(rows * t // bs, bs), [1, bs], sl)
    _moment_keys_kernel[(rows, t // bt)](
        kd, vd, qd, hd, ld, cd, kr_all, sq_k_all, st_k_all, cos, sin, out, values,
        B=b, H=h, T=t, SHORT_WINDOW=short_window,
        Gates=gates, Destinations=destinations, Lexical=lexical_out,
        BT=bt, BS=bs, STAGES=stages, num_warps=4)
