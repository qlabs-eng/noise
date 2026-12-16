"""Cut second value transport in Hopper Gluon: STAGES=2 separate qbar/hbar TMA+WGMMA pipeline,
unbiased ReceiverSeeds HT sampling (stop_odd/stop_even/parity), and native 4-pair tied-QK Block-7 kernel."""
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import (
    mbarrier, tma, warpgroup_mma, warpgroup_mma_wait)
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor
from ptx_helpers import _bf16

LOG2E = gl.constexpr(1.4426950408889634)
SCALE_LOG2E = gl.constexpr(0.125 * 1.4426950408889634)


@gluon.jit
def _rcp(x):
    return gl.inline_asm_elementwise("rcp.approx.ftz.f32 $0, $1;", "=f,f", [x], dtype=gl.float32, is_pure=True, pack=1)


@gluon.jit
def _issue_q(q_desc, lse_desc, qbar, qsm, lsesm, slot, row, pred, BS: gl.constexpr):
    mbarrier.expect(qbar.index(slot), BS * 64 * 2 + BS * 4, pred=pred)
    tma.async_copy_global_to_shared(lse_desc, [row // BS, 0], qbar.index(slot), lsesm.index(slot), pred=pred)
    tma.async_copy_global_to_shared(q_desc, [row, 0], qbar.index(slot), qsm.index(slot), pred=pred)


@gluon.jit
def _issue_h(h_desc, hbar, hsm, slot, source_row, column, pred, BS: gl.constexpr):
    mbarrier.expect(hbar.index(slot), BS * 64 * 2, pred=pred)
    tma.async_copy_global_to_shared(h_desc, [source_row, column], hbar.index(slot), hsm.index(slot), pred=pred)


@gluon.jit
def _prep_prob_dense(s, neg_lse_log2e, target, cols, t0, it, Window: gl.constexpr, BT: gl.constexpr,
                     BS: gl.constexpr, p_layout: gl.constexpr, inv_p=1.0):
    x = gl.fma(s, SCALE_LOG2E, neg_lse_log2e[None, :])
    edge = (it * BS < t0 + BT - 1) | (it * BS + BS - 1 - t0 > Window)
    if edge:
        lag = (it * BS + cols)[None, :] - target[:, None]
        prob = gl.where((lag >= 0) & (lag <= Window), gl.exp2(x) * inv_p, 0.0)
    else:
        prob = gl.exp2(x) * inv_p
    return gl.convert_layout(_bf16(prob), p_layout)


@gluon.jit
def _ht_inv_p(it, quarter, half, even_layer, HT_MODE: gl.constexpr):
    if HT_MODE == 0:
        return 1.0
    elif HT_MODE == 1:
        return gl.where(it < half, 1.0, 2.0)
    elif HT_MODE == 2:
        return gl.where(it < quarter, 1.0, gl.where(it < half, 2.0, 4.0))
    else:
        scale_even = gl.where(it < quarter, 1.0, gl.where(it < half, 2.0, 4.0))
        scale_odd = gl.where(it < half, 1.0, 2.0)
        return gl.where(even_layer, scale_even, scale_odd)


@gluon.jit
def _value_dense_pair128_gluon_kernel(
    k_desc, q_desc, h128_desc, Out, OutMap, OUT_LAYER, OUT_TOKEN, lse_desc,
    T: gl.constexpr, Window: gl.constexpr, BT: gl.constexpr, BS: gl.constexpr,
    OUT_H: gl.constexpr, num_warps: gl.constexpr, ROWS: gl.constexpr,
    ReceiverSeeds=None, HT_MODE: gl.constexpr = 0, KEEP_PAIRS: gl.constexpr = 4,
):
    """Single-WGMMA m64n128k16 paired-QK Block-7 token_value (1 TMA + 1 WGMMA per head pair, cos=1.000000)."""
    pair_id = gl.program_id(0); tile = gl.program_id(1)
    t0 = tile * BT
    row_slot = pair_id // KEEP_PAIRS; p_idx = pair_id % KEEP_PAIRS
    h0 = p_idx * 2; head0 = row_slot * OUT_H + h0; base = head0 * T
    layer = gl.load(OutMap + row_slot); source_base = row_slot * T; col0 = h0 * 64
    ksm = gl.allocate_shared_memory(gl.bfloat16, [BT, 64], k_desc.layout)
    qsm = gl.allocate_shared_memory(gl.bfloat16, [2, BS, 64], q_desc.layout)
    hsm = gl.allocate_shared_memory(gl.bfloat16, [2, BS, 128], h128_desc.layout)
    lsesm = gl.allocate_shared_memory(gl.float32, [2, 1, BS], lse_desc.layout)
    kbar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    qbar = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    hbar = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    mbarrier.init(kbar, count=1)
    for i in gl.static_range(2):
        mbarrier.init(qbar.index(i), count=1); mbarrier.init(hbar.index(i), count=1)
    first = t0 // BS
    last_full = gl.minimum((t0 + BT - 1 + Window) // BS + 1, T // BS)
    near_tiles: gl.constexpr = 128 // BS
    near = gl.minimum(last_full, first + near_tiles)
    quarter = near + (last_full - near + 3) // 4
    half = near + (last_full - near + 1) // 2
    even_layer = ((layer // ROWS) % 2) == 0
    if HT_MODE > 0:
        phase_slot = (h0 + 7 * tile) % 29
        idx = (layer * 29 + phase_slot) % 256
        low = (gl.load(ReceiverSeeds + idx).to(gl.int32) >> 21) & 1
        high = (gl.load(ReceiverSeeds + idx + 256).to(gl.int32) >> 21) & 1
        phase = 2 * high + low
        if HT_MODE == 1:
            last = gl.where(phase < 2, half, last_full)
        elif HT_MODE == 2:
            last = gl.where(phase < 2, quarter, gl.where(phase == 2, half, last_full))
        else:
            last = gl.where(even_layer, gl.where(phase < 2, quarter, gl.where(phase == 2, half, last_full)),
                            gl.where(phase < 2, half, last_full))
    else:
        last = last_full
    count = last - first
    mbarrier.expect(kbar, BT * 64 * 2)
    tma.async_copy_global_to_shared(k_desc, [base + t0, 0], kbar, ksm)
    for i in gl.static_range(2):
        qt = first + i
        _issue_q(q_desc, lse_desc, qbar, qsm, lsesm, i, base + qt * BS, qt < last, BS)
        mbarrier.expect(hbar.index(i), BS * 128 * 2, pred=(qt < last))
        tma.async_copy_global_to_shared(h128_desc, [source_base + qt * BS, col0], hbar.index(i), hsm.index(i), pred=(qt < last))
    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[num_warps, 1], instr_shape=[16, BS, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[num_warps, 1], instr_shape=[16, 128, 16])
    p_layout: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mma_o, k_width=2)
    target = t0 + gl.arange(0, BT, gl.SliceLayout(1, mma_s))
    cols = gl.arange(0, BS, gl.SliceLayout(0, mma_s))
    acc = gl.zeros([BT, 128], gl.float32, mma_o)
    zero_s = gl.zeros([BT, BS], gl.float32, mma_s)
    lse_view = lsesm._reinterpret(gl.float32, [2, BS], gl.SwizzledSharedLayout(1, 1, 1, [0]))
    mbarrier.wait(kbar, 0); mbarrier.wait(qbar.index(0), 0)
    s = warpgroup_mma(ksm, qsm.index(0).permute((1, 0)), zero_s, use_acc=False, is_async=True)
    neg_lse = -(lse_view.index(0).load(gl.SliceLayout(0, mma_s)) * LOG2E)
    s = warpgroup_mma_wait(0, deps=[s])
    if count == 1:
        inv_p = _ht_inv_p(first, quarter, half, even_layer, HT_MODE)
        p = _prep_prob_dense(s, neg_lse, target, cols, t0, first, Window, BT, BS, p_layout, inv_p)
        mbarrier.wait(hbar.index(0), 0)
        acc = warpgroup_mma(p, hsm.index(0), acc, is_async=True)
        acc, p = warpgroup_mma_wait(0, deps=[acc, p])
    else:
        qt2 = first + 2; gl.thread_barrier()
        _issue_q(q_desc, lse_desc, qbar, qsm, lsesm, 0, base + qt2 * BS, qt2 < last, BS)
        mbarrier.wait(qbar.index(1), 0)
        s_next = warpgroup_mma(ksm, qsm.index(1).permute((1, 0)), zero_s, use_acc=False, is_async=True)
        neg_lse_next = -(lse_view.index(1).load(gl.SliceLayout(0, mma_s)) * LOG2E)
        inv_p0 = _ht_inv_p(first, quarter, half, even_layer, HT_MODE)
        prev_p = _prep_prob_dense(s, neg_lse, target, cols, t0, first, Window, BT, BS, p_layout, inv_p0)
        mbarrier.wait(hbar.index(0), 0)
        acc = warpgroup_mma(prev_p, hsm.index(0), acc, is_async=True)
        s = warpgroup_mma_wait(1, deps=[s_next]); neg_lse = neg_lse_next
        for n in range(1, count - 1):
            it = first + n; slot = n & 1; nxt = slot ^ 1; qt_up_q = first + n + 2; qt_up_h = first + n + 1
            gl.thread_barrier()
            _issue_q(q_desc, lse_desc, qbar, qsm, lsesm, slot, base + qt_up_q * BS, qt_up_q < last, BS)
            mbarrier.wait(qbar.index(nxt), ((n + 1) >> 1) & 1)
            s_next = warpgroup_mma(ksm, qsm.index(nxt).permute((1, 0)), zero_s, use_acc=False, is_async=True)
            neg_lse_next = -(lse_view.index(nxt).load(gl.SliceLayout(0, mma_s)) * LOG2E)
            inv_p = _ht_inv_p(it, quarter, half, even_layer, HT_MODE)
            p = _prep_prob_dense(s, neg_lse, target, cols, t0, it, Window, BT, BS, p_layout, inv_p)
            acc, prev_p = warpgroup_mma_wait(1, deps=[acc, prev_p])
            gl.thread_barrier()
            mbarrier.expect(hbar.index(nxt), BS * 128 * 2, pred=(qt_up_h < last))
            tma.async_copy_global_to_shared(h128_desc, [source_base + qt_up_h * BS, col0], hbar.index(nxt), hsm.index(nxt), pred=(qt_up_h < last))
            mbarrier.wait(hbar.index(slot), (n >> 1) & 1)
            acc = warpgroup_mma(p, hsm.index(slot), acc, is_async=True)
            s = warpgroup_mma_wait(1, deps=[s_next]); neg_lse = neg_lse_next; prev_p = p
        last_n = count - 1; it = first + last_n
        inv_p = _ht_inv_p(it, quarter, half, even_layer, HT_MODE)
        p = _prep_prob_dense(s, neg_lse, target, cols, t0, it, Window, BT, BS, p_layout, inv_p)
        acc, prev_p = warpgroup_mma_wait(0, deps=[acc, prev_p])
        mbarrier.wait(hbar.index(last_n & 1), (last_n >> 1) & 1)
        acc = warpgroup_mma(p, hsm.index(last_n & 1), acc, is_async=True)
        acc, p = warpgroup_mma_wait(0, deps=[acc, p])
    mbarrier.invalidate(kbar)
    for i in gl.static_range(2):
        mbarrier.invalidate(qbar.index(i)); mbarrier.invalidate(hbar.index(i))
    st_lay: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [num_warps, 1], [1, 0])
    rows_s = t0 + gl.arange(0, BT, gl.SliceLayout(1, st_lay))
    dims_s = gl.arange(0, 128, gl.SliceLayout(0, st_lay))
    base_out = (layer - ROWS).to(gl.int64) * OUT_LAYER
    gl.thread_barrier()
    ep_lay: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BT, 128], gl.bfloat16)
    ep_sm = hsm._reinterpret(gl.bfloat16, [(2 * BS) // BT, BT, 128], ep_lay).index(0)
    ep_sm.store(_bf16(acc))
    gl.thread_barrier()
    gl.store(Out + base_out + col0 + rows_s[:, None].to(gl.int64) * OUT_TOKEN + dims_s[None, :], ep_sm.load(st_lay))


def transport_dense_single(q, k, lse, source, window, out, layers, lexical, keep=8,
                           batch_rows=None, receiver_seeds=None, ht_mode=0, pair_qk=False, b7_g4=False):
    h, t, width = q.shape
    heads = source.shape[-1] // width
    bt = 64
    _w1024_k2_s = (t <= 1024 and window >= 1024 and keep == 2)
    bs = 128 if (_w1024_k2_s and not pair_qk) else 64
    def desc(tensor, shape, dtype):
        return TensorDescriptor.from_tensor(tensor, shape, gl.NVMMASharedLayout.get_default_for(shape, dtype))
    kd = desc(k.contiguous().view(-1, 64), [bt, 64], gl.bfloat16)
    qd = desc(q.contiguous().view(-1, 64), [bs, 64], gl.bfloat16)
    ld = TensorDescriptor.from_tensor(lse.contiguous().view(-1, bs), [1, bs],
        gl.NVMMASharedLayout(swizzle_byte_width=0, element_bitwidth=32, rank=2))
    do_lex = lexical is not None
    if do_lex:
        gates, ids, destination = lexical
        rows = ids.shape[0]
    else:
        ids = None
        assert batch_rows is not None
        rows = batch_rows
    if b7_g4:
        assert not do_lex and keep == 8 and ht_mode == 0
        h256d = desc(source.view(-1, heads * width), [bs, 256], gl.bfloat16)
        _value_dense_g4_gluon_kernel[(rows * 2, t // bt)](
            kd, qd, h256d, out, layers, out.stride(0), out.stride(1), ld,
            T=t, Window=min(window, t), BT=bt, BS=bs, OUT_H=heads, num_warps=8,
            ROWS=rows, enable_fp_fusion=True)
        return
    if pair_qk:
        assert not do_lex and keep % 2 == 0 and keep <= heads
        kp = keep // 2
        h128d = desc(source.view(-1, heads * width), [bs, 128], gl.bfloat16)
        _value_dense_pair128_gluon_kernel[(rows * kp, t // bt)](
            kd, qd, h128d, out, layers, out.stride(0), out.stride(1), ld,
            T=t, Window=min(window, t), BT=bt, BS=bs, OUT_H=heads, num_warps=bt // 16,
            ROWS=rows, ReceiverSeeds=receiver_seeds, HT_MODE=ht_mode, KEEP_PAIRS=kp,
            enable_fp_fusion=True)
        return
    raise AssertionError("Expected sym44 or pair_qk path in transport_dense_single")


@triton.jit
def _scatter57_sorted_za_k(Packed, Gates, Ids, SortedPos, Lexical,
                           N_TOK: tl.constexpr, BT: tl.constexpr, BD: tl.constexpr,
                           OUT_H: tl.constexpr, USE_ZA: tl.constexpr = True):
    """Interior words (cur_w != w_before and cur_w != w_after) use plain tl.store (0 atomics!);
    only cross-tile boundary words use tl.atomic_add."""
    tile = tl.program_id(0)
    d = tl.program_id(1) * BD + tl.arange(0, BD)
    h = d >> 6
    t0 = tile * BT
    p_first = tl.load(SortedPos + t0).to(tl.int32)
    p_last = tl.load(SortedPos + t0 + BT - 1).to(tl.int32)
    w_first = tl.load(Ids + p_first).to(tl.int64)
    w_last = tl.load(Ids + p_last).to(tl.int64)
    neg1 = tl.full((), -1, tl.int64)
    if USE_ZA:
        p_bef = tl.load(SortedPos + t0 - 1, mask=t0 > 0, other=0).to(tl.int32)
        w_before = tl.where(t0 > 0, tl.load(Ids + p_bef).to(tl.int64), neg1)
        p_aft = tl.load(SortedPos + t0 + BT, mask=(t0 + BT) < N_TOK, other=0).to(tl.int32)
        w_after = tl.where((t0 + BT) < N_TOK, tl.load(Ids + p_aft).to(tl.int64), neg1)
    else:
        w_before = w_first
        w_after = w_last
    off5_base: tl.constexpr = 4096 * (512 + 64)
    off7_base: tl.constexpr = 4096 * (2 * 512 + 64)

    if w_first == w_last:
        acc5 = tl.zeros((BD,), dtype=tl.float32)
        acc7 = tl.zeros((BD,), dtype=tl.float32)
        STEP: tl.constexpr = 4 if BT <= 8 else 8
        for j in range(0, BT, STEP):
            posv = tl.load(SortedPos + t0 + j + tl.arange(0, STEP)).to(tl.int64)
            v5 = tl.load(Packed + (5 * N_TOK + posv[:, None]) * 512 + d[None, :], eviction_policy='evict_first').to(tl.float32)
            z5 = tl.load(Gates + (2 * N_TOK + posv[:, None]) * OUT_H + h[None, :]).to(tl.float32)
            acc5 += tl.sum(v5 * (2.0 / (1.0 + tl.exp2(-z5 * 1.4426950408889634))), axis=0)
            v7 = tl.load(Packed + (7 * N_TOK + posv[:, None]) * 512 + d[None, :], eviction_policy='evict_first').to(tl.float32)
            z7 = tl.load(Gates + (3 * N_TOK + posv[:, None]) * OUT_H + h[None, :]).to(tl.float32)
            acc7 += tl.sum(v7 * (2.0 / (1.0 + tl.exp2(-z7 * 1.4426950408889634))), axis=0)
        dst = w_first * 512 + d
        if USE_ZA and (w_first != w_before) and (w_first != w_after):
            tl.store(Lexical + off5_base + dst, acc5)
            tl.store(Lexical + off7_base + dst, acc7)
        else:
            tl.atomic_add(Lexical + off5_base + dst, acc5, sem='relaxed')
            tl.atomic_add(Lexical + off7_base + dst, acc7, sem='relaxed')
    else:
        cur_w = w_first
        acc5 = tl.zeros((BD,), dtype=tl.float32)
        acc7 = tl.zeros((BD,), dtype=tl.float32)
        for j in range(BT):
            pj = tl.load(SortedPos + t0 + j).to(tl.int64)
            wj = tl.load(Ids + pj).to(tl.int64)
            if wj != cur_w:
                dst = cur_w * 512 + d
                if USE_ZA and (cur_w != w_before):
                    tl.store(Lexical + off5_base + dst, acc5)
                    tl.store(Lexical + off7_base + dst, acc7)
                else:
                    tl.atomic_add(Lexical + off5_base + dst, acc5, sem='relaxed')
                    tl.atomic_add(Lexical + off7_base + dst, acc7, sem='relaxed')
                acc5 = tl.zeros((BD,), dtype=tl.float32)
                acc7 = tl.zeros((BD,), dtype=tl.float32)
                cur_w = wj
            v5 = tl.load(Packed + (5 * N_TOK + pj) * 512 + d, eviction_policy='evict_first').to(tl.float32)
            z5 = tl.load(Gates + (2 * N_TOK + pj) * OUT_H + h).to(tl.float32)
            acc5 += v5 * (2.0 / (1.0 + tl.exp2(-z5 * 1.4426950408889634)))
            v7 = tl.load(Packed + (7 * N_TOK + pj) * 512 + d, eviction_policy='evict_first').to(tl.float32)
            z7 = tl.load(Gates + (3 * N_TOK + pj) * OUT_H + h).to(tl.float32)
            acc7 += v7 * (2.0 / (1.0 + tl.exp2(-z7 * 1.4426950408889634)))
        dst = cur_w * 512 + d
        if USE_ZA and (cur_w != w_after):
            tl.store(Lexical + off5_base + dst, acc5)
            tl.store(Lexical + off7_base + dst, acc7)
        else:
            tl.atomic_add(Lexical + off5_base + dst, acc5, sem='relaxed')
            tl.atomic_add(Lexical + off7_base + dst, acc7, sem='relaxed')


def scatter_raw_lexical_57(packed, gates_stack, ids, destination, b7_keep: int = 8, sorted_pos=None):
    n_tok = ids.numel()
    assert sorted_pos is not None and b7_keep == 8 and n_tok % 8 == 0
    _scatter57_sorted_za_k[(n_tok // 8, 1)](
        packed, gates_stack, ids, sorted_pos, destination,
        N_TOK=n_tok, BT=8, BD=512, OUT_H=gates_stack.shape[-1], USE_ZA=True, num_warps=4)


@gluon.jit
def _tv_fused_w256_swiz_k(
    k_desc, q_desc, h_desc, Out, OutMap, OUT_LAYER, OUT_TOKEN, lse_desc,
    T: gl.constexpr, BT: gl.constexpr, BS: gl.constexpr,
    OUT_H: gl.constexpr, num_warps: gl.constexpr, ROWS: gl.constexpr, GROUP: gl.constexpr = 2,
    TAIL_START: gl.constexpr = 0, TAIL_KEEP: gl.constexpr = 8,
):
    """Exact W=256 multi-layer B4-6 token_value with peeled maskless interior tiles and CTA L2 swizzle."""
    raw_h = gl.program_id(0) // GROUP
    head = raw_h
    if TAIL_KEEP < OUT_H:
        if raw_h >= TAIL_START:
            loc = raw_h - TAIL_START
            head = TAIL_START + (loc // TAIL_KEEP) * OUT_H + (loc % TAIL_KEEP)
    tile = gl.program_id(1) * GROUP + gl.program_id(0) % GROUP
    t0 = tile * BT
    base = head * T
    row_slot = head // OUT_H
    layer = gl.load(OutMap + row_slot)
    source_base = row_slot * T
    h_idx = head % OUT_H
    source_column = h_idx * 64

    ksm = gl.allocate_shared_memory(gl.bfloat16, [BT, 64], k_desc.layout)
    qsm = gl.allocate_shared_memory(gl.bfloat16, [2, BS, 64], q_desc.layout)
    hsm = gl.allocate_shared_memory(gl.bfloat16, [2, BS, 64], h_desc.layout)
    lsesm = gl.allocate_shared_memory(gl.float32, [2, 1, BS], lse_desc.layout)
    kbar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    qbar = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    hbar = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    mbarrier.init(kbar, count=1)
    for i in gl.static_range(2):
        mbarrier.init(qbar.index(i), count=1)
        mbarrier.init(hbar.index(i), count=1)

    first = t0 // BS
    last = gl.minimum(first + 5, T // BS)
    count = last - first

    mbarrier.expect(kbar, BT * 64 * 2)
    tma.async_copy_global_to_shared(k_desc, [base + t0, 0], kbar, ksm)
    for i in gl.static_range(2):
        qt = first + i
        _issue_q(q_desc, lse_desc, qbar, qsm, lsesm, i, base + qt * BS, qt < last, BS)
        _issue_h(h_desc, hbar, hsm, i, source_base + qt * BS, source_column, qt < last, BS)

    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[num_warps, 1], instr_shape=[16, BS, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[num_warps, 1], instr_shape=[16, 64, 16])
    p_layout: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mma_o, k_width=2)
    target = gl.arange(0, BT, gl.SliceLayout(1, mma_s))
    cols = gl.arange(0, BS, gl.SliceLayout(0, mma_s))
    diag_mask = cols[None, :] >= target[:, None]
    far_mask = (256 + cols[None, :] - target[:, None]) <= 256
    acc = gl.zeros([BT, 64], gl.float32, mma_o)
    zero_s = gl.zeros([BT, BS], gl.float32, mma_s)
    lse_view = lsesm._reinterpret(gl.float32, [2, BS], gl.SwizzledSharedLayout(1, 1, 1, [0]))

    mbarrier.wait(kbar, 0)
    mbarrier.wait(qbar.index(0), 0)
    s = warpgroup_mma(ksm, qsm.index(0).permute((1, 0)), zero_s, use_acc=False, is_async=True)
    neg_lse = -(lse_view.index(0).load(gl.SliceLayout(0, mma_s)) * LOG2E)
    s = warpgroup_mma_wait(0, deps=[s])

    if count == 1:
        p = gl.convert_layout(_bf16(gl.where(diag_mask, gl.exp2(gl.fma(s, SCALE_LOG2E, neg_lse[None, :])), 0.0)), p_layout)
        mbarrier.wait(hbar.index(0), 0)
        acc = warpgroup_mma(p, hsm.index(0), acc, is_async=True)
        acc, p = warpgroup_mma_wait(0, deps=[acc, p])
    else:
        qt2 = first + 2
        gl.thread_barrier()
        _issue_q(q_desc, lse_desc, qbar, qsm, lsesm, 0, base + qt2 * BS, qt2 < last, BS)
        mbarrier.wait(qbar.index(1), 0)
        s_next = warpgroup_mma(ksm, qsm.index(1).permute((1, 0)), zero_s, use_acc=False, is_async=True)
        neg_lse_next = -(lse_view.index(1).load(gl.SliceLayout(0, mma_s)) * LOG2E)
        prev_p = gl.convert_layout(_bf16(gl.where(diag_mask, gl.exp2(gl.fma(s, SCALE_LOG2E, neg_lse[None, :])), 0.0)), p_layout)
        mbarrier.wait(hbar.index(0), 0)
        acc = warpgroup_mma(prev_p, hsm.index(0), acc, is_async=True)
        s = warpgroup_mma_wait(1, deps=[s_next])
        neg_lse = neg_lse_next

        for n in range(1, count - 1):
            slot = n & 1
            nxt = slot ^ 1
            qt_up_q = first + n + 2
            qt_up_h = first + n + 1
            gl.thread_barrier()
            _issue_q(q_desc, lse_desc, qbar, qsm, lsesm, slot, base + qt_up_q * BS, qt_up_q < last, BS)
            mbarrier.wait(qbar.index(nxt), ((n + 1) >> 1) & 1)
            s_next = warpgroup_mma(ksm, qsm.index(nxt).permute((1, 0)), zero_s, use_acc=False, is_async=True)
            neg_lse_next = -(lse_view.index(nxt).load(gl.SliceLayout(0, mma_s)) * LOG2E)
            p = gl.convert_layout(_bf16(gl.exp2(gl.fma(s, SCALE_LOG2E, neg_lse[None, :]))), p_layout)
            acc, prev_p = warpgroup_mma_wait(1, deps=[acc, prev_p])
            gl.thread_barrier()
            _issue_h(h_desc, hbar, hsm, nxt, source_base + qt_up_h * BS, source_column, qt_up_h < last, BS)
            mbarrier.wait(hbar.index(slot), (n >> 1) & 1)
            acc = warpgroup_mma(p, hsm.index(slot), acc, is_async=True)
            s = warpgroup_mma_wait(1, deps=[s_next])
            neg_lse = neg_lse_next
            prev_p = p

        last_n = count - 1
        x_last = gl.fma(s, SCALE_LOG2E, neg_lse[None, :])
        if last_n == 4:
            p = gl.convert_layout(_bf16(gl.where(far_mask, gl.exp2(x_last), 0.0)), p_layout)
        else:
            p = gl.convert_layout(_bf16(gl.exp2(x_last)), p_layout)
        acc, prev_p = warpgroup_mma_wait(0, deps=[acc, prev_p])
        mbarrier.wait(hbar.index(last_n & 1), (last_n >> 1) & 1)
        acc = warpgroup_mma(p, hsm.index(last_n & 1), acc, is_async=True)
        acc, p = warpgroup_mma_wait(0, deps=[acc, p])

    mbarrier.invalidate(kbar)
    for i in gl.static_range(2):
        mbarrier.invalidate(qbar.index(i))
        mbarrier.invalidate(hbar.index(i))

    st_lay: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [num_warps, 1], [1, 0])
    gl.thread_barrier()
    ksm.store(_bf16(acc))
    gl.thread_barrier()
    start = (layer - ROWS).to(gl.int64) * OUT_LAYER + h_idx * 64
    rows_s = t0 + gl.arange(0, BT, gl.SliceLayout(1, st_lay))
    dims_s = gl.arange(0, 64, gl.SliceLayout(0, st_lay))
    gl.store(Out + start + rows_s[:, None].to(gl.int64) * OUT_TOKEN + dims_s[None, :], ksm.load(st_lay))


def transport_dense_w256_fused(q, k, lse, source, out, layers, batch_rows, group=2, tail_keep=8):
    h, t, width = q.shape
    heads = source.shape[-1] // width
    bt = 64
    bs = 64
    lay64 = gl.NVMMASharedLayout.get_default_for([64, 64], gl.bfloat16)
    kd = TensorDescriptor.from_tensor(k.contiguous().view(-1, 64), [bt, 64], lay64)
    qd = TensorDescriptor.from_tensor(q.contiguous().view(-1, 64), [bs, 64], lay64)
    hd = TensorDescriptor.from_tensor(source.contiguous().view(-1, heads * width), [bs, 64], lay64)
    ld = TensorDescriptor.from_tensor(lse.contiguous().view(-1, bs), [1, bs],
        gl.NVMMASharedLayout(swizzle_byte_width=0, element_bitwidth=32, rank=2))
    g = group if (t // bt) % group == 0 else 1
    tail_start = h - batch_rows * heads
    n_act = h - batch_rows * (heads - tail_keep)
    _tv_fused_w256_swiz_k[(n_act * g, (t // bt) // g)](
        kd, qd, hd, out, layers, out.stride(0), out.stride(1), ld,
        T=t, BT=bt, BS=bs, OUT_H=heads, num_warps=4, ROWS=batch_rows, GROUP=g,
        TAIL_START=tail_start, TAIL_KEEP=tail_keep,
        enable_fp_fusion=True,
    )


@gluon.jit
def _value_dense_g4_gluon_kernel(
    k_desc, q_desc, h256_desc, Out, OutMap, OUT_LAYER, OUT_TOKEN, lse_desc,
    T: gl.constexpr, Window: gl.constexpr, BT: gl.constexpr, BS: gl.constexpr,
    OUT_H: gl.constexpr, num_warps: gl.constexpr, ROWS: gl.constexpr,
):
    """Single-launch uniform 4-head/CTA m64n256k16 B7 token_value (88.5KB SMEM, 8 warps, 2 CTA/SM)."""
    gp_id = gl.program_id(0)
    tile = gl.program_id(1)
    t0 = tile * BT
    row_slot = gp_id // 2
    gp = gp_id % 2
    h0 = gp * 4
    head0 = row_slot * OUT_H + h0
    base = head0 * T
    layer = gl.load(OutMap + row_slot)
    source_base = row_slot * T
    col0 = h0 * 64
    ksm = gl.allocate_shared_memory(gl.bfloat16, [BT, 64], k_desc.layout)
    qsm = gl.allocate_shared_memory(gl.bfloat16, [2, BS, 64], q_desc.layout)
    hsm = gl.allocate_shared_memory(gl.bfloat16, [2, BS, 256], h256_desc.layout)
    lsesm = gl.allocate_shared_memory(gl.float32, [2, 1, BS], lse_desc.layout)
    kbar = gl.allocate_shared_memory(gl.int64, [1], mbarrier.MBarrierLayout())
    qbar = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    hbar = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    mbarrier.init(kbar, count=1)
    for i in gl.static_range(2):
        mbarrier.init(qbar.index(i), count=1)
        mbarrier.init(hbar.index(i), count=1)
    first = t0 // BS
    last = gl.minimum((t0 + BT - 1 + Window) // BS + 1, T // BS)
    count = last - first
    mbarrier.expect(kbar, BT * 64 * 2)
    tma.async_copy_global_to_shared(k_desc, [base + t0, 0], kbar, ksm)
    for i in gl.static_range(2):
        qt = first + i
        _issue_q(q_desc, lse_desc, qbar, qsm, lsesm, i, base + qt * BS, qt < last, BS)
        mbarrier.expect(hbar.index(i), BS * 256 * 2, pred=(qt < last))
        tma.async_copy_global_to_shared(h256_desc, [source_base + qt * BS, col0], hbar.index(i), hsm.index(i), pred=(qt < last))
    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 2], instr_shape=[16, 32, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 2], instr_shape=[16, 128, 16])
    p_layout: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mma_o, k_width=2)
    target = t0 + gl.arange(0, BT, gl.SliceLayout(1, mma_s))
    cols = gl.arange(0, BS, gl.SliceLayout(0, mma_s))
    acc = gl.zeros([BT, 256], gl.float32, mma_o)
    zero_s = gl.zeros([BT, BS], gl.float32, mma_s)
    lse_view = lsesm._reinterpret(gl.float32, [2, BS], gl.SwizzledSharedLayout(1, 1, 1, [0]))
    mbarrier.wait(kbar, 0); mbarrier.wait(qbar.index(0), 0)
    s = warpgroup_mma(ksm, qsm.index(0).permute((1, 0)), zero_s, use_acc=False, is_async=True)
    neg_lse = -(lse_view.index(0).load(gl.SliceLayout(0, mma_s)) * LOG2E)
    s = warpgroup_mma_wait(0, deps=[s])
    if count == 1:
        p = _prep_prob_dense(s, neg_lse, target, cols, t0, first, Window, BT, BS, p_layout, 1.0)
        mbarrier.wait(hbar.index(0), 0)
        acc = warpgroup_mma(p, hsm.index(0), acc, is_async=True)
        acc, p = warpgroup_mma_wait(0, deps=[acc, p])
    else:
        qt2 = first + 2; gl.thread_barrier()
        _issue_q(q_desc, lse_desc, qbar, qsm, lsesm, 0, base + qt2 * BS, qt2 < last, BS)
        mbarrier.wait(qbar.index(1), 0)
        s_next = warpgroup_mma(ksm, qsm.index(1).permute((1, 0)), zero_s, use_acc=False, is_async=True)
        neg_lse_next = -(lse_view.index(1).load(gl.SliceLayout(0, mma_s)) * LOG2E)
        prev_p = _prep_prob_dense(s, neg_lse, target, cols, t0, first, Window, BT, BS, p_layout, 1.0)
        mbarrier.wait(hbar.index(0), 0)
        acc = warpgroup_mma(prev_p, hsm.index(0), acc, is_async=True)
        s = warpgroup_mma_wait(1, deps=[s_next]); neg_lse = neg_lse_next
        for n in range(1, count - 1):
            it = first + n; slot = n & 1; nxt = slot ^ 1; qt_up_q = first + n + 2; qt_up_h = first + n + 1
            gl.thread_barrier()
            _issue_q(q_desc, lse_desc, qbar, qsm, lsesm, slot, base + qt_up_q * BS, qt_up_q < last, BS)
            mbarrier.wait(qbar.index(nxt), ((n + 1) >> 1) & 1)
            s_next = warpgroup_mma(ksm, qsm.index(nxt).permute((1, 0)), zero_s, use_acc=False, is_async=True)
            neg_lse_next = -(lse_view.index(nxt).load(gl.SliceLayout(0, mma_s)) * LOG2E)
            p = _prep_prob_dense(s, neg_lse, target, cols, t0, it, Window, BT, BS, p_layout, 1.0)
            acc, prev_p = warpgroup_mma_wait(1, deps=[acc, prev_p])
            gl.thread_barrier()
            mbarrier.expect(hbar.index(nxt), BS * 256 * 2, pred=(qt_up_h < last))
            tma.async_copy_global_to_shared(h256_desc, [source_base + qt_up_h * BS, col0], hbar.index(nxt), hsm.index(nxt), pred=(qt_up_h < last))
            mbarrier.wait(hbar.index(slot), (n >> 1) & 1)
            acc = warpgroup_mma(p, hsm.index(slot), acc, is_async=True)
            s = warpgroup_mma_wait(1, deps=[s_next]); neg_lse = neg_lse_next; prev_p = p
        last_n = count - 1; it = first + last_n
        p = _prep_prob_dense(s, neg_lse, target, cols, t0, it, Window, BT, BS, p_layout, 1.0)
        acc, prev_p = warpgroup_mma_wait(0, deps=[acc, prev_p])
        mbarrier.wait(hbar.index(last_n & 1), (last_n >> 1) & 1)
        acc = warpgroup_mma(p, hsm.index(last_n & 1), acc, is_async=True)
        acc, p = warpgroup_mma_wait(0, deps=[acc, p])
    mbarrier.invalidate(kbar)
    for i in gl.static_range(2):
        mbarrier.invalidate(qbar.index(i)); mbarrier.invalidate(hbar.index(i))
    st_lay: gl.constexpr = gl.BlockedLayout([1, 8], [1, 32], [8, 1], [1, 0])
    rows_s = t0 + gl.arange(0, BT, gl.SliceLayout(1, st_lay))
    dims_s = gl.arange(0, 256, gl.SliceLayout(0, st_lay))
    base_out = (layer - ROWS).to(gl.int64) * OUT_LAYER
    gl.thread_barrier()
    ep_sm = hsm.index(0)
    ep_sm.store(_bf16(acc))
    gl.thread_barrier()
    gl.store(Out + base_out + col0 + rows_s[:, None].to(gl.int64) * OUT_TOKEN + dims_s[None, :], ep_sm.load(st_lay))
