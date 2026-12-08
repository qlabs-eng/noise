"""Cut second value transport in Hopper Gluon: STAGES=2 separate qbar/hbar TMA+WGMMA pipeline
and BT=32 terminal reuse kernel."""
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import (
    mbarrier, tma, warpgroup_mma, warpgroup_mma_wait)
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor
from visit_chain import _bf16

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
                     BS: gl.constexpr, p_layout: gl.constexpr):
    x = gl.fma(s, SCALE_LOG2E, neg_lse_log2e[None, :])
    edge = (it * BS < t0 + BT - 1) | (it * BS + BS - 1 - t0 > Window)
    if edge:
        lag = (it * BS + cols)[None, :] - target[:, None]
        prob = gl.where((lag >= 0) & (lag <= Window), gl.exp2(x), 0.0)
    else:
        prob = gl.exp2(x)
    return gl.convert_layout(_bf16(prob), p_layout)


@gluon.jit
def _value_dense_single_gluon_kernel(
    k_desc, q_desc, h_desc, Out, OutMap, OUT_LAYER, OUT_TOKEN, lse_desc,
    T: gl.constexpr, Window: gl.constexpr, BT: gl.constexpr, BS: gl.constexpr,
    OUT_H: gl.constexpr, num_warps: gl.constexpr,
    Gates, Ids, Lexical, ROWS: gl.constexpr, KEEP: gl.constexpr,
):
    head = gl.program_id(0)
    if KEEP < OUT_H:
        head = (head // KEEP) * OUT_H + head % KEEP
    tile = gl.program_id(1)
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
    last = gl.minimum((t0 + BT - 1 + Window) // BS + 1, T // BS)
    count = last - first

    mbarrier.expect(kbar, BT * 64 * 2)
    tma.async_copy_global_to_shared(k_desc, [base + t0, 0], kbar, ksm)
    for i in gl.static_range(2):
        qt = first + i
        _issue_q(q_desc, lse_desc, qbar, qsm, lsesm, i, base + qt * BS, qt < last, BS)
        _issue_h(h_desc, hbar, hsm, i, source_base + qt * BS, source_column, qt < last, BS)

    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[num_warps, 1],
                                                    instr_shape=[16, BS, 16])
    mma_o: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[num_warps, 1],
                                                    instr_shape=[16, 64, 16])
    p_layout: gl.constexpr = gl.DotOperandLayout(operand_index=0, parent=mma_o, k_width=2)
    target = t0 + gl.arange(0, BT, gl.SliceLayout(1, mma_s))
    cols = gl.arange(0, BS, gl.SliceLayout(0, mma_s))
    acc = gl.zeros([BT, 64], gl.float32, mma_o)
    zero_s = gl.zeros([BT, BS], gl.float32, mma_s)
    lse_view = lsesm._reinterpret(gl.float32, [2, BS], gl.SwizzledSharedLayout(1, 1, 1, [0]))

    mbarrier.wait(kbar, 0)
    mbarrier.wait(qbar.index(0), 0)
    s = warpgroup_mma(ksm, qsm.index(0).permute((1, 0)), zero_s, use_acc=False, is_async=True)
    neg_lse = -(lse_view.index(0).load(gl.SliceLayout(0, mma_s)) * LOG2E)
    s = warpgroup_mma_wait(0, deps=[s])

    if count == 1:
        p = _prep_prob_dense(s, neg_lse, target, cols, t0, first, Window, BT, BS, p_layout)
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
        prev_p = _prep_prob_dense(s, neg_lse, target, cols, t0, first, Window, BT, BS, p_layout)
        mbarrier.wait(hbar.index(0), 0)
        acc = warpgroup_mma(prev_p, hsm.index(0), acc, is_async=True)
        s = warpgroup_mma_wait(1, deps=[s_next])
        neg_lse = neg_lse_next

        for n in range(1, count - 1):
            it = first + n
            slot = n & 1
            nxt = slot ^ 1
            qt_up_q = first + n + 2
            qt_up_h = first + n + 1
            gl.thread_barrier()
            _issue_q(q_desc, lse_desc, qbar, qsm, lsesm, slot, base + qt_up_q * BS, qt_up_q < last, BS)
            mbarrier.wait(qbar.index(nxt), ((n + 1) >> 1) & 1)
            s_next = warpgroup_mma(ksm, qsm.index(nxt).permute((1, 0)), zero_s, use_acc=False, is_async=True)
            neg_lse_next = -(lse_view.index(nxt).load(gl.SliceLayout(0, mma_s)) * LOG2E)
            p = _prep_prob_dense(s, neg_lse, target, cols, t0, it, Window, BT, BS, p_layout)
            acc, prev_p = warpgroup_mma_wait(1, deps=[acc, prev_p])
            gl.thread_barrier()
            _issue_h(h_desc, hbar, hsm, nxt, source_base + qt_up_h * BS, source_column, qt_up_h < last, BS)
            mbarrier.wait(hbar.index(slot), (n >> 1) & 1)
            acc = warpgroup_mma(p, hsm.index(slot), acc, is_async=True)
            s = warpgroup_mma_wait(1, deps=[s_next])
            neg_lse = neg_lse_next
            prev_p = p

        last_n = count - 1
        it = first + last_n
        p = _prep_prob_dense(s, neg_lse, target, cols, t0, it, Window, BT, BS, p_layout)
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

    rows = t0 + gl.arange(0, BT, gl.SliceLayout(1, mma_o))
    dims = gl.arange(0, 64, gl.SliceLayout(0, mma_o))
    physical_layer = layer // ROWS
    table = physical_layer // 2
    token = (layer % ROWS) * T + rows
    gated_row = table * (ROWS * T) + token
    z = gl.load(Gates + gated_row * OUT_H + h_idx).to(gl.float32)
    gate = 2.0 * _rcp(1.0 + gl.exp2(-z * LOG2E))
    contribution = acc * gate[:, None]
    ids = gl.load(Ids + token).to(gl.int32)
    if KEEP < OUT_H:
        if h_idx == 0:
            offset = 4096 * 512 + ids[:, None] * 64 + dims[None, :]
            gl.atomic_add(Lexical + offset, contribution, sem='relaxed')
    else:
        table_base = gl.where(table == 0, 0, 4096 * (512 + 64))
        offset = table_base + (ids[:, None] * OUT_H + h_idx) * 64 + dims[None, :]
        gl.atomic_add(Lexical + offset, contribution, sem='relaxed')


def transport_dense_single(q, k, lse, source, window, out, layers, lexical, keep=8):
    h, t, width = q.shape
    heads = source.shape[-1] // width
    bt = 64
    _w1024_k2_s = (t <= 1024 and window >= 1024 and keep == 2)
    bs = 128 if _w1024_k2_s else 64
    mr = None if _w1024_k2_s else 160
    def desc(tensor, shape, dtype):
        return TensorDescriptor.from_tensor(tensor, shape, gl.NVMMASharedLayout.get_default_for(shape, dtype))
    kd = desc(k.contiguous().view(-1, 64), [bt, 64], gl.bfloat16)
    qd = desc(q.contiguous().view(-1, 64), [bs, 64], gl.bfloat16)
    hd = desc(source.view(-1, heads * width), [bs, 64], gl.bfloat16)
    ld = TensorDescriptor.from_tensor(lse.contiguous().view(-1, bs), [1, bs],
        gl.NVMMASharedLayout(swizzle_byte_width=0, element_bitwidth=32, rank=2))
    gates, ids, destination = lexical
    rows = ids.shape[0]
    _value_dense_single_gluon_kernel[(h - rows * (heads - keep), t // bt)](
        kd, qd, hd, out, layers, out.stride(0), out.stride(1), ld,
        T=t, Window=min(window, t), BT=bt, BS=bs, OUT_H=heads, num_warps=bt // 16,
        Gates=gates, Ids=ids, Lexical=destination, ROWS=rows, KEEP=keep,
        enable_fp_fusion=True, **({} if mr is None else {'maxnreg': mr}))


@triton.jit
def _scatter_raw_lexical_57_kernel(Packed, Gates, Ids, Lexical,
                                   N_TOK: tl.constexpr, BT: tl.constexpr, OUT_H: tl.constexpr):
    slot = tl.program_id(1)
    h = tl.program_id(2)
    tok = tl.program_id(0) * BT + tl.arange(0, BT)
    d = tl.arange(0, 64)
    gate_slot = slot + 2
    phys_layer = 2 * gate_slot + 1
    src_off = (phys_layer.to(tl.int64) * N_TOK + tok[:, None].to(tl.int64)) * 512 + h * 64 + d[None, :]
    val = tl.load(Packed + src_off, eviction_policy='evict_first').to(tl.float32)
    z = tl.load(Gates + (gate_slot.to(tl.int64) * N_TOK + tok.to(tl.int64)) * OUT_H + h).to(tl.float32)
    gate = 2.0 / (1.0 + tl.exp2(-z * 1.4426950408889634))
    contrib = val * gate[:, None]
    ids = tl.load(Ids + tok).to(tl.int64)
    dst_base = tl.where(slot == 0, 4096 * (512 + 64), 4096 * (2 * 512 + 64))
    dst = dst_base + (ids[:, None] * OUT_H + h) * 64 + d[None, :]
    tl.atomic_add(Lexical + dst, contrib, sem='relaxed')


def scatter_raw_lexical_57(packed, gates_stack, ids, destination):
    n_tok = ids.numel()
    heads = gates_stack.shape[-1]
    bt = 8
    _scatter_raw_lexical_57_kernel[(triton.cdiv(n_tok, bt), 2, heads)](
        packed, gates_stack, ids, destination, N_TOK=n_tok, BT=bt, OUT_H=heads, num_warps=2)
