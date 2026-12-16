"""The Cut's bf16 gradient wire: q, k, v, c_proj, MLP and lm_head weight gradients as scaled products (cuBLAS batched
GEMMs on bf16 operands), the embedding tables, ve_gates and lambdas by Triton kernels."""
import ctypes

import torch
from cut_mlp import INPUT_UNITS
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import (
    mbarrier, tma, warpgroup_mma, warpgroup_mma_wait,
)
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor

READERS = ('c_q', 'c_k', 'c_v')
VE_LAYERS = (1, 3, 5, 7)
_cublas = None
_cublas_strided = None
_PRE_TABLES = {}
_NEXT_SLOT = {}
_PENDING_TABLES = []
_SPARSE_STATE = {}
_SK_QBUF = {}


def _get_sk_qbuf(device):
    if device not in _SK_QBUF:
        _SK_QBUF[device] = torch.empty((28, 4, 128, 256), device=device, dtype=torch.bfloat16)
    return _SK_QBUF[device]


def get_sparse_state(device):
    """Persistent shared sparse-word tracking buffers across all Cut stage estimators."""
    if device not in _SPARSE_STATE:
        words_buf = torch.zeros((2, 4096), device=device, dtype=torch.int16)
        cnt_buf = torch.zeros((2,), device=device, dtype=torch.int16)
        last_seen = torch.zeros((4096,), device=device, dtype=torch.int32)
        step_buf = torch.zeros((1,), device=device, dtype=torch.int32)
        _SPARSE_STATE[device] = (words_buf, cnt_buf, last_seen, step_buf)
    return _SPARSE_STATE[device]


def reset_sparse_state(device):
    """Zero sparse-pack tracking buffers after warmup/graph capture, prior to begin_training()."""
    if device in _SPARSE_STATE:
        for t in _SPARSE_STATE[device]:
            t.zero_()


def _blas():
    """cublasGemmBatchedEx and the pointer-mode getter and setter of the cuBLAS library torch has loaded."""
    global _cublas
    if _cublas is None:
        library = ctypes.CDLL('libcublas.so.12')
        ptr, integer = ctypes.c_void_p, ctypes.c_int
        gemm = library.cublasGemmBatchedEx
        gemm.argtypes = [ptr, integer, integer, integer, integer, integer,
                         ptr, ptr, integer, integer, ptr, integer, integer,
                         ptr, ptr, integer, integer, integer, integer, integer]
        get_mode = library.cublasGetPointerMode_v2
        get_mode.argtypes = [ptr, ctypes.POINTER(integer)]
        set_mode = library.cublasSetPointerMode_v2
        set_mode.argtypes = [ptr, integer]
        gemm.restype = get_mode.restype = set_mode.restype = integer
        _cublas = gemm, get_mode, set_mode
    return _cublas


def _blas_strided():
    """As _blas, for cublasGemmStridedBatchedEx."""
    global _cublas_strided
    if _cublas_strided is None:
        ptr, integer, i64 = ctypes.c_void_p, ctypes.c_int, ctypes.c_longlong
        gemm = ctypes.CDLL('libcublas.so.12').cublasGemmStridedBatchedEx
        gemm.argtypes = [ptr, integer, integer, integer, integer, integer,
                         ptr, ptr, integer, integer, i64,
                         ptr, integer, integer, i64,
                         ptr, ptr, integer, integer, i64,
                         integer, integer, integer]
        gemm.restype = integer
        _cublas_strided = gemm, *_blas()[1:]
    return _cublas_strided


def ensure_pre_tables(device):
    """Allocate persistent pointer-table storage and unit scalars outside CUDA graph pools."""
    if device not in _PRE_TABLES:
        _PRE_TABLES[device] = torch.zeros((512, 128), device=device, dtype=torch.int64)
        _NEXT_SLOT[device] = 0
    return _PRE_TABLES[device]


def _alloc_table_addr(ptrs, device):
    """Return a GPU pointer to an int64 pointer table containing ptrs."""
    if torch.cuda.is_current_stream_capturing():
        pool = _PRE_TABLES[device]
        slot = _NEXT_SLOT[device]
        assert slot < pool.shape[0] and len(ptrs) <= pool.shape[1], f'pretable overflow: slot={slot} len={len(ptrs)}'
        _NEXT_SLOT[device] = slot + 1
        _PENDING_TABLES.append((device, slot, ptrs))
        return pool[slot].data_ptr(), pool
    tbl = torch.tensor(ptrs, device=device, dtype=torch.int64)
    return tbl.data_ptr(), tbl


def flush_pending_tables():
    """Populate all pointer-table slots recorded during the just-finished CUDA graph capture."""
    while _PENDING_TABLES:
        device, slot, ptrs = _PENDING_TABLES.pop()
        _PRE_TABLES[device][slot, :len(ptrs)].copy_(torch.tensor(ptrs, dtype=torch.int64))


def _product(a, b, c, tokens, width, d, alpha, zero):
    """Write the contiguous bf16 matrix alpha times b.T @ a into c."""
    gemm, get_mode, set_mode = _blas_strided()
    handle = torch.cuda.current_blas_handle()
    original = ctypes.c_int()
    if get_mode(handle, ctypes.byref(original)) or set_mode(handle, 1):
        raise RuntimeError('cannot set the cuBLAS pointer mode')
    try:
        status = gemm(handle, 0, 1, d, width, tokens,
                      alpha.data_ptr(), a.data_ptr(), 14, d, 0,
                      b.data_ptr(), 14, width, 0,
                      zero.data_ptr(), c.data_ptr(), 14, d, 0, 1, 68, -1)
        if status:
            raise RuntimeError(f'cublasGemmStridedBatchedEx returned status {status}')
    finally:
        if set_mode(handle, original.value):
            raise RuntimeError('cannot restore the cuBLAS pointer mode')


@triton.jit
def _stamp_active_words_k(Ids, FirstPos, WordCount, WordsBuf, CntBuf, LastSeen, StepBuf):
    """1-CTA kernel: record active word IDs and step stamp into double-buffered ring."""
    s = tl.arange(0, 4096)
    cnt = tl.load(WordCount).to(tl.int32)
    m = s < cnt
    fp = tl.load(FirstPos + s, mask=m, other=0).to(tl.int32)
    w = tl.load(Ids + fp, mask=m, other=0).to(tl.int32)
    step = tl.load(StepBuf) + 1
    tl.debug_barrier()
    cur_slot = step & 1
    tl.store(StepBuf, step)
    tl.store(CntBuf + cur_slot, cnt.to(tl.int16))
    tl.store(WordsBuf + cur_slot.to(tl.int64) * 4096 + s, w.to(tl.int16), mask=m)
    tl.store(LastSeen + w, step, mask=m)


@triton.jit
def _pack_sparse_ve_persist_k(
    Dest5, Wire, Divisor,
    WordsBuf, CntBuf, LastSeen, StepBuf,
    VE5_OFF: tl.constexpr, VE7_OFF: tl.constexpr,
    TBL_OFF: tl.constexpr = 0, GRID_S: tl.constexpr = 64,
):
    """1-wave persistent bit-exact sparse VE pack: loads Step/Cnt/Divisor ONCE per CTA, zero empty CTAs."""
    pid0 = tl.program_id(0)
    tbl = tl.program_id(1) + TBL_OFF
    step = tl.load(StepBuf)
    cur_slot = step & 1
    prev_slot = cur_slot ^ 1
    cnt = tl.load(CntBuf + cur_slot).to(tl.int32)
    pcnt = tl.load(CntBuf + prev_slot).to(tl.int32)
    lim = tl.maximum(cnt, pcnt)
    base_off = tl.where(tbl == 0, 0, tl.where(tbl == 1, VE5_OFF, VE7_OFF)).to(tl.int64)
    col = tl.arange(0, 512).to(tl.int64)
    inv_div = 1.0 / tl.load(Divisor).to(tl.float32)
    cur_w_base = WordsBuf + cur_slot.to(tl.int64) * 4096
    prev_w_base = WordsBuf + prev_slot.to(tl.int64) * 4096
    zeros_f = tl.zeros((512,), dtype=tl.float32)
    zeros_b = tl.zeros((512,), dtype=tl.bfloat16)
    s = pid0
    while s < lim:
        if s < cnt:
            w = tl.load(cur_w_base + s).to(tl.int64)
            off = base_off + w * 512 + col
            raw = tl.load(Dest5 + off, eviction_policy="evict_first")
            tl.store(Wire + off, (raw * inv_div).to(tl.bfloat16))
            tl.debug_barrier()
            tl.store(Dest5 + off, zeros_f)
        if s < pcnt:
            w2 = tl.load(prev_w_base + s).to(tl.int32)
            if tl.load(LastSeen + w2) != step:
                off2 = base_off + w2.to(tl.int64) * 512 + col
                tl.store(Wire + off2, zeros_b)
        s += GRID_S


@triton.jit
def _wte_scatter_sorted_run_k(Ids, SortedPos, Err, Dst, BT: tl.constexpr, BD: tl.constexpr):
    tile = tl.program_id(0)
    d = tl.program_id(1) * BD + tl.arange(0, BD)
    t0 = tile * BT
    p_first = tl.load(SortedPos + t0).to(tl.int32)
    p_last = tl.load(SortedPos + t0 + BT - 1).to(tl.int32)
    w_first = tl.load(Ids + p_first).to(tl.int64)
    w_last = tl.load(Ids + p_last).to(tl.int64)
    if w_first == w_last:
        acc = tl.zeros((BD,), dtype=tl.float32)
        STEP: tl.constexpr = 4 if BT <= 8 else 8
        for j in range(0, BT, STEP):
            pos8 = tl.load(SortedPos + t0 + j + tl.arange(0, STEP)).to(tl.int64)
            v = tl.load(Err + pos8[:, None] * 512 + d[None, :], eviction_policy='evict_first').to(tl.float32)
            acc += tl.sum(v, axis=0)
        tl.atomic_add(Dst + w_first * 512 + d, acc, sem='relaxed')
    else:
        cur_w = w_first
        acc = tl.zeros((BD,), dtype=tl.float32)
        for j in range(BT):
            pj = tl.load(SortedPos + t0 + j).to(tl.int64)
            wj = tl.load(Ids + pj).to(tl.int64)
            if wj != cur_w:
                tl.atomic_add(Dst + cur_w * 512 + d, acc, sem='relaxed')
                acc = tl.zeros((BD,), dtype=tl.float32)
                cur_w = wj
            acc += tl.load(Err + pj * 512 + d, eviction_policy='evict_first').to(tl.float32)
        tl.atomic_add(Dst + cur_w * 512 + d, acc, sem='relaxed')


@triton.jit
def _ve_gate_all8_dot_k(
    Zs, Xs, Dots, Part,
    N_TOK: tl.constexpr, SK: tl.constexpr, BT: tl.constexpr,
    SLOT_OFF: tl.constexpr = 0,
):
    """All 8 heads in 1 CTA for Cut VE gates: loads X[t, 32] ONCE and reduces via Tensor Core tl.dot."""
    sk = tl.program_id(0)
    slot = tl.program_id(1) + SLOT_OFF
    if slot == 1:
        return
    chunk = N_TOK // SK
    t_start = sk * chunk
    d_base = Dots + slot.to(tl.int64) * (N_TOK * 8)
    zp = _pick(Zs, slot)
    xp = _pick(Xs, slot)
    log2e: tl.constexpr = 1.4426950408889634
    h16 = tl.arange(0, 16)
    hmask = h16 < 8
    ch = tl.arange(0, 32)
    acc = tl.zeros((16, 32), dtype=tl.float32)
    for t0 in range(0, chunk, BT):
        t = (t_start + t0 + tl.arange(0, BT)).to(tl.int64)
        z = tl.load(zp + t[:, None] * 8 + h16[None, :], mask=hmask[None, :], other=0.0).to(tl.float32)
        p = tl.load(d_base + t[:, None] * 8 + h16[None, :], mask=hmask[None, :], other=0.0).to(tl.float32)
        xv = tl.load(xp + t[:, None] * 32 + ch[None, :]).to(tl.float32)
        delta = (1.0 / (1.0 + tl.exp2(-(z + 0.1) * log2e)) - 1.0 / (1.0 + tl.exp2(-(z - 0.1) * log2e))) * 10.0
        dp = tl.where(hmask[None, :], delta * p, 0.0)
        acc = tl.dot(tl.trans(dp), xv, acc, input_precision="ieee")
    out_off = ((slot * 8 + h16[:, None]) * SK + sk) * 32 + ch[None, :]
    tl.store(Part + out_off, acc, mask=hmask[:, None])


@triton.jit
def _ve_gate_splitk_reduce(Zs, Xs, Dots, Part, N_TOK: tl.constexpr, SK: tl.constexpr,
                          VEs=None, VCs=None, SLOT_OFF: tl.constexpr = 0, SKIP_SLOT1: tl.constexpr = False):
    """Legacy fallback kernel kept for interface compatibility."""
    sk = tl.program_id(0)
    slot = tl.program_id(1) + SLOT_OFF
    if SKIP_SLOT1:
        slot = slot + (slot >= 1).to(tl.int32)
    if VEs is None and slot == 1:
        return
    head = tl.program_id(2)
    ch = tl.arange(0, 32)
    acc = tl.zeros((32,), dtype=tl.float32)
    chunk = N_TOK // SK
    t_start = sk * chunk
    if VEs is None:
        d_base = Dots + slot.to(tl.int64) * (N_TOK * 8)
    else:
        vep, vcp = _pick(VEs, slot), _pick(VCs, slot)
        hd = tl.arange(0, 64)
    log2e: tl.constexpr = 1.4426950408889634
    zp, xp = _pick(Zs, slot), _pick(Xs, slot)
    for t0 in range(0, chunk, 128):
        t = t_start + t0 + tl.arange(0, 128)
        z = tl.load(zp + t * 8 + head).to(tl.float32)
        if VEs is None:
            xv = tl.load(xp + t[:, None] * 32 + ch[None, :]).to(tl.float32)
            p = tl.load(d_base + t * 8 + head)
        else:
            ve = tl.load(vep + t[:, None] * 512 + head * 64 + hd[None, :]).to(tl.float32)
            vc = tl.load(vcp + t[:, None] * 512 + head * 64 + hd[None, :]).to(tl.float32)
            xv = tl.load(xp + t[:, None] * 512 + ch[None, :]).to(tl.float32)
            p = tl.sum(vc * ve, axis=1)
        delta = (1.0 / (1.0 + tl.exp2(-(z + 0.1) * log2e)) - 1.0 / (1.0 + tl.exp2(-(z - 0.1) * log2e))) * 10.0
        acc += tl.sum((delta * p)[:, None] * xv, axis=0)
    tl.store(Part + ((slot * 8 + head) * SK + sk) * 32 + ch, acc)


@triton.jit
def _ve_gate_finish_pack(Part, Resid, X0Lam, Wire, Divisor,
                         Gates: tl.constexpr, ResidOff: tl.constexpr, X0Off: tl.constexpr, SK: tl.constexpr, START_SLOT: tl.constexpr = 0):
    """Parallel per-head 2D reduction across SK=64 + lambda pack (replaces 192 serial loads on 1 SM)."""
    pid = tl.program_id(0)
    inv = 1.0 / tl.load(Divisor).to(tl.float32)
    if pid == 0:
        r8 = tl.arange(0, 8)
        tl.store(Wire + ResidOff + r8, (tl.load(Resid + r8).to(tl.float32) * inv).to(tl.bfloat16))
        tl.store(Wire + X0Off + r8, (tl.load(X0Lam + r8).to(tl.float32) * inv).to(tl.bfloat16))
    slot = START_SLOT + (pid // 8)
    hd = pid % 8
    ch = tl.arange(0, 32)
    g_off = tl.where(slot == 0, Gates[0], tl.where(slot == 1, Gates[1], tl.where(slot == 2, Gates[2], Gates[3])))
    if slot == 1:
        tl.store(Wire + g_off + hd * 32 + ch, tl.zeros((32,), dtype=tl.bfloat16))
    else:
        sk = tl.arange(0, SK)
        vals = tl.load(Part + ((slot * 8 + hd) * SK + sk[:, None]) * 32 + ch[None, :])
        s = tl.sum(vals, axis=0)
        tl.store(Wire + g_off + hd * 32 + ch, (s * inv).to(tl.bfloat16))


class Layout:
    """Where each parameter's gradient lies in the wire, from the wire's (name, parameter) order."""
    def __init__(self, order):
        offsets = {}
        self.slices = {}
        size = 0
        for name, parameter in order:
            offsets[name] = size
            width = parameter.size(0) * 64 if name == 'value_embeds.3.weight' else parameter.numel()
            if name.startswith(('transformer.h.0.attn.', 'transformer.h.2.attn.')):
                width = 128 if name.endswith('c_proj.weight') else 0
            elif name == 'transformer.h.1.attn.c_q.weight':
                width = 0
            elif name in {f'transformer.h.3.attn.{m}.weight' for m in ('c_q', 'c_k', 'c_v', 'c_proj')}:
                width = 0 if name.endswith('c_q.weight') else 128 * 512
            self.slices[id(parameter)] = slice(size, size + width)
            size += width
        self.size = size
        names = [f'transformer.h.{layer}.attn.{kind}.weight'
                 for layer in range(8) for kind in READERS]
        self.readers = tuple(offsets[name] for name in names)
        writer_names = [f'transformer.h.{i}.attn.c_proj.weight' for i in range(8)]
        self.writers = tuple(offsets[name] for name in writer_names)
        self.lm_head_offset = offsets['lm_head.weight']
        self.table_offset = offsets['value_embeds.1.weight']
        self.gate_offsets = tuple(offsets[f'transformer.h.{i}.attn.ve_gate.weight'] for i in VE_LAYERS)
        self.resid_offset = offsets['resid_lambdas']
        self.x0_offset = offsets['x0_lambdas']

    def write_lm_head(self, error, inputs, wire, lm_scale):
        """lm_head's gradient, bf16(alpha * error^T @ inputs), into the wire."""
        alpha_lm, zero = lm_scale
        vocab, d = error.shape[-1], inputs.shape[-1]
        tok = error.numel() // vocab
        _products([inputs], [error], [wire.narrow(0, self.lm_head_offset, vocab * d)], tok, vocab, d, alpha_lm, zero, algo=(3 if tok <= 4096 else (10 if tok <= 8192 else 6)))

    def scatter_wte_only(self, ids, emb_err, dest5, divisor=None, wire=None, word_plan=None, sorted_pos=None):
        n_tok = ids.numel()
        wte_n = 4096 * 512
        assert sorted_pos is not None and n_tok % 16 == 0
        bt_w = 8 if n_tok >= 16384 else 16
        _wte_scatter_sorted_run_k[(n_tok // bt_w, 8)](ids, sorted_pos, emb_err, dest5[-wte_n:], BT=bt_w, BD=64, num_warps=2)
        if word_plan is not None:
            words_buf, cnt_buf, last_seen, step_buf = get_sparse_state(ids.device)
            _stamp_active_words_k[(1,)](ids, word_plan[0], word_plan[2, 0:1], words_buf, cnt_buf, last_seen, step_buf, num_warps=8)

    def ve_gate_reduce_only(self, ve_z, ve_x, gate_dots, n_tok, device, freeze_b04: bool = False, min_live_blk: int = 0):
        sk = 64
        part = torch.empty((4 * 8 * sk * 32,), device=device, dtype=torch.float32)
        eff_min = max(min_live_blk, 5 if freeze_b04 else 0)
        start_s = 3 if eff_min >= 6 else (2 if eff_min >= 4 else 0)
        if n_tok >= 8192:
            bt, nw = (128, 4) if start_s >= 2 else (64, 2)
        else:
            bt, nw = 64, 4
        while (n_tok // sk) % bt:
            bt //= 2
        assert n_tok % (sk * bt) == 0
        _ve_gate_all8_dot_k[(sk, 4 - start_s)](
            tuple(ve_z), tuple(ve_x), gate_dots, part, N_TOK=n_tok, SK=sk, BT=bt, SLOT_OFF=start_s, num_warps=nw)
        return part

    def pack_rest(self, ids, emb_err, dest5, ve_z, ve_x, gate_dots, resid_g, x0_g, divisor, wire,
                  word_plan=None, dirty_words=None, dirty_count=None, pre_wte=False, ve_part=None,
                  freeze_b04: bool = False, min_live_blk: int = 0, use_sparse: bool = False, skip_ve1: bool = False):
        """The rest of the wire; uses bit-exact sparse VE pack when active words were stamped."""
        n_tok = ids.numel()
        assert pre_wte
        eff_min = max(min_live_blk, 5 if freeze_b04 else 0)
        start_s = 3 if eff_min >= 6 else (2 if eff_min >= 4 else 0)
        sk = 64
        if ve_part is None:
            ve_part = self.ve_gate_reduce_only(ve_z, ve_x, gate_dots, n_tok, wire.device, freeze_b04=freeze_b04, min_live_blk=min_live_blk)
        _ve_gate_finish_pack[((4 - start_s) * 8,)](
            ve_part, resid_g, x0_g, wire, divisor, self.gate_offsets, self.resid_offset, self.x0_offset, SK=sk, START_SLOT=start_s, num_warps=4)
        assert use_sparse and pre_wte
        words_buf, cnt_buf, last_seen, step_buf = get_sparse_state(wire.device)
        ve5_off = 4096 * (512 + 64)
        ve7_off = 4096 * (2 * 512 + 64)
        _pack_sparse_ve_persist_k[(64, 2 if skip_ve1 else 3)](
            dest5, wire[self.table_offset:], divisor,
            words_buf, cnt_buf, last_seen, step_buf,
            VE5_OFF=ve5_off, VE7_OFF=ve7_off, TBL_OFF=(1 if skip_ve1 else 0), GRID_S=64, num_warps=4)


def _products(inputs, credits, outputs, tokens, width, d, alpha, zero, *, credit_stride=None, algo=-1):
    """outputs[j] = bf16(alpha * credits[j]^T @ inputs[j]) for every j by one cublasGemmBatchedEx call."""
    count = len(outputs)
    dev = alpha.device
    ensure_pre_tables(dev)
    ptrs = [x.data_ptr() for x in inputs] + [x.data_ptr() for x in credits] + [x.data_ptr() for x in outputs]
    addr, _keep = _alloc_table_addr(ptrs, dev)
    gemm, get_mode, set_mode = _blas()
    handle = torch.cuda.current_blas_handle()
    original = ctypes.c_int()
    if get_mode(handle, ctypes.byref(original)) or set_mode(handle, 1):
        raise RuntimeError('cannot set the cuBLAS pointer mode')
    try:
        status = gemm(handle, 0, 1, d, width, tokens,
                      alpha.data_ptr(), addr, 14, d, addr + 8 * count, 14, width if credit_stride is None else credit_stride,
                      zero.data_ptr(), addr + 16 * count, 14, d, count, 68, algo)
        if status:
            raise RuntimeError(f'cublasGemmBatchedEx returned status {status}')
    finally:
        if set_mode(handle, original.value):
            raise RuntimeError('cannot restore the cuBLAS pointer mode')


ACTIVE_ATTENTION_LAYERS = (1, 4, 5, 7)
CUT_WINDOWS = ((1, 4, 5), (7,))


@triton.jit
def _compact_b7_k_k(Key7, OutK, N_TOK: tl.constexpr, BT: tl.constexpr, GROUPS: tl.constexpr = 3, SYM44: tl.constexpr = False):
    t = tl.program_id(0) * BT + tl.arange(0, BT)
    g = tl.program_id(1)
    d = tl.arange(0, 64)
    base = t[:, None].to(tl.int64) * 512 + d[None, :]
    if SYM44:
        h0 = g * 256
        v = 0.25 * (tl.load(Key7 + base + h0, eviction_policy='evict_first').to(tl.float32) +
                    tl.load(Key7 + base + h0 + 64, eviction_policy='evict_first').to(tl.float32) +
                    tl.load(Key7 + base + h0 + 128, eviction_policy='evict_first').to(tl.float32) +
                    tl.load(Key7 + base + h0 + 192, eviction_policy='evict_first').to(tl.float32))
    elif GROUPS == 2:
        if g == 0:
            v = 0.5 * (tl.load(Key7 + base, eviction_policy='evict_first').to(tl.float32) +
                       tl.load(Key7 + base + 64, eviction_policy='evict_first').to(tl.float32))
        else:
            v = 0.25 * (tl.load(Key7 + base + 128, eviction_policy='evict_first').to(tl.float32) +
                        tl.load(Key7 + base + 192, eviction_policy='evict_first').to(tl.float32) +
                        tl.load(Key7 + base + 256, eviction_policy='evict_first').to(tl.float32) +
                        tl.load(Key7 + base + 320, eviction_policy='evict_first').to(tl.float32))
    else:
        if g < 2:
            h0 = g * 128
            v = 0.5 * (tl.load(Key7 + base + h0, eviction_policy='evict_first').to(tl.float32) +
                       tl.load(Key7 + base + h0 + 64, eviction_policy='evict_first').to(tl.float32))
        else:
            v = 0.25 * (tl.load(Key7 + base + 256, eviction_policy='evict_first').to(tl.float32) +
                        tl.load(Key7 + base + 320, eviction_policy='evict_first').to(tl.float32) +
                        tl.load(Key7 + base + 384, eviction_policy='evict_first').to(tl.float32) +
                        tl.load(Key7 + base + 448, eviction_policy='evict_first').to(tl.float32))
    dst = t[:, None].to(tl.int64) * 512 + g * 64 + d[None, :]
    tl.store(OutK + dst, v.to(tl.bfloat16), eviction_policy='evict_first')


def write_attention(qk, value, inputs, scale, wire, reader_offsets, writers, live, aux_stream=None, freeze_b04: bool = False, min_live_blk: int = 0, b6_keep: int = 8, b7_groups: int = 3, b7_sym44: bool = False):
    """Form active dense 512x512 products + compact B7 QK + compact 384x512 B6 QKV (+ B7 V when b7_groups==2)."""
    eff_min = max(min_live_blk, 5 if freeze_b04 else 0)
    query, key = qk.unbind(0)
    _, tokens, d = query.shape
    alpha, zero = scale
    writer_credits, writer_inputs, writer_offsets = writers
    a, b, c = [], [], []
    def product(x, error, offset):
        a.append(x)
        b.append(error)
        c.append(wire[offset:offset + d * d])
    in7 = None
    in6 = None
    compact_v7 = (b7_groups == 2 and b6_keep == 6 and not b7_sym44)
    for group, layer in enumerate(ACTIVE_ATTENTION_LAYERS):
        if layer < eff_min:
            continue
        if layer == 7:
            in7 = inputs[group]
            if not compact_v7:
                product(inputs[group], value[layer - 1], reader_offsets[3 * layer + 2])
        elif layer == 6 and b6_keep < 8:
            in6 = inputs[group]
        else:
            if layer >= 4:
                product(inputs[group], query[layer], reader_offsets[3 * layer])
            if layer != 1:
                product(inputs[group], key[layer], reader_offsets[3 * layer + 1])
            product(inputs[group], value[layer - 1], reader_offsets[3 * layer + 2])
        product(writer_inputs[group], writer_credits[group], writer_offsets[group])
    if b7_sym44 and tokens >= 8192:
        k7_c = key[7]
    else:
        k7_c = torch.empty((tokens, d), device=key.device, dtype=key.dtype)
        _compact_b7_k_k[(tokens // 16, b7_groups)](key[7], k7_c, N_TOK=tokens, BT=16, GROUPS=b7_groups, SYM44=b7_sym44, num_warps=4)
    _products(a, b, c, tokens, d, d, alpha, zero, algo=(5 if tokens <= 8192 else 3))
    q7_off = reader_offsets[3 * 7]
    k7_off = reader_offsets[3 * 7 + 1]
    w7 = b7_groups * 64
    if in6 is not None and b6_keep == b7_groups:
        q6_off, k6_off, v6_off = reader_offsets[3 * 6:3 * 6 + 3]
        offsets = (q7_off, k7_off, q6_off, k6_off, v6_off)
        _products([in7, in7, in6, in6, in6], [query[7], k7_c, query[6], key[6], value[5]],
                  [wire[off:off + w7 * d] for off in offsets], tokens, w7, d, alpha, zero,
                  credit_stride=d, algo=-1)
        return
    _products([in7, in7], [query[7], k7_c],
              [wire[q7_off:q7_off + w7 * d], wire[k7_off:k7_off + w7 * d]],
              tokens, w7, d, alpha, zero, credit_stride=d, algo=-1)
    if in6 is not None:
        d6 = b6_keep * 64
        q6_off, k6_off, v6_off = reader_offsets[3 * 6], reader_offsets[3 * 6 + 1], reader_offsets[3 * 6 + 2]
        if compact_v7:
            v7_off = reader_offsets[3 * 7 + 2]
            _products([in6, in6, in6, in7], [query[6], key[6], value[5], value[6]],
                      [wire[q6_off:q6_off + d6 * d], wire[k6_off:k6_off + d6 * d], wire[v6_off:v6_off + d6 * d], wire[v7_off:v7_off + d6 * d]],
                      tokens, d6, d, alpha, zero, credit_stride=d, algo=-1)
        else:
            _products([in6, in6, in6], [query[6], key[6], value[5]],
                      [wire[q6_off:q6_off + d6 * d], wire[k6_off:k6_off + d6 * d], wire[v6_off:v6_off + d6 * d]],
                      tokens, d6, d, alpha, zero, credit_stride=d, algo=-1)


def writer_mlp_b1_only(writer1, act1, scale, out1):
    """Single-layer B1 c_proj BF16 GEMM (launched concurrently on idle _tv_stream in frz1 to preserve 2-wave B4..7!)."""
    tokens, features = act1.shape
    width = writer1.shape[-1]
    alpha, zero = scale
    _product(act1, writer1, out1, tokens, width, features, alpha, zero)


def writer_mlp_products(writers, activations, scale, owner, freeze_b04: bool = False, min_live_blk: int = 0, keep_b1: bool = False):
    """Write active bf16 MLP writer (c_proj) gradients directly into owner packets."""
    eff_min = max(min_live_blk, 5 if freeze_b04 else 0)
    tokens, features = activations[6].shape
    width = writers[6].shape[-1]
    alpha, zero = scale
    if eff_min >= 4:
        live = (6, 7) if eff_min >= 6 else ((5, 6, 7) if eff_min >= 5 else (4, 5, 6, 7))
        if keep_b1:
            live = (1,) + live
        _products([activations[i] for i in live], [writers[i] for i in live], [owner[i][1] for i in live],
                  tokens, width, features, alpha, zero, algo=(3 if tokens <= 4096 else (0 if tokens <= 8192 else 17)))
        return
    if eff_min >= 1:
        live = (1, 4, 5, 6, 7)
        _products([activations[i] for i in live], [writers[i] for i in live], [owner[i][1] for i in live],
                  tokens, width, features, alpha, zero, algo=(3 if tokens <= 4096 else (0 if tokens <= 8192 else 17)))
        return
    live = (1, 4, 5, 6, 7)
    _product(activations[0], writers[0], owner[0][1], tokens, width, INPUT_UNITS, alpha, zero)
    _products([activations[i] for i in live], [writers[i] for i in live], [owner[i][1] for i in live],
              tokens, width, features, alpha, zero, algo=(3 if tokens <= 4096 else (0 if tokens <= 8192 else 17)))




@triton.jit
def _qtrans_n2_5L_e4m3_k(N2Stack, Dst, K: tl.constexpr, BK: tl.constexpr, BD: tl.constexpr, SCALE: tl.constexpr, MIN_LIVE_BLK: tl.constexpr = 0):
    """Quantize+transpose RMS-normalized n2_stack for live MLP layers -> [nb, 512, K] E4M3."""
    pk = tl.program_id(0)
    pd = tl.program_id(1)
    pb = tl.program_id(2)
    layer = (pb + MIN_LIVE_BLK) if MIN_LIVE_BLK >= 4 else tl.where(pb == 0, 1, pb + 3)
    ks = pk * BK + tl.arange(0, BK)
    ds = pd * BD + tl.arange(0, BD)
    src_off = (layer.to(tl.int64) * K + ks[:, None].to(tl.int64)) * 512 + ds[None, :].to(tl.int64)
    v = tl.load(N2Stack + src_off, eviction_policy='evict_first').to(tl.float32) * SCALE
    v = tl.clamp(v, -448.0, 448.0).to(tl.float8e4nv)
    dst_off = (pb.to(tl.int64) * 512 + ds[:, None].to(tl.int64)) * K + ks[None, :].to(tl.int64)
    tl.store(Dst + dst_off, tl.trans(v))


def prepare_n2_5L_e4m3_t(n2_stack: torch.Tensor, n2_scale: float = 32.0, freeze_b04: bool = False, min_live_blk: int = 0) -> torch.Tensor:
    """Pre-quantize and transpose n2_stack for live MLP layers to [nb, 512, K] E4M3."""
    eff_min = max(min_live_blk, 5 if freeze_b04 else 0)
    k = n2_stack.shape[1]
    nb = (8 - eff_min) if eff_min >= 4 else 5
    dst = torch.empty((nb, 512, k), device=n2_stack.device, dtype=torch.float8_e4m3fn)
    if k <= 4096:
        _qtrans_n2_5L_e4m3_k[(k // 64, 512 // 64, nb)](n2_stack, dst, K=k, BK=64, BD=64, SCALE=n2_scale, MIN_LIVE_BLK=eff_min, num_warps=4)
    elif k <= 8192:
        _qtrans_n2_5L_e4m3_k[(k // 128, 512 // 64, nb)](n2_stack, dst, K=k, BK=128, BD=64, SCALE=n2_scale, MIN_LIVE_BLK=eff_min, num_warps=8)
    else:
        _qtrans_n2_5L_e4m3_k[(k // 64, 512 // 128, nb)](n2_stack, dst, K=k, BK=64, BD=128, SCALE=n2_scale, MIN_LIVE_BLK=eff_min, num_warps=4)
    return dst



@gluon.jit
def _wgmma_s4_kloop(
    a_desc, b_desc, asm, bsm, bar,
    a_row0, b_row0, k0,
    N_ITERS: gl.constexpr, STAGES: gl.constexpr, BK: gl.constexpr, NBYTES: gl.constexpr,
    BM: gl.constexpr, BN: gl.constexpr, mma_l: gl.constexpr,
):
    for si in gl.static_range(STAGES):
        mbarrier.init(bar.index(si), count=1)
        mbarrier.expect(bar.index(si), NBYTES)
        tma.async_copy_global_to_shared(a_desc, [a_row0, (k0 + si) * BK], bar.index(si), asm.index(si))
        tma.async_copy_global_to_shared(b_desc, [b_row0, (k0 + si) * BK], bar.index(si), bsm.index(si))

    acc = gl.zeros([BM, BN], gl.float32, mma_l)
    mbarrier.wait(bar.index(0), 0)
    acc = warpgroup_mma(asm.index(0), bsm.index(0).permute((1, 0)), acc, use_acc=False, is_async=True)

    for si in gl.static_range(1, STAGES):
        mbarrier.wait(bar.index(si), 0)
        acc = warpgroup_mma(asm.index(si), bsm.index(si).permute((1, 0)), acc, is_async=True)
        acc = warpgroup_mma_wait(1, deps=[acc])
        gl.thread_barrier()
        mbarrier.expect(bar.index(si - 1), NBYTES)
        tma.async_copy_global_to_shared(a_desc, [a_row0, (k0 + si - 1 + STAGES) * BK], bar.index(si - 1), asm.index(si - 1))
        tma.async_copy_global_to_shared(b_desc, [b_row0, (k0 + si - 1 + STAGES) * BK], bar.index(si - 1), bsm.index(si - 1))

    phase = 1
    for outer in range(STAGES, N_ITERS, STAGES):
        for si in gl.static_range(STAGES):
            it = outer + si
            mbarrier.wait(bar.index(si), phase)
            acc = warpgroup_mma(asm.index(si), bsm.index(si).permute((1, 0)), acc, is_async=True)
            acc = warpgroup_mma_wait(1, deps=[acc])
            k_next = it - 1 + STAGES
            if k_next < N_ITERS:
                gl.thread_barrier()
                prev = (si - 1) % STAGES
                mbarrier.expect(bar.index(prev), NBYTES)
                tma.async_copy_global_to_shared(a_desc, [a_row0, (k0 + k_next) * BK], bar.index(prev), asm.index(prev))
                tma.async_copy_global_to_shared(b_desc, [b_row0, (k0 + k_next) * BK], bar.index(prev), bsm.index(prev))
        phase = phase ^ 1

    acc = warpgroup_mma_wait(0, deps=[acc])
    for si in gl.static_range(STAGES):
        mbarrier.invalidate(bar.index(si))
    return acc


@gluon.jit
def _reader_mlp_fp8_5l_fullq_128x256_k(
    a_desc, b_desc, BaseWire, QBuf, Alpha,
    M: gl.constexpr, N: gl.constexpr, K: gl.constexpr,
    STAGES: gl.constexpr, INV_SCALE: gl.constexpr,
    OFF0: gl.constexpr, OFF1: gl.constexpr, OFF2: gl.constexpr, OFF3: gl.constexpr, OFF4: gl.constexpr,
):
    """132-SM Full+Quarter 2-WG 128x256x128 STAGES=4 FP8 TMA WGMMA for all 5 full MLP layers (B1,4,5,6,7)."""
    BM: gl.constexpr = 128
    BN: gl.constexpr = 256
    BK: gl.constexpr = 128
    NW: gl.constexpr = 8
    N_ITERS: gl.constexpr = K // BK
    Q_ITERS: gl.constexpr = N_ITERS // 4
    NN: gl.constexpr = N // BN
    NT_PER_B: gl.constexpr = (M // BM) * NN

    pid = gl.program_id(0)
    asm = gl.allocate_shared_memory(gl.float8e5, [STAGES, BM, BK], a_desc.layout)
    bsm = gl.allocate_shared_memory(gl.float8e4nv, [STAGES, BN, BK], b_desc.layout)
    bar = gl.allocate_shared_memory(gl.int64, [STAGES, 1], mbarrier.MBarrierLayout())
    NBYTES: gl.constexpr = BM * BK + BN * BK
    mma_l: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 32])
    st_lay: gl.constexpr = gl.BlockedLayout([1, 8], [1, 32], [NW, 1], [1, 0])
    ep_l: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BM, BN], gl.bfloat16)
    rm_loc = gl.arange(0, BM, gl.SliceLayout(1, st_lay))
    rn_loc = gl.arange(0, BN, gl.SliceLayout(0, st_lay))
    sc = gl.load(Alpha) * INV_SCALE

    pid_b = pid // NT_PER_B
    pid_mn = pid % NT_PER_B
    m0 = (pid_mn // NN) * BM
    n0 = (pid_mn % NN) * BN
    acc = _wgmma_s4_kloop(a_desc, b_desc, asm, bsm, bar, pid_b * M + m0, pid_b * N + n0, 0,
                          N_ITERS, STAGES, BK, NBYTES, BM, BN, mma_l)
    base_b = gl.where(pid_b == 0, OFF0,
             gl.where(pid_b == 1, OFF1,
             gl.where(pid_b == 2, OFF2,
             gl.where(pid_b == 3, OFF3, OFF4)))).to(gl.int64)
    gl.thread_barrier()
    ep_sm = bsm._reinterpret(gl.bfloat16, [2, BM, BN], ep_l).index(0)
    ep_sm.store((acc * sc).to(gl.bfloat16))
    gl.thread_barrier()
    out_v = ep_sm.load(st_lay)
    gl.store(BaseWire + base_b + (m0 + rm_loc)[:, None].to(gl.int64) * N + (n0 + rn_loc)[None, :].to(gl.int64), out_v)

    if pid < 112:
        gl.thread_barrier()
        q_tile = pid // 4
        q_idx = pid % 4
        k0 = q_idx * Q_ITERS
        tile2 = 132 + q_tile
        pid_mn2 = tile2 % NT_PER_B
        m0_2 = (pid_mn2 // NN) * BM
        n0_2 = (pid_mn2 % NN) * BN
        acc2 = _wgmma_s4_kloop(a_desc, b_desc, asm, bsm, bar, 4 * M + m0_2, 4 * N + n0_2, k0,
                               Q_ITERS, STAGES, BK, NBYTES, BM, BN, mma_l)
        gl.thread_barrier()
        ep_sm.store((acc2 * sc).to(gl.bfloat16))
        gl.thread_barrier()
        out_v2 = ep_sm.load(st_lay)
        q_slot = (q_tile * 4 + q_idx).to(gl.int64)
        gl.store(QBuf + (q_slot * BM + rm_loc[:, None].to(gl.int64)) * BN + rn_loc[None, :].to(gl.int64), out_v2)


@triton.jit
def _reduce_q4_5l_wire_k(QBuf, BaseWire, OFF4: tl.constexpr, N: tl.constexpr):
    """1-wave 112-CTA reduction of 28 quarter-split L7 tiles into BaseWire."""
    q_tile = tl.program_id(0)
    rb = tl.program_id(1)
    rm = rb * 32 + tl.arange(0, 32)
    rn = tl.arange(0, 256)
    base_q = q_tile.to(tl.int64) * (4 * 128 * 256) + rm[:, None].to(tl.int64) * 256 + rn[None, :].to(tl.int64)
    stride_q: tl.constexpr = 128 * 256
    s0 = tl.load(QBuf + base_q, eviction_policy='evict_first').to(tl.float32)
    s1 = tl.load(QBuf + base_q + stride_q, eviction_policy='evict_first').to(tl.float32)
    s2 = tl.load(QBuf + base_q + 2 * stride_q, eviction_policy='evict_first').to(tl.float32)
    s3 = tl.load(QBuf + base_q + 3 * stride_q, eviction_policy='evict_first').to(tl.float32)
    val = ((s0 + s1) + (s2 + s3)).to(tl.bfloat16)
    tile2 = 132 + q_tile
    pid_mn2 = tile2 % 32
    m0 = (pid_mn2 // 2) * 128
    n0 = (pid_mn2 % 2) * 256
    tl.store(BaseWire + OFF4 + (m0 + rm)[:, None].to(gl.int64) * N + (n0 + rn)[None, :].to(gl.int64), val)


@gluon.jit
def _reader_mlp_fp8_wire_128x256_k(
    a_desc, b_desc, BaseWire, Alpha,
    M: gl.constexpr, N: gl.constexpr, K: gl.constexpr,
    STAGES: gl.constexpr, INV_SCALE: gl.constexpr,
    OFF0: gl.constexpr, OFF1: gl.constexpr, OFF2: gl.constexpr, OFF3: gl.constexpr, OFF4: gl.constexpr,
):
    """1-wave 2-WG 128x256x128 STAGES=4 FP8 TMA WGMMA for Long (nb<=4: 128/96 CTAs <= 132 SMs, halves A traffic!)."""
    BM: gl.constexpr = 128
    BN: gl.constexpr = 256
    BK: gl.constexpr = 128
    NW: gl.constexpr = 8
    pid_mn = gl.program_id(0)
    pid_b = gl.program_id(1)
    NN: gl.constexpr = N // BN
    pm = pid_mn // NN
    pn = pid_mn % NN
    m0 = pm * BM
    n0 = pn * BN
    a_row0 = pid_b * M + m0
    b_row0 = pid_b * N + n0
    N_ITERS: gl.constexpr = K // BK

    asm = gl.allocate_shared_memory(gl.float8e5, [STAGES, BM, BK], a_desc.layout)
    bsm = gl.allocate_shared_memory(gl.float8e4nv, [STAGES, BN, BK], b_desc.layout)
    bar = gl.allocate_shared_memory(gl.int64, [STAGES, 1], mbarrier.MBarrierLayout())
    NBYTES: gl.constexpr = BM * BK + BN * BK

    for si in gl.static_range(STAGES):
        mbarrier.init(bar.index(si), count=1)
        mbarrier.expect(bar.index(si), NBYTES)
        tma.async_copy_global_to_shared(a_desc, [a_row0, si * BK], bar.index(si), asm.index(si))
        tma.async_copy_global_to_shared(b_desc, [b_row0, si * BK], bar.index(si), bsm.index(si))

    mma_l: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[NW, 1], instr_shape=[16, BN, 32])
    acc = gl.zeros([BM, BN], gl.float32, mma_l)
    mbarrier.wait(bar.index(0), 0)
    acc = warpgroup_mma(asm.index(0), bsm.index(0).permute((1, 0)), acc, use_acc=False, is_async=True)

    for si in gl.static_range(1, STAGES):
        mbarrier.wait(bar.index(si), 0)
        acc = warpgroup_mma(asm.index(si), bsm.index(si).permute((1, 0)), acc, is_async=True)
        acc = warpgroup_mma_wait(1, deps=[acc])
        gl.thread_barrier()
        mbarrier.expect(bar.index(si - 1), NBYTES)
        tma.async_copy_global_to_shared(a_desc, [a_row0, (si - 1 + STAGES) * BK], bar.index(si - 1), asm.index(si - 1))
        tma.async_copy_global_to_shared(b_desc, [b_row0, (si - 1 + STAGES) * BK], bar.index(si - 1), bsm.index(si - 1))

    FULL_END: gl.constexpr = (N_ITERS // STAGES) * STAGES
    phase = 1
    for outer in range(STAGES, FULL_END, STAGES):
        for si in gl.static_range(STAGES):
            it = outer + si
            mbarrier.wait(bar.index(si), phase)
            acc = warpgroup_mma(asm.index(si), bsm.index(si).permute((1, 0)), acc, is_async=True)
            acc = warpgroup_mma_wait(1, deps=[acc])
            k_next = it - 1 + STAGES
            if k_next < N_ITERS:
                gl.thread_barrier()
                prev = (si - 1) % STAGES
                mbarrier.expect(bar.index(prev), NBYTES)
                tma.async_copy_global_to_shared(a_desc, [a_row0, k_next * BK], bar.index(prev), asm.index(prev))
                tma.async_copy_global_to_shared(b_desc, [b_row0, k_next * BK], bar.index(prev), bsm.index(prev))
        phase = phase ^ 1

    REM: gl.constexpr = N_ITERS - FULL_END
    for si in gl.static_range(REM):
        mbarrier.wait(bar.index(si), phase)
        acc = warpgroup_mma(asm.index(si), bsm.index(si).permute((1, 0)), acc, is_async=True)
        acc = warpgroup_mma_wait(1, deps=[acc])

    acc = warpgroup_mma_wait(0, deps=[acc])
    for si in gl.static_range(STAGES):
        mbarrier.invalidate(bar.index(si))

    sc = gl.load(Alpha) * INV_SCALE
    base_b = gl.where(pid_b == 0, OFF0,
             gl.where(pid_b == 1, OFF1,
             gl.where(pid_b == 2, OFF2,
             gl.where(pid_b == 3, OFF3, OFF4)))).to(gl.int64)
    st_lay: gl.constexpr = gl.BlockedLayout([1, 8], [1, 32], [NW, 1], [1, 0])
    gl.thread_barrier()
    ep_l: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BM, BN], gl.bfloat16)
    ep_sm = bsm._reinterpret(gl.bfloat16, [1, BM, BN], ep_l).index(0)
    ep_sm.store((acc * sc).to(gl.bfloat16))
    gl.thread_barrier()
    out_v = ep_sm.load(st_lay)
    rm = m0 + gl.arange(0, BM, gl.SliceLayout(1, st_lay))
    rn = n0 + gl.arange(0, BN, gl.SliceLayout(0, st_lay))
    gl.store(BaseWire + base_b + rm[:, None].to(gl.int64) * N + rn[None, :].to(gl.int64), out_v)


def reader_mlp_products_fp8_t(fc0, fc_e5m2_t, n2_stack, scale, owner, n2_f8_t=None,
                              fc_scale: float = 256.0, n2_scale: float = 32.0, freeze_b04: bool = False, min_live_blk: int = 0):
    """Write active MLP reader gradients via BF16 cuBLAS (L0) and Hopper FP8 TMA WGMMA."""
    eff_min = max(min_live_blk, 5 if freeze_b04 else 0)
    nb, features, tokens = fc_e5m2_t.shape
    width = n2_stack[0].shape[-1]
    alpha, zero = scale
    if eff_min == 0:
        _product(n2_stack[0], fc0, owner[0][0], tokens, INPUT_UNITS, width, alpha, zero)
    if n2_f8_t is None:
        n2_f8_t = prepare_n2_5L_e4m3_t(n2_stack, n2_scale=n2_scale, min_live_blk=eff_min)
    live = (6, 7) if eff_min >= 6 else ((5, 6, 7) if eff_min >= 5 else ((4, 5, 6, 7) if eff_min >= 4 else (1, 4, 5, 6, 7)))
    base_t = owner[live[0]][0].flatten()
    base_ptr = base_t.data_ptr()
    offs = tuple((owner[i][0].data_ptr() - base_ptr) // 2 for i in live)
    while len(offs) < 5:
        offs = offs + (offs[-1],)
    if nb == 5 and features == 2048 and width == 512 and tokens >= 4096 and (tokens % 2048 == 0):
        q_buf = _get_sk_qbuf(fc_e5m2_t.device)
        af_d = TensorDescriptor.from_tensor(fc_e5m2_t.view(-1, tokens), [128, 128],
                                            gl.NVMMASharedLayout.get_default_for([128, 128], gl.float8e5))
        bf_d = TensorDescriptor.from_tensor(n2_f8_t.view(-1, tokens), [256, 128],
                                            gl.NVMMASharedLayout.get_default_for([256, 128], gl.float8e4nv))
        _reader_mlp_fp8_5l_fullq_128x256_k[(132,)](
            af_d, bf_d, base_t, q_buf, alpha, features, width, tokens,
            4, 1.0 / (fc_scale * n2_scale),
            offs[0], offs[1], offs[2], offs[3], offs[4], num_warps=8)
        _reduce_q4_5l_wire_k[(28, 4)](q_buf, base_t, OFF4=offs[4], N=width, num_warps=4)
    elif nb <= 4 and tokens >= 8192:
        af_d = TensorDescriptor.from_tensor(fc_e5m2_t.view(-1, tokens), [128, 128],
                                            gl.NVMMASharedLayout.get_default_for([128, 128], gl.float8e5))
        bf_d = TensorDescriptor.from_tensor(n2_f8_t.view(-1, tokens), [256, 128],
                                            gl.NVMMASharedLayout.get_default_for([256, 128], gl.float8e4nv))
        _reader_mlp_fp8_wire_128x256_k[((features // 128) * (width // 256), nb)](
            af_d, bf_d, base_t, alpha, features, width, tokens,
            (4 if tokens >= 16384 else 3), 1.0 / (fc_scale * n2_scale),
            offs[0], offs[1], offs[2], offs[3], offs[4], num_warps=8)
    else:
        raise AssertionError(f"Unexpected MLP reader shape: nb={nb}, tokens={tokens}")





@triton.jit
def _pick(ptrs, slot):
    out = ptrs[0]
    for i in tl.static_range(1, 4):
        out = tl.where(slot == i, ptrs[i], out)
    return out


@triton.jit
def _tanh(value):
    return tl.inline_asm_elementwise('tanh.approx.f32 $0, $1;', '=r,r', [value], tl.float32, True, 1)


@triton.jit
def _packed(Blocks, Weights, Dots, Squares, Out, N: tl.constexpr, BT: tl.constexpr, SLOT_OFF: tl.constexpr = 0):
    slot = tl.program_id(1) + SLOT_OFF
    if slot == 1:
        return
    token = tl.program_id(0) * BT + tl.arange(0, BT)
    row = slot * N + token
    X, W = _pick(Blocks, slot), _pick(Weights, slot)
    pair = tl.arange(0, 16)
    first = tl.load(X + token[:, None] * 512 + pair[None, :]).to(tl.float32)
    second = tl.load(X + token[:, None] * 512 + pair[None, :] + 16).to(tl.float32)
    sq = tl.load(Squares + 2 * slot * N + token)
    tail = tl.sqrt(tl.load(Squares + (2 * slot + 1) * N + token))
    radius = 0.01 * 512**0.5 * tl.maximum(tl.sqrt(sq), 1.0e-6)
    factor = 2.0 * radius * (1.0 / 512.0)
    moved = sq + radius * radius * (1.0 / 512.0) + 1.1920928955078125e-7
    tail_plus = 0.5 * tl.rsqrt(moved + factor * tail)
    tail_minus = 0.5 * tl.rsqrt(moved - factor * tail)
    u: tl.constexpr = 0.7071067811865476
    projected = u * (first + second)
    other_shift = (u * factor)[:, None] * (first - second)
    other_plus = 0.5 * tl.rsqrt(moved[:, None] + other_shift)
    other_minus = 0.5 * tl.rsqrt(moved[:, None] - other_shift)
    other_sum = tl.full((BT, 16), 0.0, tl.float32)
    shift = factor[:, None] * projected
    norm_plus = 0.5 * tl.rsqrt(moved[:, None] + shift)
    norm_minus = 0.5 * tl.rsqrt(moved[:, None] - shift)
    response = tl.full((BT, 16), 0.0, tl.float32)
    tail_response = tl.full((BT,), 0.0, tl.float32)
    for head in tl.static_range(8):
        wa = tl.load(W + head * 32 + pair).to(tl.float32)
        wb = tl.load(W + head * 32 + pair + 16).to(tl.float32)
        base = tl.sum(first * wa[None, :] + second * wb[None, :], 1)
        credit = tl.load(Dots + row * 8 + head)
        delta = radius[:, None] * (u * (wa + wb))[None, :]
        other_delta = radius[:, None] * (u * (wa - wb))[None, :]
        other_sum += credit[:, None] * (
            _tanh((base[:, None] + other_delta) * other_plus)
            - _tanh((base[:, None] - other_delta) * other_minus)
        )
        response += credit[:, None] * (
            _tanh((base[:, None] + delta) * norm_plus)
            - _tanh((base[:, None] - delta) * norm_minus)
        )
        tail_response += credit * (_tanh(base * tail_plus) - _tanh(base * tail_minus))
    low = (response + other_sum) * (0.5 * u / radius)[:, None]
    high = (response - other_sum) * (0.5 * u / radius)[:, None]
    pos = Out + row[:, None] * 33 + pair[None, :]
    tl.store(pos, low)
    tl.store(pos + 16, high)
    tl.store(Out + row * 33 + 32, tail_response * (0.5 / radius) / tl.maximum(tail, 1.0e-20))


def probe_gate_inputs(blocks, weights, dots, squares, start_slot: int = 0):
    n = dots.numel() // 32
    out = dots.new_empty((4, n, 33))
    bt, nw = 16, (2 if (start_slot >= 2 and n >= 16384) else 4)
    _packed[(n // bt, 4 - start_slot)](tuple(blocks), tuple(weights), dots, squares, out, n, bt, SLOT_OFF=start_slot, num_warps=nw, enable_fp_fusion=True)
    return out
