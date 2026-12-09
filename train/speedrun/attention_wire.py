"""The Cut's bf16 gradient wire: q, k, v, c_proj, MLP and lm_head weight gradients as scaled products (cuBLAS batched
GEMMs on bf16 operands), the embedding tables, ve_gates and lambdas by Triton kernels."""
import ctypes

import torch
from cut_mlp import INPUT_UNITS
import triton
import triton.language as tl
from coordinate_gate import _pick

READERS = ('c_q', 'c_k', 'c_v')
VE_LAYERS = (1, 3, 5, 7)
_cublas = None
_cublas_strided = None
_PRE_TABLES = {}
_NEXT_SLOT = {}
_PENDING_TABLES = []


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
    """Return a GPU pointer to an int64 pointer table containing ptrs.
    During CUDA graph capture, reserves a permanent slot in _PRE_TABLES and defers the H2D fill to
    flush_pending_tables() right after capture exits (zero _addresses kernel launches during replay)."""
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
def _pack(Sums, Wire, Divisor, BLOCK: tl.constexpr):
    """Scale the contiguous fp32 table sums into the bf16 wire and zero Sums in place."""
    at = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    value = tl.load(Sums + at, eviction_policy='evict_first') * (1.0 / tl.load(Divisor))
    tl.store(Sums + at, 0.0, eviction_policy='evict_first')
    tl.store(Wire + at, value.to(tl.bfloat16))

@triton.jit
def _sparse_pack_k(Sums, Wire, Divisor, Ids, WordPlan, DirtyWords, DirtyCount, N_CTAS: tl.constexpr):
    """Scale ONLY the U active words from fp32 Sums into bf16 Wire, zero Sums in place, and record dirty words."""
    pid = tl.program_id(0)
    tid = tl.program_id(1)
    u = tl.load(WordPlan + 2 * 4096).to(tl.int32)
    inv = 1.0 / tl.load(Divisor).to(tl.float32)
    if tid == 1:
        if pid == 0:
            tl.store(DirtyCount, u)
        col64 = tl.arange(0, 64).to(tl.int64)
        for s1 in range(pid, u, N_CTAS):
            pos1 = tl.load(WordPlan + s1).to(tl.int32)
            w1 = tl.load(Ids + pos1).to(tl.int64)
            tl.store(DirtyWords + s1, w1.to(tl.int16))
            off64 = (4096 * 512) + w1 * 64 + col64
            v64 = tl.load(Sums + off64, eviction_policy='evict_first') * inv
            tl.store(Sums + off64, 0.0, eviction_policy='evict_first')
            tl.store(Wire + off64, v64.to(tl.bfloat16))
        return
    base512 = tl.where(tid == 0, 0,
              tl.where(tid == 2, 4096 * 576,
              tl.where(tid == 3, 4096 * 1088, 4096 * 1600))).to(tl.int64)
    col512 = tl.arange(0, 512).to(tl.int64)
    for s2 in range(pid, u, N_CTAS):
        pos2 = tl.load(WordPlan + s2).to(tl.int32)
        w2 = tl.load(Ids + pos2).to(tl.int64)
        off512 = base512 + w2 * 512 + col512
        v512 = tl.load(Sums + off512, eviction_policy='evict_first') * inv
        tl.store(Sums + off512, 0.0, eviction_policy='evict_first')
        tl.store(Wire + off512, v512.to(tl.bfloat16))



@triton.jit
def _wte_scatter_kernel(Ids, Err, Dst, BT: tl.constexpr, BD: tl.constexpr):
    """Dst[Ids[t]] += Err[t] for every token t (wte's gradient rows), by atomic adds: tokens that share an id are
    summed in no fixed order."""
    tok = tl.program_id(0) * BT + tl.arange(0, BT)
    d_off = tl.program_id(1) * BD + tl.arange(0, BD)
    ids = tl.load(Ids + tok).to(tl.int32)
    vals = tl.load(Err + tok[:, None].to(tl.int64) * 512 + d_off[None, :], eviction_policy='evict_first').to(tl.float32)
    tl.atomic_add(Dst + ids[:, None].to(tl.int64) * 512 + d_off[None, :], vals, sem='relaxed')


@triton.jit
def _ve_gate_splitk_reduce(Zs, Xs, Dots, Part, N_TOK: tl.constexpr, SK: tl.constexpr,
                          VEs=None, VCs=None):
    """Accumulate each gate's finite-response gradient over a token chunk. The Cut supplies value-credit
    dots directly. Identity forms the same dots from its value embeddings and value credits."""
    sk = tl.program_id(0)
    slot = tl.program_id(1)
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
                         Gates: tl.constexpr, ResidOff: tl.constexpr, X0Off: tl.constexpr, SK: tl.constexpr):
    """Sums the partials; writes the ve_gates' and the lambdas' gradients, divided by Divisor, into the bf16 wire."""
    inv = 1.0 / tl.load(Divisor).to(tl.float32)
    idx = tl.arange(0, 256)
    hd = idx // 32
    ch = idx % 32
    for slot in tl.static_range(4):
        s = tl.zeros((256,), dtype=tl.float32)
        for sk in tl.static_range(SK):
            s += tl.load(Part + ((slot * 8 + hd) * SK + sk) * 32 + ch)
        tl.store(Wire + Gates[slot] + idx, (s * inv).to(tl.bfloat16))
    r8 = tl.arange(0, 8)
    tl.store(Wire + ResidOff + r8, (tl.load(Resid + r8).to(tl.float32) * inv).to(tl.bfloat16))
    tl.store(Wire + X0Off + r8, (tl.load(X0Lam + r8).to(tl.float32) * inv).to(tl.bfloat16))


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

    def allocate(self, tensor):
        return torch.empty(self.size, device=tensor.device, dtype=torch.bfloat16)

    def write_lm_head(self, error, inputs, wire, lm_scale):
        """lm_head's gradient, bf16(alpha * error^T @ inputs), into the wire. lm_scale: (alpha, zero) on the device."""
        alpha_lm, zero = lm_scale
        vocab, d = error.shape[-1], inputs.shape[-1]
        tok = error.numel() // vocab
        _products([inputs], [error], [wire.narrow(0, self.lm_head_offset, vocab * d)], tok, vocab, d, alpha_lm, zero, algo=(3 if tok <= 4096 else 110))

    def scatter_wte_only(self, ids, emb_err, dest5, divisor=None, wire=None):
        n_tok = ids.numel()
        wte_n = 4096 * 512
        _wte_scatter_kernel[(triton.cdiv(n_tok, 4), 1)](ids, emb_err, dest5[-wte_n:], BT=4, BD=512, num_warps=4)
        if divisor is not None and wire is not None:
            ve_n = dest5.numel() - wte_n
            _pack[(wte_n // 4096,)](dest5[ve_n:], wire[self.table_offset + ve_n:], divisor, BLOCK=4096, num_warps=8)

    def ve_gate_reduce_only(self, ve_z, ve_x, gate_dots, n_tok, device):
        part = torch.empty((4 * 8 * 8 * 32,), device=device, dtype=torch.float32)
        _ve_gate_splitk_reduce[(8, 4, 8)](tuple(ve_z), tuple(ve_x), gate_dots, part, N_TOK=n_tok, SK=8, num_warps=2)
        return part

    def pack_rest(self, ids, emb_err, dest5, ve_z, ve_x, gate_dots, resid_g, x0_g, divisor, wire,
                  word_plan=None, dirty_words=None, dirty_count=None, pre_wte=False, ve_part=None):
        """The rest of the wire; skips already-hoisted wte scatter / ve_gate splitk reduce when precomputed."""
        n_tok = ids.numel()
        if not pre_wte:
            _wte_scatter_kernel[(triton.cdiv(n_tok, 4), 1)](ids, emb_err, dest5[-4096 * 512:], BT=4, BD=512, num_warps=4)
        if ve_part is None:
            ve_part = torch.empty((4 * 8 * 8 * 32,), device=wire.device, dtype=torch.float32)
            _ve_gate_splitk_reduce[(8, 4, 8)](tuple(ve_z), tuple(ve_x), gate_dots, ve_part, N_TOK=n_tok, SK=8, num_warps=2)
        _ve_gate_finish_pack[(1,)](
            ve_part, resid_g, x0_g, wire, divisor, self.gate_offsets, self.resid_offset, self.x0_offset, SK=8, num_warps=4)
        pack_n = (dest5.numel() - 4096 * 512) if pre_wte else dest5.numel()
        _pack[(pack_n // 4096,)](dest5, wire[self.table_offset:], divisor, BLOCK=4096, num_warps=8)


def _products(inputs, credits, outputs, tokens, width, d, alpha, zero, *, credit_stride=None, algo=-1):
    """outputs[j] = bf16(alpha * credits[j]^T @ inputs[j]) for every j by one cublasGemmBatchedEx call using
    persistent graph-safe pointer tables (zero _addresses Triton launches during graph replay)."""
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


ACTIVE_ATTENTION_LAYERS = (1, 3, 4, 5, 6, 7)
CUT_WINDOWS = ((1, 4, 5, 6), (3, 7))


def write_attention(qk, value, inputs, scale, wire, reader_offsets, writers, live, aux_stream=None):
    """Form dense active products together and overlap the retained block-3 head panels on aux_stream."""
    query, key = qk.unbind(0)
    _, tokens, d = query.shape
    alpha, zero = scale
    writer_credits, writer_inputs, writer_offsets = writers
    a, b, c = [], [], []
    def product(x, error, offset):
        a.append(x)
        b.append(error)
        c.append(wire[offset:offset + d * d])
    for group, layer in enumerate(ACTIVE_ATTENTION_LAYERS):
        if layer == 3:
            continue
        if layer >= 4:
            product(inputs[group], query[layer], reader_offsets[3 * layer])
        if layer != 1 or tokens < 8192:
            product(inputs[group], key[layer], reader_offsets[3 * layer + 1])
        product(inputs[group], value[layer - 1], reader_offsets[3 * layer + 2])
        product(writer_inputs[group], writer_credits[group], writer_offsets[group])

    group = ACTIVE_ATTENTION_LAYERS.index(3)
    key_dst = wire[reader_offsets[10]:reader_offsets[10] + live * d]
    value_dst = wire[reader_offsets[11]:reader_offsets[11] + live * d]
    writer_t = wire[writer_offsets[group]:writer_offsets[group] + live * d].view(live, d)
    a3 = [inputs[group], inputs[group], writer_credits[group]]
    b3 = [key[3], value[2], writer_inputs[group]]
    c3 = [key_dst, value_dst, writer_t]

    if tokens >= 8192:
        _products(a, b, c, tokens, d, d, alpha, zero, algo=-1)
        _products(a3, b3, c3, tokens, live, d, alpha, zero, credit_stride=d, algo=4)
    elif aux_stream is not None:
        cur = torch.cuda.current_stream()
        aux_stream.wait_stream(cur)
        for z in (inputs[group], writer_credits[group], key[3], value[2], writer_inputs[group], wire, alpha, zero):
            z.record_stream(aux_stream)
        with torch.cuda.stream(aux_stream):
            _products(a3, b3, c3, tokens, live, d, alpha, zero, credit_stride=d, algo=99)
        _products(a, b, c, tokens, d, d, alpha, zero, algo=5)
        cur.wait_stream(aux_stream)


def reader_mlp_products(readers, inputs, scale, owner):
    """Write six active bf16 MLP reader (c_fc) gradients directly into owner packets."""
    _, tokens, features = readers.shape
    width = inputs[0].shape[-1]
    alpha, zero = scale
    live = (1, 4, 5, 6, 7)
    _product(inputs[0], readers[0], owner[0][0], tokens, INPUT_UNITS, width, alpha, zero)
    _products([inputs[i] for i in live], [readers[i] for i in live], [owner[i][0] for i in live],
              tokens, features, width, alpha, zero)


def writer_mlp_products(writers, activations, scale, owner):
    """Write six active bf16 MLP writer (c_proj) gradients directly into owner packets."""
    tokens, features = activations[1].shape
    width = writers[0].shape[-1]
    alpha, zero = scale
    live = (1, 4, 5, 6, 7)
    _product(activations[0], writers[0], owner[0][1], tokens, width, INPUT_UNITS, alpha, zero)
    _products([activations[i] for i in live], [writers[i] for i in live], [owner[i][1] for i in live],
              tokens, width, features, alpha, zero, algo=(3 if tokens <= 4096 else 2))


from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import (
    mbarrier, tma, warpgroup_mma, warpgroup_mma_wait,
)
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor


@triton.jit
def _qtrans_n2_5L_e4m3_k(N2Stack, Dst, K: tl.constexpr, BK: tl.constexpr, BD: tl.constexpr, SCALE: tl.constexpr):
    """Quantize+transpose RMS-normalized n2_stack[1,4,5,6,7] [K,512] -> [5,512,K] E4M3 (scale=32.0)!"""
    pk = tl.program_id(0)
    pd = tl.program_id(1)
    pb = tl.program_id(2)
    layer = tl.where(pb == 0, 1, pb + 3)
    ks = pk * BK + tl.arange(0, BK)
    ds = pd * BD + tl.arange(0, BD)
    src_off = (layer.to(tl.int64) * K + ks[:, None].to(tl.int64)) * 512 + ds[None, :].to(tl.int64)
    v = tl.load(N2Stack + src_off, eviction_policy='evict_first').to(tl.float32) * SCALE
    v = tl.clamp(v, -448.0, 448.0).to(tl.float8e4nv)
    dst_off = (pb.to(tl.int64) * 512 + ds[:, None].to(tl.int64)) * K + ks[None, :].to(tl.int64)
    tl.store(Dst + dst_off, tl.trans(v))


def prepare_n2_5L_e4m3_t(n2_stack: torch.Tensor, n2_scale: float = 32.0) -> torch.Tensor:
    """Pre-quantize and transpose n2_stack[1,4,5,6,7] to [5, 512, K] E4M3."""
    k = n2_stack.shape[1]
    dst = torch.empty((5, 512, k), device=n2_stack.device, dtype=torch.float8_e4m3fn)
    if k <= 4096:
        _qtrans_n2_5L_e4m3_k[(k // 64, 512 // 64, 5)](n2_stack, dst, K=k, BK=64, BD=64, SCALE=n2_scale, num_warps=8)
    else:
        _qtrans_n2_5L_e4m3_k[(k // 128, 512 // 64, 5)](n2_stack, dst, K=k, BK=128, BD=64, SCALE=n2_scale, num_warps=8)
    return dst


@gluon.jit
def _reader_mlp_fp8_wire_k(
    a_desc, b_desc, BaseWire, Alpha,
    M: gl.constexpr, N: gl.constexpr, K: gl.constexpr,
    BM: gl.constexpr, BN: gl.constexpr, BK: gl.constexpr,
    STAGES: gl.constexpr, NW: gl.constexpr, INV_SCALE: gl.constexpr,
    OFF0: gl.constexpr, OFF1: gl.constexpr, OFF2: gl.constexpr, OFF3: gl.constexpr, OFF4: gl.constexpr,
):
    """Unrolled Hopper FP8 TMA WGMMA with vectorized STG.128 epilogue."""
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
                mbarrier.expect(bar.index((si - 1) % STAGES), NBYTES)
                tma.async_copy_global_to_shared(a_desc, [a_row0, k_next * BK], bar.index((si - 1) % STAGES), asm.index((si - 1) % STAGES))
                tma.async_copy_global_to_shared(b_desc, [b_row0, k_next * BK], bar.index((si - 1) % STAGES), bsm.index((si - 1) % STAGES))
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
    st_lay: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [NW, 1], [1, 0])
    gl.thread_barrier()
    ep_l: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BM, BN], gl.bfloat16)
    ep_sm = asm._reinterpret(gl.bfloat16, [(STAGES * BK) // (2 * BN), BM, BN], ep_l).index(0)
    ep_sm.store((acc * sc).to(gl.bfloat16))
    gl.thread_barrier()
    out_v = ep_sm.load(st_lay)
    rm = m0 + gl.arange(0, BM, gl.SliceLayout(1, st_lay))
    rn = n0 + gl.arange(0, BN, gl.SliceLayout(0, st_lay))
    gl.store(BaseWire + base_b + rm[:, None].to(gl.int64) * N + rn[None, :].to(gl.int64), out_v)


def reader_mlp_products_fp8_t(fc0, fc_e5m2_t, n2_stack, scale, owner, n2_f8_t=None,
                              fc_scale: float = 256.0, n2_scale: float = 32.0):
    """Write L0 [256,512] via BF16 cuBLAS and L1,4,5,6,7 [2048,512] via Hopper FP8 TMA WGMMA."""
    _, features, tokens = fc_e5m2_t.shape
    width = n2_stack[0].shape[-1]
    alpha, zero = scale
    # Layer 0 exact BF16
    _product(n2_stack[0], fc0, owner[0][0], tokens, INPUT_UNITS, width, alpha, zero)
    # Prepare n2_f8_t if not hoisted earlier
    if n2_f8_t is None:
        n2_f8_t = prepare_n2_5L_e4m3_t(n2_stack, n2_scale=n2_scale)
    # Exact bf16 offsets relative to owner[1][0]
    base_t = owner[1][0].flatten()
    base_ptr = base_t.data_ptr()
    live = (1, 4, 5, 6, 7)
    offs = tuple((owner[i][0].data_ptr() - base_ptr) // 2 for i in live)
    stages = 2 if tokens <= 4096 else 3
    af_d = TensorDescriptor.from_tensor(fc_e5m2_t.view(-1, tokens), [128, 128],
                                        gl.NVMMASharedLayout.get_default_for([128, 128], gl.float8e5))
    bf_d = TensorDescriptor.from_tensor(n2_f8_t.view(-1, tokens), [128, 128],
                                        gl.NVMMASharedLayout.get_default_for([128, 128], gl.float8e4nv))
    _reader_mlp_fp8_wire_k[((features // 128) * (width // 128), 5)](
        af_d, bf_d, base_t, alpha, features, width, tokens,
        128, 128, 128, stages, 4, 1.0 / (fc_scale * n2_scale),
        offs[0], offs[1], offs[2], offs[3], offs[4], num_warps=4)
