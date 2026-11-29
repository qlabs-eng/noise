"""The Cut's bf16 gradient wire: q, k, v, c_proj, MLP and lm_head weight gradients as scaled products, the rest by
Triton kernels."""
import ctypes

import torch
import triton
import triton.language as tl

READERS = ('c_q', 'c_k', 'c_v')
VE_LAYERS = (1, 3, 5, 7)
_cublas = None
_cublas_strided = None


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


def _strided_products(a, stride_a, b, stride_b, c, stride_c, tokens, width, d, credit_stride, count, alpha, zero):
    """c[j] = bf16(alpha * b[j]^T @ a[j]) for j < count by one cublasGemmStridedBatchedEx call; strides in elements."""
    gemm, get_mode, set_mode = _blas_strided()
    handle = torch.cuda.current_blas_handle()
    original = ctypes.c_int()
    if get_mode(handle, ctypes.byref(original)) or set_mode(handle, 1):
        raise RuntimeError('cannot set the cuBLAS pointer mode')
    try:
        status = gemm(handle, 0, 1, d, width, tokens,
                      alpha.data_ptr(), a.data_ptr(), 14, d, stride_a,
                      b.data_ptr(), 14, credit_stride, stride_b,
                      zero.data_ptr(), c.data_ptr(), 14, d, stride_c,
                      count, 68, -1)
        if status:
            raise RuntimeError(f'cublasGemmStridedBatchedEx returned status {status}')
    finally:
        if set_mode(handle, original.value):
            raise RuntimeError('cannot restore the cuBLAS pointer mode')


@triton.jit
def _pack(Inputs, Wire, Divisor, Offsets: tl.constexpr, N: tl.constexpr,
          GROUP: tl.constexpr, BLOCK: tl.constexpr):
    """Wire[Offsets[j] + i] = bf16(Inputs[j][i] * (1 / Divisor)) for GROUP contiguous tensors of N elements."""
    group = tl.program_id(1)
    at = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    inv = 1.0 / tl.load(Divisor).to(tl.float32)
    for j in tl.static_range(GROUP):
        if group == j:
            value = tl.load(Inputs[j] + at, at < N, 0.0, eviction_policy='evict_first').to(tl.float32) * inv
            tl.store(Wire + Offsets[j] + at, value.to(tl.bfloat16), at < N)


@triton.jit
def _wte_scatter_kernel(Ids, Err, Dst, BT: tl.constexpr, BD: tl.constexpr):
    """Dst[Ids[t]] += Err[t] for every token t, by atomic adds in no fixed order."""
    tok = tl.program_id(0) * BT + tl.arange(0, BT)
    d_off = tl.program_id(1) * BD + tl.arange(0, BD)
    ids = tl.load(Ids + tok).to(tl.int32)
    vals = tl.load(Err + tok[:, None].to(tl.int64) * 512 + d_off[None, :], eviction_policy='evict_first').to(tl.float32)
    tl.atomic_add(Dst + ids[:, None].to(tl.int64) * 512 + d_off[None, :], vals, sem='relaxed')


@triton.jit
def _ve_gate_splitk_reduce(
    Z0, Z1, Z2, Z3, X0, X1, X2, X3, Dots, Part,
    N_TOK: tl.constexpr, BT: tl.constexpr, SK: tl.constexpr,
):
    """The four ve_gates' weight gradients as partial sums over SK token chunks: per value table and head, the sum of
    slope * Dots * X; slope: the gate 2 sigmoid(z)'s central difference."""
    sk = tl.program_id(0)
    slot = tl.program_id(1)
    head = tl.program_id(2)
    ch = tl.arange(0, 32)
    acc = tl.zeros((32,), dtype=tl.float32)
    chunk = N_TOK // SK
    t_start = sk * chunk
    d_base = Dots + slot.to(tl.int64) * (N_TOK * 8)
    log2e: tl.constexpr = 1.4426950408889634
    for t0 in range(0, chunk, BT):
        t = t_start + t0 + tl.arange(0, BT)
        if slot == 0:
            z = tl.load(Z0 + t * 8 + head).to(tl.float32)
            xv = tl.load(X0 + t[:, None] * 32 + ch[None, :]).to(tl.float32)
        elif slot == 1:
            z = tl.load(Z1 + t * 8 + head).to(tl.float32)
            xv = tl.load(X1 + t[:, None] * 32 + ch[None, :]).to(tl.float32)
        elif slot == 2:
            z = tl.load(Z2 + t * 8 + head).to(tl.float32)
            xv = tl.load(X2 + t[:, None] * 32 + ch[None, :]).to(tl.float32)
        else:
            z = tl.load(Z3 + t * 8 + head).to(tl.float32)
            xv = tl.load(X3 + t[:, None] * 32 + ch[None, :]).to(tl.float32)
        p = tl.load(d_base + t * 8 + head)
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
    def __init__(self, order):
        offsets = {}
        size = 0
        for name, parameter in order:
            offsets[name] = size
            size += parameter.numel()
        self.size = size
        names = [f'transformer.h.{layer}.attn.{kind}.weight'
                 for layer in range(8) for kind in READERS]
        self.readers = tuple(offsets[name] for name in names)
        writer_names = [f'transformer.h.{i}.attn.c_proj.weight' for i in range(8)]
        self.writers = tuple(offsets[name] for name in writer_names)
        self.lm_head_offset = offsets['lm_head.weight']
        self.five_offsets = tuple(offsets[f'value_embeds.{i}.weight'] for i in VE_LAYERS) + (
            offsets['transformer.wte.weight'],)
        self.gate_offsets = tuple(offsets[f'transformer.h.{i}.attn.ve_gate.weight'] for i in VE_LAYERS)
        self.resid_offset = offsets['resid_lambdas']
        self.x0_offset = offsets['x0_lambdas']

    def allocate(self, tensor):
        return torch.empty(self.size, device=tensor.device, dtype=torch.bfloat16)

    def write_lm_head(self, error, inputs, wire, lm_scale):
        """lm_head's gradient, bf16(alpha * error^T @ inputs), into the wire. lm_scale: (alpha, zero) on the device."""
        alpha_lm, zero = lm_scale
        vocab, d = error.shape[-1], inputs.shape[-1]
        _strided_products(inputs, 0, error, 0, wire.narrow(0, self.lm_head_offset, vocab * d), 0,
                          error.numel() // vocab, vocab, d, vocab, 1, alpha_lm, zero)

    def pack_rest(self, ids, emb_err, dest5, ve_z, ve_x, gate_dots, resid_g, x0_g, divisor, wire):
        """The rest of the wire: the four value tables' and wte's gradients (dest5; wte's is scattered here from the
        tokens' credits emb_err), the ve_gates' and the lambdas'."""
        n_tok = ids.numel()
        _wte_scatter_kernel[(triton.cdiv(n_tok, 16), 1)](ids, emb_err, dest5[4], BT=16, BD=512, num_warps=8)
        part = torch.empty((4 * 8 * 4 * 32,), device=wire.device, dtype=torch.float32)
        _ve_gate_splitk_reduce[(4, 4, 8)](*ve_z, *ve_x, gate_dots, part, N_TOK=n_tok, BT=128, SK=4, num_warps=4)
        _ve_gate_finish_pack[(1,)](
            part, resid_g, x0_g, wire, divisor, self.gate_offsets, self.resid_offset, self.x0_offset, SK=4, num_warps=4)
        n = dest5[0].numel()
        _pack[(triton.cdiv(n, 2048), 5)](
            dest5.unbind(0), wire, divisor, self.five_offsets, n, 5, BLOCK=2048, num_warps=8)


@triton.jit
def _addresses(Inputs, Credits, Destinations, Table, BATCH: tl.constexpr):
    for j in tl.static_range(BATCH):
        tl.store(Table + j, Inputs[j].to(tl.int64))
        tl.store(Table + BATCH + j, Credits[j].to(tl.int64))
        tl.store(Table + 2 * BATCH + j, Destinations[j].to(tl.int64))


def _products(inputs, credits, outputs, tokens, width, d, credit_stride, alpha, zero, transpose=1):
    """outputs[j] = bf16(alpha * credits[j]^T @ inputs[j]) for every j by one cublasGemmBatchedEx call: bf16
    operands and result (code 14), fp32 compute type (code 68), alpha and beta = 0 read on the device. With
    transpose=0, outputs[j] = bf16(alpha * credits[j] @ inputs[j])."""
    count = len(outputs)
    table = torch.empty(3 * count, device=alpha.device, dtype=torch.int64)
    _addresses[(1,)](tuple(inputs), tuple(credits), tuple(outputs), table, count, num_warps=1)
    gemm, get_mode, set_mode = _blas()
    handle = torch.cuda.current_blas_handle()
    original = ctypes.c_int()
    if get_mode(handle, ctypes.byref(original)) or set_mode(handle, 1):
        raise RuntimeError('cannot set the cuBLAS pointer mode')
    try:
        addr = table.data_ptr()
        status = gemm(handle, 0, transpose, d, width, tokens,
                      alpha.data_ptr(), addr, 14, d, addr + 8 * count, 14, credit_stride,
                      zero.data_ptr(), addr + 16 * count, 14, d, count, 68, -1)
        if status:
            raise RuntimeError(f'cublasGemmBatchedEx returned status {status}')
    finally:
        if set_mode(handle, original.value):
            raise RuntimeError('cannot restore the cuBLAS pointer mode')


def write_attention(qk, value, inputs, scale, wire, reader_offsets, writers, frozen_qk_prefix):
    """Into the wire: each layer's c_q and c_k gradients (not the first frozen_qk_prefix layers'), then every layer's
    c_v and attn.c_proj gradients. scale: (alpha, zero) on the device."""
    layers, tokens, double_width = qk.shape
    d = double_width // 2
    alpha, zero = scale
    qk_dest = [wire.narrow(0, reader_offsets[3 * i], 2 * d * d) for i in range(frozen_qk_prefix, layers)]
    _products(inputs[frozen_qk_prefix:], qk[frozen_qk_prefix:].unbind(0), qk_dest, tokens, 2 * d, d, 2 * d, alpha, zero)
    writer_credits, writer_inputs, writer_offsets = writers
    credits = [*value.unbind(0), *writer_credits.unbind(0)]
    destinations = [wire.narrow(0, reader_offsets[3 * i + 2], d * d) for i in range(layers)]
    destinations.extend(wire.narrow(0, off, d * d) for off in writer_offsets)
    _products([*inputs, *writer_inputs], credits, destinations, tokens, d, d, d, alpha, zero)


def full_mlp_products(writers, activations, readers, inputs, scale):
    """Every layer's c_fc and c_proj gradients times scale's alpha in one new flat bf16 wire: per layer, c_fc then c_proj."""
    layers, tokens, features = readers.shape
    width = writers[0].shape[-1]
    wire = readers.new_empty(layers * 2 * features * width)
    owner = wire.view(layers, 2, -1)
    alpha, zero = scale
    _strided_products(inputs, tokens * width, readers, tokens * features,
                      owner[:, 0], 2 * features * width,
                      tokens, features, width, features, layers, alpha, zero)
    _products(activations.unbind(0), writers, owner[:, 1].unbind(0),
              tokens, width, features, width, alpha, zero)
    return wire
