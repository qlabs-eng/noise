"""The attention hubs of one window's layers: each block's credit through its c_proj weight, per head, in bf16, and
each head's center, the dot product of its hub with its attention output. Two heads per program.

The product is cut_mlp's E4M3 form (an approximation): root_carry's operands times attn.c_proj transposed, each input
channel scaled to a maximum magnitude of 448 (prepare_writers_fp8)."""
import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import (
    mbarrier, tma, warpgroup_mma, warpgroup_mma_wait)
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor


@triton.jit
def _transpose_writers_fp8_kernel(W, W_STRIDE: tl.constexpr, ScalesCh, OutF8, BN: tl.constexpr, LIVE3: tl.constexpr):
    """OutF8[layer, n, k] = E4M3(W[layer][k, n] * 448 / a) for BN columns n of active layers' (512, 512) bf16 weights,
    skipping retired block 2 (layer==1) and dead block-3 channels >= LIVE3 (layer==2)."""
    ch_blk = tl.program_id(0)
    layer = tl.program_id(1).to(tl.int64)
    if layer == 1:
        return
    if (layer == 2) & (ch_blk * BN >= LIVE3):
        return
    rn = ch_blk * BN + tl.arange(0, BN)
    rk = tl.arange(0, 512)
    tile = tl.load(W + layer * W_STRIDE + rk[:, None].to(tl.int64) * 512 + rn[None, :]).to(tl.float32)
    t = tl.trans(tile)
    am = tl.maximum(tl.max(tl.abs(t), 1), 1.0e-12)
    tl.store(ScalesCh + layer * 512 + rn, am * (1.0 / 448.0))
    q = tl.minimum(tl.maximum(t * (448.0 / am)[:, None], -448.0), 448.0).to(tl.float8e4nv)
    tl.store(OutF8 + layer * (512 * 512) + rn[:, None].to(tl.int64) * 512 + rk[None, :], q)


def prepare_writers_fp8(writers: torch.Tensor, live3: int = 128) -> tuple[torch.Tensor, torch.Tensor]:
    """The active attention writers of blocks 1 and 3-7 transposed in E4M3 with one fp32 scale per input channel."""
    dev = writers.device
    sw_ch = torch.empty((7, 512), device=dev, dtype=torch.float32)
    wt_f8 = torch.empty((7, 512, 512), device=dev, dtype=torch.float8_e4m3fn)
    _transpose_writers_fp8_kernel[(512 // 16, 7)](writers, writers.stride(0), sw_ch, wt_f8, 16, live3, num_warps=4)
    return wt_f8, sw_ch


@gluon.jit
def _window_hubs_fp8_kernel(
    a_desc, wt_desc, SA_ROW, SW_CH, AttnOuts, Hub, Center, Layers: gl.constexpr,
    ROWS: gl.constexpr, T: gl.constexpr,
    BM: gl.constexpr, BN: gl.constexpr, BK: gl.constexpr, num_warps: gl.constexpr, PACKED: gl.constexpr = False,
):
    """BM tokens' hubs and centers for two heads (BN = 128 channels) of layer Layers[g]. The tokens' E4M3 operand rows
    (root_carry's slice max(layer - 4, 0): blocks 0 to 4 share root 4's) times the channels' E4M3 weight rows, summed
    in fp32 over four BK-wide tiles, rounded to bf16 and multiplied by the row's scale SA_ROW[layer, m] and the
    channel's SW_CH[layer, n]."""
    pm = gl.program_id(0)
    if PACKED:
        group = gl.program_id(1)
        pn = gl.maximum(0, group - 1)
        g = (group != 0).to(gl.int32)
    else:
        pn = gl.program_id(1)
        g = gl.program_id(2)
    layer = gl.full((), Layers[0], gl.int32)
    for j in gl.static_range(1, len(Layers)):
        layer = gl.where(g == j, Layers[j], layer)
    m0 = pm * BM
    n0 = pn * BN
    op_idx = gl.maximum(layer - 4, 0)
    a_row0 = op_idx * (ROWS * T) + m0
    w_row0 = (layer - 1) * 512 + n0

    asm = gl.allocate_shared_memory(gl.float8e4nv, [2, BM, BK], a_desc.layout)
    wsm = gl.allocate_shared_memory(gl.float8e4nv, [2, BN, BK], wt_desc.layout)
    bar = gl.allocate_shared_memory(gl.int64, [2, 1], mbarrier.MBarrierLayout())
    NBYTES: gl.constexpr = BM * BK + BN * BK
    for s in gl.static_range(2):
        mbarrier.init(bar.index(s), count=1)
        mbarrier.expect(bar.index(s), NBYTES)
        tma.async_copy_global_to_shared(a_desc, [a_row0, s * BK], bar.index(s), asm.index(s))
        tma.async_copy_global_to_shared(wt_desc, [w_row0, s * BK], bar.index(s), wsm.index(s))

    mma_l: gl.constexpr = gl.NVMMADistributedLayout(
        version=[3, 0], warps_per_cta=[num_warps, 1], instr_shape=[16, BN, 32])
    acc = gl.zeros([BM, BN], gl.float32, mma_l)
    mbarrier.wait(bar.index(0), 0)
    acc = warpgroup_mma(asm.index(0), wsm.index(0).permute((1, 0)), acc, use_acc=False, is_async=True)
    mbarrier.wait(bar.index(1), 0)
    acc = warpgroup_mma(asm.index(1), wsm.index(1).permute((1, 0)), acc, is_async=True)
    for s in gl.static_range(2):
        acc = warpgroup_mma_wait(1, deps=[acc])
        gl.thread_barrier()
        mbarrier.expect(bar.index(s), NBYTES)
        tma.async_copy_global_to_shared(a_desc, [a_row0, (2 + s) * BK], bar.index(s), asm.index(s))
        tma.async_copy_global_to_shared(wt_desc, [w_row0, (2 + s) * BK], bar.index(s), wsm.index(s))
        mbarrier.wait(bar.index(s), 1)
        acc = warpgroup_mma(asm.index(s), wsm.index(s).permute((1, 0)), acc, is_async=True)

    ep_l: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [num_warps, 1], [1, 0])
    rm = m0 + gl.arange(0, BM, gl.SliceLayout(1, ep_l))
    rn = n0 + gl.arange(0, BN, gl.SliceLayout(0, ep_l))
    row_off = layer.to(gl.int64) * (ROWS * T) + rm.to(gl.int64)
    sa = gl.load(SA_ROW + row_off, eviction_policy='evict_first')
    sw = gl.load(SW_CH + (layer - 1).to(gl.int64) * 512 + rn)
    y = gl.load(AttnOuts + row_off[:, None] * 512 + rn[None, :], eviction_policy='evict_first').to(gl.float32)

    acc = warpgroup_mma_wait(0, deps=[acc])
    for s in gl.static_range(2):
        mbarrier.invalidate(bar.index(s))

    ep_sm_l: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BM, BN], gl.bfloat16)
    gl.thread_barrier()
    ep_sm = wsm._reinterpret(gl.bfloat16, [(2 * BK) // (2 * BM), BM, BN], ep_sm_l).index(0)
    ep_sm.store(acc.to(gl.bfloat16))
    gl.thread_barrier()
    read = ep_sm.load(ep_l).to(gl.float32)
    hub_bf = (read * (sa[:, None] * sw[None, :])).to(gl.bfloat16)
    prod = hub_bf.to(gl.float32) * y

    h_a, h_b = gl.split(gl.permute(gl.reshape(hub_bf, [BM, 2, 64]), (0, 2, 1)))
    p_a, p_b = gl.split(gl.permute(gl.reshape(prod, [BM, 2, 64]), (0, 2, 1)))
    row_l: gl.constexpr = gl.SliceLayout(1, ep_l)
    h_a_c = gl.convert_layout(h_a, ep_l)
    h_b_c = gl.convert_layout(h_b, ep_l)
    c_a = gl.convert_layout(gl.sum(p_a, 1), row_l)
    c_b = gl.convert_layout(gl.sum(p_b, 1), row_l)
    d = gl.arange(0, 64, gl.SliceLayout(0, ep_l))
    row_d = g.to(gl.int64) * ROWS + rm // T
    tok_d = rm % T
    h0 = pn * 2
    gl.store(Hub + ((row_d[:, None] * 8 + h0) * T + tok_d[:, None]) * 64 + d[None, :], h_a_c)
    gl.store(Hub + ((row_d[:, None] * 8 + h0 + 1) * T + tok_d[:, None]) * 64 + d[None, :], h_b_c)
    gl.store(Center + (row_d * 8 + h0) * T + tok_d, c_a)
    gl.store(Center + (row_d * 8 + h0 + 1) * T + tok_d, c_b)


def window_hubs(operands_e4, op_scales, writers_fp8, writer_scales, layers, attn_outs_stack, rows, t, buffers=None, packed=False):
    """The layers' hubs, (len(layers) * rows * 8, t, 64) bf16, and centers, (len(layers) * rows * 8, t) fp32, from
    root_carry's operands and scales and prepare_writers_fp8's weights and scales."""
    assert (operands_e4.is_contiguous() and op_scales.is_contiguous()
            and writers_fp8.is_contiguous() and writer_scales.is_contiguous()
            and attn_outs_stack.is_contiguous())
    bm, bn, bk = 64, 128, 128
    ad = TensorDescriptor.from_tensor(operands_e4.view(-1, 512), [bm, bk],
                                      gl.NVMMASharedLayout.get_default_for([bm, bk], gl.float8e4nv))
    wd = TensorDescriptor.from_tensor(writers_fp8.view(-1, 512), [bn, bk],
                                      gl.NVMMASharedLayout.get_default_for([bn, bk], gl.float8e4nv))
    if buffers is None:
        hub = torch.empty((len(layers) * rows * 8, t, 64), dtype=torch.bfloat16, device=writers_fp8.device)
        center = torch.empty((len(layers) * rows * 8, t), dtype=torch.float32, device=writers_fp8.device)
    else:
        hub, center = buffers
    if packed:
        assert tuple(layers) == (3, 7) and buffers is not None
    grid = (rows * t // bm, 5, 1) if packed else (rows * t // bm, 4, len(layers))
    _window_hubs_fp8_kernel[grid](
        ad, wd, op_scales, writer_scales, attn_outs_stack, hub, center, tuple(layers),
        rows, t, bm, bn, bk, num_warps=4, PACKED=packed)
    return hub, center
