"""Publish dense MLP weights in the precision each consumer reads, and transpose the mlp.c_proj weights: blocks 4 to
7's in bf16 for the Cut's replays, and active layers in 8-bit floats (E4M3), each layer scaled by 448 / its maximum
magnitude, for cut_mlp's hidden credits and Root 6 packed E4M3x2 pairs."""
import torch
import torch.distributed as dist
import triton
import triton.language as tl


@triton.jit
def _amax_cproj_kernel(BaseCP, CP_STRIDE: tl.constexpr, MaxBits, Reader6=None, OMIT_MID: tl.constexpr = False,
                       SKIP_L3: tl.constexpr = False, HALF_BLK0: tl.constexpr = False):
    """MaxBits[layer] = bits of layer's maximum magnitude (atomic max: positive floats order as their bits).
    When Reader6 is provided: pid1==6 -> amax(w_fc[7]) in MaxBits[2], pid1==7 -> amax(w_fc[6]) in MaxBits[3]."""
    blk = tl.program_id(0).to(tl.int64)
    pid1 = tl.program_id(1)
    if Reader6 is not None:
        if pid1 >= 6:
            ptr = Reader6 + tl.where(pid1 == 6, CP_STRIDE, 0)
            dst = tl.where(pid1 == 6, 2, 3)
            start = blk * 16384
            mx = tl.full((), 1.0e-12, dtype=tl.float32)
            for off in tl.static_range(0, 16384, 2048):
                idx = start + off + tl.arange(0, 2048)
                v1 = tl.load(ptr + idx, eviction_policy='evict_first').to(tl.float32)
                mx = tl.maximum(mx, tl.max(tl.abs(v1), 0))
            tl.atomic_max(MaxBits + dst, mx.to(tl.int32, bitcast=True))
            return
    layer = pid1
    if OMIT_MID:
        layer += 2 * (layer >= 2).to(tl.int32)
    elif SKIP_L3:
        layer += (layer >= 3).to(tl.int32)
    ptr = BaseCP + layer.to(tl.int64) * CP_STRIDE
    if HALF_BLK0:
        if layer == 0:
            rm = blk * 8 + tl.arange(0, 8)
            rn = tl.arange(0, 1024)
            v0 = tl.load(ptr + rm[:, None] * 2048 + rn[None, :], eviction_policy='evict_first').to(tl.float32)
            mx0 = tl.maximum(tl.max(tl.abs(v0)), 1.0e-12)
            tl.atomic_max(MaxBits + layer, mx0.to(tl.int32, bitcast=True))
            return
    start = blk * 16384
    mx = tl.full((), 1.0e-12, dtype=tl.float32)
    for off in tl.static_range(0, 16384, 2048):
        idx = start + off + tl.arange(0, 2048)
        v1 = tl.load(ptr + idx, eviction_policy='evict_first').to(tl.float32)
        mx = tl.maximum(mx, tl.max(tl.abs(v1), 0))
    tl.atomic_max(MaxBits + layer, mx.to(tl.int32, bitcast=True))


@triton.jit
def _transpose_quant_cproj_kernel(BaseCP, CP_STRIDE: tl.constexpr, MaxBits, Scales, Out8F8,
                                  Out4BF=None, Reader6=None, Axis=None, Pairs=None, OutFB8=None,
                                  OMIT_MID: tl.constexpr = False, SKIP_L3: tl.constexpr = False,
                                  HALF_BLK0: tl.constexpr = False):
    """Transpose and E4M3-quantize active c_proj weights; pack E4M3x2 pairs for blocks 6-7 and OutFB8."""
    pid = tl.program_id(0)
    layer = tl.program_id(1).to(tl.int64)
    if OMIT_MID:
        layer += 2 * (layer >= 2).to(tl.int64)
    elif SKIP_L3:
        layer += (layer >= 3).to(tl.int64)
    tn = pid % 32
    if HALF_BLK0 and layer == 0:
        if tn >= 16:
            return
    rm = (pid // 32) * 64 + tl.arange(0, 64)
    rn = tn * 64 + tl.arange(0, 64)
    am = tl.maximum(tl.load(MaxBits + layer).to(tl.float32, bitcast=True), 1.0e-12)
    if pid == 0:
        tl.store(Scales + layer, am * (1.0 / 448.0))
    in_off = layer * CP_STRIDE + rm[:, None].to(tl.int64) * 2048 + rn[None, :]
    tile = tl.load(BaseCP + in_off, eviction_policy='evict_first')
    t_bf = tl.trans(tile)
    out_off = rn[:, None].to(tl.int64) * 512 + rm[None, :]
    if Out4BF is not None:
        if layer >= 4:
            tl.store(Out4BF + (layer - 4) * (2048 * 512) + out_off, t_bf, eviction_policy='evict_first')
        if layer >= 6:
            reader = tl.load(Reader6 + (layer - 6) * CP_STRIDE + out_off, eviction_policy='evict_first')
            axis = tl.load(Axis + rm)[None, :]
            sign_ax = tl.where(axis >= 0.0, 1.0, -1.0)
            fc_slot = tl.where(layer == 6, 3, 2)
            am_fc = tl.maximum(tl.load(MaxBits + fc_slot).to(tl.float32, bitcast=True), 1.0e-12)
            if pid == 0:
                tl.store(Scales + fc_slot, am_fc * (1.0 / 448.0))
            r_f = reader.to(tl.float32)
            t_f = t_bf.to(tl.float32)
            inv_fc = 448.0 / am_fc
            inv_cp = 448.0 / am
            packed_u16 = tl.inline_asm_elementwise(
                "cvt.rn.satfinite.e4m3x2.f32 $0, $2, $1;", "=h,f,f",
                [(r_f * sign_ax) * inv_fc, (t_f * sign_ax) * inv_cp],
                dtype=tl.uint16, is_pure=True, pack=1)
            tl.store(Pairs + (layer - 6) * (2048 * 512) + out_off,
                     packed_u16.to(tl.bfloat16, bitcast=True), eviction_policy='evict_first')
            if OutFB8 is not None:
                if layer == 7:
                    f7_f8 = tl.minimum(tl.maximum(r_f * inv_fc, -448.0), 448.0).to(tl.float8e4nv)
                    tl.store(OutFB8 + out_off, f7_f8, eviction_policy='evict_first')
    t_f8 = tl.minimum(tl.maximum(t_bf.to(tl.float32) * (448.0 / am), -448.0), 448.0).to(tl.float8e4nv)
    tl.store(Out8F8 + layer * (2048 * 512) + out_off, t_f8, eviction_policy='evict_first')


def prepare_cproj_fp8(w_cproj_list, reader6, axis):
    """The Cut's six active (512, 2048) bf16 mlp.c_proj weights transposed + E4M3x2 pairs + E4M3 w_fc[7] for Root 6."""
    dev = w_cproj_list[0].device
    assert len(w_cproj_list) == 8
    cp_stride = (w_cproj_list[1].data_ptr() - w_cproj_list[0].data_ptr()) // 2
    assert all((w_cproj_list[i].data_ptr() - w_cproj_list[0].data_ptr()) // 2 == i * cp_stride for i in range(8))
    max_bits = torch.zeros((8,), device=dev, dtype=torch.int32)
    scales8 = torch.empty((8,), device=dev, dtype=torch.float32)
    _amax_cproj_kernel[(64, 8)](
        w_cproj_list[0], cp_stride, max_bits, Reader6=reader6, OMIT_MID=True, HALF_BLK0=True, num_warps=4)
    pairs = torch.empty((2, 2048, 512), device=dev, dtype=torch.bfloat16)
    out4_bf = torch.empty((4, 2048, 512), device=dev, dtype=torch.bfloat16)
    out8_f8 = torch.empty((8, 2048, 512), device=dev, dtype=torch.float8_e4m3fn)
    out_fb8 = torch.empty((2048, 512), device=dev, dtype=torch.float8_e4m3fn)
    _transpose_quant_cproj_kernel[((512 // 64) * (2048 // 64), 6)](
        w_cproj_list[0], cp_stride, max_bits, scales8, out8_f8, out4_bf, reader6, axis, pairs, out_fb8,
        OMIT_MID=True, HALF_BLK0=True, num_warps=4)
    return out4_bf.unbind(0), (pairs[0], pairs[1], out8_f8[6], out8_f8[7], out_fb8, scales8), out8_f8, scales8


def prepare_cproj_fp8_into(w_cproj: torch.Tensor, max_bits: torch.Tensor,
                           out_f8: torch.Tensor, out_sc: torch.Tensor, retired=()):
    """The same E4M3 transposes and scales for the Identity phase's active c_proj weights, w_cproj (8, 512, 2048) bf16
    with any layer stride, written into out_f8 and out_sc, omitting retired blocks."""
    assert w_cproj.shape == (8, 512, 2048) and w_cproj.stride(1) == 2048 and w_cproj.stride(2) == 1
    cp_stride = w_cproj.stride(0)
    max_bits.zero_()
    omit_mid = retired == (2, 3)
    skip_l3 = retired == (3,)
    n_layers = 6 if omit_mid else (7 if skip_l3 else 8)
    _amax_cproj_kernel[(64, n_layers)](w_cproj, cp_stride, max_bits, OMIT_MID=omit_mid, SKIP_L3=skip_l3, num_warps=4)
    _transpose_quant_cproj_kernel[((512 // 64) * (2048 // 64), n_layers)](
        w_cproj, cp_stride, max_bits, out_sc, out_f8, OMIT_MID=omit_mid, SKIP_L3=skip_l3, num_warps=4)


class MLPPublication:
    def __init__(self, anvil, model, group, cut_symm=None):
        self.group = group
        self.cut_symm = cut_symm
        self.group_index = len(anvil.rank_groups) - 1
        rank, world = dist.get_rank(), dist.get_world_size()
        self.master = anvil.rank_stores[self.group_index].view(world, -1)[rank]
        layers = model.transformer.h
        hidden, width = layers[0].mlp.c_fc.weight.shape
        send_proto = torch.empty_like(self.master, dtype=torch.bfloat16)
        assert cut_symm is not None
        self.network = None
        self.received = cut_symm.mlp_recv
        self.send = send_proto
        self.graph = None
        self.weight_norms = self.master.new_empty((2, hidden))
        self.weights = {}
        self.send_views = []
        self.recv_self_views = []
        local = {}
        for index in anvil.rank_groups[self.group_index]:
            parameters = anvil.batches[index][0]
            shape = parameters[0].shape
            kind = 'c_fc' if shape == (hidden, width) else 'c_proj'
            start = anvil.rank_offsets[index]
            stop = start + parameters[0].numel()
            local[kind] = self.master[start:stop].view(shape)
            self.send_views.append(self.send[start:stop].view(1, *shape))
            self.recv_self_views.append(self.received[rank, start:stop].view(1, *shape))
            for layer in range(len(parameters)):
                name = f'transformer.h.{layer}.mlp.{kind}'
                self.weights[name] = self.received[layer, start:stop].view(shape)
        self.reader, self.writer = local['c_fc'], local['c_proj']
        self.published = torch.cuda.Event(external=True)
        self.published.record()

    @torch.no_grad()
    def initialize(self, async_op=False):
        """Publishes this rank's bf16 weights and initializes the local norms for the MLP rescaling."""
        self.send.copy_(self.master)
        self.weight_norms[0].copy_(self.reader.norm(dim=1))
        self.weight_norms[1].copy_(self.writer.norm(dim=0))
        self.cut_symm.publish_mlp_weights_full(self.send)
        if not async_op:
            self.published.record()
        return None

    @torch.no_grad()
    def publish(self):
        self.graph.replay()
        self.published.record()
