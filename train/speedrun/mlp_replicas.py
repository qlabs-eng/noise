"""Publish dense MLP weights in the precision each consumer reads, and transpose the mlp.c_proj weights: blocks 4 to 7's
in bf16, and all eight in 8-bit floats (E4M3), each layer scaled by 448 / its maximum magnitude."""
import torch
import torch.distributed as dist
import triton
import triton.language as tl


@triton.jit
def _amax_cproj_kernel(BaseCP, CP_STRIDE: tl.constexpr, MaxBits):
    """MaxBits[layer] = the bits of the layer's maximum magnitude (positive floats order as their bits)."""
    blk = tl.program_id(0).to(tl.int64)
    layer = tl.program_id(1)
    ptr = BaseCP + layer.to(tl.int64) * CP_STRIDE
    start = blk * 65536
    mx = tl.full((), 1.0e-12, dtype=tl.float32)
    for off in range(0, 65536, 2048):
        idx = start + off + tl.arange(0, 2048)
        v = tl.load(ptr + idx).to(tl.float32)
        mx = tl.maximum(mx, tl.max(tl.abs(v), 0))
    tl.atomic_max(MaxBits + layer, mx.to(tl.int32, bitcast=True))


@triton.jit
def _transpose_quant_cproj_kernel(BaseCP, CP_STRIDE: tl.constexpr, MaxBits, Scales, Out8F8, Out4BF=None):
    """Out8F8[layer] = E4M3(weight^T * 448 / a), a the layer's maximum magnitude, with Scales[layer] = a / 448."""
    pid = tl.program_id(0)
    layer = tl.program_id(1).to(tl.int64)
    rm = (pid // 32) * 64 + tl.arange(0, 64)
    rn = (pid % 32) * 64 + tl.arange(0, 64)
    am = tl.maximum(tl.load(MaxBits + layer).to(tl.float32, bitcast=True), 1.0e-12)
    if pid == 0:
        tl.store(Scales + layer, am * (1.0 / 448.0))
    in_off = layer * CP_STRIDE + rm[:, None].to(tl.int64) * 2048 + rn[None, :]
    tile = tl.load(BaseCP + in_off)
    t_bf = tl.trans(tile)
    out_off = rn[:, None].to(tl.int64) * 512 + rm[None, :]
    if Out4BF is not None:
        if layer >= 4:
            tl.store(Out4BF + (layer - 4) * (2048 * 512) + out_off, t_bf)
    t_f8 = tl.minimum(tl.maximum(t_bf.to(tl.float32) * (448.0 / am), -448.0), 448.0).to(tl.float8e4nv)
    tl.store(Out8F8 + layer * (2048 * 512) + out_off, t_f8)


def prepare_cproj_fp8(w_cproj_list: list[torch.Tensor]):
    """The Cut's eight (512, 2048) bf16 mlp.c_proj weights (equally spaced views of one buffer) transposed: blocks 4 to
    7's in bf16, all eight in E4M3, and the layers' fp32 scales."""
    dev = w_cproj_list[0].device
    assert len(w_cproj_list) == 8
    cp_stride = (w_cproj_list[1].data_ptr() - w_cproj_list[0].data_ptr()) // 2
    assert all((w_cproj_list[i].data_ptr() - w_cproj_list[0].data_ptr()) // 2 == i * cp_stride for i in range(8))
    max_bits = torch.zeros((8,), device=dev, dtype=torch.int32)
    scales8 = torch.empty((8,), device=dev, dtype=torch.float32)
    _amax_cproj_kernel[(16, 8)](w_cproj_list[0], cp_stride, max_bits, num_warps=8)
    out4_bf = torch.empty((4, 2048, 512), device=dev, dtype=torch.bfloat16)
    out8_f8 = torch.empty((8, 2048, 512), device=dev, dtype=torch.float8_e4m3fn)
    _transpose_quant_cproj_kernel[((512 // 64) * (2048 // 64), 8)](
        w_cproj_list[0], cp_stride, max_bits, scales8, out8_f8, out4_bf, num_warps=8)
    return out4_bf.unbind(0), out8_f8, scales8


def prepare_cproj_fp8_into(w_cproj: torch.Tensor, max_bits: torch.Tensor,
                           out_f8: torch.Tensor, out_sc: torch.Tensor):
    """The same E4M3 transposes and scales for the Identity phase's c_proj weights, into out_f8 and out_sc."""
    assert w_cproj.shape == (8, 512, 2048) and w_cproj.stride(1) == 2048 and w_cproj.stride(2) == 1
    cp_stride = w_cproj.stride(0)
    max_bits.zero_()
    _amax_cproj_kernel[(16, 8)](w_cproj, cp_stride, max_bits, num_warps=8)
    _transpose_quant_cproj_kernel[((512 // 64) * (2048 // 64), 8)](
        w_cproj, cp_stride, max_bits, out_sc, out_f8, num_warps=8)


class MLPPublication:
    def __init__(self, anvil, model, group):
        self.group = group
        self.group_index = len(anvil.rank_groups) - 1
        rank, world = dist.get_rank(), dist.get_world_size()
        self.chunk = anvil.rank_chunks[self.group_index]
        self.master = anvil.rank_stores[self.group_index].view(world, self.chunk)[rank]
        layers = model.transformer.h
        hidden, width = layers[0].mlp.c_fc.weight.shape
        # Two FP32 vectors take four BF16 words per hidden feature. The all-gather copies their bits.
        self.send = self.master.new_empty((self.chunk + 4 * hidden,), dtype=torch.bfloat16)
        self.received = self.send.new_empty((world, self.send.numel()))
        self.send_norms = self.send[self.chunk:].view(torch.float32).view(2, hidden)
        self.norms = self.received[:, self.chunk:].view(torch.float32).view(world, 2, hidden)
        self.weights = {}
        self.send_views = []
        local = {}
        for index in anvil.rank_groups[self.group_index]:
            parameters = anvil.batches[index][0]
            shape = parameters[0].shape
            kind = 'c_fc' if shape == (hidden, width) else 'c_proj'
            start = anvil.rank_offsets[index]
            stop = start + parameters[0].numel()
            local[kind] = self.master[start:stop].view(shape)
            self.send_views.append(self.send[start:stop].view(1, *shape))
            for layer in range(len(parameters)):
                name = f'transformer.h.{layer}.mlp.{kind}'
                self.weights[name] = self.received[layer, start:stop].view(shape)
        self.reader, self.writer = local['c_fc'], local['c_proj']
        # Recorded after every all-gather into `received`. External: the Cut's estimate graph holds a wait node for it.
        self.published = torch.cuda.Event(external=True)
        self.published.record()

    @torch.no_grad()
    def initialize(self, async_op=False):
        """Publishes this rank's weights, cast to bf16 here, with their route norms."""
        self.send[:self.chunk].copy_(self.master)
        self.send_norms[0].copy_(self.reader.norm(dim=1))
        self.send_norms[1].copy_(self.writer.norm(dim=0))
        work = dist.all_gather_into_tensor(self.received.view(-1), self.send,
                                           group=self.group, async_op=async_op)
        if not async_op:
            self.published.record()
        return work

    @torch.no_grad()
    def publish(self):
        """All-gathers what the Cut's MLP step wrote into `send`; the stream waits for it and records `published`."""
        work = dist.all_gather_into_tensor(self.received.view(-1), self.send,
                                           group=self.group, async_op=True)
        work.wait()
        self.published.record()
        return work

    def route_norms(self, first):
        return self.norms[first:, 0].contiguous(), self.norms[first:, 1].contiguous()
