"""The Identity attention outputs' centers: each head's dot(hub, o) per token, with o the head's clean output and hub
that output's credit. The moment kernels subtract it from each key's score."""
import torch
import triton
import triton.language as tl


@triton.jit
def _hub_dot_kernel(TG, O, HubOut, B: tl.constexpr, T: tl.constexpr, BM: tl.constexpr):
    """HubOut (L, B, 8, T) = each head's dot(TG, O) over its 64 channels, for TG and O (L, B, T, 512)."""
    tile = tl.program_id(0)
    bh = tl.program_id(1)
    layer = tl.program_id(2).to(tl.int64)
    seq = bh // 8
    h = bh % 8
    pos = (tile * BM + tl.arange(0, BM)).to(tl.int64)
    dims = tl.arange(0, 64)
    tok_off = ((layer * B + seq) * T + pos[:, None]) * 512 + h * 64 + dims[None, :]
    o = tl.load(O + tok_off, eviction_policy='evict_first').to(tl.float32)
    hub = tl.load(TG + tok_off, eviction_policy='evict_first').to(tl.float32)
    dst = ((layer * B + seq) * 8 + h) * T + pos
    tl.store(HubOut + dst, tl.sum(hub * o, axis=1))


def hub_dot(targets_o: torch.Tensor, o_all: torch.Tensor, skip0=False) -> torch.Tensor:
    layers, b, t, _ = o_all.shape
    assert layers == 8 and t % 32 == 0 and targets_o.is_contiguous() and o_all.is_contiguous()
    hub_out = torch.empty((layers, b, 8, t), device=o_all.device, dtype=torch.float32)
    _hub_dot_kernel[(t // 32, b * 8, layers-int(skip0))](targets_o[int(skip0):], o_all[int(skip0):], hub_out[int(skip0):], B=b, T=t, BM=32, num_warps=4)
    return hub_out
