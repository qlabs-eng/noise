"""Approximate global top K for Cut replay by choosing K hidden units among two finalists per group.

The 2K groups rank their units by the change between the two moved relu-squared outputs times
the norm of the writer. The key retains the exponent and 12 high fraction bits of the score;
ties at this precision prefer the lower hidden-unit index.
"""
import torch
import triton
import triton.language as tl

@triton.jit
def _routes(Inputs, Radius, OutNorm, Indices, Clean, IN_ROWS: tl.constexpr, ROWS: tl.constexpr,
            K: tl.constexpr, SCALE: tl.constexpr, RowIds, PartnerIds, T: tl.constexpr):
    N: tl.constexpr = 2048
    row = tl.program_id(0)
    layer = tl.program_id(1)
    src = row
    if PartnerIds is not None:
        if row < ROWS // 2:
            src = tl.load(RowIds + row).to(tl.int32)
        else:
            src = tl.load(PartnerIds + row - ROWS // 2).to(tl.int32) + T
    groups: tl.constexpr = 2 * K
    width: tl.constexpr = N // groups
    cols = tl.arange(0, groups)[:, None] * width + tl.arange(0, width)[None, :]
    base = Inputs + (layer * IN_ROWS + src) * N
    h = tl.load(base + cols).to(tl.float32)
    move = tl.load(Radius + layer * N + cols) * SCALE
    up = tl.maximum(h + move, 0.0)
    down = tl.maximum(h - move, 0.0)
    score = tl.abs(up * up - down * down) * tl.load(OutNorm + layer * N + cols)
    packed = (score.to(tl.int32, bitcast=True) & -2048) | (N - 1 - cols)
    first = tl.max(packed, 1)
    second = tl.max(tl.where(packed < first[:, None], packed, -1), 1)
    top = tl.topk(tl.reshape(tl.join(first, second), (4 * K,)), K)
    index = N - 1 - (top & (N - 1)).to(tl.int32)
    out = (layer * ROWS + row) * K + tl.arange(0, K)
    tl.store(Indices + out, index)
    tl.store(Clean + out, tl.load(base + index).to(tl.float32))


def prepare_routes(inputs_stack: torch.Tensor, radius: torch.Tensor, out_norm: torch.Tensor,
                   count: int, scale: float, row_ids=None, partner_ids=None, row_length=0):
    layers, in_rows, n = inputs_stack.shape
    rows = 2 * row_ids.numel() if partner_ids is not None else in_rows
    assert n == 2048 and inputs_stack.is_contiguous()
    indices = torch.empty((layers, rows, count), device=radius.device, dtype=torch.int32)
    clean = torch.empty_like(indices, dtype=torch.float32)
    _routes[(rows, layers)](inputs_stack, radius.contiguous(), out_norm.contiguous(), indices, clean,
                            in_rows, rows, count, scale, row_ids, partner_ids, row_length,
                            num_warps=1, enable_fp_fusion=True)
    return indices, clean
