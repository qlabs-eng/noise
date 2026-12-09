"""The Identity readout frame signs and stratified vocabulary sample for this rank and update."""
import torch
import triton
import triton.language as tl


@triton.jit
def _draws(Step, Signs, Classes, RANK: tl.constexpr, ROWS: tl.constexpr):
    row = tl.program_id(0)
    step = tl.load(Step).to(tl.uint32) + row.to(tl.uint32)
    col = tl.arange(0, 512)
    z = step * tl.full((), 0x9E3779B1, tl.uint32) + col.to(tl.uint32) * tl.full((), 0x85EBCA77, tl.uint32)
    z = (z ^ (z >> 15)) * tl.full((), 0x2C1B3C6D, tl.uint32)
    z = (z ^ (z >> 12)) * tl.full((), 0x297A2D39, tl.uint32)
    tl.store(Signs + row * 512 + col, 1.0 - 2.0 * ((z ^ (z >> 15)) & 1).to(tl.float32))
    group = tl.arange(0, 128)
    choice = (tl.randint(134, step * 128 + group.to(tl.uint32)) + 4 * RANK) & 31
    tl.store(Classes + row * 128 + group, group * 32 + choice)


def draws(step, rank, rows=1):
    signs = torch.empty((rows, 512), device=step.device)
    classes = torch.empty((rows, 128), device=step.device, dtype=torch.int64)
    _draws[(rows,)](step, signs, classes, RANK=rank, ROWS=rows, num_warps=4)
    return signs, classes
