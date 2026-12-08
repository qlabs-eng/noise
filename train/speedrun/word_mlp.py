import torch
import triton
import triton.language as tl


@triton.jit
def _make_plan(Ids, Plan, BS: tl.constexpr, RS: tl.constexpr, PS: tl.constexpr, N: tl.constexpr):
    batch = tl.program_id(0)
    pos = tl.arange(0, N)
    ids = tl.load(Ids + batch * BS + (pos // 2048) * RS + pos % 2048).to(tl.int32)
    sorted_keys = tl.sort(ids * N + pos, descending=False)
    sorted_pos = sorted_keys % N
    word = sorted_keys // N
    prev = tl.gather(word, tl.maximum(pos - 1, 0), 0)
    first = (pos == 0) | (word != prev)
    slot = tl.cumsum(first.to(tl.int32), 0) - 1
    record = Plan + batch * PS
    tl.store(record + slot, sorted_pos.to(tl.int16), mask=first)
    tl.store(record + N + sorted_pos, slot.to(tl.int16))
    tl.store(record + 2 * N, tl.sum(first.to(tl.int32), 0).to(tl.int16))


def plans(ids, out=None):
    batches, rows, length = ids.shape
    assert rows in (2, 4) and length == 2048 and ids.stride(-1) == 1
    if out is None:
        out = torch.empty((batches, 3, (rows*length)), device=ids.device, dtype=torch.int16)
    _make_plan[(batches,)](ids, out, ids.stride(0), ids.stride(1), out.stride(0), (rows*length), num_warps=8)
    return out


