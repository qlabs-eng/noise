"""Draw Root 4 positions from 32-position groups with quotas set by this row's sampling sizes."""
import torch
import triton
import triton.language as tl


@triton.jit
def _quotas(Size, Order, Ends, K: tl.constexpr):
    row = tl.program_id(0)
    group = tl.arange(0, 64)
    lane = tl.arange(0, 32)
    pos = tl.load(Order + row * 2048 + group[:, None] * 32 + lane[None, :]).to(tl.int32)
    mass = tl.sum(tl.load(Size + row * 2048 + pos).to(tl.float32), 1)
    pair_mass = tl.sum(tl.reshape(mass, (2, 32)), 0)
    mean = tl.sum(pair_mass, 0) / 32
    relative = tl.maximum(0.5, tl.minimum(2.0, tl.where(mean > 0, pair_mass / mean, 1.0)))
    group_in_sign = tl.arange(0, 32)
    rem = K // 2 - 32
    share = relative / tl.sum(relative, 0)
    partial = tl.cumsum(tl.sort(share), 0)
    scale = tl.max((rem - 31.0 * (31 - group_in_sign)) / partial, 0)
    alloc = tl.minimum(31.0, scale * share)
    end = group_in_sign + 1 + tl.cumsum(alloc, 0)
    end = (end + 0.5).to(tl.int32)
    tl.store(Ends + row * 65, 0)
    tl.store(Ends + row * 65 + group_in_sign + 1, end)
    tl.store(Ends + row * 65 + 32 + group_in_sign + 1, K // 2 + end)


@triton.jit
def _draw(Size, Offset, Order, Ends, Weight):
    group, row = tl.program_id(0), tl.program_id(1)
    lane = tl.arange(0, 32)
    pos = tl.load(Order + row * 2048 + group * 32 + lane).to(tl.int32)
    begin = tl.load(Ends + row * 65 + group)
    quota = tl.load(Ends + row * 65 + group + 1) - begin
    size = tl.load(Size + row * 2048 + pos).to(tl.float32)
    total = tl.sum(size, 0)
    share = (0.25 / 32) + 0.75 * tl.where(total > 0, size / total, 1.0 / 32)
    # The scale increases with each capped mass until the next one fits below one.
    partial = tl.cumsum(tl.sort(share), 0)
    scale = tl.max((quota - (31 - lane)) / partial, 0)
    tickets = (tl.minimum(1.0, scale * share) * (1 << 24)).to(tl.int32)
    remainder = quota * (1 << 24) - tl.sum(tickets, 0)
    # The smallest interval has room on both sides for the signed rounding remainder.
    tickets += tl.where(lane == tl.argmin(tickets, 0), remainder, 0)
    start = tl.cumsum(tickets, 0) - tickets
    shift = (tl.load(Offset + row) * (1 << 24)).to(tl.int32) + (group % 32) * 10368889
    sampled = ((shift - start) & ((1 << 24) - 1)) < tickets
    tl.store(Weight + row * 2048 + pos, tl.where(sampled, (1 << 24) / tickets.to(tl.float64), 0.0))


@triton.jit
def _compact(Weight, Inside, Inverse, TakeAll, K: tl.constexpr):
    row = tl.program_id(0)
    pos = tl.arange(0, 2048)
    weight = tl.load(Weight + row * 2048 + pos)
    sampled = weight > 0
    out = row * K + tl.cumsum(sampled.to(tl.int32), 0) - 1
    tl.store(Inside + out, pos, sampled)
    tl.store(Inverse + out, weight, sampled)
    tl.store(TakeAll + out, row * 2048 + pos, sampled)


def plan_positions(sizes, offsets, count, orders):
    """Draw half the positions from each sign using matched stratum quotas and each position's own ticket width."""
    rows = sizes.size(0)
    ends = torch.empty((rows, 65), dtype=torch.int32, device=sizes.device)
    inside = torch.empty((rows, count), dtype=torch.int64, device=sizes.device)
    inverse = torch.empty((rows * count, 1), dtype=torch.float32, device=sizes.device)
    take_all = torch.empty((rows * count,), dtype=torch.int64, device=sizes.device)
    weight = torch.empty_like(sizes, dtype=torch.float32)
    _quotas[(rows,)](sizes, orders, ends, count, num_warps=8, enable_fp_fusion=False)
    _draw[(64, rows)](sizes, offsets, orders, ends, weight, num_warps=1, enable_fp_fusion=False)
    _compact[(rows,)](weight, inside, inverse, take_all, count, num_warps=8)
    return inside, inverse, take_all


@triton.jit
def _transition_orders(Inputs, Targets, Order, BX: tl.constexpr, BY: tl.constexpr,
                       SX: tl.constexpr, SY: tl.constexpr, LANES: tl.constexpr,
                       N: tl.constexpr, OB: tl.constexpr, OS: tl.constexpr):
    row = tl.program_id(0)
    pos = tl.arange(0, N)
    source = tl.load(Inputs + (row // LANES) * BX + (row % LANES) * SX + pos).to(tl.int32)
    target = tl.load(Targets + (row // LANES) * BY + (row % LANES) * SY + pos).to(tl.int32)

    sign = (pos ^ (pos >> 1)) & 1
    key = (sign.to(tl.int64) * 4096 + target) * 4096 + source
    physical = tl.sort(key * N + pos) % N
    tl.store(Order + (row // LANES) * OB + (row % LANES) * OS + pos, physical)


def transition_orders(inputs, targets, order=None):
    """Each row's positions (inputs, targets: (batches, lanes, T) views with unit last stride) sorted by Root 4 step sign, target ID and input ID. Position breaks ties."""
    batches, lanes, length = inputs.shape
    if order is None:
        order = torch.empty((batches, lanes, length), dtype=torch.int16, device=inputs.device)
    _transition_orders[(batches * lanes,)](inputs, targets, order, inputs.stride(0),
                                         targets.stride(0), inputs.stride(1), targets.stride(1),
                                         lanes, length, order.stride(0), order.stride(1), num_warps=8)
    return order
