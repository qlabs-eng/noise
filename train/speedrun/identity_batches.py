"""Identity-phase batch ordering, lexical planning, spacing, vocab draws, and hub centers."""
import itertools
import numpy as np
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





def physical_pairs(ids, positions):
    ordered = positions[np.argsort(ids[positions])]
    gaps = np.diff(ids[ordered])
    used = np.zeros(len(ordered), dtype=bool)
    pairs = []
    for edge in np.argsort(gaps, kind='stable'):
        if gaps[edge] > 6:
            break
        if not (used[edge] or used[edge + 1]):
            pairs.append(ordered[edge:edge + 2])
            used[edge:edge + 2] = True
    return np.asarray(pairs, dtype=np.intp).reshape(-1, 2)


def arrange(ids, batch_size, seed):
    schedule = np.arange(len(ids))
    stage = np.searchsorted((32, 160, 195), schedule // batch_size, side='right')
    rng = np.random.default_rng(seed)
    for group in range(1, len(np.unique(stage))):
        pairs = physical_pairs(ids, np.flatnonzero(stage == group))
        side = rng.integers(0, 2, len(pairs))
        index = np.arange(len(pairs))
        anchors = pairs[index, side]
        mobile = pairs[index, 1 - side]
        # A row receiving the deeper Identity replay keeps that exposure.
        dates = mobile // batch_size
        deep_replay = (dates < 195) & ((194 - dates) % 4 == 0)
        for pulse in np.unique(deep_replay):
            lane = deep_replay == pulse
            slots = np.sort(mobile[lane])[::-1]
            schedule[slots] = mobile[lane][np.argsort(anchors[lane], kind='stable')]
    if not np.array_equal(np.sort(schedule), np.arange(len(ids))):
        raise ValueError('Identity row schedule is incomplete')
    return ids[schedule]





@triton.jit
def _schedule(Sim, Order, N: tl.constexpr):
    window = tl.program_id(0)
    cols = tl.arange(0, N)
    sim = Sim + window * N * N
    out = Order + window * N
    running = tl.load(sim + cols)
    available = cols != 0
    tl.store(out, window * N)
    for i in range(1, N):
        pick = tl.argmin(tl.where(available, running, float('inf')), 0)
        tl.store(out + i, window * N + pick)
        available = available & (cols != pick)
        running = 0.75 * running + tl.load(sim + pick * N + cols)


def reorder(rows):
    span = 32
    steps, batch, length = rows.shape
    count = steps // span
    data = rows[:count * span]
    tokens = data[:, :, 1:].reshape(count * span, -1)
    hist = torch.zeros((count * span, 4096), dtype=torch.int32, device=data.device)
    hist.scatter_add_(1, tokens, torch.ones_like(tokens, dtype=torch.int32))
    values = hist.float().view(count, span, -1)
    scale = torch.rsqrt(values.mean((0, 1)).clamp_min_(1.))
    directions = (values - values.mean(1, keepdim=True)) * scale
    x = torch.nn.functional.normalize(directions, dim=-1)
    gram = torch.bmm(x, x.transpose(1, 2))
    order = torch.empty((count * span,), device=data.device, dtype=torch.int32)
    _schedule[(count,)](gram, order, span, num_warps=1)
    data.copy_(data.index_select(0, order))





VOCAB = 4096
N = 2048
WIDTH = 512


def make_plan(rows):
    # Per update: each position's slot among its row's tokens sorted by id, each id's run start, and sorted positions.
    count, n_tok = rows.shape
    words, positions = rows.int().contiguous().sort(dim=1, stable=True)
    inverse = torch.empty_like(words)
    order = torch.arange(n_tok, device=rows.device, dtype=torch.int32).expand(count, -1)
    inverse.scatter_(1, positions, order)
    keys = torch.arange(VOCAB + 1, dtype=torch.int32, device=rows.device).expand(count, -1).contiguous()
    starts = torch.searchsorted(words, keys, out_int32=True)
    return inverse, starts, positions.to(torch.int32)


def allocate(model):
    max_n = 2 * N if hasattr(model, 'wide_rows') else N
    model.lexical_sums_full = model.flat_grad[model.owner_ve_start:][:max_n * 4 * WIDTH].view(max_n, 4, WIDTH)
    model.lexical_sums = model.lexical_sums_full[:N]
    model.lexical_plan = make_plan(model.rows[:, model.rank, :N])
    if hasattr(model, 'wide_rows'):
        wide_tok = model.wide_rows[:, 2 * model.rank:2 * model.rank + 2, :N].reshape(-1, 2 * N)
        model.wide_lexical_plan = make_plan(wide_tok)


def bind_training_plan_wide(model):
    if hasattr(model, 'wide_rows'):
        wide_tok = model.wide_rows[:, 2 * model.rank:2 * model.rank + 2, :N].reshape(-1, 2 * N)
        for target, source in zip(model.wide_lexical_plan, make_plan(wide_tok)):
            target.copy_(source)


def prepare(model, gates, at, wide=False):
    """at: the update's index, (1,) int64."""
    plan = model.wide_lexical_plan if wide else model.lexical_plan
    sums = model.lexical_sums_full if wide else model.lexical_sums
    position, boundaries, wte_positions = (p.index_select(0, at)[0] for p in plan)
    return (torch.stack(gates), position, sums), boundaries, wte_positions






WINDOW = 6


@triton.jit
def _count_edges(Keys, Out, SIZE: tl.constexpr, PARTS: tl.constexpr, BLOCK: tl.constexpr):
    part, group = tl.program_id(0), tl.program_id(1)
    at = part * BLOCK + tl.arange(0, BLOCK)
    base = Keys + group * SIZE
    left = tl.load(base + at - 1, (at > 0) & (at <= SIZE), other=-8)
    first = tl.load(base + at, at < SIZE, other=-16)
    second = tl.load(base + at + 1, at + 1 < SIZE, other=-24)
    right = tl.load(base + at + 2, at + 2 < SIZE, other=-32)
    x, y = first & 7, second & 7
    token_pair = first >> 3
    twice = (at + 1 < SIZE) & (token_pair == second >> 3) & (token_pair != left >> 3) & (token_pair != right >> 3)
    codes = tl.where(twice & (x != y), 8 * x + y, 0)
    count = tl.histogram(codes, 64)
    bins = tl.arange(0, 64)
    tl.store(Out + (group * PARTS + part) * 64 + bins, tl.where(bins == 0, 0, count))


def edge_counts(rows):
    groups, width, _, _ = rows.shape
    owners = torch.arange(width, dtype=torch.int32, device=rows.device)[None, :, None, None]
    keys = (rows[..., :-1].int() * VOCAB + rows[..., 1:].int()) * 8 + owners
    keys = keys.flatten(1).sort(dim=1).values
    n = keys.size(1)
    parts = triton.cdiv(n, 512)
    partial = torch.empty((groups, parts, 64), dtype=torch.int32, device=keys.device)
    _count_edges[(parts, groups)](keys, partial, n, parts, 512, num_warps=4)
    return partial.sum(dim=1, dtype=torch.int32)


def tables(device):
    serial = np.arange(WINDOW)
    perms = sorted(itertools.permutations(serial), key=lambda p: sum(abs(i - j) for i, j in enumerate(p)))
    perms = np.asarray(perms, dtype=np.int64)
    positions = np.argsort(perms, axis=1)
    distances = np.zeros((64, len(perms)), dtype=np.float64)
    for i in range(WINDOW):
        for j in range(i + 1, WINDOW):
            distances[8 * i + j] = np.abs(positions[:, j] - positions[:, i])
    return torch.from_numpy(perms).to(device), torch.from_numpy(distances).to(device)


def choose(counts, options, distances):
    costs = counts.double() @ distances
    which = costs.argmin(1)
    return options[which]





@triton.jit
def _hub_dot_kernel(TG, O, HubOut, B: tl.constexpr, T: tl.constexpr, BM: tl.constexpr, SkipThree: tl.constexpr, Start: tl.constexpr, SkipSix: tl.constexpr = False):
    """HubOut (L, B, 8, T) = each head's dot(TG, O) over its 64 channels, for TG and O (L, B, T, 512)."""
    tile = tl.program_id(0)
    bh = tl.program_id(1)
    layer = tl.program_id(2).to(tl.int64)
    layer += Start
    if SkipThree:
        layer = tl.where(layer >= 3, layer + 1, layer)
    if SkipSix:
        layer = tl.where(layer >= 6, layer + 1, layer)
    seq = bh // 8
    h = bh % 8
    pos = (tile * BM + tl.arange(0, BM)).to(tl.int64)
    dims = tl.arange(0, 64)
    tok_off = ((layer * B + seq) * T + pos[:, None]) * 512 + h * 64 + dims[None, :]
    o = tl.load(O + tok_off, eviction_policy='evict_first').to(tl.float32)
    hub = tl.load(TG + tok_off, eviction_policy='evict_first').to(tl.float32)
    dst = ((layer * B + seq) * 8 + h) * T + pos
    tl.store(HubOut + dst, tl.sum(hub * o, axis=1))


def hub_dot(targets_o: torch.Tensor, o_all: torch.Tensor, skip0=False, skip3=False, skip6=False) -> torch.Tensor:
    layers, b, t, _ = o_all.shape
    assert layers == 8 and t % 32 == 0 and targets_o.is_contiguous() and o_all.is_contiguous()
    hub_out = torch.empty((layers, b, 8, t), device=o_all.device, dtype=torch.float32)
    _hub_dot_kernel[(t // 32, b * 8, layers-int(skip0)-int(skip3)-int(skip6))](targets_o, o_all, hub_out, B=b, T=t, BM=32, SkipThree=skip3, Start=int(skip0), SkipSix=skip6, num_warps=4)
    return hub_out


@triton.jit
def _survey_kernel(Hub, O, Center, Positions, InvProb, Step, Rank: tl.constexpr,
                   B: tl.constexpr, T: tl.constexpr, Group: tl.constexpr,
                   BM: tl.constexpr, SkipFirst: tl.constexpr, SkipThree: tl.constexpr, SkipSix: tl.constexpr = False, SkipTwo: tl.constexpr = False):
    tile = tl.program_id(0)
    row = tl.program_id(1) + SkipFirst * B * 8
    if SkipTwo:
        row = tl.where(row >= 2 * B * 8, row + 2 * B * 8, row)
    elif SkipThree:
        row = tl.where(row >= 3 * B * 8, row + B * 8, row)
    if SkipSix:
        row = tl.where(row >= 6 * B * 8, row + B * 8, row)
    head = row % 8
    pos = tile * BM + tl.arange(0, BM)
    channel = tl.arange(0, 64)
    address = ((row // 8 * T + pos[:, None]) * 512 + head * 64 + channel[None, :])
    o = tl.load(O + address, eviction_policy='evict_first').to(tl.float32)
    hub = tl.load(Hub + address, eviction_policy='evict_first').to(tl.float32)
    tl.store(Center + row * T + pos, tl.sum(hub * o, 1))

    magnitude = tl.sqrt(tl.sum(hub * hub, 1) + 1.e-20)
    mag = tl.reshape(magnitude, (BM // Group, Group))
    total = tl.sum(mag, 1)
    prob = (0.25 / Group) + 0.75 * mag / total[:, None]
    groups = tile * (BM // Group) + tl.arange(0, BM // Group)
    step = tl.load(Step).to(tl.uint32)
    counter = (row * T // Group + groups).to(tl.uint32)
    u = tl.rand(step + Rank * 65537 + 17719, counter)
    # One PPS draw per stratum, with a bounded HT weight.
    cdf = tl.cumsum(prob, 1)
    which = tl.minimum(tl.sum((u[:, None] >= cdf).to(tl.int32), 1), Group - 1)
    cols = tl.arange(0, Group)
    live = tl.expand_dims(which, 1) == cols[None, :]
    inv = tl.sum(tl.where(live, 1. / prob, 0.), 1)
    slot = row * (T // Group) + groups
    tl.store(Positions + slot, groups * Group + which)
    tl.store(InvProb + slot, inv)


def query_survey(hub, out, step, rank, group=2, skip0=False, skip3=False, skip6=False, skip2=False):
    layers, b, t, _ = out.shape
    assert hub.is_contiguous() and out.is_contiguous() and t % 32 == 0
    assert group in (2, 4)
    center = torch.empty((layers, b, 8, t), dtype=torch.float32, device=hub.device)
    n_heads = layers * b * 8
    slots = n_heads * t // group
    def workspace(dtype):
        storage = torch.empty(n_heads * t // 2, dtype=dtype, device=hub.device)
        return storage[:slots].view(n_heads, t // group)
    pos = workspace(torch.int32)
    inv_prob = workspace(torch.float32)
    _survey_kernel[(t // 32, (layers - int(skip0) - int(skip3) - int(skip6) - int(skip2)) * b * 8)](
        hub, out, center, pos, inv_prob, step, rank, b, t, group, 32, int(skip0), skip3, SkipSix=skip6, SkipTwo=skip2, num_warps=4)
    return center, pos, inv_prob
