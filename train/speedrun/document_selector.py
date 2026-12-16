"""Document-fragment deficit selection and half-context span packing."""
import numpy as np
import torch
import plan_host


DEFICIT_EXPONENT = 3.0
WINDOW = 32
RANK_SPAN = 16


def document_fragments(rows):
    height, width = rows.shape
    starts = plan_host.doc_starts(rows)
    edges = np.union1d(starts, np.arange(height + 1) * width)
    doc = np.searchsorted(starts, edges[:-1], side="right") - 1
    row = edges[:-1] // width
    return doc, row, np.diff(edges)


def windows(batches, mask, omissions, difficulty):
    slots = np.arange(len(batches))
    order = np.argsort(difficulty[batches], axis=1, kind="stable")
    ranked_slots = slots[:, None] * batches.shape[1] + order
    valid = np.isfinite(difficulty[batches]).all(1)
    # A cell holds one difficulty rank from one chronological window. Keep
    # native omissions near their stage and do not move the special batches.
    valid &= (slots >= omissions[0] - 2) & (slots <= omissions[-1] + 2)
    clock = np.cumsum(mask)
    phase = (clock > 127).astype(int) + (clock > mask.sum() - 200).astype(int)
    options, native = [], []
    for stage in np.unique(phase):
        span = slots[(phase == stage) & valid]
        if not len(span):
            continue
        assignments = (span - span[0]) // WINDOW
        for pieces in np.split(span, np.flatnonzero(np.diff(assignments)) + 1):
            if mask[pieces].all() or not mask[pieces].any():
                continue
            shape = (batches.shape[1], WINDOW)
            table = np.full(shape, -1, dtype=np.int64)
            table[:, :len(pieces)] = ranked_slots[pieces].T
            omitted = np.zeros(shape, dtype=bool)
            omitted[:, :len(pieces)] = ~mask[pieces]
            options.append(table)
            native.append(omitted)
    # Adjacent within-batch ranks in a window share their total omissions.
    width = WINDOW * RANK_SPAN
    return np.concatenate(options).reshape(-1, width), np.concatenate(native).reshape(-1, width)


def joint_swaps(doc, row, length, size, omitted, options, native):
    groups, width = options.shape
    denominator = size.astype(np.float64)**2
    group, slot = np.nonzero(options >= 0)
    eligible = options[group, slot]
    if len(np.unique(eligible)) != len(eligible):
        raise ValueError("overlapping groups")
    which = np.full(len(omitted), -1, dtype=np.int32)
    which[eligible] = np.arange(len(eligible))
    opt = which[row]
    active = opt >= 0
    outside = np.bincount(doc, weights=length * (omitted[row] & ~active), minlength=len(size))
    opt, doc, length = opt[active], doc[active], length[active].astype(np.float64)
    g, pos = group[opt], slot[opt]
    # Precompute the cross term for changing which of two fragments of
    # the same document is omitted. All other pairs have zero cross term.
    pair_labels = g * len(size) + doc
    order = np.argsort(pair_labels, kind="stable")
    labels = pair_labels[order]
    # Accumulate only the within-group row pairs that share a document.
    # Multiple documents can contribute to the same directed row pair.
    codes, terms = [], []
    for lag in range(1, len(order)):
        left = np.flatnonzero(labels[lag:] == labels[:-lag])
        if not len(left):
            break
        i, j = order[left], order[left + lag]
        term = 2 * length[i] * length[j] / denominator[doc[i]]
        codes.extend(((g[i] * width + pos[i]) * width + pos[j],
                      (g[i] * width + pos[j]) * width + pos[i]))
        terms.extend((term, term))
    if codes:
        edges, inverse = np.unique(np.concatenate(codes), return_inverse=True)
        overlap = np.bincount(inverse.reshape(-1), weights=np.concatenate(terms))
    else:
        edges = np.empty(0, dtype=np.int64)
        overlap = np.empty(0, dtype=np.float64)
    groups_and_i, edge_j = np.divmod(edges, width)
    edge_g, edge_i = np.divmod(groups_and_i, width)

    def masses(choice):
        gone = choice[g, pos]
        return outside + np.bincount(doc[gone], weights=length[gone], minlength=len(size))

    def objective(mass):
        return np.sum(mass * (mass / denominator))

    chosen = native.copy()
    mass = masses(chosen)
    value = objective(mass)
    diag = np.bincount(opt, weights=length**2 / denominator[doc], minlength=len(eligible))
    gi = np.arange(groups)
    # Start from the expected document charge under uniform choices inside
    # each cell, then certify every coordinated move on the true objective.
    quota = native.sum(1)
    occupancy = quota / (options >= 0).sum(1)
    expected = outside + np.bincount(doc, weights=length * occupancy[g], minlength=len(size))
    expected_linear = np.bincount(opt, weights=2 * length * expected[doc] / denominator[doc], minlength=len(eligible))
    initial = np.full(options.shape, np.inf)
    initial[group, slot] = expected_linear + (1 - 2 * occupancy[group]) * diag
    ordering = np.argsort(initial, axis=1, kind="stable")
    proposal = np.zeros_like(chosen)
    np.put_along_axis(proposal, ordering, np.arange(width)[None, :] < quota[:, None], axis=1)
    new_mass = masses(proposal)
    if objective(new_mass) < value:
        chosen, mass, value = proposal, new_mass, objective(new_mass)
    for iteration in range(1, 17):
        linear = np.bincount(opt, weights=2 * length * mass[doc] / denominator[doc], minlength=len(eligible))
        add = np.full(options.shape, np.inf)
        remove = np.full(options.shape, -np.inf)
        gone = chosen[group, slot]
        add[group[~gone], slot[~gone]] = (linear + diag)[~gone]
        remove[group[gone], slot[gone]] = (linear - diag)[gone]
        src = np.argmax(remove, axis=1)
        dst = np.argmin(add, axis=1)
        best = add[gi, dst] - remove[gi, src]
        actual = add[edge_g, edge_j] - remove[edge_g, edge_i] - overlap
        # Evaluate overlapping pairs explicitly. Each sorted group's first
        # edge has the smallest objective change among its overlapping pairs.
        better = np.flatnonzero(actual < best[edge_g])
        if len(better):
            order = better[np.lexsort((actual[better], edge_g[better]))]
            wins = order[np.r_[True, np.diff(edge_g[order]) != 0]]
            who = edge_g[wins]
            src[who], dst[who], best[who] = edge_i[wins], edge_j[wins], actual[wins]
        moving = np.flatnonzero(best < -1e-10)
        if not len(moving):
            break
        while len(moving):
            proposal = chosen.copy()
            proposal[moving, src[moving]] = False
            proposal[moving, dst[moving]] = True
            new_mass = masses(proposal)
            new_value = objective(new_mass)
            if new_value < value - 1e-10:
                chosen, mass, value = proposal, new_mass, new_value
                break
            if len(moving) == 1:
                raise RuntimeError("inconsistent window exchange cost")
            moving = moving[::2]
    return chosen


def choose_rows(rows, batches, mask, omissions, identity, difficulty, fragments):
    doc, row, length = fragments
    size = np.bincount(doc, weights=length)
    offsets, native = windows(batches, mask, omissions, difficulty)
    flat = batches.reshape(-1)
    candidates = np.where(offsets >= 0, flat[offsets], -1)
    omitted = np.ones(len(rows), dtype=bool)
    omitted[identity] = False
    omitted[batches[mask]] = False
    chosen = joint_swaps(doc, row, length, size, omitted, candidates, native)
    src_mask, dst_mask = native & ~chosen, chosen & ~native
    if not np.array_equal(src_mask.sum(1), dst_mask.sum(1)):
        raise ValueError("window budget mismatch")
    src, dst = offsets[src_mask], offsets[dst_mask]
    selected = flat.copy()
    selected[dst] = flat[src]
    used = selected.reshape(batches.shape)[mask].reshape(-1)
    if len(np.unique(np.r_[used, identity])) != len(used) + len(identity):
        raise ValueError("duplicate training row")
    return used, (doc, row, length)


def solve_counts(layout, eligible, target, width=2049):
    """Price constrained whole-row selection in document order.

    A real vertex represents a row spanning at least two documents.
    Each document split across rows becomes an edge. Virtual vertices
    reset the state at exact row/sequence boundaries. All complete rows
    strictly inside a single document contribute only via their count.
    """
    doc, row, length = layout
    n = len(eligible)
    counts = np.bincount(row)
    after = counts.cumsum()
    first, last = after - counts, after - 1
    separate = (doc[first[1:]] != doc[last[:-1]])
    reset = np.r_[0, np.flatnonzero(separate) + 1, n]
    span = np.flatnonzero(counts >= 2)
    vertices = np.sort(np.r_[2 * reset, 2 * span + 1])
    real = (vertices % 2 != 0)
    start = (vertices[:-1] + 1) // 2
    stop = vertices[1:] // 2
    a = np.zeros(len(vertices))
    b = np.zeros(len(vertices))
    a[real] = length[last[span]]
    b[real] = length[first[span]]
    size = a[:-1] + b[1:] + (stop - start) * width
    assert (size > 0).all()
    internal = np.r_[0, eligible.cumsum()]
    capacities = internal[stop] - internal[start]
    data = np.zeros((len(size), 6), dtype=np.float64)
    data[:, 0] = a[:-1] / size
    data[:, 1] = b[1:] / size
    data[:, 2] = width / size
    data[:, 3] = capacities
    data[real[1:], 4] = eligible[span]
    data[real[1:], 5] = counts[span] - 2
    back = np.empty((len(data), 2), dtype=np.int32)
    solution = np.empty_like(back)
    low, high = 0., float(counts.max() + 1)
    best_count = 0
    best = np.zeros_like(solution)
    for _ in range(32):
        price = (low + high) * 0.5
        count = plan_host.lib.document_path(len(data), data.ctypes.data, price,
                                            back.ctypes.data, solution.ctypes.data)
        if count > target:
            high = price
        else:
            low = price
            if count > best_count:
                best_count = count
                best[:] = solution
            if count == target:
                break
    return counts, span, real, capacities, best_count, best


def solve_path(layout, eligible, original, solution):
    doc, row, length = layout
    n = len(eligible)
    target = original.sum()
    counts, span, real, capacities, best_count, best = solution
    # For equivalent internal rows preserve native omissions first.
    omitted = np.zeros(n, dtype=bool)
    omitted[span] = best[real[1:], 1]
    pure = np.flatnonzero(eligible & (counts == 1))
    edge = np.repeat(np.arange(len(capacities)), capacities)
    order = np.lexsort((~original[pure], edge))
    base = capacities.cumsum() - capacities
    within = np.arange(len(pure)) - base[edge]
    omitted[pure[order]] = within < best[edge, 0]
    assert omitted.sum() == best_count
    # If ties cause a discontinuous count jump, finish at the exact budget
    # with marginal additions from the lower-omission solution.
    if best_count < target:
        fraction = length / np.bincount(doc, weights=length)[doc]
        gone = np.bincount(doc, weights=fraction * omitted[row])
        increment = np.bincount(row, weights=(gone[doc] + fraction)**DEFICIT_EXPONENT
                                        - gone[doc]**DEFICIT_EXPONENT)
        candidates = np.flatnonzero(eligible & ~omitted)
        pick = increment[candidates].argsort()[:target - best_count]
        omitted[candidates[pick]] = True
    assert omitted.sum() == target and not (omitted & ~eligible).any()
    return omitted, best_count


def refine(layout, used, reserved, active, difficulty, path=None):
    original = np.ones(len(difficulty), dtype=bool)
    original[reserved] = False
    original[used] = False
    eligible = original.copy()
    eligible[used[active]] = True
    if path is None:
        path_solution = solve_counts(layout, eligible, int(original.sum()))
    else:
        path_mask, path_target, path_solution = path
        assert np.array_equal(eligible, path_mask) and original.sum() == path_target
    omitted, _ = solve_path(layout, eligible, original, path_solution)
    dst = np.flatnonzero(omitted[used])
    src = np.flatnonzero(original & ~omitted)
    assert len(dst) == len(src)
    used[dst[difficulty[used[dst]].argsort()]] = src[difficulty[src].argsort()]
    assert not omitted[used].any()
    assert len(np.unique(np.r_[used, reserved])) == len(used) + len(reserved)





def panel(rows, orders):
    # One 1024-token context per original row goes in the first four slots.
    # Prefer contexts with many *different* examples of local repetition, not
    # those dominated by a few repeated words. Only the inputs are used.
    n = rows.shape[0]
    x = rows[:, :, :-1].reshape(n, 8, 1024).int()
    t = torch.arange(1024, device=x.device, dtype=x.dtype)
    keyed = torch.sort((x << 10) + t, dim=-1).values
    ids = keyed >> 10
    repeated = (ids[:, :, 1:] == ids[:, :, :-1])
    gap = keyed[:, :, 1:] - keyed[:, :, :-1]
    first = torch.nn.functional.pad(~repeated[:, :, :-1], (1, 0), value=True)
    diverse = (first & repeated & (gap <= 64) & (gap >= 2)).sum(-1)
    # Flip the pair iff the original second half has a strictly higher count.
    old = orders[:, :, 0]
    front, back = old[:, :4], old[:, 4:]
    flip = diverse.gather(1, back) > diverse.gather(1, front)
    order = torch.cat((torch.where(flip, back, front), torch.where(flip, front, back)), 1)
    return order.unsqueeze(-1).expand_as(orders)
