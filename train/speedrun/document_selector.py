import numpy as np


WINDOW = 32
RANK_SPAN = 16


def document_fragments(rows):
    height, width = rows.shape
    starts = np.flatnonzero(rows == rows[0, 0])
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


def choose_rows(rows, batches, mask, omissions, identity, difficulty):
    doc, row, length = document_fragments(rows)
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
    return used
