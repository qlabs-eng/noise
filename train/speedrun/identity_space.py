import numpy as np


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
