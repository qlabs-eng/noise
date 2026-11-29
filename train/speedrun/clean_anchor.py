"""The Cut's readout from the forward's logits: each token's clean loss, the lm_head credit, the readout credit (the
top root) and the head moments the root replays read. Each row keeps its own Walsh signs and class draws.

The lm_head credit of a class is the loss with its logit moved up by 0.1 minus the loss with it moved down by 0.1,
at scale 320. The readout credit carries back the loss change per unit step of the final stream along 512 signed
Walsh directions, by a second-order expansion of the log-partition whose two second-order sums over weight rows use
128 classes, one drawn from every 32, at weight 32."""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice

import fwht
from identity_vocab import _tanh_exp2


@triton.jit
def _x_sq_inv_step(X, SqOut, InvOut, StepOut, EPS: tl.constexpr, BR: tl.constexpr):
    row = tl.program_id(0) * BR + tl.arange(0, BR)
    col = tl.arange(0, 512)
    x = tl.load(X + row[:, None] * 512 + col[None, :]).to(tl.float32)
    sq = tl.sum(x * x, 1)
    msq = sq * (1.0 / 512.0)
    tl.store(SqOut + row, sq)
    tl.store(InvOut + row, tl.rsqrt(msq + EPS))
    tl.store(StepOut + row, 0.005 * tl.maximum(tl.sqrt(msq), 1.0e-6))


@triton.jit
def _finish(X, Y, Frames, Head, Base, TargetZ, Square, Step, Inv0, B1, B2, Mu, Nu, Quad, Output,
            N: tl.constexpr, T: tl.constexpr, EPS: tl.constexpr, BR: tl.constexpr):
    pid = tl.program_id(0)
    row = pid * BR + tl.arange(0, BR)
    col = tl.arange(0, 512)
    pos = row[:, None] * 512 + col[None, :]
    keep = row < N
    sign = tl.load(Frames + (pid * BR // T) * 512 + col)[None, :]
    label = tl.load(Y + row, keep, -1)
    target = tl.maximum(label, 0)
    square = tl.load(Square + row, keep, 0)[:, None]
    step = tl.load(Step + row, keep, 1)[:, None]
    inv0 = tl.load(Inv0 + row, keep, 1)[:, None]
    x = tl.load(X + pos, keep[:, None], 0).to(tl.bfloat16).to(tl.float32)
    xh = fwht._butterfly(x * sign, BR)
    inv = tl.rsqrt((square + (2. * step) * xh + (step * step) * 512.) / 512. + EPS)
    a = inv - inv0
    b1 = tl.load(B1 + row, keep, 0)[:, None]
    b2 = tl.load(B2 + row, keep, 0)[:, None]
    mu = tl.load(Mu + pos, keep[:, None], 0).to(tl.bfloat16).to(tl.float32)
    muh = fwht._butterfly(mu * sign, BR)
    lin = a * b1 + inv * step * muh
    nu = tl.load(Nu + pos, keep[:, None], 0).to(tl.bfloat16).to(tl.float32)
    nuh = fwht._butterfly(nu * sign, BR)
    quad = tl.load(Quad + pos, keep[:, None], 0, eviction_policy='evict_first')
    change = lin + a * a * b2 + 2. * a * inv * step * nuh + (inv * inv) * (step * step) * quad - .5 * lin * lin
    w = tl.load(Head + target[:, None] * 512 + col[None, :])
    w = fwht._butterfly(w.to(tl.float32) * sign, BR)
    base = tl.load(Base + row, keep, 0)[:, None]
    zm = (base + step * w) * inv
    moved = 15.0 * _tanh_exp2(zm, 15.0)
    tz = tl.load(TargetZ + row, keep, 0)
    clean = (15.0 * _tanh_exp2(tz, 15.0))[:, None]
    derivative = tl.where(label[:, None] >= 0, (change - (moved - clean)) / step, 0.)
    credit = fwht._butterfly(derivative.to(tl.bfloat16).to(tl.float32), BR) * sign / 512.
    tl.store(Output + pos, credit, keep[:, None])


def class_indices(tail_draws, v, device):
    """Each row's sampled classes: its drawn offset within every 32 consecutive classes."""
    base = torch.arange(v // 32, device=device) * 32
    return torch.stack([base + draw for draw in tail_draws])


@triton.jit
def _gather_project_sq(WB, IX, Signs, OutSW, OutProjSq, M: tl.constexpr, BR: tl.constexpr):
    """Gathers sampled lm_head rows and their squared signed Walsh transforms into two (rows, M, 512) bf16 blocks."""
    idx = tl.program_id(0) * BR + tl.arange(0, BR)
    col = tl.arange(0, 512)
    r = idx // M
    tok_id = tl.load(IX + idx).to(tl.int64)
    w_bf = tl.load(WB + tok_id[:, None] * 512 + col[None, :])
    off = idx[:, None].to(tl.int64) * 512 + col[None, :]
    tl.store(OutSW + off, w_bf)
    sign = tl.load(Signs + r[:, None] * 512 + col[None, :])
    p = fwht._butterfly(w_bf.to(tl.float32) * sign, BR)
    tl.store(OutProjSq + off, (p * p).to(tl.bfloat16))


@triton.jit
def _cap_and_factors(Clean, Labels, Inv, Indices, WMeanSq,
                     LossOut, HeadOut, Linear, Quadratic, Cross, Stats, TargetCleanOut,
                     N: tl.constexpr, T: tl.constexpr, V: tl.constexpr):
    row = tl.program_id(0).to(tl.int64)
    columns = tl.arange(0, V)
    offset = row * V + columns
    zf = tl.load(Clean + offset, eviction_policy='evict_first').to(tl.float32)
    label = tl.load(Labels + row)

    log2e: tl.constexpr = 1.4426950408889634
    th: tl.constexpr = 0.006666567895065218  # tanh(0.1 / 15) to fp32 precision
    tangent = _tanh_exp2(zf, 15.0)
    clean = 15.0 * tangent
    up = 15.0 * ((tangent + th) / (1.0 + tangent * th))
    dn = 15.0 * ((tangent - th) / (1.0 - tangent * th))

    mass = tl.exp2(clean * log2e)
    partition = tl.sum(mass, 0)
    probability = mass * (1.0 / partition)

    target_col = tl.maximum(label, 0)
    target = tl.load(Clean + row * V + target_col).to(tl.float32)
    target_clean = 15.0 * _tanh_exp2(target, 15.0)
    tl.store(TargetCleanOut + row, target)
    tl.store(LossOut + row, tl.where(label >= 0, tl.log(partition) - target_clean, 0.0))

    a = probability * (tl.exp2((up - clean) * log2e) - 1.0)
    b = probability * (tl.exp2((dn - clean) * log2e) - 1.0)
    diff = libdevice.log1p((a - b) / (1.0 + b))
    delta = diff - tl.where(columns == label, up - dn, 0.0)
    tl.store(HeadOut + offset, tl.where(label >= 0, delta * 320.0, 0.0).to(tl.bfloat16))

    inv = tl.load(Inv + row)
    base = zf / inv
    slope = 1.0 - tangent * tangent
    first = probability * slope
    second = 0.5 * probability * (slope * slope - (2.0 / 15.0) * tangent * slope)
    w_msq = tl.load(WMeanSq + columns)
    tl.store(Linear + offset, first)
    tl.store(Stats + row, tl.sum(first * base, 0))
    tl.store(Stats + N + row, tl.sum(second * base * base, 0))
    tl.store(Stats + 2 * N + row, target / inv)
    tl.store(Stats + 3 * N + row, tl.sum(second * w_msq, 0))
    slots = tl.arange(0, V // 32)
    ids = tl.load(Indices + (row // T) * (V // 32) + slots).to(tl.int32)
    selected = tl.gather(second, ids, 0) * 32.0
    tl.store(Quadratic + row * (V // 32) + slots, selected)
    tl.store(Cross + row * (V // 32) + slots, selected * tl.gather(base, ids, 0))


def readout(x, y, wb, frames_t, ix, w_msq, eps, clean):
    n, v = clean.shape
    rows = frames_t.shape[0]
    t = n // rows
    m = ix.shape[1]
    dev = clean.device
    sq, inv, steps = (torch.empty((n, 1), device=dev, dtype=torch.float32) for _ in range(3))
    _x_sq_inv_step[(triton.cdiv(n, 4),)](x, sq, inv, steps, eps, 4, num_warps=2)
    clean_loss = torch.empty((n,), device=dev, dtype=torch.float32)
    head = torch.empty((n, v), device=dev, dtype=torch.bfloat16)
    c1 = torch.empty((n, v), device=dev, dtype=wb.dtype)
    qc = torch.empty((2, rows, t, m), device=dev, dtype=wb.dtype)
    stats = torch.empty((4, n), device=dev, dtype=torch.float32)
    target_z = torch.empty((n,), device=dev, dtype=torch.float32)
    _cap_and_factors[(n,)](
        clean, y, inv, ix, w_msq,
        clean_loss, head, c1, qc[1].view(n, m), qc[0].view(n, m), stats, target_z,
        n, t, v, num_warps=8,
    )
    mu = torch.mm(c1, wb, out_dtype=torch.float32)
    wp = torch.empty((2, rows, m, 512), device=dev, dtype=wb.dtype)
    _gather_project_sq[(triton.cdiv(rows * m, 2),)](
        wb, ix, frames_t, wp[0], wp[1], m, 2, num_warps=2,
    )
    nq = torch.bmm(qc.view(2 * rows, t, m), wp.view(2 * rows, m, 512), out_dtype=torch.float32)
    nu = nq[:rows].reshape(n, 512)
    quad = nq[rows:].reshape(n, 512)
    credit = torch.empty_like(x, dtype=torch.float32)
    _finish[(triton.cdiv(n, 2),)](
        x, y, frames_t, wb, stats[2].view(n, 1), target_z,
        sq, steps, inv, stats[0], stats[1], mu, nu, quad, credit,
        n, t, eps, 2, num_warps=2, enable_fp_fusion=False,
    )
    return clean_loss, head, credit, (stats[0], stats[1], mu, nu, stats[3]), target_z
