"""Forward axis probes of the raw linear Q/K maps of Block 5.

For each axis move, evaluate the folded two-RMSNorm and a degree-two
moment model of the response of the whole neighboring attention panel.
Q uses one simultaneous moved softmax over all the selected keys;
K uses one exact raw-key move in the orthogonal complement to the key within the pair plane.
Only the chosen step, inverse RoPE and the raw linear projection participate
in decoding the measured response.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def _raw_keys(Proj, Cos, Sin, Raw, B: tl.constexpr, T: tl.constexpr):
    ch = tl.program_id(1)
    pos = tl.program_id(0) * 16 + tl.arange(0, 16)
    tok = ((ch // 8) % B) * T + pos
    d = tl.arange(0, 32)
    xoff = tok[:, None] * 1024 + (ch // (8 * B)) * 512 + ch % 8 * 64 + d[None, :]
    u0 = tl.load(Proj + xoff).to(tl.float32)
    u1 = tl.load(Proj + xoff + 32).to(tl.float32)
    cos = tl.load(Cos + pos[:, None] * 32 + d[None, :])
    sin = tl.load(Sin + pos[:, None] * 32 + d[None, :])
    r0 = (u0 * cos + u1 * sin).to(tl.bfloat16).to(tl.float32)
    r1 = (u1 * cos - u0 * sin).to(tl.bfloat16).to(tl.float32)
    dest = (ch * T + pos[:, None]) * 64 + d[None, :]
    tl.store(Raw + dest, r0)
    tl.store(Raw + dest + 32, r1)


def raw_images(x, wqk, cos, sin):
    b, t, _ = x.shape
    raw = torch.empty((2, b, 8, t, 64), dtype=torch.bfloat16, device=x.device)
    proj = torch.mm(x.reshape(-1, 512).to(torch.bfloat16), wqk.T)
    _raw_keys[(t // 16, b * 16)](proj, cos, sin, raw, b, t)
    return raw[0], raw[1]


@triton.jit
def _centers(Y, Z, YZ, V, Wc, Y2, V2, YW, T: tl.constexpr, N: tl.constexpr):
    ch = tl.program_id(0)
    p = tl.program_id(1) * 32 + tl.arange(0, 32)
    z = (ch // 8 * T + p[:, None]) * 512 + ch % 8 * 64 + tl.arange(0, 64)[None, :]
    y = tl.load(Y + z).to(tl.float32)
    h = ch % 8
    wc = tl.load(Wc + h * 64 + tl.arange(0, 64))
    iv = (ch * T + p[:, None]) * 64 + tl.arange(0, 64)[None, :]
    v = tl.load(V + iv).to(tl.float32)
    tl.store(Y2 + ch * T + p, tl.sum(y * y * wc[None, :], 1))
    tl.store(V2 + ch * T + p, tl.sum(v * v * wc[None, :], 1))
    tl.store(YW + iv, y * wc[None, :])
    for j in tl.static_range(2):
        basis = tl.load(Z + j * N * 512 + z).to(tl.float32)
        tl.store(YZ + (ch * 2 + j) * T + p, tl.sum(y * basis, 1))


@triton.jit
def _prepare(X, Wo, Reg, Wc, N: tl.constexpr):
    pid = tl.program_id(0)
    c = tl.arange(0, 512)
    if pid < N // 8:
        row = pid * 8 + tl.arange(0, 8)
        ix = row[:, None] * 512 + c[None, :]
        x = tl.load(X + ix).to(tl.float32)
        eps: tl.constexpr = 1.1920928955078125e-7
        tl.store(Reg + row, eps * (tl.sum(x * x, 1) * (1.0 / 512.0) + eps))
    else:
        j = (pid - N // 8) * 8 + tl.arange(0, 8)
        w = tl.load(Wo + c[:, None] * 512 + j[None, :]).to(tl.float32)
        tl.store(Wc + j, tl.sum(w * w, 0))


def prepare(wo, step, blk):
    n = blk.numel() // 512
    reg = torch.empty(n, dtype=torch.float32, device=wo.device)
    wc = torch.empty(512, dtype=torch.float32, device=wo.device)
    _prepare[(n // 8 + 64,)](blk, wo, reg, wc, n)
    return (wc, wo, step), reg


@triton.jit
def _cap(x):
    return tl.inline_asm_elementwise('tanh.approx.f32 $0, $1;', constraints='=f,f',
        args=[x * (1.0 / 15.0)], dtype=tl.float32, is_pure=True, pack=1) * 15.0


@triton.jit
def _loss(p0, p1, energy, Gram, RO, row, SIZE: tl.constexpr, N: tl.constexpr):
    """Loss at x + p0 * e0 + p1 * e1 + orthogonal remainder with full estimated writer energy."""
    dt = p0 * tl.load(Gram + row)[:, None]
    dm = p0 * tl.load(Gram + SIZE + row)[:, None] + p1 * tl.load(Gram + SIZE * 2 + row)[:, None]
    d2 = tl.maximum(energy, p0 * p0 + p1 * p1)
    x2 = tl.load(RO + row)[:, None]
    raw = tl.load(RO + N + row)[:, None]
    clean = tl.load(RO + 2 * N + row)[:, None]
    inv0 = tl.load(RO + 3 * N + row)[:, None]
    b1 = tl.load(RO + 5 * N + row)[:, None]
    b2 = tl.load(RO + 6 * N + row)[:, None]
    md = tl.load(RO + 7 * N + row)[:, None]
    cw = tl.load(RO + 8 * N + row)[:, None]
    inv = tl.rsqrt(tl.maximum(x2 + d2, 0.0) * (1.0 / 512.0) + 1.1920928955078125e-7)
    # Stable inverse-norm difference, exactly zero on a zero displacement.
    a = -(d2 * (1.0 / 512.0)) * (inv * inv0) * (inv * inv0) / (inv + inv0)
    lin = a * b1 + inv * dm
    nu = cw * dt
    logz = lin + (a * a) * b2 + 2.0 * a * inv * nu + (inv * inv) * (d2 * md) - 0.5 * (lin * lin)
    change = a * raw + inv * dt
    moved = clean + change
    # Evaluate tanh(moved) - tanh(clean) by the tanh subtraction identity.
    cap_change = _cap(change) * (1.0 - _cap(moved) * _cap(clean) * (1.0 / 225.0))
    return tl.where(x2 >= 0.0, logz - cap_change, 0.0)


@triton.jit
def _radius_moment(b, keys, keys2, shift, linear, square, projection):
    # Degree two in the simultaneous logit changes. The constant and
    # linear coefficients already include the shared radial shift.
    c = tl.sum(shift * projection, 1)[:, None]
    f = tl.dot((linear * projection).to(tl.bfloat16), keys)
    g = tl.dot((square * projection).to(tl.bfloat16), keys2)
    return c + b * (f + b * g)


@triton.jit
def _both_replay(RawQ, K, V, Lse, YZ, Y2, V2, YW, Z, Gram, RO, Tail, Reg, Parts, DQ,
                 Cos, Sin, LagDraw, N: tl.constexpr, T: tl.constexpr, STRIDE: tl.constexpr,
                 NEAR: tl.constexpr, SLOTS: tl.constexpr, BLOCK: tl.constexpr, Q_GAIN: tl.constexpr):
    ch = tl.program_id(1)
    b, g = ch // 8, ch % 8
    qpos = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    qtok = b * T + qpos
    d = tl.arange(0, 64)
    iq = (ch * T + qpos[:, None]) * 64 + d[None, :]
    rawq = tl.load(RawQ + iq).to(tl.float32)
    r2 = tl.sum(rawq * rawq, 1) / 64.0 + tl.load(Reg + qtok)
    r = tl.sqrt(r2)[:, None]
    q = (rawq / r).to(tl.bfloat16)
    # Perturb exactly one raw coordinate per direction. With the near
    # root of (x+u)^2 = x^2+C all candidates have the same increased
    # squared norm. This allows direct contraction of the mixed moments.
    expansion: tl.constexpr = 0.5
    step = tl.where(rawq < 0, -expansion, expansion) / (tl.sqrt(rawq * rawq + expansion) + tl.abs(rawq))
    delta = expansion / 64.0
    moved = tl.sqrt(r2[:, None] + delta)
    aq = -delta / (moved * (r + moved))
    bq = (step * 0.125) / moved
    qf = q.to(tl.float32)
    qq = tl.maximum(tl.sum(qf * qf, 1)[None, :], 1.e-7)
    lse = tl.load(Lse + ch * T + qpos)
    zi = qtok[:, None] * 512 + g * 64 + d[None, :]
    z0 = tl.load(Z + zi)
    z1 = tl.load(Z + N * 512 + zi)
    ri = ch * 2 * T + qpos
    y0 = tl.load(YZ + ri)
    y1 = tl.load(YZ + ri + T)
    yw = tl.load(YW + iq)
    y2 = tl.load(Y2 + ch * T + qpos)
    tail = tl.load(Tail)
    d2 = tl.full((BLOCK, 64), 0.0, tl.float32)
    den = tl.full((BLOCK, 64), 1.0, tl.float32)
    m0 = tl.full((BLOCK, 64), 0.0, tl.float32)
    m1 = tl.full((BLOCK, 64), 0.0, tl.float32)
    bits = tl.load(LagDraw + ch)
    for slot in tl.range(SLOTS, num_stages=1):
        offset = tl.where(slot < NEAR, slot, 2 * slot - NEAR + ((bits >> slot) & 1))
        inv_prob = tl.where(slot < NEAR, 1.0, 2.0)
        kpos = (qpos + T - offset * BLOCK) % T
        ik = (ch * T + kpos[:, None]) * 64 + d[None, :]
        k = tl.load(K + ik)
        kf = k.to(tl.float32)
        kk = tl.sum(kf * kf, 1)[:, None]
        kq = tl.dot(k, tl.trans(q))
        reg = tl.load(Reg + b * T + kpos)[:, None]
        ki = tl.rsqrt(kk / 64.0 + reg)
        score = kq * 0.125 * ki
        prob = tl.exp2((score - lse[None, :]) * 1.4426950408889634)
        lag = qpos[None, :] - kpos[:, None]
        prob = tl.where((lag >= 0) & (lag <= 1024), tl.minimum(prob, 1.0), 0.0)
        v = tl.load(V + ik)
        f0 = (tl.dot(v, tl.trans(z0)) - y0[None, :]) * tail
        f1 = (tl.dot(v, tl.trans(z1)) - y1[None, :]) * tail
        v2 = tl.load(V2 + ch * T + kpos)
        sq = tl.maximum(y2[None, :] + v2[:, None] - 2.0 * tl.dot(v, tl.trans(yw)), 0.0) * tail * tail
        # For each receiver use a 1-D probe frame inside span(k,q).
        # The Gram-Schmidt direction d=q-alpha*k is orthogonal to the raw key.
        alpha = kq / tl.maximum(kk, 1.e-10)
        d_sq = tl.maximum(qq - kq * alpha, 0.0)
        flip = 1.0 - 2.0 * ((kpos[:, None] ^ qpos[None, :] ^ g) & 1).to(tl.float32)
        u = 0.0625 * flip
        # Exact dot product and squared norm of k+u*d use k.d=0, q.d=d.d.
        moved_dot = kq + u * d_sq
        moved_norm2 = kk + (u * u) * d_sq
        moved_score = moved_dot * 0.125 * tl.rsqrt(moved_norm2 / 64.0 + reg)
        change = prob * (tl.exp2((moved_score - score) * 1.4426950408889634) - 1.0)
        w = tl.trans(change / (1.0 + change))
        move = tl.trans(_loss(w * tl.trans(f0), w * tl.trans(f1), w * w * tl.trans(sq), Gram, RO, qtok, N, STRIDE))
        # Decode along d. The common 1/step factor is applied in _finish.
        coeff = tl.where(prob > 0, move * flip / tl.maximum(d_sq, 1.e-6), 0.0)
        key = tl.dot(coeff.to(tl.bfloat16), q) - tl.sum(coeff * alpha, 1)[:, None] * kf
        tl.store(Parts + slot * N * 512 + ik, key * inv_prob)

        p = tl.trans(prob) * inv_prob
        kn = (kf * ki).to(tl.bfloat16)
        # All Q coordinates move all panel keys simultaneously, with a common
        # shifted softmax partition accumulated across the entire window.
        z = aq * tl.trans(score)
        kn2 = (kn.to(tl.float32) * kn.to(tl.float32)).to(tl.bfloat16)
        # p * ((z + b*k) + (z + b*k)^2/2)
        shift = p * z * (1.0 + 0.5 * z)
        linear = p * (1.0 + z)
        square = p * 0.5
        den += _radius_moment(bq, kn, kn2, shift, linear, square, 1.0)
        m0 += _radius_moment(bq, kn, kn2, shift, linear, square, tl.trans(f0))
        m1 += _radius_moment(bq, kn, kn2, shift, linear, square, tl.trans(f1))
        d2 += _radius_moment(bq, kn, kn2, z * z, 2.0 * z, 1.0, p * tl.trans(prob * sq))
    inv = 1.0 / tl.maximum(den, 0.25)
    dq = _loss(m0 * inv, m1 * inv, d2 * inv * inv, Gram, RO, qtok, N, STRIDE)
    c = tl.arange(0, 32)
    co = tl.load(Cos + qpos[:, None] * 32 + c[None, :])
    si = tl.load(Sin + qpos[:, None] * 32 + c[None, :])
    dest = qtok[:, None] * 1024 + g * 64 + c[None, :]
    dq = dq / step
    q0, q1 = tl.split(tl.permute(tl.reshape(dq, (BLOCK, 2, 32)), (0, 2, 1)))
    tl.store(DQ + dest, (q0 * co - q1 * si) * Q_GAIN)
    tl.store(DQ + dest + 32, (q1 * co + q0 * si) * Q_GAIN)


@triton.jit
def _finish(Parts, Cos, Sin, Dest, N: tl.constexpr, T: tl.constexpr,
            SLOTS: tl.constexpr, SCALE: tl.constexpr):
    pos = tl.program_id(0) * 32 + tl.arange(0, 32)
    ch = tl.program_id(1)
    c = tl.arange(0, 32)
    src = (ch * T + pos[:, None]) * 64 + c[None, :]
    x = tl.zeros((32, 32), tl.float32)
    y = tl.zeros((32, 32), tl.float32)
    for j in tl.static_range(SLOTS):
        x += tl.load(Parts + j * N * 512 + src).to(tl.float32)
        y += tl.load(Parts + j * N * 512 + src + 32).to(tl.float32)
    co = tl.load(Cos + pos[:, None] * 32 + c[None, :])
    si = tl.load(Sin + pos[:, None] * 32 + c[None, :])
    dest = ((ch // 8) * T + pos[:, None]) * 1024 + 512 + (ch % 8) * 64 + c[None, :]
    tl.store(Dest + dest, (x * co - y * si) * SCALE)
    tl.store(Dest + dest + 32, (y * co + x * si) * SCALE)


def replay(rawq, wqk, k, v, lse, y, reg, cos, sin, pack, plane, ro, tail, k_gain, q_gain,
           lag_draw, near, slots, block=32):
    wc, wo, step = pack
    b, h, t, _ = k.shape
    n = b * t
    frame, gram = plane
    z = torch.mm(frame, wo)
    yz = torch.empty((b * h, 2, t), device=k.device, dtype=torch.float32)
    y2 = torch.empty((b * h, t), device=k.device, dtype=torch.float32)
    v2 = torch.empty_like(y2)
    yw = torch.empty_like(k)
    _centers[(b * 8, t // 32)](y, z, yz, v, wc, y2, v2, yw, t, n, num_warps=4)
    assert b * h <= lag_draw.numel()
    k_part = torch.empty((slots, n, 512), dtype=k.dtype, device=k.device)
    dqk = torch.empty((n, 1024), device=k.device, dtype=k.dtype)
    _both_replay[(t // block, b * 8)](
        rawq, k, v, lse, yz, y2, v2, yw, z, gram, ro, tail, reg, k_part, dqk,
        cos, sin, lag_draw, n, t, ro.stride(0), near, slots, block, q_gain, num_warps=4, num_stages=1)
    _finish[(t // 32, b * 8)](k_part, cos, sin, dqk, n, t, slots, k_gain / step)
    return torch.mm(dqk, wqk)
