import forward_kernels
import torch
import triton
import triton.language as tl
@triton.jit
def _publish(Raw, X, Value, WGate, Ids, Slots, Cos, Sin, Q, K, V, Qi, Ki, Qsq, Gate,
             B: tl.constexpr, T: tl.constexpr, SLOT, BM: tl.constexpr):
    tile = tl.program_id(0)
    head = tl.program_id(1)
    pos = tile * BM + tl.arange(0, BM)
    seq = pos // T
    time = pos % T
    half = tl.arange(0, 32)
    word_slot = tl.load(Slots + pos).to(tl.int32)
    source = word_slot[:, None] * 1536 + head * 64 + half[None, :]
    q0 = tl.load(Raw + source).to(tl.float32)
    q1 = tl.load(Raw + source + 32).to(tl.float32)
    k0 = tl.load(Raw + source + 512).to(tl.float32)
    k1 = tl.load(Raw + source + 544).to(tl.float32)
    rotation = time[:, None] * 32 + half[None, :]
    c = tl.load(Cos + rotation).to(tl.float32)
    s = tl.load(Sin + rotation).to(tl.float32)
    qr0, qr1 = q0 * c + q1 * s, q1 * c - q0 * s
    kr0, kr1 = k0 * c + k1 * s, k1 * c - k0 * s
    qi = tl.rsqrt(tl.sum(qr0 * qr0 + qr1 * qr1, 1) * (1.0 / 64) + 1.1920928955078125e-7)
    ki = tl.rsqrt(tl.sum(kr0 * kr0 + kr1 * kr1, 1) * (1.0 / 64) + 1.1920928955078125e-7)
    scalar = ((SLOT * B + seq) * 8 + head) * T + time
    dst = scalar[:, None] * 64 + half[None, :]
    tl.store(Q + dst, qr0 * qi[:, None])
    tl.store(Q + dst + 32, qr1 * qi[:, None])
    tl.store(K + dst, kr0 * ki[:, None])
    tl.store(K + dst + 32, kr1 * ki[:, None])
    tl.store(Qi + scalar, qi)
    tl.store(Ki + scalar, ki)
    tl.store(Qsq + scalar, tl.sum(q0 * q0 + q1 * q1, 1))
    x = tl.load(X + pos[:, None] * 512 + half[None, :]).to(tl.float32)
    w = tl.load(WGate + head * 32 + half).to(tl.float32)
    gate_bf = tl.sum(x * w[None, :], 1).to(tl.bfloat16)
    tl.store(Gate + pos * 8 + head, gate_bf)
    gain = 2.0 / (1.0 + tl.exp2(-gate_bf.to(tl.float32) * 1.4426950408889634))
    word = tl.load(Ids + pos).to(tl.int32)
    ve_off = word[:, None] * 512 + head * 64 + half[None, :]
    ve0, ve1 = tl.load(Value + ve_off).to(tl.float32), tl.load(Value + ve_off + 32).to(tl.float32)
    v0, v1 = tl.load(Raw + source + 1024).to(tl.float32), tl.load(Raw + source + 1056).to(tl.float32)
    tl.store(V + dst, v0 + gain[:, None] * ve0)
    tl.store(V + dst + 32, v1 + gain[:, None] * ve1)
@triton.jit
def _gather(X, Reps, Count, Packed, M: tl.constexpr, BT: tl.constexpr):
    rows = tl.program_id(0) * BT + tl.arange(0, BT)
    valid = rows < tl.load(Count).to(tl.int32)
    if tl.program_id(0) * BT < tl.load(Count):
        pos = tl.load(Reps + rows, mask=valid, other=0).to(tl.int32)
        channels = tl.arange(0, 512)
        x = tl.load(X + pos[:, None] * 512 + channels[None, :])
        tl.store(Packed + rows[:, None] * 512 + channels[None, :], x)
def qkv_proj_word(xn_bf16, w_qkv, ve, w_gate, cos, sin, q_win, k_win, v_win, query_inv, key_inv,
                  sq_win, slot, keep=8, token_ids=None, word_plan=None):
    b, t, _ = xn_bf16.shape
    m = b * t
    representatives, slots, count = word_plan
    inputs = torch.empty((m, 512), dtype=xn_bf16.dtype, device=xn_bf16.device)
    _gather[(m // 8,)](xn_bf16, representatives, count, inputs, m, 8, num_warps=4)
    raw = torch.empty((m, 1536), dtype=xn_bf16.dtype, device=xn_bf16.device)
    forward_kernels._word_projection(inputs, w_qkv, raw, None, count, 0, 64, 128)
    gate = torch.empty((b, t, 8), dtype=xn_bf16.dtype, device=xn_bf16.device)
    _publish[(m // 16, 8)](raw, xn_bf16, ve, w_gate, token_ids, slots, cos, sin,
                            q_win, k_win, v_win, query_inv, key_inv, sq_win, gate,
                            b, t, slot, 16, num_warps=4)
    return gate
