"""The root replays' norm and readout helpers, and root 4's credits from its replay's readout sums."""
import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl

EPS = torch.finfo(torch.float32).eps


@gluon.jit
def _target_rows(X, Normalized, Weight, Labels, TargetClean, B1, B2, Records, Meta, Target,
                 WIDTH: gl.constexpr, SX: gl.constexpr, SN: gl.constexpr, SW: gl.constexpr):
    row = gl.program_id(0)
    col = gl.arange(0, WIDTH, gl.BlockedLayout([4], [32], [4], [0]))
    raw_label = gl.load(Labels + row)
    label = gl.maximum(raw_label, 0)
    x = gl.load(X + row * SX + col).to(gl.float32)
    normalized = gl.load(Normalized + row * SN + col).to(gl.bfloat16).to(gl.float32)
    weight = gl.load(Weight + label * SW + col).to(gl.float32)
    square = gl.sum(x * x, 0)
    inv = gl.rsqrt(square / 512.0 + 1.1920928955078125e-7)
    change_x = gl.sum((x * inv - normalized) * weight, 0)
    change_w = gl.sum(normalized * (weight - weight.to(gl.bfloat16).to(gl.float32)), 0)
    actual = gl.load(TargetClean + row).to(gl.float32)
    clean = actual + (change_x + change_w)
    raw = gl.sum(x * weight, 0)
    b1 = gl.load(B1 + row).to(gl.float32)
    b2 = gl.load(B2 + row).to(gl.float32)
    valid = (raw_label >= 0).to(gl.float32)
    gl.store(Records + row * 3, square)
    gl.store(Records + row * 3 + 1, raw)
    gl.store(Records + row * 3 + 2, clean)
    gl.store(Meta + row * 6, square)
    gl.store(Meta + row * 6 + 1, raw)
    gl.store(Meta + row * 6 + 2, b1)
    gl.store(Meta + row * 6 + 3, b2)
    gl.store(Meta + row * 6 + 4, valid)
    gl.store(Meta + row * 6 + 5, clean)
    gl.store(Target + row * WIDTH + col, weight)


def indexed_tokens(x, normalized, weight, labels, target_clean, b1, b2):
    """Each token's clean target terms: records (n, 3) = (x's sum of squares, x . the target's lm_head row, the clean
    target logit: the forward's, corrected from its bf16 operands to fp32), that row (n, d), and meta (n, 6) =
    (records' first two, b1, b2, label >= 0, the clean logit)."""
    n, d = x.shape
    normalized = normalized.reshape(n, d)
    records = x.new_empty((n, 3), dtype=torch.float32)
    meta = x.new_empty((n, 6), dtype=torch.float32)
    target = x.new_empty((n, d), dtype=torch.float32)
    _target_rows[(n,)](x, normalized, weight, labels, target_clean, b1.contiguous(), b2.contiguous(),
                       records, meta, target, d,
                       x.stride(0), normalized.stride(0), weight.stride(0),
                       num_warps=4, enable_fp_fusion=False)
    return records, target, meta


@triton.jit
def _signed_root_steps_kernel(Mid4, Mid6, Sign4, Sign6, Out4, Out6,
                              N: tl.constexpr, SCALE: tl.constexpr, FLOOR: tl.constexpr, BR: tl.constexpr):
    row = tl.program_id(0) * BR + tl.arange(0, BR)
    which = tl.program_id(1)
    col = tl.arange(0, 512)
    r_ok = row < N
    off = row[:, None] * 512 + col[None, :]
    if which == 0:
        x = tl.load(Mid4 + off, r_ok[:, None], 0.0)
        sgn = tl.load(Sign4 + row, r_ok, 0.0)
        rms = tl.maximum(tl.sqrt(tl.sum(x * x, 1)) * SCALE, FLOOR)
        tl.store(Out4 + row, rms * sgn, r_ok)
    else:
        x = tl.load(Mid6 + off, r_ok[:, None], 0.0)
        sgn = tl.load(Sign6 + row, r_ok, 0.0)
        rms = tl.maximum(tl.sqrt(tl.sum(x * x, 1)) * SCALE, FLOOR)
        tl.store(Out6 + row, rms * sgn, r_ok)


def signed_root_steps(mid4: torch.Tensor, mid6: torch.Tensor, sign4: torch.Tensor, sign6: torch.Tensor,
                      scale: float, floor: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Roots 4 and 6's signed steps per token, (n, 1) each: max(|mid| * scale, floor) times the drawn sign."""
    n = mid4.shape[0]
    out4 = torch.empty((n, 1), device=mid4.device, dtype=torch.float32)
    out6 = torch.empty((n, 1), device=mid4.device, dtype=torch.float32)
    _signed_root_steps_kernel[(triton.cdiv(n, 4), 2)](
        mid4.contiguous(), mid6.contiguous(), sign4.reshape(-1).contiguous(), sign6.reshape(-1).contiguous(),
        out4, out6, n, scale, floor, 4, num_warps=4, enable_fp_fusion=False)
    return out4, out6


@triton.jit
def _norm_inverses_from_xh_kernel(X, XH, Steps, Inv0, Inv, N: tl.constexpr, P: tl.constexpr,
                                  P_PAD: tl.constexpr, EPS_: tl.constexpr, BR: tl.constexpr):
    row = tl.program_id(0) * BR + tl.arange(0, BR)
    r_ok = row < N
    col512 = tl.arange(0, 512)
    x = tl.load(X + row[:, None] * 512 + col512[None, :], r_ok[:, None], 0.0).to(tl.float32)
    sq = tl.sum(x * x, 1)
    step = tl.load(Steps + row, r_ok, 0.0)
    inv0 = tl.rsqrt(sq * (1.0 / 512.0) + EPS_)
    tl.store(Inv0 + row, inv0, r_ok)
    colp = tl.arange(0, P_PAD)
    p_ok = r_ok[:, None] & (colp[None, :] < P)
    xh = tl.load(XH + row[:, None] * P + colp[None, :], p_ok, 0.0).to(tl.float32)
    inv = tl.rsqrt((sq[:, None] + (2.0 * step[:, None]) * xh + (step * step * 512.0)[:, None]) * (1.0 / 512.0) + EPS_)
    tl.store(Inv + row[:, None] * P + colp[None, :], inv, p_ok)


def root_norm_inverses_frame(x: torch.Tensor, steps: torch.Tensor, xh: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """The RMS-norm inverses of x (inv0: (n, 1)) and of x moved by its step along each frame row (inv: (n, P)), from
    xh = x @ frame.T, taking each row's squared norm as 512."""
    n, p = xh.shape
    p_pad = 1 << (p - 1).bit_length()
    inv0 = torch.empty((n, 1), device=x.device, dtype=torch.float32)
    inv = torch.empty((n, p), device=x.device, dtype=torch.float32)
    _norm_inverses_from_xh_kernel[(triton.cdiv(n, 4),)](
        x.contiguous(), xh.contiguous(), steps.reshape(-1).contiguous(), inv0, inv,
        n, p, p_pad, EPS, 4, num_warps=4, enable_fp_fusion=True)
    return inv0, inv


@triton.jit
def _replay_loss_res_frame_kernel(Stats, Fields, Labels, B1, B2, Steps, CtrlH, ResOut,
                                  N: tl.constexpr, P: tl.constexpr, P_PAD: tl.constexpr, BR: tl.constexpr):
    row = tl.program_id(0) * BR + tl.arange(0, BR)
    col = tl.arange(0, P_PAD)
    r_ok = row < N
    ok = r_ok[:, None] & (col[None, :] < P)
    base_s = row[:, None] * (6 * P) + col[None, :]
    dots = tl.load(Stats + base_s, ok, 0.0)
    dsq = tl.load(Stats + base_s + P, ok, 0.0)
    tdot = tl.load(Stats + base_s + 2 * P, ok, 0.0)
    mudot = tl.load(Stats + base_s + 3 * P, ok, 0.0)
    nudot = tl.load(Stats + base_s + 4 * P, ok, 0.0)
    quad = tl.load(Stats + base_s + 5 * P, ok, 0.0)
    sq = tl.load(Fields + row * 3, r_ok, 1.0)[:, None]
    raw = tl.load(Fields + row * 3 + 1, r_ok, 0.0)[:, None]
    clean = tl.load(Fields + row * 3 + 2, r_ok, 0.0)[:, None]
    b1 = tl.load(B1 + row, r_ok, 0.0)[:, None]
    b2 = tl.load(B2 + row, r_ok, 0.0)[:, None]
    lbl = tl.load(Labels + row, r_ok, -1)[:, None]
    eps: tl.constexpr = 1.1920928955078125e-7
    inv = tl.rsqrt((sq + 2.0 * dots + dsq) * (1.0 / 512.0) + eps)
    inv0 = tl.rsqrt(sq * (1.0 / 512.0) + eps)
    a = inv - inv0
    lin = a * b1 + inv * mudot
    change = lin + a * a * b2 + 2.0 * a * inv * nudot + inv * inv * quad - 0.5 * lin * lin
    moved = clean + (a * raw + inv * tdot)
    k_tanh: tl.constexpr = 2.0 * 1.4426950408889634 / 15.0
    em = tl.exp2(-tl.abs(moved) * k_tanh)
    ec = tl.exp2(-tl.abs(clean) * k_tanh)
    cap_m = tl.where(moved >= 0.0, 15.0, -15.0) * ((1.0 - em) / (1.0 + em))
    cap_c = tl.where(clean >= 0.0, 15.0, -15.0) * ((1.0 - ec) / (1.0 + ec))
    lc = tl.where(lbl >= 0, change - (cap_m - cap_c), 0.0)
    inv_step = 1.0 / tl.load(Steps + row, r_ok, 1.0)[:, None]
    ctrl_h = tl.load(CtrlH + row[:, None] * P + col[None, :], ok, 0.0)
    res = lc * inv_step - ctrl_h
    tl.store(ResOut + row[:, None] * P + col[None, :], res.to(tl.bfloat16), ok)


@triton.jit
def _frame_recon_scatter_kernel(Res, Frame, Control, Boost, DstIdx, Out,
                                N: tl.constexpr, P: tl.constexpr,
                                BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rm = pid_m * BM + tl.arange(0, BM)
    rn = pid_n * BN + tl.arange(0, BN)
    r_ok = rm < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in tl.range(0, P, BK, num_stages=3):
        rk = k0 + tl.arange(0, BK)
        a = tl.load(Res + rm[:, None] * P + rk[None, :], r_ok[:, None], other=0.0)
        b = tl.load(Frame + rk[:, None] * 512 + rn[None, :])
        acc = tl.dot(a, b, acc)
    ctrl = tl.load(Control + rm[:, None] * 512 + rn[None, :], r_ok[:, None], other=0.0).to(tl.float32)
    boost = tl.load(Boost + rm, r_ok, other=1.0)[:, None]
    val = ctrl + (boost * (1.0 / 512.0)) * acc
    dst_row = tl.load(DstIdx + rm, r_ok, other=0).to(tl.int64)
    tl.store(Out + dst_row[:, None] * 512 + rn[None, :], val, r_ok[:, None])


def loss_and_credits_frame(stats: torch.Tensor, fields: torch.Tensor, labels: torch.Tensor,
                           b1: torch.Tensor, b2: torch.Tensor, steps: torch.Tensor,
                           control: torch.Tensor, frame_bf16: torch.Tensor, boost: torch.Tensor,
                           out: torch.Tensor, dst_idx: torch.Tensor, ctrl_h: torch.Tensor):
    """Root 4's credits at its sampled positions, into rows dst_idx of out: the control plus, back through the frame
    at weight boost (the inverse inclusion probability), each move's loss change per unit step (from the readout sums
    stats (n, 6, P)) minus ctrl_h = control @ frame.T. Takes the frame's rows as orthogonal with squared norm 512."""
    n, _, p = stats.shape
    p_pad = 1 << (p - 1).bit_length()
    ctrl_c = control.float().contiguous()
    ctrl_h = ctrl_h.contiguous()
    res_bf16 = torch.empty((n, p), device=stats.device, dtype=torch.bfloat16)
    _replay_loss_res_frame_kernel[(triton.cdiv(n, 4),)](
        stats.contiguous(), fields.contiguous(), labels.contiguous(), b1.contiguous(), b2.contiguous(),
        steps.reshape(-1).contiguous(), ctrl_h, res_bf16, n, p, p_pad, 4, num_warps=4, enable_fp_fusion=True)
    _frame_recon_scatter_kernel[(triton.cdiv(n, 32), 4)](
        res_bf16, frame_bf16.contiguous(), ctrl_c, boost.reshape(-1).contiguous(), dst_idx.contiguous(), out,
        n, p, 32, 128, 64, num_warps=4, enable_fp_fusion=True)
