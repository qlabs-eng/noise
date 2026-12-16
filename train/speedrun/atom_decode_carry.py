"""Fused Atom Root-6/Root-5 decode, carry, and zero-SMEM Hopper Gluon WTE FWHT pack."""
import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl


@triton.jit
def _rcp_t(x):
    return tl.inline_asm_elementwise(
        "rcp.approx.ftz.f32 $0, $1;", constraints="=f,f",
        args=[x], dtype=tl.float32, is_pure=True, pack=1)


@gluon.jit
def _gl_rcp(x):
    return gl.inline_asm_elementwise(
        "rcp.approx.ftz.f32 $0, $1;", "=f,f", [x],
        dtype=gl.float32, is_pure=True, pack=1)


@gluon.jit
def _warp_fwht512(v, col, BR: gl.constexpr, row_lay: gl.constexpr):
    """Zero-SMEM, 1-warp-per-row 512-point FWHT for BlockedLayout([1, 16], [1, 32], [BR, 1], [1, 0])."""
    u = gl.reshape(v, [BR, 32, 16])
    for _ in gl.static_range(4):
        a, b = gl.split(gl.reshape(u, [BR, 32, 8, 2]))
        u = gl.reshape(gl.permute(gl.join(a + b, a - b), (0, 1, 3, 2)), [BR, 32, 16])
    v = gl.convert_layout(gl.reshape(u, [BR, 512]), row_lay)
    p = gl.inline_asm_elementwise("shfl.sync.bfly.b32 $0, $1, 1, 0x1f, 0xffffffff;", "=f,f", [v], dtype=gl.float32, is_pure=True, pack=1)
    v = gl.where((((col >> 4) & 1) != 0)[None, :], p - v, v + p)
    p = gl.inline_asm_elementwise("shfl.sync.bfly.b32 $0, $1, 2, 0x1f, 0xffffffff;", "=f,f", [v], dtype=gl.float32, is_pure=True, pack=1)
    v = gl.where((((col >> 5) & 1) != 0)[None, :], p - v, v + p)
    p = gl.inline_asm_elementwise("shfl.sync.bfly.b32 $0, $1, 4, 0x1f, 0xffffffff;", "=f,f", [v], dtype=gl.float32, is_pure=True, pack=1)
    v = gl.where((((col >> 6) & 1) != 0)[None, :], p - v, v + p)
    p = gl.inline_asm_elementwise("shfl.sync.bfly.b32 $0, $1, 8, 0x1f, 0xffffffff;", "=f,f", [v], dtype=gl.float32, is_pure=True, pack=1)
    v = gl.where((((col >> 7) & 1) != 0)[None, :], p - v, v + p)
    p = gl.inline_asm_elementwise("shfl.sync.bfly.b32 $0, $1, 16, 0x1f, 0xffffffff;", "=f,f", [v], dtype=gl.float32, is_pure=True, pack=1)
    v = gl.where((((col >> 8) & 1) != 0)[None, :], p - v, v + p)
    return v


@triton.jit
def _atom_decode_carry_nofwht_k(
    Beta67, Rad67, Beta5, Rad5,
    R5, R6, R7,
    F5_F8, F6_F8, F7_F8, SC9,
    Mid5, Mid6, Mid7, GTop,
    Residual, Skip,
    Out7, Out6, Out5,
    EmbRaw, SharedOp, AttnScale, MlpScale,
    EmbHi, C5Full,
    N: tl.constexpr,
    K_R5: tl.constexpr = 16,
    K_R6: tl.constexpr = 16,
    K_R7: tl.constexpr = 16,
    BR: tl.constexpr = 8,
    HAS_C5: tl.constexpr = False,
    C5_FULL_INLINE: tl.constexpr = False,
    C5_START: tl.constexpr = 0,
    C5_END: tl.constexpr = 0,
    SKIP_B4_OPS: tl.constexpr = False,
    EMB_BF16: tl.constexpr = False,
    STORE_OUT76: tl.constexpr = True,
    STORE_OUT5_MODE: tl.constexpr = 2,
):
    pid = tl.program_id(0).to(tl.int64)
    row = pid * BR + tl.arange(0, BR).to(tl.int64)
    col = tl.arange(0, 512).to(tl.int64)
    off = row[:, None] * 512 + col[None, :]
    M: tl.constexpr = N * 512

    r0 = tl.load(Residual + 0); r1 = tl.load(Residual + 1); r2 = tl.load(Residual + 2); r3 = tl.load(Residual + 3)
    r4 = tl.load(Residual + 4); r5 = tl.load(Residual + 5); r6 = tl.load(Residual + 6); r7 = tl.load(Residual + 7)
    r34 = r4 * r3; r234 = r34 * r2; r1234 = r234 * r1
    s0 = tl.load(Skip + 0); s1 = tl.load(Skip + 1); s2 = tl.load(Skip + 2); s3 = tl.load(Skip + 3)
    s4 = tl.load(Skip + 4); s5 = tl.load(Skip + 5); s6 = tl.load(Skip + 6); s7 = tl.load(Skip + 7)
    coeff4 = (s0 + r0) * r1234 + s1 * r234 + s2 * r34 + s3 * r4 + s4
    c5_emb_w = s5 + coeff4 * r5

    ATOM_GAIN: tl.constexpr = 1.5
    sf5 = ATOM_GAIN * tl.load(SC9 + 8)
    sf6 = ATOM_GAIN * tl.load(SC9 + 3)
    sf7 = ATOM_GAIN * tl.load(SC9 + 2)

    top = tl.load(GTop + off, eviction_policy="evict_first").to(tl.float32)
    am_top = tl.maximum(tl.max(tl.abs(top), 1), 1.0e-12)
    q_top = tl.minimum(tl.maximum(top * (448.0 * _rcp_t(am_top))[:, None], -448.0), 448.0).to(tl.float8e4nv)
    tl.store(SharedOp + 4 * M + off, q_top, eviction_policy="evict_first")
    tl.store(MlpScale + 7 * N + row, am_top * (1.0 / 448.0))

    rad6 = ATOM_GAIN * tl.load(Rad67 + row * 2 + 0)
    rad7 = ATOM_GAIN * tl.load(Rad67 + row * 2 + 1)
    m7 = tl.load(Mid7 + off, eviction_policy="evict_first").to(tl.float32)
    acc = top - rad7[:, None] * m7

    b7_base = Beta67 + row * (K_R6 + K_R7) + K_R6
    r7_base = R7 + row * K_R7
    r_acc7 = tl.zeros((BR, 512), dtype=tl.float32)
    for k in tl.static_range(0, K_R7, 8):
        for j in tl.static_range(8):
            bt = tl.load(b7_base + k + j)
            idx = tl.load(r7_base + k + j).to(tl.int64)
            r_acc7 += bt[:, None] * tl.load(F7_F8 + idx[:, None] * 512 + col[None, :], eviction_policy="evict_last").to(tl.float16).to(tl.float32)
    acc += sf7 * r_acc7

    out7_bf = acc.to(tl.bfloat16)
    if STORE_OUT76:
        tl.store(Out7 + off, out7_bf, eviction_policy="evict_first")
    out7_f = out7_bf.to(tl.float32)
    am7 = tl.maximum(tl.max(tl.abs(out7_f), 1), 1.0e-12)
    sc7 = am7 * (1.0 / 448.0)
    q7 = tl.minimum(tl.maximum(out7_f * (448.0 * _rcp_t(am7))[:, None], -448.0), 448.0).to(tl.float8e4nv)
    tl.store(SharedOp + 3 * M + off, q7, eviction_policy="evict_first")
    tl.store(AttnScale + 7 * N + row, sc7)
    tl.store(MlpScale + 6 * N + row, sc7)
    embedding = s7 * out7_f

    m6 = tl.load(Mid6 + off, eviction_policy="evict_first").to(tl.float32)
    acc = acc * r7 - rad6[:, None] * m6
    b6_base = Beta67 + row * (K_R6 + K_R7)
    r6_base = R6 + row * K_R6
    r_acc6 = tl.zeros((BR, 512), dtype=tl.float32)
    for k in tl.static_range(0, K_R6, 8):
        for j in tl.static_range(8):
            bt = tl.load(b6_base + k + j)
            idx = tl.load(r6_base + k + j).to(tl.int64)
            r_acc6 += bt[:, None] * tl.load(F6_F8 + idx[:, None] * 512 + col[None, :], eviction_policy="evict_last").to(tl.float16).to(tl.float32)
    acc += sf6 * r_acc6

    out6_bf = acc.to(tl.bfloat16)
    if STORE_OUT76:
        tl.store(Out6 + off, out6_bf, eviction_policy="evict_first")
    out6_f = out6_bf.to(tl.float32)
    am6 = tl.maximum(tl.max(tl.abs(out6_f), 1), 1.0e-12)
    sc6 = am6 * (1.0 / 448.0)
    q6 = tl.minimum(tl.maximum(out6_f * (448.0 * _rcp_t(am6))[:, None], -448.0), 448.0).to(tl.float8e4nv)
    tl.store(SharedOp + 2 * M + off, q6, eviction_policy="evict_first")
    tl.store(AttnScale + 6 * N + row, sc6)
    tl.store(MlpScale + 5 * N + row, sc6)
    embedding += s6 * out6_f

    if K_R5 > 0:
        rad5 = ATOM_GAIN * tl.load(Rad5 + row)
        m5 = tl.load(Mid5 + off, eviction_policy="evict_first").to(tl.float32)
        acc = acc * r6 - rad5[:, None] * m5
        b5_base = Beta5 + row * K_R5
        r5_base = R5 + row * K_R5
        r_acc5 = tl.zeros((BR, 512), dtype=tl.float32)
        for k in tl.static_range(0, K_R5, 8):
            for j in tl.static_range(8):
                bt = tl.load(b5_base + k + j)
                idx = tl.load(r5_base + k + j).to(tl.int64)
                r_acc5 += bt[:, None] * tl.load(F5_F8 + idx[:, None] * 512 + col[None, :], eviction_policy="evict_last").to(tl.float16).to(tl.float32)
        acc += sf5 * r_acc5
    else:
        acc = acc * r6

    out5_bf = acc.to(tl.bfloat16)
    if STORE_OUT5_MODE == 2:
        tl.store(Out5 + off, out5_bf, eviction_policy="evict_first")
    out5_f = out5_bf.to(tl.float32)
    am5 = tl.maximum(tl.max(tl.abs(out5_f), 1), 1.0e-12)
    sc5 = am5 * (1.0 / 448.0)
    q5 = tl.minimum(tl.maximum(out5_f * (448.0 * _rcp_t(am5))[:, None], -448.0), 448.0).to(tl.float8e4nv)
    tl.store(SharedOp + 1 * M + off, q5, eviction_policy="evict_first")
    tl.store(AttnScale + 5 * N + row, sc5)

    if C5_FULL_INLINE:
        c5_f = tl.load(C5Full + off, eviction_policy="evict_first").to(tl.float32)
        b5 = out5_f + c5_f
        amb5 = tl.maximum(tl.max(tl.abs(b5), 1), 1.0e-12)
        tl.store(SharedOp + 5 * M + off, tl.minimum(tl.maximum(b5 * (448.0 * _rcp_t(amb5))[:, None], -448.0), 448.0).to(tl.float8e4nv), eviction_policy="evict_first")
        tl.store(MlpScale + 4 * N + row, amb5 * (1.0 / 448.0))
        a4 = r5 * b5
        am4 = tl.maximum(tl.max(tl.abs(a4), 1), 1.0e-12)
        sc4 = am4 * (1.0 / 448.0)
        tl.store(SharedOp + off, tl.minimum(tl.maximum(a4 * (448.0 * _rcp_t(am4))[:, None], -448.0), 448.0).to(tl.float8e4nv), eviction_policy="evict_first")
        tl.store(AttnScale + 0 * N + row, sc4 * r1234)
        tl.store(AttnScale + 1 * N + row, sc4 * r234)
        tl.store(AttnScale + 2 * N + row, sc4 * r34)
        tl.store(AttnScale + 3 * N + row, sc4 * r4)
        tl.store(AttnScale + 4 * N + row, sc4)
        tl.store(MlpScale + 0 * N + row, sc4 * r1234)
        tl.store(MlpScale + 1 * N + row, sc4 * r234)
        tl.store(MlpScale + 2 * N + row, sc4 * r34)
        tl.store(MlpScale + 3 * N + row, sc4 * r4)
        embedding += c5_emb_w * b5
        tl.store(EmbRaw + off, embedding.to(tl.bfloat16) if EMB_BF16 else embedding, eviction_policy="evict_first")
    else:
        embedding += c5_emb_w * out5_f
        row0_i = pid * BR
        defer_c5 = False
        if HAS_C5:
            if C5_END > 0:
                defer_c5 = (row0_i >= C5_START) & (row0_i < C5_END)
            else:
                defer_c5 = True
        if HAS_C5 and defer_c5:
            emb_off = (row - C5_START)[:, None] * 512 + col[None, :]
            if STORE_OUT5_MODE == 1:
                tl.store(Out5 + emb_off, out5_bf, eviction_policy="evict_first")
            tl.store(EmbHi + emb_off, embedding, eviction_policy="evict_first")
        else:
            tl.store(MlpScale + 4 * N + row, sc5)
            if not SKIP_B4_OPS:
                if HAS_C5:
                    tl.store(SharedOp + 5 * M + off, q5, eviction_policy="evict_first")
                a4 = out5_f * r5
                am4 = tl.maximum(tl.max(tl.abs(a4), 1), 1.0e-12)
                sc4 = am4 * (1.0 / 448.0)
                q4 = tl.minimum(tl.maximum(a4 * (448.0 * _rcp_t(am4))[:, None], -448.0), 448.0).to(tl.float8e4nv)
                tl.store(SharedOp + off, q4, eviction_policy="evict_first")
                tl.store(AttnScale + 0 * N + row, sc4 * r1234)
                tl.store(AttnScale + 1 * N + row, sc4 * r234)
                tl.store(AttnScale + 2 * N + row, sc4 * r34)
                tl.store(AttnScale + 3 * N + row, sc4 * r4)
                tl.store(AttnScale + 4 * N + row, sc4)
                tl.store(MlpScale + 0 * N + row, sc4 * r1234)
                tl.store(MlpScale + 1 * N + row, sc4 * r234)
                tl.store(MlpScale + 2 * N + row, sc4 * r34)
                tl.store(MlpScale + 3 * N + row, sc4 * r4)
            tl.store(EmbRaw + off, embedding.to(tl.bfloat16) if EMB_BF16 else embedding, eviction_policy="evict_first")


@triton.jit
def _carry_c5_tail_nofwht_k(
    Out5, C5, EmbHi, Residual, Skip,
    EmbRaw, SharedOp, AttnScale, MlpScale,
    N: tl.constexpr, C5_START: tl.constexpr = 0,
    BR: tl.constexpr = 8, EMB_BF16: tl.constexpr = False,
    COMPACT_OUT5: tl.constexpr = False,
):
    pid = tl.program_id(0).to(tl.int64)
    loc = pid * BR + tl.arange(0, BR).to(tl.int64)
    row = C5_START + loc
    col = tl.arange(0, 512).to(tl.int64)
    off = row[:, None] * 512 + col[None, :]
    loc_off = loc[:, None] * 512 + col[None, :]
    M: tl.constexpr = N * 512

    r0 = tl.load(Residual + 0); r1 = tl.load(Residual + 1); r2 = tl.load(Residual + 2); r3 = tl.load(Residual + 3)
    r4 = tl.load(Residual + 4); r5 = tl.load(Residual + 5)
    r34 = r4 * r3; r234 = r34 * r2; r1234 = r234 * r1
    s0 = tl.load(Skip + 0); s1 = tl.load(Skip + 1); s2 = tl.load(Skip + 2); s3 = tl.load(Skip + 3)
    s4 = tl.load(Skip + 4); s5 = tl.load(Skip + 5)
    coeff4 = (s0 + r0) * r1234 + s1 * r234 + s2 * r34 + s3 * r4 + s4
    c5_emb_w = s5 + coeff4 * r5

    out5_f = tl.load(Out5 + (loc_off if COMPACT_OUT5 else off), eviction_policy="evict_first").to(tl.float32)
    c5_f = tl.load(C5 + loc_off, eviction_policy="evict_first").to(tl.float32)
    emb_hi = tl.load(EmbHi + loc_off, eviction_policy="evict_first").to(tl.float32)

    b5 = out5_f + c5_f
    amb5 = tl.maximum(tl.max(tl.abs(b5), 1), 1.0e-12)
    tl.store(SharedOp + 5 * M + off, tl.minimum(tl.maximum(b5 * (448.0 * _rcp_t(amb5))[:, None], -448.0), 448.0).to(tl.float8e4nv), eviction_policy="evict_first")
    tl.store(MlpScale + 4 * N + row, amb5 * (1.0 / 448.0))

    a4 = r5 * b5
    am4 = tl.maximum(tl.max(tl.abs(a4), 1), 1.0e-12)
    sc4 = am4 * (1.0 / 448.0)
    tl.store(SharedOp + off, tl.minimum(tl.maximum(a4 * (448.0 * _rcp_t(am4))[:, None], -448.0), 448.0).to(tl.float8e4nv), eviction_policy="evict_first")
    tl.store(AttnScale + 0 * N + row, sc4 * r1234)
    tl.store(AttnScale + 1 * N + row, sc4 * r234)
    tl.store(AttnScale + 2 * N + row, sc4 * r34)
    tl.store(AttnScale + 3 * N + row, sc4 * r4)
    tl.store(AttnScale + 4 * N + row, sc4)
    tl.store(MlpScale + 0 * N + row, sc4 * r1234)
    tl.store(MlpScale + 1 * N + row, sc4 * r234)
    tl.store(MlpScale + 2 * N + row, sc4 * r34)
    tl.store(MlpScale + 3 * N + row, sc4 * r4)

    embedding = emb_hi + c5_emb_w * c5_f
    tl.store(EmbRaw + off, embedding.to(tl.bfloat16) if EMB_BF16 else embedding, eviction_policy="evict_first")


@gluon.jit
def _wte_fwht_probe_pack_gluon_k(Sums, Wte, Wire, Divisor, SIGMA: gl.constexpr, BR: gl.constexpr = 2):
    """Zero-SMEM 1-warp-per-word Gluon Walsh-Hadamard RMSNorm probe + scale into Wire + zero Sums."""
    row_lay: gl.constexpr = gl.BlockedLayout([1, 16], [1, 32], [BR, 1], [1, 0])
    pid = gl.program_id(0).to(gl.int64)
    row = pid * BR + gl.arange(0, BR, gl.SliceLayout(1, row_lay)).to(gl.int64)
    col = gl.arange(0, 512, gl.SliceLayout(0, row_lay))
    off = row[:, None] * 512 + col[None, :].to(gl.int64)
    g = gl.load(Sums + off, eviction_policy="evict_first").to(gl.float32)
    row_max = gl.max(gl.abs(g), 1)
    row_nz = row_max > 0.0
    if gl.max(row_max, 0) > 0.0:
        gl.store(Sums + off, gl.zeros([BR, 512], gl.float32, row_lay), mask=row_nz[:, None], eviction_policy="evict_first")
        x = gl.load(Wte + off, mask=row_nz[:, None], other=0.0, eviction_policy="evict_first").to(gl.float32)
        sq = gl.sum(x * x, 1)[:, None]
        dot = gl.sum(x * g, 1)[:, None]
        xh = _warp_fwht512(x, col, BR, row_lay)
        gh = _warp_fwht512(g, col, BR, row_lay)
        eps: gl.constexpr = 1.1920928955078125e-7
        step = SIGMA * gl.maximum(gl.sqrt(sq * (1.0 / 512.0)), 1.0e-6)
        inv = gl.rsqrt(sq * (1.0 / 512.0) + eps)
        up_inv = gl.rsqrt((sq + 2.0 * step * xh + step * step * 512.0) * (1.0 / 512.0) + eps)
        down_inv = gl.rsqrt((sq - 2.0 * step * xh + step * step * 512.0) * (1.0 / 512.0) + eps)
        up = step * gh * up_inv + dot * (up_inv - inv)
        down = -step * gh * down_inv + dot * (down_inv - inv)
        emb_out = _warp_fwht512((up - down) * _gl_rcp(2.0 * step), col, BR, row_lay) * (1.0 / 512.0)
        inv_div = _gl_rcp(gl.load(Divisor).to(gl.float32))
        gl.store(Wire + off, gl.where(row_nz[:, None], emb_out * inv_div, 0.0).to(gl.bfloat16), eviction_policy="evict_first")
    else:
        gl.store(Wire + off, gl.zeros([BR, 512], gl.bfloat16, row_lay), eviction_policy="evict_first")


def decode_and_carry_hi_nofwht(
    beta67, rad67, beta5, rad5,
    r5_idx, r6_idx, r7_idx,
    f5_f8, f6_f8, fb_f8, sc9,
    mid5, mid6, mid7, g_top,
    lam_r, lam_0,
    k_late=32, br=2, nw=2, has_c5=False, c5_full=None, c5_slice=None,
    skip_b4_ops=False, emb_bf16=False,
    store_out76=True, store_out5_mode=2,
):
    n = g_top.shape[0]
    dev = g_top.device
    k_r5 = int(r5_idx.shape[1]) if r5_idx is not None else 0
    k_r6 = int(r6_idx.shape[1])
    k_r7 = int(r7_idx.shape[1])
    c5_inline = has_c5 and (c5_full is not None)
    if has_c5 and not c5_inline:
        c5_start, c5_end = (0, n) if c5_slice is None else (int(c5_slice[0]), int(c5_slice[1]))
        emb_hi = torch.empty((c5_end - c5_start, 512), device=dev, dtype=torch.float32)
    else:
        c5_start, c5_end = 0, 0
        emb_hi = None
    out7 = torch.empty((n, 512), device=dev, dtype=torch.bfloat16) if store_out76 else None
    out6 = torch.empty((n, 512), device=dev, dtype=torch.bfloat16) if store_out76 else None
    if store_out5_mode == 2:
        out5 = torch.empty((n, 512), device=dev, dtype=torch.bfloat16)
    elif store_out5_mode == 1:
        assert has_c5 and not c5_inline and c5_end > c5_start
        out5 = torch.empty((c5_end - c5_start, 512), device=dev, dtype=torch.bfloat16)
    else:
        out5 = None
    emb_raw = torch.empty((n, 512), device=dev, dtype=torch.bfloat16 if emb_bf16 else torch.float32)
    n_op = 6 if has_c5 else 5
    shared_op = torch.empty((n_op, n, 512), device=dev, dtype=torch.float8_e4m3fn)
    attn_sc = torch.empty((8, n), device=dev, dtype=torch.float32)
    mlp_sc = torch.empty((8, n), device=dev, dtype=torch.float32)
    c5_arg = c5_full if c5_inline else g_top
    if n >= 8192 and n % 8 == 0 and c5_start % 8 == 0 and c5_end % 8 == 0:
        eff_br, eff_nw = 8, 8
    elif n % 4 == 0 and c5_start % 4 == 0 and c5_end % 4 == 0:
        eff_br, eff_nw = 4, 4
    else:
        eff_br, eff_nw = br, nw
    _atom_decode_carry_nofwht_k[(n // eff_br,)](
        beta67, rad67,
        beta5 if beta5 is not None else beta67,
        rad5 if rad5 is not None else rad67,
        r5_idx if r5_idx is not None else r6_idx,
        r6_idx, r7_idx,
        f5_f8, f6_f8, fb_f8, sc9,
        mid5, mid6, mid7, g_top,
        lam_r, lam_0,
        out7 if out7 is not None else g_top,
        out6 if out6 is not None else g_top,
        out5 if out5 is not None else g_top,
        emb_raw, shared_op, attn_sc, mlp_sc,
        emb_hi if emb_hi is not None else emb_raw,
        c5_arg,
        N=n, K_R5=k_r5, K_R6=k_r6, K_R7=k_r7, BR=eff_br,
        HAS_C5=has_c5, C5_FULL_INLINE=c5_inline,
        C5_START=c5_start, C5_END=c5_end,
        SKIP_B4_OPS=skip_b4_ops, EMB_BF16=emb_bf16,
        STORE_OUT76=store_out76, STORE_OUT5_MODE=store_out5_mode,
        num_warps=eff_nw, enable_fp_fusion=True,
    )
    return out7, out6, out5, emb_raw, shared_op, attn_sc, mlp_sc, emb_hi


def finish_carry_c5_tail_nofwht(
    out5, c5, emb_hi, lam_r, lam_0,
    emb_raw, shared_op, attn_sc, mlp_sc,
    c5_slice=None, br=2, nw=2, emb_bf16=False, compact_out5=False,
):
    n = emb_raw.shape[0]
    c5_start = 0 if c5_slice is None else int(c5_slice[0])
    n_c5 = c5.shape[0]
    eff_br, eff_nw = (8, 8) if (n_c5 % 8 == 0) else ((4, 4) if (n_c5 % 4 == 0) else (br, nw))
    _carry_c5_tail_nofwht_k[(n_c5 // eff_br,)](
        out5, c5, emb_hi, lam_r, lam_0,
        emb_raw, shared_op, attn_sc, mlp_sc,
        N=n, C5_START=c5_start, BR=eff_br, EMB_BF16=emb_bf16,
        COMPACT_OUT5=compact_out5,
        num_warps=eff_nw, enable_fp_fusion=True,
    )


def wte_fwht_probe_pack(sums_wte, wte_weight, wire_wte, divisor, sigma):
    eff_br = 2
    _wte_fwht_probe_pack_gluon_k[(4096 // eff_br,)](
        sums_wte, wte_weight, wire_wte, divisor,
        SIGMA=sigma, BR=eff_br, num_warps=eff_br, enable_fp_fusion=True,
    )
