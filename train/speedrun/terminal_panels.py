"""Measure Root 6 coordinate moves through the routed MLPs and readout using mean diagonal readout curvature."""
import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import (
    async_copy as cp, fence_async_shared, warpgroup_mma, warpgroup_mma_wait)
from visit_chain import _bf16


@gluon.jit
def _cap(z):
    """15 * tanh(z / 15) via single-cycle Hopper SFU PTX tanh.approx.f32 (also imported by root5_replay & id_mlp_replay)."""
    return 15.0 * gl.inline_asm_elementwise(
        "tanh.approx.f32 $0, $1;", "=f,f", [z * (1.0 / 15.0)], dtype=gl.float32, is_pure=True, pack=1)


@gluon.jit
def _rcp_approx(x):
    return gl.inline_asm_elementwise(
        "rcp.approx.ftz.f32 $0, $1;", "=f,f", [x], dtype=gl.float32, is_pure=True, pack=1)


@gluon.jit
def _e4m3x2_to_f16x2(bits_bf16):
    u16 = bits_bf16.to(gl.uint16, bitcast=True)
    return gl.inline_asm_elementwise(
        "cvt.rn.f16x2.e4m3x2 $0, $1;", "=r,h", [u16], dtype=gl.uint32, is_pure=True, pack=1)


@gluon.jit
def _f16x2_lo(h2):
    return gl.inline_asm_elementwise(
        "{ .reg .b16 h0, h1; mov.b32 {h0, h1}, $1; cvt.f32.f16 $0, h0; }",
        "=f,r", [h2], dtype=gl.float32, is_pure=True, pack=1)


@gluon.jit
def _f16x2_hi(h2):
    return gl.inline_asm_elementwise(
        "{ .reg .b16 h0, h1; mov.b32 {h0, h1}, $1; cvt.f32.f16 $0, h1; }",
        "=f,r", [h2], dtype=gl.float32, is_pure=True, pack=1)


@gluon.jit
def _split2(x, N: gl.constexpr):
    return gl.split(gl.permute(gl.reshape(x, [64, 2, N // 2]), (0, 2, 1)))


@gluon.jit
def _fma_dot_local(a, b):
    """Chained 8-way thread-local [64, 64] -> [64, 8] FMA dot accumulator (zero shuffles)."""
    a0, a1 = _split2(a, 64)
    b0, b1 = _split2(b, 64)
    a00, a01 = _split2(a0, 32)
    a10, a11 = _split2(a1, 32)
    b00, b01 = _split2(b0, 32)
    b10, b11 = _split2(b1, 32)
    c0, c1 = _split2(a00, 16)
    c2, c3 = _split2(a01, 16)
    c4, c5 = _split2(a10, 16)
    c6, c7 = _split2(a11, 16)
    d0, d1 = _split2(b00, 16)
    d2, d3 = _split2(b01, 16)
    d4, d5 = _split2(b10, 16)
    d6, d7 = _split2(b11, 16)
    acc = c0 * d0
    acc = acc + c1 * d1
    acc = acc + c2 * d2
    acc = acc + c3 * d3
    acc = acc + c4 * d4
    acc = acc + c5 * d5
    acc = acc + c6 * d6
    acc = acc + c7 * d7
    return acc


@gluon.jit
def _fma_dot_local_acc(a, b, acc):
    """Accumulate thread-local [64, 64] dot a*b into existing [64, 8] accumulator via fused FMAs."""
    a0, a1 = _split2(a, 64)
    b0, b1 = _split2(b, 64)
    a00, a01 = _split2(a0, 32)
    a10, a11 = _split2(a1, 32)
    b00, b01 = _split2(b0, 32)
    b10, b11 = _split2(b1, 32)
    c0, c1 = _split2(a00, 16)
    c2, c3 = _split2(a01, 16)
    c4, c5 = _split2(a10, 16)
    c6, c7 = _split2(a11, 16)
    d0, d1 = _split2(b00, 16)
    d2, d3 = _split2(b01, 16)
    d4, d5 = _split2(b10, 16)
    d6, d7 = _split2(b11, 16)
    acc = acc + c0 * d0
    acc = acc + c1 * d1
    acc = acc + c2 * d2
    acc = acc + c3 * d3
    acc = acc + c4 * d4
    acc = acc + c5 * d5
    acc = acc + c6 * d6
    acc = acc + c7 * d7
    return acc


@gluon.jit
def _store_lin_u(buf, product, return_u: gl.constexpr):
    """Store the four readout products as bf16 high and low parts and optionally sum the interleaved xb columns."""
    ll: gl.constexpr = gl.BlockedLayout([1, 2], [4, 8], [4, 1], [1, 0])
    lin4, xb4 = gl.split(gl.reshape(gl.convert_layout(product, ll), [64, 4, 2]))
    hi = lin4.to(gl.bfloat16)
    lo = (lin4 - hi.to(gl.float32)).to(gl.bfloat16)
    parts = gl.permute(gl.reshape(gl.join(hi, lo), [64, 8]), (1, 0))
    buf.store(parts)
    if return_u:
        return gl.sum(xb4, 1)


@gluon.jit
def _store_lin_and_u_bf16(buf16, pa):
    """Store four readout products in rows 0..7 and u = WA @ m7 (bf16 hi+lo) in rows 8..9 (rows 10..15 zero)."""
    u = _store_lin_u(buf16.slice(0, 8), pa, True)
    ul: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [4, 1], [1, 0])
    ur = gl.arange(0, 8, gl.SliceLayout(1, ul))
    u_row = gl.convert_layout(u, gl.SliceLayout(0, ul))
    u_hi = u_row.to(gl.bfloat16)
    u_lo = (u_row - u_hi.to(gl.float32)).to(gl.bfloat16)
    z8 = gl.zeros([8, 64], gl.bfloat16, ul)
    u_pad = gl.where(ur[:, None] == 0, u_hi[None, :], gl.where(ur[:, None] == 1, u_lo[None, :], z8))
    buf16.slice(8, 8).store(u_pad)


@gluon.jit
def _extract_s04_fast(accr, row_layout: gl.constexpr):
    """Extract 4 adjacent pair sums (0+1, 2+3, 4+5, 6+7) from [64, 8] accr using thread-local split+add."""
    hi, lo = gl.split(gl.reshape(accr, [64, 4, 2]))
    p4 = hi + lo
    c4 = gl.arange(0, 4, gl.SliceLayout(0, p4.type.layout))
    s0 = gl.convert_layout(gl.sum(gl.where((c4 == 0)[None, :], p4, 0.0), 1), row_layout)
    s2 = gl.convert_layout(gl.sum(gl.where((c4 == 1)[None, :], p4, 0.0), 1), row_layout)
    s3 = gl.convert_layout(gl.sum(gl.where((c4 == 2)[None, :], p4, 0.0), 1), row_layout)
    s4 = gl.convert_layout(gl.sum(gl.where((c4 == 3)[None, :], p4, 0.0), 1), row_layout)
    return s0, s2, s3, s4


@gluon.jit
def _compose_joint_fp8_2slab(WA_F8, WB_F8, FB_F8, SC8, RA, RB, V8M, V8B0, V8B1, token,
                             PROJ_U16, HF_U16, maps_all, lbuf0_16, lbuf1_8, vec_stage, sm67, sm67_u16, route7, dir7,
                             PREFETCH2: gl.constexpr = True, STORE_BB_SM4: gl.constexpr = False):
    """Pipelined 2-slab BK=256 per-tensor FP8 joint Gram & readout builder with PTX E4M3x2 hi+lo V
    and 2-probe-ahead E4M3x2 u16 sm67 prefetch into sm67_u16."""
    cp_f8: gl.constexpr = gl.BlockedLayout([1, 16], [4, 8], [4, 1], [1, 0])
    store_l: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [4, 1], [1, 0])
    v_l: gl.constexpr = gl.BlockedLayout([1, 8], [1, 32], [4, 1], [1, 0])
    ll: gl.constexpr = gl.BlockedLayout([1, 2], [4, 8], [4, 1], [1, 0])

    r = gl.arange(0, 64, gl.SliceLayout(1, cp_f8))
    cols = gl.arange(0, 256, gl.SliceLayout(0, cp_f8))
    mma128_f8: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 128, 32])
    mma64_f8: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 64, 32])
    small16_f8: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 16, 32])
    mma128: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 128, 16])
    mma64: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 64, 16])
    small16: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 16, 16])

    fw_stage = sm67._reinterpret(gl.float8e4nv, [2, 128, 256],
                                 gl.NVMMASharedLayout.get_default_for([128, 256], gl.float8e4nv))
    wb_stage = maps_all._reinterpret(gl.float8e4nv, [2, 64, 256],
                                     gl.NVMMASharedLayout.get_default_for([64, 256], gl.float8e4nv))

    a = gl.load(RA + token * 64 + r).to(gl.int32)
    b = gl.load(RB + token * 64 + r).to(gl.int32)
    off0 = cols[None, :]
    cp.async_copy_global_to_shared(wb_stage.index(0), WB_F8 + b[:, None] * 512 + off0)
    cp.async_copy_global_to_shared(fw_stage.index(0).slice(0, 64), WA_F8 + a[:, None] * 512 + off0)
    cp.async_copy_global_to_shared(fw_stage.index(0).slice(64, 64), FB_F8 + b[:, None] * 512 + off0)
    cp.commit_group()

    vr = gl.arange(0, 8, gl.SliceLayout(1, v_l))
    vc = gl.arange(0, 256, gl.SliceLayout(0, v_l))
    pair = token * 1024 + ((vr >> 1) & 1) * 512
    vp = gl.where(vr == 1, V8M + token * 1024 + 512,
                  gl.where(vr < 4, V8B0 + pair, V8B1 + pair))
    active_v = (vr == 0) | (vr == 1) | (vr == 2) | (vr == 4) | (vr == 6)
    vmask = active_v[:, None]
    v0 = gl.load(vp[:, None] + vc[None, :], mask=vmask, other=0.0).to(gl.float32)
    v1 = gl.load(vp[:, None] + (256 + vc)[None, :], mask=vmask, other=0.0).to(gl.float32)
    am_hi = gl.maximum(gl.maximum(gl.max(gl.abs(v0), 1), gl.max(gl.abs(v1), 1)), 1.0e-12)
    sc_hi = am_hi * (1.0 / 448.0)
    inv_hi = 448.0 * _rcp_approx(am_hi)
    pk = gl.inline_asm_elementwise(
        "cvt.rn.satfinite.e4m3x2.f32 $0, $2, $1;", "=h,f,f",
        [v0 * inv_hi[:, None], v1 * inv_hi[:, None]],
        dtype=gl.uint16, is_pure=True, pack=1)
    h2 = gl.inline_asm_elementwise(
        "cvt.rn.f16x2.e4m3x2 $0, $1;", "=r,h", [pk], dtype=gl.uint32, is_pure=True, pack=1)
    vq0 = _f16x2_lo(h2)
    vq1 = _f16x2_hi(h2)
    res0 = v0 - vq0 * sc_hi[:, None]
    res1 = v1 - vq1 * sc_hi[:, None]
    am_lo = gl.maximum(gl.maximum(gl.max(gl.abs(res0), 1), gl.max(gl.abs(res1), 1)), 1.0e-12)
    sc_lo = am_lo * (1.0 / 448.0)
    inv_lo = 448.0 * _rcp_approx(am_lo)
    ql0 = gl.minimum(gl.maximum(res0 * inv_lo[:, None], -448.0), 448.0).to(gl.float8e4nv)
    ql1 = gl.minimum(gl.maximum(res1 * inv_lo[:, None], -448.0), 448.0).to(gl.float8e4nv)
    vec_stage.index(0).slice(0, 8).store(vq0.to(gl.float8e4nv))
    vec_stage.index(0).slice(8, 8).store(ql0)
    vec_stage.index(1).slice(0, 8).store(vq1.to(gl.float8e4nv))
    vec_stage.index(1).slice(8, 8).store(ql1)
    sc_hi = gl.where(active_v, sc_hi, 0.0)
    sc_lo = gl.where(active_v, sc_lo, 0.0)

    off1 = (256 + cols)[None, :]
    cp.async_copy_global_to_shared(wb_stage.index(1), WB_F8 + b[:, None] * 512 + off1)
    cp.async_copy_global_to_shared(fw_stage.index(1).slice(0, 64), WA_F8 + a[:, None] * 512 + off1)
    cp.async_copy_global_to_shared(fw_stage.index(1).slice(64, 64), FB_F8 + b[:, None] * 512 + off1)
    cp.commit_group()
    cp.wait_group(1)
    fence_async_shared()
    gl.thread_barrier()

    fw_0 = fw_stage.index(0)
    wb_0 = wb_stage.index(0)
    vs_0 = vec_stage.index(0)
    first_q = warpgroup_mma(fw_0.slice(0, 64), fw_0.permute((1, 0)),
                            gl.zeros([64, 128], gl.float32, mma128_f8), use_acc=False, is_async=True)
    bb_q = warpgroup_mma(wb_0, wb_0.permute((1, 0)),
                         gl.zeros([64, 64], gl.float32, mma64_f8), use_acc=False, is_async=True)
    ba_q = warpgroup_mma(wb_0, fw_0.slice(0, 64).permute((1, 0)),
                         gl.zeros([64, 64], gl.float32, mma64_f8), use_acc=False, is_async=True)
    pa_q = warpgroup_mma(fw_0.slice(0, 64), vs_0.permute((1, 0)),
                         gl.zeros([64, 16], gl.float32, small16_f8), use_acc=False, is_async=True)
    pb_q = warpgroup_mma(wb_0, vs_0.permute((1, 0)),
                         gl.zeros([64, 16], gl.float32, small16_f8), use_acc=False, is_async=True)

    cp.wait_group(0)
    fence_async_shared()
    gl.thread_barrier()

    fw_1 = fw_stage.index(1)
    wb_1 = wb_stage.index(1)
    vs_1 = vec_stage.index(1)
    first_q = warpgroup_mma(fw_1.slice(0, 64), fw_1.permute((1, 0)), first_q, is_async=True)
    bb_q = warpgroup_mma(wb_1, wb_1.permute((1, 0)), bb_q, is_async=True)
    ba_q = warpgroup_mma(wb_1, fw_1.slice(0, 64).permute((1, 0)), ba_q, is_async=True)
    pa_q = warpgroup_mma(fw_1.slice(0, 64), vs_1.permute((1, 0)), pa_q, is_async=True)
    pb_q = warpgroup_mma(wb_1, vs_1.permute((1, 0)), pb_q, is_async=True)
    first_q, bb_q, ba_q, pa_q, pb_q = warpgroup_mma_wait(0, deps=[first_q, bb_q, ba_q, pa_q, pb_q])
    gl.thread_barrier()

    src6 = gl.load(RA + token * 64 + route7).to(gl.int32)
    src7 = gl.load(RB + token * 64 + route7).to(gl.int32)
    if PREFETCH2:
        cp.async_copy_global_to_shared(sm67_u16.index(0), PROJ_U16 + (src6[:, None] * 512 + dir7[None, :]))
        cp.async_copy_global_to_shared(sm67_u16.index(1), HF_U16 + (src7[:, None] * 512 + dir7[None, :]))
        cp.async_copy_global_to_shared(sm67_u16.index(2), PROJ_U16 + (src6[:, None] * 512 + (64 + dir7)[None, :]))
        cp.async_copy_global_to_shared(sm67_u16.index(3), HF_U16 + (src7[:, None] * 512 + (64 + dir7)[None, :]))
        cp.commit_group()
    else:
        cp.async_copy_global_to_shared(sm67_u16.index(0), PROJ_U16 + (src6[:, None] * 512 + dir7[None, :]))
        cp.async_copy_global_to_shared(sm67_u16.index(2), HF_U16 + (src7[:, None] * 512 + dir7[None, :]))
        cp.commit_group()

    sc_wa = gl.load(SC8 + 6)
    sc_wb = gl.load(SC8 + 7)
    sc_fb = gl.load(SC8 + 2)
    c128 = gl.arange(0, 128, gl.SliceLayout(0, mma128_f8))
    first = gl.convert_layout(first_q * gl.where(c128 < 64, sc_wa * sc_wa, sc_wa * sc_fb)[None, :], mma128)
    bb = gl.convert_layout(bb_q * (sc_wb * sc_wb), mma64)
    ba = gl.convert_layout(ba_q * (sc_wb * sc_wa), mma64)

    pa_hi, pa_lo = _split2(gl.convert_layout(pa_q, small16), 16)
    pb_hi, pb_lo = _split2(gl.convert_layout(pb_q, small16), 16)
    sc_hi_c = gl.convert_layout(sc_hi, gl.SliceLayout(0, ll))
    sc_lo_c = gl.convert_layout(sc_lo, gl.SliceLayout(0, ll))
    pa = (gl.convert_layout(pa_hi, ll) * sc_hi_c[None, :] + gl.convert_layout(pa_lo, ll) * sc_lo_c[None, :]) * sc_wa
    pb = (gl.convert_layout(pb_hi, ll) * sc_hi_c[None, :] + gl.convert_layout(pb_lo, ll) * sc_lo_c[None, :]) * sc_wb

    _store_lin_and_u_bf16(lbuf0_16, pa)
    _store_lin_u(lbuf1_8, pb, False)
    maps_all.index(0).store(_bf16(first))
    bb_bf = _bf16(bb)
    if STORE_BB_SM4:
        sm67_u16.index(4).store(bb_bf)
    bb_b = gl.convert_layout(bb_bf, store_l)
    ba_b = gl.convert_layout(_bf16(ba), store_l)
    maps_all.index(1).store(gl.reshape(gl.permute(gl.join(bb_b, ba_b), (0, 2, 1)), [64, 128]))
    fence_async_shared()
    gl.thread_barrier()
    return src6, src7


@triton.jit
def _energy_plan_compact(Top, Clean6, Clean7, Routes6, Routes7, Gains6, Gains7, Sq6, Sq7, Draw, Scale, Lam6,
                             Out, V8A, Out6Sq, ActiveIdx, ActiveInv,
                             N_GROUPS: tl.constexpr, N_HI: tl.constexpr, USE_GAINS: tl.constexpr):
    """Single-kernel 13.00-wave (3,432-CTA) sign-balanced energy plan."""
    stratum = tl.program_id(0)
    group, sign = stratum // 2, stratum & 1
    rot_slot: tl.constexpr = 2 * N_GROUPS if N_GROUPS > 256 else 256
    rot = tl.load(Draw + rot_slot).to(tl.int32) & (N_GROUPS - 1)
    g_tok = group ^ rot
    lane = tl.arange(0, 8)
    token = g_tok * 16 + 2 * lane + ((lane ^ (lane >> 1) ^ sign) & 1)
    axis = tl.arange(0, 512)
    route = tl.arange(0, 64)
    top = tl.load(Top + token[:, None] * 512 + axis[None, :]).to(tl.float32)
    h6 = tl.maximum(tl.load(Clean6 + token[:, None] * 64 + route[None, :]), 0.)
    h7 = tl.maximum(tl.load(Clean7 + token[:, None] * 64 + route[None, :]), 0.)
    if USE_GAINS:
        r6 = tl.load(Routes6 + token[:, None] * 64 + route[None, :]).to(tl.int32)
        r7 = tl.load(Routes7 + token[:, None] * 64 + route[None, :]).to(tl.int32)
        h6 = h6 * tl.load(Gains6 + r6)
        h7 = h7 * tl.load(Gains7 + r7)
    power = tl.sum(h6 * h6, 1) / (tl.load(Sq6 + token) + 0.00006103515625)
    power += tl.sum(h7 * h7, 1) / (tl.load(Sq7 + token) + 0.00006103515625)
    score = tl.maximum(tl.sqrt(tl.sum(top * top, 1) * power), 1.e-12)
    is_q14 = group < N_HI
    denser = (tl.load(Draw + g_tok * 2).to(tl.int32) >> 20) & 1
    count = 6 + (is_q14 | (sign == denser)).to(tl.int32)
    remaining = 2 * count - 8
    scale = tl.max((remaining - (7 - lane)) / tl.cumsum(tl.sort(score), 0), 0)
    tickets = ((0.5 + 0.5 * tl.minimum(1., scale * score)) * 4096.).to(tl.int32)
    tickets += tl.where(lane == tl.argmin(tickets, 0), count * 4096 - tl.sum(tickets, 0), 0)
    start = tl.cumsum(tickets, 0) - tickets
    offset = (tl.load(Draw + g_tok * 2 + sign).to(tl.int32) >> 8) & 4095
    selected = ((offset - start) & 4095) < tickets
    ordinal = tl.cumsum(selected.to(tl.int32), 0) - 1
    first_count = 6 + (is_q14 | (0 == denser)).to(tl.int32)
    base_grp = tl.where(is_q14, group * 14, N_HI * 14 + (group - N_HI) * 13)
    base_slot = base_grp + tl.where(sign == 0, 0, first_count)
    tl.store(ActiveIdx + base_slot + ordinal, token.to(tl.int32), mask=selected)
    tl.store(ActiveInv + base_slot + ordinal, 4096. / tickets, mask=selected)
    unselected = ~selected
    base = top * tl.load(Scale)
    tl.store(Out + token[:, None] * 512 + axis[None, :], base.to(tl.bfloat16), mask=unselected[:, None])
    tl.store(V8A + token[:, None] * 1024 + 512 + axis[None, :], (base * tl.load(Lam6)).to(tl.bfloat16), mask=unselected[:, None])
    tl.store(Out6Sq + token, tl.sum(base * base, 1), mask=unselected)


@gluon.jit
def _kernel_fp8(WA_F8, WB_F8, FB_F8, SC8, RA, CA, SCALE, RB, CB, MEAN_DIAG, OUT, V8A, Out6Sq, LAM6, S,
                PROJ_U16, SQ6, HF_U16, SQ7, V8M, V8B0, V8B1, META, Axis, Top, ActiveIdx, ActiveInv):
    """Estimate Root 6 using 2-slab BK=256 FP8 compose + E4M3x2 u16 sm67 + L2-hot BF16 V8 reads + PTX tanh/rcp."""
    BM: gl.constexpr = 64
    BK: gl.constexpr = 128
    GROUP_PROBES: gl.constexpr = 8
    R: gl.constexpr = 64
    SQRT512: gl.constexpr = 22.627416997969522
    item = gl.program_id(0)
    token = gl.load(ActiveIdx + item).to(gl.int32)
    inverse = gl.load(ActiveInv + item)
    map_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for([64, 128], gl.bfloat16)
    v16_l: gl.constexpr = gl.NVMMASharedLayout.get_default_for([16, 64], gl.bfloat16)
    v8_l: gl.constexpr = gl.NVMMASharedLayout.get_default_for([8, 64], gl.bfloat16)
    mma1: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, R, 16])
    mma2: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, BK, 16])
    mmax16: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 16, 16])
    mmax8: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 8, 16])
    copy_u16: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [4, 1], [1, 0])
    route7 = gl.arange(0, R, gl.SliceLayout(1, copy_u16))
    dir7 = gl.arange(0, BM, gl.SliceLayout(0, copy_u16))
    scale = gl.load(SCALE)
    lbuf0_16 = gl.allocate_shared_memory(gl.bfloat16, [16, 64], v16_l)
    lbuf1_8 = gl.allocate_shared_memory(gl.bfloat16, [8, 64], v8_l)
    maps_all = gl.allocate_shared_memory(gl.bfloat16, [2, 64, 128], map_layout)
    vec_stage = gl.allocate_shared_memory(gl.float8e4nv, [2, 16, 256],
                                          gl.NVMMASharedLayout.get_default_for([16, 256], gl.float8e4nv))
    sm67 = gl.allocate_shared_memory(gl.int32, [4, R, BM], gl.SwizzledSharedLayout(4, 1, 8, [1, 0]))
    sm67_u16 = sm67._reinterpret(gl.bfloat16, [8, R, BM], gl.NVMMASharedLayout.get_default_for([R, BM], gl.bfloat16))
    src6, src7 = _compose_joint_fp8_2slab(
        WA_F8, WB_F8, FB_F8, SC8, RA, RB, V8M, V8B0, V8B1, token,
        PROJ_U16, HF_U16, maps_all, lbuf0_16, lbuf1_8, vec_stage, sm67, sm67_u16, route7, dir7)
    maps_s = maps_all.index(0)
    norm_maps_s = maps_all.index(1)

    step = gl.load(S + token)
    mean_diag = gl.load(MEAN_DIAG + token)
    eps: gl.constexpr = 1.1920928955078125e-7
    sq6 = gl.load(SQ6 + token)
    inv0 = gl.rsqrt(sq6 * (1. / 512.) + eps)
    sqb = gl.load(SQ7 + token)
    lam6 = gl.load(LAM6)
    coeff = META + token * 6
    m_sq = gl.load(coeff)
    m_inv0 = gl.rsqrt(m_sq * (1. / 512.) + eps)
    m_base_y = gl.load(coeff + 1)
    m_b1 = gl.load(coeff + 2)
    m_b2 = gl.load(coeff + 3)
    m_valid = gl.load(coeff + 4)
    m_clean_y = gl.load(coeff + 5)
    m_cap_clean = _cap(m_clean_y)
    inv_msq = _rcp_approx(gl.maximum(m_sq, 1.e-10))
    kpar = m_b2 * inv_msq
    resvar = (512. * mean_diag - kpar) * (1.0 / 511.0)
    amp = step * scale
    inv_step_512 = m_valid * _rcp_approx(step * 512.0)
    row_layout: gl.constexpr = gl.SliceLayout(1, mma2)
    row1_l: gl.constexpr = gl.SliceLayout(1, mma1)
    mr = gl.arange(0, BM, row1_l)
    mc = gl.arange(0, R, gl.SliceLayout(0, mma1))
    mr2 = gl.arange(0, BM, row_layout)
    rcp_inv0 = _rcp_approx(inv0)
    inv0_b = gl.rsqrt(sqb * (1. / 512.) + eps)
    rcp_inv0_b = _rcp_approx(inv0_b)
    step2_512 = step * step * 512.
    scale2 = scale * scale
    two_step = 2. * step
    sr6 = step * (gl.load(SC8 + 3) * SQRT512)
    j_sc = two_step * (gl.load(SC8 + 6) * SQRT512)
    sr7 = step * (gl.load(SC8 + 2) * SQRT512)
    b7_sc = 2. * amp * (gl.load(SC8 + 7) * SQRT512)
    out6_sq_vec = gl.zeros([BM], gl.float32, row_layout)
    for probe in range(GROUP_PROBES):
        bank = (probe >> 1) & 1
        sub = probe & 1
        base_slot = bank * 4 + sub * 2
        move = probe * BM
        row0 = token * 512 + move
        v_off = token * 1024 + move
        axis = gl.load(Axis + move + mr)
        xh6 = gl.load(V8M + v_off + mr).to(gl.float32) * axis
        inv = gl.rsqrt((sq6 + two_step * xh6 + step2_512) * (1. / 512.) + eps)
        h = gl.load(CA + token * R + mc)
        down = gl.maximum(h, 0.)
        down2 = down * down
        if sub == 0:
            cp.wait_group(0)
            gl.thread_barrier()
            if probe + 2 < GROUP_PROBES:
                nbase = (bank ^ 1) * 4
                off_a = (move + 2 * BM + dir7)[None, :]
                off_b = (move + 3 * BM + dir7)[None, :]
                cp.async_copy_global_to_shared(sm67_u16.index(nbase + 0), PROJ_U16 + (src6[:, None] * 512 + off_a))
                cp.async_copy_global_to_shared(sm67_u16.index(nbase + 1), HF_U16 + (src7[:, None] * 512 + off_a))
                cp.async_copy_global_to_shared(sm67_u16.index(nbase + 2), PROJ_U16 + (src6[:, None] * 512 + off_b))
                cp.async_copy_global_to_shared(sm67_u16.index(nbase + 3), HF_U16 + (src7[:, None] * 512 + off_b))
                cp.commit_group()
        h2_6 = _e4m3x2_to_f16x2(sm67_u16.index(base_slot).permute((1, 0)).load(mma1))
        up = gl.maximum((inv * sr6)[:, None] * _f16x2_lo(h2_6) + (inv * rcp_inv0)[:, None] * h[None, :], 0.)
        cv = up * up - down2[None, :]
        response = _bf16(cv)
        c2 = gl.convert_layout(response, gl.DotOperandLayout(operand_index=0, parent=mma2, k_width=2))
        la = gl.convert_layout(c2, gl.DotOperandLayout(operand_index=0, parent=mmax16, k_width=2))
        p1 = warpgroup_mma(c2, maps_s, gl.zeros([64, 128], gl.float32, mma2), use_acc=False, is_async=True)
        a4_16 = warpgroup_mma(la, lbuf0_16.permute((1, 0)), gl.zeros([BM, 16], gl.float32, mmax16), use_acc=False, is_async=True)
        xh = gl.load(V8M + v_off + 512 + mr).to(gl.float32) * axis
        j_loc = j_sc * _fma_dot_local(cv, _f16x2_hi(h2_6))
        hb = gl.load(CB + token * R + mc)
        down_b = gl.maximum(hb, 0.)
        down_b2 = down_b * down_b
        h2_7 = _e4m3x2_to_f16x2(sm67_u16.index(base_slot + 1).permute((1, 0)).load(mma1))
        p1, a4_16, c2, la = warpgroup_mma_wait(0, deps=[p1, a4_16, c2, la])
        a4_lin, a4_u = _split2(a4_16, 16)
        a4 = gl.convert_layout(a4_lin, mmax8)
        u_dot = gl.convert_layout(gl.sum(a4_u, 1), row1_l)
        dot = amp * xh + scale * u_dot
        gram_r, acc_r = _split2(p1, 128)
        gram = gl.convert_layout(gram_r, mma1)
        acc = gl.convert_layout(acc_r, mma1)
        dsq = scale2 * (step2_512 + gl.convert_layout(gl.sum(_fma_dot_local_acc(gram, cv, j_loc), 1), row1_l))
        acc = acc + sr7 * _f16x2_lo(h2_7)
        inv_m = gl.rsqrt((sqb + 2. * dot + dsq) * (1. / 512.) + eps)
        inv_b = gl.convert_layout(inv_m, row1_l)
        up_b = gl.maximum((inv_b * scale)[:, None] * acc + (inv_b * rcp_inv0_b)[:, None] * hb[None, :], 0.)
        bcoef = up_b * up_b - down_b2[None, :]
        chgb_bf = _bf16(bcoef)
        changeb = gl.convert_layout(chgb_bf, gl.DotOperandLayout(operand_index=0, parent=mma2, k_width=2))
        lb = gl.convert_layout(changeb, gl.DotOperandLayout(operand_index=0, parent=mmax8, k_width=2))
        p2 = warpgroup_mma(changeb, norm_maps_s, gl.zeros([64, 128], gl.float32, mma2), use_acc=False, is_async=True)
        b4 = warpgroup_mma(lb, lbuf1_8.permute((1, 0)), gl.zeros([BM, 8], gl.float32, mmax8), use_acc=False, is_async=True)
        b7_loc = b7_sc * _fma_dot_local(bcoef, _f16x2_hi(h2_7))
        dst = row0 + mr2
        axis_out = gl.convert_layout(axis, row_layout)
        f0v = gl.load(V8B0 + v_off + mr2).to(gl.float32) * axis_out
        f2v = gl.load(V8B0 + v_off + 512 + mr2).to(gl.float32) * axis_out
        f3v = gl.load(V8B1 + v_off + mr2).to(gl.float32) * axis_out
        f4v = gl.load(V8B1 + v_off + 512 + mr2).to(gl.float32) * axis_out
        base = gl.load(Top + dst).to(gl.float32) * scale
        p2, b4, changeb, lb = warpgroup_mma_wait(0, deps=[p2, b4, changeb, lb])
        bb_r, ba_r = _split2(p2, 128)
        bb = gl.convert_layout(bb_r, mma1)
        ba = gl.convert_layout(ba_r, mma1)
        b7_loc = _fma_dot_local_acc(bcoef, bb, b7_loc)
        ba_loc = _fma_dot_local(cv, ba)
        terminal_norm = dsq + gl.convert_layout(gl.sum(b7_loc + (2. * scale) * ba_loc, 1), row1_l)
        accr = a4 * scale + b4
        s0, s2, s3, s4 = _extract_s04_fast(accr, row_layout)
        known = gl.convert_layout(terminal_norm, row_layout)
        inv_out = gl.rsqrt((m_sq + 2. * (s0 + amp * f0v) + gl.maximum(known, 0.)) * (1. / 512.) + eps)
        a_out = inv_out - m_inv0
        lin_out = a_out * m_b1 + inv_out * (s3 + amp * f3v)
        dot_res = s0 + amp * f0v
        alpha_proj = dot_res * inv_msq
        reslen = gl.maximum(known - alpha_proj * dot_res, 0.)
        quad_delta = resvar * reslen + alpha_proj * (2. * (s4 + amp * f4v) - alpha_proj * m_b2)
        chg = (lin_out + (a_out * a_out) * m_b2 + (2. * a_out * inv_out) * (s4 + amp * f4v)
               + (inv_out * inv_out) * quad_delta - .5 * (lin_out * lin_out))
        moved_y = m_clean_y + (a_out * m_base_y + inv_out * (s2 + amp * f2v))
        credit = (chg - (_cap(moved_y) - m_cap_clean)) * (inv_step_512 * axis_out)
        credit = base + inverse * (credit - base)
        gl.store(OUT + dst, credit.to(gl.bfloat16), eviction_policy='evict_first')
        gl.store(V8A + token * 1024 + 512 + move + mr2, (credit * lam6).to(gl.bfloat16))
        out6_sq_vec = out6_sq_vec + credit * credit
    out6_sq_tot = gl.sum(out6_sq_vec, 0)
    gl.store(Out6Sq + token + mr2, gl.zeros([BM], gl.float32, row_layout) + out6_sq_tot, mask=(mr2 == 0))


def root_credit(steps, axis, weights, routes6, clean6, lambdas,
                routes7, clean7, mean_diag, meta, root5_inputs, top, draw, gains67=None):
    """Return the sampled Root 6 credit and its squared row norms, writing carry to Root 5."""
    v8a, v8m, v8b0, v8b1, _, sq6, sq7, _ = root5_inputs
    proj6, proj7, wa_f8, wb_f8, fb_f8, sc8 = weights
    n = steps.shape[0]
    n_groups = n // 16
    assert (n_groups & (n_groups - 1)) == 0 and n_groups * 16 == n
    assert draw.numel() >= (2 * n_groups + int(n_groups > 256))
    n_hi = (n_groups * 13) // 32
    n_active = n_hi * 14 + (n_groups - n_hi) * 13
    out = steps.new_empty((n, 512), dtype=torch.bfloat16)
    out6_sq = steps.new_empty((n,), dtype=torch.float32)
    active_idx = steps.new_empty((n_active,), dtype=torch.int32)
    active_inv = steps.new_empty((n_active,), dtype=torch.float32)
    g6 = gains67[0] if gains67 is not None else clean6
    g7 = gains67[1] if gains67 is not None else clean7
    _energy_plan_compact[(n // 8,)](
        top, clean6, clean7, routes6, routes7, g6, g7, sq6, sq7, draw, lambdas[7], lambdas[6],
        out, v8a, out6_sq, active_idx, active_inv, n_groups, n_hi, USE_GAINS=(gains67 is not None), num_warps=2)
    _kernel_fp8[(n_active,)](
        wa_f8, wb_f8, fb_f8, sc8, routes6, clean6, lambdas[7], routes7, clean7, mean_diag, out, v8a, out6_sq,
        lambdas[6], steps, proj6, sq6, proj7, sq7, v8m, v8b0, v8b1,
        meta, axis, top, active_idx, active_inv, num_warps=4)
    return out, out6_sq
