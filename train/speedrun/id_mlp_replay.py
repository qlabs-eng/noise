import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import (
    async_copy as cp, fence_async_shared, warpgroup_mma, warpgroup_mma_wait)

import route_prepare
from ptx_helpers import (
    _bf16, _cap, _rcp_approx, _e4m3x2_to_f16x2, _f16x2_lo, _f16x2_hi,
    _split2, _fma_dot_local_32, _fma_dot_local_acc_32, _extract_s04_fast,
)


@triton.jit
def _amax_id67_kernel(WideBF, MaxBits):
    blk = tl.program_id(0).to(tl.int64)
    pid1 = tl.program_id(1)
    src_idx = tl.where(pid1 == 0, 13, tl.where(pid1 == 1, 15, tl.where(pid1 == 2, 14, 12))).to(tl.int64)
    dst_idx = tl.where(pid1 == 0, 6, tl.where(pid1 == 1, 7, tl.where(pid1 == 2, 2, 3)))
    ptr = WideBF + src_idx * (512 * 2048)
    start = blk * 16384
    mx = tl.full((), 1.0e-12, dtype=tl.float32)
    for off in tl.static_range(0, 16384, 2048):
        idx = start + off + tl.arange(0, 2048)
        v1 = tl.load(ptr + idx, eviction_policy='evict_first').to(tl.float32)
        mx = tl.maximum(mx, tl.max(tl.abs(v1), 0))
    tl.atomic_max(MaxBits + dst_idx, mx.to(tl.int32, bitcast=True))


@triton.jit
def _id_axis_kernel(Step, Axis):
    step = tl.load(Step).to(tl.uint32)
    col = tl.arange(0, 512).to(tl.uint32)
    r = tl.randint(71, step * tl.full((), 1009, tl.uint32) + tl.full((), 31337, tl.uint32) + col)
    ax = (1.0 - 2.0 * (r & 1).to(tl.float32)) * 22.627416997969522
    tl.store(Axis + col, ax)


@triton.jit
def _prepare_id_mlp_tables67_kernel(WideBF, Axis, MaxBits, Sc8, WaF8, WbF8, FbF8, Packed67):
    pid = tl.program_id(0)
    b = tl.program_id(1).to(tl.int64)
    blk = 6 + b
    tn = pid % 32
    tm = pid // 32
    rm = tm * 64 + tl.arange(0, 64)
    rn = tn * 64 + tl.arange(0, 64)

    fc_base = (2 * blk) * (512 * 2048)
    cp_base = (2 * blk + 1) * (512 * 2048)
    in_off = rm[:, None].to(tl.int64) * 2048 + rn[None, :]
    out_off = rn[:, None].to(tl.int64) * 512 + rm[None, :]

    fc_t = tl.trans(tl.load(WideBF + fc_base + in_off, eviction_policy='evict_first')).to(tl.float32)
    cp_t = tl.trans(tl.load(WideBF + cp_base + in_off, eviction_policy='evict_first')).to(tl.float32)

    axis = tl.load(Axis + rm)[None, :]
    sign_ax = tl.where(axis >= 0.0, 1.0, -1.0)

    if b == 0:
        am_a = tl.maximum(tl.load(MaxBits + 6).to(tl.float32, bitcast=True), 1.0e-12)
        am_f6 = tl.maximum(tl.load(MaxBits + 3).to(tl.float32, bitcast=True), 1.0e-12)
        if pid == 0:
            tl.store(Sc8 + 6, am_a * (1.0 / 448.0))
            tl.store(Sc8 + 3, am_f6 * (1.0 / 448.0))
        inv_a = 448.0 / am_a
        packed = tl.inline_asm_elementwise(
            "cvt.rn.satfinite.e4m3x2.f32 $0, $2, $1;", "=h,f,f",
            [(fc_t * sign_ax) * (448.0 / am_f6), (cp_t * sign_ax) * inv_a],
            dtype=tl.uint16, is_pure=True, pack=1)
        tl.store(Packed67 + out_off, packed.to(tl.bfloat16, bitcast=True), eviction_policy='evict_first')
        wa_q = tl.minimum(tl.maximum(cp_t * inv_a, -448.0), 448.0).to(tl.float8e4nv)
        tl.store(WaF8 + out_off, wa_q, eviction_policy='evict_first')
    else:
        am_b = tl.maximum(tl.load(MaxBits + 7).to(tl.float32, bitcast=True), 1.0e-12)
        am_f = tl.maximum(tl.load(MaxBits + 2).to(tl.float32, bitcast=True), 1.0e-12)
        if pid == 0:
            tl.store(Sc8 + 7, am_b * (1.0 / 448.0))
            tl.store(Sc8 + 2, am_f * (1.0 / 448.0))
        inv_b = 448.0 / am_b
        inv_f = 448.0 / am_f
        packed = tl.inline_asm_elementwise(
            "cvt.rn.satfinite.e4m3x2.f32 $0, $2, $1;", "=h,f,f",
            [(fc_t * sign_ax) * inv_f, (cp_t * sign_ax) * inv_b],
            dtype=tl.uint16, is_pure=True, pack=1)
        tl.store(Packed67 + (2048 * 512) + out_off, packed.to(tl.bfloat16, bitcast=True), eviction_policy='evict_first')
        wb_q = tl.minimum(tl.maximum(cp_t * inv_b, -448.0), 448.0).to(tl.float8e4nv)
        fb_q = tl.minimum(tl.maximum(fc_t * inv_f, -448.0), 448.0).to(tl.float8e4nv)
        tl.store(WbF8 + out_off, wb_q, eviction_policy='evict_first')
        tl.store(FbF8 + out_off, fb_q, eviction_policy='evict_first')


@triton.jit
def _fused_prep_r76_p50_kernel(
    XL, Normalized, Weight, Labels, TargetClean, B1, B2,
    M6, M7, Mu, Nu, StepT,
    Meta, Step6, Step7, SQ6, SQ7, V8M, V8B0, V8B1, SelTok,
    SX: tl.constexpr, SN: tl.constexpr, SW: tl.constexpr,
    SCALE46: tl.constexpr, FLOOR46: tl.constexpr, BR: tl.constexpr,
):
    """Compact 50% sign-balanced stratified prep: selects 1 of every 2 adjacent tokens with exact zero sgn6/sgn7 sum."""
    slot = tl.program_id(0) * BR + tl.arange(0, BR)
    col = tl.arange(0, 512)
    st = tl.load(StepT).to(tl.int32)
    key = (slot >> 1).to(tl.uint32) & tl.full((), 0xFFFFFFFD, tl.uint32)
    z = key * tl.full((), 0x45D9F3B, tl.uint32) + st.to(tl.uint32) * tl.full((), 0x2C1B3C6D, tl.uint32) + tl.full((), 0x9E3779B9, tl.uint32)
    z = (z ^ (z >> 15)) * tl.full((), 0x2C1B3C6D, tl.uint32)
    pick = ((z ^ (z >> 13)) & 1).to(tl.int32)
    row = slot * 2 + pick
    tl.store(SelTok + slot, row)

    off = row[:, None].to(tl.int64) * 512 + col[None, :]
    base_v = slot[:, None].to(tl.int64) * 1024 + col[None, :]

    raw_label = tl.load(Labels + row)
    label = tl.maximum(raw_label, 0)
    x = tl.load(XL + row[:, None].to(tl.int64) * SX + col[None, :], eviction_policy='evict_first').to(tl.float32)
    norm_v = tl.load(Normalized + row[:, None].to(tl.int64) * SN + col[None, :], eviction_policy='evict_first').to(tl.bfloat16).to(tl.float32)
    w = tl.load(Weight + label[:, None].to(tl.int64) * SW + col[None, :]).to(tl.float32)

    square = tl.sum(x * x, 1)
    inv = tl.rsqrt(square * (1.0 / 512.0) + 1.1920928955078125e-7)
    change_x = tl.sum((x * inv[:, None] - norm_v) * w, 1)
    change_w = tl.sum(norm_v * (w - w.to(tl.bfloat16).to(tl.float32)), 1)
    actual = tl.load(TargetClean + row).to(tl.float32)
    clean = actual + (change_x + change_w)
    raw = tl.sum(x * w, 1)
    b1 = tl.load(B1 + row).to(tl.float32)
    b2 = tl.load(B2 + row).to(tl.float32)
    valid = (raw_label >= 0).to(tl.float32)

    tl.store(Meta + slot * 6, square)
    tl.store(Meta + slot * 6 + 1, raw)
    tl.store(Meta + slot * 6 + 2, b1)
    tl.store(Meta + slot * 6 + 3, b2)
    tl.store(Meta + slot * 6 + 4, valid)
    tl.store(Meta + slot * 6 + 5, clean)
    tl.store(V8B0 + base_v, x.to(tl.bfloat16), eviction_policy='evict_first')
    tl.store(V8B0 + base_v + 512, w.to(tl.bfloat16), eviction_policy='evict_first')

    m6 = tl.load(M6 + off, eviction_policy='evict_first').to(tl.float32)
    sq6 = tl.sum(m6 * m6, 1)
    tl.store(SQ6 + slot, sq6)
    sgn6 = 1.0 - 2.0 * ((row ^ (row >> 1) ^ (row >> 2) ^ st) & 1)
    tl.store(Step6 + slot, tl.maximum(tl.sqrt(sq6) * SCALE46, FLOOR46) * sgn6)
    tl.store(V8M + base_v, m6.to(tl.bfloat16), eviction_policy='evict_first')

    m7 = tl.load(M7 + off, eviction_policy='evict_first').to(tl.float32)
    sq7 = tl.sum(m7 * m7, 1)
    tl.store(SQ7 + slot, sq7)
    sgn7 = 1.0 - 2.0 * ((row ^ (row >> 3) ^ st) & 1)
    tl.store(Step7 + slot, tl.maximum(tl.sqrt(sq7) * SCALE46, FLOOR46) * sgn7)
    tl.store(V8M + base_v + 512, m7.to(tl.bfloat16), eviction_policy='evict_first')

    tl.store(V8B1 + base_v, tl.load(Mu + off, eviction_policy='evict_first').to(tl.bfloat16), eviction_policy='evict_first')
    tl.store(V8B1 + base_v + 512, tl.load(Nu + off, eviction_policy='evict_first').to(tl.bfloat16), eviction_policy='evict_first')


@gluon.jit
def _compose_id_r32(WA_F8, WB_F8, FB_F8, SC8, RA, RB, V8M, V8B0, V8B1, slot, orig_tok,
                    PROJ_U16, HF_U16, fb_buf, vec_stage, sm67, sm67_u16, route7, dir7):
    """Self-contained R=32 2-slab BK=256 FP8 Gram & readout builder (56 KB SMEM) supporting compact slot vs orig_tok."""
    cp_f8: gl.constexpr = gl.BlockedLayout([1, 16], [4, 8], [4, 1], [1, 0])
    split_l: gl.constexpr = gl.BlockedLayout([1, 4], [4, 8], [4, 1], [1, 0])
    v_l: gl.constexpr = gl.BlockedLayout([1, 8], [1, 32], [4, 1], [1, 0])
    ll: gl.constexpr = gl.BlockedLayout([1, 2], [4, 8], [4, 1], [1, 0])

    r32 = gl.arange(0, 32, gl.SliceLayout(1, cp_f8))
    cols = gl.arange(0, 256, gl.SliceLayout(0, cp_f8))
    mma64_f8: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 64, 32])
    mma32_f8: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 32, 32])
    small16_f8: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 16, 32])
    mma64: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 64, 16])
    small16: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 16, 16])

    wab_stage = sm67._reinterpret(gl.float8e4nv, [2, 64, 256],
                                  gl.NVMMASharedLayout.get_default_for([64, 256], gl.float8e4nv))
    fb_stage = fb_buf._reinterpret(gl.float8e4nv, [2, 32, 256],
                                   gl.NVMMASharedLayout.get_default_for([32, 256], gl.float8e4nv))

    a = gl.load(RA + orig_tok * 32 + r32).to(gl.int32)
    b = gl.load(RB + orig_tok * 32 + r32).to(gl.int32)
    off0 = cols[None, :]
    cp.async_copy_global_to_shared(wab_stage.index(0).slice(0, 32), WA_F8 + a[:, None] * 512 + off0)
    cp.async_copy_global_to_shared(wab_stage.index(0).slice(32, 32), WB_F8 + b[:, None] * 512 + off0)
    cp.async_copy_global_to_shared(fb_stage.index(0), FB_F8 + b[:, None] * 512 + off0)
    cp.commit_group()

    vr = gl.arange(0, 8, gl.SliceLayout(1, v_l))
    vc = gl.arange(0, 256, gl.SliceLayout(0, v_l))
    pair = slot * 1024 + ((vr >> 1) & 1) * 512
    vp = gl.where(vr == 1, V8M + slot * 1024 + 512,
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
    cp.async_copy_global_to_shared(wab_stage.index(1).slice(0, 32), WA_F8 + a[:, None] * 512 + off1)
    cp.async_copy_global_to_shared(wab_stage.index(1).slice(32, 32), WB_F8 + b[:, None] * 512 + off1)
    cp.async_copy_global_to_shared(fb_stage.index(1), FB_F8 + b[:, None] * 512 + off1)
    cp.commit_group()
    cp.wait_group(1)
    fence_async_shared()
    gl.thread_barrier()

    wab_0 = wab_stage.index(0)
    fb_0 = fb_stage.index(0)
    vs_0 = vec_stage.index(0)
    gram_q = warpgroup_mma(wab_0, wab_0.permute((1, 0)),
                           gl.zeros([64, 64], gl.float32, mma64_f8), use_acc=False, is_async=True)
    af_q = warpgroup_mma(wab_0, fb_0.permute((1, 0)),
                         gl.zeros([64, 32], gl.float32, mma32_f8), use_acc=False, is_async=True)
    pab_q = warpgroup_mma(wab_0, vs_0.permute((1, 0)),
                          gl.zeros([64, 16], gl.float32, small16_f8), use_acc=False, is_async=True)

    cp.wait_group(0)
    fence_async_shared()
    gl.thread_barrier()

    wab_1 = wab_stage.index(1)
    fb_1 = fb_stage.index(1)
    vs_1 = vec_stage.index(1)
    gram_q = warpgroup_mma(wab_1, wab_1.permute((1, 0)), gram_q, is_async=True)
    af_q = warpgroup_mma(wab_1, fb_1.permute((1, 0)), af_q, is_async=True)
    pab_q = warpgroup_mma(wab_1, vs_1.permute((1, 0)), pab_q, is_async=True)
    gram_q, af_q, pab_q = warpgroup_mma_wait(0, deps=[gram_q, af_q, pab_q])
    gl.thread_barrier()

    src6 = gl.load(RA + orig_tok * 32 + route7).to(gl.int32)
    src7 = gl.load(RB + orig_tok * 32 + route7).to(gl.int32)
    cp.async_copy_global_to_shared(sm67_u16.index(0), PROJ_U16 + (src6[:, None] * 512 + dir7[None, :]))
    cp.async_copy_global_to_shared(sm67_u16.index(1), HF_U16 + (src7[:, None] * 512 + dir7[None, :]))
    cp.async_copy_global_to_shared(sm67_u16.index(2), PROJ_U16 + (src6[:, None] * 512 + (64 + dir7)[None, :]))
    cp.async_copy_global_to_shared(sm67_u16.index(3), HF_U16 + (src7[:, None] * 512 + (64 + dir7)[None, :]))
    cp.commit_group()

    sc_wa = gl.load(SC8 + 6)
    sc_wb = gl.load(SC8 + 7)
    sc_fb = gl.load(SC8 + 2)

    r_g = gl.arange(0, 64, gl.SliceLayout(1, mma64_f8))
    c_g = gl.arange(0, 64, gl.SliceLayout(0, mma64_f8))
    sc_r = gl.where(r_g < 32, sc_wa, sc_wb)
    sc_c = gl.where(c_g < 32, sc_wa, sc_wb)
    fb_buf.index(1).store(_bf16(gl.convert_layout(gram_q * (sc_r[:, None] * sc_c[None, :]), mma64)))
    af_sm = fb_buf.index(0)._reinterpret(gl.bfloat16, [2, 64, 32],
                                         gl.NVMMASharedLayout.get_default_for([64, 32], gl.bfloat16)).index(0)
    af_sm.store(_bf16(gl.convert_layout(af_q * (sc_wa * sc_fb), split_l)))
    fence_async_shared()
    gl.thread_barrier()

    aa_ab = fb_buf.index(1).slice(0, 32).load(split_l)
    aa_bf, _ = gl.split(gl.permute(gl.reshape(aa_ab, [32, 2, 32]), (0, 2, 1)))
    aa_bf = gl.convert_layout(aa_bf, split_l)
    af_bf = af_sm.slice(0, 32).load(split_l)
    ba_bb = fb_buf.index(1).slice(32, 32).load(split_l)
    _, bb_bf = gl.split(gl.permute(gl.reshape(ba_bb, [32, 2, 32]), (0, 2, 1)))
    bb_bf = gl.convert_layout(bb_bf, split_l)
    gl.thread_barrier()
    fb_buf.index(0).slice(0, 32).store(gl.reshape(gl.permute(gl.join(aa_bf, af_bf), (0, 2, 1)), [32, 64]))
    bb_sm = fb_buf.index(0)._reinterpret(
        gl.bfloat16, [4, 32, 32],
        gl.NVMMASharedLayout.get_default_for([32, 32], gl.bfloat16)
    ).index(2)
    bb_sm.store(bb_bf)

    v16_l: gl.constexpr = gl.NVMMASharedLayout.get_default_for([16, 32], gl.bfloat16)
    v8_l: gl.constexpr = gl.NVMMASharedLayout.get_default_for([8, 32], gl.bfloat16)
    lbuf0_16 = vec_stage.index(0)._reinterpret(gl.bfloat16, [4, 16, 32], v16_l).index(0)
    lbuf1_8 = vec_stage.index(1)._reinterpret(gl.bfloat16, [8, 8, 32], v8_l).index(0)

    pab_hi, pab_lo = _split2(gl.convert_layout(pab_q, small16), 16)
    sc_hi_c = gl.convert_layout(sc_hi, gl.SliceLayout(0, ll))
    sc_lo_c = gl.convert_layout(sc_lo, gl.SliceLayout(0, ll))
    r64_ll = gl.arange(0, 64, gl.SliceLayout(1, ll))
    pab = (gl.convert_layout(pab_hi, ll) * sc_hi_c[None, :] + gl.convert_layout(pab_lo, ll) * sc_lo_c[None, :])
    pab = pab * gl.where(r64_ll < 32, sc_wa, sc_wb)[:, None]

    lin4, xb4 = gl.split(gl.reshape(pab, [64, 4, 2]))
    hi = lin4.to(gl.bfloat16)
    lo = (lin4 - hi.to(gl.float32)).to(gl.bfloat16)
    parts = gl.permute(gl.reshape(gl.join(hi, lo), [64, 8]), (1, 0))
    pa_parts, pb_parts = gl.split(gl.permute(gl.reshape(gl.convert_layout(parts, split_l), [8, 2, 32]), (0, 2, 1)))
    lbuf0_16.slice(0, 8).store(gl.convert_layout(pa_parts, split_l))
    lbuf1_8.store(gl.convert_layout(pb_parts, split_l))

    u64 = gl.sum(xb4, 1)
    ur = gl.arange(0, 8, gl.SliceLayout(1, split_l))
    u_row = gl.convert_layout(u64, gl.SliceLayout(0, split_l))
    u_hi = u_row.to(gl.bfloat16)
    u_lo = (u_row - u_hi.to(gl.float32)).to(gl.bfloat16)
    z8 = gl.zeros([8, 64], gl.bfloat16, split_l)
    u_pad64 = gl.where(ur[:, None] == 0, u_hi[None, :], gl.where(ur[:, None] == 1, u_lo[None, :], z8))
    u_pad32, _ = gl.split(gl.permute(gl.reshape(u_pad64, [8, 2, 32]), (0, 2, 1)))
    lbuf0_16.slice(8, 8).store(gl.convert_layout(u_pad32, split_l))

    fence_async_shared()
    gl.thread_barrier()
    return src6, src7, lbuf0_16, lbuf1_8, bb_sm


@gluon.jit
def _r76_fused_gluon_kernel_r32_p50(
    WA_F8, WB_F8, FB_F8, SC8, RA, CA, SCALE, RB, CB, MEAN_DIAG, OUT6, OUT7, S6, S7,
    PROJ_U16, SQ6, HF_U16, SQ7, V8M, V8B0, V8B1, META, Axis, SelTok,
):
    """56 KB SMEM 3-CTA/SM maxnreg=168 R=32 50%-stratified fused R7+R6 Identity kernel w/ deferred epilogue loads."""
    BM: gl.constexpr = 64
    GROUP_PROBES: gl.constexpr = 8
    R: gl.constexpr = 32
    SQRT512: gl.constexpr = 22.627416997969522
    slot = gl.program_id(0)
    orig_tok = gl.load(SelTok + slot).to(gl.int32)

    map64_layout: gl.constexpr = gl.NVMMASharedLayout.get_default_for([64, 64], gl.bfloat16)
    mma1: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 32, 16])
    mma2: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 64, 16])
    mmax16: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 16, 16])
    mmax8: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 1], instr_shape=[16, 8, 16])
    copy_u16: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [4, 1], [1, 0])
    route7 = gl.arange(0, R, gl.SliceLayout(1, copy_u16))
    dir7 = gl.arange(0, BM, gl.SliceLayout(0, copy_u16))

    fb_buf = gl.allocate_shared_memory(gl.bfloat16, [2, 64, 64], map64_layout)
    vec_stage = gl.allocate_shared_memory(gl.float8e4nv, [2, 16, 256],
                                          gl.NVMMASharedLayout.get_default_for([16, 256], gl.float8e4nv))
    sm67 = gl.allocate_shared_memory(gl.int32, [4, R, BM], gl.SwizzledSharedLayout(4, 1, 8, [1, 0]))
    sm67_u16 = sm67._reinterpret(gl.bfloat16, [8, R, BM], gl.NVMMASharedLayout.get_default_for([R, BM], gl.bfloat16))

    src6, src7, lbuf0_16, lbuf1_8, bb_sm = _compose_id_r32(
        WA_F8, WB_F8, FB_F8, SC8, RA, RB, V8M, V8B0, V8B1, slot, orig_tok,
        PROJ_U16, HF_U16, fb_buf, vec_stage, sm67, sm67_u16, route7, dir7)
    maps_s = fb_buf.index(0).slice(0, 32)
    norm_maps_s = fb_buf.index(1).slice(32, 32)

    scale = gl.load(SCALE)
    step6 = gl.load(S6 + slot)
    step7 = gl.load(S7 + slot)
    mean_diag = gl.load(MEAN_DIAG + orig_tok)
    eps: gl.constexpr = 1.1920928955078125e-7
    sq6 = gl.load(SQ6 + slot)
    inv0 = gl.rsqrt(sq6 * (1.0 / 512.0) + eps)
    sqb = gl.load(SQ7 + slot)
    coeff = META + slot * 6
    m_sq = gl.load(coeff)
    m_inv0 = gl.rsqrt(m_sq * (1.0 / 512.0) + eps)
    m_base_y = gl.load(coeff + 1)
    m_b1 = gl.load(coeff + 2)
    m_b2 = gl.load(coeff + 3)
    m_valid = gl.load(coeff + 4)
    m_clean_y = gl.load(coeff + 5)
    m_cap_clean = _cap(m_clean_y)
    inv_msq = _rcp_approx(gl.maximum(m_sq, 1.e-10))
    kpar = m_b2 * inv_msq
    resvar = (512.0 * mean_diag - kpar) * (1.0 / 511.0)
    amp = step6 * scale
    inv_step6_512 = m_valid * _rcp_approx(step6 * 512.0)
    inv_step7_512 = m_valid * _rcp_approx(step7 * 512.0)
    row_layout: gl.constexpr = gl.SliceLayout(1, mma2)
    row1_l: gl.constexpr = gl.SliceLayout(1, mma1)
    mr = gl.arange(0, BM, row1_l)
    mc = gl.arange(0, R, gl.SliceLayout(0, mma1))
    mr2 = gl.arange(0, BM, row_layout)
    rcp_inv0 = _rcp_approx(inv0)
    inv0_b = gl.rsqrt(sqb * (1.0 / 512.0) + eps)
    rcp_inv0_b = _rcp_approx(inv0_b)
    step6_2_512 = step6 * step6 * 512.0
    step7_2_512 = step7 * step7 * 512.0
    scale2 = scale * scale
    two_step6 = 2.0 * step6
    two_step7 = 2.0 * step7

    h = gl.load(CA + orig_tok * R + mc)
    down = gl.maximum(h, 0.0)
    down2 = down * down
    hb = gl.load(CB + orig_tok * R + mc)
    down_b = gl.maximum(hb, 0.0)
    down_b2 = down_b * down_b

    for probe in range(GROUP_PROBES):
        bank = (probe >> 1) & 1
        sub = probe & 1
        base_slot = bank * 4 + sub * 2
        move = probe * BM
        row0 = slot * 512 + move
        v_off = slot * 1024 + move
        axis = gl.load(Axis + move + mr)
        xh6 = gl.load(V8M + v_off + mr).to(gl.float32) * axis
        inv = gl.rsqrt((sq6 + two_step6 * xh6 + step6_2_512) * (1.0 / 512.0) + eps)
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
        up = gl.maximum((inv * (step6 * (gl.load(SC8 + 3) * SQRT512)))[:, None] * _f16x2_lo(h2_6)
                        + (inv * rcp_inv0)[:, None] * h[None, :], 0.0)
        cv = up * up - down2[None, :]
        response = _bf16(cv)
        c2 = gl.convert_layout(response, gl.DotOperandLayout(operand_index=0, parent=mma2, k_width=2))
        la = gl.convert_layout(c2, gl.DotOperandLayout(operand_index=0, parent=mmax16, k_width=2))
        p1 = warpgroup_mma(c2, maps_s, gl.zeros([64, 64], gl.float32, mma2), use_acc=False, is_async=True)
        a4_16 = warpgroup_mma(la, lbuf0_16.permute((1, 0)), gl.zeros([BM, 16], gl.float32, mmax16), use_acc=False, is_async=True)
        xh7 = gl.load(V8M + v_off + 512 + mr).to(gl.float32) * axis
        j_loc = (two_step6 * (gl.load(SC8 + 6) * SQRT512)) * _fma_dot_local_32(cv, _f16x2_hi(h2_6))
        h2_7 = _e4m3x2_to_f16x2(sm67_u16.index(base_slot + 1).permute((1, 0)).load(mma1))
        p1, a4_16, c2, la = warpgroup_mma_wait(0, deps=[p1, a4_16, c2, la])
        a4_lin, a4_u = _split2(a4_16, 16)
        a4 = gl.convert_layout(a4_lin, mmax8)
        u_dot = gl.convert_layout(gl.sum(a4_u, 1), row1_l)
        dot = amp * xh7 + scale * u_dot
        gram_r, acc_r = _split2(p1, 64)
        gram = gl.convert_layout(gram_r, mma1)
        acc = gl.convert_layout(acc_r, mma1)
        dsq = scale2 * (step6_2_512 + gl.convert_layout(gl.sum(_fma_dot_local_acc_32(gram, cv, j_loc), 1), row1_l))

        lo7 = _f16x2_lo(h2_7)
        hi7 = _f16x2_hi(h2_7)
        sc_f7 = gl.load(SC8 + 2) * SQRT512
        sc_w7 = gl.load(SC8 + 7) * SQRT512
        inv7 = gl.rsqrt((sqb + two_step7 * xh7 + step7_2_512) * (1.0 / 512.0) + eps)
        up7 = gl.maximum((inv7 * (step7 * sc_f7))[:, None] * lo7 + (inv7 * rcp_inv0_b)[:, None] * hb[None, :], 0.0)
        bcoef7 = up7 * up7 - down_b2[None, :]
        chg7_bf = _bf16(bcoef7)
        op32_7 = gl.convert_layout(chg7_bf, gl.DotOperandLayout(operand_index=0, parent=mma1, k_width=2))
        op8_7 = gl.convert_layout(chg7_bf, gl.DotOperandLayout(operand_index=0, parent=mmax8, k_width=2))
        bb7 = warpgroup_mma(op32_7, bb_sm, gl.zeros([BM, R], gl.float32, mma1), use_acc=False, is_async=True)
        b4_7 = warpgroup_mma(op8_7, lbuf1_8.permute((1, 0)), gl.zeros([BM, 8], gl.float32, mmax8), use_acc=False, is_async=True)
        b7_loc7 = (two_step7 * sc_w7) * _fma_dot_local_32(bcoef7, hi7)
        bb7, b4_7, op32_7, op8_7 = warpgroup_mma_wait(0, deps=[bb7, b4_7, op32_7, op8_7])

        acc = acc + (step6 * sc_f7) * lo7
        inv_m = gl.rsqrt((sqb + 2.0 * dot + dsq) * (1.0 / 512.0) + eps)
        inv_b = gl.convert_layout(inv_m, row1_l)
        up_b = gl.maximum((inv_b * scale)[:, None] * acc + (inv_b * rcp_inv0_b)[:, None] * hb[None, :], 0.0)
        bcoef = up_b * up_b - down_b2[None, :]
        chgb_bf = _bf16(bcoef)
        changeb = gl.convert_layout(chgb_bf, gl.DotOperandLayout(operand_index=0, parent=mma2, k_width=2))
        lb = gl.convert_layout(changeb, gl.DotOperandLayout(operand_index=0, parent=mmax8, k_width=2))
        p2 = warpgroup_mma(changeb, norm_maps_s, gl.zeros([64, 64], gl.float32, mma2), use_acc=False, is_async=True)
        b4 = warpgroup_mma(lb, lbuf1_8.permute((1, 0)), gl.zeros([BM, 8], gl.float32, mmax8), use_acc=False, is_async=True)

        # Deferred L1 loads of f0..f4 right before epilogue (hides behind p2+b4 WGMMA & cuts register pressure!)
        dst = row0 + mr2
        axis_out = gl.convert_layout(axis, row_layout)
        f0v = gl.load(V8B0 + v_off + mr2).to(gl.float32) * axis_out
        f2v = gl.load(V8B0 + v_off + 512 + mr2).to(gl.float32) * axis_out
        f3v = gl.load(V8B1 + v_off + mr2).to(gl.float32) * axis_out
        f4v = gl.load(V8B1 + v_off + 512 + mr2).to(gl.float32) * axis_out

        b7_loc7 = _fma_dot_local_acc_32(bcoef7, bb7, b7_loc7)
        known7 = step7_2_512 + gl.convert_layout(gl.sum(b7_loc7, 1), row_layout)
        s0_7, s2_7, s3_7, s4_7 = _extract_s04_fast(b4_7, row_layout)
        inv_o7 = gl.rsqrt((m_sq + 2.0 * (s0_7 + step7 * f0v) + gl.maximum(known7, 0.0)) * (1.0 / 512.0) + eps)
        a_o7 = inv_o7 - m_inv0
        lin_o7 = a_o7 * m_b1 + inv_o7 * (s3_7 + step7 * f3v)
        dot_res7 = s0_7 + step7 * f0v
        alpha_proj = dot_res7 * inv_msq
        reslen = gl.maximum(known7 - alpha_proj * dot_res7, 0.0)
        quad_delta = resvar * reslen + alpha_proj * (2.0 * (s4_7 + step7 * f4v) - alpha_proj * m_b2)
        chg7 = (lin_o7 + (a_o7 * a_o7) * m_b2 + (2.0 * a_o7 * inv_o7) * (s4_7 + step7 * f4v)
                + (inv_o7 * inv_o7) * quad_delta - 0.5 * (lin_o7 * lin_o7))
        my7 = m_clean_y + (a_o7 * m_base_y + inv_o7 * (s2_7 + step7 * f2v))
        gl.store(OUT7 + dst, ((chg7 - (_cap(my7) - m_cap_clean)) * (inv_step7_512 * axis_out)).to(gl.bfloat16))

        b7_loc = (2.0 * amp * sc_w7) * _fma_dot_local_32(bcoef, hi7)
        p2, b4, changeb, lb = warpgroup_mma_wait(0, deps=[p2, b4, changeb, lb])
        ba_r, bb_r = _split2(p2, 64)
        ba = gl.convert_layout(ba_r, mma1)
        bb = gl.convert_layout(bb_r, mma1)
        b7_loc = _fma_dot_local_acc_32(bcoef, bb, b7_loc)
        ba_loc = _fma_dot_local_32(cv, ba)
        terminal_norm = dsq + gl.convert_layout(gl.sum(b7_loc + (2.0 * scale) * ba_loc, 1), row1_l)
        s0, s2, s3, s4 = _extract_s04_fast(a4 * scale + b4, row_layout)
        known = gl.convert_layout(terminal_norm, row_layout)
        inv_out = gl.rsqrt((m_sq + 2.0 * (s0 + amp * f0v) + gl.maximum(known, 0.0)) * (1.0 / 512.0) + eps)
        a_out = inv_out - m_inv0
        lin_out = a_out * m_b1 + inv_out * (s3 + amp * f3v)
        dot_res = s0 + amp * f0v
        alpha_proj = dot_res * inv_msq
        reslen = gl.maximum(known - alpha_proj * dot_res, 0.0)
        quad_delta = resvar * reslen + alpha_proj * (2.0 * (s4 + amp * f4v) - alpha_proj * m_b2)
        chg = (lin_out + (a_out * a_out) * m_b2 + (2.0 * a_out * inv_out) * (s4 + amp * f4v)
               + (inv_out * inv_out) * quad_delta - 0.5 * (lin_out * lin_out))
        moved_y = m_clean_y + (a_out * m_base_y + inv_out * (s2 + amp * f2v))
        gl.store(OUT6 + dst, ((chg - (_cap(moved_y) - m_cap_clean)) * (inv_step6_512 * axis_out)).to(gl.bfloat16))


@triton.jit
def _fused_pack_r76_p50_kernel(
    C6, C7, GTop, Ps, LamR, Lam0, StepT,
    AE4, AScales, CredAttn, CredMlp, EmbCredit, Partial,
    N: tl.constexpr, BLOCKS: tl.constexpr, BT: tl.constexpr, DELTA_SCALE: tl.constexpr,
    SKIP3: tl.constexpr = False,
):
    """Stratified 50% HT control-variate packer for compact 50% sign-balanced C6/C7 (skips 50% C6/C7 HBM reads)."""
    pid = tl.program_id(0)
    row = pid * BT + tl.arange(0, BT)
    col = tl.arange(0, 512)
    off = row[:, None].to(tl.int64) * 512 + col[None, :]
    stride_l: tl.constexpr = N * 512

    l0 = tl.load(LamR + 0).to(tl.float32)
    l1 = tl.load(LamR + 1).to(tl.float32)
    l2 = tl.load(LamR + 2).to(tl.float32)
    l3 = tl.load(LamR + 3).to(tl.float32)
    l4 = tl.load(LamR + 4).to(tl.float32)
    l5 = tl.load(LamR + 5).to(tl.float32)
    l6 = tl.load(LamR + 6).to(tl.float32)
    l7 = tl.load(LamR + 7).to(tl.float32)
    z0 = tl.load(Lam0 + 0).to(tl.float32)
    z1 = tl.load(Lam0 + 1).to(tl.float32)
    z2 = tl.load(Lam0 + 2).to(tl.float32)
    z3 = tl.load(Lam0 + 3).to(tl.float32)
    z4 = tl.load(Lam0 + 4).to(tl.float32)
    z5 = tl.load(Lam0 + 5).to(tl.float32)
    z6 = tl.load(Lam0 + 6).to(tl.float32)
    z7 = tl.load(Lam0 + 7).to(tl.float32)

    s5 = l6
    s4 = l5 * s5
    s3 = l4 * s4
    s2 = l3 * s3
    s1 = l2 * s2
    s0 = l1 * s1

    st = tl.load(StepT).to(tl.int32)
    pair = row >> 1
    key = (pair >> 1).to(tl.uint32) & tl.full((), 0xFFFFFFFD, tl.uint32)
    z = key * tl.full((), 0x45D9F3B, tl.uint32) + st.to(tl.uint32) * tl.full((), 0x2C1B3C6D, tl.uint32) + tl.full((), 0x9E3779B9, tl.uint32)
    z = (z ^ (z >> 15)) * tl.full((), 0x2C1B3C6D, tl.uint32)
    pick = ((z ^ (z >> 13)) & 1).to(tl.int32)
    is_sel = (row & 1) == pick
    sel_m = is_sel[:, None]
    pair_off = pair[:, None].to(tl.int64) * 512 + col[None, :]

    c6_raw = tl.load(C6 + pair_off, mask=sel_m, other=0.0).to(tl.float32)
    c7_raw = tl.load(C7 + pair_off, mask=sel_m, other=0.0).to(tl.float32)
    gt = tl.load(GTop + off).to(tl.float32)
    c7 = tl.where(sel_m, gt + (2.0 * DELTA_SCALE) * (c7_raw - gt), gt)
    c6 = tl.where(sel_m, gt * l7 + (2.0 * DELTA_SCALE) * (c6_raw - gt * l7), gt * l7)

    am6 = tl.maximum(tl.max(tl.abs(c6), 1), 1.0e-12)
    sc6 = am6 * (1.0 / 448.0)
    q6 = tl.minimum(tl.maximum(c6 * (448.0 / am6)[:, None], -448.0), 448.0).to(tl.float8e4nv)

    am7 = tl.maximum(tl.max(tl.abs(c7), 1), 1.0e-12)
    sc7 = am7 * (1.0 / 448.0)
    q7 = tl.minimum(tl.maximum(c7 * (448.0 / am7)[:, None], -448.0), 448.0).to(tl.float8e4nv)

    amt = tl.maximum(tl.max(tl.abs(gt), 1), 1.0e-12)
    sct = amt * (1.0 / 448.0)
    qt = tl.minimum(tl.maximum(gt * (448.0 / amt)[:, None], -448.0), 448.0).to(tl.float8e4nv)

    tl.store(AE4 + 0 * stride_l + off, q6)
    tl.store(AE4 + 1 * stride_l + off, q6)
    tl.store(AE4 + 2 * stride_l + off, q6)
    tl.store(AE4 + 3 * stride_l + off, q7)
    tl.store(AE4 + 4 * stride_l + off, qt)

    tl.store(AScales + 0 * N + row, sc6 * s0)
    tl.store(AScales + 1 * N + row, sc6 * s1)
    tl.store(AScales + 2 * N + row, sc6 * s2)
    tl.store(AScales + 3 * N + row, sc6 * s3)
    tl.store(AScales + 4 * N + row, sc6 * s4)
    tl.store(AScales + 5 * N + row, sc6 * s5)
    tl.store(AScales + 6 * N + row, sc7 * l7)
    tl.store(AScales + 7 * N + row, sct)

    b0 = (c6 * s0).to(tl.bfloat16)
    b1 = (c6 * s1).to(tl.bfloat16)
    b2 = (c6 * s2).to(tl.bfloat16)
    b4 = (c6 * s4).to(tl.bfloat16)
    b5 = (c6 * s5).to(tl.bfloat16)
    if not SKIP3:
        b3 = (c6 * s3).to(tl.bfloat16)
        tl.store(CredAttn + 0 * stride_l + off, b0)
        tl.store(CredAttn + 3 * stride_l + off, b3)
        tl.store(CredMlp + 2 * stride_l + off, b2)
        tl.store(CredMlp + 3 * stride_l + off, b3)
    tl.store(CredAttn + 1 * stride_l + off, b1)
    tl.store(CredAttn + 2 * stride_l + off, b2)
    tl.store(CredAttn + 4 * stride_l + off, b4)
    tl.store(CredAttn + 5 * stride_l + off, b5)
    tl.store(CredAttn + 6 * stride_l + off, c7.to(tl.bfloat16))
    tl.store(CredAttn + 7 * stride_l + off, gt.to(tl.bfloat16))

    tl.store(CredMlp + 0 * stride_l + off, b0)
    tl.store(CredMlp + 1 * stride_l + off, b1)
    tl.store(CredMlp + 4 * stride_l + off, b4)
    tl.store(CredMlp + 5 * stride_l + off, b5)
    tl.store(CredMlp + 6 * stride_l + off, c6.to(tl.bfloat16))
    tl.store(CredMlp + 7 * stride_l + off, c7.to(tl.bfloat16))

    c6_x0_w = l0 * s0 + z0 * s0 + z1 * s1 + z2 * s2 + z3 * s3 + z4 * s4 + z5 * s5
    emb = c6 * c6_x0_w + c7 * z6 + gt * z7
    tl.store(EmbCredit + off, emb.to(tl.bfloat16))

    p0 = tl.load(Ps[0] + off, eviction_policy='evict_first').to(tl.float32)
    p1 = tl.load(Ps[1] + off, eviction_policy='evict_first').to(tl.float32)
    p2 = tl.load(Ps[2] + off, eviction_policy='evict_first').to(tl.float32)
    p3 = tl.load(Ps[3] + off, eviction_policy='evict_first').to(tl.float32)
    p4 = tl.load(Ps[4] + off, eviction_policy='evict_first').to(tl.float32)
    p5 = tl.load(Ps[5] + off, eviction_policy='evict_first').to(tl.float32)
    p6 = tl.load(Ps[6] + off, eviction_policy='evict_first').to(tl.float32)
    p7 = tl.load(Ps[7] + off, eviction_policy='evict_first').to(tl.float32)

    tl.store(Partial + 0 * BLOCKS + pid, tl.sum(tl.sum(c6 * p0, 1), 0))
    tl.store(Partial + 1 * BLOCKS + pid, tl.sum(tl.sum(c6 * p1, 1), 0))
    tl.store(Partial + 2 * BLOCKS + pid, tl.sum(tl.sum(c6 * p2, 1), 0))
    tl.store(Partial + 3 * BLOCKS + pid, tl.sum(tl.sum(c6 * p3, 1), 0))
    tl.store(Partial + 4 * BLOCKS + pid, tl.sum(tl.sum(c6 * p4, 1), 0))
    tl.store(Partial + 5 * BLOCKS + pid, tl.sum(tl.sum(c6 * p5, 1), 0))
    tl.store(Partial + 6 * BLOCKS + pid, tl.sum(tl.sum(c7 * p6, 1), 0))
    tl.store(Partial + 7 * BLOCKS + pid, tl.sum(tl.sum(c7 * p0, 1), 0))
    tl.store(Partial + 8 * BLOCKS + pid, tl.sum(tl.sum(gt * p7, 1), 0))


@triton.jit
def _finish_r76_scalars_kernel(Partial, LamR, GradLamR, GradLam0, BLOCKS: tl.constexpr):
    idx = tl.arange(0, BLOCKS)
    l1 = tl.load(LamR + 1).to(tl.float32)
    l2 = tl.load(LamR + 2).to(tl.float32)
    l3 = tl.load(LamR + 3).to(tl.float32)
    l4 = tl.load(LamR + 4).to(tl.float32)
    l5 = tl.load(LamR + 5).to(tl.float32)
    l6 = tl.load(LamR + 6).to(tl.float32)
    s5 = l6
    s4 = l5 * s5
    s3 = l4 * s4
    s2 = l3 * s3
    s1 = l2 * s2
    s0 = l1 * s1

    d0 = tl.sum(tl.load(Partial + 0 * BLOCKS + idx), 0)
    d1 = tl.sum(tl.load(Partial + 1 * BLOCKS + idx), 0)
    d2 = tl.sum(tl.load(Partial + 2 * BLOCKS + idx), 0)
    d3 = tl.sum(tl.load(Partial + 3 * BLOCKS + idx), 0)
    d4 = tl.sum(tl.load(Partial + 4 * BLOCKS + idx), 0)
    d5 = tl.sum(tl.load(Partial + 5 * BLOCKS + idx), 0)
    d6 = tl.sum(tl.load(Partial + 6 * BLOCKS + idx), 0)
    d7 = tl.sum(tl.load(Partial + 7 * BLOCKS + idx), 0)
    d8 = tl.sum(tl.load(Partial + 8 * BLOCKS + idx), 0)

    tl.store(GradLamR + 0, s0 * d0)
    tl.store(GradLamR + 1, s1 * d1)
    tl.store(GradLamR + 2, s2 * d2)
    tl.store(GradLamR + 3, s3 * d3)
    tl.store(GradLamR + 4, s4 * d4)
    tl.store(GradLamR + 5, s5 * d5)
    tl.store(GradLamR + 6, d6)
    tl.store(GradLamR + 7, d7)

    tl.store(GradLam0 + 0, s0 * d0)
    tl.store(GradLam0 + 1, s1 * d0)
    tl.store(GradLam0 + 2, s2 * d0)
    tl.store(GradLam0 + 3, s3 * d0)
    tl.store(GradLam0 + 4, s4 * d0)
    tl.store(GradLam0 + 5, s5 * d0)
    tl.store(GradLam0 + 6, d0)
    tl.store(GradLam0 + 7, d8)


DELTA_SCALE = 3.0


def _pack_r76_fused(c6, c7, g_top, lam_r, lam_0, x0, streams, grad_lam_r, grad_lam_0, delta_scale=DELTA_SCALE, step_t=None, skip3: bool = False):
    n = g_top.shape[0]
    dev = g_top.device
    bt = 8
    blocks = n // bt
    assert n % bt == 0 and (blocks & (blocks - 1)) == 0
    a_e4 = torch.empty((5, n, 512), device=dev, dtype=torch.float8_e4m3fn)
    a_scales = torch.empty((8, n), device=dev, dtype=torch.float32)
    credb_attn = torch.empty((8, n, 512), device=dev, dtype=torch.bfloat16)
    credb_mlp = torch.empty((8, n, 512), device=dev, dtype=torch.bfloat16)
    emb_credit = torch.empty((n, 512), device=dev, dtype=torch.bfloat16)
    partial = torch.empty((9, blocks), device=dev, dtype=torch.float32)
    ps = (x0, streams[0], streams[1], streams[2], streams[3], streams[4], streams[5], streams[6])
    assert step_t is not None and c6.shape[0] == n // 2
    _fused_pack_r76_p50_kernel[(blocks,)](
        c6, c7, g_top, ps, lam_r, lam_0, step_t,
        a_e4, a_scales, credb_attn, credb_mlp, emb_credit, partial,
        N=n, BLOCKS=blocks, BT=bt, DELTA_SCALE=delta_scale, SKIP3=skip3, num_warps=8,
    )
    _finish_r76_scalars_kernel[(1,)](partial, lam_r, grad_lam_r, grad_lam_0, BLOCKS=blocks, num_warps=4)
    return credb_attn, credb_mlp, a_e4, a_scales, emb_credit


def prepare_r76_static(wide_bf, lm_head_f32, step_t):
    dev = wide_bf.device
    id_w_msq = lm_head_f32.square().mean(dim=0)
    lm_head_t = lm_head_f32.T.contiguous()
    axis = torch.empty((512,), device=dev, dtype=torch.float32)
    _id_axis_kernel[(1,)](step_t, axis, num_warps=4)
    max_bits = torch.zeros((8,), device=dev, dtype=torch.int32)
    sc8 = torch.empty((8,), device=dev, dtype=torch.float32)
    _amax_id67_kernel[(64, 4)](wide_bf, max_bits, num_warps=4)
    wa_f8 = torch.empty((2048, 512), device=dev, dtype=torch.float8_e4m3fn)
    wb_f8 = torch.empty((2048, 512), device=dev, dtype=torch.float8_e4m3fn)
    fb_f8 = torch.empty((2048, 512), device=dev, dtype=torch.float8_e4m3fn)
    packed67 = torch.empty((2, 2048, 512), device=dev, dtype=torch.bfloat16)
    _prepare_id_mlp_tables67_kernel[(256, 2)](wide_bf, axis, max_bits, sc8, wa_f8, wb_f8, fb_f8, packed67, num_warps=4)
    return id_w_msq, lm_head_t, axis, wa_f8, wb_f8, fb_f8, sc8, packed67


def prepare_r76_routes(hiddens, acts=None):
    act67 = None
    if acts is not None and acts[6] is not None and acts[7] is not None:
        a6, a7 = acts[6], acts[7]
        if a7.data_ptr() == a6.data_ptr() + a6.numel() * a6.element_size():
            act67 = torch.as_strided(a6, (2, a6.shape[0], a6.shape[1]), (a6.numel(), a6.shape[1], 1))
        else:
            act67 = torch.stack((a6, a7), dim=0)
    return route_prepare.prepare_routes(hiddens[6:8].contiguous(), 32, act_stack=act67)


def compute_r76_roots(
    mids, hiddens, wide_bf, xL, final_bf, lm_head_f32, y, target_z, moments,
    lam_r, step_t, chain_sigma=0.014, pre_static=None, pre_routes=None,
):
    n = xL.shape[0]
    dev = xL.device
    b1, b2, mu, nu, msq = moments
    if pre_static is not None:
        _, lm_head_t, axis, wa_f8, wb_f8, fb_f8, sc8, packed67 = pre_static
    else:
        _, lm_head_t, axis, wa_f8, wb_f8, fb_f8, sc8, packed67 = prepare_r76_static(wide_bf, lm_head_f32, step_t)

    r64, c64 = pre_routes if pre_routes is not None else prepare_r76_routes(hiddens)
    r6_idx64, r7_idx64 = r64[0], r64[1]
    c6_val64, c7_val64 = c64[0], c64[1]

    n_sel = n // 2
    meta = torch.empty((n_sel, 6), device=dev, dtype=torch.float32)
    step6 = torch.empty((n_sel,), device=dev, dtype=torch.float32)
    step7 = torch.empty((n_sel,), device=dev, dtype=torch.float32)
    sq6 = torch.empty((n_sel,), device=dev, dtype=torch.float32)
    sq7 = torch.empty((n_sel,), device=dev, dtype=torch.float32)
    sel_tok = torch.empty((n_sel,), device=dev, dtype=torch.int32)
    v8m = torch.empty((n_sel // 4, 8, 512), device=dev, dtype=torch.bfloat16)
    v8b0 = torch.empty((n_sel // 4, 8, 512), device=dev, dtype=torch.bfloat16)
    v8b1 = torch.empty((n_sel // 4, 8, 512), device=dev, dtype=torch.bfloat16)

    norm_flat = final_bf.reshape(n, 512)
    _fused_prep_r76_p50_kernel[(n_sel // 2,)](
        xL, norm_flat, lm_head_t, y, target_z, b1.contiguous(), b2.contiguous(),
        mids[6].contiguous(), mids[7].contiguous(), mu.contiguous(), nu.contiguous(), step_t,
        meta, step6, step7, sq6, sq7, v8m, v8b0, v8b1, sel_tok,
        xL.stride(0), norm_flat.stride(0), lm_head_t.stride(0),
        chain_sigma * (512.0 ** -0.5), chain_sigma * 1.0e-6, 2,
        num_warps=4, enable_fp_fusion=False,
    )

    c6 = torch.empty((n_sel, 512), device=dev, dtype=torch.bfloat16)
    c7 = torch.empty((n_sel, 512), device=dev, dtype=torch.bfloat16)
    _r76_fused_gluon_kernel_r32_p50[(n_sel,)](
        wa_f8, wb_f8, fb_f8, sc8, r6_idx64, c6_val64, lam_r[7], r7_idx64, c7_val64, msq, c6, c7,
        step6, step7, packed67[0], sq6, packed67[1], sq7,
        v8m, v8b0, v8b1, meta, axis, sel_tok, num_warps=4, maxnreg=168, enable_fp_fusion=True,
    )
    return c6, c7


def compute_telescopic_credits(
    mids, hiddens, wide_bf, streams, x0, final_bf, lm_head_f32, y, target_z, moments,
    lam_r, lam_0, g_top, step_t, grad_lam_r, grad_lam_0, delta_scale=DELTA_SCALE,
    pre_static=None, pre_routes=None, skip3: bool = False,
):
    c6, c7 = compute_r76_roots(
        mids, hiddens, wide_bf, streams[7], final_bf, lm_head_f32, y, target_z, moments,
        lam_r, step_t, pre_static=pre_static, pre_routes=pre_routes,
    )
    return _pack_r76_fused(
        c6, c7, g_top, lam_r, lam_0, x0, streams, grad_lam_r, grad_lam_0, delta_scale=delta_scale, step_t=step_t, skip3=skip3,
    )
