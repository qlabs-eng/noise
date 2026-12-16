"""Cut query responses on the sampled positions. Each finite one-sided move changes a reconstructed rotated
coordinate before RMS normalization. Evaluate the degree-two softmax moment approximation at the move."""
import torch
import triton
import triton.language as tl
from triton.language.extra import libdevice
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor
from receiver_tiles import _quadratic_tail
from moment_kernels import (
    _moment_queries_madow_sN_0spill_k, _pair_dense_queries_madow_4w_0spill_k,
)


@triton.jit
def _madow_schedule_q456_k(
    BlockMass, Seeds, Layers, SelTile, SelCount,
    NT: tl.constexpr, WIN_TILES: tl.constexpr,
    ROWS: tl.constexpr, H: tl.constexpr,
    INV_TAU: tl.constexpr, PMIN: tl.constexpr,
    NEAR_EXTRA: tl.constexpr = 1, PPS_128: tl.constexpr = True, FORCE_EXACT: tl.constexpr = False,
    TAIL_START: tl.constexpr = 0, TAIL_KEEP: tl.constexpr = 8,
):
    """Quantized 2D Tile-Frobenius Madow Systematic PPS over causal far key tiles for Cut B4/B5 Q."""
    row = tl.program_id(0)
    if TAIL_KEEP < H:
        if row >= TAIL_START:
            loc = row - TAIL_START
            row = TAIL_START + (loc // TAIL_KEEP) * H + (loc % TAIL_KEEP)
    t_q = tl.program_id(1)
    NT_Q: tl.constexpr = (NT // 2) if PPS_128 else NT
    cta = row * NT_Q + t_q
    layer_row = tl.load(Layers + row // H)
    inv_tau = INV_TAU
    pmin_l = PMIN
    k = tl.arange(0, NT)
    if PPS_128:
        q0 = 2 * t_q
        q1 = q0 + 1
        first0 = tl.maximum(0, q0 - WIN_TILES)
        first1 = tl.maximum(0, q1 - WIN_TILES)
        last_k = q1 + 1
        near_start = tl.maximum(first0, q0 - NEAR_EXTRA)
        active = (k >= first0) & (k < last_k)
        near = active & (k >= near_start)
        far = active & ~near
        if FORCE_EXACT:
            chosen = active
            inv_p = tl.where(active, 1.0, 0.0)
        else:
            e0 = tl.load(BlockMass + ((row * NT + q0).to(tl.int64) * NT + k), mask=far & (k >= first0), other=0.0).to(tl.float32)
            e1 = tl.load(BlockMass + ((row * NT + q1).to(tl.int64) * NT + k), mask=far & (k >= first1), other=0.0).to(tl.float32)
            energy = tl.sqrt(0.5 * (e0 * e0 + e1 * e1))
            p = tl.minimum(1.0, tl.maximum(pmin_l, energy * inv_tau))
            grid: tl.constexpr = 65536
            tickets = (p * grid + 0.5).to(tl.int32)
            tickets = tl.where(near, grid, tl.where(far, tickets, 0))
            seed = tl.load(Seeds + layer_row).to(tl.uint32)
            hz = (row.to(tl.uint32) * 0x1E35A7BD + t_q.to(tl.uint32) * 0x4BBF3D15
                  + seed * 0x2C1B3C6D + 0x517CC1B7).to(tl.uint32)
            hz = (hz ^ (hz >> 16)) * 0x2C1B3C6D
            hz = (hz ^ (hz >> 12)) * 0x297A2D39
            shift = ((hz ^ (hz >> 16)) & (grid - 1)).to(tl.int32)
            end = tl.cumsum(tickets, axis=0) + shift
            chosen = (end >> 16) > ((end - tickets) >> 16)
            inv_p = grid / tl.maximum(tickets, 1).to(tl.float32)
    else:
        first0 = tl.maximum(0, t_q - WIN_TILES)
        last_k = t_q + 1
        near_start = tl.maximum(first0, t_q - NEAR_EXTRA)
        active = (k >= first0) & (k < last_k)
        near = active & (k >= near_start)
        far = active & ~near
        if FORCE_EXACT:
            chosen = active
            inv_p = tl.where(active, 1.0, 0.0)
        else:
            energy = tl.load(BlockMass + ((row * NT + t_q).to(tl.int64) * NT + k), mask=far, other=0.0).to(tl.float32)
            p = tl.minimum(1.0, tl.maximum(pmin_l, energy * inv_tau))
            grid: tl.constexpr = 65536
            tickets = (p * grid + 0.5).to(tl.int32)
            tickets = tl.where(near, grid, tl.where(far, tickets, 0))
            seed = tl.load(Seeds + layer_row).to(tl.uint32)
            hz = (row.to(tl.uint32) * 0x1E35A7BD + t_q.to(tl.uint32) * 0x4BBF3D15
                  + seed * 0x2C1B3C6D + 0x517CC1B7).to(tl.uint32)
            hz = (hz ^ (hz >> 16)) * 0x2C1B3C6D
            hz = (hz ^ (hz >> 12)) * 0x297A2D39
            shift = ((hz ^ (hz >> 16)) & (grid - 1)).to(tl.int32)
            end = tl.cumsum(tickets, axis=0) + shift
            chosen = (end >> 16) > ((end - tickets) >> 16)
            inv_p = grid / tl.maximum(tickets, 1).to(tl.float32)
    positions = tl.cumsum(chosen.to(tl.int32), axis=0)
    order = _quadratic_tail(positions, tl.load(Seeds), cta)
    dst = cta.to(tl.int64) * NT + order - 1
    # Inverse probabilities lie in [1, 16], so their FP32 bit distance
    # from 1 fits 26 bits. Keep all those bits and the 5-bit tile number.
    tl.static_assert(NT <= 32)
    inv_bits = inv_p.to(tl.int32, bitcast=True) - 0x3f800000
    visit = (inv_bits << 5) | k
    tl.store(SelTile + dst, visit, mask=chosen)
    tl.store(SelCount + cta, tl.max(positions, axis=0))


@triton.jit
def _cut_pps_select_b7_g4_k(HubSq, Concentration, InvScale, Seeds, Layers, SelPos, SelHT, DropPos,
                            T: tl.constexpr, H: tl.constexpr, GROUPS: tl.constexpr, FLOOR_MIX: tl.constexpr):
    p0_id = tl.program_id(0)
    tile = tl.program_id(1)
    item = p0_id // GROUPS
    gp = p0_id % GROUPS
    head0 = item * H + gp * 4
    offs = tl.arange(0, 128)
    pos = tile * 128 + offs
    b0 = head0.to(tl.int64) * T + pos
    hsq = (tl.load(HubSq + b0)
           + tl.load(HubSq + b0 + T)
           + tl.load(HubSq + b0 + 2 * T)
           + tl.load(HubSq + b0 + 3 * T))
    r = tl.sqrt(hsq + 1.0e-24)
    if Concentration is not None:
        r = r * tl.load(InvScale + b0) * tl.sqrt(tl.load(Concentration + b0) + 1.0e-24)
    mean_r = tl.sum(r, axis=0) * (1.0 / 128.0)
    safe_r = tl.where(mean_r > 1.0e-20, r / tl.maximum(mean_r, 1.0e-20), 1.0)
    s = (1.0 - FLOOR_MIX) * safe_r + FLOOR_MIX
    c = 0.5
    for _ in tl.static_range(8):
        pi = tl.minimum(1.0, c * s)
        rem = 64.0 - tl.sum(pi, axis=0)
        free_s = tl.sum(tl.where(pi < 1.0, s, 0.0), axis=0)
        c = tl.where(free_s > 1.0e-12, c + rem / tl.maximum(free_s, 1.0e-12), c)
    pi = tl.minimum(1.0, c * s)
    w = tl.minimum(32768, tl.maximum(1, libdevice.ceil(pi * 32768.0).to(tl.int32)))
    tot = tl.sum(w, axis=0)
    cdf = tl.cumsum(w, axis=0)
    prev = cdf - w
    seed = tl.load(Seeds + tl.load(Layers + item))
    h = (p0_id.to(tl.uint32) * 0x1E35A7BD + tile.to(tl.uint32) * 0x4BBF3D15
         + seed.to(tl.uint32) * 0x2C1B3C6D + 0x9E3779B9).to(tl.uint32)
    h = (h ^ (h >> 16)) * 0x2C1B3C6D
    h = (h ^ (h >> 12)) * 0x297A2D39
    h = h ^ (h >> 16)
    u = ((h.to(tl.uint64) * tot.to(tl.uint64)) >> 32).to(tl.int32)
    off = tot - 1 - u
    sel = (64 * cdf + off) // tot - (64 * prev + off) // tot
    ht = tot.to(tl.float32) / (64.0 * w.to(tl.float32))
    sel_slot = tl.cumsum(sel, axis=0) - 1
    drop_slot = tl.cumsum(1 - sel, axis=0) - 1
    out_base = p0_id.to(tl.int64) * (T // 2) + tile * 64
    tl.store(SelPos + out_base + sel_slot, pos, mask=(sel == 1))
    tl.store(SelHT + out_base + sel_slot, ht, mask=(sel == 1))
    tl.store(DropPos + out_base + drop_slot, pos, mask=(sel == 0))


@triton.jit
def _madow_schedule_q7_k(
    BlockMass7, Seeds, Layers, SelTile, SelCount,
    NT: tl.constexpr, WIN_TILES: tl.constexpr,
    INV_TAU_7: tl.constexpr, PMIN_7: tl.constexpr,
    NEAR_EXTRA: tl.constexpr = 1, PPS_128: tl.constexpr = False, FORCE_EXACT: tl.constexpr = False, GROUPS: tl.constexpr = 3,
):
    """Exact quantized 2D Tile-Frobenius Madow Systematic PPS over causal far key tiles for Cut B7 Q."""
    p0_id = tl.program_id(0)
    tile = tl.program_id(1)
    NT_Q: tl.constexpr = (NT // 2) if PPS_128 else NT
    item = p0_id // GROUPS
    cta = p0_id * NT_Q + tile
    layer_row = tl.load(Layers + item)
    k = tl.arange(0, NT)
    if PPS_128:
        q0 = 2 * tile
        q1 = q0 + 1
        first0 = tl.maximum(0, q0 - WIN_TILES)
        first1 = tl.maximum(0, q1 - WIN_TILES)
        last_k = q1 + 1
        near_start = tl.maximum(first0, q0 - NEAR_EXTRA)
        active = (k >= first0) & (k < last_k)
        near = active & (k >= near_start)
        far = active & ~near
        if FORCE_EXACT:
            chosen = active
            inv_p = tl.where(active, 1.0, 0.0)
        else:
            e0 = tl.load(BlockMass7 + ((p0_id * NT + q0).to(tl.int64) * NT + k), mask=far & (k >= first0), other=0.0).to(tl.float32)
            e1 = tl.load(BlockMass7 + ((p0_id * NT + q1).to(tl.int64) * NT + k), mask=far & (k >= first1), other=0.0).to(tl.float32)
            energy = tl.sqrt(0.5 * (e0 * e0 + e1 * e1))
            p = tl.minimum(1.0, tl.maximum(PMIN_7, energy * INV_TAU_7))
            grid: tl.constexpr = 65536
            tickets = (p * grid + 0.5).to(tl.int32)
            tickets = tl.where(near, grid, tl.where(far, tickets, 0))
            seed = tl.load(Seeds + layer_row).to(tl.uint32)
            hz = (p0_id.to(tl.uint32) * 0x1E35A7BD + tile.to(tl.uint32) * 0x4BBF3D15
                  + seed * 0x2C1B3C6D + 0x6C8E9CF5).to(tl.uint32)
            hz = (hz ^ (hz >> 16)) * 0x2C1B3C6D
            hz = (hz ^ (hz >> 12)) * 0x297A2D39
            shift = ((hz ^ (hz >> 16)) & (grid - 1)).to(tl.int32)
            end = tl.cumsum(tickets, axis=0) + shift
            chosen = (end >> 16) > ((end - tickets) >> 16)
            inv_p = grid / tl.maximum(tickets, 1).to(tl.float32)
    else:
        first_k = tl.maximum(0, tile - WIN_TILES)
        last_k = tile + 1
        near_start = tl.maximum(first_k, tile - NEAR_EXTRA)
        active = (k >= first_k) & (k < last_k)
        near = active & (k >= near_start)
        far = active & ~near
        if FORCE_EXACT:
            chosen = active
            inv_p = tl.where(active, 1.0, 0.0)
        else:
            energy = tl.load(BlockMass7 + ((p0_id * NT + tile).to(tl.int64) * NT + k), mask=far, other=0.0).to(tl.float32)
            p = tl.minimum(1.0, tl.maximum(PMIN_7, energy * INV_TAU_7))
            grid: tl.constexpr = 65536
            tickets = (p * grid + 0.5).to(tl.int32)
            tickets = tl.where(near, grid, tl.where(far, tickets, 0))
            seed = tl.load(Seeds + layer_row).to(tl.uint32)
            hz = (p0_id.to(tl.uint32) * 0x1E35A7BD + tile.to(tl.uint32) * 0x4BBF3D15
                  + seed * 0x2C1B3C6D + 0x6C8E9CF5).to(tl.uint32)
            hz = (hz ^ (hz >> 16)) * 0x2C1B3C6D
            hz = (hz ^ (hz >> 12)) * 0x297A2D39
            shift = ((hz ^ (hz >> 16)) & (grid - 1)).to(tl.int32)
            end = tl.cumsum(tickets, axis=0) + shift
            chosen = (end >> 16) > ((end - tickets) >> 16)
            inv_p = grid / tl.maximum(tickets, 1).to(tl.float32)
    positions = tl.cumsum(chosen.to(tl.int32), axis=0)
    order = _quadratic_tail(positions, tl.load(Seeds), cta)
    dst = cta.to(tl.int64) * NT + order - 1
    # Inverse probabilities lie in [1, 16], so their FP32 bit distance
    # from 1 fits 26 bits. Keep all those bits and the 5-bit tile number.
    tl.static_assert(NT <= 32)
    inv_bits = inv_p.to(tl.int32, bitcast=True) - 0x3f800000
    visit = (inv_bits << 5) | k
    tl.store(SelTile + dst, visit, mask=chosen)
    tl.store(SelCount + cta, tl.max(positions, axis=0))


def sample_query_scores_madow_into(
    q, k, v, hub, inv_scale, cos, sin, lse, hub_out, out,
    seeds, layers, window, batch_rows, block_mass,
    *, hub_sq=None, pps_128=True, floor_mix=0.10,
    tau=1.0 / 20.0, pmin=1.0 / 16.0, near_extra=1,
    force_exact=False, precomputed_pps=None, return_counts=False, tail_keep=8,
):
    rows, t, d = q.shape
    heads = out.shape[-1] // d
    bs = 64
    nt = t // bs
    nt_q = (t // 128) if pps_128 else (t // 64)
    eff_win = min(window, t)
    tail_start = rows - batch_rows * heads
    n_cta_r = rows - batch_rows * (heads - tail_keep)
    kl = gl.NVMMASharedLayout.get_default_for([bs, 64], gl.bfloat16)
    kd = TensorDescriptor.from_tensor(k.view(rows * t, 64), [bs, 64], kl)
    vd = TensorDescriptor.from_tensor(v.view(rows * t, 64), [bs, 64], kl)
    sel_tile = torch.empty((rows * nt_q, nt), dtype=torch.int32, device=k.device)
    sel_cnt = torch.empty((rows * nt_q,), dtype=torch.int32, device=k.device)
    _madow_schedule_q456_k[(n_cta_r, nt_q)](
        block_mass, seeds, layers, sel_tile, sel_cnt,
        NT=nt, WIN_TILES=eff_win // 64, ROWS=batch_rows, H=heads,
        INV_TAU=1.0 / tau, PMIN=pmin,
        NEAR_EXTRA=near_extra, PPS_128=pps_128, FORCE_EXACT=force_exact,
        TAIL_START=tail_start, TAIL_KEEP=tail_keep, num_warps=1,
    )
    assert not pps_128
    sel_pos = sel_ht = drop_pos = sel_cnt
    _stg_q = 4 if t >= 2048 else 3
    _moment_queries_madow_sN_0spill_k[(n_cta_r, nt_q)](
        q, hub, kd, vd, inv_scale, cos, sin, lse, hub_out, out, seeds,
        B=batch_rows, H=heads, T=t, BM=64, BS=bs, STAGES=_stg_q,
        OutMap=layers, OUT_LAYER=out.stride(0), OUT_TOKEN=out.stride(1),
        WINDOW=eff_win,
        IdPos=sel_pos, IdHT=sel_ht, DropPos=drop_pos,
        SelTile=sel_tile, SelCount=sel_cnt,
        PPS_128=pps_128, TAIL_START=tail_start, TAIL_KEEP=tail_keep, num_warps=4, enable_fp_fusion=True,
    )
    if return_counts:
        return sel_cnt


def pair_query_scores_madow_into(
    q, k, v, hub, inv_scale, cos, sin, lse, hub_out, out,
    seeds, layers, window, batch_rows, block_mass7,
    *, hub_sq=None, concentration=None, pps_128=False, floor_mix=0.10,
    tau7=1.0 / 32.0, pmin7=1.0 / 16.0, near_extra=1, force_exact=False, return_counts=False, b7_groups=3, b7_sym44=False,
):
    rows, t, d = q.shape
    heads = out.shape[-1] // d
    bs = 64
    nt = t // bs
    use_pps = bool(pps_128 and b7_sym44)
    nt_q = (t // 128) if use_pps else nt
    eff_win = min(window, t)
    n_grp = (rows // heads) * b7_groups
    kl = gl.NVMMASharedLayout.get_default_for([bs, 64], gl.bfloat16)
    kd = TensorDescriptor.from_tensor(k.view(rows * t, 64), [bs, 64], kl)
    vd = TensorDescriptor.from_tensor(v.view(rows * t, 64), [bs, 64], kl)
    sel_tile = torch.empty((n_grp * nt_q, nt), dtype=torch.int32, device=k.device)
    sel_cnt = torch.empty((n_grp * nt_q,), dtype=torch.int32, device=k.device)
    _madow_schedule_q7_k[(n_grp, nt_q)](
        block_mass7, seeds, layers, sel_tile, sel_cnt,
        NT=nt, WIN_TILES=eff_win // 64, INV_TAU_7=1.0 / tau7, PMIN_7=pmin7,
        NEAR_EXTRA=near_extra, PPS_128=use_pps, FORCE_EXACT=force_exact, GROUPS=b7_groups, num_warps=1,
    )
    if use_pps:
        sel_pos = torch.empty((n_grp, t // 2), dtype=torch.int32, device=k.device)
        sel_ht = torch.empty((n_grp, t // 2), dtype=torch.float32, device=k.device)
        drop_pos = torch.empty((n_grp, t // 2), dtype=torch.int32, device=k.device)
        _cut_pps_select_b7_g4_k[(n_grp, nt_q)](
            hub_sq, concentration, inv_scale, seeds, layers, sel_pos, sel_ht, drop_pos,
            T=t, H=heads, GROUPS=b7_groups, FLOOR_MIX=floor_mix, num_warps=1,
        )
    else:
        sel_pos = sel_ht = drop_pos = sel_cnt
    assert b7_sym44
    _pair_dense_queries_madow_4w_0spill_k[(n_grp, nt_q)](
        q, hub, kd, vd, inv_scale, cos, sin, lse, hub_out, out, seeds,
        B=batch_rows, H=heads, T=t, BM=64, BS=bs,
        OutMap=layers, OUT_LAYER=out.stride(0), OUT_TOKEN=out.stride(1),
        WINDOW=eff_win,
        SelTile=sel_tile, SelCount=sel_cnt,
        GROUPS=b7_groups,
        IdPos=sel_pos, IdHT=sel_ht, DropPos=drop_pos, PPS_128=use_pps,
        K_STAGES=2, V_STAGES=2, num_warps=4, enable_fp_fusion=True,
    )
    if return_counts:
        return sel_cnt





@triton.jit
def _unpack_cut_draws_k(
    Raw0, Raw1, Y,
    FramesOut, ReplayOut,
    DivOut, ProdScaleOut, LmScaleOut,
    ROWS: tl.constexpr, SPLIT2: tl.constexpr, WORDS: tl.constexpr,
    NTOK: tl.constexpr, WORLD: tl.constexpr,
):
    pid = tl.program_id(0)
    if pid == 0:
        col = tl.arange(0, 512)
        w_idx = col >> 4
        b_idx = col & 15
        for r in tl.static_range(ROWS):
            if SPLIT2 and (r == 1):
                word = tl.load(Raw1 + w_idx)
            else:
                word = tl.load(Raw0 + r * 32 + w_idx)
            bit = (word >> b_idx) & 1
            tl.store(FramesOut + r * 512 + col, tl.where(bit != 0, 1.0, -1.0))
    elif pid == 1:
        off0 = tl.arange(0, 512)
        if SPLIT2:
            tl.store(ReplayOut + off0, (tl.load(Raw1 + 128 + off0) & 0xFFFFFF).to(tl.int64))
        else:
            for start in tl.static_range(0, WORDS, 512):
                offset = start + off0
                active = offset < WORDS
                raw = tl.load(Raw0 + 32 * ROWS + 8 + offset, mask=active, other=0)
                tl.store(ReplayOut + offset, (raw & 0xFFFFFF).to(tl.int64), mask=active)
    else:
        acc = tl.zeros((1024,), dtype=tl.int32)
        c1024 = tl.arange(0, 1024)
        for o0 in tl.static_range(0, NTOK, 1024):
            acc += (tl.load(Y + o0 + c1024) != -1).to(tl.int32)
        cnt = tl.sum(acc, 0).to(tl.int64) * WORLD
        tl.store(DivOut, cnt)
        inv = 1.0 / cnt.to(tl.float32)
        tl.store(ProdScaleOut, inv)
        tl.store(LmScaleOut, inv * (1.0 / 64.0))


def unpack_cut_draws(raw0, raw1, y, rows: int, split2: bool, words: int, world: int):
    dev = raw0.device
    frames_t = torch.empty((rows, 512), dtype=torch.float32, device=dev)
    replay_draw = torch.empty((words,), dtype=torch.int64, device=dev)
    div_out = torch.empty((), dtype=torch.int64, device=dev)
    prod_scale = torch.empty((), dtype=torch.float32, device=dev)
    lm_scale = torch.empty((), dtype=torch.float32, device=dev)
    _unpack_cut_draws_k[(3,)](
        raw0, raw1, y.reshape(-1),
        frames_t, replay_draw,
        div_out, prod_scale, lm_scale,
        ROWS=rows, SPLIT2=split2, WORDS=words,
        NTOK=y.numel(), WORLD=world,
        num_warps=4,
    )
    return frames_t, replay_draw, div_out, prod_scale, lm_scale
