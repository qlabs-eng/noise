"""The Cut's query credits on the sampled positions (depth_queries.plan) as a Gluon (Hopper) kernel: each raw query
coordinate's degree-2 moment response (moment_kernels), weighted by the position's inverse inclusion probability."""
import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import (
    async_copy as cp, fence_async_shared, mbarrier, warpgroup_mma, warpgroup_mma_wait)
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor
import depth_queries
from fixed_attention import _load_pair
from moment_kernels import _pair_halves, _query_tile_sums
from visit_chain import _bf16

LOG2E = gl.constexpr(1.4426950408889634)


@gluon.jit
def _sample_queries_kernel(Q, Hub, k_desc, v_desc, Raw, Sq, Cos, Sin, Lse, HubOut, Steps, Out,
                          OutMap, OUT_LAYER, OUT_TOKEN, Positions, Owners, Weights,
                          T: gl.constexpr, WINDOW: gl.constexpr, BS: gl.constexpr, STAGES: gl.constexpr,
                          OUT_H: gl.constexpr):
    """One program per 64 sampled queries of one head (Positions; Owners packs the head's row and the first and last
    64-position group the tile spans): their moment sums over the 64-key tiles their windows reach, then each raw
    coordinate's response, rounded to bf16, times Weights."""
    BM: gl.constexpr = 64
    tile = gl.num_programs(0) - 1 - gl.program_id(0)
    metadata = gl.load(Owners + tile)
    row = metadata >> 12
    first_group = (metadata >> 6) & 63
    last_group = metadata & 63
    base = row * T

    q_smem_lay: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BM, 64], gl.bfloat16)
    xy_smem_lay: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BS, 32], gl.bfloat16)
    a_smem_lay: gl.constexpr = gl.NVMMASharedLayout.get_default_for([BM, BS], gl.bfloat16)

    qsm = gl.allocate_shared_memory(gl.bfloat16, [BM, 64], q_smem_lay)
    hsm = gl.allocate_shared_memory(gl.bfloat16, [BM, 64], q_smem_lay)
    ksm = gl.allocate_shared_memory(gl.bfloat16, [STAGES, BS, 64], k_desc.layout)
    vsm = gl.allocate_shared_memory(gl.bfloat16, [STAGES, BS, 64], v_desc.layout)
    k2sm = gl.allocate_shared_memory(gl.bfloat16, [BS, 64], k_desc.layout)
    xysm = gl.allocate_shared_memory(gl.bfloat16, [BS, 32], xy_smem_lay)
    asm = gl.allocate_shared_memory(gl.bfloat16, [4, BM, BS], a_smem_lay)
    bar = gl.allocate_shared_memory(gl.int64, [STAGES, 1], mbarrier.MBarrierLayout())
    for i in gl.static_range(STAGES):
        mbarrier.init(bar.index(i), count=1)

    start = gl.maximum(first_group * 64 - WINDOW, 0) // BS
    last = ((last_group + 1) * 64 - 1) // BS + 1
    for i in gl.static_range(STAGES - 1):
        _load_pair(k_desc, v_desc, bar, ksm, vsm, i, base + (start + i) * BS, start + i < last, BS)

    g_lay: gl.constexpr = gl.BlockedLayout([1, 8], [4, 8], [8, 1], [1, 0])
    gc = gl.arange(0, 64, gl.SliceLayout(0, g_lay))
    sel_g = gl.load(Positions + tile * BM + gl.arange(0, BM, gl.SliceLayout(1, g_lay)))
    cp.async_copy_global_to_shared(qsm, Q + (base + sel_g[:, None]).to(gl.int64) * 64 + gc[None, :])
    cp.async_copy_global_to_shared(hsm, Hub + (base + sel_g[:, None]).to(gl.int64) * 64 + gc[None, :])
    cp.commit_group()

    mma_s: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 2],
                                                    instr_shape=[16, BS // 2, 16])
    mma_f: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 2],
                                                    instr_shape=[16, 32, 16])
    mma_x: gl.constexpr = gl.NVMMADistributedLayout(version=[3, 0], warps_per_cta=[4, 2],
                                                    instr_shape=[16, 16, 16])
    pair_lay: gl.constexpr = gl.BlockedLayout([1, 2], [4, 8], [8, 1], [1, 0])

    offs_s = gl.load(Positions + tile * BM + gl.arange(0, BM, gl.SliceLayout(1, mma_s)))
    s_min = first_group * 64
    s_max = (last_group + 1) * 64 - 1
    lse = gl.load(Lse + row * T + offs_s)
    hub_out = gl.load(HubOut + row * T + offs_s)
    k_cols = gl.arange(0, BS, gl.SliceLayout(0, mma_s))

    n1 = gl.zeros([BM, 64], gl.float32, mma_f)
    n2 = gl.zeros([BM, 64], gl.float32, mma_f)
    l2 = gl.zeros([BM, 64], gl.float32, mma_f)
    d1 = gl.zeros([BM, 64], gl.float32, mma_f)
    d2 = gl.zeros([BM, 64], gl.float32, mma_f)
    m2 = gl.zeros([BM, 64], gl.float32, mma_f)
    nxy = gl.zeros([BM, 32], gl.float32, mma_x)
    dxy = gl.zeros([BM, 32], gl.float32, mma_x)
    zero_s = gl.zeros([BM, BS], gl.float32, mma_s)

    cp.wait_group(0)
    fence_async_shared()
    gl.thread_barrier()

    n = 0
    for it in range(start, last):
        slot = n % STAGES
        gl.thread_barrier()
        nxt = it + STAGES - 1
        _load_pair(k_desc, v_desc, bar, ksm, vsm, (n + STAGES - 1) % STAGES, base + nxt * BS, nxt < last, BS)
        mbarrier.wait(bar.index(slot), (n // STAGES) & 1)
        ktile = ksm.index(slot)
        logits = warpgroup_mma(qsm, ktile.permute((1, 0)), zero_s, use_acc=False, is_async=True)
        score = warpgroup_mma(hsm, vsm.index(slot).permute((1, 0)), zero_s, use_acc=False, is_async=True)
        klin = ktile.load(pair_lay).to(gl.float32)
        kx_t, ky_t = gl.split(gl.permute(gl.reshape(klin, [BS, 2, 32]), (0, 2, 1)))
        k2sm.store(_bf16(klin * klin))
        xysm.store(_bf16(kx_t * ky_t))
        logits, score = warpgroup_mma_wait(0, deps=[logits, score])

        logits = logits * 0.125
        c = score - hub_out[:, None]
        edge = (it * BS + BS - 1 > s_min) | (s_max - it * BS > WINDOW)
        if edge:
            lag = offs_s[:, None] - (it * BS + k_cols)[None, :]
            a = gl.where((lag >= 0) & (lag <= WINDOW), gl.exp2((logits - lse[:, None]) * LOG2E), 0.0)
        else:
            a = gl.exp2((logits - lse[:, None]) * LOG2E)
        n1, n2, nxy, d1, d2, dxy, l2, m2 = _query_tile_sums(
            a, c, logits, asm, ktile, k2sm, xysm, n1, n2, nxy, d1, d2, dxy, l2, m2)
        n += 1

    for i in gl.static_range(STAGES):
        mbarrier.invalidate(bar.index(i))

    out_l: gl.constexpr = gl.BlockedLayout([1, 1], [4, 8], [8, 1], [1, 0])
    nx0, ny0 = _pair_halves(n1 * 0.125, BM, pair_lay, out_l)
    nx1, ny1 = _pair_halves(n2 * 0.015625, BM, pair_lay, out_l)
    lx0, ly0 = _pair_halves(l2 * 0.125, BM, pair_lay, out_l)
    dx0, dy0 = _pair_halves(d1 * 0.125, BM, pair_lay, out_l)
    dx1, dy1 = _pair_halves(d2 * 0.015625, BM, pair_lay, out_l)
    mx0, my0 = _pair_halves(m2 * 0.125, BM, pair_lay, out_l)
    nxy_o = gl.convert_layout(nxy * 0.015625, out_l)
    dxy_o = gl.convert_layout(dxy * 0.015625, out_l)

    qx_q, qy_q = _pair_halves(qsm.load(pair_lay).to(gl.float32), BM, pair_lay, out_l)
    s1n = gl.sum(qx_q * nx0 + qy_q * ny0, 1)
    s2n = gl.sum(qx_q * lx0 + qy_q * ly0, 1)
    s1d = gl.sum(qx_q * dx0 + qy_q * dy0, 1)
    s2d = gl.sum(qx_q * mx0 + qy_q * my0, 1)

    idx_o = tile * BM + gl.arange(0, BM, gl.SliceLayout(1, out_l))
    offs_so = gl.load(Positions + idx_o)
    factors = gl.load(Weights + idx_o)
    layer = gl.load(OutMap + row // OUT_H)
    start_out = layer.to(gl.int64) * OUT_LAYER + (row % OUT_H) * 64
    j = gl.arange(0, 32, gl.SliceLayout(0, out_l))
    for half in gl.static_range(2):
        d = half * 32 + j
        raw_j = gl.load(Raw + (row * T + offs_so)[:, None] * 64 + d[None, :]).to(gl.float32)
        sq = gl.load(Sq + row * T + offs_so)[:, None]
        steps = gl.load(Steps + row * T + offs_so)[:, None]
        change = (2.0 * steps * raw_j + steps * steps) / 64.0 / (sq / 64.0 + 1e-6)
        root = gl.sqrt(1.0 + change)
        ca = -change / (root * (1.0 + root))
        cb = steps * gl.rsqrt(sq / 64.0 + 1e-6) * (1.0 + ca)
        cs = gl.load(Cos + offs_so[:, None] * 32 + j[None, :])
        sn = gl.load(Sin + offs_so[:, None] * 32 + j[None, :])
        if half == 0:
            bu, bw = cb * cs, -cb * sn
        else:
            bu, bw = cb * sn, cb * cs
        zn = (nx0 * bu + ny0 * bw + 0.5 * (nx1 * bu * bu + ny1 * bw * bw) + nxy_o * bu * bw
              + ca * (lx0 * bu + ly0 * bw) + s1n[:, None] * ca + s2n[:, None] * (0.5 * ca * ca))
        zd = (dx0 * bu + dy0 * bw + 0.5 * (dx1 * bu * bu + dy1 * bw * bw) + dxy_o * bu * bw
              + ca * (mx0 * bu + my0 * bw) + s1d[:, None] * ca + s2d[:, None] * (0.5 * ca * ca))
        z = zn / (1.0 + zd) / steps
        val = z.to(gl.bfloat16).to(gl.float32) * factors[:, None]
        gl.store(Out + start_out + offs_so[:, None].to(gl.int64) * OUT_TOKEN + d[None, :], val.to(gl.bfloat16))


@triton.jit
def _clear_queries(Qkv, FROZEN: tl.constexpr, TOKENS: tl.constexpr, W: tl.constexpr, BT: tl.constexpr):
    layer = tl.program_id(0) + FROZEN
    tok = tl.program_id(1) * BT + tl.arange(0, BT)
    col = tl.arange(0, W)
    off = (layer.to(tl.int64) * TOKENS + tok[:, None]) * (2 * W) + col[None, :]
    tl.store(Qkv + off, tl.zeros((BT, W), dtype=tl.bfloat16), tok[:, None] < TOKENS)


def clear_queries(qkv: torch.Tensor, frozen: int) -> None:
    """Zero the query half (columns [0, w)) of the (layers, tokens, 2 w) credit buffer for the layers from frozen on."""
    layers, tokens, two_w = qkv.shape
    w = two_w // 2
    bt = 16
    _clear_queries[(layers - frozen, triton.cdiv(tokens, bt))](qkv, frozen, tokens, w, bt, num_warps=4)


def sample_query_scores_into(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, hub: torch.Tensor, raw: torch.Tensor,
                            sq: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                            lse: torch.Tensor, hub_out: torch.Tensor, steps: torch.Tensor, out: torch.Tensor,
                            seeds: torch.Tensor, strength: torch.Tensor, layers: torch.Tensor, window: int,
                            *, draw_labels, depth) -> None:
    rows, t, d = q.shape
    heads = out.shape[-1] // d
    batch_rows, low, high, panel = depth
    owner, positions, inverse = depth_queries.plan(
        strength, sq, seeds, layers, heads, batch_rows, low, high, panel, center=hub_out,
        labels=draw_labels)
    bs, stages = 64, 2
    kl = gl.NVMMASharedLayout.get_default_for([bs, 64], gl.bfloat16)
    kd = TensorDescriptor.from_tensor(k.view(rows * t, 64), [bs, 64], kl)
    vd = TensorDescriptor.from_tensor(v.view(rows * t, 64), [bs, 64], kl)
    _sample_queries_kernel[(owner.numel(),)](
        q, hub, kd, vd, raw, sq, cos, sin, lse, hub_out, steps,
        out, layers, out.stride(0), out.stride(1), positions, owner, inverse,
        T=t, WINDOW=min(window, t), BS=bs, STAGES=stages, OUT_H=heads, num_warps=8)
