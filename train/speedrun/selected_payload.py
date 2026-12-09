"""Compact Root-4 row gather and frame projection helper.
Also emits OutBlock5 (fp32) directly from the Block5 load so visit_gluon_root overlaps on route_stream."""
import torch
import triton
import triton.language as tl

EPS = torch.finfo(torch.float32).eps


@triton.jit
def _compact_gather_pack_kernel(
    Index, Mid4, Mid5, Block5, Ctrl, R6, C6, R7, C7, Step4, Base, Y, B1, B2, MDiag,
    OutMid5, OutBlock5, OutCtrl, OutPackBF16, OutSq4, OutR6, OutC6, OutR7, OutC7,
    OutStep4, OutBase, OutY, OutB1, OutB2, OutMDiag,
    N: tl.constexpr,
):
    t = tl.program_id(0).to(tl.int64)
    src = tl.load(Index + t).to(tl.int64)
    col512 = tl.arange(0, 512)
    m4 = tl.load(Mid4 + src * 512 + col512, eviction_policy='evict_first').to(tl.float32)
    tl.store(OutSq4 + t, tl.sum(m4 * m4, 0))
    tl.store(OutPackBF16 + t * 512 + col512, m4.to(tl.bfloat16))
    b5 = tl.load(Block5 + src * 512 + col512, eviction_policy='evict_first')
    tl.store(OutBlock5 + t * 512 + col512, b5.to(tl.float32))
    tl.store(OutPackBF16 + (N + t) * 512 + col512, b5.to(tl.bfloat16))
    ct = tl.load(Ctrl + src * 512 + col512, eviction_policy='evict_first')
    tl.store(OutCtrl + t * 512 + col512, ct)
    tl.store(OutPackBF16 + (2 * N + t) * 512 + col512, ct.to(tl.bfloat16))
    m5 = tl.load(Mid5 + src * 512 + col512, eviction_policy='evict_first')
    tl.store(OutMid5 + t * 512 + col512, m5)
    col64 = tl.arange(0, 64)
    tl.store(OutR6 + t * 64 + col64, tl.load(R6 + src * 64 + col64))
    tl.store(OutC6 + t * 64 + col64, tl.load(C6 + src * 64 + col64))
    tl.store(OutR7 + t * 64 + col64, tl.load(R7 + src * 64 + col64))
    tl.store(OutC7 + t * 64 + col64, tl.load(C7 + src * 64 + col64))
    tl.store(OutStep4 + t, tl.load(Step4 + src))
    tl.store(OutY + t, tl.load(Y + src))
    tl.store(OutB1 + t, tl.load(B1 + src))
    tl.store(OutB2 + t, tl.load(B2 + src))
    tl.store(OutMDiag + t, tl.load(MDiag + src))
    for k in tl.static_range(3):
        tl.store(OutBase + t * 3 + k, tl.load(Base + src * 3 + k))


@triton.jit
def _norm_inverses_from_sq_xh_kernel(Sq4, XH4, Steps, Inv0, Inv, N: tl.constexpr, P: tl.constexpr,
                                     EPS_: tl.constexpr, BR: tl.constexpr):
    row = tl.program_id(0) * BR + tl.arange(0, BR)
    r_ok = row < N
    sq = tl.load(Sq4 + row, r_ok, 0.0)
    step = tl.load(Steps + row, r_ok, 0.0)
    inv0 = tl.rsqrt(sq * (1.0 / 512.0) + EPS_)
    tl.store(Inv0 + row, inv0, r_ok)
    colp = tl.arange(0, P)
    xh = tl.load(XH4 + row[:, None] * P + colp[None, :], r_ok[:, None], 0.0).to(tl.float32)
    inv = tl.rsqrt((sq[:, None] + (2.0 * step[:, None]) * xh + (step * step * 512.0)[:, None]) * (1.0 / 512.0) + EPS_)
    tl.store(Inv + row[:, None] * P + colp[None, :], inv, r_ok[:, None])


def gather_and_project_root4(mids, block5, routes, step4, base, y, moments, control_all, take_all, frame_bf16):
    """Gather Root 4's compact selected payload (including block5_x) and compute [r4_xh4, r4_xh5, r4_ctrl_h]."""
    ns = take_all.numel()
    dev = take_all.device
    pm5 = torch.empty((ns, 512), device=dev, dtype=mids[5].dtype)
    block5_sel = torch.empty((ns, 512), device=dev, dtype=torch.float32)
    control_sel = torch.empty((ns, 512), device=dev, dtype=control_all.dtype)
    pack_bf16 = torch.empty((3 * ns, 512), device=dev, dtype=torch.bfloat16)
    sq4 = torch.empty((ns,), device=dev, dtype=torch.float32)
    r6 = torch.empty((ns, 64), device=dev, dtype=routes[6][0].dtype)
    c6 = torch.empty((ns, 64), device=dev, dtype=routes[6][1].dtype)
    r7 = torch.empty((ns, 64), device=dev, dtype=routes[7][0].dtype)
    c7 = torch.empty((ns, 64), device=dev, dtype=routes[7][1].dtype)
    steps = torch.empty((ns, 1), device=dev, dtype=step4.dtype)
    picked_base = torch.empty((ns, 3), device=dev, dtype=base.dtype)
    picked_y = torch.empty((ns,), device=dev, dtype=y.dtype)
    pb1 = torch.empty((ns,), device=dev, dtype=moments[0].dtype)
    pb2 = torch.empty((ns,), device=dev, dtype=moments[1].dtype)
    pmd = torch.empty((ns,), device=dev, dtype=moments[4].dtype)
    _compact_gather_pack_kernel[(ns,)](
        take_all, mids[4], mids[5], block5, control_all,
        routes[6][0], routes[6][1], routes[7][0], routes[7][1],
        step4.reshape(-1), base, y, moments[0], moments[1], moments[4],
        pm5, block5_sel, control_sel, pack_bf16, sq4, r6, c6, r7, c7,
        steps.reshape(-1), picked_base, picked_y, pb1, pb2, pmd,
        N=ns, num_warps=4)
    xh_all = torch.mm(pack_bf16, frame_bf16.T, out_dtype=torch.float32).view(3, ns, 64)
    r4_xh4, r4_xh5, r4_ctrl_h = xh_all[0], xh_all[1], xh_all[2]
    r4_inv0 = torch.empty((ns, 1), device=dev, dtype=torch.float32)
    r4_inv = torch.empty((ns, 64), device=dev, dtype=torch.float32)
    _norm_inverses_from_sq_xh_kernel[(triton.cdiv(ns, 8),)](
        sq4, r4_xh4, steps.reshape(-1), r4_inv0, r4_inv, ns, 64, EPS, 8, num_warps=4, enable_fp_fusion=True)
    picked_mids = [None, None, None, None, None, pm5, None, None]
    picked_routes = [None, None, None, None, None, None, r6, r7]
    picked_clean = [None, None, None, None, None, None, c6, c7]
    picked_moments = (pb1, pb2, None, None, pmd)
    return (picked_mids, picked_routes, picked_clean, steps, picked_base, picked_y, picked_moments,
            control_sel, block5_sel, r4_xh4, r4_inv0, r4_inv, r4_xh5, r4_ctrl_h)
