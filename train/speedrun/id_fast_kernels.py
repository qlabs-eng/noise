import math
import triton
import triton.language as tl

_L2B1, _L2B2 = math.log2(0.7), math.log2(0.98)


@triton.jit
def _id_adam_wte_k(
    Wte,
    WteG,
    Projected,
    MIX: tl.constexpr,
    M0,
    V0,
    St,
    INV_N: tl.constexpr,
    LRS: tl.constexpr,
    SH: tl.constexpr,
    WIDE: tl.constexpr,
    L2B1: tl.constexpr,
    L2B2: tl.constexpr,
    BR: tl.constexpr,
):
    off = (tl.program_id(0) * BR + tl.arange(0, BR))[:, None].to(tl.int64) * 512 + tl.arange(0, 512)[None, :]
    col = tl.arange(0, 512)
    st = tl.load(St).to(tl.float32)
    eff = st + 0.5 if WIDE else st
    t = st + 1.0
    c1, isc2 = 1.0 - tl.exp2(t * L2B1), tl.rsqrt(1.0 - tl.exp2(t * L2B2))
    sz = (1.8 * (0.85 + 0.15 * tl.minimum((255.0 - eff) * (1.0 / 90.0), 1.0)) * LRS) / c1
    g0 = tl.load(WteG + off,eviction_policy="evict_first").to(tl.float32)
    v0 = tl.load(Projected + off,eviction_policy="evict_first").to(tl.float32)
    a = tl.reshape(g0,(BR*(512//64),64)); b = tl.reshape(v0,(BR*(512//64),64))
    an = tl.sum(a*a,axis=1)[:,None];bn = tl.sum(b*b,axis=1)[:,None]
    z = a + MIX * b * tl.sqrt(an/tl.maximum(bn,1e-36))
    g = (tl.reshape(z,(BR,512)).to(tl.bfloat16).to(tl.float32) * INV_N).to(tl.bfloat16).to(tl.float32)
    mn, vn = 0.7 * tl.load(M0 + off) + 0.3 * g, 0.98 * tl.load(V0 + off) + 0.02 * (g * g)
    p = (tl.load(Wte + off).to(tl.float32) - sz * mn / (tl.sqrt(vn) * isc2 + 1e-8)).to(tl.bfloat16).to(tl.float32)
    if SH:
        if st < 195.0:
            sec = col[None, :] < 32
            p2 = p * p
            ins, out = tl.sum(tl.where(sec, p2, 0.0), 1), tl.sum(tl.where(sec, 0.0, p2), 1)
            tot = ins + out
            p = p * tl.where(sec, tl.sqrt(0.00390625 * tot / ins)[:, None], tl.sqrt(0.99609375 * tot / out)[:, None])
    tl.store(Wte + off, p.to(tl.bfloat16))
    tl.store(M0 + off, mn)
    tl.store(V0 + off, vn)


@triton.jit
def _id_adam_lm_k(
    Lm, LmBf, LmTBf, LmG, V1, St, INV_N: tl.constexpr, LRS: tl.constexpr, WIDE: tl.constexpr, L2B2: tl.constexpr
):
    r, c = tl.program_id(0) * 64 + tl.arange(0, 64), tl.program_id(1) * 64 + tl.arange(0, 64)
    off = r[:, None].to(tl.int64) * 4096 + c[None, :]
    st = tl.load(St).to(tl.float32)
    eff = st + 0.5 if WIDE else st
    isc2 = tl.rsqrt(1.0 - tl.exp2((st + 1.0) * L2B2))
    lr = 0.006 * (0.85 + 0.15 * tl.minimum((255.0 - eff) * (1.0 / 90.0), 1.0)) * LRS
    g = tl.load(LmG + off, eviction_policy="evict_first").to(tl.float32) * INV_N
    vn = 0.98 * tl.load(V1 + off) + 0.02 * (g * g)
    p = tl.load(Lm + off) - lr * g / (tl.sqrt(vn) * isc2 + 1e-8)
    pb = p.to(tl.bfloat16)
    tl.store(Lm + off, p)
    tl.store(V1 + off, vn)
    tl.store(LmBf + off, pb)
    tl.store(LmTBf + c[:, None].to(tl.int64) * 512 + r[None, :], tl.trans(pb))


def id_adam_early_plain(
    wte,
    lm_head,
    lm_head_bf,
    lm_head_t_bf,
    wte_g,
    lm_g,
    n: int,
    m0,
    v0,
    v1,
    step_t,
    shaping: bool,
    lr_scale: float = 1.0,
    wide: bool = False,
    projected=None,
):
    _id_adam_wte_k[(2048,)](
        wte,
        wte_g,
        projected,
        0.5,
        m0,
        v0,
        step_t,
        INV_N=1.0 / n,
        LRS=lr_scale,
        SH=shaping,
        WIDE=wide,
        L2B1=_L2B1,
        L2B2=_L2B2,
        BR=2,
        num_warps=4,
    )
    _id_adam_lm_k[(8, 64)](
        lm_head,
        lm_head_bf,
        lm_head_t_bf,
        lm_g,
        v1,
        step_t,
        INV_N=1.0 / n,
        LRS=lr_scale,
        WIDE=wide,
        L2B2=_L2B2,
        num_warps=4,
    )


@triton.jit
def _asm_one(P, GP, MP, VP, BP, offs, sz, isc2, INV_N: tl.constexpr, WBF: tl.constexpr):
    g = tl.load(GP + offs) * INV_N
    m, v = 0.7 * tl.load(MP + offs) + 0.3 * g, 0.98 * tl.load(VP + offs) + 0.02 * (g * g)
    p = tl.load(P + offs) - sz * m / (tl.sqrt(v) * isc2 + 1e-8)
    tl.store(P + offs, p)
    if WBF:
        tl.store(BP + offs, p.to(tl.bfloat16))
    tl.store(MP + offs, m)
    tl.store(VP + offs, v)


@triton.jit
def _id_adam_sm_k(
    LR,
    GLR,
    MLR,
    VLR,
    L0,
    GL0,
    ML0,
    VL0,
    G0,
    GG0,
    MG0,
    VG0,
    GB0,
    G1,
    GG1,
    MG1,
    VG1,
    GB1,
    G2,
    GG2,
    MG2,
    VG2,
    GB2,
    G3,
    GG3,
    MG3,
    VG3,
    GB3,
    St,
    INV_N: tl.constexpr,
    LRS: tl.constexpr,
    WIDE: tl.constexpr,
    L2B1: tl.constexpr,
    L2B2: tl.constexpr,
):
    st = tl.load(St).to(tl.float32)
    eff = st + 0.5 if WIDE else st
    t = st + 1.0
    sz = (0.006 * LRS * (0.85 + 0.15 * tl.minimum((255.0 - eff) * (1.0 / 90.0), 1.0))) / (1.0 - tl.exp2(t * L2B1))
    isc2 = tl.rsqrt(1.0 - tl.exp2(t * L2B2))
    i8, i256 = tl.arange(0, 8), tl.arange(0, 256)
    _asm_one(LR, GLR, MLR, VLR, GB0, i8, sz, isc2, INV_N, False)
    _asm_one(L0, GL0, ML0, VL0, GB0, i8, sz, isc2, INV_N, False)
    _asm_one(G0, GG0, MG0, VG0, GB0, i256, sz, isc2, INV_N, True)
    _asm_one(G1, GG1, MG1, VG1, GB1, i256, sz, isc2, INV_N, True)
    _asm_one(G2, GG2, MG2, VG2, GB2, i256, sz, isc2, INV_N, True)
    _asm_one(G3, GG3, MG3, VG3, GB3, i256, sz, isc2, INV_N, True)


def id_adam_small(ps, gs, gates_bf, n: int, ms, vs, step_t, lr_scale: float = 1.0, wide: bool = False):
    _id_adam_sm_k[(1,)](
        ps[0],
        gs[0],
        ms[0],
        vs[0],
        ps[1],
        gs[1],
        ms[1],
        vs[1],
        ps[2],
        gs[2],
        ms[2],
        vs[2],
        gates_bf[0],
        ps[3],
        gs[3],
        ms[3],
        vs[3],
        gates_bf[1],
        ps[4],
        gs[4],
        ms[4],
        vs[4],
        gates_bf[2],
        ps[5],
        gs[5],
        ms[5],
        vs[5],
        gates_bf[3],
        step_t,
        INV_N=1.0 / n,
        LRS=lr_scale,
        WIDE=wide,
        L2B1=_L2B1,
        L2B2=_L2B2,
        num_warps=4,
    )
