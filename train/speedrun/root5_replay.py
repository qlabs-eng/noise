"""Measure Root 5's correction to the Root 6 control along 16 Gram-normalized Walsh mixtures of routed readers.
Visit 6 of 8 four-token tiles by systematic sampling in top routed reader order and weight each complete correction by its inverse inclusion probability."""
import torch
import triton
import triton.language as tl
from triton.experimental import gluon
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.language.nvidia.hopper import (
    async_copy as cp, fence_async_shared, warpgroup_mma, warpgroup_mma_wait)
from terminal_panels import _cap, _rcp_approx


@triton.jit
def _norm_rows_bf16_with_norms(Src, W, Dst, Norms, BR: tl.constexpr):
    row = tl.program_id(0) * BR + tl.arange(0, BR)
    col = tl.arange(0, 512)
    off = row[:, None] * 512 + col[None, :]
    x = tl.load(Src + off).to(tl.float32)
    nrm = tl.sqrt(tl.maximum(tl.sum(x * x, 1), 1.0e-24))
    f=(x*(1.0/nrm)[:,None]).to(tl.bfloat16).to(tl.float32)
    w=tl.trans(tl.load(W+col[:,None]*2048+row[None,:])).to(tl.float32)
    tl.store(Norms+4*row,nrm);tl.store(Norms+4*row+1,tl.sum(f*f,1));tl.store(Norms+4*row+2,tl.sum(w*w,1));tl.store(Norms+4*row+3,tl.sum(f*w,1))
    tl.store(Dst+off,f.to(tl.bfloat16))


def normalize_fc5_rows(w_fc5,w_cp5):
    """c_fc[5]'s rows normalised, in bf16, and their norms."""
    out = torch.empty_like(w_fc5, dtype=torch.bfloat16)
    norms = torch.empty((w_fc5.shape[0],4), device=w_fc5.device, dtype=torch.float32)
    _norm_rows_bf16_with_norms[(w_fc5.shape[0] // 16,)](w_fc5.contiguous(),w_cp5,out,norms,16,num_warps=4)
    return out, norms


@gluon.jit
def _bf16_to_f32_fast(x):
    return (x.to(gl.uint16, bitcast=True).to(gl.uint32) << 16).to(gl.float32, bitcast=True)


@gluon.jit
def _col_extract_quad(mat, k: gl.constexpr, small_l: gl.constexpr, dst_l: gl.constexpr):
    """Per row of a [64, 8] accumulator, its product with its own token's k-th vector (column 2 * (row // 16) + k)."""
    vc = gl.arange(0, 8, gl.SliceLayout(0, small_l))
    vr = gl.arange(0, 64, gl.SliceLayout(1, small_l))
    tgt = (vr >> 4) * 2 + k
    v = gl.sum(gl.where(vc[None, :] == tgt[:, None], mat, 0.0), 1)
    return gl.convert_layout(v, dst_l)


@gluon.jit
def _atom_lc(dots,tdot,mudot,nudot,dsqL,META,MEAN_DIAG,tok_r2,eps:gl.constexpr):
    coeff = META + tok_r2 * 6
    m_sq = gl.load(coeff)
    m_inv0 = gl.rsqrt(m_sq * (1.0 / 512.0) + eps)
    m_base_y = gl.load(coeff + 1)
    m_b1 = gl.load(coeff + 2)
    m_b2 = gl.load(coeff + 3)
    m_valid = gl.load(coeff + 4)
    m_clean_y = gl.load(coeff + 5)
    m_cap_clean = _cap(m_clean_y)
    mean_diag = gl.load(MEAN_DIAG + tok_r2)

    inv_out = gl.rsqrt((m_sq + 2.0 * dots + dsqL) * (1.0 / 512.0) + eps)
    a_out = inv_out - m_inv0
    lin_out = a_out * m_b1 + inv_out * mudot
    alpha_proj = dots / gl.maximum(m_sq, 1.e-10)
    kpar = m_b2 / gl.maximum(m_sq, 1.e-10)
    resvar = (512. * mean_diag - kpar) / 511.
    reslen = gl.maximum(dsqL - alpha_proj * dots, 0.)
    quad_delta = resvar * reslen + alpha_proj * (2.*nudot - alpha_proj * m_b2)
    chg = (lin_out + (a_out * a_out) * m_b2 + (2.0 * a_out * inv_out) * nudot
           + (inv_out * inv_out) * quad_delta - 0.5 * (lin_out * lin_out))
    moved_y = m_clean_y + (a_out * m_base_y + inv_out * tdot)
    lc = (chg - (_cap(moved_y) - m_cap_clean)) * m_valid

    return lc


@gluon.jit
def _col_extract_quad_off(mat, base_col: gl.constexpr, k: gl.constexpr, N_COLS: gl.constexpr, lay: gl.constexpr, dst_l: gl.constexpr):
    vc = gl.arange(0, N_COLS, gl.SliceLayout(0, lay))
    vr = gl.arange(0, 64, gl.SliceLayout(1, lay))
    tgt = base_col + (vr >> 4) * 2 + k
    v = gl.sum(gl.where(vc[None, :] == tgt[:, None], mat, 0.0), 1)
    return gl.convert_layout(v, dst_l)


@gluon.jit
def _atom64(F,N,W,R,H,L6,L7,MD,SQ,SU,VA,VB,VC,META,Tiles,Alpha,BRANCH:gl.constexpr):
    """Double-buffered 4-slab BK=128 Root-5 replay kernel (52 KB SMEM, 4 CTAs/SM)."""
    pid=gl.load(Tiles+gl.program_id(0)); eps:gl.constexpr=1.1920928955078125e-7
    mat128_l:gl.constexpr=gl.NVMMASharedLayout.get_default_for([64,128],gl.bfloat16)
    vbc128_l:gl.constexpr=gl.NVMMASharedLayout.get_default_for([16,128],gl.bfloat16)
    va128_l:gl.constexpr=gl.NVMMASharedLayout.get_default_for([8,128],gl.bfloat16)
    buf=gl.allocate_shared_memory(gl.bfloat16,[2,64,128],mat128_l)
    vbc=gl.allocate_shared_memory(gl.bfloat16,[4,16,128],vbc128_l)
    va=gl.allocate_shared_memory(gl.bfloat16,[2,8,128],va128_l)
    cp_l:gl.constexpr=gl.BlockedLayout([1,8],[4,8],[4,1],[1,0]); rr:gl.constexpr=gl.SliceLayout(1,cp_l)
    mr=gl.arange(0,64,rr); c128=gl.arange(0,128,gl.SliceLayout(0,cp_l)); vr=gl.arange(0,8,rr)
    idx=gl.load(R+pid*64+mr).to(gl.int32)
    fbase=idx[:,None]*512+c128[None,:]
    vbase=pid*4096+vr[:,None]*512+c128[None,:]
    cp.async_copy_global_to_shared(buf.index(0),F+fbase)
    cp.async_copy_global_to_shared(vbc.index(0).slice(0,8),VB+vbase)
    cp.async_copy_global_to_shared(vbc.index(0).slice(8,8),VC+vbase)
    cp.async_copy_global_to_shared(va.index(0),VA+vbase)
    cp.commit_group()
    small:gl.constexpr=gl.NVMMADistributedLayout(version=[3,0],warps_per_cta=[4,1],instr_shape=[16,8,16])
    lay16:gl.constexpr=gl.NVMMADistributedLayout(version=[3,0],warps_per_cta=[4,1],instr_shape=[16,16,16])
    fa=gl.zeros([64,8],gl.float32,small); fbc=gl.zeros([64,16],gl.float32,lay16)
    for s_i in gl.static_range(4):
        cur=s_i&1; nxt=cur^1
        if s_i+1<4:
            sh=(s_i+1)*128
            cp.async_copy_global_to_shared(buf.index(nxt),F+fbase+sh)
            cp.async_copy_global_to_shared(vbc.index(s_i+1).slice(0,8),VB+vbase+sh)
            cp.async_copy_global_to_shared(vbc.index(s_i+1).slice(8,8),VC+vbase+sh)
            cp.async_copy_global_to_shared(va.index(nxt),VA+vbase+sh)
            cp.commit_group(); cp.wait_group(1)
        else:
            cp.wait_group(0)
        fence_async_shared(); gl.thread_barrier()
        fa=warpgroup_mma(buf.index(cur),va.index(cur).permute((1,0)),fa,use_acc=(s_i>0),is_async=True)
        fbc=warpgroup_mma(buf.index(cur),vbc.index(s_i).permute((1,0)),fbc,use_acc=(s_i>0),is_async=True)
        fa,fbc=warpgroup_mma_wait(0,deps=[fa,fbc])
        gl.thread_barrier()
    cp.async_copy_global_to_shared(buf.index(0),W+fbase)
    cp.commit_group()
    ff=gl.load(N+idx*4+1);ww=gl.load(N+idx*4+2);fw=gl.load(N+idx*4+3);g=ff.to(gl.bfloat16).to(gl.float32)
    scale=gl.rsqrt(gl.maximum(g,1.e-12)).to(gl.bfloat16).to(gl.float32);fm=_col_extract_quad(fa,0,small,rr).to(gl.bfloat16).to(gl.float32)
    n=gl.load(N+4*idx);h=gl.load(H+pid*64+mr).to(gl.float32);tok=4*pid+(mr>>4);s=gl.load(SU+tok);sq=gl.load(SQ+tok)
    inv0=gl.rsqrt(sq/512.+eps);inv=gl.rsqrt((sq+2.*s*fm*scale+s*s*scale*scale*g)/512.+eps)
    dh=(s.to(gl.bfloat16).to(gl.float32)*scale*g*n).to(gl.bfloat16).to(gl.float32)*inv+(inv*_rcp_approx(inv0)-1.)*h
    hp=gl.maximum(h+dh,0.);hm=gl.maximum(h,0.);gate=((hp-hm)*(hp+hm)).to(gl.bfloat16).to(gl.float32)
    lam=gl.load(L6)*gl.load(L7); b=gate*lam
    if not BRANCH:
        a=s*scale*lam
        fz=_col_extract_quad_off(fbc,0,0,16,lay16,rr)*a; fy=_col_extract_quad_off(fbc,0,1,16,lay16,rr)*a
        fu=_col_extract_quad_off(fbc,8,0,16,lay16,rr)*a; fn=_col_extract_quad_off(fbc,8,1,16,lay16,rr)*a
        fq=a*a*ff
        wire=_atom_lc(fz,fy,fu,fn,fq,META,MD,tok,eps)
    wbc=gl.zeros([64,16],gl.float32,lay16)
    for s_i in gl.static_range(4):
        cur=s_i&1; nxt=cur^1
        if s_i+1<4:
            cp.async_copy_global_to_shared(buf.index(nxt),W+fbase+(s_i+1)*128)
            cp.commit_group(); cp.wait_group(1)
        else:
            cp.wait_group(0)
        fence_async_shared(); gl.thread_barrier()
        wbc=warpgroup_mma(buf.index(cur),vbc.index(s_i).permute((1,0)),wbc,use_acc=(s_i>0),is_async=True)
        wbc=warpgroup_mma_wait(0,deps=[wbc])
        gl.thread_barrier()
    mz=_col_extract_quad_off(wbc,0,0,16,lay16,rr)*b; my=_col_extract_quad_off(wbc,0,1,16,lay16,rr)*b
    mm=_col_extract_quad_off(wbc,8,0,16,lay16,rr)*b; mn=_col_extract_quad_off(wbc,8,1,16,lay16,rr)*b
    dd=b*b*ww
    if BRANCH:
        d=_atom_lc(mz,my,mm,mn,dd,META,MD,tok,eps)
    else:
        incl=_atom_lc(fz+mz,fy+my,fu+mm,fn+mn,dd+2.*a*b*fw+fq,META,MD,tok,eps)
        d=incl-wire
    gl.store(Alpha+pid*64+mr,d*_rcp_approx(s)*scale)


@triton.jit
def _tile_weights(Hidden5, Square5, Out6Sq, Routes, Gains5, Draw, Inverse, Tiles, USE_GAINS: tl.constexpr):
    """Draw 6 of 8 tiles in top routed reader order using ||out6||^2 * ||h5||^2 / sq5."""
    group = tl.program_id(0)
    token = group * 32 + tl.arange(0, 32)
    cols16 = tl.arange(0, 16)[None, :]
    hidden = tl.maximum(tl.load(Hidden5 + token[:, None] * 16 + cols16).to(tl.float32), 0.)
    if USE_GAINS:
        r5 = tl.load(Routes + token[:, None] * 16 + cols16).to(tl.int32)
        hidden = hidden * tl.load(Gains5 + r5)
    square = tl.load(Square5 + token) * (1. / 512.) + 1.1920928955078125e-7
    energy = tl.load(Out6Sq + token) * (tl.sum(hidden * hidden, 1) / square)
    by_tile = tl.reshape(energy, (8, 4))
    norm = tl.sqrt(tl.sum(by_tile, 1))
    lane = tl.arange(0, 8)
    total = tl.sum(norm, 0)
    mass = 0.25 + 0.75 * tl.where(total > 0, 8. * norm / total, 1.)
    scale = tl.max((lane - 1) / tl.cumsum(tl.sort(mass), 0), 0)
    tickets = (256. * tl.minimum(1., scale * mass)).to(tl.int32)
    tickets += tl.where(lane == tl.argmin(tickets, 0), 1536 - tl.sum(tickets, 0), 0)
    token_id = (group * 8 + lane) * 4 + tl.argmax(by_tile, 1)
    feature = tl.load(Routes + 16 * token_id)
    order = tl.sort(feature * 8 + lane) & 7
    ordered = tl.gather(tickets, order, 0)
    rank = tl.sort(order * 8 + lane) & 7
    start = tl.gather(tl.cumsum(ordered, 0) - ordered, rank, 0)
    selected = ((tl.load(Draw + group).to(tl.int32) - start) & 255) < tickets
    ordinal = tl.cumsum(selected.to(tl.int32), 0) - 1
    tl.store(Tiles + 6 * group + ordinal, 8 * group + lane, selected)
    tl.store(Inverse + 8 * group + lane, tl.where(selected, 256. / tickets, 0.))


@triton.jit
def _root5_credits_kernel(Alpha, R5, F5Norm, Out6, Lam6, Lam5, F5Factor, Out5, Out4, Sizes4, Inverse,
                          NEED_SIZES: tl.constexpr = True, WRITE_OUT4: tl.constexpr = True):
    tok = tl.program_id(0)
    col = tl.arange(0, 512)
    off = tok * 512 + col
    acc = tl.load(Out6 + off, eviction_policy='evict_first').to(tl.float32) * tl.load(Lam6)
    weight = tl.load(Inverse + tok // 4)
    if weight > 0:
        r5_base = R5 + tok * 16
        al_base = Alpha + tok * 16
        for k in tl.static_range(16):
            idx = tl.load(r5_base + k).to(tl.int64)
            al = tl.load(al_base + k).to(tl.float32) * weight
            acc += al * tl.load(F5Norm + idx * 512 + col, eviction_policy='evict_last').to(tl.float32)
    tl.store(Out5 + off, acc, eviction_policy='evict_first')
    if WRITE_OUT4:
        c4 = acc * tl.load(Lam5)
        tl.store(Out4 + off, c4)
        if NEED_SIZES:
            tl.store(Sizes4 + tok, (tl.sqrt(tl.sum(c4 * c4, 0)) * tl.load(F5Factor + tok)).to(tl.float64))


def replay_root5(v8a, v8m, v8b0, v8b1, sq5, sq6, sq7, sunit,
                 f5_norm, norm5, w_out_t5, w_fc6, w_out_t6, w_fc7, w_out_t7,
                 r5, r6, r7, h5, h6, h7, lam5, lam6, lam7,
                 mean_diag, meta, out6, out6_sq, f5_factor, rows, draw, gains5=None,
                 write_out4: bool = True):
    """Estimate Root 5's credit, then carry it through the residual and form Root 4's draw masses."""
    n = sq5.shape[0]
    alpha = torch.empty((n, 16), device=sq5.device, dtype=torch.float32)
    inverse = torch.empty((n // 4,), device=sq5.device, dtype=torch.float32)
    tiles = torch.empty((n // 32 * 6,), device=sq5.device, dtype=torch.int32)
    _tile_weights[(n // 32,)](
        h5, sq5, out6_sq, r5, gains5 if gains5 is not None else h5, draw, inverse, tiles,
        USE_GAINS=(gains5 is not None), num_warps=1)
    _atom64[(n//32*6,)](f5_norm,norm5,w_out_t5,r5,h5,lam6,lam7,mean_diag,sq5,sunit,v8a,v8b0,v8b1,meta,tiles,alpha,
                            BRANCH=False,num_warps=4)
    out5 = torch.empty((n, 512), device=sq5.device, dtype=torch.bfloat16)
    if not write_out4:
        _root5_credits_kernel[(n,)](
            alpha, r5, f5_norm, out6, lam6, lam5, out5, out5, out5, out5, inverse,
            NEED_SIZES=False, WRITE_OUT4=False, num_warps=1)
        return out5, None, None
    out4 = torch.empty((n, 512), device=sq5.device, dtype=torch.bfloat16)
    sizes4 = torch.empty((rows, n // rows), device=sq5.device, dtype=torch.float64)
    _root5_credits_kernel[(n,)](
        alpha, r5, f5_norm, out6, lam6, lam5, f5_factor, out5, out4, sizes4, inverse,
        NEED_SIZES=True, WRITE_OUT4=True, num_warps=1)
    return out5, out4, sizes4
