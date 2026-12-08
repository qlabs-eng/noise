"""Cut query responses on the sampled positions. Each finite one-sided move changes a reconstructed rotated
coordinate before RMS normalization. Evaluate the degree-two softmax moment approximation at the move."""
import torch
import triton
import triton.language as tl
from triton.experimental.gluon import language as gl
from triton.experimental.gluon.nvidia.hopper import TensorDescriptor
from moment_kernels import _moment_queries_kernel, _pair_dense_queries


@triton.jit
def _pack_uniform(K,V,Seeds,Layers,Ppos,Pk,Pv,T:tl.constexpr,H:tl.constexpr,F:tl.constexpr,B:tl.constexpr):
    row=tl.program_id(0)
    gr=tl.program_id(1)*B+tl.arange(0,B)
    dim=tl.arange(0,64)
    seed=tl.load(Seeds+tl.load(Layers+row//H))
    z = (gr.to(tl.uint32)*0x45D9F3B + row.to(tl.uint32)*0x1E35A7BD + seed.to(tl.uint32)*0x2C1B3C6D + 7381).to(tl.uint32)
    z = (z ^ (z >> 16))*0x2C1B3C6D
    z = (z ^ (z >> 12))*0x297A2D39
    pos=gr*F+((z ^ (z >> 16)) & (F-1)).to(tl.int32)
    dst=row*(T//F)+gr
    tl.store(Ppos+dst,pos)
    off=(row*T+pos[:,None])*64+dim[None,:]
    out=dst[:,None]*64+dim[None,:]
    tl.store(Pk+out,tl.load(K+off));tl.store(Pv+out,tl.load(V+off))


def sample_query_scores_into(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, hub: torch.Tensor, inv_scale: torch.Tensor,
                             sq: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                             lse: torch.Tensor, hub_out: torch.Tensor, out: torch.Tensor,
                             seeds: torch.Tensor, strength: torch.Tensor, layers: torch.Tensor, window: int,
                             *, draw_labels, depth, skip_rows, group_s=None, stages: int = 2) -> None:
    rows, t, d = q.shape
    heads = out.shape[-1] // d
    batch_rows, low, high, mid, panel = depth
    bs = 64
    kl = gl.NVMMASharedLayout.get_default_for([bs, 64], gl.bfloat16)
    kd = TensorDescriptor.from_tensor(k.view(rows * t, 64), [bs, 64], kl)
    vd = TensorDescriptor.from_tensor(v.view(rows * t, 64), [bs, 64], kl)
    nc=t//4
    pk=torch.empty((rows*nc,64),dtype=k.dtype,device=k.device)
    pv=torch.empty_like(pk)
    pidx=torch.empty((rows,nc),dtype=torch.int32,device=k.device)
    _pack_uniform[(rows,t//(4*32))](k,v,seeds,layers,pidx,pk,pv,t,heads,4,32,num_warps=4)
    kpd=TensorDescriptor.from_tensor(pk,[bs,64],kl)
    vpd=TensorDescriptor.from_tensor(pv,[bs,64],kl)
    _moment_queries_kernel[(rows, t // 64)](
        q, hub, kd, vd, inv_scale, cos, sin, lse, hub_out, out, seeds,
        B=batch_rows, H=heads, T=t, BM=64, BS=bs, STAGES=2, DENSE=True, Kpack=kpd,Vpack=vpd,PKidx=pidx,PKinv=None,
        OutMap=layers, OUT_LAYER=out.stride(0), OUT_TOKEN=out.stride(1),
        WINDOW=min(window, t), SKIP_ROWS=skip_rows, num_warps=8, enable_fp_fusion=True)


@triton.jit
def _pack_two(K,V,Seeds,Layers,Ppos,Pk,Pv,T:tl.constexpr,H:tl.constexpr,F:tl.constexpr,B:tl.constexpr):
    row=2*tl.program_id(0)
    gr=tl.program_id(1)*B+tl.arange(0,B)
    dim=tl.arange(0,64)
    seed=tl.load(Seeds+tl.load(Layers+row//H))
    z = (gr.to(tl.uint32)*0x45D9F3B + row.to(tl.uint32)*0x1E35A7BD + seed.to(tl.uint32)*0x2C1B3C6D + 7381).to(tl.uint32)
    z = (z ^ (z >> 16))*0x2C1B3C6D
    z = (z ^ (z >> 12))*0x297A2D39
    pos=gr*F+((z ^ (z >> 16)) & (F-1)).to(tl.int32)
    dst=row*(T//F)+gr
    tl.store(Ppos+dst,pos)
    off=(row*T+pos[:,None])*64+dim[None,:]
    out=dst[:,None]*64+dim[None,:]
    tl.store(Pk+out,tl.load(K+off));tl.store(Pv+out,tl.load(V+off))
    tl.store(Pv+out+(T//F)*64,tl.load(V+off+T*64))

def pair_query_scores_into(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, hub: torch.Tensor, inv_scale: torch.Tensor,
                             sq: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor,
                             lse: torch.Tensor, hub_out: torch.Tensor, out: torch.Tensor,
                             seeds: torch.Tensor, strength: torch.Tensor, layers: torch.Tensor, window: int,
                             *, draw_labels, depth, skip_rows, group_s=None, stages: int = 2) -> None:
    rows, t, d = q.shape
    heads = out.shape[-1] // d
    batch_rows, low, high, mid, panel = depth
    bs = 64
    kl = gl.NVMMASharedLayout.get_default_for([bs, 64], gl.bfloat16)
    kd = TensorDescriptor.from_tensor(k.view(rows * t, 64), [bs, 64], kl)
    vd = TensorDescriptor.from_tensor(v.view(rows * t, 64), [bs, 64], kl)
    nc=t//4
    pk=torch.empty((rows*nc,64),dtype=k.dtype,device=k.device)
    pv=torch.empty_like(pk)
    pidx=torch.empty((rows,nc),dtype=torch.int32,device=k.device)
    _pack_two[(rows//2,t//(4*32))](k,v,seeds,layers,pidx,pk,pv,t,heads,4,32,num_warps=2)
    kpd=TensorDescriptor.from_tensor(pk,[bs,64],kl)
    vpd=TensorDescriptor.from_tensor(pv,[bs,64],kl)
    s_compact=True
    _pair_dense_queries[(rows//heads*3, t // 64)](
        q, hub, kd, vd, inv_scale, cos, sin, lse, hub_out, out, seeds,
        B=batch_rows, H=heads, T=t, BM=64, BS=bs, STAGES=2, DENSE=True, Kpack=kpd,Vpack=vpd,PKidx=pidx,PKinv=None,
        OutMap=layers, OUT_LAYER=out.stride(0), OUT_TOKEN=out.stride(1),
        WINDOW=min(window, t), SKIP_ROWS=skip_rows,GROUPS=3,COMPACT=s_compact, num_warps=8, enable_fp_fusion=True)
