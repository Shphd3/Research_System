"""Two group reductions for exact-prefix allocation. CPU and uncommon shapes use the reference path."""
import torch
import triton
import triton.language as tl


@triton.jit
def _logsum(x,mask,lf,ls,V:tl.constexpr):
    i=tl.program_id(0)
    index=i*V + tl.arange(0,V)
    fresh=tl.load(mask+index).to(tl.int1)
    z=tl.load(x+index).to(tl.float32)
    zn=tl.where(fresh,z,-float("inf"))
    zs=tl.where(fresh,-float("inf"),z)
    mn=tl.max(zn,0)
    ms=tl.max(zs,0)
    bn=tl.where(mn==-float("inf"),0.,mn)
    bs=tl.where(ms==-float("inf"),0.,ms)
    nf=tl.sum(tl.exp(zn-bn),0)
    ns=tl.sum(tl.exp(zs-bs),0)
    tl.store(lf+i,bn+tl.log(nf))
    tl.store(ls+i,bs+tl.log(ns))


@triton.jit
def _gradient(x,mask,lf,ls,gn,gs,out,V:tl.constexpr):
    i=tl.program_id(0)
    index=i*V+tl.arange(0,V)
    fresh=tl.load(mask+index).to(tl.int1)
    z=tl.load(x+index).to(tl.float32)
    total=tl.where(fresh,tl.load(lf+i),tl.load(ls+i))
    upstream=tl.where(fresh,tl.load(gn+i),tl.load(gs+i))
    tl.store(out+index,tl.where(total==-float("inf"),0.,upstream*tl.exp(z-total)))


class PairReduction(torch.autograd.Function):
    @staticmethod
    def forward(ctx,x,mask):
        assert x.is_cuda and x.is_contiguous() and x.dtype==torch.float32
        assert mask.shape==x.shape and mask.is_contiguous() and mask.dtype==torch.bool
        v=x.shape[-1]
        assert v in (256,1024,4096,8192,16384)
        lf=x.new_empty((*x.shape[:-1],1));ls=torch.empty_like(lf)
        with torch.cuda.device(x.device):
            _logsum[(lf.numel(),)](x,mask,lf,ls,V=v,num_warps=4)
        ctx.save_for_backward(x,mask,lf,ls)
        return lf,ls

    @staticmethod
    def backward(ctx,gn,gs):
        x,mask,lf,ls=ctx.saved_tensors
        out=torch.empty_like(x)
        with torch.cuda.device(x.device):
            _gradient[(lf.numel(),)](x,mask,lf,ls,gn.contiguous(),gs.contiguous(),out,V=x.shape[-1],num_warps=4)
        return out,None

