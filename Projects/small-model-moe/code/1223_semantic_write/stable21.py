"""Equal-size expert products to avoid changes in kernel with token counts.
Only row tiling changes. Every token receives the same 3 experts, in expert-ID order."""
import torch,types
from torch.nn import functional as F
def tiled(self,x,step_idx,shared_stage_idx):
    assert not self.training and self.k==3 and x.dtype==torch.float32
    a=x.flatten(0,1)
    probs=self.gates[step_idx](a).float().sigmoid()
    ids=(probs+self.expert_bias).topk(self.k,-1).indices
    w=probs.gather(-1,ids)
    w=w/(w.sum(-1,keepdim=True)+1.e-9)
    es,order=ids.sort(-1); w=w.gather(-1,order)
    flat=es.flatten()
    seq=flat.argsort()
    exp=flat[seq]
    row=seq//3
    length=128
    counts=torch.zeros(self.E,device=a.device,dtype=torch.long)
    counts.scatter_add_(0,exp,torch.ones_like(exp))
    tiles=(counts+length-1)//length
    beg=tiles.cumsum(0)-tiles
    indx=beg[exp]*length+torch.arange(exp.numel(),device=a.device)-(counts.cumsum(0)-counts)[exp]
    N=self.E+(len(flat)+length-1)//length
    pad=a.new_zeros((N*length,a.shape[1]))
    pad[indx]=a[row]
    gid=exp.new_zeros((N*length,))
    gid[indx]=exp
    gid=gid[::length]
    pad=pad.view(N,length,-1)
    gate=F.silu(torch.bmm(pad,self.w1.index_select(0,gid)))
    val=gate*torch.bmm(pad,self.w3.index_select(0,gid))
    y=torch.bmm(val,self.w2.index_select(0,gid)).flatten(0,1)[indx]
    z=torch.empty_like(y);z[seq]=y
    z=z.view(len(a),3,-1)*w[:,:,None]
    routed=(z[:,0]+z[:,1])+z[:,2]
    st=shared_stage_idx
    shared=self.sh_w2_list[st](F.silu(self.sh_w1_list[st](a))*self.sh_w3_list[st](a))
    shared=shared*self.sh_gate[step_idx](a).sigmoid()
    return (routed+shared).view_as(x)
def apply(n):
    n.ffn.original21=n.ffn.forward
    n.ffn.forward=types.MethodType(tiled,n.ffn)
