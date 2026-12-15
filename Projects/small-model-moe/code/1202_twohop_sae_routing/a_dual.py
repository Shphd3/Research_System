"""Literal active dual attention at L13 and L15, trained with the qualified lookup curriculum."""
import argparse
import json
from pathlib import Path
from types import SimpleNamespace
import torch
from torch import nn
from torch.nn import functional as F
from a_model import LookupModel, HEAD, WIDTH
from a_data import OUT
from a_curriculum import main as train
from train_split import dump

SPLIT_LAYERS=(13,15)


class SpectralBanks(nn.Module):
    def __init__(self, base):
        super().__init__()
        raw=base.qkv.weight.detach()
        fronts=[];tails=[]
        for wh in raw.reshape(-1,HEAD,WIDTH):
            w=wh.cpu().float()
            u,s,v=torch.linalg.svd(w,full_matrices=False)
            rank=s>s[0]*torch.finfo(torch.float32).eps*max(w.shape)
            flat=torch.where(rank,s[rank].square().mean().sqrt(),0.)
            fronts.append((u[:,:8]*flat[:8])@v[:8])
            tails.append((u[:,8:]*flat[8:])@v[8:])
        self.register_buffer("front",torch.cat(fronts).to(raw))
        self.register_buffer("tail",torch.cat(tails).to(raw))


class ActiveDualLookupModel(LookupModel):
    def __init__(self,seed=17,rank=16,device="cuda",dtype=torch.bfloat16):
        super().__init__(seed,rank,device,dtype)
        self.banks=nn.ModuleDict({str(l):SpectralBanks(self.layers[l].attn) for l in SPLIT_LAYERS})
        self.train_gradient_evidence={}
        for l in SPLIT_LAYERS:
            # A nonzero gradient on each zero-initialized output factor during training
            # directly witnesses active contributions from each trainable tail projection.
            for j,up in enumerate(self.updates[str(l)].up):
                def record_gradient(g,layer=l,kind="qkv"[j]):
                    if (layer,kind) not in self.train_gradient_evidence:
                        norm=float(g.detach().float().norm())
                        if norm>0:self.train_gradient_evidence[(layer,kind)]=norm
                    return g
                up.register_hook(record_gradient)

    def forward_features(self,ids,positions=None,capture=(),hook=None):
        captured={}
        def split(i,block,x,rope,q,k,v,write):
            if i in SPLIT_LAYERS:
                a=block.attn;b=self.banks[str(i)]
                front=a.qkv_heads(F.linear(x,b.front),rope)
                tail=a.qkv_heads(F.linear(x,b.tail)+self.updates[str(i)](x),rope)
                zh=a.attend(*front);zt=a.attend(*tail)
                write=a.o_proj(zh+zt)
                q,k,v=tail
                if i in capture:
                    captured[i]=dict(front=front,tail=tail,front_write=a.o_proj(zh),tail_write=a.o_proj(zt),q=q,k=k,v=v)
            if hook is not None:
                write=hook(i,block,x,rope,q,k,v,write)
            return write
        hidden,traces=super().forward_features(ids,positions,capture,hook=split)
        for l,special in captured.items():traces[l].update(special)
        return hidden,traces

    def save_adapter(self,path,metadata):
        super().save_adapter(path,dict(**metadata,structure="active_dual_hard_flat",split_layers=SPLIT_LAYERS))
        dump(Path(path).parent/"split_path.json",dict(branches=["front top 8 of 128","remaining 120"],
            singular_values="active singular values flattened to per-QKV-head RMS",
            trainable_branch="tail Q,K,V at split layers; native QKV at other L12-L17 layers",
            merge="separate causal softmax, sum before shared frozen W_O; both scales fixed 1",
            first_nonzero_gradient_norm={f"L{l}_{k}":v for (l,k),v in self.train_gradient_evidence.items()}))


def load_true_tail_probe(seed,before=False,device="cuda"):
    if before:
        m=ActiveDualLookupModel(seed=seed,rank=16,device=device)
    else:
        folder=OUT/f"dual_{seed}"
        result=json.loads((folder/"result.json").read_text())
        if not result["validation_gate"]:raise ValueError("Active dual curriculum did not qualify")
        m=ActiveDualLookupModel.from_checkpoint(folder/"adapter.pt",device=device)
    m.requires_grad_(False).eval()
    return m


if __name__=="__main__":
    p=argparse.ArgumentParser();p.add_argument("--seed",type=int,required=True);args=p.parse_args()
    cfg=SimpleNamespace(mode="explicit",seed=args.seed,out=OUT/f"dual_{args.seed}",rank=16,steps=1500,
                        batch=32,lr=1e-3,interval=100,eval_batch=128,device="cuda",eval_cap=0)
    train(cfg,model_class=ActiveDualLookupModel)
