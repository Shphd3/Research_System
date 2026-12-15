"""Two generation positions, deterministic A0 selection, and training-only native-head labels."""
import torch
import torch.nn.functional as F

from micro_panel import E03
from micro_model import MicroDecoder, WIDTH, HEAD_DIM, heads, CONTROL_SOURCE


class TwoHop(MicroDecoder):
    def __init__(self,arm,seed):
        super().__init__(arm,seed)
        self.register_buffer("load_bias",torch.zeros(4))
        self.register_buffer("bias_updates",torch.zeros((),dtype=torch.long))

    def classify_route(self,feat,family,override,step,steps,generator):
        logits=self.route_out(self.route_in(feat).tanh()).float()
        prob=logits.softmax(-1)
        amp=torch.ones_like(prob[:,0])
        if self.arm=="G5gate":
            route=(prob+self.load_bias).argmax(-1)
            selected=prob.gather(-1,route[:,None]).squeeze(-1)
            amp=1+(selected-selected.detach())
        elif self.arm in CONTROL_SOURCE:
            if override is None:raise ValueError("Missing paired random assignment")
            route=override
        elif self.arm in ("G3","G4"):route=family
        else:route=torch.zeros_like(family)
        return route,amp,prob,logits

    @torch.no_grad()
    def update_bias(self,route,rate=.001):
        if self.arm=="G5gate":
            counts=torch.bincount(route,minlength=4).float()
            self.load_bias.add_(rate*torch.sign(len(route)/4-counts))
            self.bias_updates.add_(1)

    def score_native_head(self,layer,x,k,qpos,target,head):
        t=x.shape[1];b=torch.arange(x.shape[0],device=x.device)[:,None]
        valid=(qpos>=0)&(target>=0)&(target<=qpos)
        if not valid.all() and not valid.any():return x.new_zeros((),dtype=torch.float32)
        pos=qpos.clamp(min=0)
        q=F.linear(layer.n1(x[b,pos]),layer.qkv.weight[:WIDTH])
        q=self.rope(heads(q),pos)[:,head]
        with torch.autocast(x.device.type,enabled=False):
            score=(q.float()@k[:,head].float().transpose(1,2))/HEAD_DIM**.5
            forbidden=torch.arange(t,device=x.device)[None,None]>pos[:,:,None]
            score=score.masked_fill(forbidden,-1e9)
            targets=target.masked_fill(~valid,-100)
            return F.cross_entropy(score.flatten(0,1),targets.flatten(),ignore_index=-100)

    def decode(self,ids,positions,family,override=None,annotations=None,prepared_route=None):
        x=self.in_proj(self.embed(ids))
        t=ids.size(1);pos=torch.arange(t,device=x.device)
        b=torch.arange(len(x),device=x.device)[:,None]
        aux={}
        for i,layer in enumerate(self.layers[:6]):
            before=x;x,k,v=layer(x,self.rope,pos)
            if annotations is not None:
                if i==1:
                    bound=annotations['bindings']
                    aux['fact_binding']=self.score_native_head(layer,before,k,bound[:,:,0],bound[:,:,1],0)
                elif i==2:
                    aux['query_anchor']=self.score_native_head(layer,before,k,positions,annotations['anchors'],1)
                elif i==4:
                    aux['gold_evidence']=self.score_native_head(layer,before,k,positions,annotations['evidence'],2)
        feat=x[b,positions]
        route,amp,probs,_=self.classify_route(feat[:,0],family,override,0,2000,None)
        if prepared_route is not None:
            if self.training:raise ValueError('Full-prefix routing is the inference path')
            aux['independent_route']=route
            route=prepared_route
        # Route identity depends on the first answer prefix only and is shared by the two positions.
        gain=(1+.2*self.route_out(self.route_in(feat).tanh()).float().tanh()).to(feat.dtype)
        if self.arm=='G1':
            for layer in self.layers[6:]:x,_,_=layer(x,self.rope,pos)
            dec=x[b,positions]
        else:
            n=positions.size(1);mask=(pos[None,:]<=positions.reshape(-1,1))[:,None,None]
            if n>1:k=k.repeat_interleave(n,dim=0);v=v.repeat_interleave(n,dim=0)
            dec=feat.flatten(0,1)
            rr=route.repeat_interleave(n);aa=amp.repeat_interleave(n)
            for layer in self.layers[6:]:
                dec=layer(dec,k,v,mask,self.rope,positions.reshape(-1),rr,aa)
            dec=dec.reshape(len(x),n,WIDTH)
        if self.arm=='G3':
            n=positions.size(1)
            dec=dec+self.end_bank(self.final_norm(dec).flatten(0,1),route.repeat_interleave(n)).reshape_as(dec)
        out=self.final_norm(dec).unflatten(-1,(4,64))*gain[:,:,:,None]
        return self.out_proj(out.flatten(-2)),route,probs,aux
