"""D. V6 readout intervention. No changes to the shared historical prefix."""
import os, math, time
from pathlib import Path
import torch
import numpy as np
from torch.nn import functional as F
from route import fit,apply,flat,mean,prev,split
from model import unit_rms,causal_mask,softcap_sdpa,expand_kv,native_sdpa
from v6score import load_net
P=128
def capture(self, ids):
    batch, length = ids.shape
    x = self.emb(ids)
    cos, sin = self.cos[:, :, :length], self.sin[:, :, :length]
    sources = [unit_rms(x)]
    history = [x[:, P:].clone()]
    local_mask = causal_mask(length, ids.device, self.swa_window)
    xn = self.n1[0](x)
    q0 = self._proj_q(xn, cos, sin, self.attn0_wq, 0, -1)
    k0, v0 = self._proj_kv(xn, cos, sin, self.attn0_wk, self.attn0_wv, 0, -1)
    y0 = self.attend(0, q0, k0, v0, local_mask, self.swa_window, softcap_sdpa)
    y0 = self.yn_src(y0).transpose(1, 2).reshape(batch, length, self.d_attn)
    x = x + self.attn0_wo(y0 * self.og_l0(xn).to(y0.dtype))
    x = x + self.ffn(self.n2[0](x), 0, self.shared_stage_map[0])
    sources.append(unit_rms(x)); history.append(x[:, P:].clone())

    k_cur, v_fused = k0, v0
    raw_slots = [v0]
    for loop in range(1, self.n_loops):
        block = self.body_layer_map[loop - 1]
        mix = self.tok_mixer_attn(loop, sources)
        xn = self.n1[loop](x + self.tokmix_alpha_attn[loop].to(x.dtype) * mix)
        q = self._proj_q(xn, cos, sin, self.body_wq[block], loop, block)
        if loop in self.ref_set:
            k_cur, latest = self._proj_kv(xn, cos, sin, self.body_wk[block], self.body_wv[block], loop, block)
            if self.arm == "v6" or self.fusion_transform is not None:
                raw_slots.append(latest)
            gates = None
            v_fused = latest
            if self.arm == "v6":
                count = len(raw_slots)
                gate_logits = self.slot_gates[count - 2](xn).view(batch, length, self.hkv, count)
                gates = gate_logits.softmax(-1).permute(0, 2, 1, 3).to(latest.dtype)
                v_fused = sum(gates[..., i:i + 1] * value for i, value in enumerate(raw_slots))
            if self.fusion_transform is not None:
                v_fused = self.fusion_transform(loop, v0, tuple(raw_slots), gates, v_fused)

        values=torch.cat((v0,v_fused),dim=-1)
        if loop==4:early=torch.cat([k_cur[:,:,:P],v_fused[:,:,:P]],-1).clone()
        if loop==6:
            deep=torch.cat([k_cur[:,:,:P],v_fused[:,:,:P]],-1)
            return history,early,deep,k_cur,values
        window = self.swa_window if loop in self.swa_loops else None
        mask = local_mask if window is not None else None
        values = torch.cat((v0, v_fused), dim=-1)
        y_raw, y_src = self.attend(loop, q, k_cur, values, mask, window).split(self.dh, dim=-1)
        y_raw, y_src = self.yn_raw(y_raw), self.yn_src(y_src)
        gate = self.q_gates[loop - 1](xn).sigmoid().transpose(1, 2).unsqueeze(-1).to(y_raw.dtype)
        raw = (gate * y_raw).transpose(1, 2).reshape(batch, length, self.d_attn)
        src = ((1 - gate) * y_src).transpose(1, 2).reshape(batch, length, self.d_attn)
        src = src * self.og_body[block](xn).to(src.dtype)
        x = x + self.body_wo[block](src + self.raw_scale[loop - 1].to(raw.dtype) * raw)

        mix = self.tok_mixer_ffn(loop, sources)
        xf = self.n2[loop](x + self.tokmix_alpha_ffn[loop].to(x.dtype) * mix)
        x = x + self.ffn(xf, loop, self.shared_stage_map[loop])
        sources.append(unit_rms(x)); history.append(x[:, P:].clone())
def stage(net,h,k,v,t,query=None,guide=None):
    x=h[-1];src=[unit_rms(z) for z in h]
    assert len(h)==t+1 and t>=6 and k.size(2)<=256
    n=k.size(2)
    cos,sin=net.cos[:,:,P:n],net.sin[:,:,P:n];b=net.body_layer_map[t-1]
    xn=net.n1[t](x+net.tokmix_alpha_attn[t]*net.tok_mixer_attn(t,src))
    q=net._proj_q(xn,cos,sin,net.body_wq[b],t,b) if query is None else query
    mask=causal_mask(n,k.device)[P:]
    if guide is None:
        att=native_sdpa(q,k,v,mask)
    else:
        ek,ev=expand_kv(q,k,v)
        gk=expand_kv(q,guide,guide)[0]
        logits=(q@ek.mT)/math.sqrt(net.dh)
        z=(q@gk.mT).repeat_interleave(32,-1)/math.sqrt(net.dh)
        a=logits[:,:,:,:P];u=a+z
        logits[:,:,:,:P]=u+(a.logsumexp(-1,True)-u.logsumexp(-1,True))
        att=logits.masked_fill(~mask,-torch.inf).softmax(-1)@ev
    y0,y1=att.chunk(2,-1)
    g=net.q_gates[t-1](xn).sigmoid().transpose(1,2).unsqueeze(-1)
    def flatten(y):return y.transpose(1,2).reshape(len(x),x.size(1),net.d_attn)
    y=flatten((1-g)*net.yn_src(y1))*net.og_body[b](xn)+flatten(g*net.yn_raw(y0))*net.raw_scale[t-1]
    x=x+net.body_wo[b](y)
    xf=net.n2[t](x+net.tokmix_alpha_ffn[t]*net.tok_mixer_ffn(t,src))
    return x+net.ffn(xf,t,net.shared_stage_map[t]),q
def evaluate(net,x,fitmap):
    h,e,d,k,v=capture(net,x[:,:-1]); lab=x[:,P+1:];n,T=lab.shape
    def loss(y):
        return F.cross_entropy(y.flatten(0,1),lab.flatten(),reduction='none').view(n,T)
    def ce(z):return loss(net.head(net.nf(z)))
    gold=loss(net(x[:,:-1])[:,P:])
    orig=h.copy()
    for t in range(6,9):
        orig.append(stage(net,orig,k,v,t)[0])
    base,q=stage(net,orig,k,v,9)
    nop=orig[:-1]+[orig[-2]]
    skip,qs=stage(net,nop,k,v,9)
    vals={'native':ce(base),'reference':gold,'skip8':ce(skip),
          'changeQ':ce(stage(net,orig,k,v,9,qs)[0]),'restoreQ':ce(stage(net,nop,k,v,9,q)[0])}
    sh=apply(e,fitmap)
    c=flat(mean(d));r=sh-flat(mean(sh));combo=c+r
    modes={'coarse':c,'direct':e,'S':sh,'CS':combo,'shift':c.roll(32,2)+r,
           'wrong':c+prev(r),'CK':torch.cat([split(combo)[0],split(sh)[1]],-1),
           'CV':torch.cat([split(sh)[0],split(combo)[1]],-1),'soft':sh,'Konly':torch.cat([split(c)[0],split(d)[1]],-1),'Vonly':torch.cat([split(d)[0],split(c)[1]],-1)}
    for name,kv in modes.items():
        kp,vp=split(kv)
        kn=torch.cat([kp,k[:,:,P:]],2)
        vn=v.clone();vn[:,:,:P,net.dh:]=vp
        guide=mean(split(d)[0]) if name=='soft' else None
        vals['last_'+name]=ce(stage(net,orig,kn,vn,9,guide=guide)[0])
        hh=h.copy()
        for t in range(6,10):
            hh.append(stage(net,hh,kn,vn,t,guide=guide)[0])
        vals['four_'+name]=ce(hh[-1])
    return list(vals),torch.stack(list(vals.values()),1).cpu().numpy()
@torch.inference_mode()
def main():
    torch.backends.cuda.matmul.allow_tf32=False;torch.use_deterministic_algorithms(True)
    torch.manual_seed(122121)
    root=Path(os.environ['TD'])
    def load(name,index):return torch.tensor(np.load(root/(name+'_384.npy'))[index:index+256,:145].astype('int64'),device='cuda')
    train=load('fit',0);test=load('test',256)
    assert torch.unique(torch.cat([train,test])[:,:128],dim=0).size(0)==512
    for arm in ('full','latest'):
        t0=time.time()
        net=load_net(Path(os.environ['W'])/('run_'+arm)/'weights_030518.pt')
        assert net.checkpoint_step==30518 and net.ref_set=={1,2,4,6} and net.arm==('v6' if arm=='full' else 'latest')
        ef=[];df=[]
        for x in train.split(32):
            h,e,d,k,v=capture(net,x[:,:P]);ef.append(e);df.append(d)
        mapping=fit(torch.cat(ef),torch.cat(df))
        batches=[]
        for i,x in enumerate(test.split(32)):
            names,data=evaluate(net,x,mapping)
            err=np.abs(data[:,0]-data[:,1])
            assert np.isfinite(data).all() and err.mean()<.001
            print(arm,i,'mae/max',err.mean(),err.max(),flush=True)
            batches.append(data)
        np.savez(Path(os.environ['OUT'])/f'transfer_{arm}.npz',nll=np.concatenate(batches),names=names,rows=test.cpu().numpy())
        print('DONE',arm,time.time()-t0,flush=True)
if __name__=='__main__':main()
