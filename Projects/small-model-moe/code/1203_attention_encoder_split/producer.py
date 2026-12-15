"""Direct K/V producer split on a disjoint real DCLM shard; rank-one per native head."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace
from datetime import datetime, timezone

import torch
from torch.nn import functional as F
from train import LM, Windows, SummaryWriter, autocast, evaluate, optimizer_for, rate_at, sync, log_train, write_json

RUN=Path('/data/250010109/MoE_Router/experiments/1203_attention_encoder_split/producer')
VIEW=Path('/data/250010109/training_data_views/dclm_pair_v1')
MODES=('whole','v_spectral','kv_spectral','kv_random')


def project(x, directions):
    # Keep each head separate; projections across SDPA heads need not commute.
    h=x.reshape(*x.shape[:-1], *directions.shape)
    return ((h*directions).sum(-1,keepdim=True)*directions).flatten(-2)


class Producer(LM):
    def __init__(self,args,mode):
        super().__init__(args)
        self.mode, self.step, self.mix=mode,0,0.
        heads=self.d//args.head_dim
        for name in ['k','v']:
            self.register_buffer('moment_'+name,torch.zeros(heads,args.head_dim,args.head_dim,dtype=torch.float64))
            self.register_buffer('dir_'+name,torch.zeros(heads,args.head_dim))
        self.spectrum={}

    @torch.no_grad()
    def learn(self,k,v):
        for x,name in [(k,'k'),(v,'v')]:
            h=x.detach().reshape(-1,self.dir_k.shape[0],self.dir_k.shape[1]).transpose(0,1).double()
            gram=getattr(self,'moment_'+name)
            gram.add_(torch.bmm(h.transpose(1,2),h))
            if self.step==32:
                vals,vecs=torch.linalg.eigh(gram)
                top=vecs[:,:,-1]
                gen=torch.Generator(device='cpu').manual_seed(991+int(name=='v'))
                random=F.normalize(torch.randn(top.shape,generator=gen,dtype=torch.float64),dim=1).to(top.device)
                chosen=random if self.mode=='kv_random' else top
                getattr(self,'dir_'+name).copy_(chosen)
                energy=(chosen[:,None,:]@gram@chosen[:,:,None]).flatten() / vals.sum(1)
                self.spectrum[name]={'top_fraction':(vals[:,-1]/vals.sum(1)).tolist(),'chosen_fraction':energy.tolist()}

    def forward(self,ids,mute=None,probe=None):
        x=self.embed(ids)+self.pos(torch.arange(ids.shape[1],device=ids.device))
        for i,block in enumerate(self.blocks):
            if i<self.boundary:
                x=block(x,ids,None,None,None);continue
            if i==self.boundary:
                k,v=self.mem_kv(self.mem_norm(x)).chunk(2,dim=-1)
                if self.training and self.step<=32:
                    self.learn(k,v)
                if self.mix>0:
                    vc=project(v,self.dir_v.to(v.dtype))
                    kc=project(k,self.dir_k.to(k.dtype)) if self.mode.startswith('kv') else k
                    kt=k-kc if self.mode.startswith('kv') else k
            h=block.norm1(x)
            qc=block.q_common(h)
            qs=block.q_special(h)+block.experts(h,h,ids,None,None)
            if self.mix<1:
                base=.5*(block.attention(qc,k,v)+block.attention(qs,k,v))
            if self.mix>0:
                split=block.attention(qc,kc,vc)+block.attention(qs,kt,v-vc)
                a=split if self.mix==1 else (1-self.mix)*base+self.mix*split
            else:
                a=base
            x=x+block.out(a)
            x=x+block.ff(block.norm2(x))
        return F.linear(self.norm(x),self.embed.weight)

    @torch.no_grad()
    def commutation(self,ids):
        x=self.embed(ids)+self.pos(torch.arange(ids.shape[1],device=ids.device))
        for block in self.blocks[:self.boundary]:
            x=block(x,ids,None,None,None)
        k,v=self.mem_kv(self.mem_norm(x)).chunk(2,-1)
        block=self.blocks[self.boundary]
        q=block.q_common(block.norm1(x))
        # Run the same operator in FP64, independent of the BF16 training kernel.
        q,k,v=q.double(),k.double(),v.double()
        p=self.dir_v.double()
        before=block.attention(q,k,project(v,p))
        after=project(block.attention(q,k,v),p)
        return {'max_abs':float((before-after).abs().max()),'output_max':float(before.abs().max()),
                'max_abs_when_splitting_key':float((before-block.attention(q,project(k,self.dir_k.double()),project(v,p))).abs().max())}


def fit(mode,seed,root):
    args=SimpleNamespace(arm='sharedkv_pre_e4',seed=seed,steps=256,batch=8,seq=128,vocab=151936,
        width=96,wide_width=192,head_dim=32,layers=4,eval_every=64,eval_batches=32,lr=.001,
        dtype='uint32',device='cuda',train_bin=str(VIEW/'train/global-shard_01_of_10/local-shard_0_of_10_shard_00000002_processed.bin'),
        val_bin=str(VIEW/'validation/validation.bin'))
    out=root/f'{mode}_{seed}';out.mkdir(parents=True,exist_ok=True)
    if (out/'result.json').is_file():
        return
    torch.manual_seed(seed)
    device=torch.device('cuda')
    data=Windows(args);model=Producer(args,mode).to(device);opt=optimizer_for(model,args)
    writer=SummaryWriter(str(out/'tensorboard'));progress=out/'history.jsonl'
    records=[];elapsed=evaltime=0.;grad=None
    for step in range(args.steps+1):
        model.step=step
        model.mix=0. if mode=='whole' else min(1.,max(0.,(step-32)/32))
        if step:
            sync(device);t0=perf_counter();model.train();opt.zero_grad(set_to_none=True)
            x,y=data.batch_at('train',step-1,device)
            lr=rate_at(args,step)
            for pg in opt.param_groups:
                pg['lr']=lr
            with autocast(device):
                logits=model(x)
                loss=F.cross_entropy(logits.flatten(0,1).float(),y.reshape(-1))
            loss.backward()
            del logits
            grad=float(torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True))
            opt.step();sync(device);elapsed+=perf_counter()-t0
            row=dict(event='train',step=step, tokens=step*1024,batch_tokens=1024,loss=float(loss.detach()),lr=lr,grad_norm=grad,train_seconds=elapsed)
            log_train(writer,row);del loss
            with progress.open('a') as f:f.write(json.dumps(row)+'\n')
        if step%64==0:
            sync(device);t0=perf_counter()
            met,_=evaluate(model,data,args,device,args.eval_batches)
            sync(device);evaltime+=perf_counter()-t0
            ev=dict(step=step,tokens=step*1024,metrics=met,train_seconds=elapsed,eval_seconds=evaltime)
            records.append(ev)
            for group,val in met.items():writer.add_scalar('validation/'+group+'_nll',val['nll'],step*1024)
            with progress.open('a') as f:f.write(json.dumps(dict(event='eval',**ev))+'\n')
    diag=model.commutation(data.batch_at('val',0,device)[0])
    ck=out/'final.pt';tmp=out/'final.tmp.pt'
    torch.save(dict(model=model.state_dict(),optimizer=opt.state_dict(),mode=mode,step=step,args=vars(args),data=data.identity),tmp)
    os.replace(tmp,ck)
    rec=dict(seed=seed,mode=mode,source_hash=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
             train_hash=hashlib.sha256(Path(__file__).with_name('train.py').read_bytes()).hexdigest(),
             args=vars(args),data=data.identity,gpu=torch.cuda.get_device_name(),pytorch=torch.__version__,
             detected=model.spectrum,commutation=diag,history=records,train_seconds=elapsed,last_grad_norm=grad,
             parameters=sum(p.numel() for p in model.parameters()),peak_bytes=torch.cuda.max_memory_allocated(),finished=datetime.now(timezone.utc).isoformat())
    write_json(out/'result.json',rec);writer.close()
    print(seed,mode,records[-1]['metrics']['all']['nll'],records[-1]['metrics']['tail']['nll'],elapsed,flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--out',type=Path,default=RUN)
    dest=p.parse_args().out
    torch.set_num_threads(2)
    for seed in [61,73]:
        for mode in (MODES if seed==61 else MODES[::-1]):
            fit(mode,seed,dest)
