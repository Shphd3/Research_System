"""Fresh layer-matched SAE and one-layer masked attention on held-out two-hop sequences."""
import argparse,hashlib,json
from pathlib import Path
from collections import defaultdict
import numpy as np,pandas as pd,torch
from torch import nn
from torch.nn import functional as F
from b_panels import B
from a_data import Dataset,OUT,DIGITS,TOK,inputs,tensor
from a_model import LookupModel,H,HEAD

def output_bases(model,layer):
    a=model.layers[layer].attn
    w=a.qkv.weight.float()+model.updates[str(layer)].weight()
    v=w[-8*HEAD:];o=a.o_proj.weight.float();pool=[]
    for h in range(H):
        oh=o[:,h*HEAD:(h+1)*HEAD];vh=v[(h//2)*HEAD:(h//2+1)*HEAD,:]
        q,r=torch.linalg.qr(oh,mode='reduced');_,s=torch.linalg.qr(vh.T,mode='reduced')
        u,_,_=torch.linalg.svd(r@s.T,full_matrices=False);high=q@u[:,:int(np.ceil(.3*HEAD))]
        pool.append(oh-high@(high.T@oh))
    return torch.stack(pool)
@torch.inference_mode()
def collect(model,trained,split,idsel,seed,grabs,step,dual=False):
    panel=Dataset(split);storage=defaultdict(list); reads=[];bases={} if dual else {l:output_bases(model,l) for l in (13,15)}
    prompts=[];combos=[];evidence=[]
    for ix in np.array_split(idsel,max(1,len(idsel)//32)):
        rows=panel.take(ix);a,u=inputs(rows,'explicit')
        pred=trained.scores(tensor(a,'cuda'),tensor(u,'cuda'),DIGITS)[:,0].argmax(-1).cpu().numpy()
        ids,pos=inputs(rows,'explicit',pred);inp=tensor(ids,'cuda');_,cap=model.forward_features(inp,capture=(13,15))
        prompts.extend(ids.tolist());combos.extend(rows['combo']);evidence.extend(rows['evidence_pos'])
        for l,t in cap.items():
            a=model.layers[l].attn
            if dual:
                tail=t['tail_write'].float()
                q,k,_=t['tail']
            else:
                q,k=t['q'],t['k']
                v=a.attend(q,k,t['v']).float().view(*ids.shape,H,HEAD)
                tail=torch.einsum('bthd,hod->bto',v,bases[l])
            if grabs:storage[l].append(tail[:,1:].cpu().half().numpy())
            for label,col in (('first_hop',0),('second_hop',1)):
                query=q.transpose(1,2)[torch.arange(len(ix)),pos[:,col]].float()
                logits=torch.einsum('bhd,bhtd->bht',query,k.repeat_interleave(2,1).float())*HEAD**-.5
                logits.masked_fill_(torch.arange(ids.shape[1],device='cuda')[None,None,:]>tensor(pos[:,col],'cuda')[:,None,None],-torch.inf)
                mass=logits.softmax(-1).mean(1);nonfirst=logits[:,:,1:].softmax(-1).mean(1)
                vals=nonfirst.gather(1,tensor(rows['evidence_pos']-1,'cuda'))
                if split=='test':
                    for j,index in enumerate(ix): reads.append(dict(seed=seed,case=f'test-{index:05}',combo=int(rows['combo'][j]),checkpoint=step,layer=l,probe=label,pos0_mass=float(mass[j,0]),hop1_mass=float(vals[j,0]),hop2_mass=float(vals[j,1]),pos0_energy_fraction=float(tail[j,0].square().sum()/tail[j].square().sum())))
    return {l:np.concatenate(v) for l,v in storage.items()},reads,np.array(prompts),np.array(combos),np.array(evidence)
class SAE(nn.Module):
    def __init__(self,d=1024,k=1024):
        super().__init__();self.enc=nn.Linear(d,k);self.dec=nn.Linear(k,d)
        self.dec.weight.data.copy_(self.enc.weight.T)
    def forward(self,x):
        vals,idx=self.enc(x).relu().topk(16,-1);z=torch.zeros(*x.shape[:-1],self.enc.out_features,device=x.device).scatter_(-1,idx,vals)
        return z,self.dec(z)
class Forecaster(nn.Module):
    def __init__(self,width):
        super().__init__();self.query=nn.Linear(width,32);self.key=nn.Linear(width,32);self.val=nn.Linear(width,32);self.out=nn.Linear(32,width)
    def forward(self,x,local=False):
        q,k,v=self.query(x),self.key(x),self.val(x)
        logits=q@k.transpose(-1,-2)/32**.5
        mask=torch.ones(logits.shape[-2:],device=x.device,dtype=torch.bool)
        mask=mask.tril() if not local else mask.fill_(False).fill_diagonal_(True)
        a=logits.masked_fill(~mask,-torch.inf).softmax(-1);return self.out(a@v),a
def fit_probe(train,test,combo,seed,folder,l,keys,evidence,ids):
    # Input/target share learned dictionary. Fit scale and projection on training only.
    # Full 1024-D targets; the lag-only arm has the same 4 matrices and update count.
    mu=train.mean((0,1));rms=(train-mu).square().mean().sqrt().clamp_min(1e-6)
    train=(train-mu)/rms;test=(test-mu)/rms
    losses={};models={};preds={}
    for name,local in (('all_past',False),('most_recent_only',True)):
        torch.manual_seed(seed+53);m=Forecaster(train.shape[-1]).cuda();opt=torch.optim.AdamW(m.parameters(),lr=.003)
        gen=torch.Generator(device='cuda').manual_seed(seed+653)
        for it in range(220):
            x=train[torch.randint(len(train),(32,),device='cuda',generator=gen)];pred,_=m(x[:,:-1],local);loss=F.mse_loss(pred,x[:,1:])
            opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():
            pr,_=m(test[:,:-1],local);losses[name]=(pr-test[:,1:]).square().mean((1,2)).cpu().numpy();preds[name]=pr
        models[name]=m;torch.save(m.state_dict(),folder/f'probe_{l}_{name}.pt')
    desc=[]
    for i in range(3):
        m=models['all_past'];xx=test[i:i+1,:-1].clone().requires_grad_();p,a=m(xx)
        # Only features active in the actual target; rank by normalized activity.
        top=test[i,-1].topk(4).indices
        edges=[]
        for f in top:
            g=torch.autograd.grad(p[0,-1,f],xx,retain_graph=True)[0][0]
            attr=g*(xx[0]+mu/rms);flat=attr.abs().flatten().topk(8).indices
            for loc in flat.cpu().tolist():
                t,j=divmod(loc,xx.shape[-1]);edges.append(dict(source_pos=t+1,source_feature=j,target_feature=int(f),signed_grad_x_activation=float(attr[t,j].detach())))
        np.savez_compressed(folder/f'map_L{l}_{i}.npz',attention=a[0].detach().cpu().numpy(),tokens=np.asarray([TOK.id_to_token(int(t)) for t in ids[i][1:]]),target_feature=top.cpu().numpy(),evidence=evidence[i],source_mask='positions start at 1; row t predicts position t+1')
        desc.append(dict(case=keys[i],layer=l,text=TOK.decode(ids[i].tolist(),skip_special_tokens=False),source_pos=evidence[i].tolist(),edges=edges))
    return losses,desc
def run(seed,dual=False):
    torch.set_num_threads(2);torch.backends.cuda.matmul.allow_tf32=False
    folder=B/((f'dualactual_seed{seed}') if dual else f'lookup_seed{seed}');folder.mkdir(exist_ok=True)
    path=OUT/(f'dual_{seed}' if dual else f'explicit_{seed}')/'adapter.pt'
    verdict=json.loads((path.parent/'result.json').read_text())
    hist=json.loads((path.parent/'validation.json').read_text())
    assert len(hist)>=2 and min(h['z_accuracy'] for h in hist[-2:])>=.8, hist
    if dual:
        from a_dual import load_true_tail_probe
        m=load_true_tail_probe(seed);before=load_true_tail_probe(seed,before=True)
    else:
        m=LookupModel.from_checkpoint(path);before=LookupModel(seed).requires_grad_(False)
    sel={s:np.random.default_rng(120207).choice(len(Dataset(s)),n,replace=False) for s,n in [('train',512),('test',256)]}
    train,_,_,_,_=collect(m,m,'train',sel['train'],seed,True,'trained',dual)
    test,reads,ids,combo,evidence=collect(m,m,'test',sel['test'],seed,True,'trained',dual)
    _,before_reads,_,_,_=collect(before,m,'test',sel['test'],seed,False,'before',dual)
    del m,before;torch.cuda.empty_cache();pd.DataFrame(reads+before_reads).to_csv(folder/'attention.csv',index=False)
    features=[];cases=[];score=[];std=[]
    keys=[f'test-{i:05}' for i in sel['test']]
    for l in (13,15):
        torch.manual_seed(seed);x=torch.tensor(train[l],device='cuda',dtype=torch.float32);y=torch.tensor(test[l],device='cuda',dtype=torch.float32)
        mu=x.mean((0,1));rms=(x-mu).square().mean().sqrt().clamp_min(1e-8);xt=(x-mu)/rms;yt=(y-mu)/rms
        sae=SAE().cuda();opt=torch.optim.Adam(sae.parameters(),lr=.001);flat=xt.flatten(0,1)
        for it in range(350):
            v=flat[torch.randint(len(flat),(256,),device='cuda')];_,rec=sae(v);loss=F.mse_loss(rec,v)
            opt.zero_grad();loss.backward();opt.step()
        with torch.no_grad():
            z,re=sae(yt);ztr,_=sae(xt)
            err=(yt-re)*rms; reconerr=err.square().sum((1,2));baseline=(y-mu).square().sum((1,2));l0=(z!=0).sum(-1).float().mean(1)
            np.savez_compressed(folder/f'residual_L{l}.npz',ids=keys,decision_error=err[:,-1].cpu().half().numpy(),token_error_energy=err.square().sum(-1).cpu().numpy())
            for i,k in enumerate(keys):features.append(dict(case=k,combo=int(combo[i]),layer=l,relative_sse=float(reconerr[i]/baseline[i]),l0=float(l0[i]),seed=seed))
        torch.save(dict(state=sae.state_dict(),mean=mu.cpu(),rms=rms.cpu(),k=16,width=1024,source_sha256=hashlib.sha256(path.read_bytes()).hexdigest()),folder/f'fresh_SAE_L{l}.pt')
        losses,percase=fit_probe(ztr.detach(),z.detach(),combo,seed,folder,l,keys,evidence,ids)
        cases.extend(percase)
        for j,k in enumerate(keys):score.append(dict(case=k,combo=int(combo[j]),seed=seed,layer=l,history_mse=float(losses['all_past'][j]),lag1_mse=float(losses['most_recent_only'][j])))
    pd.DataFrame(features).to_csv(folder/'reconstruction.csv',index=False);pd.DataFrame(score).to_csv(folder/'forecast.csv',index=False)
    (folder/'map_cases.json').write_text(json.dumps(cases,indent=2))
    print('synthetic completed',seed,len(score),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('seed',type=int);p.add_argument('--dual',action='store_true');args=p.parse_args();run(args.seed,args.dual)
