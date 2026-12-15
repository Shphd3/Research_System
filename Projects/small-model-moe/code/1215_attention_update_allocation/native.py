"""Independent DCLM streams. Low-rank conditional writing on Qwen3, including a full-capacity reference."""
import os,time,math,json,copy
from pathlib import Path
import torch
import numpy as np
from torch.nn import functional as F
from qwen import Model,load_doc,qa_bank,query_rows,portion
from split import dense_gates,delta
from collapse import sparse
from real import load_bases
from ntp import INC,BATCH,token_groups
from telemetry import Events,write_json,save_state,store_rng,load_rng,check_events
GRID=(.00005,.00010,.00015,.00020,.00030)
# block, gate, rank source, scale, train input, center, random fixed gate
def method(block='o',gate='read',basis=None,scale=False,adapt=False,center=False,freeze=False):
    return dict(block=block,source=gate,basis=basis,scale=scale,adapt=adapt,center=center,freeze=freeze)
CONFIG=dict(dense=method(gate='none'),read=method(),random=method(freeze=True),prefix=method(gate='prefix'),
    readA=method(basis='S',scale=True,adapt=True),prefixA=method(gate='prefix',basis='S',scale=True,adapt=True),
    readS=method(basis='S',scale=True),prefixS=method(gate='prefix',basis='S',scale=True),
    prefixC=method(gate='prefix',basis='contrast'),prefixCal=method(gate='prefix',basis='contrast',scale=True),
    centerCal=method(gate='prefix',basis='contrast',scale=True,center=True),
    plainCal=method(gate='prefix',basis='plain',scale=True),readCal=method(basis='readcontrast',scale=True),
    randomCal=method(gate='prefix',basis='RND',scale=True),value=method(block='v'),valueDense=method(block='v',gate='none'))
for name,transform in [('mulCal','prefix'),('wordCal','word'),('addCal','add')]:
    CONFIG[name]={**CONFIG['prefixCal'],'modulation':transform}
CONFIG['valueRank']=method(block='v',basis='VS',scale=True,adapt=True)
CONFIG['valueMul']={**CONFIG['valueRank'],'modulation':'prefix'}
def label(arm,lr):return f'{arm}_{lr:g}'
def read(p):return json.loads(p.read_text())
def sync(device):
    if device=='cuda':torch.cuda.synchronize()
def select(path):
    assert (path/'DONE').exists()
    scores={}
    for arm in CONFIG:
        scores[arm]={}
        for rate in GRID:
            vals=[]
            for r in range(4):
                rec=read(path/f'stream{r}'/label(arm,rate)/'result.json')
                assert rec['tokens']==INC*64
                vals.append(rec['final']['all'])
            scores[arm][rate]=vals
    return {k:min(GRID,key=lambda r:(sum(t[r]),r))for k,t in scores.items()},scores
def pick_inputs(root,rank,dev):
    if dev:
        ids,docs=load_doc(root,'build',512,6144+rank*512)
        val,vdocs=load_doc(root,'sae_dev',64,1024+rank*64)
    else:
        ids,docs=load_doc(root,'build',2048,8192+rank*2048)
        toks,d=load_doc(root,'replicate',4096)
        away=set(np.load(root/'inputs/pc2_probe.npz')['doc'][::4].flatten())|set(d[:512])
        ii=[j for j,t in enumerate(d)if t not in away][rank*512:(rank+1)*512]
        assert len(ii)==512
        val,vdocs=toks[ii],d[ii]
    assert not set(docs)&set(vdocs)
    return ids,docs,val,vdocs
def score(z,prefix,gate,src):
    if src=='read':
        return F.linear(F.layer_norm(z,(z.size(-1),)),gate)
    pre=F.linear(prefix,gate)
    return pre.cumsum(dim=1)/torch.arange(1,pre.size(1)+1,device=z.device,dtype=pre.dtype).sqrt()[None,:,None]
def router(dim,rank,device):
    return torch.randn(4,dim,generator=torch.Generator().manual_seed(151219+rank)).to(device)/math.sqrt(dim)
def features(m,batch):
    return m.layers[m.i].input_layernorm(batch['h'])
def discovery(m,root,rank,x):
    # m.block = o. Each group is an independent source fragment. Derivatives are from CE over the whole native vocabulary.
    data=[]
    vh=[]
    pre=router(1024,rank,m.device)
    ro=router(m.W.shape[1],rank,m.device)
    for group in x:
        batch=m.data(group)
        out={}
        def capture(layer,inp,y):
            out['x']=inp[0].detach()
            out['y']=y.requires_grad_(True)
        hk=m.block.register_forward_hook(capture)
        try:nll=m.loss(batch)[0]
        finally:hk.remove()
        err=torch.autograd.grad(nll.mean(),out['y'])[0]
        c=out['x']
        h=features(m,batch)
        vh.append(h.flatten(0,1))
        p=dense_gates(score(c,h,pre,'prefix'))
        q=dense_gates(score(c,h,ro,'read'))
        data.append([k.detach().flatten(0,1)for k in (err,c,p,q)])
    inp={k:v[1]for k,v in load_bases(root/'rep-r2'/'basis_o.pt',m.device).items()}
    stats={}
    for name,key in [('contrast',2),('plain',None),('readcontrast',3)]:
        if key is not None:mu=torch.cat([v[key]for v in data]).mean(0)
        matrices=[]
        for r in data:
            e,c=r[:2]
            if key is None:matrix=(e.T@c)[None]
            else:matrix=torch.stack([e.T@(c*weight[:,None])for weight in (r[key]-mu).T])
            matrices.append(matrix)
        G=torch.stack(matrices).double()
        roll=G.sum(0).flatten(0,1)
        K=(roll.T@roll-G.flatten(0,2).T@G.flatten(0,2))/6
        vals,V=torch.linalg.eigh((K+K.T).cpu()*.5)
        inp[name]=V[:,-8:].flip(1).float().to(m.device)
        stats[name]=vals[-12:].flip(0).tolist()
        del G,roll,K,V
    c=torch.cat([r[1]for r in data])
    scale={k:float(c.norm()/(c@v).norm().clamp_min(1e-12)) for k,v in inp.items()}
    h=torch.cat(vh)
    inp['VS']=load_bases(root/'rep-r2'/'basis_v.pt',m.device)['S'][1]
    scale['VS']=float(h.norm()/(h@inp['VS']).norm().clamp_min(1e-12))
    return inp,scale,stats
class Increment:
    def __init__(self,m,spec,bases,rank):
        c=CONFIG[spec]
        dev=m.device
        self.spec=spec
        self.m=m
        self.cfg=c
        self.is_dense=c['source']=='none'
        self.block=getattr(m.att,c['block']+'_proj')
        self.W=torch.zeros_like(self.block.weight,requires_grad=True)
        self.items={'W':self.W}
        self.dim=self.W.size(1)if c['source']=='read'else 1024
        self.A=self.B=self.gate=None
        self.scale=1.
        if not self.is_dense:
            self.gate=router(self.dim,rank,dev).requires_grad_(not c['freeze'])
            self.items['gate']=self.gate
            if c['basis']:
                self.A=bases[0][c['basis']].clone().requires_grad_(c['adapt'])
                if c['scale']:self.scale=bases[1][c['basis']]
                self.items['A']=self.A
            self.B=torch.zeros(4,self.W.shape[0],8 if self.A is not None else self.W.size(1),device=dev,requires_grad=True)
            self.items['B']=self.B
            if 'modulation'in c:
                self.M=torch.zeros(8,1024,device=dev,requires_grad=True)
                self.items['M']=self.M
    def weight(self):
        return self.B-self.B.mean(0,keepdim=True) if self.cfg['center'] else self.B
    def optim(self,lr):
        base=[v for k,v in self.items.items()if k!='B'and v.requires_grad]
        group=[dict(params=base,lr=lr)]
        if self.B is not None:group.append(dict(params=[self.B],lr=lr*self.scale))
        return torch.optim.AdamW(group,lr=lr,weight_decay=0.,betas=(.9,.95),fused=self.m.device=='cuda')
    def forward(self,batch,mode='ref',track=False):
        aux={}
        prefix=features(self.m,batch) if self.cfg['source']=='prefix'or 'modulation'in self.cfg else None
        def intervene(module,args,out):
            x=args[0]
            common=F.linear(x,self.W)
            if track:aux['shared_rms']=common.detach().square().mean().sqrt()
            out=out+common
            if self.is_dense or mode=='off':return out
            p=dense_gates(score(x,prefix,self.gate,self.cfg['source']))
            if track:aux['load']=p.detach().mean((0,1))
            if mode=='shuffle':p=p.roll(1,0)
            z=x@self.A if self.A is not None else x
            if 'modulation'in self.cfg:
                act=self.cfg['modulation']
                cond=F.linear(prefix,self.M)if act=='word'else score(x,prefix,self.M,'prefix')
                mod=cond.tanh()
                z=z+mod if act=='add' else z*(1+mod)
            D=self.weight()
            if mode=='sparse':v=sparse(z,p,D)
            elif mode=='uniform':v=F.linear(z,D.mean(0))
            else:v=delta(z,D,p)
            if track:
                aux['expert_rms']=v.detach().square().mean().sqrt()
                aux['total_rms']=(common.detach()+v.detach()).square().mean().sqrt()
            return out+v
        h=self.block.register_forward_hook(intervene)
        try:loss,diag=self.m.loss(batch)
        finally:h.remove()
        return loss,aux,diag
@torch.no_grad()
def evaluate(m,arm,batch,masks,panels=None,mode='ref'):
    def measure(b):
        if arm is None:return m.loss(b)[0]
        return arm.forward(b,mode=mode)[0]
    ce=torch.cat([measure(portion(batch,i,i+8))for i in range(0,len(batch['h']),8)]).double()
    assert ce.isfinite().all()
    vals={k:float(ce[v].mean())for k,v in masks.items()if v.any()}
    if panels:
        for k,b in panels.items():
            ans=measure(b)
            vals[k]=float(ans.mean())
    return vals,ce.cpu().numpy()

def train(m,spec,bases,rank,lr,tr,val,masks,panels,p,tiny=False,debug=False):
    dev=m.device
    branch=Increment(m,spec,bases,rank)
    opt=branch.optim(lr)
    params=[v for v in branch.items.values()if v.requires_grad]
    params_n=sum(v.numel()for v in params)
    steps=tr['y'].numel()//INC
    def snap(j):
        return dict(state={k:v.detach() for k,v in branch.items.items()},opt=opt.state_dict(),step=j,tokens=j*INC,rank=rank,
                    arm=spec,config=branch.cfg,scale=branch.scale,lr=lr,rng=store_rng(dev))
    def part(j):return portion(tr,(j-1)*8,j*8)
    if tiny:
        with torch.no_grad():
            old=m.loss(part(1))[0]
            q=branch.forward(part(1))[0]
            assert torch.equal(old,q)
    def one(j):
        opt.zero_grad(set_to_none=True)
        l,aux,_=branch.forward(part(j),track=True)
        ce=l.mean()
        ce.backward()
        with torch.no_grad():
            old=[v.detach().clone() for v in params]
            opt.step()
            norms=torch.stack([(v-a).norm() for v,a in zip(params,old)])
            report=dict(loss=float(ce),step_norm=float(norms.norm()),common_norm=float(norms[0]),w_grad=float(branch.W.grad.norm()))
            if branch.B is not None:
                report.update(load=aux['load'].tolist(),expert_step=float(norms[-1]),expert_grad=float(branch.B.grad.norm()))
                if branch.gate.requires_grad:report['gate_grad']=float(branch.gate.grad.norm())
            return report
    ev=Events(p)
    sync(dev)
    if dev=='cuda':torch.cuda.reset_peak_memory_stats()
    wall=time.monotonic()
    t=wall
    elapsed=0.
    history=[];moves=[];initial={}
    for j in range(1,steps+1):
        rec=one(j)
        if j==1:
            sync(dev)
            elapsed+=time.monotonic()-t
            with torch.no_grad():
                _,amplitude,_=branch.forward(part(1),track=True)
                initial={k:float(x) for k,x in amplitude.items()if 'rms' in k}
                if 'gate_grad'in rec:assert rec['gate_grad']==0.
            sync(dev)
            t=time.monotonic()
        if tiny and j==2:
            save_state(p/'resume.pt',snap(j))
            match=one(3)
            after=[v.detach().clone()for v in params]
            loaded=torch.load(p/'resume.pt',weights_only=True,map_location=dev)
            assert loaded['tokens']==j*INC
            with torch.no_grad():
                for k,v in branch.items.items():v.copy_(loaded['state'][k])
            opt.load_state_dict(loaded['opt'])
            load_rng(loaded['rng'])
            ev.close()
            ev=Events(p)
        if tiny and j==3:
            assert abs(rec['loss']-match['loss'])<1.e-6 and all(torch.allclose(v,a,atol=1.e-7,rtol=1.e-5)for v,a in zip(params,after))
        ev.log(j,j*INC,INC,rec['loss'],lr,extra={'branch_rate':lr*branch.scale,'step_norm':rec['step_norm']})
        moves.append(rec)
        if j in (128,steps):
            sync(dev)
            elapsed+=time.monotonic()-t
            v,arr=evaluate(m,branch,val,masks,panels)
            history.append(dict(step=j,tokens=INC*j,measurements=v,train_s=elapsed))
            sync(dev)
            t=time.monotonic()
    ev.close()
    total=time.monotonic()-wall
    peak=torch.cuda.max_memory_allocated()if dev=='cuda'else 0
    assert steps*INC==tr['y'].numel()
    save_state(p/'final.pt',snap(steps))
    np.save(p/'eval.npy',arr)
    out=dict(block=branch.cfg['block'],arm=spec,config=branch.cfg,steps=steps,tokens=steps*INC,params=params_n,
            params_all=sum(z.numel() for z in branch.items.values()),lr=lr,scale=branch.scale,first=initial,trace=moves,
            hist=history,final=v,seconds=total,train_s=elapsed,peak=peak)
    if tiny or debug:
        sample=portion(val,0,8)
        with torch.no_grad():
            actual=branch.forward(sample,'sparse')[0].cpu().numpy()
            max_err=float(np.abs(arr[:8]-actual).max())
            assert max_err<.001,max_err
            out['sparse_err']=max_err
            if not branch.is_dense and debug:
                for mode in ['uniform','shuffle','off']:
                    scores,ce=evaluate(m,branch,val,masks,None,mode)
                    out[mode]=scores
    write_json(p/'result.json',out)
    return out
def qualify(m,root,out,rank):
    tiny=m.data(load_doc(root,'sae_dev',32,2100)[0])
    val=portion(tiny,0,8)
    masks={'all':torch.ones_like(val['y'],dtype=torch.bool)}
    # Exercise every forward variant. The projection is frozen during this engineering check.
    D=load_bases(root/'rep-r2/basis_o.pt',m.device)
    shared={k:D['S'][1]for k in ['contrast','plain','readcontrast','RND','S']}
    shared['VS']=load_bases(root/'rep-r2'/'basis_v.pt',m.device)['S'][1]
    bases=(shared,{k:2. for k in shared})
    for k in ['prefixCal','readA','value','centerCal','mulCal','wordCal','addCal','valueRank','valueMul']:
        p=out/('smoke_'+k)
        r=train(m,k,bases,rank,.0001,tiny,val,masks,None,p,True)
        assert r['tokens']==4*INC
        print('smoke',k,r['sparse_err'],check_events(p,4,INC*4)['count'])
def work(root,out,rank,stage):
    start=time.monotonic()
    dev=stage=='largedev'
    p=out/f'stream{rank}'
    p.mkdir()
    m=Model('o')
    check=m.verify(load_doc(root,'sae_dev',2)[0])
    qualify(m,root,p,rank)
    if dev:
        plans=[(arm,rate)for arm in CONFIG for rate in GRID]
    else:
        best,table=select(root/('largedev-'+os.environ.get('LDEV_VERSION',os.environ['ATTEMPT'])))
        write_json(p/'choice.json',dict(rates=best,scores=table))
        plans=list(best.items())
    plans=[plans[i]for i in np.random.default_rng(1515+rank).permutation(len(plans))]
    train_ids,docs,val_ids,evaldocs=pick_inputs(root,rank,dev)
    tr=m.data(train_ids)
    val=m.data(val_ids)
    masks=token_groups(root,val_ids,m.device)
    panels=None
    if not dev:
        bank=qa_bank(root)
        panels={f'{key}_{o}':m.qa(query_rows(bank,key,rank+4,o))for key in ('common_eval','tail_eval')for o in [0,1]}
    initial,raw=evaluate(m,None,val,masks,panels)
    d,dids=load_doc(root,'sae_fit',8,256,True)
    assert not set(dids.flatten())&(set(docs)|set(evaldocs))
    ts=time.monotonic()
    A,scale,stats=discovery(m,root,rank,d)
    sync(m.device)
    dtime=time.monotonic()-ts
    save_state(p/'directions.pt',dict(dirs=A,scales=scale,eig=stats,seed=151219+rank))
    np.save(p/'start.npy',raw)
    np.savez(p/'mask.npz',**{k:v.cpu().numpy() for k,v in masks.items()})
    write_json(p/'manifest.json',dict(train=docs.tolist(),validation=evaldocs.tolist(),discovery=dids.tolist(),
         plans=plans,seed=151219+rank,parent='model_qwen3_0p6b_base_official_a5',start=initial,
         check=check,discovery_s=dtime,eig=stats,scales=scale,train_count=tr['y'].numel(),eval_count=val['y'].numel()))
    print('selection',rank,scale,'time',dtime)
    for j,(arm,rate) in enumerate(plans):
        path=p/label(arm,rate)
        v=train(m,arm,(A,scale),rank,rate,tr,val,masks,panels,path,False,not dev)
        print(rank,j+1,'of',len(plans),arm,rate,v['final']['all'],round(v['train_s'],2),'elapsed',round(time.monotonic()-start,1))
        if j==0:check_events(path,v['steps'],v['tokens'])
    return dict(arm_count=len(plans),tokens_per_arm=tr['y'].numel(),eval_tokens=val['y'].numel(),initial=initial)
if __name__=='__main__':
    import attention_inputs
    attention_inputs.hide_unavailable_extensions()
    root=Path(os.environ['ROOT'])
    model=Model('o',device='cpu')
    save=root/os.environ['DRY_PATH']
    save.mkdir()
    qualify(model,root,save,0)
    # Engineering calibration uses development fragments only. No production positions are scored.
    x=load_doc(root,'sae_dev',24,2200)[0].reshape(3,8,65)
    A,scale,stats=discovery(model,root,0,x)
    assert min(scale.values())>0
    print('calibration working',scale)
