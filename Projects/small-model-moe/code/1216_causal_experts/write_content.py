"""A10. Intervene only on the vectors being written, holding q, h, weights and the pointer fixed."""
from util import *
from alias_audit import panel,rate,restore,datasets,verify,dump
from operator_memory import _RMS_EPS
from torch.nn import functional as F
import torch,sys

def masks(device):
    ids=torch.arange(35,device=device)
    def include(positions):
        return (ids[:,None]==torch.tensor(positions,device=device)).any(1)
    # Position 34 is the already generated answer, downstream of the only read we audit.
    prefix=(ids>0)&(ids<34)
    role=dict(tools=include([9,15,21,27]),people=include([6,12,18,24]),question=include([30,31,32,33]))
    role['other']=prefix&~sum(x.int() for x in role.values()).bool()
    assert torch.equal(sum(x.long() for x in role.values()),prefix.long())
    role['except_tools']=prefix&~role['tools']
    return prefix.float(),{k:v.float() for k,v in role.items()}

@torch.inference_mode()
def effects(m,pack,p,partial=False):
    assert not m.training and getattr(m,'extension',None) is None
    assert m.innovation_content in ('event','err')
    iserr=m.innovation_content=='err'
    master,sub=masks(pack[0].device)
    arms=dict(event=0.*master,err=master,half=.5*master)
    for k,mv in sub.items(): arms[k]=master-mv if iserr else mv
    own=m.innovation_content
    chunks={}
    def collect(k,v):chunks.setdefault(k,[]).append(v.detach())
    for h,rows in enumerate(pack[0].split(64)):
        if partial and h>=3:break
        x=rows[:,:-1]
        t=33
        ids=torch.arange(len(rows),device=x.device)
        pos=torch.full((len(rows),),t,dtype=torch.long,device=x.device)
        y=rows[:,34];sibling=pack[0][torch.as_tensor(p['sibling'][h*64:h*64+len(rows)],device=x.device),34]
        def prob(parts):return m.distribution(parts,x,pos)[:,0]
        record=[]
        hook=m.lm_head.register_forward_hook(lambda layer,args,res:record.append(res.float()))
        try:
            with torch.autocast('cuda',torch.bfloat16):base,full,info=m.traces(x)
        finally:hook.remove()
        assert len(record)==1 and info['u'].shape[1]==35
        raw=prob(full)
        collect('raw',raw.argmax(-1))
        collect('write',info['weight'][:,:34])
        collect('r',info['r'][:,33])
        with torch.autocast('cuda',torch.bfloat16):
            observed=F.embedding(x,m.salient_u).float()
            exp=torch.matmul(base[0][:,:-1].exp().to(m.salient_u.dtype),m.salient_u).float()
            exp=F.pad(exp,(0,0,1,0))
            for name,coef in arms.items():
                v=observed-exp*coef[None,:,None]
                sums=(v*info['weight'][...,None]).cumsum(1)
                u=sums*torch.rsqrt(sums.square().mean(-1,keepdim=True)+_RMS_EPS)
                if name==own:torch.testing.assert_close(u[:,:34],info['u'][:,:34],atol=1.e-6,rtol=1.e-6)
                logits=m.revise(record[0],u,info['r'])
                P=prob((logits.log_softmax(-1),*base[1:]))
                if name==own:torch.testing.assert_close(P,raw,atol=1.e-6,rtol=1.e-6)
                if partial and name in ('err','event'):
                    override='residual' if name=='err' else 'noerror'
                    ref=prob(m.predict(x,(override,)))
                    torch.testing.assert_close(P,ref,atol=1.e-6,rtol=1.e-6)
                lp=P.clamp_min(1.e-35).log()
                collect(name,P.argmax(-1))
                collect(name+'_margin',lp[ids,y]-lp[ids,sibling])
                collect(name+'_nll',-lp[ids,y])
    z={k:torch.cat(v).cpu().numpy() for k,v in chunks.items()}
    assert all(np.isfinite(v).all() for v in z.values()) and np.array_equal(z['raw'],z[own])
    return z,list(arms)

def scores(z,p,arms):
    y=p['answer'];tail=p['mask']==2;diff=p['special']
    assert (tail&diff).sum()==768 and (tail&~diff).sum()==2304
    rows=[]
    for key in arms:
        rec=dict(change=key)
        for name,mask in [('regular',p['mask']==0),('head',(p['mask']==1)&diff),('specific',tail&diff),('shared',tail&~diff)]:
            rec[name]=rate(z[key],y,mask)
            rec[name+'_nll']=float(z[key+'_nll'][mask].mean(dtype=np.float64))
        rec['margin']=float(z[key+'_margin'][tail&diff].mean(dtype=np.float64))
        rows.append(rec)
    return rows

def main(tags,dst,partial):
    out=ROOT/dst;out.mkdir()
    shutil.copy(__file__,out)
    records=[];evidence={}
    for w in ([101] if partial else [101,102]):
        d=ROOT/f'corpus_alias_nested{w}';verify(d)
        evidence[d.name]=sha(d/'manifest.json')
        truth=json.load(open(d/'truth.json'))
        pack=datasets(d.name,'dev','cuda')
        p=panel(pack,truth,'nested')
        assert np.isin(pack[0][:,[9,15,21,27]].cpu().numpy(),truth['tool_ids']).all()
        for tag in tags:
            stage,j=tag.split('.');tr=ROOT/f'{stage}_nested{w}'
            assert (tr/'manifest.json').exists()
            manifest=json.load(open(tr/'manifest.json'))
            evidence[tr.name]=sha(tr/'manifest.json')
            arm=sum(json.load(open(tr/(stage+'.json')))['queues'],[])[int(j)]
            addr=tr/f's{w+2000}_{arm}'
            for fn in ('metrics.json','dev.npz','final.pt','config.json'):
                assert sha(addr/fn)==manifest['files'][addr.name+'/'+fn]
            m=restore(addr)
            saved=np.load(addr/'dev.npz')
            z,keys=effects(m,pack,p,partial)
            assert np.array_equal(saved['pred'][:len(z['raw'])],z['raw'])
            np.savez_compressed(out/f'{tag}_{w}.npz',**z)
            if not partial:
                for rec in scores(z,p,keys):
                    records.append(dict(tag=tag,world=w,writing=m.innovation_content,**rec))
            print('replay matched',tag,w,len(z['raw']),flush=True)
    if not partial:dump(out/'scores.csv',records)
    seal(out,dict(partial=partial,evidence=evidence,split='dev'))

if __name__=='__main__':
    torch.backends.cuda.matmul.allow_tf32=True
    torch.backends.cudnn.allow_tf32=True
    torch.backends.cudnn.deterministic=True
    main(sys.argv[2:],sys.argv[1],sys.argv[1].endswith('check'))

