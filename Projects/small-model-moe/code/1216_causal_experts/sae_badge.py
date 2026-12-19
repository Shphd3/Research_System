"""Transfer a hidden feature selected on DEV badges to EVAL flags with the same tool pairs."""
import sys,torch
from util import *
from confirm import restore
from real_results import dump
from sae_fit import fit,check,TopKSAE,dense_codes
from torch.nn import functional as F

ARM='risk_all_10_queries_sig_diff_2_54_gridpast1'
def origin(w):
    data=ROOT/('corpus_badge'+str(w))
    d=ROOT/f's11_w{w}'/f's{2000+w}_{ARM}'
    for r in [data,d.parent]:
        files=json.load(open(r/'manifest.json'))['files']
        for name,val in files.items():
            if r==data or name.startswith(d.name+'/'):assert val==sha(r/name)
    cfg=json.load(open(d/'config.json'))
    assert cfg['data']==data.name and cfg['dataset_sha256']==sha(data/'manifest.json') and cfg['rows']==65536
    meta=dict(lm=sha(d/'final.pt'),hook='traces.u FP32, t=33, prefix stops before answer',
              data=str(data),data_sha=cfg['dataset_sha256'],model=str(d))
    return restore(d).requires_grad_(False),data,meta

@torch.no_grad()
def extract(m,data,part,q=None):
    rows=np.load(data/(part+'.npy'))
    if q is not None:
        info=np.load(data/(part+'_meta.npy'))
        sel=info[:,0]==q
        assert np.array_equal(sel[::2],sel[1::2])
        rows=rows[sel]
        info=info[sel]
    doc=torch.tensor(rows.astype(np.int64),device='cuda')
    pack=[]
    for a in doc.split(512):
        x=a[:,:34]
        zs=[]
        hk=m.lm_head.register_forward_hook(lambda mod,args,out:zs.append(out[:,-1]))
        try:base,revised,trace=m.traces(x)
        finally:hk.remove()
        u=trace['u'][:,-1]
        gate=trace['r'][:,-1]
        if q is None:
            pack.append(u)
        else:
            assert not (x==a[:,34,None]).any()
            weights=base[1][:,-1,0]
            y=a[:,34]
            expected=m.revise(zs[0],u,gate)
            gold=m.target(revised,x,a[:,1:35])[:,-1]
            # Neither recipient nor twin answer occurs in this prefix.
            chk=weights.log()+expected.log_softmax(-1).gather(1,y[:,None])[:,0]
            torch.testing.assert_close(gold,chk,atol=3e-6,rtol=1e-5)
            probs=m.distribution(revised,x,torch.full_like(y,33))[:,0]
            mass=(base[2][:,:,-1]*base[1][:,-1,1:,None]).sum(1)
            address=torch.zeros_like(probs).scatter_add(1,x,mass)
            torch.testing.assert_close(probs,address+weights[:,None]*expected.softmax(-1),atol=1.e-6,rtol=1.e-5)
            pack.append((u,gate,zs[0],weights[:,None],address))
    if q is None:return torch.cat(pack)
    u,r,z,p,addr=[torch.cat(t) for t in zip(*pack)]
    i=torch.arange(len(doc),device='cuda')
    alt=i^1
    tt=torch.as_tensor(info[:,2],device='cuda')
    orig=torch.as_tensor(info[:,3],device='cuda')
    tool=doc[i,9+6*tt]
    assert torch.equal(doc[alt,9+6*orig],tool) and not (tool==tool[alt]).any()
    assert torch.equal(doc[:,:34].sort(-1).values,doc[alt,:34].sort(-1).values)
    assert not (doc[:,34]==doc[alt,34]).any()
    return dict(u=u,r=r,z=z,p=p,addr=addr,doc=doc,tool=tool,alt=alt)

def choose(code,tool,alt,raw=False):
    ids=tool.unique()
    res=torch.zeros(int(ids.max())+1,device=tool.device,dtype=torch.long)
    orient=torch.ones_like(res,dtype=code.dtype)
    assert len(ids)==32 and (ids.max()-ids.min()).item()==31
    for s in ids:
        sel=tool==s
        d=(code[sel]-code[alt[sel]]).mean(0)
        idx=(d.abs() if raw else d).argmax()
        res[s]=idx
        if raw:orient[s]=d[idx].sign()
    return res,orient

def encode(a,b,center):
    return b-center if a is None else dense_codes(a,b)

@torch.no_grad()
def evaluate_dictionary(m,dev,ev,a,center,seed,mode,fields,voc,path):
    cd=encode(a,dev['u'],center)
    ce=encode(a,ev['u'],center)
    tab,orient=choose(cd,dev['tool'],dev['alt'],a is None)
    u=ev['u']
    basis=a.decoder if a is not None else torch.eye(u.size(-1),device=u.device)
    alt=ev['alt']
    ii=torch.arange(len(u),device=u.device)
    ans=ev['doc'][:,34]
    tool=ev['tool']
    j=tab[tool]
    t=ce[ii,j]
    vals=torch.stack([ce[ii,j],ce[alt,j]],-1)*orient[tool,None]
    diff=vals[:,0]-vals[:,1]
    matched=(diff>0).float()+.5*(diff==0)
    # Positive source: abnormal target tool. Negative source: its matched ordinary appearance.
    active=vals>0
    hit=active[:,0].float().mean()
    ctrl=active[:,1].float().mean()
    rec=dict(**fields,seed=seed,method=mode,n=len(u),pairs=len(u)//2,
             unique=len(j.unique()),preference=float(matched.mean()),feature_on=float(hit),
             feature_control=float(ctrl),precision=float(hit/(hit+ctrl+1.e-9)))
    def assess(x):
        scores=m.revise(ev['z'],x,ev['r'])
        p=scores.softmax(-1)*ev['p']+ev['addr']
        assert p.min()>-1.e-5
        pred=p.argmax(-1)
        return torch.stack([-p[ii,ans].clamp_min(1.e-32).log(),-p[ii,ans[alt]].clamp_min(1.e-32).log(),
                            (pred==ans).float(),(pred==ans[alt]).float(),pred.float()],1)
    def report(name,mat):
        rec[name+'_nll']=float(mat[:,0].mean())
        rec[name+'_alt_nll']=float(mat[:,1].mean())
        rec[name+'_accuracy']=float(mat[:,2].mean())
        rec[name+'_flip']=float(mat[:,3].mean())
        rec[name+'_pair_flip']=float(mat[:,3].reshape(-1,2).prod(-1).mean())
    base=assess(u)
    report('original',base);report('full',assess(u[alt]))
    drop=basis[j]*t[:,None]
    rm=assess(u-drop)
    report('removed',rm)
    if a is not None:
        inc=ce!=0
    else:inc=ce.abs()>0
    inc[ii,j]=False
    gen=torch.Generator(device=u.device).manual_seed(2242+seed)
    # Paired within-row negative control. Use eight draws; preserve deletion norm even on zeros.
    ctrls=[]
    if not inc.any(-1).all():
        none=~inc.any(-1)
        inc[none]=True;inc[ii,j]=False
    for b in range(8):
        rid=torch.rand(ce.shape,generator=gen,device=u.device).masked_fill(~inc,-1.).argmax(-1)
        sign=torch.where(ce[ii,rid]<0,-1.,1.)
        rand=basis[rid]*(sign*t.abs())[:,None]
        torch.testing.assert_close(rand.norm(dim=-1),drop.norm(dim=-1),rtol=2.e-5,atol=1e-6)
        ctrls.append(assess(u-rand))
    control=torch.stack(ctrls).mean(0)
    report('control',control)
    rec['deletion_norm']=float(drop.norm(dim=-1).mean())
    rec['excess_nll']=float((rm[:,0]-control[:,0]).mean())
    # Same rule fixed for both rows of each pair. Do not apply a shared latent twice.
    change=(ce[alt, j]-ce[ii,j])[:,None]*basis[j]
    jj=j[alt]
    change+=(ce[alt,jj]-ce[ii,jj])[:,None]*basis[jj]*(j!=jj)[:,None]
    swap=assess(u+change)
    report('swap',swap)
    rec['delta_swap_norm']=float(change.norm(dim=-1).mean())
    rec['delta_full_norm']=float((u[alt]-u).norm(dim=-1).mean())
    # Fix edit energy to the learned-feature energy for a geometry-only diagnostic.
    stats={'base':base,'matched':matched,'removed':rm,'control':control,'swapped':swap,
           'code':vals,'id':j,'term':tool,'ans':ans,'switch':change,'deletion':drop,'doc':ev['doc']}
    if mode=='sae':
        ref=(change.norm(dim=-1),drop.norm(dim=-1))
    else:
        ref=tuple(ev['reference'])
    for name,g,target in [('swapfix',change,ref[0]),('rmfix',-drop,ref[1])]:
        mask=g.norm(dim=-1)>1.e-8
        same=assess(u+F.normalize(g,dim=-1)*target[:,None])
        report(name,same)
        rec[name+'_defined']=float(mask.float().mean())
        stats[name]=same
    if mode=='sae':ev['reference']=ref
    np.savez(path/(mode+'.npz'),**{k:v.cpu().numpy() for k,v in stats.items()})
    return rec

def run(out,worlds):
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.deterministic=True
    out.mkdir()
    for nm in ['sae_badge.py','sae_fit.py','topk_sae.py','salient.py','queries.py','expert.py','model.py','confirm.py','util.py']:
        shutil.copy(HERE/nm,out/nm)
    rows=[]
    for w in worlds:
        m,d,meta=origin(w)
        x=extract(m,d,'train')
        dev=extract(m,d,'dev',1)
        ev=extract(m,d,'eval',2)
        v=json.load(open(d/'vocab.json'))
        assert x.shape==(65536,54)
        for seed in [61,62]:
            folder=out/f'w{w}s{seed}';folder.mkdir()
            opts=dict(seed=seed,width=432,k=8,epochs=16,batch=512,lr=.002,provenance=meta)
            fit(x,folder/'smoke',smoke=True,**opts)
            a=fit(x,folder/'fit',**opts)
            met,n,mass=check(a,ev['u'])
            np.savez(folder/'features.npz',count=n.cpu().numpy(),mass=mass.cpu().numpy())
            save(folder/'reconstruction.json',met)
            torch.manual_seed(seed)
            rand=TopKSAE(54,432,8,center=x.mean(0)).to(x.device).eval().requires_grad_(False)
            for method,t in [('sae',a),('raw',None),('random',rand)]:
                r=evaluate_dictionary(m,dev,ev,t,x.mean(0),seed,method,dict(world=w),v,folder)
                print(w,seed,method,*[round(r[k],5) for k in ['preference','feature_on','feature_control','excess_nll','swap_flip','full_flip']],met['fvu'])
                rows.append(r)
            dump(out/'scores.csv',rows)
        del m
    seal(out,dict(arm=ARM,worlds=worlds,task='DEV badge feature; EVAL flag interventions'))
if __name__=='__main__':run(ROOT/sys.argv[1],list(map(int,sys.argv[2:])))

