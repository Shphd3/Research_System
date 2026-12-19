"""Do annotation-based mean directions and unlabeled PCA explain the SAE swap?"""
from sae_badge import origin,extract,choose,TopKSAE,dense_codes,F,torch
from util import *
from real_results import dump,verify
@torch.no_grad()
def probe(w,base,folder):
    m,p,info=origin(w)
    train=extract(m,p,'train')
    v=json.load(open(p/'vocab.json'))
    dev=extract(m,p,'dev',1)
    ev=extract(m,p,'eval',2)
    t=ev['tool'];ti=t.unique()
    assert len(ti)==32
    # The pair's other tool is uniquely determined, even out-of-distribution.
    for s in ti:
        x=ev['tool'][ev['alt'][t==s]].unique()
        y=dev['tool'][dev['alt'][dev['tool']==s]].unique()
        assert len(x)==1 and torch.equal(x,y)
    proto=[]
    for s in ti:
        take=dev['tool']==s
        proto.append((dev['u'][take]-dev['u'][dev['alt'][take]]).mean(0))
    proto=F.normalize(torch.stack(proto),dim=1)
    delta=ev['u'][ev['alt']]-ev['u']
    k=t-ti.min()
    paired=(proto[k]*delta).sum(-1,keepdim=True)*proto[k]
    center=train.mean(0)
    matrix=train-center
    _,P=torch.linalg.eigh((matrix.T@matrix).double())
    P=P.float()
    u=ev['u']
    q,_=choose((dev['u']-center)@P,dev['tool'],dev['alt'],True)
    ii=ev['alt']
    a=q[t];b=q[t[ii]]
    mask=F.one_hot(a,num_classes=len(P)).bool()|F.one_hot(b,num_classes=len(P)).bool()
    pca=((delta@P)*mask)@P.T
    def rates(edit):
        z=m.revise(ev['z'],u+edit,ev['r'])
        pred=z.softmax(-1)*ev['p']+ev['addr']
        correct=ev['doc'][ii,34]
        gold=pred.gather(1,correct[:,None])[:,0]
        return dict(n=len(pred),norm=float(edit.norm(dim=-1).mean()),
                    flip=float((pred.argmax(-1)==correct).float().mean()),nll=float(-gold.log().mean()))
    stats=[];feats=[];vec=[]
    for seed in [61,62]:
        root=base/f'w{w}s{seed}'
        ck=torch.load(root/'fit/final.pt',map_location='cpu',weights_only=False)
        assert ck['config']['provenance']==info
        net=TopKSAE(**ck['config']['shape']).cuda().eval()
        net.load_state_dict(ck['model'])
        saved=np.load(root/'sae.npz')
        induced=torch.tensor(saved['switch'],device=u.device)
        ref=induced.norm(dim=-1,keepdim=True)
        direct=rates(induced)
        assert abs(direct['flip']-saved['swapped'][:,3].mean())<1.e-6
        for name,edit in [('sae',induced),('paired',paired),('pca',pca)]:
            for var,change in [('native',edit),('matched',F.normalize(edit,dim=-1)*ref)]:
                stats.append(dict(world=w,seed=seed,method=name,scale=var,**rates(change)))
        idx,_=choose(dense_codes(net,dev['u']),dev['tool'],dev['alt'])
        assert torch.equal(idx[t],torch.as_tensor(saved['id'],device=u.device))
        on=dense_codes(net,u)[:,idx[ti]]>0
        vec.append(net.decoder[idx[ti]])
        for j,s in enumerate(ti):
            sel=(t==s)
            yes=int((sel&on[:,j]).sum());hits=int(on[:,j].sum())
            feats.append(dict(world=w,seed=seed,tool=v[int(s)],feature=int(idx[s]),tp=yes,fired=hits,
                         n=int(sel.sum()),recall=yes/int(sel.sum()),precision=yes/max(1,hits)))
    cs=vec[0]@vec[1].T
    target=cs.diag()
    for j,r in enumerate(feats):
        r['seed_cos']=float(target[j%32]);r['other_seed_top']=int(cs[j%32].argmax())==j%32 if j<32 else int(cs[:,j%32].argmax())==j%32
    np.savez(folder/f'w{w}.npz',cross_cos=cs.cpu().numpy(),proto=proto.cpu().numpy(),pc=P.cpu().numpy())
    return stats,feats

def run():
    base=ROOT/'sae_a1'
    manifest=verify(base)
    folder=ROOT/'sae_a1b';folder.mkdir()
    shutil.copy(HERE/'sae_pair_controls.py',folder)
    scores=[];features=[]
    for w in manifest['worlds']:
        s,f=probe(w,base,folder)
        scores+=s;features+=f
        print(w,[(v['method'],v['scale'],round(v['flip'],4)) for v in s[:6]])
    dump(folder/'controls.csv',scores);dump(folder/'atoms.csv',features)
    seal(folder,dict(source=sha(base/'manifest.json')))
if __name__=='__main__':run()

