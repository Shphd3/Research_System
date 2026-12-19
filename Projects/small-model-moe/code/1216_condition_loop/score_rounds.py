"""Recompute factorial interventions and Shapley marginals from full-vocabulary choices."""
from measure import *
def unpack(dr,seed,quick=False):
    x=np.load(dr/'rounds.npz')
    controls=load(dr/'rounds.json')
    gold=x['gold'];n=len(gold)
    assert n==(64 if quick else 8192)
    assert controls['maximum_endpoint_error']<1e-4 and controls['slow_max_error']<1e-4
    tally=[];attr=[]
    for kind in x['kinds']:
        pred=x[kind+'_pred'];dst=x[kind+'_dst']
        skip=x[kind+'_overlap'];gap=x[kind+'_gap'];new=x[kind+'_new'];old=x[kind+'_old']
        assert np.all((dst==gold)==(kind=='alias'))
        dual=(old==gold)&(new==dst)
        for subset,rows in [('all',np.ones_like(dual)),('unseen',~skip),('both',dual)]:
            if not rows.any():continue
            f=(pred[rows]==dst[rows,None]).mean(0)
            a=(pred[rows]==gold[rows,None]).mean(0)
            g=gap[rows].astype(float).mean(0)
            head=dict(world=seed,change=kind,subset=subset,n=int(rows.sum()),n_both=int(dual.sum()),n_overlap=int(skip.sum()),baseline=float((old[rows]==gold[rows]).mean()),other=float((new[rows]==dst[rows]).mean()))
            for ix,(u,v,q) in enumerate(zip(f,a,g)):
                mask=''.join(str(1+s) for s in range(4) if (1<<s)&ix) if ix<16 else ['V','K','KV','other'][(ix-16)//4]+str(1+ix%4)
                tally.append(dict(head,key=ix,pattern=mask or 'none',dest=u,source=v,gap=q))
            shap=np.zeros(4)
            for perm in itertools.permutations(range(4)):
                j=0
                for t in perm:
                    k=j|(1<<t)
                    shap[t]+=(f[k]-f[j])/24
                    j=k
            assert abs(shap.sum()-f[15]+f[0])<1e-8
            for t,s in enumerate(shap):
                k=1<<t
                row=dict(head,loop=t+1,orig=f[0],single=f[k],full=f[15],excluded=f[15^k],delta=f[k]-f[0],removed=f[15]-f[15^k],shapley=s)
                if len(f)>16:row.update(V=f[16+t],K=f[20+t],KV=f[24+t],other_context=f[28+t])
                attr.append(row)
    return checks(seed,controls),tally,attr
def checks(seed,c):
    return dict(world=seed,**{k:c[k] for k in ['maximum_endpoint_error','argmax_mismatch','slow_max_error']})
def many(root,stage,at):
    dst=OUT/f'e11_paths_{stage}_{at}'
    a=[];b=[];c=[]
    for w in sorted((root/stage).glob('*')):
        check,r,t=unpack(w/'J',int(w.name))
        a.append(check);b.extend(r);c.extend(t)
    store(dst,'endpoint',a)
    store(dst,'rounds',b)
    raw=store(dst,'round_contributions',c)
    mu=raw.groupby(['change','subset','loop']).mean(numeric_only=True).reset_index()
    store(dst,'mean_rounds',mu)
    sub=raw[raw.subset=='all']
    f=sub.pivot(index='world',columns=['change','loop'],values='single')
    def item(ch):return f[ch]
    content=(item('code_branch')+item('code_item'))*.5
    branch=item('branch');obj=item('item')
    ready=sub.assign(hit=(sub.baseline>=.7)&(sub.other>=.7)).loc[lambda d:d.change.str.contains('code')].groupby('world').hit.all()
    stats={}
    for key,r in [('contents2v4',content[2]-content[4]),('branch1v2',branch[1]-branch[2]),('item1v2',obj[1]-obj[2]),('double',branch[1]-branch[2]+content[2]-content[1]),('code_for_branch',item('code_branch')[2]-item('code_branch')[4]),('code_for_item',item('code_item')[2]-item('code_item')[4])]:
        stats[key]=effect(100*r,121608,5)
    stats['answer_ready']=int(ready.sum())
    stats['common_strategy']=stats['contents2v4']['positive'] and int(ready.sum())>=10
    immutable(dst/'round_decisions.json',stats)
    print(stage,stats['answer_ready'],stats['contents2v4'])
    print(mu[mu.subset=='all'][['change','loop','orig','single','full','excluded','shapley','V','K','KV','other_context']].round(3).to_string(index=False))
if __name__=='__main__':
    at=sys.argv[1];root=ROOT/'e11/swap'/at
    verified(root)
    for stage in ('dev','confirm'):many(root,stage,at)
