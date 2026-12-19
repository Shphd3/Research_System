"""Reconstruct phase choice, crossover, cancellation and one-source controls."""
from measure import *
def read(folder,name,w,arm,collection,at):
    ev=load(folder/'selection.json')
    audit=load(folder/'checked.json')
    q=ROOT/'inputs/e15_timing'/f'{w}.npz'
    ck=ROOT/name/'confirm/r01/confirm'/str(w)/arm/'s8192.pt'
    assert hashlib.sha256(q.read_bytes()).hexdigest()==ev['table']==load(q.parent/'manifest.json')[q.name]
    assert hashlib.sha256(ck.read_bytes()).hexdigest()==ev['ckpt']
    assert audit['regular_n']==3072 and audit['rare_n']==4096 and audit['maximum_error']<1e-4
    data=np.load(q)
    cal=np.load(folder/'calibration.npz')
    a=cal['gold'];ind=np.arange(len(a))
    assert np.array_equal(a,data['regular_y'])
    prop=[np.mean([np.mean(cal[f'r{j}_code_{role}']==a[ind^bit]) for role,bit in [('branch',8),('item',1)]]) for j in [2,3]]
    select=2 if prop[0]>=prop[1] else 3
    assert select==ev['pick']==audit['selected'] and np.allclose(prop,[ev['second'],ev['third']])
    now=np.load(folder/'low.npz')
    truth=now['gold'];ix=np.arange(len(truth))
    assert np.array_equal(truth,data['rare_y'])
    assert len(set(truth))==16
    assert (np.diff(np.sort(np.stack([truth[ix^b] for b in [0,1,8,9]]),axis=0),axis=0)>0).all()
    prefix=dict(world=w,cohort=collection,model=arm,choice=select,cal2=prop[0],cal3=prop[1],
                rare_n=len(truth),reg_n=len(a),error=audit['maximum_error'])
    baseline=(now['native']==truth).mean()
    summary=[];splits=[]
    for rnd in [2,3]:
        k0={**prefix,'round':rnd,'selected':rnd==select}
        def extract(key):return now['r'+str(rnd)+'_'+key]
        gates=[baseline];qk=[];vo=[];xover=[];same=[];rows=[]
        source=[]
        for axis,b in [('branch',8),('item',1)]:
            for tag in ['addr','code']:
                group=f'{tag}_{axis}'
                natural=(now['natural_'+group]==truth[ix^b]).mean()
                gates.append(natural)
                K=(extract('K_'+group)==truth[ix^b]).mean()
                V=(extract('V_'+group)==truth[ix^b]).mean()
                if tag=='addr':qk.append(K-V)
                else:vo.append(V-K)
                splits.append(dict(k0,kind=tag,axis=axis,natural=natural,K=K,V=V))
        for j,label,bit in [('branch','item',8),('item','branch',1)]:
            z=extract('double_'+j+'_'+label)
            other=extract('double_'+j+'_'+j)
            rate=(z==truth[ix^9]).mean()
            top=max((h==truth[ix^9]).mean() for h in [now['native'],extract('K_addr_'+j),extract('V_code_'+label)])
            xover.append(rate);same.append((other==truth).mean());source.append(top)
        summary.append(dict(k0,native=baseline,least=min(gates),eligible=int(min(gates)>=.7),diagonal=np.mean(xover),
             diag01=xover[0],diag10=xover[1],cancel=np.mean(same),cancel_b=same[0],cancel_i=same[1],reference=np.mean(source),
             address=100*np.mean(qk),content=100*np.mean(vo),cross=100*(np.mean(xover)-np.mean(source))))
    return summary,splits
def test(v,label,simple=False):
    a=np.asarray(v,dtype=float);assert len(a)==12 and np.isfinite(a).all()
    b=np.random.default_rng(121659).choice(a,(20000,12)).mean(1)
    lo,hi=np.quantile(b,[.05/24,1-.05/24])
    n=int((a>0).sum());tie=int((a==0).sum());neg=int((a<0).sum())
    good=bool(lo>0 and a.mean()>=5 and n>=(3 if simple else 10) and n+tie>=10)
    return dict(label=label,mean=a.mean(),pos=n,neg=neg,tie=tie,low=lo,high=hi,passes=good)
def decision(t):
    a=t[t.selected].set_index('world').sort_index()
    z=t[~t.selected].set_index('world').sort_index()
    assert len(a)==len(z)==12 and np.array_equal(a.index,z.index)
    ratios=t.pivot(index='world',columns='round',values='diagonal').sort_index()
    diffs=[test(100*(a.diagonal-ratios[j]),'fixed'+str(j),True) for j in [2,3]]
    diffs.append(test(100*(a.diagonal-z.diagonal),'opposite'))
    diffs.extend(test(a[k],k) for k in ['address','content','cross'])
    count=int(a.eligible.sum())
    okay=count>=10
    level=min(a.diag01.mean(),a.diag10.mean(),a.cancel.mean())>=.7
    return dict(H59=bool(okay and all(d['passes'] for d in diffs[:3])),
                H60=bool(okay and level and all(d['passes'] for d in diffs[3:])),
                count=count,second=int((a.choice==2).sum()),third=int((a.choice==3).sum())),diffs
def main(at):
    container=OUT/f'timing_all_confirm_{at}';container.mkdir(exist_ok=True)
    rows=[];long=[];effects=[];choices={}
    for name,start,kind,arm in [('e15',82401,'main','Rec'),('e13',82201,'earlier','Rec'),('e15',82401,'zero','ZeroRec')]:
        for w in range(start,start+12):
            folder=OUT/f'{name}_timing_confirm_{at}'/(arm+'_'+str(w))
            tab,v=read(folder,name,w,arm,kind,at)
            rows.extend(tab);long.extend(v)
    df=store(container,'worlds',rows);store(container,'singles',long)
    for name,sub in df.groupby('cohort'):
        info,tests=decision(sub)
        choices[name]=info
        effects.extend(dict(v,cohort=name) for v in tests)
        print(name,info)
        print(sub.groupby('selected')[['native','diag01','diag10','cancel','reference','address','content','cross']].mean().round(4).to_string())
    for k in ['H59','H60']:
        choices[k]=all(choices[c][k] for c in ['main','earlier'])
    immutable(container/'decisions.json',choices)
    tbl=store(container,'tests',effects)
    print(tbl.round(3).to_string(index=False))
if __name__=='__main__':main(sys.argv[1])
