"""Document-block paired bootstrap of factorial directions."""
import numpy as np
from real_results import verify,dump
from util import ROOT,HERE,shutil,sha,seal


def collect(i):
    src=ROOT/f'a21_{i}'
    info=verify(src)
    n=[];s=[]
    for start in range(0,4096,32):
        with np.load(src/f'part{start:04d}.npz') as z:
            if not start:labels=z['labels'].tolist()
            assert int(z['start'])==start and labels==z['labels'].tolist()
            n.append(z['n'].sum(0))
            s.append(z['sums'].sum(0))
    n=np.stack(n)
    assert np.all(n[:,0]==8192) and np.all(n[:,1]+n[:,2]==n[:,3]) and n[64:,1].sum()==84208
    return n,np.stack(s),labels,info['metrics']


def differences(name,n,s,labels,groups):
    out=[]
    ids=[k[:-5] for k in labels if k.endswith('_self')]
    for side,sl in [('A',slice(0,64)),('B',slice(64,128)),('full',slice(None))]:
        N=n[sl]
        length=len(N)
        rng=np.random.default_rng(211217)
        w=np.concatenate([np.ones((1,length)),rng.multinomial(length,np.ones(length)/length,size=2000)])
        value=(w@s[sl].reshape(length,-1)).reshape(len(w),len(groups),len(labels))/(w@N)[:,:,None]
        for j,k in enumerate(groups):
            idx=dict(zip(labels,value[:,j].T))
            for sid in ids:
                cur=idx[sid+'_self']
                pairs={h:idx[sid+'_'+h] for h in ('donor','roll','recent')}
                pairs.update(zero=np.zeros_like(cur),exact=idx['p1g1s0_self'],legacy=idx['legacy_self'])
                if sid!='legacy':
                    for pos,what in [(1,'p'),(3,'gamma'),(5,'strength')]:
                        other=sid[:pos]+('1' if sid[pos]=='0' else '0')+sid[pos+1:]
                        pairs['flip_'+what]=idx[other+'_self']
                for against,comp in pairs.items():
                    diff=cur-comp
                    l,h=np.quantile(diff[1:],[.025,.975])
                    out.append(dict(model=name,side=side,group=k,method=sid,against=against,
                       count=int(N[:,j].sum()),value=cur[0],control=comp[0],delta=diff[0],
                       lo=l,hi=h,win=int(l>0)))
    return out


def main():
    out=[];inputs={}
    for i,name in enumerate(['f10.3','f5b.4']):
        out+=differences(name,*collect(i))
        inputs[name]=sha(ROOT/f'a21_{i}/manifest.json')
    checks=[]
    for method in sorted(set(r['method'] for r in out)):
        a=[r for r in out if r['group'] in ('all','new') and r['method']==method and
           r['side']!='full' and r['against'] in ('zero','donor')]
        assert len(a)==16
        checks.append(dict(method=method,won=sum(x['win'] for x in a),
                   positive=sum(x['delta']>0 for x in a),required=len(a)))
    d=ROOT/'a21_summary'
    d.mkdir()
    shutil.copy(__file__,d)
    dump(d/'summary.csv',out)
    dump(d/'criteria.csv',checks)
    seal(d,dict(inputs=inputs,seed=211217,draws=2000,unit=32))


if __name__=='__main__':main()
