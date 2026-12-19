"""Test the prespecified C/D contrasts. All classifications use targets only after scoring."""
import csv
from scipy.stats import t
from measure import (OUT,OLD,CONTEXT,TokenSequences,np,json,sha,Path)
from replay import select
REPORT=Path(__file__).resolve().parents[4]/'daily_research_reports/1216/loop_literature'
freq=np.load(OLD/'input/bins/target_groups.npy')
rows=[]
def ci(mu,u):
    r=np.linalg.norm(u)*np.sqrt(64/63)*t.ppf(.975,63)
    return dict(mean=mu,lo=mu-r,hi=mu+r)
def stat(d,mask):
    mu=d[mask].mean()
    u=((d-mu)*mask).sum(1)/mask.sum()
    return mu,u
for i,s in enumerate((0,7,5,11)):
    panel='ABCD'[i]
    ix,pos=select(s)
    if i<2:
        f=np.load(OUT/f'online{i}.npz')
        base=np.load(OUT/f'verify{i}.npz')
        assert np.array_equal(base['444'],f['444'])
    else:
        file=OUT/f'replay{s}.npz'
        assert sha(file)==json.loads((OUT/'replay.json').read_text())['panels'][i-2]['sha']
        f=base=np.load(file)
        assert np.array_equal(f['idx'],ix) and np.array_equal(f['pos'],pos)
    tok=TokenSequences(str(OLD/'input/bins'),'heldout',CONTEXT).get(ix.tolist()).numpy()
    y=tok[np.arange(64)[:,None],pos+1]
    seen=np.zeros_like(y,dtype=bool)
    for b,seq in enumerate(tok):
        past=set()
        flags=[]
        for ind,idx in enumerate(seq[:-1]):
            if idx==50256:past.clear()
            past.add(int(idx))
            flags.append(int(seq[ind+1]) in past)
        seen[b]=np.array(flags)[pos[b]]
        for j,k in enumerate(pos[b,::100]):
            st=np.flatnonzero(seq[:k+1]==50256)
            assert seen[b,j*100]==(seq[k+1] in seq[st[-1] if len(st) else 0:k+1])
    allpos=np.ones_like(seen)
    groups={'all':allpos,'low':freq[y]==0,'mid':freq[y]==1,'high':freq[y]==2}
    assert sum(int(x.sum()) for x in list(groups.values())[1:])==y.size
    vals={key:base[key].astype(float)-base['444'] for key in ('344','434','443')}
    for k in ('fifo16','cum16','instant16'):vals[k]=f[k].astype(float)-f['444']
    vals.update({'cum-instant':vals['cum16']-vals['instant16'],'fifo-instant':vals['fifo16']-vals['instant16'],
                 'V-K':vals['443']-vals['434'],'Q-V':vals['344']-vals['443']})
    def add(name,k,mask,other=None):
        mu,u=stat(vals[k],mask)
        if other is not None:
            z,w=stat(vals[k],other)
            mu-=z;u-=w
        row=dict(panel=panel,group=name,condition=k,n=int(mask.sum()),second_n=int(other.sum()) if other is not None else '',
                 native_nll=float(base['444'][mask].mean(dtype=float)) if other is None else '',**ci(mu,u))
        rows.append(row)
        if k=='cum-instant':print(panel,name,row['n'],*['%.5f'%row[x] for x in ('mean','lo','hi')])
    for name,m in groups.items():
        for k in vals:
            add(name,k,m)
            if k in ['cum16','instant16','cum-instant']:
                add(name+'_seen',k,m&seen)
                add(name+'_new',k,m&~seen)
        add(name+'_seen-new','cum-instant',m&seen,m&~seen)
    add('high-low','cum-instant',groups['high'],groups['low'])
with (REPORT/'token.csv').open('w',encoding='utf-8-sig') as f:
    w=csv.DictWriter(f,list(rows[0]))
    w.writeheader();w.writerows(rows)
