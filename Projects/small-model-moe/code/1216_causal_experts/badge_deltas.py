"""Paired evidence over lexical worlds. Each bootstrap item is an entire world and its paired seed."""
import csv,math,sys
from itertools import combinations
from util import *
from real_results import verify,dump

def sample_weights(n=8):
    # All n^n ordered bootstrap samples, grouped by their occupancy vector.
    occupancy=np.array([np.diff([-1,*c,2*n-1])-1 for c in combinations(range(2*n-1),n-1)])
    assert (occupancy.sum(1)==n).all() and (occupancy>=0).all()
    weights=np.array([math.factorial(n)//math.prod(math.factorial(k) for k in v) for v in occupancy])
    assert weights.sum()==n**n
    return occupancy/n,weights
def delta_ci(values,scheme):
    freq,weights=scheme
    vals=freq@np.asarray(values)
    rank=np.argsort(vals)
    return vals[rank[np.searchsorted(weights[rank].cumsum(),weights.sum()*np.array([.025,.975]))]]
def summarize_by_arm(data):
    groups={}
    for rec in data:
        a=rec['arm'];w=int(rec['world'])
        assert w not in groups.setdefault(a,{})
        groups[a][w]={k:float(v) for k,v in rec.items() if k not in ('arm','world') and str(v)}
    return groups
def compare(tag):
    d=ROOT/f'{tag}_summary'
    man=verify(d)
    worlds=man['worlds']
    assert len(worlds)==8
    scheme=sample_weights(8)
    out=ROOT/f'{tag}_paired'
    rows=list(csv.DictReader(open(d/'worlds.csv')))
    for row in rows:
        w=int(row['world'])
        name='s'+row['seed']+'_'+row['arm']
        met=json.load(open(ROOT/f'{tag}_w{w}'/name/'metrics.json'))
        assert int(row['params'])==met['params'] and int(row['targets'])==met['budget']
        for part in met['history']:
            row['dev'+str(part['step'])]=(part['forward']['pair']+part['reverse']['pair'])/2
        row['seconds']=met['train_seconds']
    g=summarize_by_arm(rows)
    common=['regular','badge','flag','odd','nll','dev512']
    values={a:{k:np.array([w[i][k] for i in worlds]) for k in common} for a,w in g.items()}
    pairs=[]
    for a,b in combinations(g,2):
        it=dict(left=a,right=b)
        for k in common:
            dif=values[a][k]-values[b][k]
            l,h=delta_ci(dif,scheme)
            it.update({k:dif.mean(),k+'_low':l,k+'_high':h,k+'_left_better':int((dif*(-1 if k=='nll' else 1)>0).sum()),k+'_tie':int((dif==0).sum())})
        pairs.append(it)
    stats=[dict(arm=a,**{k:np.mean([item[k] for item in w.values()]) for k in next(iter(w.values()))}) for a,w in g.items()]
    out.mkdir()
    shutil.copy(HERE/'badge_deltas.py',out)
    dump(out/'worlds.csv',rows);dump(out/'stats.csv',stats);dump(out/'paired.csv',pairs)
    seal(out,dict(parent=sha(d/'manifest.json'),resampling='exact distribution of paired bootstrap mean differences over worlds',worlds=worlds,n_boot=8**8,tag=tag))
if __name__=='__main__':compare(sys.argv[1])

