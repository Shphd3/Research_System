from analysis16 import *
from itertools import permutations
def values(w):
    gains={}
    for name in ['','s']:
        both=w[name+'real'];empty=w[name+'base'];a=w[name+'first'];b=w[name+'second']
        gains[name+'all']=both-empty
        gains[name+'first']=.5*(both-b+a-empty)
        gains[name+'second']=.5*(both-a+b-empty)
        gains[name+'gap']=a-b
    for nm in ['all','first','second','gap']:gains[nm+'restore']=gains['s'+nm]-gains[nm]
    for prefix,parts in [('o','MWS'),('n','MWS'),('f','OAMV')]:
        def val(seq):return w[prefix+(''.join(k for k in parts if k in seq) or 'z')]
        paths=list(permutations(parts))
        for k in parts:gains[prefix+k]=0.
        for perm in paths:
            for i,k in enumerate(perm):gains[prefix+k]+=(val(perm[:i+1])-val(perm[:i]))/len(paths)
        if prefix!='f':gains[prefix+'MWdiff']=gains[prefix+'M']-gains[prefix+'W']
        gains[prefix+'sum']=val(parts)-val([])
    gains['weqgap']=w['weqfirst']-w['weqsecond']
    gains['weqctrl']=w['weqfirst']-w['weqrand']
    for nm in ['amount','within','both']:
        gains[nm]=w['real']-w[nm]
    gains['massShare']=.5*(gains['amount']+gains['both']-gains['within'])
    gains['withinShare']=gains['both']-gains['massShare']
    gains['massVsWithin']=gains['amount']-gains['within']
    for nm in ['bank','bankEq','other','otherEq','roll','rollEq','weqbank','weqother','weqroll','weqfirst','weqsecond','weqrand','rand']:
        gains[nm]=w[nm]-w['base']
        gains[nm+'gap']=w[nm]-w['first']
    for nm in ['weq','']:
        for k in ['other','roll','rand']:
            gains[nm+'bankvs'+k]=w[nm+'bank']-w[nm+k]
    return gains
def run(path):
    case,tag=path.stem.split('_product_')
    with np.load(path) as f:z={k:x.astype(float) for k,x in f.items()}
    assert all(np.isfinite(x).all() for x in z.values())
    meta=json.loads((out/(tag+'.json')).read_text())
    j=np.arange(len(meta));ids=np.array([q['t'] for q in meta])
    t=Table(case,tag,24,len(j)//2)
    raw={k[4:]:v for k,v in z.items() if k.startswith('out_')}
    mg={k:x[j,ids]-x[j,ids^1] for k,x in raw.items()}
    vals=dict(m={k:x[::2] for k,x in mg.items()},I={k:x[::2]-x[1::2] for k,x in mg.items()},other={k:x[1::2] for k,x in mg.items()},
              lp={k:x[j,ids+4][::2] for k,x in raw.items()},acc={k:(x[::2]>0).astype(float) for k,x in mg.items()})
    for label,w in vals.items():
        for key,value in values(w).items():t.add(label+'_'+key,value)
    for key in ['norm_base','norm_sel','norm_joint']:t.add(key,z[key])
    rows=t.finish();dump(path.stem+'.csv',rows)
    print(path.stem,' '.join(t['metric']+' %.5f [%.5f,%.5f]'%(t['est'],t['lo'],t['hi']) for t in rows if t['metric'] in ['I_gap','I_first','I_second','I_massShare','I_withinShare','I_bank','I_weqgap']))
if __name__=='__main__':
    for path in sorted(out.glob('*_product_*.npz')):run(path)

