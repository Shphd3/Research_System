"""L9 crossed updates with actual endpoints, paired uncertainty, efficiency identity."""
from analysis16 import *
from itertools import permutations
def comp(v):
    parts='HSIG'
    vals={k:0 for k in parts}
    def at(seg):return v['f'+(''.join(u for u in parts if u in seg) or 'z')]
    for order in permutations(parts):
        for i,key in enumerate(order):vals[key]+=(at(order[:i+1])-at(order[:i]))/24.
    vals['total']=v['new']-v['old']
    assert abs(sum(vals[k] for k in parts)-vals['total']).mean()<.001
    vals['FFN']=vals['S']+vals['I']+vals['G']
    vals['content']=vals['S']+vals['I']
    vals['IminusG']=vals['I']-vals['G']
    vals['contentVsG']=vals['content']-vals['G']
    vals['contentVsH']=vals['FFN']-vals['H']
    for s in ['scale','orient','bias','current','history','onF','offF']:
        vals[s]=v[s]-v['old']
        vals['without_'+s]=v['new']-v[s]
    vals['bothcal']=v['newcal']-v['oldcal']
    vals['ffnMinus']=v['new']-v['offF']
    vals['current_history']=v['current']-v['history']
    return vals
def run(path):
    case,tag=path.stem.split('_response_')
    with np.load(path) as f:z={k:x.astype(float) for k,x in f.items()}
    assert all(np.isfinite(x).all() for x in z.values())
    sem=tag.startswith(('action','direct'))
    if sem:
        meta=json.loads((out/(tag+'.json')).read_text())
        ids=np.array([q['t'] for q in meta])
        t=Table(case,tag,24,len(ids)//2)
    else:
        n,m=z['target'].shape;t=Table(case,tag,n,n*m)
    for path_ in ['DE','AB']:
        items={k[3:]:x for k,x in z.items() if k.startswith(path_+'_') and not k.endswith('overlap')}
        key=path_+'_'
        t.add(key+'overlap',z[key+'overlap'][::2] if sem else z[key+'overlap'])
        if sem:
            j=np.arange(len(ids))
            dif={k:x[j,ids]-x[j,ids^1] for k,x in items.items()}
            vals=dict(m={k:x[::2] for k,x in dif.items()},I={k:x[::2]-x[1::2] for k,x in dif.items()},lp={k:x[j,4+ids][::2] for k,x in items.items()})
            correct={k:x>0 for k,x in vals['m'].items()}
        else:
            vals={'loss':{k:-x[...,0] for k,x in items.items()}}
            correct={k:x[...,1]==z['target'] for k,x in items.items()}
        for lab,v in vals.items():
            for k,a in comp(v).items():t.add(key+lab+'_'+k,a)
        for s in ['new','scale','bias','orient','current','history','onF','offF']:
            t.add(key+'fixed_'+s,correct[s]&~correct['old'])
            t.add(key+'hurt_'+s,~correct[s]&correct['old'])
            t.add(key+'net_'+s,correct[s].astype(float)-correct['old'])
    rs=t.finish();dump(path.stem+'.csv',rs)
    print(path.stem,' '.join('%s %.6f'%(r['metric'],r['est']) for r in rs if r['metric'].startswith('DE_') and r['metric'].split('_')[-1] in ['S','I','G','H','bias','scale','total'] and r['metric'].split('_')[1] in ['loss','m']))
if __name__=='__main__':
    for path in sorted(out.glob('*_response_*.npz')):run(path)

