"""World-level contrasts. All uncertainty intervals are descriptive paired t intervals."""
import sys
import numpy as np
from aggregate import gather, paired, pick
from router_audit import official


def groups(stage,case):
    rows=gather(official(stage))
    return [v for (k,_),v in sorted(rows.items()) if k==case]


def values(ws,name,field='tail',cond='new',selected=True):
    def val(row):
        return row['results'][name][cond][field]
    return np.array([val(pick(w,name)) if selected else np.mean([val(r) for r in w]) for w in ws])


def load_ratio(t):
    return t['error_mass']/(t['error_mass']+t['default_mass'])


def analyze(stage,case,primary):
    ws=groups(stage,case)
    assert len(ws)==16 and all(len(w)==4 for w in ws)
    x=values(ws,primary)
    print(stage,case,primary, 'worlds',len(ws),'mean and 95%',paired(x,np.zeros_like(x)).round(3))
    selected=[pick(w,primary) for w in ws]
    for key in ('correct','n'):
        print(key,sum(r['results'][primary]['new'][key] for r in selected))
    for key in ('tail','normal','distinct','useful','same','different','best_single','any_correct'):
        print(key,values(ws,primary,key).mean().round(6))
    for n in ws[0][0]['train']:
        y=values(ws,n)
        single=values(ws,n,selected=False)
        print(n, 'sel',round(100*y.mean(),3),'avg',round(100*single.mean(),3),'paired',paired(x,y).round(2),
              'avg paired',paired(values(ws,primary,selected=False),single).round(2))
    for cond in selected[0]['results'][primary]:
        if cond=='new':
            continue
        z=values(ws,primary,cond=cond)
        print(cond,round(100*z.mean(),3),paired(x,z).round(2))
        if 'switch' in selected[0]['results'][primary][cond]:
            print('switch',values(ws,primary,'switch',cond).mean())
    print('all starts above 90',sum(r['results'][primary]['new']['tail']>=.9 for w in ws for r in w))
    print('worlds ≥90',int((x>=.9).sum()),'worst',x.min())
    if primary=='strong':
        for n in ('strong','nobal','prior'):
            if n not in ws[0][0]['train']: continue
            trace=[r['train'][n]['trace']['0'] for w in ws for r in w]
            print(n,'initial public',np.mean([v['public_rate'] for v in trace]),
                  'mass ratio',np.mean(list(map(load_ratio,trace))))


if __name__=='__main__':
    for stage in sys.argv[1:]:
        for case in sorted(set(r['case'] for r in official(stage))):
            analyze(stage,case,'resid' if stage in ('confirm_hist','confirm_other') else 'strong')

