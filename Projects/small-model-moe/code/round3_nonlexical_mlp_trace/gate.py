from analysis import *
import sys
def run(m):
    rows=content(OUT/f'proof_{m}_trace.jsonl')
    assert len(rows)==60
    old=next(x['full_rank_heads'] for x in content(OLD/'head_assignments.jsonl') if x['model']==m)
    new=ordered(rows)
    a=set(map(tuple,old));b=set(map(tuple,new));jac=len(a&b)/len(a|b)
    w=[r for r in rows if r['group']=='wrong']
    est=boots([recover(r,'old') for r in w],[r['family'] for r in w])
    effect=boots([recover(r,'old')-recover(r,'oldrand') for r in w],[r['family'] for r in w])
    branch='weak_old_low_overlap' if est[0]<.3 and jac<=.15 else 'high_old_transfer' if est[0]>=.70 and effect[1]>0 else 'indeterminate'
    g=dict(model=m,old=old,new=new,jaccard=jac,old_recovery_wrong=est,old_minus_random_wrong=effect,branch=branch,primary='old' if branch=='high_old_transfer' else 'new',gate_margin='Intermediate or imprecise results retain both circuits for the cross-corpus comparison.')
    (OUT/f'gate_{m}.json').write_text(json.dumps(g,indent=2))
    print(g)
if __name__=='__main__':run(sys.argv[1])
