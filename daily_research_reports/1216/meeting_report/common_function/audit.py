"""Read-only summary of existing scores. Nothing here runs or changes a model."""
from pathlib import Path
import csv,json,hashlib
import numpy as np
p=Path(__file__).resolve().parent
root=Path('/data/250010109/MoE_Router/experiments/1216_condition_loop')
a=root/'analysis'
def rows(f):
    with f.open(encoding='utf-8-sig') as stream:return list(csv.DictReader(stream))
def summary(f,x):
    with (p/f).open('w',newline='') as out:
        w=csv.DictWriter(out,fieldnames=x[0].keys());w.writeheader();w.writerows(x)
def tbl(sid,name,copy):
    raw=a/f'e{sid}_confirm_r01'/(name+'.csv')
    mirror=p.parent/'condition_loop'/'data'/(copy+'.csv')
    assert rows(raw)==rows(mirror),mirror
    return rows(raw)
def pair_ci(delta):
    rng=np.random.default_rng(121608)
    return [float(v) for v in np.percentile(delta[rng.integers(0,len(delta),(20000,len(delta)))].mean(1),[2.5,97.5])]
def stats(t):
    return {'mean':float(t.mean()),'median':float(np.median(t)),'above':int((t>0).sum()),'below':int((t<0).sum()),'bootstrap95':pair_ci(t)}
# E15: first-round visibility vs ordinary training. Both prompts must be correct.
panel=tbl('15','read','scope_read')
scores={(int(r['world']),r['arm'],r['panel']):100*float(r['paired']) for r in panel if int(r['step'])==8192}
w15=list(range(82401,82413))
rec=[]
for w in w15:
    line={'world':w}
    for freq in ['regular','rare']:
        for arm in ['J','Rec','Pad','ZeroRec','Row']:line[freq+'_'+arm]=scores[w,arm,freq]
        line[freq+'_gain_pp']=scores[w,'Rec',freq]-scores[w,'J',freq]
    line['rare_minus_regular_gain_pp']=line['rare_gain_pp']-line['regular_gain_pp']
    rec.append(line)
summary('paired-read.csv',rec)
d={k:stats(np.array([s[k] for s in rec])) for k in rec[0] if k!='world'}
print('E15',[(k,d[k])for k in d if k.endswith('_pp')])
# E09: score distribution by paired world. 42 tasks × 3 tables are nested in each world.
raw=tbl('09','raw','write_raw');worlds=tbl('09','worlds','write_worlds')
cells=tbl('09','cells','write_cells');tests=tbl('09','tests','write_tests')
keys=['wait','stable','old','old_ce','overall','ever']
w9=list(range(2027010101,2027010113))
xx={}; out=[]; chk=[]
for w in w9:
    z=np.load(root/'inputs'/'e09_confirm'/f'{w}.npz')
    old=np.bincount(z['warm'].ravel()//4,minlength=192)
    reps=np.bincount(z['joint'].ravel()//4,minlength=192)
    assert (reps[old==0]==64).sum()==42 and (old>0).sum()==150
    for mapping in z['mapping'][18:21]:
        assert (np.bincount(mapping)==16).all()
        assert (np.sort(mapping.reshape(12,16),axis=0)==np.arange(12)[:,None]).all()
    chk.append(dict(world=w,new_count=int((old==0).sum()),new_per_rule=64,old_count=int((old>0).sum()),
                    old_train_min=int(reps[old>0].min()),old_train_max=int(reps[old>0].max()),old_train_mean=float(reps[old>0].mean())))
for rule in ['Native','Rotated']:
    def keys_of(r):return int(r['world']),r['policy']
    scores={(int(r['world']),r['policy']):r for r in worlds if r['rule']==rule}
    def metric(arm,key):return np.array([float(scores[w,arm][key]) for w in w9])
    arms=['D22','Rand','Col','ColProb','Warm','Prob']
    for w in w9:
        for arm in arms:
            rr=[r for r in raw if r['rule']==rule and keys_of(r)==(w,arm)]
            assert len(rr)==(1 if arm=='D22' else 3)
            cc=[r for r in cells if r['rule']==rule and keys_of(r)==(w,arm)]
            assert len(cc)==42*len(rr)
            for key in keys:
                assert abs(float(scores[w,arm][key])-np.mean([float(t[key]) for t in rr]))<1e-6
            for key in ('wait','stable','ever'):
                assert abs(float(scores[w,arm][key])-np.mean([float(t[key]) for t in cc]))<1e-6
            out.append(dict(world=w,rule=rule,arm=arm,**{k:float(scores[w,arm][k]) for k in keys}))
    ans={arm:{k:float(metric(arm,k).mean()) for k in keys}for arm in arms}
    for alt,base in [('Col','Rand'),('ColProb','Col'),('Warm','Rand')]:
        wait=metric(base,'wait')-metric(alt,'wait')
        cost=metric(alt,'old_ce')-metric(base,'old_ce')
        j=int(np.abs(cost).argmax())
        ans[alt+'_'+base]=dict(saving=stats(wait),added_old_ce=stats(cost),
            worst_abs_world=w9[j],at_worst=float(cost[j]),without_that_world=float(np.delete(cost,j).mean()))
        if alt=='Col':
            reference=next(r for r in tests if r['rule']==rule and r['name']=='H57')
            assert abs(float(reference['mean'])-wait.mean())<1e-6
            assert abs(float(reference['old_ce'])-cost.mean())<1e-6
    xx[rule]=ans
    print(rule,'wait', [(t,round(ans[t]['wait'],3))for t in arms])
    print('prob',ans['ColProb_Col']['added_old_ce'],ans['ColProb_Col']['without_that_world'])
summary('paired-write.csv',out);summary('town-exposures.csv',chk)
print('Exposure limits',min(r['old_train_min']for r in chk),max(r['old_train_max']for r in chk))
h=tbl('07','long','horizon_long')
def exposure_mean(arm):return float(np.mean([float(r['wait'])for r in h if r['epoch']=='256' and r['arm']==arm]))
hh={k:exposure_mean(k)for k in ['Spread','First','Last']}
print(hh)
(p/'results.json').write_text(json.dumps(dict(read=d,write=xx,batches=hh),ensure_ascii=False,indent=2))
# The worked example is a post hoc illustration, not the unit of replication.
seed=2027010101
info=root/'inputs'/'e09_confirm'
voc=json.loads((info/f'{seed}.json').read_text())['world']['words']
z=np.load(info/f'{seed}.npz')
example=[]
for cell in [0,16,64]:
    inp=z['bank'][0,cell,0]
    wait={r['arm']:r['wait'] for r in cells if int(r['cell'])==cell and int(r['world'])==seed and r['rule']=='Native' and r['arm'] in ('Rand1','Col1')}
    example.append(dict(cell=cell,text=' '.join(voc[idx] for idx in inp[1:-1]),replay=int((z['joint']//4==cell).sum()),random0=int(z['mapping'][0,cell]),separate0=int(z['mapping'][18,cell]),wait_rand=wait.get('Rand1',''),wait_separate=wait.get('Col1','')))
assert [r['wait_separate'] for r in example]==['','38','26']
assert [r['wait_rand'] for r in example]==['','65','65']
summary('town-example.csv',example)
print(example)
# Confirm that the 17 series refer to archived reports under the two named owners.
book=home=p.parents[3]/'research/small-model-moe/main/experiments'
assert book.is_dir()
ledger=[]
for parent,nums in [('08_common_tail_attention_overlap',range(7,16)),('12_attention_update_allocation',[1,2,3,5,6,7,8,9])]:
    for i in nums:
        owner,=(book/parent).glob(f'E{i:02d}_*/summary.md')
        ledger.append(dict(project=parent[:2],experiment=owner.parent.name,title=owner.read_text().splitlines()[0].lstrip('# '),source=str(owner.relative_to(p.parents[3]))))
assert len(ledger)==17
summary('inventory.csv',ledger)
# Exploratory co-occurrence at the final checkpoint, not time to learning.
counts=[]
for arm in ('J','Rec','Pad','Row','ZeroRec'):
    f=np.array([s['regular_'+arm] for s in rec])
    r=np.array([s['rare_'+arm] for s in rec])
    for threshold in (50,70,90):
        a1=f>=threshold
        b1=r>=threshold
        counts.append(dict(arm=arm,threshold_percent=threshold,both_pass=int((a1&b1).sum()),
                      regular_only=int((a1&~b1).sum()),rare_only=int((b1&~a1).sum()),
                      neither=int((~a1&~b1).sum()),
                      pearson_final=float(np.corrcoef(f,r)[0,1])))
summary('coincidence.csv',counts)
# Score the same fourth cell on all edits for the most demanding comparison.
op=rows(p.parent/'loop_evidence'/'focus_operations.csv')
off=[]
for axis in ('branch','item','joint'):
    for a0 in ('delta','random'):
        group=[v for v in op if v['after']=='1' and v['field']==axis and v['tag']==a0]
        assert len(group)==12
        totals={k:sum(int(e[k]) for e in group)for k in ['trials','answer','fourth_cell','next_top','intersection']}
        off.append(dict(operation=axis,source=a0,**totals,
                    own_rate=100*totals['answer']/totals['trials'],
                    last_cell_rate=100*totals['fourth_cell']/totals['trials']))
summary('operation-scores.csv',off)
# Existing E09 checkpoint replays, held-out phrasing only. No inference here.
src=rows(a/'e09_health_confirm_r01'/'replays.csv')
assert src==rows(p.parent/'condition_loop'/'data'/'health_replays.csv')
check=rows(a/'e09_health_confirm_r01'/'checks.csv')
assert len(check)==48 and not any(int(v['changed']) for v in check)
summ=[];details=[]
for rule in ('Native','Rotated'):
    for ep in [32,64]:
        for arm in ('Rand','Col'):
            per=[]
            for w in w9:
                zz=[s for s in src if (s['world'],s['rule'],s['form'],s['epoch'],s['policy'])==(str(w),rule,'3',str(ep),arm)]
                assert len(zz)==3 and len({s['draw'] for s in zz})==3
                measurements={k:np.mean([float(s[k]) for s in zz]) for k in ('old','old_off','rare','rare_off','old_ce','old_off_ce','rare_ce','rare_off_ce','old_lost','old_found','rare_lost','rare_found')}
                per.append(measurements)
                details.append(dict(rule=rule,epoch=ep,arm=arm,world=w,**measurements))
            vals={k:float(np.mean([z[k] for z in per])) for k in per[0]}
            by_world=[100*((z['rare']-z['rare_off'])/42-(z['old']-z['old_off'])/150) for z in per]
            summ.append(dict(rule=rule,epoch=ep,arm=arm,**vals,
                old_on_pct=100*vals['old']/150,old_off_pct=100*vals['old_off']/150,rare_on_pct=100*vals['rare']/42,rare_off_pct=100*vals['rare_off']/42,
                excess_drop_pp=float(np.mean(by_world)),excess_positive=sum(t>0 for t in by_world)))
summary('branch-check.csv',summ);summary('branch-worlds.csv',details)
for e1 in summ:print('SWITCH',*[round(v1,4) if isinstance(v1,float) else v1 for k1,v1 in e1.items() if k1 in ('rule','epoch','arm') or 'pct' in k1 or 'excess' in k1])
