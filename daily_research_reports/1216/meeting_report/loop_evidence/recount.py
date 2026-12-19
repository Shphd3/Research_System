"""Reconstruct the three meeting comparisons from saved predictions. No model calls."""
import csv,json,sys
import numpy as np
from pathlib import Path
OUT=Path(__file__).resolve().parent
DAY=OUT.parents[1]
BASE=Path('/data/250010109/MoE_Router/experiments')
C=BASE/'1216_condition_loop'
A=C/'analysis'
def rows(path):
    with open(path,encoding="utf-8-sig") as f:return list(csv.DictReader(f))
def obj(path):return json.loads(path.read_text())
def chk(x,y): np.testing.assert_allclose(x,y,atol=0.0000003,rtol=0)
def average(y):return float(np.mean(y))
r=DAY.parent/'1215/four_loop'
cuts=rows(r/'readout.csv')
def threshold(panel,t,b,tol):
    x=sorted((int(a['k']),float(a['all'])) for a in cuts if (int(a['panel']),int(a['loop']),a['block'])==(panel,t,b))
    return min(k for k,v in x if max(q for j,q in x if j>=k)<=tol)
rank={str(tol):[[threshold(1,t,b,tol) for b in 'QKVO'] for t in [1,4]] for tol in [.005,.01,.02]}
grid=[[threshold(0,t,b,.010) for b in 'QKVO'] for t in range(1,5)]
assert [grid[0],grid[3]]==rank['0.01']
points={}
for p in (0,1):
    f=BASE/'1215_rank_function'/f'r4_p{p}_extra'
    arr=np.load(f.with_suffix('.npz'))['loss'].astype(float)
    cases=obj(f.with_suffix('.json'))['cs']
    for t,b,k in [(1,'Q',448),(4,'Q',16),(4,'V',576)]:
        z=arr[1+cases.index([t,b,str(k),'cut'])]-arr[0]
        val=next(float(a['all']) for a in cuts if (a['panel'],a['loop'],a['block'],a['k'])==(str(p),str(t),b,str(k)))
        chk(z.mean(),val)
        points[f'{p}_{t}{b}']=[average(arr[0]),average(z)]
cd={}
for m in ('344','434','443'):
    dif=[]
    for i in (5,11):
        f=np.load(BASE/f'1216_loop_refresh/replay{i}.npz')
        dif.append(f[m].astype(float)-f['444'].astype(float))
    y=np.vstack(dif); assert y.shape==(128,2048)
    s=next(t for t in rows(DAY/'loop_literature/pooled.csv') if t['group']=='all' and t['condition']==m)
    chk(y.mean(),float(s['mean']))
    cd[m]=[average(y),float(s['lo']),float(s['hi'])]
budget=[]
for i in (0,1):
    f=np.load(BASE/f'1216_loop_refresh/verify{i}.npz')
    budget.append(average(f['top3_oldk'].astype(float)-f['444'].astype(float)))
q=BASE/'1210_frozen_context_kv/retrieval'
v=[json.loads(line) for line in (q/'paired_prompts.jsonl').read_text().splitlines()]
v=[x for x in v if x['split']=='test']
s=np.load(q/'per_head_scores.npz')
raw=s['native'][:,19,4]; group=s['semantic'][:,19,4]
membership=np.array([x['region_of'] for x in v]); y=np.array([x['gold'] for x in v])
g=np.array([x['gold_region'] for x in v])
pick=group.argmax(1); keep=pick==g
direct=raw.argmax(1)==y
known=np.where(membership==g[:,None],raw,-np.inf).argmax(1)==y
auto=np.where(membership==pick[:,None],raw,-np.inf).argmax(1)==y
scores=np.stack([direct,known,keep,auto],axis=1)
assert len(v)==512
assert scores.sum(0).tolist()==[412,489,376,370]
np.testing.assert_array_equal(scores,[[int(a[k]) for k in ('direct_hit','gold_group_hit','self_retained','self_hit')] for a in rows(DAY/'meeting_report/attention/qwen_pairs.csv')])
diff=(auto*100.-direct*100.).reshape(256,2).mean(1)
ci=np.quantile(np.random.default_rng(1216).choice(diff,(20000,256)).mean(1),[.025,.975])
assert (direct&~auto).sum()==77 and ((~direct)&auto).sum()==35
assert not (direct&~auto&keep).any()
questions=[dict(scores=raw[i].tolist(),groups=group[i].tolist(),codes=v[i]['codes'],gold=v[i]['gold'],g=v[i]['gold_region'],positions=v[i]['positions']) for i in (22,23)]
assert v[22]['region_of']==v[23]['region_of']==[1,1,0,0] and v[22]['regions']==['central','front']
exp={}
for stage,arms in [('e13',['J','Both','Rec']),('e15',['J','Pad','Rec','Row','ZeroRec'])]:
    prev=rows(A/f'{stage}_confirm_r01/read.csv')
    ee={}
    for arm in arms:
        vals=[]
        for data in sorted((C/stage/'confirm/r01/confirm').glob(f'*/{arm}/rare_8192.npz')):
            zz=np.load(data);y0=zz['gold'];right=(zz['pred']==y0);idx=np.arange(len(right))
            assert len(right)==8192
            def correct_pairs(bit):
                i=idx[idx<(idx^bit)]
                assert np.all(y0[i]!=y0[i^bit]) and np.all(zz['table'][i]==zz['table'][i^bit])
                return int(np.sum(right[i]&right[i^bit]))
            b,i=correct_pairs(8),correct_pairs(1)
            world=int(data.parents[1].name)
            rec=next(x for x in prev if x['world']==str(world) and x['step']=='8192' and x['arm']==arm and x['panel']=='rare')
            chk([b/4096,i/4096,(b+i)/8192],list(map(float,(rec['branch'],rec['item'],rec['paired']))))
            vals.append([world,b,i,int(right.sum())])
        assert len(vals)==12
        av=np.mean(vals,0)
        ee[arm]=dict(counts=vals,branch=av[1]*100/4096,item=av[2]*100/4096,paired=(av[1]+av[2])*100/8192,acc=av[3]*100/8192)
    exp[stage]=ee
tests=rows(A/'e15_confirm_r01/tests.csv')
for tag,ref in [('H44','J'),('H45','Pad')]:
    t=next(x for x in tests if x['name']==tag)
    gaps=np.array([sum(a[1:3])-sum(b[1:3]) for a,b in zip(ee['Rec']['counts'],ee[ref]['counts'])])*100/8192
    chk(gaps.mean(),float(t['mean']));assert int(t['pos'])==int((gaps>0).sum())
    chk(np.quantile(np.random.default_rng(121644).choice(gaps,(20000,12)).mean(1),[.05/18,1-.05/18]),[float(t['low']),float(t['high'])])
p=C/'inputs/e13_confirm';voc=obj(p/'vocab.json');train=np.load(p/'82201/train.npz');first=np.load(p/'82201/rare.npz')
assert [voc[i] for i in first['x'][0,7:32:8]]==['purple','silver','white','brown']
assert np.count_nonzero((train['branch']==0)&(train['obj']==0))==32
assert set(np.bincount(train['branch'].astype(int)*16+train['obj']))=={32,672}
ex={}
for arm in ['J','Both','Rec']:
    src=np.load(C/f'e13/confirm/r01/confirm/82201/{arm}/rare_8192.npz')
    ix=[0,1,8,9]
    assert np.all(src['table'][ix]==0)
    assert [voc[i] for i in src['gold'][ix]]==['silver','white','purple','brown']
    ex[arm]=[voc[i] for i in src['pred'][ix]]
cc=A/'e13_shared_confirm_r01'
sw=[]
for arm in ['J','Both','Rec']:
    for loop in (1,3):
        for name,sl in [('delta',slice(4,5)),('random',slice(5,21)),('direct',slice(3,4))]:
            stat=[]
            for w in range(82201,82213):
                u=np.load(cc/f'{w}_{arm}.npz')
                orig=np.load(C/f'e13/confirm/r01/confirm/{w}/{arm}/rare_8192.npz')
                order=np.arange(1024)^8
                assert np.array_equal(u['indices'][order],u['indices']^8)
                target=orig['target'][u['indices']][order]
                loc=u[f'winner{loop}'][:,0,sl]==target[:,None]
                word=u[f'pred{loop}'][:,0,sl]==u['gold'][order,None]
                stat.append([loc.mean(),word.mean(),(loc&word).mean()])
            base=[x for x in rows(cc/'shared.csv') if (x['arm'],x['field'],x['loop'],x['kind'])==(arm,'branch',str(loop),name)]
            chk(np.mean(stat,0)[:2],[average([float(x[k]) for x in base]) for k in ['selection','answer']])
            sw.append(dict(arm=arm,after=loop,how=name,percent=(100*np.mean(stat,0)).tolist()))
town={}
for arm in ('D22','Binary','Together','Random','Apart'):
    vals=[]
    for f in sorted((C/'e06/confirm/r01/confirm').glob('*/P3/measure.npz')):
        z=np.load(f); j=obj(f.parent/'completed.json')['arms'].index(arm)
        flags=z['history'][j,1:,:,1]==1
        states=np.stack([flags[:,i]&flags[:,z['reg'][z['reg']%16==i%16]].all(1) for i in z['rare']])
        tri=states[:,:-2]&states[:,1:-1]&states[:,2:]
        vals.append([int(f.parents[1].name),int(tri[:,-1].sum()),int(np.where(tri.any(1),tri.argmax(1)+3,65).sum())])
    assert len(vals)==12
    total=np.sum(vals,axis=0)
    town[arm]=dict(stable=int(total[1]),wait=float(total[2]/504),counts=vals)
    rawline=next(a for a in rows(A/'e06_confirm_r01/mean.csv') if a['arm']==arm)
    chk([total[1]/504,total[2]/504],[float(rawline[k]) for k in ['stable','wait']])
facts=dict(grid=grid,sensitivity=rank,spotchecks=points,cd=cd,budget=budget,hits=scores.sum(0).tolist(),
           paired_ci=ci.tolist(),examples=questions,panels=exp,first=ex,switch=sw,towns=town,
           e15_tests=tests[:2],neighbor=rows(A/'e08_neighbors_confirm_r01/tests.csv'))
(OUT/'values.json').write_text(json.dumps(facts,ensure_ascii=False,indent=1)+'\n')
print('Recounts OK',grid,points,budget,ci)
print(ex,[r for r in sw if r['arm']=='Rec' and r['after']==1],[(k,v['stable']) for k,v in town.items()])
