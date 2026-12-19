"""E13: registered candidate, role ablations and round-specific interventions."""
from measure import *
from score_loop import bench,rates
from score_rounds import unpack
arms=['J','Rec','Ask','Both','Late','Filler','Novel']
def test(v):
    a=np.array(v)*100
    low,high=np.quantile(np.random.default_rng(121613).choice(a,(20000,len(a)),replace=True).mean(1),[.05/12,1-.05/12])
    pos=int((a>0).sum());neg=int((a<0).sum());n=len(a)
    return dict(mean=a.mean(),low=low,high=high,n=n,pos=pos,neg=neg,
        positive=bool(n==12 and pos>=10 and a.mean()>=5 and low>0),
        negative=bool(n==12 and neg>=10 and a.mean()<=-5 and high<0))
def audit(src,stage,dst):
    rows=[]
    for folder in sorted((src/stage).iterdir()):
        if not folder.is_dir():continue
        info={a:load(folder/a/'done.json') for a in arms}
        assert len({v['initial'] for v in info.values()})==1
        assert len({v['digest'] for k,v in info.items() if k!='Novel'})==1
        assert info['Both']['digest']!=info['Novel']['digest']
        for panel in ['rare','regular']:
            h=[]
            for a in arms:
                f=np.load(folder/a/(panel+'_8192.npz'))
                h.append(hashlib.sha256(b''.join(f[k].tobytes() for k in ['gold','table','target','records','obj','branch','branchpos','objpos'])).hexdigest())
            assert len(set(h))==1
            rows.append(dict(world=int(folder.name),panel=panel,n_models=len(h),n=len(f['gold']),panel_sha=h[0],init=info['J']['initial']))
    assert len(rows)==2*(4 if stage=='dev' else 12)
    store(dst,'matching',rows)
def score(stage,at):
    dst=OUT/f'e13_{stage}_{at}';src=ROOT/'e13'/stage/at
    dst.mkdir(parents=True,exist_ok=True)
    d=bench(src,stage,dst,'e13')
    audit(src,stage,dst)
    x=d[d.subset=='full'].copy()
    x['paired']=(x.branch+x['item'])/2
    q=store(dst,'read',x[['world','arm','step','panel','n','branch_n','acc','branch','item','paired','fit','evidence','row2','row4','nll']])
    late=q[(q.step==8192)&(q.panel=='rare')]
    pair=late.pivot(index='world',columns='arm',values='paired')
    qual=q[q.step==8192].pivot(index='world',columns=['arm','panel'],values='acc')
    qual=qual.loc[:,['Both','Novel']]
    passed=(qual.Both>=.7).all(axis=1)
    common=(qual>=.7).all(axis=1)
    b=late[late.arm=='Both'].set_index('world').sort_index()
    z=late[late.arm=='Novel'].set_index('world').sort_index()
    works=int(passed.sum())>=10 and b[['branch','item']].mean().min()>=.50
    results={}
    for key,ctrl in [('H15','J'),('H16_timing','Late'),('H16_tokens','Filler'),('R_to_both','Rec'),('Q_to_both','Ask')]:
        results[key]=test(pair.Both-pair[ctrl])
    for key in ('branch','item'):results['H17_'+key]=test(z[key]-b[key])
    out=dict(results=results,usable=bool(works),both_pass=int(passed.sum()),paired_pass=int(common.sum()),
        H15=bool(works and results['H15']['positive']),
        H16=bool(works and results['H16_timing']['positive'] and results['H16_tokens']['positive']),
        H17=bool(works and common.sum()>=10 and z[['branch','item']].mean().min()>=.5 and min(results[k]['low'] for k in ['H17_branch','H17_item'])>-5))
    effects=pd.DataFrame(dict(world=pair.index,both=pair.Both,J=pair.J,rec=pair.Rec,ask=pair.Ask,
        R_only=pair.Rec-pair.J,Q_only=pair.Ask-pair.J,add_Q=pair.Both-pair.Rec,add_R=pair.Both-pair.Ask,
        interaction=pair.Both+pair.J-pair.Rec-pair.Ask,eligible=passed,eligible_both=common))
    store(dst,'effects',effects)
    immutable(dst/'decisions.json',out)
    if stage=='dev':
        immutable(ROOT/'registry/e13-confirm-gate.json',dict(ready=True,arms=arms,source=str(src),criteria='technical only, seven arms, identical initialization and matched tests'))
    print('P1 visible positions',stage, json.dumps({k:v for k,v in out.items() if k!='results'}))
    print(late.groupby('arm')[['acc','branch','item','paired','evidence','row2']].mean().round(4).to_string())
def swap(at,stage,trained):
    src=ROOT/'e13/swap'/at
    dst=OUT/f'e13_swap_{stage}_{at}';dst.mkdir(exist_ok=True,parents=True)
    verified(src)
    control=[];tally=[];rows=[];removed=[]
    for w in sorted((src/stage).iterdir()):
        if not w.is_dir():continue
        dr=w/'Both';world=int(w.name)
        c,t,r=unpack(dr,world)
        control.append(c);tally.extend(t);rows.extend(r)
        f=np.load(dr/'withdraw.npz')
        x=np.load(ROOT/'e13'/stage/trained/stage/w.name/'Both/rare_8192.npz')
        assert all(np.array_equal(f[k],x[k]) for k in ['gold','table'])
        assert np.array_equal(f['Both'],x['pred'])
        for v in ('Both','Rec','Ask','J'):
            a=rates(f[v],f['gold'])
            removed.append(dict(world=world,kept=v,paired=(a['branch']+a['item'])/2,**a))
    store(dst,'endpoints',control);store(dst,'rounds',tally)
    cut=store(dst,'withdrawal',removed)
    val=store(dst,'round_contributions',rows)
    d=val[val.subset=='all']
    c=d[d.change.str.startswith('code')]
    passed=((c.baseline>=.70)&(c.other>=.70)).groupby(c.world).all()
    r=c.groupby(['world','loop']).single.mean().unstack()
    assert len(r)==(4 if stage=='dev' else 12)
    a=test(r[2]-r[4])
    a.update(answer_ready=int(passed.sum()),H18=bool(a['positive'] and passed.sum()>=10))
    immutable(dst/'decisions.json',a)
    print(stage,'H18',a)
    print(cut.groupby('kept')[['acc','paired']].mean().round(4))
if __name__=='__main__':
    if sys.argv[1]=='swap':
        for tag,attempt in zip(['dev','confirm'],sys.argv[3:5]):swap(sys.argv[2],tag,attempt)
    else:score(*sys.argv[1:])
