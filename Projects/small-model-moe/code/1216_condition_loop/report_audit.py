"""Audit a self-contained meeting copy and replay its calculations without any model files."""
import sys,hashlib,json,os,re,math,gzip,base64,struct,csv
from pathlib import Path
from xml.etree import ElementTree as ET
from tempfile import TemporaryDirectory
import numpy as np
import pandas as pd
from plots import selects
from assemble import build
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def groups(path):
    a=pd.read_csv(path)
    assert a.columns.tolist()==['panel','condition','series','world','value','unit']
    assert np.isfinite(a.value).all() and not a[['panel','condition','world','unit']].isna().any().any()
    assert a.unit.nunique()>=1
    if path.name.startswith('s01'):assert a.world.nunique()==4
    return len(a)
def links(path,strict=True):
    s=path.read_text()
    n=0
    for label,t in re.findall(r'\[([^\]]*)\]\(([^)]+)\)',s):
        if t.startswith(('http://','https://','mailto:','thread:','chatgpt-','#')):continue
        p=Path(t.split('#')[0])
        # Portable report archive can omit formal owners and cluster paths.
        if not strict and (p.is_absolute() or '..' in p.parts):continue
        assert (path.parent/p).exists(),(path,t)
        n+=1
    return n
def meeting(path):
    s=path.read_text()
    assert [h for h in re.findall('^## (.+)$',s,re.M)]==['目的','结论','假设','分析'],path
    t=s.split('## 结论\n',1)[1].split('## 假设\n',1)[0].strip()
    z=t.split('### ')[1:]
    assert t.startswith('### ') and z
    figures=[]
    for find in z:
        head,img,*_=find.split('\n\n')
        assert head.endswith('。') and head.count('。')==1,(path,head)
        assert '\n' not in head and not any(x in head for x in '；;：:？！?'),head
        assert re.fullmatch(r'!\[.+\]\(.+\.svg\)',img),(head,img)
        figures.append(Path(img.split('](')[1][:-1]).stem)
    assert len(set(figures))==len(figures)
    hypo=s.split('## 假设\n',1)[1].split('## 分析\n',1)[0]
    assert re.search(r'H[1-9]',hypo)
    nums=[int(x) for x in re.findall(r'^(\d+)\. ',s.split('## 分析\n',1)[1],re.M)]
    assert nums==list(range(1,len(nums)+1)) and len(nums)>=3,(path,nums)
    return figures
def conditions(dest):
    """Use integer counts rather than flags or printed percentages."""
    def dat(k):return pd.read_csv(dest/'data'/(k+'.csv'))
    tests=[];seeds=set()
    for name,n in [('p0',5),('p0_transfer',9),('bind_raw',7),('joint_roles',8),('scope_raw',6)]:
        df=dat(name)
        if 'subset' in df:df=df[df.subset=='full']
        test=df.loc[df.step==8192]
        assert test.groupby(['world','panel']).size().eq(n).all()
        assert test.world.nunique()==12 and len(test)==24*n
        assert not seeds.intersection(test.world)
        seeds.update(test.world)
        for metric in ('branch','item'):
            assert (2*test[metric+'_n']==test.n).all()
            assert np.allclose(test[metric],test[metric+'_correct']/test[metric+'_n'])
            assert (test[metric] <= test.acc+1e-9).all()
        assert np.allclose(test.acc,test.correct/test.n)
        if name in ('bind_raw','scope_raw'):
            matched=dat(name[:-3]+'read')
            key=['world','arm','panel','step']
            for c in ['acc','item','branch','n']:
                assert np.allclose(df.set_index(key).sort_index()[c],matched.set_index(key).sort_index()[c])
        if name in ('joint_roles','bind_raw','scope_raw'):
            v=matched if name.endswith('_raw') else df
            assert np.allclose(v.paired,(v['item']+v.branch)/2)
        if name=='p0_transfer':
            for m in dat('p0_estimates').itertuples(index=False):
                k=test[test.panel==m.panel].pivot(index='world',columns='arm',values=m.metric)
                assert abs(m.mean-100*(k[m.treatment]-k[m.reference]).mean())<1.e-7
        tests.extend(test.n.tolist())
    return int(sum(tests))

def recompute(dest,exp):
    """Cross-check estimates in the portable copy against cells and complete waiting curves."""
    def dat(name):return pd.read_csv(dest/'data'/(name+'.csv'))
    base=exp=='e05'
    key=['world','arm']
    tab=dat('p3' if base else 'online_online').set_index(key).sort_index()
    cells=dat('p23_by_cell' if base else 'online_online_cells')
    if base:cells=cells.loc[cells.task=='P3']
    c=cells.set_index(key+['cell']).sort_index()
    w=dat('p23_p3_curves' if base else 'online_online_curves')
    h=dat('p23_through_cells' if base else 'online_through_cells').rename(columns={'id':'cell'}).set_index(key+['cell']).sort_index()
    assert len(tab)==12*19 and len(c)==len(tab)*42 and c.index.is_unique
    assert c.index.equals(h.index) and np.array_equal(h['first'],c.wait)
    assert np.array_equal(np.minimum(65,h.last_failure+3),h.through)
    assert np.array_equal(c.stable.astype(bool),h.through<=64)
    assert (h.through>=c.wait).all()
    byarm=c.groupby(level=key)
    assert (byarm.size()==42).all() and tab.index.equals(byarm.size().index)
    for k in ['wait','stable','final']:
        assert np.allclose(tab[k],byarm[k].mean(),atol=1e-9,rtol=0)
    assert np.allclose(tab.ever,(c.wait<=64).groupby(level=key).mean(),atol=1e-9)
    assert set(w.epoch)==set(range(1,65))
    hist=w.pivot(index=key,columns='epoch',values='ever').sort_index()
    assert (np.diff(hist.to_numpy(),axis=1)>=-1e-10).all()
    assert np.allclose(tab.wait,65-hist.sum(axis=1),rtol=0,atol=1e-7)
    assert np.allclose(w[w.epoch==64].set_index(key).sort_index()['rolling'],tab.stable)
    assert np.allclose(dat('p23_through' if base else 'online_through').set_index(key).sort_index().through,h.groupby(level=key).through.mean())
    d=json.loads((dest/'data'/('rules_'+exp+'.json')).read_text())
    assert len(d['rules'])==42 and len(d['arms'])==19
    for row in d['rules']:
        for m in row['runs']:
            k=d['world'],m['arm'],row['cell']
            pred=m['pred'];wr=m['wrong']
            assert len(pred)==len(wr)==65
            ok=[d['vocab'][pred[t]]==row['actual'] and wr[t]==0 for t in range(1,65)]
            success=next((t for t in range(3,65) if all(ok[t-3:t])),65)
            durable=next((t for t in range(3,65) if all(ok[t-3:])),65)
            assert m['wait']==success==c.loc[k,'wait']
            assert m['stable']==all(ok[-3:])==c.loc[k,'stable']
            assert h.loc[k,'through']==durable
    return len(c)

def conflicts(dest,tag):
    def dat(k):return pd.read_csv(dest/'data'/(tag+'_'+k+'.csv'))
    key=['rule','world','a','b']
    v=dat('by_policy');z=dat('pairs');w=dat('worlds')
    fields=['default_pair','same_nondefault','both_right','other','either_default','same_target']
    assert np.array_equal((v.group_a==v.group_b),v.same)
    assert np.array_equal(v.groupby(key).same.transform('nunique')>1,v.switched)
    assert np.allclose(v[fields[:4]].sum(1),1)
    a=v[v.switched].copy()
    a['group']=np.where(a.same==1,'same','different')
    pairs=a.groupby(key+['group'])[fields].mean()
    b=z[(z.period=='end')&(z.subset=='switch')].set_index(key+['group']).sort_index()
    assert pairs.index.equals(b.index) and np.allclose(pairs,b[fields])
    c=z.groupby(['rule','world','subset','group','period'])[fields].mean()
    d=w.set_index(c.index.names).sort_index()
    assert c.index.equals(d.index) and np.allclose(c,d[fields])
    for t in dat('tests').itertuples():
        x=b[b.index.get_level_values('rule')==t.rule].groupby(['world','group'])[t.test].mean().unstack()*100
        assert np.isclose(x.same.mean(),t.same) and np.isclose(x.different.mean(),t.different)
        p=(x.same-x.different).values*(1 if t.test=='same_nondefault' else -1)
        assert np.isclose(p.mean(),t.mean) and (p>0).sum()==t.pos and len(p)==t.n
        assert len(b[b.index.get_level_values('rule')==t.rule])==2*t.pairs
    return len(pairs)//2

def order_test(dest):
    def dat(k):return pd.read_csv(dest/'data'/('horizon_'+k+'.csv'))
    ids=['world','arm','epoch']
    a=dat('cells');c=dat('long').set_index(ids).sort_index()
    assert (a.groupby(ids).size()==42).all() and len(c)==12*3*3
    assert ((a.wait>=3)&(a.wait<=a.epoch+1)).all()
    a['ever']=a.wait<=a.epoch
    for k in ['wait','stable','ever']:
        assert np.allclose(c[k],a.groupby(ids)[k].mean())
    assert (a.stable<=a.ever).all()
    p=a.pivot(index=['world','arm','rule'],columns='epoch',values='wait')
    assert np.allclose(p.to_numpy(),np.minimum(p[256].to_numpy()[:,None],p.columns.to_numpy()+1))
    return len(a)

def prefix_test(dest):
    def dat(k):return pd.read_csv(dest/'data'/('prefix_'+k+'.csv'))
    ids=['rule','world','arm']
    df=dat('raw').set_index(ids).sort_index()
    c=dat('cells').set_index(ids+['cell']).sort_index()
    assert df.index.is_unique and c.index.is_unique and len(df)==12*2*18
    assert len(c)==len(df)*42 and (c.groupby(level=ids).size()==42).all()
    assert np.array_equal(np.minimum(65,c.last_failure+3),c.through)
    assert np.array_equal(c.stable,c.through<=64) and (c.through>=c.wait).all()
    for k in ['wait','through','stable','final']:
        assert np.allclose(df[k],c.groupby(level=ids)[k].mean())
    curves=dat('curves')
    hist=curves.pivot(index=ids,columns='epoch',values='ever').sort_index()
    assert hist.index.equals(df.index) and hist.shape[1]==64 and (np.diff(hist,axis=1)>=-1e-9).all()
    assert np.allclose(65-hist.sum(axis=1),df.wait)
    assert np.allclose(curves[curves.epoch==64].set_index(ids).sort_index()['rolling'],df.stable)
    a=df.reset_index()
    a['arm']=a.arm.str.replace(r'^(Col|Rand)[123]$',r'\1',regex=True)
    world=dat('worlds').set_index(ids).sort_index()
    assert np.allclose(a.groupby(ids).mean()[world.columns],world)
    for row in dat('tests').itertuples(index=False):
        t=world.loc[row.rule].unstack('arm')
        dif=t.wait[row.reference]-t.wait[row.test]
        assert np.isclose(dif.mean(),row.mean) and (dif>0).sum()==row.pos
        assert np.isclose((t.stable[row.test]-t.stable[row.reference]).mean(),row.stable)
    for rule in ('Native','Rotated'):
        obj=json.loads((dest/'data'/('rules_'+rule.lower()+'.json')).read_text())
        assert len(obj['rules'])==42
        for q in obj['rules']:
            assert len(q['runs'])==18
            for arm in q['runs']:
                key=(rule,obj['world'],arm['arm'],q['cell'])
                ok=[obj['vocab'][arm['pred'][t]]==q['actual'] and arm['wrong'][t]==0 for t in range(1,65)]
                trip=[k for k in range(3,65) if all(ok[k-3:k])]
                assert min(trip+[65])==arm['wait']==c.loc[key,'wait']
                assert all(ok[-3:])==arm['stable']==c.loc[key,'stable']
                assert min([k for k in trip if all(ok[k:])]+[65])==c.loc[key,'through']
    return len(c)


def scope_and_energy(dest):
    def dat(k):return pd.read_csv(dest/'data'/(k+'.csv'))
    a=dat('scope_read')
    r=a[(a.panel=='rare')&(a.step==8192)].set_index(['world','arm'])
    x=dat('scope_checks').set_index('world')
    y=dat('scope_crossed').pivot(index='world',columns='mode',values='match')
    assert np.allclose(x.diag01,y.double_branch_item) and np.allclose(x.diag10,y.double_item_branch)
    assert np.allclose(x.cancel,(y.double_branch_branch+y.double_item_item)/2)
    assert np.allclose(x.H24,50*(y.K_addr_branch+y.K_addr_item-y.V_addr_branch-y.V_addr_item))
    assert np.allclose(x.H25,50*(y.V_code_branch+y.V_code_item-y.K_code_branch-y.K_code_item))
    q=dat('scope_crossed').pivot(index='world',columns='mode',values='diagonal')
    z=[]
    for h,k in [('branch','item'),('item','branch')]:
        z.append(q['double_'+h+'_'+k]-q[['native','K_addr_'+h,'V_code_'+k]].max(1))
    assert np.allclose(x.H26,50*(z[0]+z[1]))
    eff={'H44':('Rec','J','paired'),'H45':('Rec','Pad','paired')}
    for t,arm in [('H46','ZeroRec'),('H47','Row')]:
        for f in ['branch','item']:eff[t+'_'+f]=(arm,'Rec',f)
    observed={tag:100*(r[f].unstack()[to]-r[f].unstack()[ref]) for tag,(to,ref,f) in eff.items()}
    observed.update({'H48_address':x.H24,'H48_content':x.H25,'H48_crossed':x.H26})
    for row in dat('scope_tests').itertuples():
        vals=observed[row.name].to_numpy()
        assert np.isclose(vals.mean(),row.mean) and (vals>0).sum()==row.pos and (vals<0).sum()==row.neg
        lo,hi=np.quantile(np.random.default_rng(121644).choice(vals,(20000,len(vals))).mean(1),[.05/18,1-.05/18])
        assert np.allclose([lo,hi],[row.low,row.high])
    keys=['rule','world','cell']
    samp=dat('equal_samples')
    b=samp.pivot(index=keys,columns='arm',values='response')
    assert len(b)==2*12*42
    for fld in ['response','source']:
        vals=samp.pivot(index=keys,columns='arm',values=fld)
        assert np.allclose(vals.E,vals.Match,atol=1e-7) and np.allclose(vals.E,vals.Match2,atol=1e-7)
    assert np.allclose(samp.held,1000*(samp.prior-samp.new))
    assert np.all(samp.old_abs+1e-9>=abs(samp.old_signed))
    for t in dat('equal_tests').itertuples():
        fld='old_abs' if t.test=='H52' else 'held'
        data=samp[samp.rule==t.rule].groupby(['world','arm'])[fld].mean().unstack()
        paired=(data.E-data.Match)*(-1 if t.test=='H52' else 1)
        assert np.isclose(paired.mean(),t.mean) and (paired>0).sum()==t.pos
    return len(samp)

def match_neighbors(dest):
    def dat(s):return pd.read_csv(dest/'data'/('neighbors_'+s+'.csv'))
    a=dat('assignments')
    b=pd.read_csv(dest/'data'/'prefix_cells.csv')
    t=b[b.arm.str.startswith('Rand')]
    assert len(a)==len(t)==len(a.merge(t,on=['rule','world','cell','arm','wait','stable'],validate='one_to_one'))==3024
    assert np.all(np.select([(a.regular>0)&(a.exceptions>0),a.regular>0,a.exceptions>0],['both','old','rare'],'clean')==a.kind)
    m=dat('matched')
    g=dat('tests')
    for k in ['old','rare']:
        v=a.pivot_table(index=['world','rule','cell'],columns='kind',values=['wait','stable'])
        delta=v['wait'][k]-v['wait']['clean']
        rate=100*(v['stable']['clean']-v['stable'][k])
        z=m[m.kind==k].set_index(['world','rule','cell']).sort_index()
        for measure,s in [('delay',delta),('loss_pp',rate)]:
            assert np.allclose(z[measure],s.dropna().sort_index())
            for rule,vec in s.dropna().groupby('rule'):
                f=g[(g.kind==k)&(g.rule==rule)&(g.metric==measure)].iloc[0]
                spans=vec.groupby('world').mean().values
                assert len(vec)==f['count'] and len(spans)==12 and np.isclose(f['mean'],spans.mean())
                lo,hi=np.percentile(np.random.default_rng(121653).choice(spans,(20000,len(spans))).mean(1),[2.5,97.5])
                assert np.allclose((f.low,f.high),(lo,hi))
    return len(a)
def stops(dest):
    def dat(s):return pd.read_csv(dest/'data'/('write_'+s+'.csv'))
    d=dat('dose')
    ids=['rule','world','draw','kind']
    pair=d.pivot(index=ids,columns='policy',values='cut')
    assert (pair.Hit==pair.Other).all() and (pair.Rand==0).all() and (pair.Col==0).all()
    assert (pair.xs('rare',level='kind').Warm==0).all()
    assert (pair.xs('old',level='kind').Warm==104832).all()
    c=dat('cells');r=dat('raw')
    keys=['rule','world','arm']
    assert len(c)==12*2*28*42 and (c.groupby(keys).size()==42).all()
    assert ((c.through<=64)==(c.stable==1)).all()
    assert ((c.wait<=64)==(c.ever==1)).all()
    assert (c.through>=c.wait).all()
    raw=r.set_index(keys).sort_index()
    for key in ['wait','through','stable','final','ever']:
        assert np.allclose(raw[key],c.groupby(keys)[key].mean())
    curves=dat('curve')
    assert len(curves)==12*2*28*64
    assert np.allclose(65-curves.groupby(keys).passed.sum(),raw.wait)
    assert np.allclose(curves[curves.epoch==64].set_index(keys).sort_index().overall,raw.overall)
    m=dat('matching')
    assert len(m)==1512 and np.all(m.eligible==((m.old>0)&(m.rare==0)))
    qry=c[c.policy.isin(['Hit','Other','Rand'])].merge(m[['world','draw','cell','eligible']],on=['world','draw','cell'],how='left',validate='many_to_one')
    assert (qry.eligible_x==qry.eligible_y).all()
    small=qry[qry.eligible_y].pivot_table(index=['rule','world'],columns='policy',values='wait')
    allq=c.pivot_table(index=['rule','world'],columns='policy',values='wait')
    comp={'H54':small.Other-small.Hit,'H55':allq.Rand-allq.Warm,'H56':allq.Rand-allq.Prob,
          'H57':allq.Rand-allq.Col,'H58':(allq.Rand-allq.Warm)-(allq.Col-allq.ColWarm)}
    checks=dat('tests')
    for obj in checks.itertuples():
        v=comp[obj.name].loc[obj.rule].values
        assert np.isclose(obj.mean,v.mean()) and len(v)==12
        assert (v>0).sum()==obj.pos and (v<0).sum()==obj.neg
        lo,hi=np.percentile(np.random.default_rng(121654).choice(v,(20000,len(v))).mean(1),[.25,99.75])
        assert np.allclose([obj.low,obj.high],[lo,hi])
        if obj.check_quality:
            args=['stable','old','final','old_ce','overall']
            world=r[r.rule==obj.rule].groupby(['policy','world'])[args].mean()
            delta=(world.loc[obj.method]-world.loc[obj.ref]).mean()
            ok=(delta[args[:3]].min()>=-.01 and delta[args[3:]].max()<=.01)
            assert ok==obj.forward_quality
            assert (ok and lo>0 and (v>0).sum()>=10 and v.mean()>=2)==obj.forward
    return len(c)

def retention(dest,packet):
    """Recheck first failures, both denominators and all paired step interventions."""
    def dat(name):return pd.read_csv(dest/'data'/(name+'.csv'),float_precision='round_trip')
    f=dat('health_epochs');z=dat('health_worlds')
    key=['world','rule','arm']
    t=dat('write_curve');u=key+['epoch']
    a=f.set_index(u).sort_index();b=t.set_index(u).sort_index()
    assert len(a)==672*64 and a.index.equals(b.index)
    assert np.array_equal(a.old_n,np.rint(b.old*150)) and np.array_equal(a.rare_n,np.rint(b.rare*42))
    worst=f.groupby(key).old_n.min().sort_index()
    assert np.array_equal(worst,z.set_index(key).sort_index().worst)
    assert ((worst<75).sum(),(worst<135).sum())==(38,39)
    assert ((worst.loc[2027010112]<75).sum())==19
    ht=dat('health_checks')
    assert ht.n.sum()==258048 and ht.changed.sum()==0 and ht.max_loss.max()<.002
    r=dat('health_replays')
    assert len(r)==2*4*672
    assert ((r.old+r.old_found-r.old_lost)==r.old_off).all()
    assert ((r.rare+r.rare_found-r.rare_lost)==r.rare_off).all()
    q=r[(r.form==3)].set_index(u).sort_index()
    assert q.index.equals(a.loc[q.index].index) and np.array_equal(a.loc[q.index].old_n,q.old)
    bad=r[(r.form==3)&(r.epoch==64)&(r.old<135)].sort_values('world')
    assert list(bad.old)==[23,97,102] and list(bad.old_off)==[9,13,12]
    assert (dat('step_token_checks').changed==0).all()
    v=dat('step_verified')
    assert len(v)==4 and v.label_count.sum()==13824 and v.changed.sum()==0
    assert v.replayed.sum()==7056 and v.compared.sum()==1934784 and v.all_equal.all()
    assert v.branch_fraction.abs().max()<.001 and np.allclose(v.shared_fraction,1,atol=.0001)
    for name in ('tokens','timeline','mix','batches'):
        table=dat('step_'+name)
        frame=pd.DataFrame(packet['failure'][name])
        pd.testing.assert_frame_equal(table,frame,check_dtype=False,check_exact=True)
    h=dat('step_timeline');s=dat('step_tokens');m=dat('step_mix')
    assert len(h)==676 and len(m)==72 and len(s)==128
    for obs in v.itertuples():
        row=obs.world
        tt=h[h.world==row].set_index('cursor').sort_index()
        start=a.loc[(row,obs.rule,obs.arm)]
        assert int(start.index[start.old_n.lt(75)][0])==obs.epoch
        assert obs.cursor==tt.old_ce.diff().idxmax()
        d=m[m.world==row].set_index('mask')
        assert set(d.index)==set(range(18))
        assert d.old[0]==d.old[1]==tt.old[obs.cursor-1] and d.old[15]==tt.old[obs.cursor]
        assert np.allclose(d.old_ce-d.old_ce[0],d.change)
        assert np.allclose([obs.rise,obs.shared,obs.branch],d.change.loc[[15,14,1]])
        sn=s[s.world==row]
        assert (sn[sn.position>0].groupby('position').size()==2).all()
        fixed=sn[sn.position==0].set_index('source')
        assert abs(fixed.old_ce['all']-d.old_ce[14])<.002
        obj=sn[(sn.position==12)&(sn.source=='only')].iloc[0]
        assert abs(fixed.old_ce['object']-obj.old_ce)<1.e-6
        assert (fixed.change['object']>.8*obs.shared)==(row in (2027010111,2027010112))
        if row==2027010109:
            assert tt.loc[168,'top']=='depot' and tt.loc[168,'n_top']==150
            assert np.array_equal(sn[sn.position==8].set_index('source').old.loc[['only','omit']],[0,150])
            assert d.old[0]==147 and d.old[15]==0
    return len(h)

def read_times(dest,packet):
    d=pd.read_csv(dest/'data'/'timing_worlds.csv')
    assert len(d)==72 and (d.selected==(d['round']==np.where(d.cal2>=d.cal3,2,3))).all()
    assert np.allclose(d.diagonal,(d.diag01+d.diag10)/2)
    assert np.allclose(d.cross,100*(d.diagonal-d.reference))
    t=pd.read_csv(dest/'data'/'timing_tests.csv')
    assert len(t)==18 and set(d.cohort)=={'main','earlier','zero'}
    assert packet['phase']==json.loads((dest/'data'/'phase_examples.json').read_text())
    n=0
    for cohort,s in d.groupby('cohort'):
        chosen=s[s.selected].set_index('world').sort_index()
        v=s.pivot(index='world',columns='round',values='diagonal')
        z=s[~s.selected].set_index('world').sort_index()
        dif={'fixed2':100*(chosen.diagonal-v[2]),'fixed3':100*(chosen.diagonal-v[3]),
             'opposite':100*(chosen.diagonal-z.diagonal),'address':chosen.address,'content':chosen.content,'cross':chosen.cross}
        for r in t[t.cohort==cohort].itertuples():
            u=dif[r.label].values
            assert np.isclose(u.mean(),r.mean) and (u>0).sum()==r.pos and (u<0).sum()==r.neg
            l,h=np.quantile(np.random.default_rng(121659).choice(u,(20000,len(u))).mean(1),[.05/24,1-.05/24])
            assert np.allclose([l,h],[r.low,r.high])
        models=packet['phase'][cohort]
        assert len(models)==12
        for w in models:
            obs=chosen.loc[w['world']]
            assert w['choice']==obs.choice and np.isclose(w['both'],obs.diagonal)
            assert len(w['answers'])==16 and len(w['records'])==4
            for r in w['answers']:
                assert r['answer']==w['records'][r['target']]['answer']
                assert len(r['result'])==24
                n+=1
    return n

def verify(dest,source=False,partial=False):
    files=['audit.md','brief.md','report.md']
    figures=set(p.stem for p in (dest/'figures').glob('*.svg'))
    nlinks=nrows=0
    if not partial:
        used=set()
        for name in files:
            f=dest/name
            used.update(meeting(f));nlinks+=links(f,source)
        assert used==figures,(sorted(used-figures),sorted(figures-used))
        ids=set(int(z) for z in re.findall(r'\bH(\d+)\b',(dest/'audit.md').read_text()))
        assert set(range(1,63))<=ids,sorted(set(range(1,63))-ids)
        assert set(v['chart'] for v in json.loads((dest/'deck.json').read_text())['findings'])<=figures
        for f in (dest/'README.md',dest/'source'/'README.md'):nlinks+=links(f,source)
    for tag in sorted(figures):
        prefix=dest/'figures'/tag
        for suffix in ('.svg','.png','.pdf','.csv'):assert prefix.with_suffix(suffix).stat().st_size>100
        svg=ET.parse(prefix.with_suffix('.svg')).getroot()
        assert not svg.findall('.//{http://www.w3.org/2000/svg}image')
        assert len(svg.findall('.//{http://www.w3.org/2000/svg}text'))>10
        nrows+=groups(prefix.with_suffix('.csv'))
        p=prefix.with_suffix('.png').read_bytes()
        assert int.from_bytes(p[16:20],'big')==2250
        i=p.index(b'pHYs')
        assert abs(struct.unpack('>I',p[i+4:i+8])[0]*.0254-300)<.2
        assert prefix.with_suffix('.pdf').read_bytes().startswith(b'%PDF-')
    lineage=list(csv.DictReader((dest/'data/lineage.csv').open()))
    assert len(lineage)==len({l['relative'] for l in lineage})
    for line in lineage:
        p=dest/line['relative']
        assert sha(p)==line['sha256'],p
        if source:assert sha(Path(line['analysis']))==line['sha256']
    if not partial:
        assert sum(recompute(dest,trial) for trial in ('e05','e06'))==19152
        assert conditions(dest)>0

        assert scope_and_energy(dest)==6048
        assert match_neighbors(dest)==3024 and stops(dest)==28224
        assert order_test(dest)==4536 and prefix_test(dest)==18144
        assert conflicts(dest,'same')==291 and conflicts(dest,'unmarked')>0
        s=(dest/'index.html').read_text()
        assert not re.findall(r'(?:src|href)="(?!#)',s)
        packet=json.loads(s.split('<script type="application/json" id="packet">',1)[1].split('</script>',1)[0])
        assert set(packet['svg'])==figures
        assert read_times(dest,packet)==576
        assert retention(dest,packet)==676
        assert (dest/'brief.pdf').stat().st_size>50000
        runs=pd.read_csv(dest/'data'/'execution_jobs.csv')
        assert runs.job.nunique()==19 and (runs.status=='SUCCEEDED').sum()==18 and (runs.status=='FAILED').sum()==1
        for tag in figures:
            assert packet['svg'][tag]==(dest/'figures'/(tag+'.svg')).read_text().strip()
            assert packet['csv'][tag]==(dest/'figures'/(tag+'.csv')).read_text()
        for tag,record in packet['filedata'].items():
            if 'content' in record:
                assert gzip.decompress(base64.b64decode(record['content']))==(dest/'data'/tag).read_bytes()
            else:
                k,v=record['direct']
                assert packet[k][v]==json.loads((dest/'data'/tag).read_text())
        for key,z in [('tables','table'),('rules','rules')]:
            for e in ['e11','e13','e15'] if key=='tables' else ['e05','e06','native','rotated']:
                assert packet[key][e]==json.loads((dest/'data'/(z+'_'+e+'.json')).read_text())
        assert packet['changes']==json.loads((dest/'data/changes.json').read_text())
        assert (dest/'meeting.pdf').stat().st_size>100000

        assert set(packet['changes'])=={'Both','Novel','J','Rec'}
        groups0=packet['changes']
        for treatment,ws in groups0.items():
            assert len(ws)==12
            for example,ref in zip(ws,groups0['Both']):
                for field in ['world','table','records']:assert example[field]==ref[field]
                assert len(example['queries'])==16
                for a,b in zip(example['queries'],ref['queries']):
                    assert a['query']==b['query'] and a['answer']==b['answer']
                    assert ('read' in a)==(treatment in ['Both','Novel'])
                    for step in [1,8,9]:
                        assert len(a['moves'][str(step)])==2
    with TemporaryDirectory() as t:
        tmp=Path(t);(tmp/'data').symlink_to((dest/'data').resolve(),target_is_directory=True)
        selects(tmp,['p0','p1','p2','p3','guards','where','word'] if partial else None)
        if not partial:
            assert figures==set(p.stem for p in (tmp/'figures').glob('*.svg'))
            for f in files:(tmp/f).write_text((dest/f).read_text())
            build(tmp)
            assert sha(tmp/'index.html')==sha(dest/'index.html')
        for f in (tmp/'figures').iterdir():assert sha(f)==sha(dest/'figures'/f.name),f
    r=dict(charts=len(figures),links=nlinks,values=nrows,sources=len(lineage),scope='workspace' if source else 'offline')
    print(json.dumps(r,ensure_ascii=False))
    return r
if __name__=='__main__':verify(Path(sys.argv[1]),'--workspace' in sys.argv,'--partial' in sys.argv)
