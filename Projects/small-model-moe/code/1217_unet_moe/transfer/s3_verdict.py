"""Resolve the SS3 frozen questions. No data-dependent exclusions in the main estimand."""
from s3_compare import intervals,CELLS
from s3_eval import ROOT,write,seal,sha,strict,check_files,read,shutil,Path,torch
import numpy as np
import pandas as pd
import json,sys
FOCAL='cap_cuv_5'
FLAT=['flat0','flat','flat@0.0015']
REF=FLAT+['par_cuv_5','aux_cuv_5','mean_cuv_5']
ARMS=REF+[FOCAL,'shared','residual','all_residual','nested','parallel_prob','serial_cap','unb_cuv_5','cap_craw_5']
COMPACT_ARMS={'cap_cuv_5','cap_craw_5','aux_cuv_5','par_cuv_5','unb_cuv_5','mean_cuv_5'}

def holm(p):
    x=np.asarray(p,dtype='f8')
    assert np.isfinite(x).all() and np.all((0<=x)&(x<=1))
    ix=x.argsort(kind='stable')
    adjusted=np.empty_like(x)
    adjusted[ix]=np.minimum(1.,np.maximum.accumulate(np.arange(len(ix),0,-1)*x[ix]))
    return adjusted

def verify_pairing(a):
    assert set(a.arm.unique())==set(ARMS) and len(a)==len(ARMS)*96*4
    assert a.params.eq(74752).all() and a.groupby('world').target_hash.nunique().eq(1).all()
    assert a.groupby(['family','mode','lr','cell']).size().eq(4).all()
    assert a.groupby(['family','cell']).reader.nunique().eq(1).all()
    assert a.groupby(['family','stream']).size().eq(16*len(ARMS)).all()
    expected_head = a['arm'].isin(COMPACT_ARMS).astype(int) * 8192
    assert a['head'].eq(expected_head).all(), 'head count differs from preregistered arms'
    assert a.groupby(['family', 'head']).init.nunique().eq(1).all(), 'initialization differs within family and head count'
    assert a.groupby(['family','mode','lr',a.cell.str[-1]]).old_hash.nunique().eq(1).all()
    for k,n in dict(pre=8192,seen=1536,zero=512).items():assert (a[k+'_den']==n).all()
    assert a.groupby(['cell','arm']).change_den.sum().eq(963*32).all()
    print('paired all targets, training streams, first-phase history and initialization by width',flush=True)

def discard(b,manifest):
    # Only load affected checkpoints. Supply the *same* excluded questions to every arm and condition.
    z=b[['archive','arm','world','mode','cell','family','change_num','change_den']].copy()
    d=ROOT/'analysis/r3_no_old'
    t=read(d/'manifest.json')
    assert manifest['data']==t['dataset']==sha(ROOT/'inputs/ss_v3/manifest.json')
    check_files(d,t['files'])
    snapshots={}
    for key,h in manifest['sources'].items():
        p=ROOT/'transfer'/('recount_'+key)/'manifest.json'
        assert sha(p)==h and sha(ROOT/key/'manifest.json')==read(p)['manifest']
        snapshots[key]=read(ROOT/key/'manifest.json')['files']
    rejected=[]
    for world,sub in z.groupby('world'):
        with np.load(d/f'w{world}.npz') as q,np.load(ROOT/'inputs/ss_v3'/f'w{world}.npz') as v:
            if q['lower'].sum(-1).max()<=1:continue
            idx=np.argsort(v['names'])[q['opaque']]
            assert set(idx)==set(range(4,20))
            bad=np.zeros((20,16),bool)
            bad[idx]=q['lower'].sum(-1)>1
            p,x=v['test_plan'],v['test_raw']
            rejected_i=bad[p,x]&(p>=4)&v['target'][p-4]&~v['allowed'][p-4,x]&v['role_c1n0'][p,x].astype(bool)
            if not rejected_i.any():continue
            for j,k in sorted(set(zip(p[rejected_i],x[rejected_i]))):
                assert ((p==j)&(x==k)&rejected_i).sum()==32
                rejected.append(dict(world=int(world),plan=int(j),x=int(k),held_records=32))
            y=v['c1n1'][p[rejected_i],x[rejected_i]]
            for cell in CELLS:
                np.testing.assert_array_equal(y,v[cell][p[rejected_i],x[rejected_i]])
            for i,r in sub.iterrows():
                fn=f"train/w{world}_{r.cell}_{r['mode']}/final.pt"
                f=ROOT/r.archive/fn
                assert snapshots[r.archive][fn]==sha(f)
                output=torch.load(f,map_location='cpu',weights_only=False)['outputs']['x16']
                z.loc[i,'change_num']-=int((output['pred'][rejected_i]==y).sum())
                z.loc[i,'change_den']-=len(y)
    assert len(rejected)==8 and z.groupby(['arm','cell']).change_den.sum().eq(955*32).all()
    groups=z.groupby(['arm','cell','family'])[['change_num','change_den']].sum()
    assert (groups.change_num<=groups.change_den).all() and (groups.change_num>=0).all() and (groups.change_den>0).all()
    return (groups.change_num/groups.change_den).unstack('cell'),rejected

def did(z):
    return z.c1n1-z.c0n1-z.c1n0+z.c0n0

def run(src,out):
    d=ROOT/'transfer'/src
    t=read(d/'manifest.json');check_files(d,t['files'])
    dest=d.with_name(out);dest.mkdir()
    strict(['um1217_inputs_ss_v3']+['um1217_'+k for k in t['sources']],dest/'access.json')
    assert t['families']==list(range(36101,36125))
    def tab(n):return pd.read_csv(d/(n+'.csv'),float_precision='round_trip')
    f=tab('family');a=tab('worlds');u=tab('contrasts')
    verify_pairing(a)
    idx=np.random.default_rng(3171217).multinomial(24,np.full(24,1/24),size=20000)/24
    x=f.pivot(index=['arm','family'],columns='cell',values='change')
    x2,reject=discard(a,t)
    write(dest/'conflicts.csv',reject)
    rows=[];primary=[]
    for kind,data in [('all',x),('identified',x2)]:
        for arm in ARMS:
            v=data.loc[FOCAL] if arm==FOCAL else data.loc[FOCAL]-data.loc[arm]
            for cond,vals in [(k,v[k])for k in CELLS]+[('C_by_N',did(v))]:
                res=dict(scope=kind,ref=arm if arm!=FOCAL else 'none',cell=cond,**intervals(vals.to_numpy(),idx))
                if kind=='all' and arm!=FOCAL:
                    chk=u[(u.arm==FOCAL)&(u.ref==arm)&(u.cell==cond)&(u.metric=='change')]
                    assert len(chk)==1
                    for k in ['estimate','lo','hi','two_sided_sign']:
                        np.testing.assert_allclose(res[k],chk.iloc[0][k],atol=1e-13)
                    if cond=='c1n1' and arm in REF:primary.append(res.copy())
                rows.append(res)
    assert len(primary)==6
    for row,p in zip(primary,holm([r['two_sided_sign'] for r in primary])):
        row.update(holm_sign=p,positive_ci_and_holm=bool(row['lo']>0 and p<.05))
    write(dest/'primary.csv',primary)
    write(dest/'sensitivity.csv',rows)
    guard=[]
    for arm,g in a[a.cell=='c1n1'].groupby('arm'):
        arm0=a[a.arm==arm]
        counts=dict(arm=arm,min_pre=g.pre.min(),min_any_pre=arm0.pre.min(),pre_below=int((g.pre<.95).sum()),
                    min_hard_pre=g.hard_old_init.min() if g.hard_old_init.notna().any() else '')
        for k in ('old_risk','seen_risk','change_risk','change','zero','keep','seen_review','old_review','old'):
            for fld in ('_num','_den'):counts[k+fld]=int(g[k+fld].sum())
        counts.update(examples=int(57344*len(g)),tps=57344*len(g)/g.train_s.sum(),wall_tps=57344*len(g)/g.wall.sum(),
                      mac=g.mac.mean(),hard_mac=g.hard_mac.mean(),metric_mac=g.metric_mac.mean())
        guard.append(counts)
    write(dest/'retention.csv',guard)
    a1=u[(u.arm==FOCAL)&u.ref.isin(REF)&(u.cell=='c1n1')&u.metric.isin([
        'old_risk','seen_auc','seen_review','seen_risk','zero','keep','change_review','hard_change',
        'old_nll','change_nll','zero_nll','seen_nll','old','old_review'])]
    a1.to_csv(dest/'joint.csv',index=False)
    for script in ['s3_verdict.py','s3_compare.py','s3_eval.py']:
        shutil.copyfile(Path(__file__).with_name(script),dest/script)
    seal(dest,dict(source=src,digest=sha(d/'manifest.json'),independent=24,excluded_only_in_sensitivity=8,
           identification_sha=sha(ROOT/'analysis/r3_no_old/manifest.json'),method='equal-family pairs, Holm over two-sided sign tests on six C1N1 primary differences'))
    for p in primary:print(p['ref'],p['estimate'],p['lo'],p['hi'],p['holm_sign'])
    print('minimum pre',a[a.cell=='c1n1'].pre.min(),'candidate',a[(a.cell=='c1n1')&(a.arm==FOCAL)].pre.min())
if __name__=='__main__':run(*sys.argv[1:])

