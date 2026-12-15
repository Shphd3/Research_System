"""S7 to S10 paired comparisons, no model selection on test results."""
import sys,numpy as np,pandas as pd
from read_s2 import ROOT,boot,read
from read_fold_syn import save
D=ROOT/'reviews'
def readone(name):return pd.read_csv(D/(name+'.csv'))
def scale(tag):
    keep=None
    if tag=='s5':
        ok=readone('syntax_arms')
        keep=set(ok[ok.ok].seed)
    hard=readone('hard_'+tag+'_raw')
    gain=readone('gain_'+tag+'_raw')
    curves=readone('gain_'+tag+'_grid')
    if keep:
        hard=hard[hard.seed.isin(keep)];gain=gain[gain.seed.isin(keep)]
        curves=curves[curves.seed.isin(keep)]
    assert not gain.duplicated(['seed','arm','style','k','tune']).any()
    cc=['seed','arm','style','phase','k','target']
    assert np.allclose(curves[curves.selected].set_index(cc).sort_index().score,curves.groupby(cc).score.min())
    assert curves.groupby(cc).size().eq(8).all()
    gain['mode']=gain['tune']+gain['k'].astype(str)
    assert hard.groupby(['seed','style','arm']).size().eq(8).all()
    assert gain.groupby(['seed','style','arm']).size().eq(8).all()
    for t,f in [('top1','fixed1'),('full','fixed2')]:
        i=hard[hard['mode']==t].set_index(cc[:3]).sort_index()
        j=gain[gain['mode']==f].set_index(cc[:3]).sort_index()
        assert (i['tail']-j['tail']).abs().max()<.001
    obs=pd.concat([gain,hard],ignore_index=True)
    mean=obs.groupby(['style','arm','mode'],as_index=False).mean(numeric_only=True)
    save(mean,'calibration_'+tag+'_mean')
    tests=[]
    for (style,a),s in obs.groupby(['style','arm']):
        for left,right in [('top1','full'),('scaled2','top1'),('scaled1','full'),('scaled2','full'),('beta4','full'),('history1','top1'),
             ('history2','full'),('history1','full'),('history1','history2'),('history1','temperature1'),('history2','temperature2'),
             ('replay1','history1'),('replay2','history2')]:
            for met in ['tail','old','macro_acc','general','unseen','unseen_acc']:
                x=s[s['mode']==left].set_index('seed')[met]
                y=s[s['mode']==right].set_index('seed')[met]
                assert x.notna().all() and y.notna().all()
                tests.append(dict(style=style,arm=a,left=left,right=right,metric=met,**boot((x-y).sort_index())))
    z=pd.DataFrame(tests)
    save(z,'calibration_'+tag+'_paired')
    p=hard[hard.cached.notna()].groupby('mode',as_index=False).agg({'cached':'max','binary_changed':'sum','flips':'sum','npos':'sum'})
    save(p,'calibration_'+tag+'_cache')
    print(tag,p.to_string(index=False))
    print(z.query("arm=='value' and metric=='tail' and left in ('history1','history2','top1','scaled2') and right in ('full','top1')")[['style','left','right','delta','lo','hi','wins']].round(5).to_string(index=False))
def branch(tag):
    z=readone('where_'+tag+'_raw')
    a=readone('gain_'+tag+'_raw')
    assert len(z)==256
    mu=z.groupby(['block','arm','scale_target'],as_index=False).mean(numeric_only=True)
    save(mu,'where_'+tag+'_mean')
    rows=[]
    for b,g in z.groupby('block'):
        ref=g[g.scale_target=='only_experts'].set_index('seed')
        confirm=a[(a.arm==ref.arm.iloc[0])&(a.k==2)&(a.tune=='history')].set_index('seed')
        assert (ref['tail']-confirm['tail']).abs().max()<.001
        assert (ref.factor-confirm.factor).abs().max()<.01
        for (k,v),t in g.groupby(['arm','scale_target']):
            for met in ['tail','unseen','fresh_nll','fresh_hit','old','general','macro_acc']:
                vals=t.set_index('seed')[met]-ref[met]
                rows.append(dict(block=b,arm=k,target=v,metric=met,**boot(vals.sort_index())))
    pair=pd.DataFrame(rows)
    save(pair,'where_'+tag+'_paired')
    print(mu[mu.block=='v'][['arm','scale_target','factor','tail','macro_acc','fresh_nll','fresh_hit','old','general']].round(5).to_string(index=False))
if __name__=='__main__':
    for a in sys.argv[1:]:
        if a.startswith('where'):branch(a[5:])
        else:scale(a)
