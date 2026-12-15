"""N7. Per-device medians followed by the median over streams. Fixed inputs."""
from read_real import ROOT,read
import os,numpy as np,pandas as pd
def save(rows,name):
    t=pd.DataFrame(rows)
    t.to_csv(ROOT/'reviews'/('packed_'+name+'.csv'),index=False,encoding='utf-8-sig')
    return t
def main():
    d=ROOT/os.environ.get('DEPLOY_STAGE','deploy-r10')
    assert (d/'DONE').is_file()
    obs=[];errors=[];checks=[]
    for rank in range(4):
        s=read(d/f'stream{rank}.json')
        assert len(s['times'])==100 and len(s['checks'])==20 and len(s['error'])==2
        for z in s['error']:
            b=z['block']
            u=np.load(d/f'stream{rank}_{b}.npy')
            y=np.load(ROOT/'serve-r8'/f'stream{rank}'/f'{b}_raw.npz')['cal1']
            assert np.isfinite(u).all()and u.shape==y.shape==(256,64)
            assert abs(z['maxerr']-np.max(np.abs(u-y)))<1.e-12
            errors.append(z)
        obs+=s['times'];checks+=s['checks']
    raw=save(obs,'times')
    err=save(errors,'error')
    ck=save(checks,'cache')
    print('CE error',err.maxerr.max(),'switch changes',err.route_flips.sum(),'argmax delta',ck.pack_argmax_diff.sum(),
        'cache flips',ck.cache_flips.sum(),'cache max',ck.cache_max.max(),'folded max',ck.pack_logit_diff.max())
    assert not raw.duplicated(['block','stream','batch','mode','round']).any()
    assert raw[['step_ms','prefill_ms','sequence_ms']].min().min()>0
    md=raw.groupby(['block','stream','batch','mode'],as_index=False).median(numeric_only=True).drop(columns='round')
    key=['block','stream','batch']
    for method in ['dense','cal1','full']:
        a=md[md['mode']==method].set_index(key)
        for col in ['step_ms','prefill_ms','sequence_ms']:
            md[col+'_'+method]=md[col].values/a.reindex(md.set_index(key).index)[col].values
    save(md,'stream')
    cols=['block','batch','mode']
    x=md.groupby(cols).median(numeric_only=True).drop(columns='stream')
    for c in ['step_ms','sequence_ms','sequence_ms_dense','sequence_ms_cal1']:
        x[c+'_min']=md.groupby(cols)[c].min()
        x[c+'_max']=md.groupby(cols)[c].max()
    p=save(x.reset_index(),'summary')
    print(p[['block','batch','mode','prefill_ms','step_ms','sequence_ms','sequence_ms_dense','sequence_ms_cal1']].round(4).to_string(index=False))
if __name__=='__main__':main()
