"""N4 compares rank sensitivity on the original N1 streams, using raw end losses."""
from read_real import ROOT,read
from read_ntp import SPLIT,boot
import numpy as np,pandas as pd,sys
OUT=ROOT/'ntp_results'
def save(df,name):
    df.to_csv(OUT/('ranks_'+name+'.csv'),index=False,encoding='utf-8-sig')
def scan(folder):
    assert (folder/'DONE').exists()
    raw=[];controls=[]
    for i in range(4):
        ref=ROOT/'ntp-r3'/f'stream{i}'
        p=folder/f'stream{i}'
        meta,old=read(p/'manifest.json'),read(ref/'manifest.json')
        orig=np.load(ref/'start.npy')
        masks=np.load(ref/'mask.npz')
        assert old['train']==meta['train'] and old['validation']==meta['validation']
        assert meta['origin_err']<1e-4 and orig.shape==(128,64)
        assert len(meta['order'])==45
        for definition,basis in read(p/'verify.json').items():
            assert len(set(basis['all']))==171 and min(basis['agreement'])>.999
            controls.append(dict(stream=i,definition=definition,mincos=min(basis['agreement']),orig_err=meta['origin_err']))
            for r in [8,32,85,171]:
                for method in ['a0','learn','equal']:
                    key=f'split_{definition}_{method}_0.3'
                    loc=(ref if r==8 else p/f'r{r}')/key
                    q=read(loc/'result.json')
                    seq=pd.DataFrame(q['trace'])
                    assert len(seq)==128 and q['tokens']==65536 and q['arm']==['split',definition,method,.3]
                    assert np.isfinite(seq.values).all()and seq.relative_grad.max()<1e-4
                    err=((seq.step_norm-seq.proposed).abs()/seq.proposed.clip(lower=1e-12)).max()
                    assert err<1e-4 and (loc/'final.pt').stat().st_size>10000
                    ce=np.load(loc/'eval.npy')
                    assert orig.shape==ce.shape and np.isfinite(ce).all()
                    row=dict(stream=i,r=r,definition=definition,method=method,mean_step=seq.step_norm.mean(),energy=seq.xenergy.mean(),
                            alpha=seq.alpha.iloc[-1]if method=='learn'else int(method=='equal'),
                            grad_err=seq.relative_grad.max(),update_err=err,train_s=q['train_s'])
                    end=q['hist'][-1]
                    for k in SPLIT:
                        mm=masks[k]
                        row[k]=ce[mm].mean()
                        assert abs(end[k]-row[k])<1e-6
                        row['diff_'+k]=row[k]-orig[mm].mean()
                    for k in ('common','tail'):
                        qa=[k+'_eval_o'+str(j)for j in [0,1]]
                        row['qa_'+k]=np.mean([end['qa'][n]['first']-old['start']['qa'][n]['first']for n in qa])
                    raw.append(row)
    x=pd.DataFrame(raw)
    assert x.shape[0]==240 and x.groupby(['r','method','definition']).size().eq(4).all()
    save(x,'arms')
    save(pd.DataFrame(controls),'control')
    y=x.query("definition!='RND'").groupby(['r','method','stream'],as_index=False).mean(numeric_only=True)
    mean=y.groupby(['r','method'],as_index=False).mean().drop(columns='stream')
    save(mean,'mean')
    deltas=[]
    for k in ['F','E','S','T','RND','FEST']:
        t=y if k=='FEST'else x[x.definition==k]
        for r,g in t.groupby('r'):
            base=g[g.method=='a0'].set_index('stream')
            for h in ['learn','equal']:
                for col in ['all','rare','qa_common','qa_tail','mean_step','energy']:
                    d=(g[g.method==h].set_index('stream')[col]-base[col]).sort_index()
                    deltas.append(dict(definition=k,r=r,method=h,metric=col,**boot(d.values)))
    v=pd.DataFrame(deltas)
    save(v,'paired')
    print('N4 + N1',len(x),'grad_err',x.grad_err.max(),'update_err',x.update_err.max())
    print(mean[['r','method','mean_step','energy','alpha','all','diff_all','qa_common','qa_tail']].round(7).to_string(index=False))
    print(v.query("definition=='FEST' and metric=='all'")[['r','method','avg','lo','hi','wins']].round(7).to_string(index=False))
if __name__=='__main__':scan(ROOT/sys.argv[1])
