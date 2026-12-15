"""Recalculate N5-6 from stored arrays. Positive deltas are increases of CE."""
import os
import numpy as np
import pandas as pd
from read_real import ROOT,read
from read_s2 import boot
OUT=ROOT/'serve_results'
def save(x,f):
    OUT.mkdir(exist_ok=True)
    x=pd.DataFrame(x)
    x.to_csv(OUT/(f+'.csv'),index=False,encoding='utf-8-sig')
    return x
def main():
    folder=ROOT/os.environ.get('N5_DIR','serve-r8')
    assert (folder/'DONE').exists()
    streams=[];speed=[];swap=[];den=[];gain=[];data=[];errs=[]
    used=set();src=set();cal=set()
    for r in range(4):
        for d in ('largedev-r6','repair-r8','ntp-r3','ntpdev-r3'):
            m=read(ROOT/d/f'stream{r}/manifest.json')
            src.update(m['validation']);src.update(m['train'])
    for r in range(4):
        p=folder/f'stream{r}'
        meta=read(p/'data.json')
        sample=set(meta['test']);tune=set(meta['gain'])
        assert len(sample)==256 and not sample & (used|src)
        assert len(tune)==64 and not tune & (cal|src)
        used.update(sample);cal.update(tune)
        z=np.load(p/'initial.npy')
        m=np.load(p/'mask.npz')
        assert z.shape==(256,64) and np.isfinite(z).all()
        assert np.all(sum(m[t].astype(int) for t in ['unseen','rare','mid','high'])==1)
        for k in m:
            den.append(dict(stream=r,panel=k,n=m[k].sum(),initial=z[m[k]].sum()))
        for block in 'vo':
            s=read(p/f'{block}_stats.json')
            a=np.load(p/f'{block}_raw.npz')
            assert len(s['rows'])==24
            for key,c in s['choices'].items():
                for g,ce in zip(c['grid'],c['ce']):
                    gain.append(dict(stream=r,block=block,method=key,scale=g,calibration=ce,chosen=c['gain']==g))
                assert c['ce'][c['grid'].index(c['gain'])] <= min(c['ce'])+1.e-6
            for row in s['rows']:
                mode=row['mode']
                item=dict(stream=r,block=block,mode=mode,**{k:row[k]for k in ['call','expert_count','max_change']})
                x=a[mode]
                assert x.shape==z.shape and np.isfinite(x).all()
                for k in m:
                    idx=m[k]
                    assert abs(x[idx].mean()-row[k]) < 1e-6
                    item[k]=x[idx].mean()
                    item['d_'+k]=(x-z)[idx].mean()
                    for ref in ('full','top1','dense','merge'):
                        item[ref+'_'+k]=(x-a[ref])[idx].mean()
                    data.append(dict(stream=r,block=block,mode=mode,panel=k,n=idx.sum(),
                          nll=x[idx].sum(),delta=(x-z)[idx].sum(),over_full=(x-a['full'])[idx].sum(),over_dense=(x-a['dense'])[idx].sum()))
                for key in ('common_eval','tail_eval'):
                    for j in '01':
                        name=key+'_'+j
                        assert a[mode+'_'+name].size==8 and abs(a[mode+'_'+name].mean()-row[name])<1e-5
                    item[key]=np.mean([row[key+'_'+j]for j in '01'])
                    item['full_'+key]=item[key]-np.mean([a['full_'+key+'_'+j].astype(float) for j in '01'])
                if mode+'_active' in a:assert abs(row['call']-a[mode+'_active'].mean())<1e-6
                streams.append(item)
                if 'verification'in row:
                    tm=dict(stream=r,block=block,mode=mode,**row['verification'])
                    for k in ['prefill','decode']:
                        assert len(row[k])==5
                        tm[k+'_us']=np.median(row[k])*1e6
                        tm.update({k+'_us_'+str(i):v*1e6 for i,v in enumerate(row[k])})
                    speed.append(tm)
            w=read(p/f'{block}_swap.json')
            if w['count']:
                assert len(w['rows'])==w['count']*2 and len(set(row['document']for row in w['rows']))==2*w['count']
                errs.append(dict(stream=r,block=block,**{k:w[k] for k in ['count','baseline_max','prefix_max','train_count']}))
                for row in w['rows']:
                    assert row['word']==279 and 2<=row['position']<=55 and row['document'] in sample
                    swap.append(dict(stream=r,block=block,**row))
    assert not used & cal
    raw=save(streams,'runs');assert len(raw)==192
    save(den,'panels');save(errs,'swap_checks')
    tbl=save(data,'sums')
    mid=raw.groupby(['block','mode'],as_index=False).mean(numeric_only=True).drop(columns=['stream'])
    red=tbl.groupby(['block','mode','panel'],as_index=False).sum(numeric_only=True)
    for k in m:
        sl=red[red.panel==k].copy()
        cols=['nll','delta','over_full','over_dense']
        for col in cols:sl['micro_'+k+'_'+col]=sl[col]/sl.n
        mid=mid.merge(sl[['block','mode']+['micro_'+k+'_'+c for c in cols]],on=['block','mode'])
    save(mid,'means')
    save(gain,'scale_grid')
    tm=save(speed,'cache')
    save(tm.groupby(['block','mode'],as_index=False).agg({'targets':'sum','maxlogit':'max','top_flip':'sum','mask_flip':'sum','prefill_us':'median','decode_us':'median'}),'cache_summary')
    cases=[]
    for block,u in raw.groupby('block'):
        for left in ['full','top1','merge','mergecal','cal2','fit50','fit25','gap50','densecal','cal1']:
            for right in ['dense','full','top1','merge','mean','norm50','rand50','conf50','rand25','densecal','cal1','cal2']:
                if left==right: continue
                for metric in ['all','rare','high','common_eval','tail_eval']:
                    v=u.pivot(index='stream',columns='mode',values=metric)
                    d=v[left]-v[right]
                    cases.append(dict(block=block,left=left,right=right,metric=metric,**boot(d),**{'stream'+str(i):d[i] for i in range(4)}))
    save(cases,'paired')
    x=save(swap,'swaps')
    pairs=x.groupby(['block','stream','pair'],as_index=False).mean(numeric_only=True)
    assert pairs.groupby('block').size().nunique()==1
    by=[]
    for b,q in pairs.groupby('block'):
        for field in ['gate_l1','same_top','same_label']+[v+'_'+k for v in ['swap','word','global','skip']for k in ['next','later','total']]:
            summary=boot(q[field])
            by.append(dict(block=b,metric=field,**summary))
    detail=save(by,'swap_summary')
    print('N5',raw.shape,len(used),len(cal),len(tm),'cache observations')
    print(mid[mid['mode'].isin(['full','dense','top1','merge','fit50','cal2','cal1','densecal','mergecal'])][['block','mode','all','d_all','micro_rare_delta','full_all','full_tail_eval','full_common_eval','expert_count']].round(6).to_string(index=False))
    print(detail[detail.metric.isin(['swap_next','swap_later','swap_total','same_top','skip_next'])].round(7).to_string(index=False))
if __name__=='__main__':main()
