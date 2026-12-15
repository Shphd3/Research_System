"""Reproduce fine-grid selection and paired block controls from the final token losses."""
from pathlib import Path
import numpy as np,pandas as pd
import os,sys
from read_real import ROOT,read
from read_s2 import boot
OUT=ROOT/'native_results'
def save(df,f):df.to_csv(OUT/(f+'.csv'),index=False,encoding='utf-8-sig')
def summarize(folder,dev):
    assert (folder/'DONE').is_file()
    n=64 if dev else 256
    ds=64 if dev else 512
    prefix='dev' if dev else 'test'
    used,valid=set(),set()
    counts=[];rows=[];micro=[];start=[]
    for rank in range(4):
        p=folder/f'stream{rank}'
        meta=read(p/'manifest.json')
        assert not set(meta['train'])&used and not set(meta['validation'])&valid
        assert len(meta['train'])==n*8 and len(meta['validation'])==ds
        used.update(meta['train']);valid.update(meta['validation'])
        origin=np.load(p/'start.npy')
        flags=np.load(p/'mask.npz')
        assert origin.shape==(ds,64)
        assert np.all(sum(flags[t].astype(int)for t in ['unseen','rare','mid','high'])==1)
        for tag in flags:
            take=flags[tag]
            start.append(dict(rank=rank,panel=tag,n=int(take.sum()),mean=origin[take].mean(),total=origin[take].sum()))
        for arm,lr in meta['plans']:
            sub=p/f'{arm}_{lr:g}'
            r=read(sub/'result.json')
            assert r['arm']==arm and r['lr']==lr and r['tokens']==512*n and r['steps']==n
            assert len(r['trace'])==n and len(list((sub/'tensorboard').glob('events*'))) and (sub/'final.pt').stat().st_size>1000
            arr=np.load(sub/'eval.npy')
            tr=r['trace']
            assert np.isfinite(arr).all()and np.isfinite([z['loss']for z in tr]).all()
            assert arr.shape==origin.shape
            row=dict(rank=rank,arm=arm,lr=lr,steps=n,tokens=512*n,discovery_s=meta['discovery_s'],
                norm=np.mean([z['step_norm']for z in tr]),train_ce=np.mean([z['loss']for z in tr]),
                **{k:r[k]for k in ['train_s','seconds','params','params_all','scale','block','peak']},**r['first'])
            if 'load'in tr[0]:
                v=np.mean([z['load']for z in tr],0)
                assert np.allclose(v.sum(),1.)
                row.update(low=v.min(),high_load=v.max(),expert_step=np.mean([z['expert_step']for z in tr]),
                        gate_first=tr[0].get('gate_grad'),gate_last=tr[-1].get('gate_grad'))
            if not dev:
                row['sparse_diff']=r['sparse_err']
                for tag in ['common_eval','tail_eval']:
                    row[tag+'_init']=np.mean([meta['start'][tag+'_'+j]for j in '01'])
                    row[tag]=np.mean([r['final'][tag+'_'+j]for j in '01'])
                    row['d_'+tag]=row[tag]-row[tag+'_init']
                row['d128']=r['hist'][0]['measurements']['all']-meta['start']['all']
                for mode in ['off','shuffle','uniform']:
                    if mode in r:row['cost_'+mode]=r[mode]['all']-r['final']['all']
            for tag in flags:
                mask=flags[tag]
                assert abs(arr[mask].mean()-r['final'][tag])<1.e-6
                v=(arr[mask]-origin[mask])
                row[tag]=r['final'][tag]
                row['d_'+tag]=v.mean()
                micro.append(dict(rank=rank,arm=arm,lr=lr,panel=tag,n=int(mask.sum()),total=v.sum(),delta=v.mean()))
            rows.append(row)
    assert not used&valid and len(rows)==(420 if dev else 84)
    df=pd.DataFrame(rows)
    save(df,prefix+'_arms');save(pd.DataFrame(start),prefix+'_start');save(pd.DataFrame(micro),prefix+'_tokens')
    summary=df.groupby(['arm','lr','block'],as_index=False).mean(numeric_only=True).drop(columns=['rank'])
    tok=pd.DataFrame(micro)
    for t in flags:
        sel=tok[tok.panel==t].groupby(['arm','lr'],as_index=False).sum(numeric_only=True)
        sel['micro_'+t]=sel.total/sel.n
        summary=summary.merge(sel[['arm','lr','micro_'+t]],on=['arm','lr'])
    save(summary,prefix+'_mean')
    print(folder.name,len(df),'updates',df.steps.sum(),'train_tokens',df.tokens.sum(),'unique_docs',len(used),len(valid))
    if dev:
        selected=summary.sort_values(['all','lr']).drop_duplicates('arm')
        save(selected,'pick')
        r=selected.set_index('arm').lr.to_dict()
        print('selected',r)
        return used,valid,r
    pairs=[]
    for a in ['valueMul','valueRank','mulCal','wordCal','addCal','prefixCal','read','centerCal','prefixC','prefixA','value','valueDense','prefix','readA','readCal','prefixS','plainCal','randomCal','random']:
        L=df[df.arm==a].set_index('rank')
        for b in ['valueRank','prefixCal','read','dense','random','value','prefixS','prefix','prefixC','plainCal','readA','valueDense','randomCal']:
            if a==b:continue
            R=df[df.arm==b].set_index('rank')
            for measure in ['d_all','d_rare','d_high','d_repeat','d_tail_eval','d_common_eval','d128','norm']:
                z=(L[measure]-R[measure])
                pairs.append(dict(left=a,right=b,metric=measure,**boot(z),**{'rank'+str(j):z[j]for j in range(4)}))
    save(pd.DataFrame(pairs),'paired')
    print(summary.sort_values('all')[['arm','lr','all','d_all','micro_rare','d_common_eval','d_tail_eval','cost_shuffle','cost_off']].round(6).to_string(index=False))
    print('errors',df.sparse_diff.max())
    return used,valid,summary.set_index('arm').lr.to_dict()
def main():
    OUT.mkdir(exist_ok=True)
    dev=ROOT/('largedev-'+os.environ.get('LDEV_VERSION','r6'))
    test=ROOT/os.environ.get('N3_CONFIRM','repair-r8')
    a,b,pick=summarize(dev,True)
    if not (test/'DONE').exists():return
    c,d,actual=summarize(test,False)
    assert pick==actual
    assert len(set.union(a,b,c,d))==sum(map(len,[a,b,c,d]))
    overlap=[]
    for old in ['ntp-r3','ntpdev-r3']:
        for r in range(4):
            v=read(ROOT/old/f'stream{r}/manifest.json')
            overlap.extend(v['train']+v['validation'])
    assert not set.union(a,b,c,d)&set(overlap)
    assert not d&set(np.load(ROOT/'inputs/pc2_probe.npz')['doc'][::4].reshape(-1))
    print('N1 and N3 dev and final documents disjoint. N3 eval excludes P2 intervention docs.')
if __name__=='__main__':main()
