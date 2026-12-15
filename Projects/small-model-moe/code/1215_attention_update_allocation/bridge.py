"""Combine like-for-like controls; ticket coverage, units, activation and trajectory separated by track."""
import sys,re,json,itertools
from pathlib import Path
import numpy as np
import pandas as pd
from read_real import read,ROOT,OUT,ci
from read_s2 import boot
NEW=ROOT/'reviews'
NEW.mkdir(exist_ok=True)
D=['F','E','S','T']
P=D+['RND']
def save(df,name):df.to_csv(NEW/(name+'.csv'),index=False,encoding='utf-8-sig')
def readr(name):return pd.read_csv(OUT/(name+'.csv'))
def quad(v):
    arr=np.asarray(v)
    assert arr.shape==(4,)
    b=np.array(list(itertools.product(range(4),repeat=4)))
    return np.quantile(arr[b].mean(1),[.025,.975])
def matrix():
    q=readr('qa')
    raw=readr('qa_replicates')
    lib=readr('library')
    sham=readr('sham')
    sy=pd.read_csv(ROOT/'synthetic_results/syn-r2_mean.csv')
    nt=pd.read_csv(ROOT/'ntp_results/test_mean.csv')
    rows=[]
    for common,block,arm in itertools.product(P,'qkvo',['a0','a1','equal','shrink','mid','learn']):
        k=q[(q.definition==common)&(q.block==block)&(q.rule==arm)].set_index('panel')
        t=k.loc['reverse']
        n=raw[(raw.definition==common)&(raw.block==block)&(raw.panel=='reverse') &raw.rule.isin(['a0',arm])]
        diff=n.pivot(index='rep',columns='rule',values='final')
        x=(diff[arm]-diff.a0).to_numpy()
        a=lib[(lib.block==block)&(lib.definition==common)].iloc[0]
        f=sham[(sham.arm==arm)&(sham.block==block)&(sham.later_steps==4)]
        net=f.net.iloc[0] if common=='F' and len(f) else None
        row=dict(common=common,block=block.upper(),rule=arm,other_text_gain_micro=a.transfer*1.e6,
                 q_count=32,q_start=t.base,q_after_write=t.post,q_end=t.final,q_write_gain=t.write_gain,
                 q_later_gain=t.later_gain,q_total_gain=t.total_gain,q_net_gain=net,q_end_minus_a0=x.mean(),
                 q_lo=quad(x)[0],q_hi=quad(x)[1],q_better=int((x<0).sum()),q_fresh_low_gain=k.loc['new','total_gain'],
                 q_fresh_high_gain=k.loc['high','total_gain'],q_flip_gain=k.loc['swap','total_gain'],
                 q_written_train_gain=k.loc['write','total_gain'],q_att_start=t.att0,q_att_step=t.att1,q_att_end=t.att5,
                 q_x_fraction=t.xenergy,q_h_fraction=t.Henergy,q_alpha=t.alpha_end if arm=='learn'else None,
                 q_norm=t.initial_norm,q_effective_norm=t.q_norm,q_change_rms=t.write_rms,q_load_min=t.load_min,q_load_max=t.load_max)
        sub=sy[(sy.block==block)&(sy.form=='split')&(sy.definition==common)&(sy['mode']==arm)]
        row['synthetic']='measured' if len(sub) else 'NOT_RUN'
        if len(sub):
            assert len(sub)==1
            y=sub.iloc[0]
            row.update(s_tail_mix=y.mix_tail,s_tail_end=y.end_tail,s_acc_end=y.end_macro_acc,s_old_end=y.end_old,
                   s_full_end=y.end_general,s_heldout_end=y.end_unseen,s_worlds=y.worlds,s_confirmed=y.successes,
                   s_budget=y.tokens,s_2checks=y.confirmed,s_trains=y.train_s,s_actual_step=y.actual_avg_norm,
                   s_maxload=y.end_max_load,s_minload=y.end_min_load)
        nn=nt[(nt.form=='split') & (nt.definition==common)&(nt.rule==arm)]
        row['natural']='measured' if block=='o' else 'NOT_RUN'
        if block=='o':
            assert len(nn)==1
            z=nn.iloc[0]
            row.update(n_ll=z['all'],n_delta=z.d_all,n_rare_delta=z.weighted_rare,n_high_delta=z.weighted_high,
                  n_written_share=z.x_fraction,n_old_delta=z.dqa_common,n_qa_low_delta=z.dqa_tail,n_norm=z.norm,
                  n_alpha=z.a_end if arm=='learn'else None,n_train_tokens=z.tokens,n_train_s=z.train_s,
                  n_load_min=z.minload,n_load_max=z.maxload)
        rows.append(row)
    table=pd.DataFrame(rows)
    assert len(table)==120 and table.synthetic.eq('measured').sum()==68 and table.natural.eq('measured').sum()==30
    save(table,'matrix')
    print(len(table),'real answer rows,',sum(table.synthetic=='measured'),'S1',sum(table.natural=='measured'),'N1')
    stats=[]
    for block in 'qkvo':
        for definition in ['all']+P:
            defs=D if definition=='all'else [definition]
            subset=raw[raw.definition.isin(defs)&raw.block.eq(block)&raw.panel.eq('reverse')]
            g=subset.groupby(['rep','rule']).mean(numeric_only=True).reset_index()
            baseline=g[g.rule=='a0'].set_index('rep')
            for act in ['a0','a1','equal','learn','shrink','mid']:
                h=g[g.rule==act].set_index('rep')
                dif=h.final-baseline.final
                low,high=quad(dif.values)
                stats.append(dict(block=block,definition=definition,arm=act,delta=dif.mean(),lo=low,hi=high,
                             better=int((dif<0).sum()),rms=h.write_rms.mean(),load_min=h.load_min.mean(),load_max=h.load_max.mean(),
                             initial_norm=h.initial_norm.mean(),effective_norm=h.q_norm.mean(),fraction=h.xenergy.mean(),gain=h.total_gain.mean(),
                             end_acc=h.top5.mean(),change_att=(h.att5-h.att0).mean(),a_end=h.alpha_end.mean()if act=='learn'else None))
    save(pd.DataFrame(stats),'qa_summary')
def profiles():
    pieces=[];top=[]
    for b in 'qkvo':
        d=np.load(ROOT/'rep-r2'/f'profiles_{b}.npz')
        n=1024
        cols=['F','E','S','T','signed','center','condhigh','condlow','cover','agree','F80','F95','RND','trimF','trimE']
        assert all(d[t].shape==(n,)for t in cols)
        ranks={t:np.argsort(-d[t],kind='stable').argsort()+1 for t in ['F','E','S','T','RND']}
        assert np.allclose(d['F']*d['condhigh']+(1-d['F'])*d['condlow'],d['E'],rtol=1.e-4)
        for i in range(n):
            obj=dict(block=b,index0=i,threshold=d['threshold'][1],**{k:float(d[k][i])for k in cols},
                     **{k+'_rank':int(a[i]) for k,a in ranks.items()})
            pieces.append(obj)
            if (ranks['F'][i]<=8)^(ranks['E'][i]<=8):
                top.append({**obj,'in_top8':'F'if ranks['F'][i]<=8 else'E'})
    save(pd.DataFrame(top),'fe_disagreements')
    save(pd.DataFrame(pieces),'directions')
def questions():
    d=readr('qa_examples')
    e=d[d.fact.isin([785571,1474580])&d.panel.isin(['write','reverse','swap'])].copy()
    for tag in ('base','post','final'):e['p_'+tag]=np.exp(-e['nll_'+tag])
    save(e,'stories')
    for b in ['v','o']:
        x=d[d.block.eq(b)&d['panel'].eq('reverse')&d.rule.eq('dense')]
        assert ((x.p_evidence_final-x.p_evidence_base).abs()<1e-6).all()
    # Paired holdout audit of answer exchange integrity. Report only aggregated scores outside working drive.
    rows=[]
    for b,r in itertools.product('qkvo',range(4)):
        for is_skip in (False,True):
            rec=read(ROOT/'checkreal-r3'/f'sham_{b}_{r}_{int(is_skip)}.json')
            xx=d[(d.block==b)&d.panel.eq('reverse')&d.rep.eq(r)&d.rule.eq('dense')]
            for j,(_,q) in enumerate(xx.iterrows()):
                assert abs(rec['dense']['vals'][0]['nll'][j]-q.nll_base)<.0001
                for t,v in enumerate(rec['dense']['vals']):
                    rows.append(dict(block=b,rep=r,fact=int(q.fact),skip=int(is_skip),step=t,nll=v['nll'][j],p=np.exp(-v['nll'][j])))
    save(pd.DataFrame(rows),'sham_items')
def alpha():
    values=[]
    for r in range(4):
        p=ROOT/'ntp-r3'/f'stream{r}'
        for x in p.glob('split_*_learn_*'):
            k=read(x/'result.json')
            for j,v in enumerate(k['trace']):
                values.append(dict(rank=r,definition=k['arm'][1],step=j+1,tokens=(j+1)*512,**v))
    v=pd.DataFrame(values)
    assert len(v)==4*128*5
    save(v,'alpha')
    print(v[v.step==128].groupby('definition').alpha.mean())
if __name__=='__main__':
    matrix();profiles();questions();alpha()
