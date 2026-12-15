"""Reduce real data with paired order, explicit counterfactual, step, split and source denominators."""
import csv,json,itertools
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
ROOT=Path('/data/250010109/MoE_Router/experiments/1215_attention_update_allocation')
BASE=ROOT/'rep-r2'
OUT=ROOT/'real_results'
OUT.mkdir(exist_ok=True)
DEFS=('F','E','S','T','RND')
MODES=('a0','a1','equal','shrink','mid','learn')
def read(p):return json.loads(p.read_text())
def write(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='')as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]))
        w.writeheader();w.writerows(rows)
def corr(x,y):return float(spearmanr(x,y)[0])
def ci(matrix):
    a=np.asarray(matrix)
    return np.quantile(a[np.random.default_rng(1215).integers(0,len(a),(2000,len(a)))].mean(1),[.025,.975]).tolist()
def profiles():
    rows,raw,pairs=[],[],[]
    for b in 'qkvo':
        z=np.load(BASE/f'profiles_{b}.npz')
        sel={k:np.argsort(-z[k],kind='stable')[:8]for k in [*DEFS,'F80','F95','center','trimF','trimE']}
        def overlap(a,k):return len(set(sel[a])&set(sel[k]))
        tr=read(BASE/f'transfer_{b}.json')
        assert z['test_loss'].shape==(3,32,64) and z['fit_loss'].shape==(3,256,64)
        for k in DEFS:
            a=sel[k]
            cross=[r for r in tr if r['definition']==k and r['source']!=r['target']]
            # Average the two source treatments per held-out doc before resampling 96 documents.
            avg_docs=np.stack([np.mean([r['gains']for r in cross if r['target']==target],0)for target in range(3)])
            assert avg_docs.shape==(3,32)
            draws=np.random.default_rng(20261215).integers(0,32,(2000,3,32))
            boot=avg_docs[np.arange(3)[None,:,None],draws].mean((1,2))
            assert all(abs(float(r['delta_norm'])-.02)<1e-5 for r in cross)
            r=dict(block=b,definition=k,overlap_F=overlap(k,'F'),overlap_E=overlap(k,'E'),
                  overlap_S=overlap(k,'S'),overlap_T=overlap(k,'T'),F80_overlap=overlap(k,'F80'),F95_overlap=overlap(k,'F95'),
                  Ecenter_overlap=overlap(k,'center'),trimF_overlap=overlap(k,'trimF'),trimE_overlap=overlap(k,'trimE'),
                  rho_FE=corr(z['F'],z['E']),rho_Fvar=corr(z['F'],z['center']),rho_FS=corr(z['F'],z['S']),
                  hit_mean=float(z['F'][a].mean()),coverage=float(z['cover'][a].mean()),
                  energy_share=float(z['E'][a].sum()/z['E'].sum()),mean_energy_part=1-float(z['center'][a].sum()/z['E'][a].sum()),
                  transfer=float(avg_docs.mean()),predicted=float(np.mean([r['predicted'] for r in cross])),
                  lo=float(np.quantile(boot,.025)),hi=float(np.quantile(boot,.975)),positive_pairs=sum(x['actual']>0 for x in cross),
                  positive_docs=float((avg_docs>0).mean()),fit=49152,heldout=6144)
            rows.append(r)
            for i in a:
                raw.append(dict(block=b,definition=k,index0=i,**{q:z[q][i] for q in ['F','E','S','T','F80','F95','signed','center','cover','condhigh','condlow','agree','trimF','trimE']},
                    **{f'source{j}_F':z['source_hits'][j,i]for j in range(3)},**{f'source{j}_E':z['source_energy'][j,i]for j in range(3)}))
            for x in cross:
                pairs.append({'block':b,**{a:v for a,v in x.items()if a!='gains'}})
            print('R',b,k,'top overlap',r['overlap_F'],r['overlap_S'],'dc',round(r['mean_energy_part'],3),
                  'gain',*[round(r[key]*1e6,2)for key in ['predicted','transfer','lo','hi']],r['positive_pairs'])
    write(OUT/'library.csv',rows);write(OUT/'directions.csv',raw);write(OUT/'source_pairs.csv',pairs)
def qa():
    raw,means,examples=[],[],[]
    for block in 'qkvo':
        for rep in range(4):
            meta=read(BASE/f'qa_{block}_{rep}_base.json')
            for d in ['Dense',*DEFS]:
                for mode,z in read(BASE/f'qa_{block}_{rep}_{d}.json').items():
                    assert len(z['steps'])==5
                    steps=z['steps']
                    step=steps[0]
                    norms=np.array([s['norm'] for s in steps])
                    if mode in ['a0','equal']:
                        assert np.allclose(norms,[s['norm0'] for s in steps],rtol=2e-5,atol=1e-8)
                    if mode in ['a1','shrink']:
                        assert np.allclose(norms,[s['norm1'] for s in steps],rtol=2e-5,atol=1e-8)
                    for k in ['write','reverse','new','high','swap']:
                        base=meta['base'][k]
                        mid,final=z['after'][k],z['finish'][k]
                        if block in 'vo':assert base['margin']==mid['margin']==final['margin']
                        a0=np.array(base['nll'])
                        am=np.array(mid['nll'])
                        af=np.array(final['nll'])
                        assert len(af)==8 and np.isfinite(af).all()
                        rec=dict(block=block,rep=rep,definition=d,rule=mode,panel=k,n=8,
                            base=a0.mean(),post=am.mean(),final=af.mean(),write_gain=(a0-am).mean(),
                            later_gain=(am-af).mean(),total_gain=(a0-af).mean(),
                            acc0=np.mean(np.array(base['gap'])>0),acc1=np.mean(np.array(mid['gap'])>0),acc5=np.mean(np.array(final['gap'])>0),
                            top0=np.mean(base['top1']),top5=np.mean(final['top1']),
                            att0=np.mean(base['p_evidence']),att1=np.mean(mid['p_evidence']),att5=np.mean(final['p_evidence']),
                            margin0=np.mean(base['margin']),margin1=np.mean(mid['margin']),margin5=np.mean(final['margin']),
                            initial_norm=step['norm'],total_norm=norms.sum(),final_norm=steps[-1]['parameter_norm'],
                            xenergy=step.get('xenergy',0.),Henergy=step.get('Henergy',0.),
                            alpha_end=steps[-1]['alpha_used'] if mode=='learn' else 0.,
                            q_self=step.get('q_self',0.),q_cross=step.get('q_cross',0.),q_norm=step.get('query_norm',0.),
                            write_rms=step.get('write_rms',0.),load_max=max(step.get('load',[0.])),load_min=min(step.get('load',[0.])))
                        raw.append(rec)
                        if (d=='F' and mode in ('a0','equal')) or (d=='Dense'):
                            for j,fact in enumerate(meta['facts'][k]):
                                examples.append(dict(block=block,rep=rep,definition=d,rule=mode,panel=k,
                                  fact=fact['fact'],group=fact['group'],order=fact['order'],query=fact['query'],repeated=fact['repeated'],
                                  **{f'{key}_{a}':t[key][j]for a,t in [('base',base),('post',mid),('final',final)]for key in ('nll','margin','gap','p_evidence','p_other')}))
        for d in ['Dense',*DEFS]:
            for mode in (['dense'] if d=='Dense'else MODES):
                for panel in ('write','reverse','new','high','swap'):
                    matches=[x for x in raw if x['block']==block and x['definition']==d and x['rule']==mode and x['panel']==panel]
                    assert len(matches)==4
                    summary={key:float(np.mean([u[key] for u in matches])) for key in list(matches[0])[6:]}
                    means.append(dict(block=block,definition=d,rule=mode,panel=panel,N=32,**summary))
    write(OUT/'qa_replicates.csv',raw);write(OUT/'qa.csv',means);write(OUT/'qa_examples.csv',examples)
    for b in 'qkvo':
        for k in ('reverse','new','high'):
            vals=[]
            for mode in ('dense',*MODES):
                sel=[x for x in means if x['block']==b and x['rule']==mode and x['panel']==k and x['definition']!='RND']
                vals.append(np.mean([x['total_gain']for x in sel]))
            print(b,k,'gain dense,a0,a1,equal,shrink,mid,learn',np.round(vals,6))
    for b in 'qkvo':
        print('X',b,[round(x['xenergy']*100,2)for x in means if x['block']==b and x['panel']=='reverse' and x['rule']=='a0'])
if __name__=='__main__':
    assert (BASE/'DONE').exists()
    profiles()
    qa()
