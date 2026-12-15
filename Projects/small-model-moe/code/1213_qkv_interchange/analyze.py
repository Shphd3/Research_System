"""E02. No selecting shots by model performance. Resample story families."""
from pathlib import Path
import argparse,json,csv
import numpy as np
from stories import save,sha,STYLES
from tokenizers import Tokenizer

def read(root,style):
    meta=json.loads((root/(style+'.json')).read_text())
    rec=json.loads((root/'receipt.json').read_text())
    assert rec['complete']
    blocks=[]
    for file in sorted(root.glob(style+'_*.npz')):
        assert rec['files'][file.name]==sha(file)
        with np.load(file) as x:
            blocks.append(dict(x))
    data={k:np.concatenate([b[k] for b in blocks]) for k in blocks[0]}
    n=rec['samples']
    assert np.array_equal(data['family'],np.arange(n) if n>1 else [-1])
    assert data['scores'].shape==(n*(2 if style=='use' else 4),len(meta['columns']),4)
    assert all(np.isfinite(a).all() for a in data.values())
    assert len(meta['columns'])==len(set(meta['columns']))
    return data,meta

def write(path,rows):
    with path.open('w') as fp:
        w=csv.DictWriter(fp,list(rows[0]))
        w.writeheader()
        w.writerows(rows)

def main(root,out):
    out.mkdir(exist_ok=False)
    n=128
    rng=np.random.default_rng(1213202617)
    weights=np.stack([np.bincount(x,minlength=n) for x in rng.integers(0,n,(5000,n))])/n
    def calc(x,adj=1):
        vec=np.asarray(x).reshape(n,-1).mean(1)
        prob=.025/adj
        lo,hi=np.quantile(weights@vec,[prob,1-prob])
        return [float(vec.mean()),float(lo),float(hi)]
    def stat(x):
        return dict(zip(('mean','lo','hi'),calc(x)))
    def pair(x,role):
        return x.reshape(n,2,2).all(1) if role=='person' else x.reshape(n,-1,2).all(2)
    tables={name:[] for name in ('effects','contrasts','evidence','baseline','native_facts','example','strata','individual_L19')}
    summary={'panels':{},'primary':{},'secondary':{}}
    manifest=json.loads((root/'inputs/manifest.json').read_text())
    tok=Tokenizer.from_file(str(Path(manifest['model'])/'tokenizer.json'))
    word=lambda x:tok.decode([int(x)])
    for style in STYLES:
        d,m=read(root/'full',style)
        eg,_=read(root/'example',style)
        cols=m['columns']
        for role in m['roles']:
            def fetch(data):
                t=data['gold'];c=data['competitor_'+role]
                b=np.arange(len(t))
                assert np.all(t!=c)
                v=data['scores']
                base=data['base']
                cid=data['cids']
                return (base[b,t]-base[b,c]).astype(float),(v[b,:,t]-v[b,:,c]).astype(float),t,c,cid[b,t],cid[b,c]
            base,edited,t,c,tid,cid=fetch(d)
            eb,ed,et,ec,eti,eci=fetch(eg)
            idx=np.arange(len(base))
            assert np.array_equal(c.reshape(n,-1), t.reshape(n,-1)[:,np.arange(len(t)//n)^(2 if role=="person" else 1)])
            succ=pair(base>0,role)
            ok=base>0
            opens=d['base_top']==tid
            paired=pair(opens,role)
            attention=pair(d['obs_'+role][:,19,4,1]>.5,role)
            report=dict(n=len(base),margin=calc(base),correct=int(ok.sum()),npairs=succ.size,paired=int(succ.sum()),
                        paired_ci=calc(succ),open=int(opens.sum()),open_paired=int(paired.sum()),
                        head_paired=int(attention.sum()),head_ci=calc(attention))
            report['guard']=bool(report['margin'][1]>0 and report['paired_ci'][1]>.25)
            summary['panels'][role]=report
            for field,arr in [('margin',base),('strict',ok),('paired',succ),('open',opens),
                              ('open_paired',paired),('H4_paired',attention)]:
                tables['baseline'].append(dict(role=role,metric=field,count=arr.sum(),n=arr.size,**stat(arr)))
            group=((idx//2)%2 if role=='person' else idx%2)
            # Also split on physical position and template direction.
            for name,sets in [('question',group),('target_earlier',(t<c).astype(int))]:
                for pos in (0,1):
                    sel=sets==pos
                    tables['strata'].append(dict(role=role,split=name,value=pos,n=int(sel.sum()),
                       original=float(base[sel].mean()),original_open=int(opens[sel].sum()),
                       head=float((d['obs_'+role][sel,19,4,1]>.5).mean()),
                       **{o:float((base-edited[:,cols.index('19/'+role+'/'+o)])[sel].mean())
                          for o in ('P04','U04','twin','Pall','Q','Q04')}))
            if style=='direct':
                for j,key in enumerate(m['facts']):
                    if (role=='person')!=key.startswith('person'): continue
                    scores=d['fact_scores'][:,j]
                    margin=scores[idx,t]-scores[idx,c]
                    # A global name swap affects both items, including the 'other' item.
                    target=not key.endswith('other') or role=='person'
                    new_top=d['fact_top'][:,j]
                    tables['native_facts'].append(dict(role=role,source=key,n=len(t),target_swap=target,
                         new_correct=int(((margin<0) if target else (margin>0)).sum()),
                         open=int((new_top==(cid if target else tid)).sum()),
                         **stat(base-margin)))
            for l in range(28):
                head=d['obs_'+role][:,l].astype(float)
                for h,x in enumerate(head.transpose(1,0,2)):
                    w,r,rp,wu,ru,rpu,dnorm,unorm=x.T
                    tables['evidence'].append(dict(role=role,L=l,H=h,mass=w.mean(),ratio=r.mean(),rp=rp.mean(),
                         other_mass=wu.mean(),norm=dnorm.mean(),other_norm=unorm.mean(),pair_correct=pair(r>.5,role).mean()))
                prefix=f'{l}/{role}/'
                noop=edited[:,cols.index(f'{l}/noop')]
                effects={}
                for j,code in enumerate(cols):
                    if not code.startswith(prefix):continue
                    op=code[len(prefix):]
                    margin=edited[:,j]
                    D=effects[op]=base-margin
                    after=d['top'][:,j]
                    tables['effects'].append(dict(role=role,L=l,arm=op,**stat(D),
                        D_vs_noop=float((noop-margin).mean()),D_forward=D[group==0].mean(),D_reverse=D[group==1].mean(),
                        n=len(D),n_pos=int((D>0).sum()),before_correct=int(ok.sum()),
                        flip=int((ok&(margin<0)).sum()),before_open=int(opens.sum()),
                        to_other_open=int((opens&(after==cid)).sum()),open_correct=int((after==tid).sum()),
                        open_comp=int((after==cid).sum()),before_comp=int((d['base_top']==cid).sum()),
                        target_logit_change=float((d['scores'][idx,j,t]-d['base'][idx,t]).mean()),
                        competitor_logit_change=float((d['scores'][idx,j,c]-d['base'][idx,c]).mean())))
                    if l==19:
                        for z in range(len(eb)):
                            activity=eg['obs_'+role][z,l,4]
                            tables['example'].append(dict(role=role,arm=op,q=z,T=word(eti[z]),C=word(eci[z]),
                                before=eb[z],after=ed[z,j],D=eb[z]-ed[z,j],w=activity[0],r=activity[1],rp=activity[2],
                                top_before=word(eg['base_top'][z]),top_after=word(eg['top'][z,j])))
                        if op in ['P04','U04','twin','Pall','Q','Q04','name_K','name_V','color_K','color_V','color_KV']:
                            for z in range(len(base)):
                                tables['individual_L19'].append(dict(role=role,arm=op,family=z//(len(t)//n),q=z%(len(t)//n),
                                    T=word(tid[z]),C=word(cid[z]),before=base[z],after=margin[z],D=D[z],
                                    top_before=word(d['base_top'][z]),top_after=word(after[z])))
                comp={'P04-U04':effects['P04']-effects['U04'],'P04-twin':effects['P04']-effects['twin'],
                      'Pall-Uall':effects['Pall']-effects['Uall']}
                for kind in ('name','color','person'):
                    if kind+'_K' not in effects: continue
                    for op in ('K','V','KV'):
                        key=kind+'_'+op
                        comp[key+'_net']=effects[key]-effects[key+'_other']
                    kv=comp[kind+'_K_net']-comp[kind+'_V_net']
                    comp[kind+('_V-K' if kind=='color' else '_K-V')]=-kv if kind=='color' else kv
                    comp[kind+'_interaction']=comp[kind+'_KV_net']-comp[kind+'_K_net']-comp[kind+'_V_net']
                for op,val in comp.items():
                    tables['contrasts'].append(dict(role=role,L=l,contrast=op,**stat(val)))
                if l==19:
                    if role=='item':
                        summary['primary']={k:calc(v,3) for k,v in [('P04',effects['P04']),('P04-U04',comp['P04-U04']),('P04-twin',comp['P04-twin'])]}
                    summary['secondary'][role]={k:calc(v) for k,v in {**effects,**comp}.items() if not k.startswith('P0') or k=='P04'}
    for name,rows in tables.items():write(out/(name+'.csv'),rows)
    save(out/'summary.json',summary)
    print(json.dumps({k:summary[k] for k in ['panels','primary']},indent=2))

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('root',type=Path);a.add_argument('out',type=Path)
    main(**vars(a.parse_args()))
