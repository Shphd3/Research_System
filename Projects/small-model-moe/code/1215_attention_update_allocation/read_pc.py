"""Position-level attribution with packing-cluster bootstrap, tabular examples and held-out checks."""
import numpy as np, json, csv, re, sys
from pathlib import Path
from tokenizers import Tokenizer
ROOT=Path('/data/250010109/MoE_Router/experiments/1215_attention_update_allocation')
TOK=Tokenizer.from_file(str(ROOT.parent/'1127_hier_teacher_50b/runtime/model/tokenizer.json'))
def decode(x):return TOK.decode(list(map(int,np.atleast_1d(x))),skip_special_tokens=False)
def dump(p,r):p.write_text(json.dumps(r,ensure_ascii=False,allow_nan=False,indent=2)+'\n')
def write_csv(p,rows):
    with p.open('w',encoding='utf-8-sig',newline='') as file:
        w=csv.DictWriter(file,fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
def load(path):
    inputs={}
    effects=[]
    for r in range(4):
        for g,sp in enumerate(['fresh','replicate']):
            tr=np.load(path/f'{sp}{r}.npz')
            for i,index in enumerate(tr['idx']):
                pass
            ids,z,doc=tr['ids'],tr['z'],tr['doc']
            for i,index in enumerate(tr['idx']):inputs[(g,int(index))]=(ids[i],z[i],doc[i])
        eff=np.load(path/f'effects{r}.npz')
        effects.extend(zip(map(int,eff['split']),map(int,eff['idx']),eff['data']))
    keys=sorted(inputs)
    ids,z,doc=map(np.stack,zip(*(inputs[k] for k in keys)))
    assert len(np.unique(doc))==doc.size
    effects.sort(key=lambda r:r[:2])
    chosen=np.array([keys.index((g,i)) for g,i,_ in effects])
    assert np.array_equal(chosen,np.arange(0,len(keys),16)) or len(keys)!=5120
    values=np.stack([q for _,_,q in effects]).astype(float)
    return ids,z,doc,chosen,values
def boot(d,sel):
    # Resample entire packed records; actual n per record varies.
    k=sel.sum(1)
    s=(d*sel).sum(1)
    if k.sum()==0:return [None,None,None]
    rng=np.random.default_rng(4213)
    idx=rng.integers(0,len(k),size=(2000,len(k)))
    numer,denom=s[idx].sum(1),k[idx].sum(1)
    active=denom>0
    dist=numer[active]/denom[active]
    return [float(s.sum()/k.sum()),*np.quantile(dist,[.025,.975]).tolist()]
def review(src='pc-r1'):
    p=ROOT/src
    out=ROOT/('analysis_'+src)
    out.mkdir(exist_ok=True)
    ids,z,docs,chosen,values=load(p)
    counts=np.load(ROOT/'inputs/pca_bases.npz')['fit_counts']
    freq=np.pad(counts,(0,248320-len(counts)))[ids]
    types=np.unique(ids)
    words={k:decode(k) for k in types}
    whit=np.zeros(248320,bool)
    nl=whit.copy()
    part=whit.copy()
    for k,w in words.items():
        whit[k]=w.isspace()
        nl[k]='\n' in w
        part[k]=bool(re.match(r"^[A-Za-z]",w))
    space=whit[ids]
    line=nl[ids]
    trim=np.broadcast_to((np.arange(64)>=4)&(np.arange(64)<60),ids.shape)
    low=(freq>0)&(freq<5)
    high=freq>=1000
    masks={'all':freq>=0,'freq1_4':low,'freq1000':high,'newline':line,'whitespace':space,'other':~space,
           'high_no_ws':high&~space,'low_no_ws':low&~space,'high_no_newline':high&~line,'center_high':high&trim,
           'center_hi_no_ws':high&trim&~space,'center_lo_no_ws':low&trim&~space,'center':trim,
           'center_nows':~space&trim,'other_low':low&~space,'other_high':high&~space}
    stats=[];top=[]
    for j in range(2):
        hits=np.abs(z[...,j])>=2
        total=(z[...,j].astype(float)**2).sum()
        for name,m in masks.items():
            n=int(m.sum())
            count=int((hits&m).sum())
            stats.append(dict(pc=j+1,group=name,n=n,hits=count,rate=count/n if n else None,
                 hit_fraction=count/float(hits.sum()),energy_fraction=float(np.square(z[...,j][m].astype(float)).sum()/total),
                 n_docs=int(np.any(hits&m,axis=-1).sum())))
        sy=np.bincount(ids[hits],minlength=248320)
        alln=np.bincount(ids.ravel(),minlength=248320)
        for k in (-sy).argsort()[:40]:
            top.append(dict(pc=j+1,token_id=int(k),token=repr(words[k]),hits=int(sy[k]),n=int(alln[k]),
                           hit_rate=float(sy[k]/alln[k]),fraction_of_hits=float(sy[k]/sy.sum())))
    write_csv(out/'activation.csv',stats)
    write_csv(out/'tokens.csv',top)
    def pick(x):return x[chosen,:,:63].reshape(len(chosen),-1)
    effects=[]
    examples=[]
    subids=pick(ids)
    trial_masks={'all':masks['all'],'ws':space,'nonws':~space,'newline':line,'high':high,'low':low,
                 'hi_no_ws':high&~space,'low_no_ws':low&~space,'center_nonws':~space&trim}
    y=values[:,:,:,0]
    for j in range(2):
        h=np.abs(z[...,j])>=2
        origin=y[:,:,0]
        drop=y[:,:,1+j*3]-origin
        rand=y[:,:,2+j*3:4+j*3].mean(2)-origin
        net=drop-rand
        groups={**trial_masks,**{'strong_'+k:v&h for k,v in trial_masks.items()}}
        for k in [int(x['token_id']) for x in top if x['pc']==j+1][:5]:
            groups['type_'+repr(words[k])]=ids==k
        for k,m in groups.items():
            sel=pick(m)
            if not sel.sum():continue
            a=boot(drop,sel)
            b=boot(net,sel)
            effects.append(dict(pc=j+1,group=k,n=int(sel.sum()),packs=int(sel.any(1).sum()),base=float(origin[sel].mean()),
                   delta=a[0],lo=a[1],hi=a[2],random_mean=float(rand[sel].mean()),excess=b[0],ex_lo=b[1],ex_hi=b[2],
                   frac_positive=float(np.mean(drop[sel]>0)),
                   changed_top1=float(np.mean(values[:,:,0,1][sel]!=values[:,:,1+j*3,1][sel]))))
        for key,sel in [('all',pick(h)),('freq1000',pick(h&high)),('nonws',pick(h&~space)),('ws',pick(h&space))]:
            # Only illustrative, heterogeneous contexts. Sampling rule and exact group mean are available.
            valid=np.argwhere(sel)
            if not len(valid):continue
            vals=net[sel]
            order=np.argsort(vals)
            candidates=np.unique(np.clip(np.rint(np.linspace(0,len(order)-1,101)),0,len(order)-1).astype(int))
            for bidx in candidates:
                ii,k=valid[order[bidx]]
                pack=chosen[ii]
                docno,pos=divmod(int(k),63)
                doc=ids[pack,docno]
                prev=decode(doc[max(0,pos-16):pos])
                row=values[ii,k]
                old,new=row[0],row[1+j*3]
                examples.append(dict(pc=j+1,group=key,net_percentile=bidx/max(len(order)-1,1),doc=int(docs[pack,docno]),
                       pack=int(pack),pos=pos,prefix=prev,current=decode(doc[pos]),next=decode(doc[pos+1]),z=float(z[pack,docno,pos,j]),
                       fit_count=int(freq[pack,docno,pos]),base_p=np.exp(-old[0]),drop_p=np.exp(-new[0]),
                       base_guess=decode(old[1]),drop_guess=decode(new[1]),net=float(net[ii,k]),drop=float(drop[ii,k]),random=float(rand[ii,k])))
    write_csv(out/'effects.csv',effects)
    write_csv(out/'examples.csv',examples)
    print('measurements',len(ids)*256,'interventions',values.shape)
    for row in stats:
        if row['group']in ['high_no_ws','low_no_ws','whitespace','newline','freq1_4','freq1000','all']:
            print('activation',row['pc'],row['group'],row['hits'],row['n'],round(row['rate']*100,3),round(row['hit_fraction']*100,3))
    for row in effects:
        if row['group']in ['all','strong_all','strong_ws','strong_nonws','ws','nonws']:
            print('effect',row['pc'],row['group'],row['n'],*[round(row[k],5)for k in ['delta','random_mean','excess','ex_lo','ex_hi']])
if __name__=='__main__': review(sys.argv[1] if len(sys.argv)>1 else 'pc-r1')
