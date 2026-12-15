"""Paired record- and story-level estimates from the archived forward passes."""
from pathlib import Path
import argparse,csv,json
import numpy as np
from tokenizers import Tokenizer

TAGS=('H','Kpre','K','V','dH')
R=4000
SEED=12122026

def weights(n,offset):
    rng=np.random.default_rng(SEED+offset)
    return rng.multinomial(n,np.full(n,1/n),size=R)/n

def ci(x,w,den=None):
    x=np.asarray(x,dtype=float)
    est=x.mean(0)
    draws=w@x
    if den is not None:
        est=est/den.mean()
        draws=draws/(w@den).reshape((R,)+(1,)*(x.ndim-1))
    return np.stack([est,*np.percentile(draws,[2.5,97.5],axis=0)],axis=-1)

def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-20)

def cka(x):
    x=x-x.mean(1,keepdims=True)
    g=unit((x@x.transpose(0,2,1)).reshape(len(x),-1))
    return g@g.T

def table(dst,keys,rows):
    with dst.open('w',newline='') as f:
        wr=csv.writer(f)
        wr.writerow(keys.split())
        wr.writerows(rows)

def geometry(root,dst,summary,plot):
    raw=np.load(root/'full/cka.npz')
    scale=np.load(dst/'scale.npz')
    tri=np.triu_indices(28,1)
    output=[]
    checks={}
    for tag in TAGS:
        a=raw[tag+'_raw']
        s=[raw[tag+'_split'+str(j)] for j in range(2)]
        null=np.mean([raw[tag+'_null'+str(j)] for j in range(4)],axis=0)
        checks[tag]=dict(adjacent=float(a.diagonal(1).mean()),off_diag=float(a[tri].mean()),
            shuffled_off_diag=float(null[~np.eye(28,dtype=bool)].mean()),
            split_r=float(np.corrcoef(s[0][tri],s[1][tri])[1,0]),
            split_mad=float(abs(s[0][tri]-s[1][tri]).mean()))
        plot['cka_'+tag]=a
        for l in range(28):
            for m in range(28):
                output.append([tag,l,m,a[l,m],s[0][l,m],s[1][l,m],null[l,m]])
    table(dst/'cka.csv','signal layer_i layer_j aligned split_even split_odd shuffled_mean',output)
    summary['geometry']=checks
    for tag in ['V_unit','V_trim']:
        plot['cka_'+tag]=scale[tag]
    summary['robust']={k:[float(scale[k][i,i+1]) for i in (12,13,14)] for k in ['V_raw','V_unit','V_trim']}
    output=[]
    paired=np.load(root/'full/matched.npz')
    bands={'early':slice(0,9),'mid':slice(9,19),'late':slice(19,28)}
    w=weights(384,101)
    summary['boundary']={}
    for tag in TAGS:
        x=paired[tag].astype(float).mean(-1).transpose(1,0,2)
        assert x.shape==(384,28,3)
        signals=dict(within=x[:,:,0],across_sentence=x[:,:,1],across_line=x[:,:,2],
                     sentence=x[:,:,0]-x[:,:,1],line=x[:,:,1]-x[:,:,2])
        summary['boundary'][tag]={}
        for key,v in signals.items():
            z=ci(v,w)
            plot[key+'_'+tag]=z
            for l,row in enumerate(z):
                output.append([tag,key,l,*row])
            if key not in ('sentence','line'):continue
            vals={b:v[:,s].mean(-1) for b,s in bands.items()}
            for b in ('early','late'):
                vals['mid_minus_'+b]=vals['mid']-vals[b]
            summary['boundary'][tag][key]={b:ci(u,w).tolist() for b,u in vals.items()}
    table(dst/'matched.csv','signal comparison layer estimate lo95 hi95',output)
    # Head-specific contrasts for the same document weighting.
    heads=[]
    for tag in ('Kpre','K','V'):
        x=paired[tag].astype(float).transpose(1,0,3,2)
        for j,key in enumerate(('sentence','line')):
            z=ci((x[:,:,:,j]-x[:,:,:,j+1]).reshape(384,-1),w).reshape(28,8,3)
            heads.extend([tag,key,l,h,*z[l,h]] for l in range(28) for h in range(8))
    table(dst/'matched_heads.csv','signal comparison layer kv_head estimate lo95 hi95',heads)

def stories(root,dst,summary,plot):
    data=np.load(root/'full/stories.npz')
    rows=[json.loads(x) for x in (root/'inputs/stories.jsonl').read_text().splitlines()]
    tok=Tokenizer.from_file(str(Path(json.loads((root/'full/receipt.json').read_text())['model'])/'tokenizer.json'))
    idx=np.arange(len(rows))
    def col(k):
        return np.array([r[k] for r in rows])
    q=col('query')
    gold=col('answer')
    fid=col('family')
    style=col('style')
    rel=idx^(1<<(q%2))
    ctrl=idx^(1<<(1-q%2))
    assert np.all(fid[rel]==fid) and np.all(gold[rel]==(gold^2)) and np.all(gold[ctrl]==gold)
    assert np.all(q==q[rel]) and np.all(q==q[ctrl]) and np.all(idx%4==col('flip'))
    logits=data['logits'].astype(float)
    open_correct=data['top']==col('cids')[idx,gold]
    good=logits[idx,gold]-logits[idx,gold^2]>0
    both=good&good[rel]
    sorted_scores=np.sort(logits,axis=-1)
    four=(logits[idx,gold]>sorted_scores[:,2])
    assert np.all(four<=good)
    w=weights(128,201)
    summary['answers']={}
    summary['qk']={}
    out=[]; heads=[]; score_rows=[]
    # Index by statement position, not by the color ID.
    key=data['qk'].astype(float)
    diff=key[idx,:,:,q]-key[idx,:,:,q^2]
    top=(key[idx,:,:,q]>np.sort(key,axis=-1)[...,2])
    for which in ('name','use'):
        use=(fid>=0)&(style==which)
        assert np.all(fid[use].reshape(128,16)==np.arange(128)[:,None])
        def group(v):
            return v[use].reshape((128,16)+v.shape[1:]).mean(1)
        scores={}
        for field,values,select in [('pair',both,idx<rel),('four',four,idx>=0),('open',open_correct,idx>=0),
            ('four_pair',four&four[rel],idx<rel),('open_pair',open_correct&open_correct[rel],idx<rel),
            ('pair_other',good&good[ctrl],idx<ctrl),('four_top_tie',sorted_scores[:,2]==sorted_scores[:,3],idx>=0)]:
            v=values[select&use]
            rate=ci(v.reshape(128,-1).mean(1),w)
            scores[field]=dict(count=int(v.sum()),n=len(v),rate=rate.tolist())
            score_rows.append([which,field,int(v.sum()),len(v),*rate])
        summary['answers'][which]=scores
        z=ci(group(diff).reshape(128,-1),w).reshape(28,16,3)
        hit=ci(group(top).reshape(128,-1),w).reshape(28,16,3)
        plot['qk_'+which]=z
        plot['hit_'+which]=hit
        summary['qk'][which]=dict(head_19_4=z[19,4].tolist(),hit_19_4=hit[19,4].tolist(),
                                   highest_hit=np.unravel_index(hit[:,:,0].argmax(),(28,16)),
                                   n_positive=int((z[:,:,0]>0).sum()))
        for l in range(28):
            for h in range(16):
                heads.append([which,l,h,*z[l,h],*hit[l,h]])
        for tag in TAGS:
            a=data[tag][idx,q%2].astype(float)
            b=data[tag][idx,1-q%2].astype(float)
            np.testing.assert_allclose(a,a[rel])
            np.testing.assert_allclose(b,b[ctrl])
            for case,mask in [('all',np.ones(len(rows),bool)),('both',both)]:
                for field,v in [('relevant',a),('control',b),('contrast',a-b)]:
                    stat=ci(group(v*mask[:,None]),w,group(mask))
                    plot['_'.join((field,tag,which,case))]=stat
                    for l,s in enumerate(stat):
                        out.append([which,case,tag,l,field,*s])
    table(dst/'answers.csv','style metric correct n rate lo95 hi95',score_rows)
    table(dst/'query.csv','style subset signal layer comparison estimate lo95 hi95',out)
    table(dst/'attention.csv','style layer q_head margin lo95 hi95 top4_rate hit_lo95 hit_hi95',heads)
    table(dst/'predictions.csv','prompt family style query flip relevant_pair control_pair gold_color gold_logit rival_logit pair_both_strict four_strict top_id top_correct',
          [[i,fid[i],style[i],q[i],r['flip'],rel[i],ctrl[i],r['colors'][gold[i]],logits[i,gold[i]],
            logits[i,gold[i]^2],int(both[i]),int(four[i]),data['top'][i],int(open_correct[i])] for i,r in enumerate(rows)])
    fixed=np.load(root/'full/fixed_story.npz')
    words=[tok.decode([i]).strip() for i in rows[0]['ids']]
    sel=np.array([s.isalpha() for s in words])
    plot['words']=np.array(words)
    plot['colors']=np.array(rows[0]['colors'])
    plot['fixed_logits']=logits[:4]
    plot['fixed_top']=np.array([tok.decode([i]).strip() for i in data['top'][:4]])
    for tag in TAGS:
        v=fixed[tag].astype(float)
        x=v[0][:,sel].reshape(28,int(sel.sum()),-1)
        plot['fixed_cka_'+tag]=cka(x)
        y=unit(v)
        plot['fixed_dist_'+tag]=.5*((y[1:3]-y[0])**2).sum(-1).mean(-1)
        np.testing.assert_allclose(plot['fixed_dist_'+tag][:,:,-1],data[tag][0],atol=1e-6)
    summary['example']=dict(n_words=int(sel.sum()),ids=rows[0]['ids'],words=words,
        variants=[dict(text=r['text'],top=plot['fixed_top'][i],colors=r['colors'],logits=logits[i].tolist(),
                       correct=r['colors'][r['answer']]) for i,r in enumerate(rows[:4])],
        use_question=rows[16]['text'],use_top=[tok.decode([i]).strip() for i in data['top'][16:20]])
    (dst/'fixed_story.json').write_text(json.dumps(summary['example'],indent=2))
    del summary['example']

def main(root):
    dst=root/'analysis'
    dst.mkdir(exist_ok=True)
    summary=dict(resamples=R,seed=SEED)
    plot={}
    geometry(root,dst,summary,plot)
    stories(root,dst,summary,plot)
    for v in plot.values():
        if v.dtype.kind=='f':
            assert np.isfinite(v).all()
    np.savez(dst/'plot.npz',**plot)
    (dst/'summary.json').write_text(json.dumps(summary,indent=2,default=int))
    print('saved outputs in',dst)

if __name__=='__main__':
    a=argparse.ArgumentParser()
    a.add_argument('root',type=Path)
    main(a.parse_args().root)
