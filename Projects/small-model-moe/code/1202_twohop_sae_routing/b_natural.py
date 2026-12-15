"""FP32 screen, official SAE deltas, source exemplars and actual trajectory edges."""
import json
from collections import defaultdict
from itertools import zip_longest
import numpy as np,pandas as pd,torch
from b_model import Reader,select
from b_panels import B,PRIOR,VERS,read,save,SEEDS

def stable(sc):
    o,f,c=sc
    return o>0>f and c>0 and (o-f)>=.5 and abs(o-f)>abs(o-c)

def encode_row(r,rd):
    opt=r['audit']['answer_ids']
    return [(rd.r.encode(r[k]).ids,opt,i) for i,k in enumerate(VERS)]

@torch.inference_mode()
def screen(rd,rows,expanded=False,only_save=None):
    screen=[]; cache={}
    for start in range(0,len(rows),12):
        chunk=rows[start:start+12]
        # Avoid padding a batch of short theories to the length of a long OT problem.
        seq=[q for r in chunk for q in encode_row(r,rd)]
        vals=rd.score([q[0] for q in seq],[q[1] for q in seq])
        for i,r in enumerate(chunk):
            sc=np.asarray(vals[3*i:3*i+3])*(1-2*r['gold'])
            row=dict(id=r['id'],corpus=r['corpus'],family=r['family'],layout=r['layout'],distance=r['audit']['distance'][0],control_distance=r['audit']['distance'][1],orig=sc[0],flip=sc[1],irrel=sc[2],stable_first=stable(sc))
            if stable(sc):
                # Repeat in a different batch; threshold/sign and control stability must survive.
                z=encode_row(r,rd);second=np.asarray(rd.score([q[0] for q in z],[q[1] for q in z]))*(1-2*r['gold'])
                row.update(recheck_orig=second[0],recheck_flip=second[1],recheck_irrel=second[2],qualified=stable(second))
                if row['qualified']:cache[r['id']]=r
            else:row['qualified']=False
            screen.append(row)
        if start%120==0:print('screen',start,len(rows),len(cache),flush=True)
    if only_save:
        pd.DataFrame(screen).to_csv(B/(only_save+'_screen.csv'),index=False)
        save(B/(only_save+'_passing.jsonl'),list(cache.values()))
        return list(cache.values())
    if expanded:
        first=pd.read_csv(B/'natural_screen_initial.csv')
        pd.DataFrame(screen).to_csv(B/'natural_screen_extension.csv',index=False)
        pd.concat([first,pd.DataFrame(screen)],ignore_index=True).to_csv(B/'natural_screen.csv',index=False)
        for r in read(B/'natural_selected_initial.jsonl'):cache[r['id']]=r
    else:pd.DataFrame(screen).to_csv(B/'natural_screen.csv',index=False)
    # Fixed hash order across families, then repeat families if needed, matched corpora.
    import hashlib
    by=defaultdict(lambda:defaultdict(list))
    for r in cache.values():by[r['corpus']][r['family']].append(r)
    def order(groups):
        result=[]
        for combo in zip_longest(*[sorted(groups[f],key=lambda r:hashlib.sha256(r['id'].encode()).hexdigest()) for f in sorted(groups)]):result.extend([v for v in combo if v])
        return result
    pool=[order(by[c]) for c in ('ProofWriter','OpenThoughts')]
    chosen=[r for pair in zip_longest(*pool) for r in pair if r][:30]; save(B/'natural_selected.jsonl',chosen)
    return chosen

def encode_at(rd,l,raw,positions):
    """Preserve native SAE encode of each selected non-first full residual vector."""
    assert positions and min(positions)>0
    xx=raw[positions].float();z,re=rd.residual_encoding(l,xx)
    return z,xx-re

@torch.inference_mode()
def natural(rd,selected,final=False):
    meta=[]; zviews={l:[] for l in rd.layers}; errors=defaultdict(list);energy=[]; differential=[]; exemplars=defaultdict(dict)
    tokens=[]
    # Two passes: select largest pooled absolute causal deltas then retrieve matched
    # coordinates on complete original examples (and a separate natural trajectory corpus).
    for r in selected:
        seq=encode_row(r,rd); vals,c=rd.score([q[0] for q in seq],[q[1] for q in seq],True)
        for l in rd.layers:
            raw=c['res',l];lens=torch.tensor([len(q[0]) for q in seq],device=raw.device)
            xx=select(raw,lens).float();z,re=rd.residual_encoding(l,xx);err=xx-re
            errors[l].append(err.cpu().half().numpy())
            for v,k in enumerate(VERS):
                en=raw[v,:len(seq[v][0])].float().square().sum(-1)
                energy.append(dict(id=r['id'],layer=l,variant=k,pos0_fraction=float(en[0]/en.sum()),residual_energy=float(err[v].square().sum()),hidden_energy=float(xx[v].square().sum()),capture=1-float(err[v].square().sum()/xx[v].square().sum())))
            for v in (1,2):
                dh=xx[v]-xx[0]; de=err[v]-err[0]; dr=dh-de
                differential.append(dict(id=r['id'],family=r['family'],corpus=r['corpus'],layer=l,variant=VERS[v],signal_energy=float(dh.square().sum()),unreconstructed_change_energy=float(de.square().sum()),delta_capture=1-float(de.square().sum()/dh.square().sum().clamp_min(1e-10)),delta_cosine=float(torch.nn.functional.cosine_similarity(dh,dr,dim=0))))
            zviews[l].extend([(z[v]-z[0]).cpu().numpy() for v in (1,2)])
        for k in VERS[1:]:
            meta.append(dict(id=r['id']+'::decision::'+k,case=r['id'],family=r['family'],corpus=r['corpus'],operation=r['operation'],probe='decision',variant=k,orig=r['orig'],edited=r[k],gold_orig=r['options'][r['gold']],gold_edited=r['options'][r['gold']^(k=='flip_premise')],layout=r['layout']))
    save(B/'natural_metadata.jsonl',meta);pd.DataFrame(energy).to_csv(B/'natural_reconstruction.csv',index=False)
    pd.DataFrame(differential).to_csv(B/'natural_differential_capture.csv',index=False)
    top={}
    for l in rd.layers:
        arr=np.array(zviews[l],np.float32).reshape(-1,32768)
        np.savez_compressed(B/f'natural_delta_L{l}.npz',ids=np.asarray([r['id'] for r in meta]),delta=arr)
        np.savez_compressed(B/f'natural_residual_L{l}.npz',case=np.asarray([r['id'] for r in selected]),error=np.asarray(errors[l]))
        if len(arr)>0:top[l]=np.argsort(-np.abs(arr[::2]).mean(0))[:10].tolist()
        else:top[l]=[]
    # Recompute on original contexts, also use external trajectory docs as search corpus.
    trajectories=read(PRIOR/'round1_openthoughts/panel.jsonl')
    edge_meta=[];edge_codes={l:[] for l in rd.layers}
    seqdir=B/('trace_steps_final' if final else 'trace_steps');seqdir.mkdir(exist_ok=True)
    mx=defaultdict(lambda:(-np.inf,None))
    for i,doc in enumerate([dict(id=r['id'],text=r['orig'],domain=r['corpus']) for r in selected]+trajectories):
        enc=rd.r.encode(doc['text']); n=min(len(enc.ids),2048 if 'steps' in doc else len(enc.ids))
        if n<2:continue
        _,cap=rd.score([enc.ids[:n]],[[0,1]],True)
        stepids=[];positions=[]
        for step in doc.get('steps',[]):
            tt=[t for t,(a,b) in enumerate(enc.offsets) if a<step['end'] and b>step['start'] and t>0]
            if tt and max(tt)<n:stepids.append(step['id']);positions.append(max(tt))
        if 'steps' in doc:
            step_index={s:i for i,s in enumerate(stepids)}
            edges=[e for e in doc['edges'] if e['source'] in step_index and e['target'] in step_index]
            for e in edges:
                edge_meta.append(dict(id=f"{doc['id']}::{e['source']}->{e['target']}",doc=doc['id'],family=doc['family'],corpus='OpenThoughts-trajectory',domain=doc['domain'],split=doc['split'],operation=e['kind'],orig=next(s['text'] for s in doc['steps'] if s['id']==e['source']),edited=next(s['text'] for s in doc['steps'] if s['id']==e['target']),variant='step_edge'))
        for l in rd.layers:
            h=cap['res',l][0]
            if positions:
                z,e=encode_at(rd,l,h,positions)
                for edge in edges:
                    edge_codes[l].append((z[step_index[edge['target']]]-z[step_index[edge['source']]]).cpu().numpy())
                a,idx=z.topk(50);np.savez_compressed(seqdir/f"{i}_L{l}.npz",doc=doc['id'],family=doc['family'],domain=doc['domain'],split=doc['split'],positions=positions,stepids=stepids,feature=idx.cpu().numpy().astype('int32'),value=a.cpu().numpy(),text=np.asarray([s['text'] for s in doc['steps'] if s['id'] in stepids]))
            if top[l]:
                for a in range(1,n,96):
                    zz,_=rd.residual_encoding(l,h[a:min(a+96,n)]); v,ix=zz[:,top[l]].max(0)
                    for fid,amp,j in zip(top[l],v.cpu().tolist(),ix.cpu().tolist()):
                        if amp>mx[l,fid][0]:
                            t=a+j;lo=max(0,t-12);hi=min(n-1,t+12)
                            mx[l,fid]=(amp,dict(id=doc['id'],position=t,token=enc.tokens[t],snippet=doc['text'][enc.offsets[lo][0]:enc.offsets[hi][1]],domain=doc['domain']))
        if i%10==0:print('natural/read',i,flush=True)
    save(B/'step_edges_metadata.jsonl',edge_meta)
    for l in rd.layers:np.savez_compressed(B/f'step_edges_L{l}.npz',ids=np.asarray([e['id'] for e in edge_meta]),delta=np.asarray(edge_codes[l],np.float32).reshape(-1,32768))
    rows=[]
    for l,fs in top.items():
        arr=np.array(zviews[l]);pairs=arr[::2];ctrl=arr[1::2]
        for rank,f in enumerate(fs):
            amp,phrase=mx[l,f]
            rows.append(dict(layer=l,rank=rank+1,feature=f,causal_abs=float(np.abs(pairs[:,f]).mean()),ctrl_abs=float(np.abs(ctrl[:,f]).mean()),maximum=amp,**(phrase or {})))
    save(B/'natural_top_features.jsonl',rows)
if __name__=='__main__':
    import sys
    expanded='--extend' in sys.argv
    rd=Reader('qwen35');rows=read(B/('expanded_cases.jsonl' if expanded else 'moderate_distance_cases.jsonl'))
    rows.sort(key=lambda r:len(r['orig']))
    natural(rd,screen(rd,rows,expanded))
