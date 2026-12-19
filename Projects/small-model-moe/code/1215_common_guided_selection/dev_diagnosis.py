"""Read-only analysis after the U gate failed. Scope restricted to the two development models."""
import sys
from pathlib import Path
import json

import numpy as np
import pandas as pd
import torch

from data import VOCAB, CODE, DEV, load_world, write, sha
from readout import Model,score

def infer(model,x,attention=False):
    probs=[]
    attn=[]
    for part in torch.as_tensor(x,dtype=torch.long).split(128):
        logits,states=model(part,True)
        probs.append(logits.softmax(1))
        if attention:
            masses=[]
            for h,layer in zip(states,model.layers()):
                u=layer.ln_a(h)
                a=score(layer.w_q(u[:,-1:]),layer.w_k(u)).softmax(-1)[:,0]
                masses.append(torch.stack([a[:,CODE.tolist()].sum(-1),a[:,37],a[:,40]],dim=1))
            attn.append(torch.stack(masses,dim=1))
    return torch.cat(probs).numpy(),torch.cat(attn).mean(0).tolist() if attention else None

def stats(probs,x,y):
    rows=np.arange(len(y))
    codes=x[:,CODE]
    vals=probs[rows[:,None],codes]
    pred=probs.argmax(1)
    exact=(np.sort(probs.argsort(1)[:,-4:],1)==np.sort(codes,1)).all(1)
    target=probs[rows,y]
    return dict(n=len(y),correct=int((pred==y).sum()),answer=float((pred==y).mean()),
                in_four=int((pred[:,None]==codes).any(1).sum()),exact_set=int(exact.sum()),
                mass4=float(vals.sum(1).mean()),ce=float(-np.log(target).mean()),
                ce_within=float(-np.log(target/vals.sum(1)).mean()))

def contrast(p,q,y,z):
    # Average log odds advantage of the appropriate question, symmetrized in y,z.
    assert (y!=z).all()
    row=np.arange(len(y))
    advantage=.5*(np.log(p[row,y]/p[row,z])+np.log(q[row,z]/q[row,y]))
    a,b=p.argmax(1),q.argmax(1)
    return dict(n=len(y),changed=int((a!=b).sum()),both=int(((a==y)&(b==z)).sum()),
                to_new=int(((a!=z)&(b==z)).sum()),right_new=int((b==z).sum()),
                mean_half_log_odds=float(advantage.mean()),total_variation=float(np.abs(p-q).sum(1).mean()*.5))

def analyze_panel(model,d,remote):
    x,y=d['x'].copy(),d['y']
    rows=np.arange(len(y))
    probs,attn=infer(model,x,True)
    result=stats(probs,x,y)
    out=dict(original=result,attention_code4_object_branch=attn)
    assert np.array_equal(y,remote.y.values)
    out['gpu_prediction_mismatch']=int((probs.argmax(1)!=remote.raw_pred.values).sum())
    out['max_ce_difference']=float(abs(-np.log(probs[rows,y])-remote.raw_ce.values).max())
    assert out['gpu_prediction_mismatch']==0 and out['max_ce_difference']<.0001
    # Each branch pair counted once. Index +4 holds table, order, alias number and wording constant.
    ix=rows[rows%8<4]
    assert (x[ix]!=x[ix+4]).sum()==len(ix)
    out['branch']=contrast(probs[ix],probs[ix+4],y[ix],y[ix+4])
    out['same_branch_mask']=int((remote.G_mask.values[ix]==remote.G_mask.values[ix+4]).sum())
    out['same_raw_evidence']=int((remote.raw_row.values[ix]==remote.raw_row.values[ix+4]).sum())
    item_alt=x.copy()
    branches=x[:,2:33:8]
    objects=x[:,4:33:8]
    match=(branches==branches[rows,d['target'],None])&(objects!=x[:,37,None])
    assert (match.sum(1)==1).all()
    pos=match.argmax(1)
    item_alt[:,37]=objects[rows,pos]
    assert ((item_alt!=x).sum(1)==1).all()
    alt_y=x[rows,CODE[pos]]
    q,_=infer(model,item_alt)
    out['item']=contrast(probs,q,y,alt_y)
    reword=x.copy()
    reword[:,33]=7+d['template']
    assert ((reword!=x).sum(1)==1).all()
    r,_=infer(model,reword)
    out['training_wording']=stats(r,reword,y)
    out['wording_flips']=int((probs.argmax(1)!=r.argmax(1)).sum())
    # Show the first unchanged branch-pair with exactly one correct response, no score selection.
    pred=probs.argmax(1)
    examples=ix[(pred[ix]==pred[ix+4])&((pred[ix]==y[ix])|(pred[ix+4]==y[ix+4]))]
    if len(examples):
        idx=int(examples[0])
        codes=x[idx,CODE]
        out['example']=dict(index=idx,paired=idx+4,text=' '.join(VOCAB[t] for t in x[idx]),
                    other_alias=VOCAB[x[idx+4,40]],other_item=VOCAB[item_alt[idx,37]],
                    correct=[VOCAB[t] for t in (y[idx],y[idx+4],alt_y[idx])],
                    branch_row=[int(remote.raw_row.iloc[j]) for j in (idx,idx+4)],
                    predictions=[VOCAB[t] for t in (pred[idx],pred[idx+4],q[idx].argmax())],
                    codes=[VOCAB[t] for t in codes],probs=[a[codes].tolist() for a in (probs[idx],probs[idx+4],q[idx])])
    return out

@torch.inference_mode()
def execute(base,out):
    torch.set_num_threads(4)
    assert not json.loads((base/'dev.json').read_text())['ready']
    out.mkdir(parents=True)
    for seed in DEV:
        run=base/'dev'/str(seed)/'U'
        fname=run/'checkpoints/step1024.pt'
        assert sha(fname)==json.loads((fname.parent/'members.json').read_text())[-1]['sha256']
        state=torch.load(fname,map_location='cpu',weights_only=False)
        train,panels,meta=load_world(base.parent/'inputs/dev'/str(seed))
        assert state['input_sha']==meta['inputs']['U'] and state['tokens']==65536
        net=Model(seed,'U').eval()
        net.load_state_dict(state['model'])
        assert net.digest()==json.loads((run/'train.json').read_text())['final']
        result=dict(seed=seed,sha256=sha(fname),posthoc=True)
        remote=pd.read_parquet(run/'retrieval.parquet')
        for panel in ('regular','rare'):
            panel_result=analyze_panel(net,panels[panel],remote[remote.panel==panel].reset_index(drop=True))
            print(seed,panel,panel_result['original'],panel_result['branch'],flush=True)
            result[panel]=panel_result
            write(out/f'{seed}-panels.json',result)
        train_p,_=infer(net,train['x'])
        for label,mask in (('reg',~train['rare']),('rare',train['rare'])):
            result['train_'+label]=stats(train_p[mask],train['x'][mask],train['y'][mask])
        write(out/f'{seed}.json',result)
        print(seed,'train',result['train_reg'],flush=True)
    write(out/'complete.json',dict(worlds=list(DEV),analysis_sha256=sha(Path(__file__))))

if __name__=='__main__':
    execute(Path(sys.argv[1]),Path(sys.argv[2]))

