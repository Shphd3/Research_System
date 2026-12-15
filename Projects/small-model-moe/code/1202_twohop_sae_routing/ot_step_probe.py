"""Forecast official SAE codes at unedited OpenThoughts step ends on held-out families."""
import argparse
import json
from pathlib import Path
import torch
import numpy as np
import pandas as pd
from b_panels import B,PRIOR
from b_synthetic import Forecaster

DEST=B/"ot_step_probe"
SEEDS=(17,29,43)


def traces(layer):
    docs={json.loads(line)["id"] for line in (PRIOR/"round1_openthoughts/panel.jsonl").open()}
    seen={}
    for path in sorted((B/"trace_steps_final").glob(f"*_L{layer}.npz")):
        with np.load(path) as z:
            key=str(z["doc"])
            if key not in docs:continue
            row={k:z[k] for k in z.files}
        if key in seen:
            if not np.array_equal(seen[key]["feature"],row["feature"]) or not np.allclose(seen[key]["value"],row["value"],atol=1e-5):
                raise ValueError("Conflicting archived values "+key)
        seen[key]=row
    assert set(seen)==docs
    rows=[seen[k] for k in sorted(seen)]
    a={str(x["family"]) for x in rows if str(x["split"])=="discovery"}
    b={str(x["family"]) for x in rows if str(x["split"])=="holdout"}
    assert not a&b
    return rows


def evaluate(seed):
    DEST.mkdir(exist_ok=True)
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32=False
    results=[]
    for layer in (12,15):
        rows=traces(layer)
        train=np.array([i for i,r in enumerate(rows) if str(r["split"])=="discovery"])
        test=np.array([i for i,r in enumerate(rows) if str(r["split"])=="holdout"])
        n=len(rows); length=max(len(r["positions"]) for r in rows)
        # Common target space from discovery only. Retain unmodelled energy in the scored error.
        hist=np.bincount(np.concatenate([rows[i]["feature"].ravel() for i in train]),minlength=32768)
        active=np.flatnonzero(hist>=5)
        col=np.full(32768,-1);col[active]=np.arange(len(active))
        raw=np.zeros((n,length,len(active)),np.float32);outside=np.zeros((n,length),np.float32)
        for i,r in enumerate(rows):
            ids=col[r["feature"]];ii,jj=np.nonzero(ids>=0)
            raw[i,ii,ids[ii,jj]]=r['value'][ii,jj]
            ignored=np.where(ids<0,r['value'],0);outside[i,:len(ids)]=np.square(ignored).sum(1)
        mask=np.arange(length)[None,:]<np.array([len(r["positions"]) for r in rows])[:,None]
        data=torch.from_numpy(raw).cuda();valid=torch.from_numpy(mask).cuda()
        training=data[train][valid[train]]; mean=training.mean(0); scale=(training-mean).square().mean().sqrt()
        data=(data-mean)/scale
        evalmask=valid[:,1:].clone();evalmask[:,0]=False  # Include only times with a genuine history-vs-last distinction.
        metadata={"active_training_features":len(active),"train_docs":len(train),"test_docs":len(test),
                  "test_positions":int(evalmask[test].sum()),"protocol":"past step codes through j-1 -> official original-trajectory step j; first file position >0; training columns count>=5; remaining official target energy scored equally for both predictors"}
        for arm,local in (("history",False),("last",True)):
            torch.manual_seed(seed);model=Forecaster(len(active)).cuda()
            opt=torch.optim.AdamW(model.parameters(),lr=.001)
            gen=np.random.default_rng(seed)
            for step in range(200):
                ix=gen.choice(train,5,replace=False)
                pr,_=model(data[ix,:-1],local)
                diff=(pr-data[ix,1:]).square().mean(-1)
                loss=diff[evalmask[ix]].mean()
                opt.zero_grad();loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
                opt.step()
            with torch.inference_mode():
                pr,am=model(data[test,:-1],local)
                # Relative to predicting the discovery mean. Both SSEs include the same off-vocabulary targets.
                err=((pr-data[test,1:])*scale).square().sum(-1).cpu().numpy()+outside[test,1:]
                den=(data[test,1:]*scale).square().sum(-1).cpu().numpy()+outside[test,1:]
                for j,ix in enumerate(test):
                    last=len(rows[ix]["positions"])-1
                    results.append(dict(seed=seed,layer=layer,arm=arm,doc=str(rows[ix]["doc"]),
                               family=str(rows[ix]["family"]),domain=str(rows[ix]["domain"]),n=last-1,
                               error=float(err[j,1:last].sum()/den[j,1:last].sum()),**metadata))
            torch.save(dict(state=model.state_dict(),active=torch.tensor(active),mean=mean.cpu(),scale=scale.cpu(),meta=metadata),
                       DEST/f"L{layer}_{seed}_{arm}.pt")
    pd.DataFrame(results).to_csv(DEST/f"per_doc_{seed}.csv",index=False)


def summarize():
    df=pd.concat([pd.read_csv(DEST/f"per_doc_{s}.csv") for s in SEEDS])
    rows=[]
    for l,g in df.groupby("layer"):
        w=g.pivot(index=["seed","family","doc"],columns="arm",values="error");w["last_minus_history"]=w["last"]-w["history"]
        for metric in ("history","last","last_minus_history"):
            m=w.groupby(["seed","family"])[metric].mean().unstack().values
            rng=np.random.default_rng(120217)
            boot=[m[np.ix_(rng.integers(3,size=3),rng.integers(m.shape[1],size=m.shape[1]))].mean() for k in range(1000)]
            lo,hi=np.quantile(boot,[.025,.975])
            rows.append(dict(layer=l,metric=metric,mean=m.mean(),lo=lo,hi=hi,holdout_docs=g.doc.nunique(),families=m.shape[1],seed_count=3,holdout_steps=g.test_positions.iloc[0]))
    pd.DataFrame(rows).to_csv(B/"ot_step_probe_summary.csv",index=False)


if __name__=="__main__":
    parser=argparse.ArgumentParser();parser.add_argument("--seed",type=int,choices=SEEDS)
    seed=parser.parse_args().seed
    if seed is None:summarize()
    else:evaluate(seed)
