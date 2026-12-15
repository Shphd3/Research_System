"""Does the frozen SAE forecaster retrieve the digit required by the current hop?"""
import argparse
import numpy as np
import pandas as pd
import torch
from a_data import Dataset, inputs, OUT
from a_model import LookupModel
from b_panels import B
from b_synthetic import SAE, Forecaster, collect


@torch.inference_mode()
def score(seed, dual=False):
    torch.set_num_threads(2)
    torch.backends.cuda.matmul.allow_tf32 = False
    path = B / (f"dualactual_seed{seed}" if dual else f"lookup_seed{seed}")
    if dual:
        from a_dual import load_true_tail_probe
        model = load_true_tail_probe(seed)
    else:
        model = LookupModel.from_checkpoint(OUT / f"explicit_{seed}/adapter.pt")
    selections = {s:np.random.default_rng(120207).choice(len(Dataset(s)), n, replace=False)
                  for s,n in (("train",512),("test",256))}
    raw_train,_,_,_,_ = collect(model,model,"train",selections["train"],seed,True,"trained",dual)
    raw_test,_,_,_,_ = collect(model,model,"test",selections["test"],seed,True,"trained",dual)
    gold = Dataset("test").take(selections["test"])
    _, pos = inputs(gold,"explicit",gold["middle"])  # Lengths only; forward used generated middle in collect.
    records = []
    for layer in (13,15):
        spec = torch.load(path/f"fresh_SAE_L{layer}.pt",map_location="cuda")
        sae = SAE().cuda().eval()
        sae.load_state_dict(spec["state"])
        def encode(batch):
            x = torch.as_tensor(batch, device="cuda").float()
            return sae((x-spec["mean"])/spec["rms"])[0]
        ztrain = encode(raw_train[layer])
        mean = ztrain.mean((0,1))
        scale = (ztrain-mean).square().mean().sqrt().clamp_min(1e-6)
        ztest = (encode(raw_test[layer])-mean)/scale
        predictor = Forecaster(ztest.shape[-1]).cuda().eval()
        predictor.load_state_dict(torch.load(path/f"probe_{layer}_all_past.pt",map_location="cuda"))
        _, attn = predictor(ztest[:,:-1])
        weights = attn.cpu().numpy()
        original = np.load(path/f"map_L{layer}_0.npz")["attention"]
        if not np.allclose(weights[0],original,rtol=1.e-3,atol=1.e-4):
            raise RuntimeError(f"Archived and replayed feature maps differ {np.max(abs(weights[0]-original))}")
        for i, case in enumerate(selections["test"]):
            for hop in (0,1):
                evidence = int(gold["evidence_pos"][i,hop])
                cell = int(gold["start" if hop==0 else "middle"][i])
                table_start = evidence-cell
                # z[:,0] refers to full-text position 1; row t predicts the next position.
                row = weights[i,pos[i,hop]-2]
                four = row[table_start-1:table_start+3]
                assert len(four)==4 and np.isclose(row.sum(),1.,atol=1.e-5)
                tied = np.isclose(four,four.max(),rtol=1.e-6,atol=1.e-12)
                other = (four.sum()-four[cell])/3
                records.append(dict(seed=seed,layer=layer,case=int(case),combo=int(gold["combo"][i]),
                                    hop=hop+1,read_position=int(pos[i,hop]),evidence_position=evidence,
                                    target_mass=four[cell],other_mass=other,delta_mass=four[cell]-other,
                                    top1=float(tied[cell])/tied.sum()))
    pd.DataFrame(records).to_csv(path/"probe_evidence.csv",index=False)


def summarize(dual=False):
    from dispatch import ROOT
    import json
    frames = [pd.read_csv(B/(f"dualactual_seed{s}" if dual else f"lookup_seed{s}")/"probe_evidence.csv") for s in (17,29,43)]
    all_rows = pd.concat(frames)
    out=[]
    for (layer,hop), g in all_rows.groupby(["layer","hop"]):
        for metric in ("target_mass","other_mass","delta_mass","top1"):
            matrix=g.groupby(["seed","combo"])[metric].mean().unstack().to_numpy()
            rng=np.random.default_rng(120209)
            draws=[matrix[np.ix_(rng.integers(len(matrix),size=len(matrix)),rng.integers(matrix.shape[1],size=matrix.shape[1]))].mean() for _ in range(1000)]
            lo,hi=np.quantile(draws,[.025,.975])
            out.append(dict(layer=layer,hop=hop,metric=metric,mean=matrix.mean(),lo=lo,hi=hi,
                            cases=g.case.nunique(),seeds=g.seed.nunique(),unit="training seed and ordered combination, equal-weight combinations"))
    pd.DataFrame(out).to_csv(B/("dual_probe_evidence_summary.csv" if dual else "probe_evidence_summary.csv"),index=False)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--seed",type=int, choices=(17,29,43))
    p.add_argument("--dual",action="store_true")
    args=p.parse_args()
    if args.seed is None: summarize(args.dual)
    else:score(args.seed,args.dual)
