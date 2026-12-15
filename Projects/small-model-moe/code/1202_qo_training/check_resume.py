"""Compare the actual interrupted and uninterrupted MIG training trajectories."""
from pathlib import Path
import csv
import json
import torch

RUN = Path("/data/250010109/MoE_Router/experiments/1202_qo_training")


def counters(folder):
    return [json.loads(x) for x in (folder/"train.jsonl").read_text().splitlines()]


def compare_tree(a,b):
    if isinstance(a,torch.Tensor):
        assert torch.equal(a,b)
        return 1
    if isinstance(a,dict):
        assert a.keys()==b.keys()
        return sum(compare_tree(a[k],b[k]) for k in a)
    if isinstance(a,(tuple,list)):
        assert len(a)==len(b)
        return sum(compare_tree(x,y) for x,y in zip(a,b))
    assert a==b
    return 0


def main():
    left=RUN/"smokes/mig_continuous";right=RUN/"smokes/mig_resume"
    p,q=[torch.load(x/"checkpoint.pt",map_location="cpu",weights_only=False) for x in (left,right)]
    assert p["step"]==q["step"]==2
    counts=[compare_tree(p[k],q[k]) for k in ("model","optimizer")]
    a,b=counters(left),counters(right)
    assert len(a)==len(b)==2
    for x,y in zip(a,b):
        assert {k:v for k,v in x.items() if k!="step_seconds"}=={k:v for k,v in y.items() if k!="step_seconds"}
    mets=[json.loads((p/"complete.json").read_text())["metrics"] for p in (left,right)]
    assert mets[0]==mets[1]
    assert list(left.glob("tensorboard/events.*")) and list(right.glob("tensorboard/events.*"))
    r={"passed":True,"backend":"single local H100 MIG, real Qwen3-0.6B course 17",
       "batch":4,"steps":2,"interrupted_after_step":1,"matched_model_tensors":counts[0],
       "matched_optimizer_tensors":counts[1],"metrics_equal":True,"same_entity_row_ids":True,
       "token_totals":p["tokens_seen"],"model_change_and_gradients":[[x["train_lm_loss"],x["grad_norm"]] for x in a],
       "last_step":a[-1],"test_metrics":mets[0]}
    (RUN/"receipts/mig_resume_smoke.json").write_text(json.dumps(r,indent=2)+"\n")


if __name__=="__main__":main()
