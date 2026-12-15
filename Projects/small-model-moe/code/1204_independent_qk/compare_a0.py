"""Summarize the latest token-aligned results without changing the training run."""
import csv
import json
import statistics
from pathlib import Path

ROOT=Path("/data/250010109/MoE_Router/experiments/1204_independent_qk")
r=ROOT/"receipts"
cfg=json.loads((ROOT/"release/config.json").read_text())
a0=Path(cfg["a0_reference"]["source_dir"])/"runs/A0"


def rows(path):
    if path.is_file():
        with path.open() as stream:
            return [json.loads(line) for line in stream if line.endswith("\n")]
    return []


history=rows(ROOT/"formal/history.jsonl")
training=[row for row in history if row["event"]=="train"]
baseline={row["tokens_seen"]:row for row in rows(a0/"validation.jsonl")}
latest={}
matches=[]
for e in history:
    event=e["event"]
    latest[event]=e
    if event!="validation":
        continue
    tokens=e.get("training_tokens_seen",0)
    base=baseline.get(tokens)
    valid=e.get("valid_targets",e.get("valid_tokens"))
    if not base or base["valid_tokens"]!=valid:
        continue
    recent=[x for x in training if e["step"]-19<=x["step"]<=e["step"]]
    matches.append({
       "step":e["step"],"tokens":tokens,"eval_tokens":valid,
       "independent_qk_nll":e["validation_nll"],"a0_nll":base["lm_loss"],
       "difference":e["validation_nll"]-base["lm_loss"],
       "tokens_per_second":statistics.median(x["tokens_per_second"] for x in recent) if recent else None,
       "peak_reserved_gib":max((x["peak_reserved_gib"] for x in recent),default=None),
       "feature_bin_differences":[float(x["nll"]-y["nll"])
           for x,y in zip(e.get("bins",[]),base.get("bins",[]))
           if x["bin"]==y["bin"] and x["occurrences"]==y["occurrences"] and x["nll"] is not None and y["nll"] is not None],
    })
if matches:
    with (r/"a0_paired_validation.csv").open("w") as fp:
        w=csv.DictWriter(fp,fieldnames=list(matches[0]))
        w.writeheader()
        w.writerows(matches)
extract=[(row["step"],row["module"],row["q"]) for row in history if row["event"]=="rankone_extraction"]
summary={"latest_train":latest.get("train"),"latest_eval":matches[-1] if matches else None,
         "expert_load":latest.get("expert_load"),"extraction_events":extract}
(r/"a0_comparison_snapshot.json").write_text(json.dumps(summary,indent=2)+"\n")
print(json.dumps(summary,indent=2))
