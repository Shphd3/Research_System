"""Thin launcher for the original Oracle engine with a frozen shuffled leaf map."""
import argparse
import os
from pathlib import Path

import numpy as np
import torch

import train_run
from teacher import OnlineTeacher

OUT = Path("/data/250010109/MoE_Router/experiments/1130_hd4_causal_followup")


class ShuffledTeacher(OnlineTeacher):
    def __init__(self):
        super().__init__()
        with np.load(OUT/"teacher_map_shuffled.npz") as leaf_map:
            leaves = torch.as_tensor(leaf_map["leaf"],device="cuda")
            if not torch.equal(torch.as_tensor(leaf_map["weight"],device="cuda"),self.tree["weight"]):
                raise ValueError("Frozen IDF weights changed")
            self.tree["leaf"] = leaves


def require_5090_rank(world):
    device = torch.cuda.get_device_properties(torch.cuda.current_device())
    if (os.environ.get("RESOURCE_PROFILE") != "5090-4-spot" or world != 4
            or "5090" not in device.name or (device.major,device.minor) != (12,0)
            or device.total_memory <= 30*2**30):
        raise RuntimeError(f"Expected a four-rank RTX 5090 Spot run, got world={world}, device={device}")


def adapt_oracle_source(source):
    hardware_guard = "    assert world==4 and 'H100' in torch.cuda.get_device_name()"
    if source.count(hardware_guard) != 1:
        raise ValueError("Original runner GPU guard drifted")
    source = source.replace(hardware_guard, "    require_5090_rank(world)")
    needle = '            print(arm,step,tokens,round(loss,4),round(rec["tokens_per_second"]),flush=True)'
    needle = needle.replace('"tokens_per_second"',"'tokens_per_second'")
    telemetry = """            for tag,value,at in (
                ('updates/learning_rate',sched.get_last_lr()[0],step),
                ('progress/tokens_seen',tokens,step),
                ('progress/optimizer_step',step,tokens),
                ('progress/effective_tokens_per_update',nt,step)):
                tb.add_scalar(tag,value,at)
"""
    if source.count(needle) != 1:
        raise ValueError("Original runner drifted")
    source = source.replace(needle,telemetry+needle)
    return source.replace("50_000_000_000", "500_000_000")


def run(stage,stop):
    original = train_run.P
    source = adapt_oracle_source((original/"train_run.py").read_text())
    env = {"__file__":str(original/"train_run.py"),"__name__":"frozen_oracle_engine",
           "require_5090_rank":require_5090_rank}
    exec(compile(source,str(original/"train_run.py"),"exec"),env)
    milestones = [62_652_416,250_000_000,500_000_000]
    env.update(P=OUT,MILE=milestones,OnlineTeacher=ShuffledTeacher)
    env["run"](train_run.ORACLE,stage,stop)


if __name__=="__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("stage",choices=("smoke","formal"))
    parser.add_argument("stop",type=int)
    args = parser.parse_args()
    run(args.stage,args.stop)
