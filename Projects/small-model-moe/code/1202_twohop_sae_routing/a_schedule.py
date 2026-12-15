"""CPU controller for staged A1 confirmations and gate-dependent worker submissions."""
import json
import sys
import time
from pathlib import Path
from dispatch import enqueue, QUEUE, ROOT, CODE

OUT=ROOT/"A"
ARMS=("native","spectral","spectral_gamma","random_split","random_split_gamma","oracle","readout","random")
SEEDS=(17,29,43)

def loop():
    from a_stage2 import gate_status
    while True:
        d=gate_status()
        if not d:
            time.sleep(10);continue
        mode=d["mode"]
        if not d["complete"]:
            for seed in (29,43):
                enqueue(f"03-a-{mode}-{seed}",["python","a_curriculum.py","--mode",mode,"--seed",str(seed)])
            time.sleep(15)
            continue
        if d["passed"]:
            tasks=[(f"27-a2-{arm}-{s}",["python","a_stage2.py","--arm",arm,"--seed",str(s),"--protocol","suffix"]) for s in SEEDS for arm in ARMS]
        else:
            tasks=[(f"24-a1-audit-{s}",["python","a_distance.py","--seed",str(s)]) for s in SEEDS]
        for name,args in tasks:enqueue(name,args)
        print(json.dumps(d), flush=True)
        return

if __name__=="__main__":loop()
