"""Materialize a dependency only after its required execution files exist."""
import argparse
import json
from pathlib import Path
from dispatch_e04 import RUN,worker

SEEDS=(17,29,43)
MICRO=("G1","G2","G3","G4","G5gate","G6oracle","G6gate","G1plain")
QDIR=RUN/"results/qwen"
MDIR=RUN/"results/micro"
REC=RUN/"receipts"

def put(name,args):
    if not (RUN/"queue"/(name+".task")).exists():
        worker.enqueue(name,["python","-u",*args]);print(name,flush=True)

def sync():
    if (REC/"data_course_ready.json").exists() and (REC/"new_inputs_strict.json").exists():
        for s in SEEDS:put(f"00-q-course-{s}",["qwen_e04.py","--stage","course","--seed",str(s)])
    if (REC/"qwen_repair_ready").exists():
        for s in SEEDS:
            if (QDIR/f"course_{s}/course_step_250.pt").exists():
                put(f"01-q-repair-{s}",["qwen_e04.py","--stage","repair","--seed",str(s)])
    # Results from the exploratory courses cannot pass the gate for a subset of seeds.
    if (QDIR/"qualified_courses.json").exists() and (REC/"qwen_fit_ready").exists():
        for s in SEEDS:put(f"02-q-fit-{s}",["qwen_e04.py","--stage","fit","--seed",str(s)])
    if (REC/"qwen_test_ready").exists() and (QDIR/"selection.json").exists():
        for s in SEEDS:put(f"03-q-test-{s}",["qwen_e04.py","--stage","test","--seed",str(s)])
    if not (REC/"micro_ready").exists():return
    for k,arm in enumerate(MICRO):
        for seed in SEEDS:
            if arm=="G1plain" and not (MDIR/f"G1_{seed}/fork_0200.pt").exists():continue
            donor={"G6oracle":"G4","G6gate":"G5gate"}.get(arm)
            if donor and not (MDIR/f"{donor}_{seed}/complete.json").exists():continue
            # Running G1_17 first lets all other arms share the same calibration decision.
            if not (seed==17 and arm=="G1") and not (REC/"micro_full_grid_ready").exists():continue
            put(f"{10+k:02d}-micro-{arm}-{seed}",["micro_run.py","--arm",arm,"--seed",str(seed)])

    bound=RUN/'results/micro_pilot'
    pilot=bound/'G2bind_17/complete.json'
    if not (REC/'micro_binding_grid_ready').exists() or not pilot.exists():return
    evidence=json.loads(pilot.read_text())
    if not evidence['gate'] or min(evidence['validation_high']['dual'],evidence['test_high']['dual'])<.8:
        raise RuntimeError('Binding curriculum did not pass the independent retrieval gate')
    for k,arm in enumerate(MICRO[:-1]):
        for seed in SEEDS:
            if (arm,seed)==('G2',17):continue
            donor={'G6oracle':'G4','G6gate':'G5gate'}.get(arm)
            if donor and not (bound/f'{donor}bind_{seed}/complete.json').exists():continue
            put(f'{20+k:02d}-micro-bind-{arm}-{seed}',['micro_bind_run.py','--arm',arm,'--seed',str(seed)])

if __name__=='__main__':sync()
