"""Finalize each Qwen panel as soon as its prespecified confirmatory views exist."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from advance_e04 import CODE, ENV, RUN, SEEDS

def run_one(args,env):
    subprocess.run([sys.executable,'-u',*args],cwd=CODE,env=env,check=True)

def process(name,clean):
    folder=RUN/'results'/name
    dest=folder/'analysis' if clean else RUN/'results'
    cert=folder/'analysis_finished.json'
    if cert.exists():return True
    if not all((folder/f'confirm_{s}/result.json').is_file() and (folder/f'budget_{s}/result.json').is_file() for s in SEEDS):return False
    env={**ENV,'E04_ANALYSIS_QWEN':str(folder),'E04_ANALYSIS_DEST':str(dest)}
    args=[]
    if clean:args=['--data-dir',str(RUN/'data_qwen_balanced_people'),'--out-dir',str(folder)]
    if not (folder/'checkpoint_metrics.csv').is_file():run_one(['qwen_e04.py','--stage','aggregate',*args],env)
    for script in ['paired_efficiency.py','qwen_endpoint_e04.py','budget_e04_table.py']:
        run_one([script],env)
    if clean:run_one(['world_costs_e04.py'],env)
    else:
        run_one(['casebook_e04.py'],env)
        for key in ('one','two'):run_one(['figures_e04.py','--figure',key],env)
    cert.write_text(json.dumps(dict(precision='full vocabulary in FP32',seeds=SEEDS,paired_draws=1000,results=str(dest)))+'\n')
    return True

def main():
    root=RUN/'results/qwen';extra=root/'person_audit'
    while not (RUN/'queue/CLOSE').exists():
        primary=process('qwen',False)
        if (root/'refined_summary.json').is_file() and not (RUN/'results/qwen_refined_ratios.csv').is_file():
            run_one(['refined_costs_e04.py'],ENV)
        gate=extra/'person_gate.json'
        if gate.is_file() and json.loads(gate.read_text())['requires_clean_replication']:
            process('qwen_balanced_people',True)
        if primary and (RUN/'results/qwen_refined_ratios.csv').exists() and gate.is_file():
            if not json.loads(gate.read_text())['requires_clean_replication'] or (RUN/'results/qwen_balanced_people/analysis_finished.json').is_file():return
        time.sleep(40)

if __name__=='__main__':main()
