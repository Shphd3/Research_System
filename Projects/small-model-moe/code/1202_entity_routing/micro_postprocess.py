"""Consume completed GPU records and run final diagnostics on CPU only."""
import argparse
from itertools import product
import subprocess
import sys
import time
from pathlib import Path

from data_panel import ROOT

CODE=Path(__file__).resolve().parent
RUN=ROOT.parent/"results"/"micro"
SEEDS=(17,29,43)
ARMS=("G1","G2","G3","G4","G4free","G5gate","G5cluster","G6gate","G6cluster","G6oracle")


def ready(arm,seed):
    return (RUN/f"{arm}_{seed}"/"complete.json").is_file()


def perform(script,*flags):
    subprocess.run([sys.executable,"-u",str(CODE/script),*map(str,flags)],check=True)


def run(watch):
    previous=set()
    while True:
        for arm,seed in product(("G2","G4"),SEEDS):
            case=RUN/f"{arm}_{seed}"/"readout_patch_128"/"receipt.json"
            if ready(arm,seed) and not case.is_file():
                perform("micro_evidence_patch.py","run","--arm",arm,"--seed",seed,"--device","cpu","--threads",4)
                perform("micro_evidence_patch.py","summarize")
        current={arm for arm in ARMS if all(ready(arm,s) for s in SEEDS)}
        if current and current!=previous:
            perform("micro_summary.py")
            perform("micro_geometry_results.py","--endpoints")
            perform("micro_cases.py")
            previous=current
        if len(current)==len(ARMS):
            for s in SEEDS:
                perform("micro_cases.py","--same-dossier","--seed",s,"--threads",4)
            perform("micro_evidence_patch.py","summarize")
            return
        if not watch:return
        time.sleep(20)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--watch",action="store_true")
    run(p.parse_args().watch)
