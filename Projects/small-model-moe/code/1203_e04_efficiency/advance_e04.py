"""Advance only verified stage dependencies, without altering a live worker or its resources."""
from pathlib import Path
import json
import os
import subprocess
import sys
import time
import fcntl
from schedule_e04 import RUN, SEEDS, sync, put

CODE=Path(__file__).resolve().parent
Q=RUN/'results/qwen'
B=RUN/'results/micro_pilot'
BL=RUN/'results/micro_blind'
ENV=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='2',PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION='python',
         PYTHONPATH=os.pathsep.join([str(CODE),str(CODE.parent/'1201_spectral_training'),str(CODE.parent/'1202_twohop_sae_routing'),
             '/data/250010109/dependency_packages/hf_transformers_qwen3',os.environ.get('PYTHONPATH','')]))
def launch(args):subprocess.run([sys.executable,'-u',*args],cwd=CODE,env=ENV,check=True)
def advance():
    sync()
    for panel,extra,tag,stats in [(Q,[],'original',RUN/'results'),(RUN/'results/qwen_balanced_people',['--clean'],'clean',RUN/'results/qwen_balanced_people/analysis')]:
        if all((panel/f'confirm_{s}/result.json').exists() for s in SEEDS):
            for s in SEEDS:put(f'06c-wiki-{tag}-{s}',['qwen_retention_frontier.py','--seed',str(s),*extra])
        if all((panel/'retention_frontier'/f'seed_{s}/complete.json').is_file() for s in SEEDS) and not (stats/'retention_frontier_ci.csv').exists():
            stats.mkdir(parents=True,exist_ok=True)
            launch(['qwen_retention_frontier.py',*extra])
    if all((Q/f'fit_{s}/result.json').is_file() for s in SEEDS):
        if not (Q/'selection.json').is_file():launch(['qwen_e04.py','--stage','select'])
        if (Q/'selection.json').is_file():
            (RUN/'receipts/qwen_test_ready').touch();sync()
            if (RUN/'receipts/qwen_refine_ready').is_file():
                for s in SEEDS:put(f'04-q-refine-{s}',['qwen_refine.py','--stage','scan','--seed',str(s)])
    if all((Q/f'refine_{s}/scan_complete.json').is_file() and (Q/f'confirm_{s}/result.json').is_file() for s in SEEDS):
        if not (Q/'refine_candidates.json').is_file():launch(['qwen_refine.py','--stage','plan'])
        for s in SEEDS:put(f'05-q-certify-{s}',['qwen_refine.py','--stage','certify','--seed',str(s)])
    if all((RUN/'queue'/f'05-q-certify-{s}.ok').exists() for s in SEEDS) and not (Q/'refined_summary.json').is_file():
        launch(['qwen_refine.py','--stage','aggregate'])
    person=RUN/'data_qwen_person_audit'
    if (Q/'selection.json').is_file() and (person/'data_manifest.json').is_file() and (RUN/'receipts/person_panel_verified.json').is_file():
        audit=Q/'person_audit'
        if not (audit/'frozen.json').is_file():launch(['qwen_person_audit.py','--stage','freeze'])
        for split,order in [('calibration','03a'),('confirmation','06a')]:
            for seed in SEEDS:
                put(f'{order}-q-person-{split}-{seed}',['qwen_person_audit.py','--stage','score','--split',split,'--seed',str(seed)])
        gate=audit/'person_gate.json'
        if not gate.exists() and all((audit/f'seed_{s}/calibration/step_600'/f'{v}_d0.npz').is_file()
                                     for s in SEEDS for v in ('orig','query_edit','noise_wrong')):
            launch(['qwen_person_audit.py','--stage','gate'])
        clean=RUN/'data_qwen_balanced_people'
        results=RUN/'results/qwen_balanced_people'
        if gate.exists() and json.loads(gate.read_text())['requires_clean_replication'] and (RUN/'receipts/clean_panel_verified.json').is_file():
            opt=['--data-dir',str(clean),'--out-dir',str(results)]
            for s in SEEDS:put(f'03b-clean-course-{s}',['qwen_e04.py','--stage','clean_course','--seed',str(s),*opt])
            done=[results/f'course_clean_{s}/result.json' for s in SEEDS]
            if all(p.is_file() and json.loads(p.read_text())['gate'] for p in done):
                if not (results/'qualified_courses.json').is_file():launch(['qwen_e04.py','--stage','qualify','--version','clean',*opt])
                for s in SEEDS:put(f'03c-clean-fit-{s}',['qwen_e04.py','--stage','fit','--seed',str(s),*opt])
            if all((results/f'fit_{s}/result.json').is_file() for s in SEEDS):
                if not (results/'selection.json').is_file():launch(['qwen_e04.py','--stage','select',*opt])
                for s in SEEDS:put(f'03d-clean-test-{s}',['qwen_e04.py','--stage','test','--seed',str(s),*opt])
        if gate.exists() and not json.loads(gate.read_text())['requires_clean_replication'] and (RUN/'receipts/clean_panel_verified.json').is_file():
            for s in SEEDS:put(f'06b-balanced-transfer-{s}',['qwen_clean_transfer.py','--seed',str(s)])
            transfer=Q/'balanced_transfer'
            if all((transfer/f'seed_{s}/complete.json').is_file() for s in SEEDS) and not (transfer/'transfer_paired.csv').is_file():
                launch(['transfer_e04_stats.py'])
    if len(list(B.glob('*/complete.json')))==21 and (RUN/'data_micro_blind/data_manifest.json').is_file():
        if not (BL/'weights_seal.json').is_file():launch(['micro_blind.py','--seal'])
        for s in SEEDS:put(f'30-micro-blind-{s}',['micro_blind.py','--score-seed',str(s)])
    if all((RUN/'queue'/f'30-micro-blind-{s}.ok').exists() for s in SEEDS) and not (BL/'analysis/paired_endpoint.csv').is_file():
        launch(['micro_blind.py','--aggregate'])
    repair=RUN/'results/micro_gate_repair'
    evidence=[repair/f'fixed_bias_cpu_{s}/policy_gate.json' for s in SEEDS]
    if all(p.is_file() for p in evidence) and any(not json.loads(p.read_text())['bias_only_qualified'] for p in evidence):
        for s in SEEDS:
            put(f'31-micro-normal-gate-{s}',['micro_gate_repair.py','--arm','G5gate','--seed',str(s)])
            if (repair/f'G5gate_{s}/complete.json').is_file():
                put(f'32-micro-normal-control-{s}',['micro_gate_repair.py','--arm','G6gate','--seed',str(s)])
        if all((repair/f'{arm}_{s}/complete.json').is_file() for s in SEEDS for arm in ('G5gate','G6gate')) and not (repair/'paired_ci.csv').is_file():
            launch(['micro_gate_repair.py','--aggregate'])
def watch():
    lock=RUN/'receipts/controller.lock'
    with lock.open('a') as fp:
        fcntl.flock(fp,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while not (RUN/'queue/CLOSE').exists():
            launch(['advance_e04.py'])
            time.sleep(25)
if __name__=='__main__':
    if '--watch' in sys.argv:watch()
    else:advance()
