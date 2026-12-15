"""Record traceable inputs separately from generated outputs."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import platform
import numpy as np
from inputs import BASE, BINS, DATA, EXP, ORACLE, OUT, SEED, TEACHER_BUILD, TREE, UNIGRAM, digest

EARLY = Path(__file__).resolve().parents[4]/'daily_research_reports/1128/a0_oracle_hd4t/source/1127_hier_teacher_50b/progress_1128/oracle_a0_3b'
E16 = EXP/'20260903_a15_13_e16_dclm_final_layer_sae/runs/full-20260903T150734Z/sae_full_final.pt'


def sha_file(destination, items):
    def row(p):
        return f'{digest(p)}  {p}'
    with ThreadPoolExecutor(max_workers=3) as pool:
        lines = list(pool.map(row, sorted(set(items))))
    destination.write_text('\n'.join(lines)+'\n')


def record_inputs(out):
    items = [BINS, DATA/'DEV_tokens.npy',DATA/'EVAL_tokens.npy',DATA/'split.json',
             UNIGRAM, UNIGRAM.with_suffix('.json'), TEACHER_BUILD, E16,
             EXP.parent.parent/'model_cache/Qwen3-0.6B-Base-official/tokenizer.json',
             ORACLE/'runtime/identity.sha256',ORACLE/'runtime/sae/layer23.sae.pt',
             ORACLE/'runtime/model/model.safetensors-00001-of-00001.safetensors',
             ORACLE/'runtime/model/tokenizer.json',ORACLE/'teacher_map.npz',
             ORACLE/'teacher.py',ORACLE/'tree.py',ORACLE/'hd4_model.py',ORACLE/'hier_model.py',
             BASE/'moe_baseline/model.py',EARLY/'train.csv',EARLY/'replay.py']
    items.extend((TREE/'shards').glob('*.npz'))
    sha_file(out/'frozen_inputs.sha256',items)


def record_outputs(out):
    checkpoints = json.loads((out/'checkpoints.json').read_text())
    with (out/'probe_validation.csv').open('w') as handle:
        w = csv.DictWriter(handle,fieldnames=('model','tokens','step','checkpoint_available',
            'probe_available','archived_nll','native_mean_gap','max_relative_expert_sum_error'))
        w.writeheader()
        for row in checkpoints:
            probe = out/f'{row["tag"]}_EVAL.npz'
            measured = {}
            if probe.is_file():
                with np.load(probe) as f:
                    measured['max_relative_expert_sum_error'] = max(float(f[f'L{i}_error'].max()) for i in range(4,8))
                    if 'native_NLL_mean_gap' in f.files:
                        measured['native_mean_gap'] = float(f['native_NLL_mean_gap'])
            w.writerow(dict(model=row['model'],tokens=row['tokens'],step=row['step'],
                checkpoint_available=row['available'],probe_available=probe.is_file(),
                archived_nll=bool(row['loss']),**measured))
    src = Path(__file__).resolve().parent
    items = list(src.glob('*.py'))+[src/'dashboard.html',src/'README.md']
    items += [p for p in out.iterdir() if p.suffix in ('.png','.pdf','.html','.csv','.md')
              or p.name in ('checkpoints.json','coverage_definition.json','sae_monitor_feature_panel.json',
                            'e16_dev_frequency.npy','e16_eval_document_frequency.npy','probe_validation.csv')]
    sha_file(out/'outputs_and_source.sha256',items)
    (out/'analysis_environment.json').write_text(json.dumps({
        'python':platform.python_version(),'numpy':np.__version__,'seed':SEED,'bootstrap_draws':1000,
        'scope':'read-only checkpoint replay','run_id':out.name},indent=2)+'\n')


if __name__=='__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--out',type=Path,default=OUT)
    parser.add_argument('--part',choices=('inputs','outputs'),required=True)
    args=parser.parse_args()
    (record_inputs if args.part=='inputs' else record_outputs)(args.out)
