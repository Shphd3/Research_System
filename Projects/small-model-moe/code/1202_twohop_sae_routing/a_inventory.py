"""Link each successful A1, extra dual and A2 fit to its actual H100 receipt and final checkpoint."""
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
from a_data import OUT
from a_stage2 import SEEDS, ARMS


def digest(p):
    m=hashlib.sha256()
    with p.open('rb') as file:
        for chunk in iter(lambda:file.read(2**20),b''):m.update(chunk)
    return m.hexdigest()


def main():
    q=OUT.parent/'queue'
    ok=[json.loads(p.read_text()) for p in q.glob("*.ok")]
    records=[]
    for folder in [*sorted(OUT.glob('explicit_*')),*sorted(OUT.glob('implicit_*')),
                   *sorted(OUT.glob('dual_*')),*sorted((OUT/'A2_suffix').glob('*'))]:
        if not (folder/'result.json').is_file():continue
        config=json.loads((folder/'config.json').read_text())
        hist=[json.loads(x) for x in (folder/'train.jsonl').read_text().splitlines()]
        if not hist:raise ValueError(folder)
        if not np.isfinite([r['loss'] for r in hist]).all():raise ValueError('nonfinite loss')
        stage2=folder.parent.name=='A2_suffix';seed=config['seed']
        if stage2:
            checkpoint=folder/'resume.pt';script='a_stage2.py';key=['--arm',config['arm']];legacy=False
        else:
            checkpoint=folder/'adapter.pt';legacy=folder.name.startswith('dual_')
            script='a_dual.py' if legacy else 'a_curriculum.py';key=[] if legacy else ['--mode',config['mode']]
        def match(r):
            a=r['argv']
            return script in a and '--seed' in a and a[a.index('--seed')+1]==str(seed) and (not key or (key[0] in a and a[a.index(key[0])+1]==key[1])) and (not stage2 or ('suffix' in a and '--protocol' in a))
        receipt=[r for r in ok if match(r)]
        records.append(dict(run=folder.name,seed=seed,checkpoint=str(checkpoint),
                        sha256=digest(checkpoint),updates=hist[-1]['step'],input_tokens=hist[-1]['input_tokens'],
                        supervised_tokens=hist[-1]['valid_targets'],final_loss=hist[-1]['loss'],minimum_loss=min(r['loss'] for r in hist),
                        n_logged_updates=len(hist),hardware=receipt[0]['inventory'] if receipt else '',
                        job=receipt[0]['host'] if receipt else '',receipt=receipt[0]['task'] if receipt else ''))
    with (OUT/'training_inventory.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(records[0]));w.writeheader();w.writerows(records)
    return records


if __name__=='__main__':main()
