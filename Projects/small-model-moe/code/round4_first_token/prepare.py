import csv, hashlib, json, sys
from pathlib import Path
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'round1_long_range'))
ROOT=Path('/data/250010109/MoE_Router/experiments/1130_long_range_reasoning')
OUT=ROOT/'round4_first_token_mechanism'
MODELS={'qwen06':13,'qwen35':12}
SOURCES={'proofwriter':ROOT/'round1_data/proofwriter/panel.jsonl','openthoughts':ROOT/'round1_openthoughts/panel.jsonl'}
def lines(p):return [json.loads(l) for l in p.read_text().splitlines()]
def sha(p):
    h=hashlib.sha256()
    with p.open('rb') as f:
        for chunk in iter(lambda:f.read(1<<20),b''):h.update(chunk)
    return h.hexdigest()
def inputs():
    items=list(SOURCES.values())+[ROOT/'round1_representations/pca_position_audit.csv']
    for s in SOURCES:
        for m,l in MODELS.items():
            pre=ROOT/'round1_runs'/s/m
            items.extend([pre/f'L{l:02}.npz',pre/'token_alignment.jsonl'])
    return items
def catalog():
    rec=dict(id='e04_round1_frozen_activations_and_panels',category='representation',title_cn='Round 1 发现集原始 PCA 拟合张量、位置及面板',kind='frozen_activations',payload_status='SOURCE_FILES_PRESENT',storage_owner='MoE_Router',locations=[dict(path=str(p),role='primary',required=True,expected='file') for p in inputs()])
    (OUT/'fit_asset_catalog.json').write_text(json.dumps(dict(schema_version=1,projects=[],assets=[rec]),ensure_ascii=False))
def fit():
    from representation_analysis import conditions
    audit=list(csv.DictReader((ROOT/'round1_representations/pca_position_audit.csv').open()))
    checks=[]
    for s in SOURCES:
        for m,l in MODELS.items():
            pre=ROOT/'round1_runs'/s/m;align=lines(pre/'token_alignment.jsonl')
            mask=np.concatenate([np.arange(min(r['tokens'],128))==0 for r in align if r['split']=='discovery'])
            x=np.load(pre/f'L{l:02}.npz')['pca_fit']
            mu,basis,ev=conditions(x,1130);v=basis['minus_pc1'][0]
            scores=((x-mu)@v).astype(float)**2
            orig=next(r for r in audit if r['dataset']==s and r['model']==m)
            assert abs(ev['1']-float(orig['pc1_explained_variance']))<1e-5
            assert abs(scores[mask].sum()/scores.sum()-float(orig['pc1_energy_at_pos0_share']))<1e-5
            np.savez(OUT/f'{m}_{s}_basis.npz',mean=mu,pc=v)
            checks.append(dict(model=m,corpus=s,explained=ev['1'],share=scores[mask].sum()/scores.sum(),first_energy=float(np.median(scores[mask])),later_energy=float(np.median(scores[~mask])),position_zero_ids=sorted({r['token_ids'][0] for r in align if r['split']=='discovery'})))
    (OUT/'pca_replay.json').write_text(json.dumps(checks,indent=2))
    (OUT/'input_hashes.json').write_text(json.dumps({str(p):sha(p) for p in inputs()},indent=2))
if __name__=='__main__':catalog() if sys.argv[1]=='catalog' else fit()
