import struct,re
from PIL import Image
from data import *
def run():
    proof=content(OUT/'proof_panel.jsonl');natural=content(OUT/'natural_panel.jsonl')
    assert len(proof)==len({r['doc'] for r in proof})==60 and Counter(r['group'] for r in proof)=={'wrong':30,'correct':30}
    assert all(len({r['depth'] for r in proof if r['matched_pair']==j})==1 for j in range(30))
    assert len(natural)==len({r['family'] for r in natural})==30
    audit=json.loads((OUT/'lexical_audit.json').read_text())
    assert audit['passed']==90 and audit['historical_lexical']==22
    tok=encode_all()
    for r in proof+natural:assert r['audit']==globals()['audit'](r,tok)
    assert len(content(OUT/'proof_certificates.jsonl'))==60
    with (OUT/'published_natural_oracles.csv').open() as f:assert len(list(csv.DictReader(f)))==30
    scans={}
    for m in BASE:
        rows=content(OUT/f'proof_{m}_trace.jsonl');nheads=448 if m=='qwen06' else 48
        assert all(sum(k.startswith('h_') for k in r['jobs'])==nheads for r in rows)
        for src,n in [('proof',60),('history',23),('natural',30)]:
            data=content(OUT/f'{src}_{m}_follow.jsonl');assert len(data)==len({r['id'] for r in data})==n
        h=content(OUT/f'history_{m}_trace.jsonl'); assert len(h)==48
        nlayer=len(rows[0]['trace'])
        checks=[r for r in h if r['group']=='wrong']+rows
        assert all(sum(k.startswith('patch_') for k in r['jobs'])==2*nlayer and sum(k.startswith('random_') for k in r['jobs'])==2*nlayer for r in checks)
        matched=content(OUT/f'matched_fp32_{m}.jsonl')+content(OUT/f'matched_rescue_{m}.jsonl')
        assert len(matched)==173 and max(abs(x-y) for r in matched for x,y in zip(r['jobs']['identity'],r['base']))<1e-6
        scans[m]=dict(heads=nheads,layers=nlayer,new_proof=60,history_errors=23,natural=30,identity_matched_max=0)
    manifest={}
    for prefix in ('fig1_lexical_vs_nonlexical_heads','fig2_layerwise_attn_mlp_trace','fig3_downstream_rescue_and_ot'):
        png,pdf=[OUT/(prefix+ext) for ext in ('.png','.pdf')]
        with Image.open(png) as im:assert min(im.info['dpi'])>299.9 and min(im.size)>1000
        assert pdf.read_bytes().startswith(b'%PDF-')
    for path in [OUT/'round3_report.md',OUT/'round3_casebook.md']:
        md=path.read_text()
        for ref in re.findall(r'\]\(([^)]+)\)',md):assert (path.parent/ref).exists(),ref
    assert len(re.findall(r'(?m)^## [0-9]+\.',(OUT/'round3_casebook.md').read_text()))==9
    for path in sorted(OUT.iterdir()):
        if path.is_file() and path.suffix in ('.csv','.md','.png','.pdf','.json','.jsonl','.npz') and path.name not in ('execution_checks.json','output_sha256.json'):
            manifest[path.name]=dict(bytes=path.stat().st_size,sha256=sha(path))
    (OUT/'output_sha256.json').write_text(json.dumps(manifest,indent=2))
    (OUT/'execution_checks.json').write_text(json.dumps(dict(frozen=True,training_steps=0,bootstrap_family_draws=1000,proof_passed=60,natural_passed=30,models=scans,casebook=9,figures=3,formats=['300dpi PNG','vector PDF'],code_sha256={p.name:sha(p) for p in HERE.iterdir() if p.is_file()},output_count=len(manifest)),indent=2))
if __name__=='__main__':run()
