set -eu
Z=.research/runtime/1221_semantic
R=/data/250010109/MoE_Router/experiments
python - <<'PY'
from pathlib import Path
import json
d=Path('.research/runtime')
rows=[]
for f in ['1221_read8v7/assets.json','1220_policy/weights.json']:
 for a in json.loads((d/f).read_text())['assets']:
  if a['id'].endswith('006000'):
   rows.append(a)
   b=json.loads(json.dumps(a).replace('006000','003000').replace('6000','3000'))
   rows.append(b)
  elif a['id']=='read8_math' or a['id'].endswith('_030518'):rows.append(a)
assert len(rows)==13
(d/'1221_semantic/assets.json').write_text(json.dumps(dict(schema_version=1,projects=[],assets=rows),indent=2))
PY
python tools/check_assets.py --strict --catalog "$Z/assets.json" $(python -c 'import json;print(" ".join("--asset "+a["id"] for a in json.load(open(".research/runtime/1221_semantic/assets.json"))["assets"]))')
python tools/check_assets.py --strict --catalog "$R/1219_loop/hrj_all_v2.catalog.json" --asset hrj_gpt2_tokenizer_1219
python -c 'import json;print("\n".join(a["locations"][0]["path"] for a in json.load(open(".research/runtime/1221_semantic/assets.json"))["assets"]))' | xargs sha256sum >$Z/input.sha256
sha256sum "$R"/1219_loop/hrj/gpt2-tokenizer.json >>$Z/input.sha256
