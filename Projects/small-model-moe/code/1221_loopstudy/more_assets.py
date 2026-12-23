from pathlib import Path
import json,sys,subprocess
z=Path(sys.argv[1])
step=int(sys.argv[2])
name=z/f'assets_{step}.json'
rows=[]
for a in json.loads((z/'assets.json').read_text())['assets']:
 if a['id'].endswith('006000'):
  b=json.loads(json.dumps(a).replace('006000',f'{step:06d}').replace('6000',str(step)))
  assert b['identity']['step']==step
  rows.append(b)
assert len(rows)==5
name.write_text(json.dumps(dict(schema_version=1,projects=[],assets=rows),indent=2))
subprocess.run(['python','tools/check_assets.py','--strict','--catalog',str(name)]+sum([['--asset',a['id']] for a in rows],[]),check=True)
