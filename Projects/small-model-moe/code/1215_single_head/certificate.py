"""Certificate of the actual ACP attempt, from a terminal platform description."""
from datetime import datetime
from pathlib import Path
import json
import sys

d=Path(sys.argv[1])
a=d.name
root=d.parent
receipts=root/'acp_receipts'
receipt,=receipts.glob('submit-shead1215-'+a+'-*.json')
pod,=(receipts/'pod').glob('shead1215-'+a+'-*.log')
obj=json.loads(receipt.read_text())
terminal=json.loads((root/'registered'/a/'current.json').read_text())
assert terminal['state']=='SUCCEEDED' and terminal['display_name']==obj['job_name']
assert (d/'DONE').exists() and (d/'DONE').read_text().strip() in pod.read_text()
assert 'smoke PASS cuda' in (d/'smoke.log').read_text()
dt=lambda k:datetime.fromisoformat(terminal[k].replace('Z','+00:00'))
config=obj['resolved_tuple']
print(terminal['name'],(dt('complete_time')-dt('start_time')).total_seconds())
lines=[f"# Execution certificate · {terminal['name']}",'',
       'Owner  research/small-model-moe/main/experiments/12_attention_update_allocation/E02_single_head/protocol.md',
       '','Scope  '+('Mixed checkpoint, development calibration, paired gradient diagnostics. No confirmation worlds.' if a=='r1' else 'dev_extension.md. Same four development worlds. No confirmatory test.'),
       '',f"Platform {terminal['state']} · UTC {terminal['create_time']} / {terminal['start_time']} / {terminal['complete_time']}",
       '',f'Original receipt {receipt}',f'Mounted log {pod}',f'Run root {d}',
       f'Source {root}/registered/{a}/code.sha256',f'Environment and exact invocation {root}/registered/{a}/plan.txt',
       '','```json',json.dumps(config,indent=2),'```','',
       'Actual devices and dependencies','```',(d/'devices.csv').read_text().strip(),(d/'smoke.log').read_text().splitlines()[0],'```',
       'Environment restored by job.sh from the mounted cu128 dependency layer and the hash-checked runtime.tar.',
       'Four independent workers, one world per device. Global batch per model 64. Accumulation 1. 896 valid targets per update. FP32 mean full-vocabulary NTP. No auxiliary terms.',
       'TensorBoard directory per arm. Recovered event steps and saved state digests in '+str(root/('checked-'+a+'.json'))+'.',
       'Preflight via frozen identities, dry run, remote smoke and exact optimizer replay. Researcher authorized stages 1 to 3. No treatment of phase 4 or 5.',
       'No platform retry. Same owner monitored this job to completion. CPU engineering import issue documented in the dated log.']
(receipts/(a+'-certificate.md')).write_text('\n'.join(lines)+'\n')
