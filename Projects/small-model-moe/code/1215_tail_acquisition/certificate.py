"""Record only the actual execution evidenced by the remote job."""
from datetime import datetime
from pathlib import Path
import sys,json
d=Path(sys.argv[1])
r=d.parent
receipt,=(r/'acp_receipts').glob('submit-acq3-1215-'+d.name+'-*.json')
pod,=(r/'acp_receipts/pod').glob('acq3-1215-'+d.name+'-*.log')
obj=json.loads(receipt.read_text())
reg=r/'registered'/d.name
platform=json.loads((reg/'current.json').read_text())
assert platform['state']=='SUCCEEDED' and platform['display_name']==obj['job_name']
assert platform['name'] in obj['raw_output'] and (d/'DONE').read_text().strip() in pod.read_text()
assert 'smoke PASS cuda' in (d/'smoke.log').read_text()
dt=lambda k:datetime.fromisoformat(platform[k].replace('Z','+00:00'))
audit=json.loads((r/('checked-'+d.name+'.json')).read_text())
scope='Development only. No confirmation or selective updates.' if audit['selection'] is None else 'Development and independent confirmation. E04 is a separate experiment.'
runtime=(d/'smoke.log').read_text().splitlines()[0]
lines=[f"# Execution certificate · {platform['name']}",'',
       'Owner  research/small-model-moe/main/experiments/12_attention_update_allocation/E03_acquisition/protocol.md',
       '',scope,'',f"Platform {platform['state']} · UTC {platform['create_time']} / {platform['start_time']} / {platform['complete_time']}",
       f"Elapsed from start to completion {(dt('complete_time')-dt('start_time')).total_seconds():.0f} s. Peak allocated GPU memory was not logged.",
       '',f'Original receipt {receipt}',f'Mounted log {pod}',f'Run root {d}',
       f'Source {reg}/code.sha256',f'Environment and exact invocation {reg}/plan.txt',
       '','```json',json.dumps(obj['resolved_tuple'],indent=2),'```','',
       'Actual devices and dependencies','```',(d/'devices.csv').read_text().strip(),runtime,'```',
       'Mounted CUDA 12.8 torch dependency and runtime.tar take precedence over base image defaults.',
       'Up to four workers. Independent per-target full models. One example, then 3 batches of 13 in A and B. C skips the three. No accumulation across steps. FP32 mean full-vocabulary NTP. AdamW warmup, then stateless SGD for all parameters.',
       'TensorBoard per trajectory. Two saved states, warm parent and fixed streams. Independent readback and scope below.',
       '```json',json.dumps(audit,indent=2),'```',
       'Preflight via approved scope, strict parent check, frozen identities, dry run, remote smoke and recovery. Same conversation monitored to terminal status.']
(r/'acp_receipts'/(d.name+'-certificate.md')).write_text('\n'.join(lines)+'\n')
print(lines[6],lines[7])
