#!/usr/bin/env bash
# Read current state, the most recent admission receipt, and recent training logs.
set -u
cd "$(dirname "${BASH_SOURCE[0]}")" || exit 1
root=/data/250010109/MoE_Router/experiments/1202_a0_mid_split
r="$root/receipts"
if ! python status_reserved.py; then
    python - "$r" <<'PY'
import json,sys
from pathlib import Path
r=Path(sys.argv[1])
files=sorted(r.glob('submit-e05-a0-mid-split-qo-s17-full-*.json'))
if not files: files=sorted(r.glob('admission_attempts/*/submit-*.json'))
if files:
    d=json.loads(files[-1].read_text())
    print(d['submitted_at'], d['status'],d['raw_output'])
for p in ('monitor_final.json','last_platform_snapshot.json'):
    if (r/p).exists():print((r/p).read_text())
PY
fi
if [[ -f "$root/runs/formal/history.jsonl" ]]; then
    tail -20 "$root/runs/formal/history.jsonl"
fi
shopt -s nullglob
logs=("$r"/pod/*.log)
if ((${#logs[@]})); then tail -20 "${logs[-1]}"; fi
