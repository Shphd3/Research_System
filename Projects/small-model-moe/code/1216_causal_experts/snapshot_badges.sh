#!/usr/bin/env bash
# Do not reread the live checkout between worlds.
set -euo pipefail
cd "$(dirname "$0")"
home=/data/250010109/MoE_Router/experiments/1216_causal_experts
tag=$1; first=$2; epochs=$3; shift 3
[[ "$tag" =~ ^s[[:digit:]]+[[:alpha:]]*$ && "$first" =~ ^[1-9][0-9]*$ && "$epochs" =~ ^[12]$ ]]
export SYNTH_DATA="${BADGE_PREFIX:-corpus_badge}$first"
[[ "$SYNTH_DATA" = "corpus_badge$first" || "$SYNTH_DATA" = "corpus_rare32w$first" ]]
smoke="${tag}smoke${SMOKE_SUFFIX:-}"
[[ "$smoke" =~ ^s[[:digit:]]+[[:alpha:]]+$ ]]
python -m pytest -q test*.py
bash local.sh "$smoke" --smoke --batch 64 --epochs 1 --seeds "$((2000+first))" --arms "$@" >"$home/$smoke.log" 2>&1
python registry.py "$smoke"
python -u - "$tag" "$first" "$epochs" "${WORLD_COUNT:-8}" "$smoke" <<'PY'
from continue_local import relaunch,ROOT,sha,shutil,shlex,sp,sys,save
tag=sys.argv[1];first=int(sys.argv[2]);epochs=sys.argv[3]
base=ROOT/sys.argv[5]
seed=f'{tag}_w{first}'
d=ROOT/seed
d.mkdir()
shutil.copytree(base/'src',d/'src')
argv=shlex.split((d/'src/argv.txt').read_text())
assert argv[3]==str(base) and argv[2] in (f'corpus_badge{first}',f'corpus_rare32w{first}')
argv[3]=str(d);argv.remove('--smoke');argv[argv.index('--epochs')+1]=epochs
(d/'src/argv.txt').write_text(shlex.join(argv)+'\n')
sp.run(['bash','-ec','sha256sum -- *.py *.sh *.md *.txt > code.sha256'],cwd=d/'src',check=True)
save(d/'continuation.json',dict(source=base.name,sha=sha(base/'src/code.sha256'),changed=['output','smoke','epochs']))
count=int(sys.argv[4]);assert 1<=count<=8
for w in range(first,first+count):
    relaunch(f'{tag}_w{w}','eval',seed if w>first else None,w)
PY
