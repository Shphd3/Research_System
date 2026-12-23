set -eu
source Projects/small-model-moe/code/1223_semantic_write/env.sh
python -u "$SX/extract21.py" base:61036,full:3000 > "$SJ/extract01.log" 2>&1
python -u "$SX/probes21.py" > "$SJ/probes01.log" 2>&1
python -u "$SX/edits21.py" base:61036,full:3000 > "$SJ/edits01.log" 2>&1
