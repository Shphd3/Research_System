set -eu
source Projects/small-model-moe/code/1223_semantic_write/env.sh
python -u "$SX/recheck21.py" full:3000,base:61036 > "$SJ/recheck01.log" 2>&1
python -u "$SX/slot21.py" base:61036,full:3000 > "$SJ/slot01.log" 2>&1
python -u "$SX/slotstats.py" > "$SJ/slotstat01.log" 2>&1
python -u "$SX/contrast21.py" base:61036+6000+1000+15259,full:3000 both > "$SJ/contrast01.log" 2>&1
