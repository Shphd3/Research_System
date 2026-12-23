set -eu
source Projects/small-model-moe/code/1223_semantic_write/env.sh
python -u "$SX/extract21.py" base,full:100+250+500+1000 > "$SJ/extract02.log" 2>&1
python -u "$SX/runner21.py" base,full:100+250+500+1000+3000 questions:nocue,questions:code,questions:shuffle > "$SJ/p0c.log" 2>&1
python -u "$SX/behavior21.py" > "$SJ/p0cstats.log" 2>&1
