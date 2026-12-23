set -e
source Projects/small-model-moe/code/1223_write_mechanism/env.sh
for name in "$@";do python .agents/skills/visual-research-explanation/scripts/paperdraw.py screen "$WD/$name.svg";done
