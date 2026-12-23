set -e
source Projects/small-model-moe/code/1223_common_update/env.sh
python "$XX/depthfig22.py"
for x in "$XR"/*.svg; do python .agents/skills/visual-research-explanation/scripts/paperdraw.py screen "$x"; done
