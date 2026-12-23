set -e
source Projects/small-model-moe/code/1222_stage_write/env.sh
export TW_FIG="$PWD/daily_research_reports/1222/stage_write"
python "$SW_CODE/fig19.py"
for name in stages age pairs; do
 python .agents/skills/visual-research-explanation/scripts/paperdraw.py screen "$TW_FIG/$name.svg" --pixels 990
done
