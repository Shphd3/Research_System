set -euo pipefail
cd /data/250010109/Research_System
source Projects/small-model-moe/code/1214_v5_bridge/env.sh
part=$1
shift
bash "$SRC/check_inputs.sh" "$part"
python tools/check_assets.py --strict --asset dclm_pair_v1 --asset data_e05_lexical_repeat_20261214 --output "$WORK/inputs/$part-flow.json"
nvidia-smi --query-gpu=name,memory.total,uuid --format=csv
failed=0
for model in "$@";do
 if ! python "$SRC/replay.py" "$model" "$part";then echo "REPLAY FAILURE $model";failed=1;fi
done
exit $failed
