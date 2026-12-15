set -euo pipefail
cd /data/250010109/Research_System
source Projects/small-model-moe/code/1214_v5_bridge/env.sh
part=$1
shift
bash "$SRC/check_inputs.sh" "$part"
nvidia-smi --query-gpu=name,memory.total,uuid --format=csv
failed=0
for model in "$@";do
 if ! python "$SRC/static.py" "$model" "$part";then echo "STATIC FAILURE $model";failed=1;fi
done
exit $failed
