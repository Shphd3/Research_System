set -euo pipefail
cd /data/250010109/Research_System
source Projects/small-model-moe/code/1214_v5_bridge/env.sh
folder=$1;shift
bash "$SRC/check_inputs.sh" "replay-$folder"
python tools/check_assets.py --strict --asset analysis_e05_qkv_bridge_20261214 --output "$WORK/inputs/$folder-static.json"
exitcode=0
for name in "$@"; do
 if ! python "$SRC/visible_masks.py" "$name" "$folder";then echo "failed $name";exitcode=1;fi
done
exit $exitcode
