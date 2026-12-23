set -eu
source Projects/small-model-moe/code/1222_write_timing/env.sh
sha256sum -c "$TW_LOG/before.sha256"
for step in 15259 30518; do
    python -u "$TW_CODE/test18.py" "$step" pilot main confirm
done
