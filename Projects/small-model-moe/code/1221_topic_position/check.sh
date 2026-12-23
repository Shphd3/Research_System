set -eu
source Projects/small-model-moe/code/1221_topic_position/env.sh
python tools/check_assets.py --strict --catalog .research/runtime/1220_policy/weights.json --asset loop_v6d384c_full_030518 --asset loop_v6d384c_latest_030518 --output "$OUT/v6.access.json"
python tools/check_assets.py --strict --catalog .research/runtime/1220_kv/assets/panels.json --asset kv20_dclm_panels --output "$OUT/dclm.access.json"
python tools/check_assets.py --strict --catalog "$B/hrj_all_v2.catalog.json" --asset hrj_gpt2_tokenizer_1219 --output "$OUT/tok.access.json"
sha256sum "$W"/run_{full,latest}/weights_030518.pt "$TD/fit_384.npy" "$B/hrj/gpt2-tokenizer.json" $C/1221_link/{route,transfer}.py $C/1220_kv/v6score.py $C/1219_loop/model.py $C/1221_semantic/panel.py > "$OUT/input.sha256"
