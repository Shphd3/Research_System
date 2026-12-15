#!/usr/bin/env bash
# One independent process per GPU. A failed arm never triggers an automatic replacement.
set -euo pipefail
cd "$(dirname "$0")"
export SOURCE=$PWD ROOT=/data/250010109/MoE_Router/experiments/1215_attention_update_allocation
export STAGE=$1 ATTEMPT=$2
export OUT="$ROOT/$STAGE-$ATTEMPT"
mkdir "$OUT"
sha256sum --check --status code.sha256
(cd "$ROOT/inputs"; sha256sum --check --status identity.sha256)
nvidia-smi --query-gpu=index,name,uuid,driver_version,memory.total --format=csv | tee "$OUT/devices.csv"
[[ $(grep -c 5090 "$OUT/devices.csv") == 4 ]]
envdir=$(mktemp -d /tmp/a12-XXXXXXXX)
tar -xf "$ROOT/env/runtime.tar" -C "$envdir"
export PYTHONPATH="/data/250010109/dependency_packages/dense_baseline_torch280_cu128_py310/site-packages:$envdir"
export PYTHONDONTWRITEBYTECODE=1 PROTOCOL_BUFFERS_PYTHON_IMPLEMENTATION=python PYTHONUNBUFFERED=1 OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=4 TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
BASE_DIR="$OUT"
function run_stage {
export STAGE="$1" OUT="$ROOT/$1-$ATTEMPT"
if [[ "$OUT" != "$BASE_DIR" ]]; then
 mkdir "$OUT" && cp "$BASE_DIR/devices.csv" "$OUT/" || return 1
fi
pids=()
for r in 0 1 2 3; do
  (export GPU_ID=$r; python3 -u run.py 2>&1 |tee "$OUT/gpu$r.log") &
  pids+=("$!")
done
failure=0
for p in "${pids[@]}"; do wait "$p" || failure=1;done
if ((failure));then echo "stage failed, see gpu logs"; return 1;fi
echo "$STAGE-$ATTEMPT complete" | tee "$OUT/DONE"

}
if [[ "$1" == final ]];then
  rc=0
  run_stage deploy || rc=1
  run_stage word || rc=1
  if ((rc==0));then echo complete >"$BASE_DIR/DONE";fi
  exit "$rc"
elif [[ "$1" == finish ]];then
  export FULL_NATIVE="repair-$ATTEMPT"
  run_stage repair || exit 1
  run_stage serve || exit 1
  echo complete >"$BASE_DIR/DONE"
  exit 0
elif [[ "$1" == natural ]];then
  rc=0
  run_stage pcverify || rc=1
  run_stage transfer || rc=1
  run_stage checkreal || rc=1
  if run_stage ntpdev ;then run_stage ntp || rc=1;else rc=1;fi
  if ((rc==0));then echo complete >"$BASE_DIR/DONE";fi
  exit "$rc"
elif [[ "$1" == extra ]];then
  rc=0
  run_stage collapse || rc=1
  run_stage steps || rc=1
  if run_stage largedev;then run_stage large || rc=1;else rc=1;fi
  run_stage ranks || rc=1
  if run_stage moddev;then run_stage modtest || rc=1;else rc=1;fi
  if ((rc==0));then echo complete >"$BASE_DIR/DONE";fi
  exit "$rc"
elif [[ "$1" == newwave ]];then
  rc=0
  if run_stage newdev; then
    run_stage newtest || rc=1
    run_stage newcheck || rc=1
  else
    rc=1
  fi
  if ((rc==0));then echo complete >"$BASE_DIR/DONE";fi
  exit "$rc"
elif [[ "$1" == wave ]];then
  rc=0
  run_stage rep || rc=1
  if run_stage syndev ;then run_stage syn || rc=1;else rc=1;fi
  if ((rc==0));then echo complete >"$BASE_DIR/DONE";fi
  exit "$rc"
else
  run_stage "$1"
fi
