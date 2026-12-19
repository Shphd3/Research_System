#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
source env.sh
r=/data/250010109/MoE_Router/experiments/1215_rank_function
python loop.py 4 0 smoke
python loop.py 4 0 grid fine energy mid control
python loop.py 4 1 grid fine energy control
python loop.py 3 0 grid fine
python loop.py 1 0 grid fine
