#!/usr/bin/env bash
set -euo pipefail
repo=/data/250010109/MoE_Router/experiments
source "$repo/1206_head_sae_branch/release_03/activate.sh"
export PYTHONPATH="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd):$PYTHONPATH"
