#!/bin/bash
set -eu
cd "$(dirname "$0")"
source env.sh
for p in 0 1; do python refine.py 4 "$p" extra c95;done
