#!/usr/bin/env bash
set -eu
python -u b_synthetic.py "$1" --dual
python -u b_step_probe.py "$1" --dual
