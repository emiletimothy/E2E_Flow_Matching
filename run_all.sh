#!/usr/bin/env bash
set -e
HERE="$(cd "$(dirname "$0")" && pwd)"
cd "$HERE"
PY=.venv/bin/python
$PY -m experiments.exp1_n_scaling
$PY -m experiments.exp2_d_scaling
$PY -m experiments.exp3_adversarial
$PY -m experiments.exp4_decomposition
$PY -m experiments.exp5_controls
echo "All experiments done. See results/ directory."
