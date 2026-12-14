#!/bin/bash
# Pseudo-pure adversary for d = 2, 3, 4 (10 starts per (d, q), 3 processes; resumable through parts_adversarial/),
# then the table. Run from anywhere; PY = Python interpreter of environment.yml.
set -e
cd "$(dirname "$0")"
PY="${PY:-python}"
for d in 3 2 4; do "$PY" pseudo_pure_bound.py adversary $d 10 3; done
"$PY" adversarial_table.py
