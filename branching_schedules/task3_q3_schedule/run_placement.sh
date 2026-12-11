#!/usr/bin/env bash
set -uo pipefail
export PATH="$HOME/miniconda3/envs/complexa/bin:$PATH"
cd "$HOME/Proteina-Complexa/branching_schedules/task3_q3_schedule"
TARGET=02_PDL1 BASE_LEDGER=fig7_easy_ledger.csv TAG=placement_easy_headline \
    python -u analyze_placement.py
echo "=== HARD ==="
TARGET=05_CD45 BASE_LEDGER=fig7_hard_ledger.csv TAG=placement_hard_headline \
    python -u analyze_placement.py
echo "PLACEMENT DONE"
