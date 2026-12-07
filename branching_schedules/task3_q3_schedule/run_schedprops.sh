#!/usr/bin/env bash
set -uo pipefail
export PATH="$HOME/miniconda3/envs/complexa/bin:$PATH"
cd "$HOME/Proteina-Complexa/branching_schedules/task3_q3_schedule"
L=ledgers
python analyze_schedule_properties.py --ledger $L/placement_combined_02_PDL1.csv -o schedprops_easy
echo "=== HARD ==="
python analyze_schedule_properties.py --ledger $L/placement_combined_05_CD45.csv -o schedprops_hard
echo "SCHEDPROPS DONE"
