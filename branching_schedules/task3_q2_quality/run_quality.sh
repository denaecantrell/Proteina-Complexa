#!/usr/bin/env bash
# Experiment: Q2, does forking earlier give better designs.
# Description: Concatenates the four Q1 ledgers and scores every design.
# To run: bash run_quality.sh

set -euo pipefail
export PATH="$HOME/miniconda3/envs/complexa/bin:$PATH"
cd "$HOME/Proteina-Complexa/branching_schedules/task3_q2_quality"
L=ledgers

python - <<'PY'
import pandas as pd
# the four sweep ledgers belong to Q1; the merge is Q2's own
L, Q1 = "ledgers", "../task3_q1_commitment/ledgers"
f = ["paired_a", "paired_b", "paired_fine_a", "paired_fine_b"]
d = pd.concat([pd.read_csv(f"{Q1}/{x}.csv") for x in f])
d = d.drop_duplicates(subset=["target", "branch_step"], keep="last")
d = d.sort_values(["target", "branch_step"])
d.to_csv(f"{L}/paired_all.csv", index=False)
print(f"merged ledger: {len(d)} runs, {d.target.nunique()} targets")
PY

python analyze_quality.py --ledger "$L/paired_all.csv" -o quality_paired
echo "QUALITY ANALYSIS DONE"
