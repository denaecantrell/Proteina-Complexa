"""Unique successes per branch-placement arm, against the Figure 7 baseline.

The uniform arm is not re-run: it is the beam-search curve from the Figure 7
panel for this target, and the sweep used that panel's own budget so the
comparison is at matched compute.

TARGET, BASE_LEDGER and TAG are read from the environment. MAX_POINTS sets how
many points on each curve are clustered and defaults to 10; Foldseek reruns
over the whole accumulated set at each point, so a full curve takes tens of
minutes while MAX_POINTS=1 gives the endpoints in under a minute.

    TARGET=02_PDL1 BASE_LEDGER=fig7_easy_ledger.csv \
        TAG=placement_easy_headline python analyze_placement.py
"""

import os
import sys

import pandas as pd

REPO = os.path.expanduser("~/Proteina-Complexa")
sys.path.insert(0, f"{REPO}/branching_schedules/task2_reproduction")
import analyze_figure7 as a7

a7.MAX_POINTS = int(os.environ.get("MAX_POINTS", "10"))
TARGET = os.environ["TARGET"]
BASE = os.environ["BASE_LEDGER"]
TAG = os.environ["TAG"]

pl = pd.read_csv(f"{REPO}/branching_schedules/task3_q3_schedule/ledgers/placement_ledger.csv")
# runners append, so a re-run leaves the earlier attempt in place
pl = pl.drop_duplicates(subset=["target", "schedule", "repeat"], keep="last")
pl = pl[pl.target == TARGET].rename(columns={"schedule": "algorithm"})

# The Figure 7 ledgers predate the move into ledgers/ and are tracked,
# so they stayed in the repo root; accept either location.
cand = [f"{REPO}/branching_schedules/task2_reproduction/ledgers/{BASE}",
        f"{REPO}/{BASE}"]
base_path = next((c for c in cand if os.path.exists(c)), None)
if base_path is None:
    raise SystemExit(f"baseline ledger not found: {BASE}")
base = pd.read_csv(base_path)
base = base[(base.target == TARGET) & (base.algorithm == "beam-search")].copy()
base["algorithm"] = "uniform"

cols = ["target", "algorithm", "repeat", "seed", "elapsed_s", "cumulative_s", "run_name"]
comb = pd.concat([pl[cols], base[cols]], ignore_index=True)
tmp = f"{REPO}/branching_schedules/task3_q3_schedule/ledgers/placement_combined_{TARGET}.csv"
comb.to_csv(tmp, index=False)
print(f"{TARGET}: " + ", ".join(f"{k}={v}" for k, v in comb.algorithm.value_counts().items()),
      flush=True)
print(f"MAX_POINTS={a7.MAX_POINTS}", flush=True)

rows = a7.curve(tmp, TARGET, use_scrmsd=False)
df = pd.DataFrame(rows)
out = os.path.join(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results"), f"{TAG}.csv")
df.to_csv(out, index=False)

print(flush=True)
print(f"{'arm':<9} {'searches':>9} {'hours':>7} {'af2':>7} {'passing':>8} {'unique':>7} {'pass/uniq':>10}",
      flush=True)
order = ["early", "dense", "uniform", "late"]
arms = [a for a in order if a in set(df["algorithm"])]
arms += [a for a in sorted(set(df["algorithm"])) if a not in order]
for a in arms:
    s = df[df["algorithm"] == a]
    if len(s):
        r = s.iloc[-1]
        p, u = int(r["passing"]), int(r["unique"])
        print(f"{a:<9} {int(r['repeat']):>9} {float(r['hours']):>7.2f} {int(r['af2']):>7} "
              f"{p:>8} {u:>7} {(p / u if u else float('nan')):>10.1f}", flush=True)
print("wrote " + out, flush=True)
print("TABLE IS NOW SUPER DUPER DONE", flush=True)
