"""Experiment: Q2, does forking earlier give better designs.
Description: Per-design ipAE and pLDDT, split by fork, control and prediction.
To run: python analyze_quality.py --ledger ledgers/paired_all.csv -o quality_paired
"""

import argparse
import csv
import glob
import os
import re
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "common"))
from binder_geometry import REPO

IPAE_SCALE = 31.0
TAG = re.compile(r"probe_(orig\d+)-(pred\d+|ctrl|s\d+to\d+br\d+)$")


def slot(kind):
    if kind.startswith("pred"):
        return "pred"
    return "ctrl" if kind == "ctrl" else "fork"


def rewards_for(run_dir):
    """metadata_tag -> (ipAE in angstroms, pLDDT)."""
    files = glob.glob(f"{run_dir}/rewards_*.csv")
    if not files:
        return {}
    out = {}
    for r in csv.DictReader(open(files[0])):
        try:
            out[r["metadata_tag"]] = (float(r["af2folding_i_pae"]) * IPAE_SCALE,
                                      float(r["af2folding_plddt_log"]))
        except (KeyError, ValueError):
            continue
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ledger", required=True)
    ap.add_argument("-o", default="quality_paired")
    args = ap.parse_args()

    rows, missing = [], 0
    for _, r in pd.read_csv(args.ledger).iterrows():
        dirs = glob.glob(f"{REPO}/inference/*{r.run_name}")
        if not dirs:
            continue
        run_dir = dirs[0]
        scores = rewards_for(run_dir)

        for sub in sorted(os.listdir(run_dir)):
            pdb = f"{run_dir}/{sub}/{sub}.pdb"
            if not sub.startswith("job") or not os.path.exists(pdb):
                continue
            m = TAG.search(sub)
            if not m:
                continue
            tag = sub.split("_probe_")[-1]
            got = scores.get(f"probe_{tag}")
            if got is None:
                missing += 1
            ipae, plddt = got if got else (np.nan, np.nan)
            rows.append(dict(
                target=r.target, branch_step=r.branch_step, origin=m.group(1),
                group=slot(m.group(2)), ipae=ipae, plddt=plddt))

    df = pd.DataFrame(rows)
    res = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    out = os.path.join(res, f"{args.o}.csv")
    df.to_csv(out, index=False)
    print(f"designs: {len(df)}   unmatched in rewards: {missing}")
    print()

    def sem(x):
        x = x.dropna()
        return x.std(ddof=1) / np.sqrt(len(x)) if len(x) > 1 else np.nan

    for group in ("fork", "ctrl", "pred"):
        sub_all = df[df["group"] == group]
        if sub_all.empty:
            continue
        print(f"{group}")
        print(f"{'step':>5} {'ipAE (A)':>9} {'sem':>6} {'best':>6} {'<7A':>6} "
              f"{'pLDDT':>7} {'n':>4}")
        for step, s in sub_all.groupby("branch_step"):
            ip = s["ipae"].dropna()
            frac = float((ip <= 7.0).mean()) if len(ip) else np.nan
            print(f"{int(step):>5} {ip.mean():>9.2f} {sem(s['ipae']):>6.2f} "
                  f"{ip.min():>6.2f} {frac:>6.2f} {s['plddt'].mean():>7.3f} "
                  f"{len(s):>4}")
        print()

    print(f"wrote {out}")
    print("QUALITY DONE")
