"""Experiment: Q3, does branch placement change what the search finds.
Description: Biophysical properties of the passing designs each schedule returns.
To run: bash run_schedprops.sh
"""

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "common"))
from binder_geometry import REPO

IPAE_MAX, IPAE_SCALE, PLDDT_MIN = 7.0, 31.0, 0.9


def passing(run_dir):
    hits = glob.glob(f"{run_dir}/rewards_*.csv")
    if not hits:
        return pd.DataFrame()
    d = pd.read_csv(hits[0])
    ok = ((d["af2folding_i_pae"] <= IPAE_MAX / IPAE_SCALE)
          & (d["af2folding_plddt_log"] >= PLDDT_MIN))
    return d[ok]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ledger", required=True)
    ap.add_argument("-o", default="schedprops")
    args = ap.parse_args()

    led = pd.read_csv(args.ledger)
    led = led.drop_duplicates(subset=["run_name"], keep="last")
    rows = []
    for _, r in led.iterrows():
        hits = glob.glob(f"{REPO}/inference/*{r['run_name']}")
        if not hits:
            continue
        run_dir = hits[0]
        for _, d in passing(run_dir).iterrows():
            pdb = d["pdb_path"]
            if not os.path.exists(pdb):
                base = os.path.basename(str(pdb)).replace(".pdb", "")
                cand = glob.glob(f"{run_dir}/*{base}*/*.pdb")
                if not cand:
                    continue
                pdb = cand[0]
            rows.append(dict(
                target=r["target"], schedule=r["algorithm"], run=r["run_name"],
                ipae=float(d["af2folding_i_pae"]) * IPAE_SCALE,
                plddt=float(d["af2folding_plddt_log"]),
                ))

    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("no passing designs found")
    res = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    df.to_csv(f"{res}/{args.o}.csv", index=False)

    per_run = df.groupby(["schedule", "run"]).agg(
        n=("ipae", "size"), ipae=("ipae", "mean"), plddt=("plddt", "mean"),
        ).reset_index()

    print(f"{len(df)} passing designs, {df['run'].nunique()} searches\n")
    print(f"{'schedule':<10}{'searches':>9}{'passing':>9}{'ipAE':>15}"
          f"{'pLDDT':>15}")
    def ms(g, c, p=2):
        m, e = g[c].mean(), g[c].std(ddof=1) / np.sqrt(len(g))
        return f"{m:.{p}f} +- {e:.{p}f}"

    for s in ("early", "dense", "uniform", "middle", "late"):
        g = per_run[per_run["schedule"] == s]
        if g.empty:
            continue
        print(f"{s:<10}{len(g):>9}{int(g['n'].sum()):>9}{ms(g, 'ipae'):>15}"
              f"{ms(g, 'plddt', 3):>15}")
    print(f"\n-> {res}/{args.o}.csv")
