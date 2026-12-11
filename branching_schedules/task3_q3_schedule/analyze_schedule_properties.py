"""Biophysical character of the binders each branching schedule delivers.

The placement sweep counts how many designs pass and how many of those are
distinct, but says nothing about what they are like. Here the passing designs
of each schedule are described by the same terms used for the commitment
sweep, so a schedule that merely finds more copies of one binder can be told
apart from one that finds better ones.

Passing is the search's own criterion, ipAE at most 7 A with pLDDT at least
0.9; scRMSD is not available for these runs. Means are taken within a search
first and then across searches, because a late schedule returns many near
duplicates and pooling designs would count one binder hundreds of times.

    python analyze_schedule_properties.py --ledger placement_combined_X.csv
"""

import argparse
import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "common"))
from binder_geometry import REPO, intra_hbonds, polar_pairs, target_len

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
    ap.add_argument("-o", default="schedule_properties")
    args = ap.parse_args()

    led = pd.read_csv(args.ledger)
    led = led.drop_duplicates(subset=["run_name"], keep="last")
    rows = []
    for _, r in led.iterrows():
        hits = glob.glob(f"{REPO}/inference/*{r['run_name']}")
        if not hits:
            continue
        run_dir = hits[0]
        n_t = target_len(r["target"])
        for _, d in passing(run_dir).iterrows():
            pdb = d["pdb_path"]
            if not os.path.exists(pdb):
                base = os.path.basename(str(pdb)).replace(".pdb", "")
                cand = glob.glob(f"{run_dir}/*{base}*/*.pdb")
                if not cand:
                    continue
                pdb = cand[0]
            hb = intra_hbonds(pdb, n_t)
            rows.append(dict(
                target=r["target"], schedule=r["algorithm"], run=r["run_name"],
                ipae=float(d["af2folding_i_pae"]) * IPAE_SCALE,
                plddt=float(d["af2folding_plddt_log"]),
                hbonds=len(hb), hbond_energy=sum(hb.values()) if hb else 0.0,
                polar=len(polar_pairs(pdb, n_t))))

    df = pd.DataFrame(rows)
    if df.empty:
        raise SystemExit("no passing designs found")
    res = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    df.to_csv(f"{res}/{args.o}.csv", index=False)

    per_run = df.groupby(["schedule", "run"]).agg(
        n=("ipae", "size"), ipae=("ipae", "mean"), plddt=("plddt", "mean"),
        hbonds=("hbonds", "mean"), energy=("hbond_energy", "mean"),
        polar=("polar", "mean")).reset_index()

    print(f"{len(df)} passing designs, {df['run'].nunique()} searches\n")
    print(f"{'schedule':<10}{'searches':>9}{'passing':>9}{'ipAE':>15}"
          f"{'pLDDT':>15}{'H-bonds':>15}{'energy':>17}{'polar':>14}")
    def ms(g, c, p=2):
        m, e = g[c].mean(), g[c].std(ddof=1) / np.sqrt(len(g))
        return f"{m:.{p}f} +- {e:.{p}f}"

    for s in ("early", "dense", "uniform", "middle", "late"):
        g = per_run[per_run["schedule"] == s]
        if g.empty:
            continue
        print(f"{s:<10}{len(g):>9}{int(g['n'].sum()):>9}{ms(g, 'ipae'):>15}"
              f"{ms(g, 'plddt', 3):>15}{ms(g, 'hbonds', 1):>15}"
              f"{ms(g, 'energy', 1):>17}{ms(g, 'polar', 2):>14}")
    print(f"\n-> {res}/{args.o}.csv")
