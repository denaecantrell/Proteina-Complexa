"""Experiment: Q1, when the backbone and sequence commit.
Description: Pairwise divergence among the five sister continuations at each fork step.
To run: python analyze_sisters.py --ledger ledgers/paired_a.csv,ledgers/paired_b.csv,ledgers/paired_fine_a.csv,ledgers/paired_fine_b.csv -o sisters
"""

import argparse
import glob
import itertools
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(
    os.path.dirname(os.path.abspath(__file__)), "..", "common"))
from binder_geometry import REPO, identity, kabsch_rmsd, load, rmsd, target_len

REF_STEP = 350
CLASS = {"01_PD1": "easy", "02_PDL1": "easy", "04_IFNAR2": "easy",
         "05_CD45": "hard", "27_HER2_AAV": "hard"}
COLS = ["spread", "kabsch", "seqid_sib"]


def run_dir(run_name):
    hits = glob.glob(f"{REPO}/inference/*{run_name}")
    return hits[0] if hits else None


def pdbs(d, origin, step, with_ctrl):
    out = sorted(glob.glob(f"{d}/*probe_orig{origin}-s{step}to400br*/*.pdb"))
    if with_ctrl:
        out += glob.glob(f"{d}/*probe_orig{origin}-ctrl/*.pdb")
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ledger", required=True, help="comma separated ledgers")
    ap.add_argument("-o", default="sisters")
    args = ap.parse_args()

    led = pd.concat([pd.read_csv(p) for p in args.ledger.split(",")])
    led = led.drop_duplicates(subset=["target", "branch_step"], keep="last")

    rows = []
    for target, sub in led.groupby("target"):
        n_t = target_len(target)
        cache = {}

        def geom(path):
            if path not in cache:
                cache[path] = load(path, n_t)
            return cache[path]

        at_ref = sub[sub["branch_step"] == REF_STEP]
        if at_ref.empty:
            print(f"{target}: no step-{REF_STEP} run, skipped")
            continue
        d_ref = run_dir(at_ref.iloc[0]["run_name"])
        origins = [o for o in range(4)
                   if glob.glob(f"{d_ref}/*probe_orig{o}-ctrl/*.pdb")]
        if not origins:
            print(f"{target}: step-{REF_STEP} run has no control, skipped")
            continue

        for _, r in sub.sort_values("branch_step").iterrows():
            step = int(r["branch_step"])
            d = run_dir(r["run_name"])
            if d is None:
                continue
            for o in origins:
                paths = pdbs(d, o, step, with_ctrl=step != REF_STEP)
                if len(paths) < 2:
                    continue
                xyz, seq = zip(*(geom(p) for p in paths))
                xyz_pairs = list(itertools.combinations(xyz, 2))
                seq_pairs = list(itertools.combinations(seq, 2))
                rows.append(dict(
                    target=target, cls=CLASS.get(target, "?"),
                    branch_step=step, origin=o, n=len(xyz),
                    spread=float(np.mean([rmsd(a, b) for a, b in xyz_pairs])),
                    kabsch=float(np.mean([kabsch_rmsd(a, b) for a, b in xyz_pairs])),
                    seqid_sib=float(np.mean([identity(a, b) for a, b in seq_pairs])),
                ))

    df = pd.DataFrame(rows)
    res = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results")
    os.makedirs(res, exist_ok=True)
    df.to_csv(f"{res}/{args.o}.csv", index=False)

    def block(g):
        out = []
        for step in sorted(g["branch_step"].unique()):
            s = g[g["branch_step"] == step]
            w = s["n"].to_numpy()
            vals = [float(np.average(s[c], weights=w)) for c in COLS]
            out.append([step] + vals + [int(w.sum())])
        return out

    head = f"{'step':>6}{'spread':>9}{'kabsch':>9}{'seqidS':>9}{'n':>6}"

    def show(rowset):
        for r in rowset:
            print(f"{r[0]:>6}{r[1]:>9.3f}{r[2]:>9.3f}{r[3]:>9.3f}{r[4]:>6}")

    summary = []
    keys = ["branch_step"] + COLS + ["n"]
    for cls in ("easy", "hard"):
        g = df[df["cls"] == cls]
        if g.empty:
            continue
        print(f"\npooled, {cls} targets ({g['target'].nunique()})\n{head}")
        rowset = block(g)
        show(rowset)
        for r in rowset:
            summary.append(dict(cls=cls, **dict(zip(keys, r))))

    for target, g in df.groupby("target"):
        print(f"\n{target} ({CLASS.get(target, '?')})\n{head}")
        show(block(g))

    pd.DataFrame(summary).to_csv(f"{res}/{args.o}_pooled.csv", index=False)
    print(f"\n{len(df)} rows -> {res}/{args.o}.csv")
    print(f"pooled -> {res}/{args.o}_pooled.csv")
