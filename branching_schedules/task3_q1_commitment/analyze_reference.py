"""Dispersion of forked continuations about the design the line would have made.

The seed is fixed per target, so every run of the probe rides one trajectory:
the state reached at step t lies on the same line whatever t is. Runs that fork
at 300, 325 and 350 are separate processes and still converge to within 0.01 A,
which is what shows the prefix is shared rather than merely intended.

By 350 the continuations of a state agree to 0.01 A, so the control taken there
is the design the line yields when nothing forks. That design, one per
trajectory, is the reference x*, and it is reused at every fork step.

At a fork step the branches and the unbatched control are exchangeable
continuations of the same state and are pooled, giving five per trajectory. At
the reference step the control is x* itself and is dropped. Each quantity is
reported twice, against x* and between continuations; for backbone RMSD the two
stand in the ratio 1:sqrt(2) when the scatter about x* is isotropic, so the
ratio is reported and a departure from it would be visible.

Interface terms are taken on the residues x* contacts, so every design in a
trajectory is scored on the same positions.

    python analyze_reference.py --ledger a.csv,b.csv -o reference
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
from binder_geometry import (REPO, identity, interface_contacts,
                             interface_residues, jaccard, kabsch_rmsd, load,
                             masked_identity, rmsd, target_len)

REF_STEP = 350
CLASS = {"01_PD1": "easy", "02_PDL1": "easy", "04_IFNAR2": "easy",
         "05_CD45": "hard", "27_HER2_AAV": "hard"}
COLS = ["radius", "spread", "kabsch", "seqid_ref", "seqid_sib",
        "jac_ref", "jac_sib", "iseq_ref", "iseq_sib"]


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
    ap.add_argument("-o", default="reference")
    args = ap.parse_args()

    led = pd.concat([pd.read_csv(p) for p in args.ledger.split(",")])
    led = led.drop_duplicates(subset=["target", "branch_step"], keep="last")

    rows = []
    for target, sub in led.groupby("target"):
        n_t = target_len(target)
        cache = {}

        def geom(path):
            if path not in cache:
                xyz, seq = load(path, n_t)
                cache[path] = (xyz, seq, interface_contacts(path, n_t))
            return cache[path]

        at_ref = sub[sub["branch_step"] == REF_STEP]
        if at_ref.empty:
            print(f"{target}: no step-{REF_STEP} run, skipped")
            continue
        d_ref = run_dir(at_ref.iloc[0]["run_name"])
        ref = {}
        for o in range(4):
            p = glob.glob(f"{d_ref}/*probe_orig{o}-ctrl/*.pdb")
            if p:
                ref[o] = geom(p[0])
        if not ref:
            print(f"{target}: step-{REF_STEP} run has no control, skipped")
            continue

        for _, r in sub.sort_values("branch_step").iterrows():
            step = int(r["branch_step"])
            d = run_dir(r["run_name"])
            if d is None:
                continue
            for o in sorted(ref):
                paths = pdbs(d, o, step, with_ctrl=step != REF_STEP)
                if len(paths) < 2:
                    continue
                xyz, seq, con = zip(*(geom(p) for p in paths))
                xyz_pairs = list(itertools.combinations(xyz, 2))
                seq_pairs = list(itertools.combinations(seq, 2))
                con_pairs = list(itertools.combinations(con, 2))
                rx, rs, rc = ref[o]
                face = interface_residues(rc)
                rows.append(dict(
                    target=target, cls=CLASS.get(target, "?"),
                    branch_step=step, origin=o, n=len(xyz),
                    radius=float(np.mean([rmsd(x, rx) for x in xyz])),
                    spread=float(np.mean([rmsd(a, b) for a, b in xyz_pairs])),
                    kabsch=float(np.mean([kabsch_rmsd(a, b) for a, b in xyz_pairs])),
                    seqid_ref=float(np.mean([identity(s, rs) for s in seq])),
                    seqid_sib=float(np.mean([identity(a, b) for a, b in seq_pairs])),
                    jac_ref=float(np.nanmean([jaccard(c, rc) for c in con])),
                    jac_sib=float(np.nanmean([jaccard(a, b) for a, b in con_pairs])),
                    iseq_ref=float(np.mean([masked_identity(s, rs, face) for s in seq])),
                    iseq_sib=float(np.mean([masked_identity(a, b, face) for a, b in seq_pairs])),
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
            ratio = vals[1] / vals[0] if vals[0] > 1e-9 else np.nan
            out.append([step] + vals[:2] + [ratio] + vals[2:] + [int(w.sum())])
        return out

    head = (f"{'step':>6}{'radius':>9}{'spread':>9}{'ratio':>7}"
            f"{'seqid*':>9}{'seqidS':>9}{'jac*':>8}{'jacS':>8}"
            f"{'iseq*':>8}{'iseqS':>8}{'n':>6}")

    def show(rowset):
        for r in rowset:
            print(f"{r[0]:>6}{r[1]:>9.3f}{r[2]:>9.3f}{r[3]:>7.3f}"
                  f"{r[4]:>9.3f}{r[5]:>9.3f}{r[6]:>8.3f}{r[7]:>8.3f}"
                  f"{r[8]:>8.3f}{r[9]:>8.3f}{r[10]:>6}")

    summary = []
    keys = ["branch_step", "radius", "spread", "ratio"] + COLS[2:] + ["n"]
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
