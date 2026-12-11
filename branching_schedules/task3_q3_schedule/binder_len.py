"""Binder length per schedule, as a control on the H-bond counts.

The schedule comparison reports backbone H-bonds and their energy per passing
design, and those counts scale with how long the binder is. The arms do not
produce binders of the same length: on the hard target the mean runs from 116
residues under the early schedule to 150 under the late one. That 29 per cent
spread is the same 29 per cent spread seen in the raw H-bond counts, so the
counts have to be read per residue before a difference is credited to the
schedule rather than to length.

Passing is the criterion the properties script uses, ipAE at most 7 A with
pLDDT at least 0.9. Lengths are averaged within a search first and then across
searches, for the reason given there.

    python binder_len.py ledgers/placement_combined_05_CD45.csv
"""

import glob
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "common"))
from binder_geometry import REPO, target_len

IPAE_MAX, IPAE_SCALE, PLDDT_MIN = 7.0, 31.0, 0.9


def n_ca(pdb):
    n = 0
    with open(pdb) as fh:
        for ln in fh:
            if ln.startswith("ATOM") and ln[12:16].strip() == "CA":
                n += 1
    return n


led = pd.read_csv(sys.argv[1]).drop_duplicates(subset=["run_name"], keep="last")
rows = []
for _, r in led.iterrows():
    hits = glob.glob(os.path.join(REPO, "inference", "*" + r.run_name))
    cand = glob.glob(os.path.join(hits[0], "rewards_*.csv")) if hits else []
    if not cand:
        continue
    n_t = target_len(r.target)
    d = pd.read_csv(cand[0])
    d = d[(d["af2folding_i_pae"] <= IPAE_MAX / IPAE_SCALE)
          & (d["af2folding_plddt_log"] >= PLDDT_MIN)]
    for _, x in d.iterrows():
        pdb = x["pdb_path"]
        if not os.path.exists(pdb):
            base = os.path.basename(str(pdb)).replace(".pdb", "")
            c2 = glob.glob(os.path.join(hits[0], "*" + base + "*", "*.pdb"))
            if not c2:
                continue
            pdb = c2[0]
        tot = n_ca(pdb)
        if tot > n_t:
            rows.append(dict(schedule=r.algorithm, run=r.run_name, L=tot - n_t))

df = pd.DataFrame(rows)
print("designs measured:", len(df))
per = df.groupby(["schedule", "run"]).L.mean().reset_index()
g = per.groupby("schedule").agg(nrun=("L", "size"), L=("L", "mean"),
                                se=("L", lambda x: x.std(ddof=1) / np.sqrt(len(x))))
print(g.reindex(["early", "dense", "uniform", "middle", "late"]).round(1).to_string())
