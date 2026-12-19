"""Shared measurements/functions used by the analyses for all three questions."""

import os
import re

import numpy as np

REPO = os.path.expanduser("~/Proteina-Complexa")

AA3 = {"ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q",
       "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K",
       "MET": "M", "PHE": "F", "PRO": "P", "SER": "S", "THR": "T", "TRP": "W",
       "TYR": "Y", "VAL": "V"}

_TARGETS = open(f"{REPO}/configs/targets/targets_dict.yaml").read()


def target_len(task):
    """Residues in the target, summed over the ranges target_input declares."""
    blk = re.search(rf"^\s+{re.escape(task)}:\s*$(.*?)(?=^\s+\S+:\s*$)",
                    _TARGETS, re.M | re.S)
    spec = re.search(r"target_input:\s*['\"]?([^'\"\n]+)", blk.group(1)) if blk else None
    if not spec:
        return None
    return sum(int(b) - int(a) + 1
               for a, b in re.findall(r"[A-Za-z](\d+)-[A-Za-z]?(\d+)", spec.group(1)))


def _ca_by_chain(path):
    per = {}
    for line in open(path):
        if line.startswith("ATOM") and line[12:16].strip() == "CA":
            per.setdefault(line[21], []).append(line)
    return per


def load(path, n_target):
    """Ca coordinates and one-letter sequence of the binder, target dropped."""
    per = _ca_by_chain(path)
    drop = next((c for c, ls in per.items() if len(ls) == n_target), "A")
    xyz, seq = [], []
    for chain, lines in sorted(per.items()):
        if chain == drop:
            continue
        for line in lines:
            xyz.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
            seq.append(AA3.get(line[17:20].strip(), "X"))
    return np.array(xyz), "".join(seq)


def rmsd(a, b):
    """Ca RMSD as the coordinates stand, no superposition. This is because the
    model generates proteins in the target frame already. This measures the
    shape along with binder alignment."""
    if a.shape != b.shape or len(a) == 0:
        return np.nan
    return float(np.sqrt(((a - b) ** 2).sum(1).mean()))


def kabsch_rmsd(a, b):
    """Ca RMSD after optimal superposition, so pose is divided out. This is supposed
    to measure shape along without the binder alignment factored in."""
    if a.shape != b.shape or len(a) == 0:
        return np.nan
    p, q = a - a.mean(0), b - b.mean(0)
    u, _, vt = np.linalg.svd(p.T @ q)
    d = np.sign(np.linalg.det(u @ vt))
    r = u @ np.diag([1.0, 1.0, d]) @ vt
    return float(np.sqrt((((p @ r) - q) ** 2).sum(1).mean()))


def identity(a, b):
    """Sequence 1: AGFA and Sequence 2: AFFA, then identity is 3/4 because there are
    three same positions, and 4 positions in total. Thus, 1 means two sequences are the same"""
    if not a or not b or len(a) != len(b):
        return np.nan
    return float(sum(x == y for x, y in zip(a, b)) / len(a))


