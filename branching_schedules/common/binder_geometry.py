"""Binder coordinates and sequence out of a generated complex.

Two facts about the written PDBs that the rest of the analysis depends on.

The pipeline writes the target as chain A and the binder as chain B whatever
chain the target occupied in the input structure, so the chain id in
target_input cannot be used to tell them apart. 27_HER2_AAV declares
C23-101,C111-268 and is written as chain A; stripping C removes nothing and
leaves a 237-residue target being compared as though it were binder. The target
is identified here by matching its Ca count to the residue count target_input
declares, which holds for every target in the set.

The target is also written bit-identically into every design of a run, so all
complexes from one run share a single frame. Binder coordinates can therefore be
compared without superposition, which is what separates a change of fold from a
change of pose against the target.
"""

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


def target_coords(path, n_target):
    per = _ca_by_chain(path)
    chain = next((c for c, ls in per.items() if len(ls) == n_target), "A")
    return np.array([[float(l[30:38]), float(l[38:46]), float(l[46:54])]
                     for l in per[chain]])


def rmsd(a, b):
    """Ca RMSD as the coordinates stand, no superposition."""
    if a.shape != b.shape or len(a) == 0:
        return np.nan
    return float(np.sqrt(((a - b) ** 2).sum(1).mean()))


def kabsch_rmsd(a, b):
    """Ca RMSD after optimal superposition, so pose is divided out."""
    if a.shape != b.shape or len(a) == 0:
        return np.nan
    p, q = a - a.mean(0), b - b.mean(0)
    u, _, vt = np.linalg.svd(p.T @ q)
    d = np.sign(np.linalg.det(u @ vt))
    r = u @ np.diag([1.0, 1.0, d]) @ vt
    return float(np.sqrt((((p @ r) - q) ** 2).sum(1).mean()))


def pose_term(unaligned, aligned):
    """The part of the unaligned distance superposition removes.

    Orthogonal decomposition, so it is only a first-order read of how far the
    binder has moved against the target rather than changed shape.
    """
    if np.isnan(unaligned) or np.isnan(aligned):
        return np.nan
    return float(np.sqrt(max(unaligned ** 2 - aligned ** 2, 0.0)))


def hamming(a, b):
    """Residues that differ, as a count. Requires equal length."""
    if not a or not b or len(a) != len(b):
        return np.nan
    return float(sum(x != y for x, y in zip(a, b)))


def identity(a, b):
    if not a or not b or len(a) != len(b):
        return np.nan
    return float(sum(x == y for x, y in zip(a, b)) / len(a))


def _heavy_by_side(path, n_target):
    """Heavy-atom coordinates and residue index, binder side and target side.

    Residue index counts from the start of each side in file order, which is the
    same order load() returns sequence in, so a contact pair means the same two
    residues in any two designs of equal length.
    """
    per = {}
    for line in open(path):
        if not line.startswith("ATOM"):
            continue
        if (line[76:78].strip() or line[12:16].strip()[:1]) == "H":
            continue
        per.setdefault(line[21], []).append(line)

    n_ca = {c: sum(1 for l in ls if l[12:16].strip() == "CA")
            for c, ls in per.items()}
    target = next((c for c, n in n_ca.items() if n == n_target), "A")

    def pack(lines, offset=0):
        seen, idx, xyz = {}, [], []
        for l in lines:
            key = l[22:27]
            if key not in seen:
                seen[key] = len(seen) + offset
            idx.append(seen[key])
            xyz.append([float(l[30:38]), float(l[38:46]), float(l[46:54])])
        return np.array(xyz), np.array(idx), len(seen)

    bx, bi, off = np.empty((0, 3)), np.empty(0, dtype=int), 0
    for chain in sorted(per):
        if chain == target:
            continue
        x, i, n = pack(per[chain], off)
        bx, bi, off = np.vstack([bx, x]), np.concatenate([bi, i]), off + n
    tx, ti, _ = pack(per[target])
    return bx, bi, tx, ti


def interface_contacts(path, n_target, cutoff=5.0):
    """Residue pairs across the interface, any heavy atom within cutoff.

    Returned as a set of (binder residue, target residue), so two designs can be
    compared by how much of the interface they share rather than by where their
    atoms are. A binder can hold its fold and its pose and still rearrange which
    residues it presents to the target, which neither RMSD measure detects.
    """
    bx, bi, tx, ti = _heavy_by_side(path, n_target)
    if len(bx) == 0 or len(tx) == 0:
        return set()
    close = ((bx[:, None, :] - tx[None, :, :]) ** 2).sum(-1) <= cutoff * cutoff
    rows, cols = np.where(close)
    return set(zip(bi[rows].tolist(), ti[cols].tolist()))


def jaccard(a, b):
    """Shared fraction of two contact sets. 1.0 is an identical interface."""
    if not a and not b:
        return np.nan
    union = len(a | b)
    return float(len(a & b) / union) if union else np.nan


def interface_residues(contacts):
    """Binder positions that touch the target."""
    return {b for b, _ in contacts}


def _valid(positions, n):
    return [i for i in sorted(positions) if i < n]


def masked_hamming(a, b, positions):
    """Differing residues, counted over the given binder positions only.

    Whole-binder Hamming averages the residues that do the binding together
    with the scaffold that holds them, and the two need not settle at the same
    time. Restricting to the interface asks when the functional residues are
    decided; the complement asks the same of everything else.
    """
    if not a or not b or len(a) != len(b):
        return np.nan
    pos = _valid(positions, len(a))
    if not pos:
        return np.nan
    return float(sum(a[i] != b[i] for i in pos))


def masked_identity(a, b, positions):
    if not a or not b or len(a) != len(b):
        return np.nan
    pos = _valid(positions, len(a))
    if not pos:
        return np.nan
    return float(sum(a[i] == b[i] for i in pos) / len(pos))


def _backbone(path, n_target):
    """Per side, the N, C and O of each residue in order, plus residue names.

    Kabsch-Sander needs no explicit hydrogen: the amide H is placed 1 A from N
    along the direction of the preceding residue's C=O, which is why these
    energies are available from a backbone the generator wrote without any H.
    """
    per = {}
    for line in open(path):
        if not line.startswith("ATOM"):
            continue
        name = line[12:16].strip()
        if name not in ("N", "C", "O", "CA"):
            continue
        key = (line[21], line[22:27])
        res = per.setdefault(line[21], {})
        r = res.setdefault(key, {"name": line[17:20].strip()})
        r[name] = np.array([float(line[30:38]), float(line[38:46]),
                            float(line[46:54])])

    n_ca = {c: sum(1 for r in res.values() if "CA" in r) for c, res in per.items()}
    target = next((c for c, n in n_ca.items() if n == n_target), "A")

    def pack(chains):
        out = []
        for chain in chains:
            for _, r in per[chain].items():
                out.append(r)
        return out

    binder = pack([c for c in sorted(per) if c != target])
    return binder, pack([target])


def _amide_h(residues, i):
    """Amide hydrogen of residue i, or None where it has none."""
    r, prev = residues[i], residues[i - 1] if i else None
    if prev is None or r["name"] == "PRO":
        return None
    if "N" not in r or "C" not in prev or "O" not in prev:
        return None
    d = prev["C"] - prev["O"]
    n = np.linalg.norm(d)
    return r["N"] + d / n if n > 1e-6 else None


def _ks_energy(donor, h, acceptor):
    """Kabsch-Sander electrostatic energy in kcal/mol, negative is bonded."""
    if h is None or "N" not in donor or "C" not in acceptor or "O" not in acceptor:
        return np.nan
    n, c, o = donor["N"], acceptor["C"], acceptor["O"]
    r_on = np.linalg.norm(o - n)
    r_ch = np.linalg.norm(c - h)
    r_oh = np.linalg.norm(o - h)
    r_cn = np.linalg.norm(c - n)
    if min(r_on, r_ch, r_oh, r_cn) < 1e-6:
        return np.nan
    return float(27.888 * (1 / r_on + 1 / r_ch - 1 / r_oh - 1 / r_cn))


def hbond_energies(path, n_target, cutoff=-0.5, ca_window=9.0):
    """Backbone hydrogen bonds across the interface, keyed by residue pair.

    Returns {(binder residue, target residue): energy}, the stronger of the two
    donor directions where both are bonded. The DSSP cutoff of -0.5 kcal/mol and
    its 9 A Ca prefilter are used unchanged.
    """
    binder, target = _backbone(path, n_target)
    if not binder or not target:
        return {}

    bca = np.array([r["CA"] for r in binder if "CA" in r])
    tca = np.array([r["CA"] for r in target if "CA" in r])
    if len(bca) == 0 or len(tca) == 0:
        return {}
    near = np.argwhere(((bca[:, None, :] - tca[None, :, :]) ** 2).sum(-1)
                       <= ca_window ** 2)

    bh = {i: _amide_h(binder, i) for i in range(len(binder))}
    th = {j: _amide_h(target, j) for j in range(len(target))}

    out = {}
    for i, j in near:
        i, j = int(i), int(j)
        e = min(_ks_energy(binder[i], bh[i], target[j]),
                _ks_energy(target[j], th[j], binder[i]))
        if not np.isnan(e) and e < cutoff:
            out[(i, j)] = e
    return out


def intra_hbonds(path, n_target, cutoff=-0.5):
    """Backbone hydrogen bonds within the binder, as {(donor, acceptor): E}.

    The binder's own secondary structure, in kcal/mol. Validated against helical
    geometry: these come out near -2 kcal/mol, the expected backbone value.
    """
    binder, _ = _backbone(path, n_target)
    h = {i: _amide_h(binder, i) for i in range(len(binder))}
    out = {}
    for i in range(len(binder)):
        for j in range(len(binder)):
            if abs(i - j) < 2:
                continue
            e = _ks_energy(binder[i], h[i], binder[j])
            if not np.isnan(e) and e < cutoff:
                out[(i, j)] = e
    return out


def polar_pairs(path, n_target, cutoff=3.5):
    """Nitrogen and oxygen across the interface within cutoff, as residue pairs.

    A count of putative hydrogen bonds including sidechains. It is a count and
    not an energy on purpose: the generator writes no hydrogens, and sidechain
    hydrogen positions depend on rotamers, so the Kabsch-Sander construction
    that rescues the backbone case has no sidechain equivalent.
    """
    per, n_ca = {}, {}
    for line in open(path):
        if not line.startswith("ATOM"):
            continue
        chain, name = line[21], line[12:16].strip()
        if name == "CA":
            n_ca[chain] = n_ca.get(chain, 0) + 1
        if (line[76:78].strip() or name[:1]) in ("N", "O"):
            per.setdefault(chain, []).append(line)
    target = next((c for c, n in n_ca.items() if n == n_target), "A")

    def pack(lines):
        seen, idx, xyz = {}, [], []
        for l in lines:
            key = l[22:27]
            if key not in seen:
                seen[key] = len(seen)
            idx.append(seen[key])
            xyz.append([float(l[30:38]), float(l[38:46]), float(l[46:54])])
        return np.array(xyz), np.array(idx)

    bx, bi = pack([l for c in sorted(per) if c != target for l in per.get(c, [])])
    tx, ti = pack(per.get(target, []))
    if len(bx) == 0 or len(tx) == 0:
        return set()
    rows, cols = np.where(((bx[:, None, :] - tx[None, :, :]) ** 2).sum(-1)
                          <= cutoff ** 2)
    return set(zip(bi[rows].tolist(), ti[cols].tolist()))
