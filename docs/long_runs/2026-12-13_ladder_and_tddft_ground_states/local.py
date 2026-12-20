"""A local control of the ground states: the closed-shell pseudo-atom of a psp8 pseudopotential on a radial grid.

Octopus 15.1 and SALMON 2.2.2 ran the same pseudopotential files and the same functional and placed the outer levels of
neon and argon 1.0e-2 and 4.3e-2 hartree apart at every grid spacing.  This script solves the Kohn-Sham equations of
the spherical pseudo-atom twice: with the file's local potential continued beyond its table as -Z_ion/r, which is the
pseudopotential as it is defined, and with the local potential zero beyond the table's last radius, which is what
SALMON 2.2.2 evaluates for an isolated system (it continues the columns of the angular channels as -Z_ion/r and keeps
a psp8 file's local potential in another column, which stays zero; ``src/atom/pp/input_pp.f90``, "outside mr", and
``calc_Vpsl_isolated`` in ``src/atom/pp/prep_pp.f90``).  The first reproduces Octopus's levels and the reference
levels of the pseudopotential's generation record, the second SALMON's.

The radial equations for u_l(r) = r R_l(r), l = 0 and 1 (two and six electrons), on the uniform grid of the table:

    [-1/2 d^2/dr^2 + l(l+1)/(2 r^2) + V_loc(r) + V_H(r) + V_xc(n + n_core)] u + sum_j E_j p_j <p_j|u> = e u,

the second derivative by the fourth-order central stencil with the parity of u_l at the origin ((-1)^(l+1)), the
Hartree potential from the radial Poisson equation on the same stencil, the projectors p_j(r) and their energies E_j
as the file gives them, the model core density in the exchange-correlation potential where the file holds one, and the
local-density approximation of Perdew and Zunger (the codes' runs) or of Perdew and Wang (the functional the tables
were generated with).  ``--check`` solves two cases with closed forms on the same stencils.

The pseudopotential files are not part of the library: the runs used ``Ne.psp8`` and ``Ar.psp8`` of the PseudoDojo
table ONCVPSP-LDA-PDv0.4 (M. J. van Setten et al., Comput. Phys. Commun. 226, 39 (2018);
https://github.com/PseudoDojo/ONCVPSP-LDA-PDv0.4), whose SHA-256 digests the output records; given the ONCVPSP
records beside them (``Ne.out``, ``Ar.out``), the output also holds the all-electron levels the tables were fitted to.

Usage: ``python docs/long_runs/2026-12-13_ladder_and_tddft_ground_states/local.py NE.psp8 AR.psp8 [NE.out AR.out]``
       ``python docs/long_runs/2026-12-13_ladder_and_tddft_ground_states/local.py --check``
"""
import hashlib
import json
import math
import os
import re
import sys

import numpy as np
from scipy.sparse import csc_matrix, diags
from scipy.sparse.linalg import eigsh, splu

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data", "pseudo_atom.json")
SOURCE = "PseudoDojo ONCVPSP-LDA-PDv0.4 (https://github.com/PseudoDojo/ONCVPSP-LDA-PDv0.4)"


def second_derivative(n, dr, parity):
    """-1/2 d^2/dr^2 on r_i = i dr, i = 1..n, fourth order, for a function that vanishes at 0 and beyond r_n and has
    the given parity about the origin (the ghost value u(-dr) = parity u(dr))."""
    c = 1.0 / (24.0 * dr * dr)
    main = np.full(n, 30.0 * c)
    main[0] += parity * c
    return diags([np.full(n - 2, c), np.full(n - 1, -16.0 * c), main, np.full(n - 1, -16.0 * c), np.full(n - 2, c)],
                 [-2, -1, 0, 1, 2], format="csc")


def hartree(n_r, r, dr):
    """V_H(r) of the density n(r): U = r V_H solves U'' = -4 pi r n with U(0) = 0 and U = Q beyond the grid."""
    N = r.size
    lap = -2.0 * second_derivative(N, dr, -1.0)                 # d^2/dr^2 with the odd parity of U
    rhs = -4.0 * math.pi * r * n_r
    q = 4.0 * math.pi * float(np.sum(n_r * r * r)) * dr
    c = 1.0 / (12.0 * dr * dr)
    rhs[-1] -= (16.0 * c - c) * q                               # U(r_N + dr) = U(r_N + 2 dr) = Q
    rhs[-2] -= -c * q
    return splu(lap).solve(rhs) / r


def vxc_lda(n, kind):
    """The exchange-correlation potential of the unpolarized local-density approximation: Slater exchange with the
    correlation of Perdew and Zunger (1981) or of Perdew and Wang (1992)."""
    n = np.maximum(n, 1e-30)
    rs = (3.0 / (4.0 * math.pi * n)) ** (1.0 / 3.0)
    vx = -((3.0 * n / math.pi) ** (1.0 / 3.0))
    s = np.sqrt(rs)
    if kind == "pz":
        g, b1, b2 = -0.1423, 1.0529, 0.3334
        A, B, C, D = 0.0311, -0.048, 0.0020, -0.0116
        hi = g * (1.0 + 7.0 / 6.0 * b1 * s + 4.0 / 3.0 * b2 * rs) / (1.0 + b1 * s + b2 * rs) ** 2
        lo = A * np.log(rs) + (B - A / 3.0) + 2.0 / 3.0 * C * rs * np.log(rs) + (2.0 * D - C) / 3.0 * rs
        return vx + np.where(rs >= 1.0, hi, lo)
    if kind != "pw":
        raise ValueError("the correlation is 'pz' or 'pw'")
    A, a1, b1, b2, b3, b4 = 0.0310907, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294
    q0 = -2.0 * A * (1.0 + a1 * rs)
    q1 = 2.0 * A * (b1 * s + b2 * rs + b3 * rs * s + b4 * rs * rs)
    q1p = A * (b1 / s + 2.0 * b2 + 3.0 * b3 * s + 4.0 * b4 * rs)
    ec = q0 * np.log(1.0 + 1.0 / q1)
    dec = -2.0 * A * a1 * np.log(1.0 + 1.0 / q1) - q0 * q1p / (q1 * q1 + q1)
    return vx + ec - rs / 3.0 * dec


def lowest(H, guess):
    """The lowest eigenpair of the sparse symmetric H (shift-invert below the level, from a fixed start vector; the
    state has no node)."""
    w, v = eigsh(H, k=1, sigma=guess, which="LM", v0=np.ones(H.shape[0]))
    u = v[:, 0]
    big = np.abs(u) > 1e-6 * np.abs(u).max()
    if np.any(np.diff(np.sign(u[big])) != 0):
        raise RuntimeError("the state found is not the lowest of its angular momentum (it has a node)")
    return float(w[0]), u


def solve(psp, *, xc="pz", cut=False, r_max=20.0, tol=1e-11, mix=0.4):
    """The outer s and p levels (hartree) of the closed-shell pseudo-atom; ``cut``: the local potential zero beyond
    the table's last radius (from its last value to zero over one grid step, as a linear interpolation of the table
    gives it), else continued as -Z_ion/r."""
    dr = float(psp["step"])
    rt = np.asarray(psp["r"], float)
    r = dr * np.arange(1, int(round(r_max / dr)))
    N, last = r.size, rt.size - 1                               # r[i] = rt[i + 1] up to the table's last row
    r_last = float(rt[-1])

    def on_grid(table):
        out = np.zeros(N)
        out[:last] = np.asarray(table, float)[1:]
        return out

    vloc = on_grid(psp["vloc"])
    if not cut:
        vloc[last:] = -psp["zion"] / r[last:]
    core = on_grid(psp["core"]) if psp["core"] is not None else np.zeros(N)
    n = on_grid(psp["valence"])
    n *= psp["zion"] / (4.0 * math.pi * float(np.sum(n * r * r)) * dr)
    occ = {0: 2.0, 1: 6.0}
    kin, nonlocal_ = {}, {}
    for ll in occ:
        kin[ll] = second_derivative(N, dr, (-1.0) ** (ll + 1)) + diags(ll * (ll + 1) / (2.0 * r * r))
        P = np.array([on_grid(psp["projectors"][ll][:, j]) for j in range(len(psp["ekb"][ll]))])
        m = int(np.max(np.nonzero(np.abs(P).max(axis=0) > 0.0)[0])) + 1
        block = sum(ek * dr * np.outer(P[j, :m], P[j, :m]) for j, ek in enumerate(psp["ekb"][ll]))
        full = np.zeros((m, m)) + block
        nonlocal_[ll] = csc_matrix((full.ravel(), (np.repeat(np.arange(m), m), np.tile(np.arange(m), m))), shape=(N, N))
    e = {0: -2.0, 1: -1.0}
    for it in range(500):
        veff = vloc + hartree(n, r, dr) + vxc_lda(n + core, xc)
        new, nn = {}, np.zeros(N)
        for ll in occ:
            new[ll], u = lowest(kin[ll] + diags(veff) + nonlocal_[ll], e[ll] - 0.5)
            u = u / math.sqrt(float(np.sum(u * u)) * dr)
            nn += occ[ll] * u * u / (4.0 * math.pi * r * r)
        change = max(abs(new[ll] - e[ll]) for ll in occ)
        e = new
        if change < tol:
            break
        n = (1.0 - mix) * n + mix * nn
    else:
        raise RuntimeError("the self-consistency did not converge")
    beyond = r > r_last
    return {"s": e[0], "p": e[1], "iterations": it + 1, "electrons_beyond_the_table": float(4.0 * math.pi * np.sum((nn * r * r)[beyond]) * dr),
            "electrons": float(4.0 * math.pi * np.sum(nn * r * r) * dr)}


def reference_levels(path):
    """The valence levels of an ONCVPSP record's reference configuration ("Test configuration 0": n, l, the
    occupation, the all-electron eigenvalue, the pseudopotential's eigenvalue and their difference), and the
    exchange-correlation functional of the generation (``iexc``)."""
    text = open(path, errors="replace").read()
    i = text.index("Test configuration 0")
    out = {}
    for line in text[i:].splitlines()[1:16]:
        tok = line.replace("D", "E").split()
        if len(tok) == 6 and tok[1] in ("0", "1"):
            out["sp"[int(tok[1])]] = {"all_electron": float(tok[3]), "pseudopotential": float(tok[4])}
        elif out and not tok:
            break
    m = re.search(r"^\s*\S+\s+[\d.]+\s+\d+\s+\d+\s+(-?\d+)\s+psp8", text, re.M)
    if len(out) != 2:
        raise SystemExit(f"{path}: the valence levels of the reference configuration were not found")
    return out, (int(m.group(1)) if m else None)


def check():
    """Closed forms on the same stencils: the isotropic oscillator's lowest s and p levels (3/2 and 5/2), and the
    potential of a Gaussian charge (erf(r)/r)."""
    dr, r_max = 0.01, 12.0
    r = dr * np.arange(1, int(round(r_max / dr)))
    out = {}
    for ll, exact in ((0, 1.5), (1, 2.5)):
        H = second_derivative(r.size, dr, (-1.0) ** (ll + 1)) + diags(0.5 * r * r + ll * (ll + 1) / (2.0 * r * r))
        out[f"oscillator_l{ll}"] = abs(lowest(H, 0.0)[0] - exact)
    n = np.exp(-r * r) / math.pi ** 1.5
    out["gaussian_charge"] = float(np.max(np.abs(hartree(n, r, dr) - np.array([math.erf(x) / x for x in r]))))
    return out


def main(argv):
    if len(argv) == 2 and argv[1] == "--check":
        res = check()
        print(json.dumps(res, indent=1))
        if max(res.values()) > 1e-8:
            raise SystemExit("the stencils miss a closed form by more than 1e-8")
        return
    if len(argv) not in (3, 5):
        raise SystemExit(__doc__)
    from ultrafastq.benchmarks.independent.runners import read_psp8
    out = {"source": SOURCE, "grid": {"step": None, "r_max": 20.0}, "stencil_check": check(), "atoms": {}}
    for k, path in enumerate(argv[1:3]):
        psp = read_psp8(path)
        atom = {10: "Ne", 18: "Ar"}.get(int(round(psp["zatom"])), str(int(round(psp["zatom"]))))
        out["grid"]["step"] = float(psp["step"])
        tail = slice(int(0.9 * psp["mmax"]), int(psp["mmax"]))
        row = {"file": os.path.basename(path), "sha256": hashlib.sha256(open(path, "rb").read()).hexdigest(),
               "zion": psp["zion"], "pspxc": psp["pspxc"], "projectors": psp["nproj"], "model_core_density": psp["core"] is not None,
               "table_ends_at": float(psp["r"][-1]),
               "coulomb_tail_at_the_end": float(np.max(np.abs(psp["r"][tail] * psp["vloc"][tail] + psp["zion"])))}
        for xc in ("pz", "pw"):
            row[xc] = {"coulomb_tail": solve(psp, xc=xc, cut=False), "cut_at_the_table": solve(psp, xc=xc, cut=True)}
        if len(argv) == 5:
            levels, iexc = reference_levels(argv[3 + k])
            row["generation_record"] = {"file": os.path.basename(argv[3 + k]), "iexc": iexc, **levels}
        out["atoms"][atom] = row
    with open(OUT, "w") as f:
        json.dump(out, f, indent=1, sort_keys=True)
        f.write("\n")
    print(f"wrote {OUT}")
    for atom, row in out["atoms"].items():
        for xc in ("pz", "pw"):
            a, b = row[xc]["coulomb_tail"], row[xc]["cut_at_the_table"]
            print(f"  {atom} {xc}: s {a['s']:.6f} p {a['p']:.6f} with the Coulomb tail; s {b['s']:.6f} p {b['p']:.6f} cut at "
                  f"{row['table_ends_at']:.2f} bohr ({a['electrons_beyond_the_table']:.1e} electrons beyond)")


if __name__ == "__main__":
    main(sys.argv)
