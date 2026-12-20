# SPDX-License-Identifier: MIT
"""Wannier90 Hamiltonians (``seedname_hr.dat``) as tight-binding models.

The file lists, after a header line, the number of Wannier functions, the number of lattice vectors R, their degeneracy
weights (15 per line), and lines ``R1 R2 R3 m n Re Im`` with H_mn(R) in eV (m, n from 1).  Wannier90's Bloch Hamiltonian
is H(k) = sum_R exp(i k.R) H(R) / deg(R).  The file holds neither the lattice vectors nor the Wannier centres, so they
are given (in angstrom; the centres from ``seedname_centres.xyz``).  With the centres as orbital positions the model
uses the orbital-phase convention of :class:`TightBinding`: the same bands, and a minimal coupling k -> k + A that
includes the intracell (diagonal-position) dipoles.  Off-diagonal position matrix elements (``seedname_r.dat``: lines
``R1 R2 R3 m n Re x Im x Re y Im y Re z Im z`` in angstrom, without degeneracy weights, which come from ``_hr.dat`` as in
Wannier90's own interpolation) give the model's intracell connection (``r_path``); the Wannier centres then default to
the diagonal of r(0).
"""
from __future__ import annotations

from pathlib import Path as _Path
from typing import Optional

import numpy as np

from .tight_binding import TightBinding

__all__ = ["read_wannier90_hr", "write_wannier90_hr", "read_wannier90_r", "write_wannier90_r", "HARTREE_EV", "BOHR_ANGSTROM"]

HARTREE_EV = 27.211386245988
BOHR_ANGSTROM = 0.529177210903


def read_wannier90_r(path: str, *, dim: int = 3, degeneracies: Optional[dict] = None) -> dict:
    """Position matrix elements r_mn(R) (bohr) from a ``_r.dat`` file: cell index (first ``dim`` components) -> (N, N,
    dim).  ``degeneracies`` (R -> weight, from ``_hr.dat``) divides each block, as for the Hamiltonian."""
    lines = _Path(path).read_text().split("\n")
    num_wann, nrpts = int(lines[1].split()[0]), int(lines[2].split()[0])
    blocks: dict = {}
    for line in lines[3:]:
        parts = line.split()
        if len(parts) < 11:
            continue
        R = tuple(int(x) for x in parts[:3])
        if R not in blocks:
            blocks[R] = np.zeros((num_wann, num_wann, 3), complex)
        m, n = int(parts[3]) - 1, int(parts[4]) - 1
        v = [float(x) for x in parts[5:11]]
        blocks[R][m, n, :] = np.array([v[0] + 1j * v[1], v[2] + 1j * v[3], v[4] + 1j * v[5]]) / BOHR_ANGSTROM
    if len(blocks) != nrpts:
        raise ValueError(f"{len(blocks)} lattice vectors found, {nrpts} declared")
    out = {}
    for R, b in blocks.items():
        if any(R[i] != 0 for i in range(dim, 3)):
            raise ValueError(f"lattice vector {R} has components beyond the {dim} kept directions")
        w = float((degeneracies or {}).get(R, 1))
        key = tuple(R[:dim])
        out[key] = out.get(key, 0.0) + b[:, :, :dim] / w
    return out


def write_wannier90_r(model: TightBinding, path: str, *, degeneracies: Optional[dict] = None, header: str = "written by ultrafastq") -> str:
    """Write a model's position elements in the ``_r.dat`` format (angstrom; R and the vector padded to three
    components; each block multiplied by its weight, so that reading with the ``_hr.dat`` weights divides it back)."""
    if not model.position_elements:
        raise ValueError("the model has no position elements")
    keys = list(model.position_elements)
    out = [header, f"{model.n_bands:12d}", f"{len(keys):12d}"]
    for k in keys:
        R = list(k) + [0] * (3 - len(k))
        w = int((degeneracies or {}).get(k, 1))
        P = np.asarray(model.position_elements[k], complex).reshape(model.n_bands, model.n_bands, model.dim) * w * BOHR_ANGSTROM
        for n in range(model.n_bands):
            for m in range(model.n_bands):
                v = list(P[m, n]) + [0.0] * (3 - model.dim)
                out.append(f"{R[0]:5d}{R[1]:5d}{R[2]:5d}{m + 1:5d}{n + 1:5d}" + "".join(f"{c.real:22.14e}{c.imag:22.14e}" for c in np.asarray(v, complex)))
    open(path, "w").write("\n".join(out) + "\n")
    return path


def read_wannier90_hr(path: str, lattice_angstrom, *, centres_angstrom=None, dim: Optional[int] = None,
                      name: Optional[str] = None, r_path: Optional[str] = None) -> TightBinding:
    """A :class:`TightBinding` (hartree, bohr) from a Wannier90 ``_hr.dat`` file.  ``dim`` keeps the first ``dim``
    lattice directions (default: those of ``lattice_angstrom``); the R components of the others must vanish."""
    lat = np.atleast_2d(np.asarray(lattice_angstrom, float))
    d = int(dim) if dim is not None else lat.shape[0]
    lines = _Path(path).read_text().split("\n")
    num_wann = int(lines[1].split()[0])
    nrpts = int(lines[2].split()[0])
    deg, row = [], 3
    while len(deg) < nrpts:
        deg += [int(x) for x in lines[row].split()]
        row += 1
    blocks: dict = {}
    order = []
    for line in lines[row:]:
        parts = line.split()
        if len(parts) < 7:
            continue
        R = tuple(int(x) for x in parts[:3])
        if R not in blocks:
            if len(order) >= nrpts:
                raise ValueError("more lattice vectors than declared")
            blocks[R] = np.zeros((num_wann, num_wann), complex)
            order.append(R)
        m, n = int(parts[3]) - 1, int(parts[4]) - 1
        blocks[R][m, n] = (float(parts[5]) + 1j * float(parts[6])) / HARTREE_EV
    if len(order) != nrpts:
        raise ValueError(f"{len(order)} lattice vectors found, {nrpts} declared")
    hop = {}
    for R, w in zip(order, deg):
        if any(R[i] != 0 for i in range(d, 3)):
            raise ValueError(f"lattice vector {R} has components beyond the {d} kept directions")
        key = tuple(R[:d])
        hop[key] = hop.get(key, 0.0) + blocks[R] / float(w)
    lattice = lat[:d, :d] / BOHR_ANGSTROM
    pos = None if centres_angstrom is None else np.atleast_2d(np.asarray(centres_angstrom, float))[:, :d] / BOHR_ANGSTROM
    pe = read_wannier90_r(r_path, dim=d, degeneracies=dict(zip(order, deg))) if r_path is not None else None
    return TightBinding(hop, lattice, positions=pos, name=name or f"Wannier90 model ({path})", position_elements=pe,
                        meta={"source": "wannier90_hr", "path": str(path), "num_wann": num_wann, "nrpts": nrpts,
                              "r_path": None if r_path is None else str(r_path)})


def write_wannier90_hr(model: TightBinding, path: str, *, degeneracies: Optional[dict] = None,
                       header: str = "written by ultrafastq") -> str:
    """Write a model in the ``_hr.dat`` format (eV; R padded to three components).  ``degeneracies`` maps cell indices
    to weights w; H(R) is then written as w t(R), so that reading divides it back."""
    keys = list(model.hoppings)
    deg = [int((degeneracies or {}).get(k, 1)) for k in keys]
    out = [header, f"{model.n_bands:12d}", f"{len(keys):12d}"]
    for i in range(0, len(deg), 15):
        out.append("".join(f"{w:5d}" for w in deg[i:i + 15]))
    for k, w in zip(keys, deg):
        R = list(k) + [0] * (3 - len(k))
        H = np.atleast_2d(np.asarray(model.hoppings[k], complex)) * w * HARTREE_EV
        for n in range(model.n_bands):
            for m in range(model.n_bands):
                out.append(f"{R[0]:5d}{R[1]:5d}{R[2]:5d}{m + 1:5d}{n + 1:5d}{H[m, n].real:22.14e}{H[m, n].imag:22.14e}")
    open(path, "w").write("\n".join(out) + "\n")
    return path
