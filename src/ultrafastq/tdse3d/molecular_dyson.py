# SPDX-License-Identifier: MIT
"""Dyson orbitals, transition dipoles, orientation averaging and circular dichroism of molecules through PySCF.
PySCF is an optional dependency.

**Dyson orbitals** (:func:`dyson_orbitals`).  The amplitude of removing an electron from the N-electron state |Psi_N>
and leaving the cation in |Psi_{N-1}^f> is the Dyson orbital phi_f(r) = sqrt(N) <Psi_{N-1}^f | Psi_N(r, ...)>; in an
orthonormal orbital basis its coefficients are d_f[p] = <Psi_{N-1}^f | a_p |Psi_N> and its squared norm is the pole
strength.  ``method="koopmans"`` takes the closed-shell Hartree-Fock determinants: the Dyson orbitals are the occupied
canonical orbitals with pole strength one and ionization energies -eps.  ``method="fci"`` solves both states by full
configuration interaction in the canonical orbitals of the neutral (``pyscf.fci``; the annihilator by
``fci.addons.des_a``): the ionization energies are E_f - E_0 and the pole strengths fall below one by correlation and
relaxation.  Over all cation states the pole strengths add up to the number of electrons of the removed spin, N/2 for a
closed shell (the sum rule, exact in any basis).

**Plane-wave transforms and dipoles** (:func:`orbital_fourier`, :func:`orbital_dipole`).  With <r|k> = (2 pi)^(-3/2)
e^{i k.r}, the momentum amplitude is <k|phi> = (2 pi)^(-3/2) phi~(k), phi~(k) = int e^{-i k.r} phi(r) d^3r (PySCF's
analytic transform of the Gaussian basis, ``gto.ft_ao``), and the bound-free dipole of the SFA is
<k| r |phi> = (2 pi)^(-3/2) i grad_k phi~(k) (fourth-order central differences of the analytic transform; a grid
quadrature of int e^{-i k.r} r phi d^3r checks it).

**Orientations** (:func:`orientations`, :func:`orientation_average`).  Directions of a linear molecule's axis on a
Lebedev rule (``scipy.integrate.lebedev_rule``, exact for spherical harmonics up to its degree); full rotations as the
Lebedev directions times a uniform grid of the third Euler angle (exact for its trigonometric polynomials).  Averages of
(n.e)^2 and (n.e)^4 equal 1/3 and 1/5.

**Circular dichroism of the photoelectrons** (:func:`photoelectron_dichroism`).  One-photon ionization by circular light
(polarization (x +- i y)/sqrt2, light along z) in the plane-wave approximation: sigma_+-(k) ~ |eps_+- . d(k)|^2 for the
molecule rotated by R, d_lab(k) = R d(R^T k).  At a fixed orientation the circular dichroism of the angular
distribution (CDAD) is in general non-zero.  Averaged over orientations it vanishes identically, for any orbital, chiral
or not: the helicity-odd part is (i/2)(eps x eps*) . <d x d*>, and the average of k^ . (d x d*) over the sphere |k| = k
is the flux of grad phi~ x grad phi~* = curl(phi~ grad phi~*), which is zero.  Photoelectron circular dichroism (PECD) of
randomly oriented chiral molecules therefore needs the continuum's interaction with the molecule (Dreissigacker and Lein,
Phys. Rev. A 89, 053406 (2014)): the plane-wave SFA predicts none, and the function returns that average as the check.

**Electronic circular dichroism** (:func:`rotatory_strengths`).  Rotatory strengths of the singlet excitations of a
closed-shell molecule (Tamm-Dancoff, i.e. CIS on Hartree-Fock, ``pyscf.tdscf.TDA``) in atomic units,
R_n = Im(<0|mu|n> . <n|m|0>) with mu = -r and m = -L/2, L = -i r x grad:

    length form:    R_n^L = (1/2) <0|r|n> . <0|r x grad|n>,
    velocity form:  R_n^V = (1/(2 w_n)) <0|grad|n> . <0|r x grad|n>   (exact states: <0|r|n> = <0|grad|n> / w_n),

with the gauge origin O of r x grad.  The velocity form is independent of O in any basis (the change is a triple product
with a repeated vector); the length form changes by -(1/2) O . (<0|grad|n> x <0|r|n>), which vanishes only in the complete
basis.  Mirror images have opposite rotatory strengths, and molecules with a mirror plane have none.  The oscillator
strengths are f^L = (2/3) w_n |<0|r|n>|^2 and f^V = (2/(3 w_n)) |<0|grad|n>|^2.
"""
from __future__ import annotations

from typing import Any, Callable, Optional, Sequence, Union, cast

import numpy as np

__all__ = ["PYSCF_AVAILABLE", "build_molecule", "dyson_orbitals", "orbital_fourier", "orbital_dipole", "orientations",
           "orientation_average", "photoelectron_dichroism", "rotatory_strengths", "axis_distribution_average"]

try:
    import pyscf  # noqa: F401
    PYSCF_AVAILABLE = True
except ImportError:                                                  # pragma: no cover
    PYSCF_AVAILABLE = False


def _need_pyscf() -> None:
    if not PYSCF_AVAILABLE:                                          # pragma: no cover
        raise ImportError("PySCF is an optional dependency: pip install pyscf")


def build_molecule(atoms: Union[str, Sequence[tuple[str, Sequence[float]]]], *, basis: str = "cc-pvdz", charge: int = 0, spin: int = 0,
                   unit: str = "Bohr") -> Any:
    """A PySCF ``Mole`` from [(symbol, (x, y, z)), ...] (or a PySCF geometry string)."""
    _need_pyscf()
    from pyscf import gto
    if isinstance(atoms, str):
        geom = atoms
    else:
        geom = "; ".join(f"{s} {float(x):.12f} {float(y):.12f} {float(z):.12f}" for s, (x, y, z) in atoms)
    return gto.M(atom=geom, basis=basis, charge=int(charge), spin=int(spin), unit=unit, verbose=0)


def dyson_orbitals(mol: Any, *, method: str = "fci", n_states: int = 4, max_determinants: float = 4e6) -> dict[str, Any]:
    """Dyson orbitals of the closed-shell molecule ``mol`` (a PySCF ``Mole``) for its ``n_states`` lowest cation states
    (module docstring).  Returns the ionization energies (hartree), the pole strengths, the Dyson orbitals in the atomic
    basis (rows), their coefficients in the canonical orbitals of the neutral, the energies of the neutral and of the
    cation states, and the method."""
    _need_pyscf()
    from pyscf import ao2mo, fci, scf
    from pyscf.fci import addons
    if mol.spin != 0:
        raise ValueError("the neutral must be a closed shell (spin 0)")
    mf = scf.RHF(mol).run()
    C = np.asarray(mf.mo_coeff)
    norb = C.shape[1]
    nocc = int(round(mol.nelectron)) // 2
    if method == "koopmans":
        idx = list(range(nocc - 1, max(nocc - 1 - int(n_states), -1), -1))
        d = np.zeros((len(idx), norb))
        for i, p in enumerate(idx):
            d[i, p] = 1.0
        ie = -np.asarray(mf.mo_energy)[idx]
        return {"method": "koopmans", "ionization_energies": ie, "pole_strengths": np.ones(len(idx)), "mo_coefficients": d,
                "ao_coefficients": d @ C.T, "e_neutral": float(mf.e_tot), "e_cation": float(mf.e_tot) + ie, "mo_coeff": C, "mol": mol}
    if method != "fci":
        raise ValueError("method is 'fci' or 'koopmans'")
    from math import comb
    if comb(norb, nocc) ** 2 > float(max_determinants):
        raise ValueError(f"{comb(norb, nocc) ** 2:.2e} determinants exceed max_determinants; use a smaller basis or 'koopmans'")
    h1 = C.T @ mf.get_hcore() @ C
    eri = ao2mo.kernel(mol, C)
    solver = fci.direct_spin1.FCI()
    solver.conv_tol = 1e-12
    e0, c0 = solver.kernel(h1, eri, norb, (nocc, nocc), ecore=mol.energy_nuc())
    n_cat = min(int(n_states), comb(norb, nocc - 1) * comb(norb, nocc))
    ec, cc = solver.kernel(h1, eri, norb, (nocc - 1, nocc), ecore=mol.energy_nuc(), nroots=n_cat)
    ec, cc = np.atleast_1d(ec), (cc if isinstance(cc, list) else [cc])
    removed = [addons.des_a(c0, norb, (nocc, nocc), p).ravel() for p in range(norb)]
    d = np.array([[float(np.dot(np.asarray(cf).ravel(), r)) for r in removed] for cf in cc])
    return {"method": "fci", "ionization_energies": np.asarray(ec) - float(e0), "pole_strengths": np.sum(d**2, axis=1),
            "mo_coefficients": d, "ao_coefficients": d @ C.T, "e_neutral": float(e0), "e_cation": np.asarray(ec), "mo_coeff": C, "mol": mol}


def orbital_fourier(mol: Any, coeff_ao: np.ndarray, k: np.ndarray) -> np.ndarray:
    """phi~(k) = int e^{-i k.r} phi(r) d^3r of the orbital with atomic-basis coefficients ``coeff_ao`` at the momenta
    ``k`` (rows, a.u.)."""
    _need_pyscf()
    from pyscf.gto import ft_ao
    k = np.atleast_2d(np.asarray(k, float))
    return cast(np.ndarray, ft_ao.ft_ao(mol, k) @ np.asarray(coeff_ao))


def orbital_dipole(mol: Any, coeff_ao: np.ndarray, k: np.ndarray, *, h: float = 2e-3) -> np.ndarray:
    """The bound-free dipole <k| r |phi> = (2 pi)^(-3/2) i grad_k phi~(k) at the momenta ``k`` (rows), shape (n_k, 3)."""
    k = np.atleast_2d(np.asarray(k, float))
    out = np.empty((k.shape[0], 3), complex)
    for a in range(3):
        e = np.zeros(3)
        e[a] = h
        f = [orbital_fourier(mol, coeff_ao, k + s * e) for s in (-2, -1, 1, 2)]
        out[:, a] = (f[0] - 8 * f[1] + 8 * f[2] - f[3]) / (12 * h)
    return cast(np.ndarray, 1j * out / (2 * np.pi) ** 1.5)


def orientations(degree: int = 17, n_gamma: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Orientations for averages: with ``n_gamma = 0`` the Lebedev directions of the given degree (unit vectors, weights
    adding to one); otherwise rotation matrices R = R_z(alpha) R_y(beta) R_z(gamma) with (alpha, beta) from the Lebedev
    directions and ``n_gamma`` uniform gamma, weights adding to one."""
    from scipy.integrate import lebedev_rule
    x, w = lebedev_rule(int(degree))
    n = np.asarray(x).T
    w = np.asarray(w) / np.sum(w)
    if not n_gamma:
        return n, w
    beta = np.arccos(np.clip(n[:, 2], -1.0, 1.0))
    alpha = np.arctan2(n[:, 1], n[:, 0])
    gam = 2 * np.pi * np.arange(int(n_gamma)) / int(n_gamma)

    def rz(a: float) -> np.ndarray:
        c, s = np.cos(a), np.sin(a)
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

    def ry(b: float) -> np.ndarray:
        c, s = np.cos(b), np.sin(b)
        return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
    R = np.array([rz(a) @ ry(b) @ rz(g) for a, b in zip(alpha, beta) for g in gam])
    W = np.repeat(w, len(gam)) / len(gam)
    return R, W


def orientation_average(values: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """The weighted average over the first axis (the orientations of :func:`orientations`)."""
    return np.tensordot(np.asarray(weights), np.asarray(values), axes=(0, 0))


def axis_distribution_average(f: Callable[[float], float], rho: Callable[[float], float], n: int = 64) -> float:
    """The average of f(theta) over an axially symmetric distribution rho(theta) of the molecular axis (not normalized),
    with the weight sin(theta) dtheta on n Gauss-Legendre nodes in cos(theta)."""
    x, w = np.polynomial.legendre.leggauss(int(n))
    th = np.arccos(x)
    r = np.asarray([rho(t) for t in th], float)
    v = np.asarray([f(t) for t in th], float)
    return float(np.sum(w * r * v) / np.sum(w * r))


def photoelectron_dichroism(mol: Any, coeff_ao: np.ndarray, k: float, *, degree: int = 17, n_gamma: int = 8,
                            n_theta: int = 9, fixed: Optional[np.ndarray] = None) -> dict[str, Any]:
    """Circular dichroism of one-photon ionization from the orbital in the plane-wave approximation (module docstring), at
    the photoelectron momentum ``k``: the orientation-averaged cross sections sigma_+- at ``n_theta`` emission angles
    from the light axis (z) in the x-z plane, their dichroism (sigma_+ - sigma_-) relative to the largest (sigma_+ +
    sigma_-)/2, and the same at the fixed orientation ``fixed`` (a rotation matrix; identity by default)."""
    R, W = orientations(degree, n_gamma)
    th = np.linspace(0.0, np.pi, int(n_theta))
    k_lab = float(k) * np.stack([np.sin(th), np.zeros_like(th), np.cos(th)], axis=1)
    eps = {+1: np.array([1.0, 1j, 0.0]) / np.sqrt(2.0), -1: np.array([1.0, -1j, 0.0]) / np.sqrt(2.0)}

    def sigma(Rs: np.ndarray) -> dict[int, np.ndarray]:
        """sigma_+- for the rotations Rs (n_R, 3, 3), all momenta in one batch: (n_R, n_theta) each."""
        k_mol = np.einsum("tj,rji->rti", k_lab, Rs)                  # R^T k for every rotation
        d_mol = orbital_dipole(mol, coeff_ao, k_mol.reshape(-1, 3)).reshape(len(Rs), len(th), 3)
        d_lab = np.einsum("rij,rtj->rti", Rs, d_mol)                 # R d
        return {h: np.abs(d_lab @ e) ** 2 for h, e in eps.items()}
    acc = {h: np.einsum("r,rt->t", W, v) for h, v in sigma(R).items()}
    scale = float(np.max(0.5 * (acc[+1] + acc[-1])))
    fx = {h: v[0] for h, v in sigma((np.eye(3) if fixed is None else np.asarray(fixed, float))[None]).items()}
    scale_fx = float(np.max(0.5 * (fx[+1] + fx[-1])))
    return {"theta": th, "sigma_plus": acc[+1], "sigma_minus": acc[-1],
            "dichroism_averaged": float(np.max(np.abs(acc[+1] - acc[-1])) / scale),
            "dichroism_fixed": float(np.max(np.abs(fx[+1] - fx[-1])) / scale_fx), "n_orientations": len(W)}


def rotatory_strengths(mol: Any, *, nstates: int = 6, origin: Sequence[float] = (0.0, 0.0, 0.0)) -> dict[str, Any]:
    """Excitation energies, rotatory strengths (length and velocity forms, a.u.) and oscillator strengths of the lowest
    ``nstates`` singlet excitations of a closed-shell molecule (TDA on RHF), with the gauge origin ``origin`` (bohr) of
    r x grad (module docstring).  Also returns the transition moments <0|r|n>, <0|grad|n> and <0|r x grad|n>."""
    _need_pyscf()
    from pyscf import scf, tdscf
    mf = scf.RHF(mol).run()
    td = tdscf.TDA(mf)
    td.nstates = int(nstates)
    td.run()
    w = np.asarray(td.e)
    with mol.with_common_orig(np.zeros(3)):
        r_ao = mol.intor_symmetric("int1e_r", comp=3)
    with mol.with_common_orig(np.asarray(origin, float)):
        rxg_ao = mol.intor("int1e_cg_irxp", comp=3, hermi=2)         # <mu| r x grad |nu> about the origin (real, antisymmetric)
    grad_ao = -mol.intor("int1e_ipovlp", comp=3, hermi=2)            # int1e_ipovlp = <grad mu | nu> = -<mu| grad |nu>
    r0n = td._contract_multipole(r_ao, hermi=True)
    g0n = td._contract_multipole(grad_ao, hermi=False)
    m0n = td._contract_multipole(rxg_ao, hermi=False)
    RL = 0.5 * np.einsum("nd,nd->n", r0n, m0n)
    RV = 0.5 / w * np.einsum("nd,nd->n", g0n, m0n)
    return {"energies": w, "R_length": RL, "R_velocity": RV, "f_length": 2.0 / 3.0 * w * np.sum(r0n**2, axis=1),
            "f_velocity": 2.0 / (3.0 * w) * np.sum(g0n**2, axis=1), "r_0n": r0n, "grad_0n": g0n, "rxgrad_0n": m0n,
            "origin": np.asarray(origin, float)}
