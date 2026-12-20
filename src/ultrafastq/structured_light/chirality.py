# SPDX-License-Identifier: MIT
"""Optical chirality: the density C = −(ε₀ω/2) Im(E*·B), its normalized degree, and its distribution under the
quantum fluctuations of a polarization ensemble."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np


def optical_chirality_density(E: np.ndarray, B: np.ndarray, omega: float, *, eps0: float = 1.0) -> np.ndarray:
    """C = −(ε₀ ω / 2) Im(E* · B) for complex field amplitudes (time-harmonic, cycle averaged)."""
    E = np.asarray(E, dtype=complex)
    B = np.asarray(B, dtype=complex)
    return -0.5 * eps0 * float(omega) * np.imag(np.sum(np.conj(E) * B, axis=-1))


def plane_wave_fields(jones: np.ndarray, omega: float, *, c: float = 137.035999) -> tuple:
    """E and B of a plane wave along z with the given Jones vector (E_x, E_y); B = ẑ × E / c."""
    j = np.asarray(jones, dtype=complex)
    E = np.array([j[0], j[1], 0.0])
    B = np.array([-j[1], j[0], 0.0]) / c
    return E, B


def degree_of_chirality(jones: np.ndarray, omega: float = 1.0) -> float:
    """Normalized chirality of a plane wave: C / C_max ∈ [−1, 1]; ±1 for circular, 0 for linear polarization."""
    E, B = plane_wave_fields(jones, omega)
    C = optical_chirality_density(E, B, omega)
    Cmax = 0.5 * omega * np.sum(np.abs(E) ** 2) * np.linalg.norm(B) / max(np.linalg.norm(E), 1e-300)
    return float(C / Cmax) if Cmax > 0 else 0.0


def chirality_distribution(ensemble: Any, *, omega: float = 1.0, key: str = "jones") -> dict:
    """Degree of chirality of every member of a polarization ensemble (e.g. the σ±-Husimi samples), and its
    distribution: mean, standard deviation and the fraction of shots whose chirality has the wrong sign."""
    members = ensemble.members if hasattr(ensemble, "members") else ensemble[key]
    weights = np.asarray(ensemble.weights, float) if hasattr(ensemble, "weights") else np.full(len(members), 1.0 / len(members))
    vals = np.array([degree_of_chirality(m[key] if isinstance(m, dict) else m, omega) for m in members])
    mean = float(weights @ vals)
    var = float(weights @ (vals - mean) ** 2)
    sign = np.sign(mean) if mean != 0 else 1.0
    return {"values": vals, "mean": mean, "std": float(np.sqrt(var)), "wrong_sign_fraction": float(weights @ (np.sign(vals) == -sign))}


def maximally_chiral(omega: float = 1.0) -> dict:
    """The plane-wave configuration of maximal chirality: circular polarization, |C| = C_max."""
    jones = np.array([1.0, 1j]) / np.sqrt(2)
    return {"jones": jones, "degree": degree_of_chirality(jones, omega), "note": "circular polarization saturates |C|/C_max = 1"}


def polarization_ensemble_from_husimi(samples: dict, n: Optional[int] = None) -> Any:
    """Turn the σ±-Husimi samples of chiral_qhhg.polarization_husimi_ensemble (per-shot E_plus, E_minus) into a
    generalized Ensemble of Jones vectors (E_x, E_y) = ((E+ + E-)/√2, i(E+ − E-)/√2)."""
    from ..ensembles import Ensemble
    ep, em = np.asarray(samples["E_plus"]), np.asarray(samples["E_minus"])
    n = ep.size if n is None else int(n)
    members = tuple({"jones": np.array([(ep[k] + em[k]) / np.sqrt(2), 1j * (ep[k] - em[k]) / np.sqrt(2)])} for k in range(n))
    return Ensemble(np.ones(n), members, "parameter", {"scheme": "polarization_husimi"})


__all__ = ["optical_chirality_density", "plane_wave_fields", "degree_of_chirality", "chirality_distribution",
           "maximally_chiral", "polarization_ensemble_from_husimi"]
