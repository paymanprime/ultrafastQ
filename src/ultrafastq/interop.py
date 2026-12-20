# SPDX-License-Identifier: MIT
"""Interoperability of Gaussian objects.

Conventions differ between CV libraries in three places: ħ (the vacuum
quadrature variance: ½ for ħ = 1 as here, 1 for ħ = 2 as in Strawberry
Fields, The Walrus and MrMustard), the ordering of quadratures
(interleaved ``x₁p₁x₂p₂…`` here, block ``x₁x₂…p₁p₂…`` in the three
libraries) and the sign/definition of the symplectic form.
:func:`to_convention` / :func:`from_convention` convert mean vectors and
covariance matrices between these conventions, :func:`export_gaussian` /
:func:`import_gaussian` write and read a self-describing ``npz`` (or JSON)
file with the convention recorded, and, when the external packages are
installed, :func:`walrus_oracle` and :func:`strawberryfields_oracle`
compute reference quantities (photon-number probabilities, means) for use
as oracles in the test suite (skipped otherwise).  QuantumOptics.jl has no
standard Gaussian container; the exported file uses ħ = 1 and block
ordering, which its users can load with ``NPZ.jl``.
"""

from __future__ import annotations

import json
from typing import Optional

import numpy as np

from .gaussian_multimode import MultimodeGaussianState

CONVENTIONS = {
    "ultrafastq": {"hbar": 1.0, "ordering": "xpxp"},
    "strawberryfields": {"hbar": 2.0, "ordering": "xxpp"},
    "thewalrus": {"hbar": 2.0, "ordering": "xxpp"},
    "mrmustard": {"hbar": 2.0, "ordering": "xxpp"},
    "quantumoptics_jl": {"hbar": 1.0, "ordering": "xxpp"},
}


def _perm(n: int, to_block: bool) -> np.ndarray:
    idx = np.arange(2 * n)
    if to_block:
        return np.concatenate([idx[0::2], idx[1::2]])          # xpxp -> xxpp
    out = np.empty(2 * n, int)
    out[0::2] = np.arange(n)
    out[1::2] = np.arange(n) + n
    return out                                                  # xxpp -> xpxp


def to_convention(state: MultimodeGaussianState, target: str = "strawberryfields") -> dict:
    """Mean and covariance of ``state`` in the target library's convention."""
    conv = CONVENTIONS[target]
    n = state.n_modes
    scale = conv["hbar"] / 1.0          # vacuum variance ½ → ħ/2
    mean, cov = np.asarray(state.mean, float) * np.sqrt(scale), np.asarray(state.cov, float) * scale
    if conv["ordering"] == "xxpp":
        p = _perm(n, True)
        mean, cov = mean[p], cov[np.ix_(p, p)]
    return {"mean": mean, "cov": cov, "hbar": conv["hbar"], "ordering": conv["ordering"], "n_modes": n}


def from_convention(mean: np.ndarray, cov: np.ndarray, source: str = "strawberryfields") -> MultimodeGaussianState:
    conv = CONVENTIONS[source]
    mean, cov = np.asarray(mean, float), np.asarray(cov, float)
    n = len(mean) // 2
    if conv["ordering"] == "xxpp":
        p = _perm(n, False)
        mean, cov = mean[p], cov[np.ix_(p, p)]
    scale = 1.0 / conv["hbar"]
    return MultimodeGaussianState(mean * np.sqrt(scale), cov * scale)


def export_gaussian(state: MultimodeGaussianState, path: str, target: str = "ultrafastq") -> str:
    d = to_convention(state, target)
    meta = {"library": "ultrafastq", "target_convention": target, "hbar": d["hbar"], "ordering": d["ordering"], "n_modes": d["n_modes"]}
    if path.endswith(".json"):
        with open(path, "w") as f:
            json.dump({"mean": d["mean"].tolist(), "cov": d["cov"].tolist(), **meta}, f)
    else:
        np.savez(path, mean=d["mean"], cov=d["cov"], meta=json.dumps(meta))
    return path


def import_gaussian(path: str) -> MultimodeGaussianState:
    if path.endswith(".json"):
        with open(path) as f:
            d = json.load(f)
        mean, cov, target = np.array(d["mean"]), np.array(d["cov"]), d["target_convention"]
    else:
        d = np.load(path, allow_pickle=False)
        meta = json.loads(str(d["meta"]))
        mean, cov, target = d["mean"], d["cov"], meta["target_convention"]
    return from_convention(mean, cov, target)


def walrus_oracle(state: MultimodeGaussianState, n_max: int = 6) -> Optional[dict]:
    """Photon-number probabilities from The Walrus (if installed)."""
    try:
        from thewalrus.quantum import probabilities
    except ImportError:
        return None
    d = to_convention(state, "thewalrus")
    p = probabilities(d["mean"], d["cov"], n_max + 1, hbar=2.0)
    return {"probabilities": np.asarray(p), "convention": "thewalrus"}


def strawberryfields_oracle(state: MultimodeGaussianState) -> Optional[dict]:
    """Mean photon numbers via Strawberry Fields' Gaussian backend (if installed)."""
    try:
        import strawberryfields as sf
    except ImportError:
        return None
    d = to_convention(state, "strawberryfields")
    prog = sf.Program(state.n_modes)
    with prog.context as q:
        sf.ops.Gaussian(d["cov"], d["mean"]) | q
    eng = sf.Engine("gaussian")
    res = eng.run(prog)
    return {"mean_photons": [res.state.mean_photon(k)[0] for k in range(state.n_modes)], "convention": "strawberryfields"}


def photon_number_moments_internal(state: MultimodeGaussianState) -> dict:
    """Internal reference for oracle comparisons: per-mode ⟨n⟩ from the
    Gaussian moments."""
    from .gaussian_multimode.mixture import gaussian_mode_moments
    return {"mean_photons": [gaussian_mode_moments(state.reduced_single(k))["mean_n"] for k in range(state.n_modes)]}
