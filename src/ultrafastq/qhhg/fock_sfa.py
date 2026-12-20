# SPDX-License-Identifier: MIT
"""Exact Fock-space route to the harmonic quantum state.

The driving mode is kept as a quantized field rather than replaced by an
ensemble of classical amplitudes.  In the displaced frame the harmonic
amplitude is a function of the driver's field operator; expanded to
second order in the amplitude quadrature it is a polynomial in the single
Hermitian operator ``δq̂ = (a + a† − 2√n̄)/(2√n̄)`` (the relative amplitude
fluctuation), so the generator of the harmonic emission commutes with
itself at different times and the evolution is an exact **conditional
displacement**

    U = Σ_k |x_k⟩⟨x_k| ⊗ D(g f(x_k)) ,   f(x) = ᾱ_q + α_q' x + ½ α_q'' x² ,

with ``|x_k⟩`` the eigenvectors of ``δq̂`` in the truncated Fock space and
the response derivatives supplied by
:func:`ultrafastq.qhhg.response_derivatives`.  The joint state

    |Ψ⟩ = Σ_k c_k |x_k⟩ ⊗ |g f(x_k)⟩ ,  c_k = ⟨x_k|ψ_drive⟩ ,

is then available in closed form, which gives both the traced harmonic observables and the **joint** driver–harmonic
photon-number distribution ``P(n_d, n_q) = |Σ_k c_k ⟨n_d|x_k⟩⟨n_q|g f(x_k)⟩|²``. An ensemble of classical driver samples
is compared with it in :func:`husimi_validity_report`, and the outcome depends on the phase-space function the
samples are drawn from.  Wigner samples of the amplitude quadrature give the traced harmonic numbers exactly (the
Wigner marginal of a quadrature is its distribution) and, with the symmetrically ordered photon number of each
sample, the joint distribution up to a distance that falls with n̄.  Husimi samples carry one vacuum term too many:
the traced numbers are off by relative order 1/n̄, the driver's noise and the driver–harmonic mutual information are
doubled.  The P function of a coherent driver is a point: the classical amplitude, and no correlation (Gorlach,
Neufeld, Rivera, Cohen, Kaminer, Nat. Commun. 11, 4598 (2020); Gorlach et al., Nat. Phys. 19, 1689 (2023); the
failure of the Q-representation for joint electron–photon observables is the point of arXiv:2512.15458).

Scope.  One driving mode and one harmonic mode at a time; the coupling is
expanded in the amplitude quadrature to ``expansion_order`` (the phase
quadrature does not commute with it and is carried by the Gaussian route
instead); the driver is not depleted, so this route conserves the driver
photon number and does not close the energy budget.  The Fock truncation
limits it to mean photon numbers of order ``n_max``, which is the regime
in which the ensemble picture is questionable and therefore the regime
worth testing.
"""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.special import gammaln


def _fock_ladder(n_max: int) -> np.ndarray:
    n = int(n_max) + 1
    a = np.zeros((n, n))
    a[np.arange(n - 1), np.arange(1, n)] = np.sqrt(np.arange(1, n))
    return a


def driver_fock_vector(kind: str = "coherent", nbar: float = 25.0, n_max: int = 120,
                       squeezing: float = 0.0) -> dict:
    """State vector (or diagonal density matrix) of the driving mode in the
    truncated Fock basis: ``"coherent"``, ``"fock"``, ``"thermal"`` or
    ``"squeezed_coherent"`` (amplitude squeezing on a real amplitude)."""
    n = int(n_max) + 1
    k = np.arange(n)
    if kind == "coherent":
        alpha = np.sqrt(float(nbar))
        log = -0.5 * alpha**2 + k * np.log(max(alpha, 1e-300)) - 0.5 * gammaln(k + 1)
        psi = np.exp(log)
        return {"psi": psi / np.linalg.norm(psi), "pure": True, "nbar": float(nbar), "kind": kind}
    if kind == "fock":
        psi = np.zeros(n)
        psi[min(int(round(nbar)), n - 1)] = 1.0
        return {"psi": psi, "pure": True, "nbar": float(int(round(nbar))), "kind": kind}
    if kind == "thermal":
        p = (float(nbar) / (1.0 + float(nbar))) ** k / (1.0 + float(nbar))
        return {"probabilities": p / p.sum(), "pure": False, "nbar": float(nbar), "kind": kind}
    if kind == "squeezed_coherent":
        # amplitude-squeezed state built by acting with the squeezing generator on a coherent state
        from scipy.linalg import expm
        a = _fock_ladder(n_max)
        S = expm(0.5 * float(squeezing) * (a @ a - a.conj().T @ a.conj().T))
        base = driver_fock_vector("coherent", nbar, n_max)["psi"]
        psi = S @ base
        return {"psi": psi / np.linalg.norm(psi), "pure": True, "nbar": float(nbar), "kind": kind,
                "squeezing": float(squeezing)}
    raise ValueError("kind must be coherent, fock, thermal or squeezed_coherent")


def _coherent_column(beta: complex, n_h: int) -> np.ndarray:
    k = np.arange(int(n_h) + 1)
    b = complex(beta)
    log = -0.5 * abs(b) ** 2 + k * np.log(abs(b) + 1e-300) - 0.5 * gammaln(k + 1)
    return np.exp(log) * np.exp(1j * np.angle(b) * k)


def fock_sfa_state(deriv: dict, driver: dict, order_index: int = 0, coupling: float = 1.0,
                   n_h: Optional[int] = None, expansion_order: int = 2, typed: bool = False) -> dict:
    """Exact joint driver–harmonic state for one harmonic order.

    ``deriv`` is the output of :func:`response_derivatives` and ``driver``
    that of :func:`driver_fock_vector`."""
    psi = driver.get("psi")
    if psi is None:
        raise ValueError("this route needs a pure driver state; thermal drivers enter as a mixture of coherent states")
    n_max = len(psi) - 1
    nbar = max(float(driver["nbar"]), 1e-9)
    a = _fock_ladder(n_max)
    X = (a + a.T) / (2.0 * np.sqrt(nbar)) - np.eye(n_max + 1)          # relative amplitude fluctuation
    x, V = np.linalg.eigh(X)
    c = V.T @ psi                                                       # amplitudes in the quadrature basis
    a0 = complex(deriv["alpha0"][order_index])
    d1 = complex(deriv["d1"][0][order_index])
    d2 = complex(deriv["d2"][0, 0][order_index]) if expansion_order >= 2 else 0.0
    f = a0 + d1 * x + 0.5 * d2 * x**2
    beta = float(coupling) * f
    if n_h is None:
        n_h = int(min(80, max(12, 6 * np.sqrt(np.max(np.abs(beta)) ** 2 + 1) + np.max(np.abs(beta)) ** 2)))
    cols = np.array([_coherent_column(b, n_h) for b in beta])           # (n_x, n_h+1)
    w_q = np.abs(V.T @ psi) ** 2                                        # weight of each quadrature eigenvalue
    miss = np.abs(1.0 - np.sum(np.abs(cols) ** 2, axis=1))
    trunc = float(np.sum(w_q * miss))                                   # weighted: the tails carry no population
    joint = (c[:, None, None] * V.T[:, :, None] * cols[:, None, :])     # (k, n_d, n_q) terms
    amp = np.einsum("kdq->dq", joint)                                   # coherent sum over the quadrature basis
    P = np.abs(amp) ** 2
    P = P / P.sum()
    w = np.abs(c) ** 2
    n_q = np.arange(n_h + 1)
    mean_q = float(np.sum(P.sum(axis=0) * n_q))
    var_q = float(np.sum(P.sum(axis=0) * n_q**2) - mean_q**2)
    Pd = P.sum(axis=1)
    Pq = P.sum(axis=0)
    mi = float(np.sum(P * np.log2(np.maximum(P, 1e-300) / np.maximum(np.outer(Pd, Pq), 1e-300))))
    q_var = float(np.sum(w_q * x**2) - np.sum(w_q * x) ** 2)
    out = {"quadrature_variance": q_var, "joint_distribution": P, "p_driver": Pd, "p_harmonic": Pq, "photons": mean_q,
           "variance": var_q, "mandel_q": float(var_q / mean_q - 1.0) if mean_q > 0 else float("nan"),
           "mutual_information_bits": mi, "quadrature": x, "quadrature_weights": w,
           "displacements": beta, "coupling": float(coupling), "n_max": int(n_max), "n_h": int(n_h),
           "truncation_residual": trunc, "order": int(deriv["orders"][order_index]),
           "driver_kind": driver.get("kind", "?"), "nbar": nbar,
           "scope": ("exact conditional-displacement solution of the quantized-driver problem for one harmonic mode; "
                     "second-order expansion in the amplitude quadrature, no driver depletion, so the driver photon "
                     "number is conserved and the energy budget is not closed")}
    if typed:
        return out
    return out


def joint_photon_electron_distribution(deriv: dict, driver: dict, order_index: int = 0, **kw) -> dict:
    """Joint driver–harmonic photon-number distribution with its marginals,
    correlation coefficient and mutual information."""
    s = fock_sfa_state(deriv, driver, order_index, **kw)
    P = s["joint_distribution"]
    nd = np.arange(P.shape[0])
    nq = np.arange(P.shape[1])
    md = float(np.sum(P.sum(axis=1) * nd))
    mq = float(np.sum(P.sum(axis=0) * nq))
    cov = float(np.einsum("dq,d,q->", P, nd, nq) - md * mq)
    sd = float(np.sqrt(max(np.sum(P.sum(axis=1) * nd**2) - md**2, 0.0)))
    sq = float(np.sqrt(max(np.sum(P.sum(axis=0) * nq**2) - mq**2, 0.0)))
    return {**s, "mean_driver": md, "mean_harmonic": mq, "covariance": cov,
            "correlation": float(cov / (sd * sq)) if sd * sq > 0 else 0.0}


#: the phase-space samplings of a coherent driver's relative amplitude δq: its standard deviation in units of
#: 1/√n̄ and the ordering correction of the photon number n̄(1 + δq)² − c of a sample
_SAMPLINGS = {"wigner": (0.5, 0.25), "husimi": (np.sqrt(0.5), 0.5), "p": (0.0, 0.0)}


def ensemble_joint_distribution(deriv: dict, driver: dict, order_index: int = 0, coupling: float = 1.0,
                                n_samples: int = 400, n_h: Optional[int] = None,
                                rng: Optional[np.random.Generator] = None, *, sampling: str = "wigner") -> dict:
    """The joint distribution as an ensemble of classical driver samples builds it: at a fixed sample the harmonic
    is the coherent state |g f(δq)⟩ and the driver has the sample's photon number, so the joint distribution is a
    *mixture of products* rather than a coherent superposition.  For a coherent driver, whose relative amplitude δq
    is sampled from one of its phase-space distributions:

    * ``sampling="wigner"`` (default): δq ~ N(0, 1/(4n̄)).  The Wigner marginal of a quadrature is its exact
      distribution, so for a response in the amplitude quadrature alone the *traced* harmonic numbers of this
      ensemble equal the exact ones up to sampling noise;
    * ``sampling="husimi"``: δq ~ N(0, 1/(2n̄)), the Q function, whose anti-normal ordering adds a vacuum term of
      relative order 1/n̄ to the traced numbers;
    * ``sampling="p"``: the Glauber–Sudarshan function of a coherent driver, a point (δq = 0): the classical
      amplitude without any vacuum term, and a product of two Poisson laws.

    A sample of the P function is a coherent state, with its Poisson law of the photon number.  A sample of W or Q is
    a classical amplitude and not a state: its photon number is the ordered symbol of n̂ at the sample,
    n̄(1 + δq)² − ¼ (symmetric order, one sampled quadrature) or − ½ (anti-normal order), put on the two neighbouring
    integers.  (Giving such a sample a Poisson law as well would count the driver's vacuum noise twice.)

    With ``rng=None`` the samples are the ``n_samples`` midpoint quantiles of the Gaussian, a deterministic set whose
    averages converge as 1/n_samples; with a generator they are drawn at random."""
    if sampling not in _SAMPLINGS:
        raise ValueError("sampling is 'wigner', 'husimi' or 'p'")
    if driver.get("kind", "coherent") != "coherent":
        raise ValueError("the ensemble comparison is built for a coherent driver")
    nbar = max(float(driver["nbar"]), 1e-9)
    n_max = len(driver.get("psi", np.zeros(121))) - 1
    width, shift = _SAMPLINGS[sampling]
    if width == 0:
        dq = np.zeros(1)
    elif rng is None:
        from scipy.stats import norm
        dq = norm.ppf((np.arange(int(n_samples)) + 0.5) / int(n_samples)) * width / np.sqrt(nbar)
    else:
        dq = rng.normal(0.0, width / np.sqrt(nbar), int(n_samples))
    a0 = complex(deriv["alpha0"][order_index])
    d1 = complex(deriv["d1"][0][order_index])
    d2 = complex(deriv["d2"][0, 0][order_index])
    beta = coupling * (a0 + d1 * dq + 0.5 * d2 * dq**2)
    if n_h is None:
        n_h = int(min(80, max(12, 6 * np.sqrt(np.max(np.abs(beta)) ** 2 + 1) + np.max(np.abs(beta)) ** 2)))
    k = np.arange(int(n_h) + 1)
    lam = np.abs(beta) ** 2
    Pq = np.exp(-lam[:, None] + k[None, :] * np.log(lam[:, None] + 1e-300) - gammaln(k + 1)[None, :])    # Poisson laws
    if sampling == "p":
        Pd = np.abs(_coherent_column(complex(np.sqrt(nbar)), n_max)) ** 2
        P = np.outer(Pd, Pq[0])
    else:
        nd = np.clip(nbar * (1.0 + dq) ** 2 - shift, 0.0, float(n_max))
        lo = np.minimum(np.floor(nd).astype(int), n_max - 1)
        P = np.zeros((n_max + 1, int(n_h) + 1))
        np.add.at(P, lo, Pq * (1.0 - (nd - lo))[:, None])
        np.add.at(P, lo + 1, Pq * (nd - lo)[:, None])
    P = P / P.sum()
    Pd_m = P.sum(axis=1)
    Pq_m = P.sum(axis=0)
    mi = float(np.sum(P * np.log2(np.maximum(P, 1e-300) / np.maximum(np.outer(Pd_m, Pq_m), 1e-300))))
    nq = np.arange(P.shape[1])
    mean_q = float(np.sum(Pq_m * nq))
    var_q = float(np.sum(Pq_m * nq**2) - mean_q**2)
    nd_axis = np.arange(P.shape[0])
    mean_d = float(np.sum(Pd_m * nd_axis))
    return {"joint_distribution": P, "p_driver": Pd_m, "p_harmonic": Pq_m, "photons": mean_q,
            "variance": var_q, "mandel_q": float(var_q / mean_q - 1.0) if mean_q > 0 else float("nan"),
            "mutual_information_bits": mi, "n_samples": int(len(dq)), "sampling": sampling,
            "driver_mean": mean_d, "driver_variance": float(np.sum(Pd_m * nd_axis**2) - mean_d**2),
            "scope": "ensemble of classical driver samples: the joint distribution is a mixture of products"}


def husimi_validity_report(deriv: dict, driver: dict, order_index: int = 0, coupling: float = 1.0,
                           n_samples: int = 400, rng: Optional[np.random.Generator] = None) -> dict:
    """Traced observables and joint distributions of the exact route against the ensemble picture in its three
    samplings (:func:`ensemble_joint_distribution`), for a coherent driver.

    ``"ensembles"`` holds, for ``"wigner"``, ``"husimi"`` and ``"p"``, the traced photon number and Mandel factor with
    their deviations from the exact ones, the driver's variance, the mutual information and the total-variation
    distance of the joint distribution from the exact one.  The traced numbers are exact under Wigner sampling of
    the amplitude quadrature (up to the sampling error), carry one vacuum term too many under Husimi sampling and
    none under the P function: deviations of relative order 1/n̄ and opposite sign.  The joint distribution follows
    the same pattern.  To leading order in 1/√n̄ the driver's photon number is a function of its amplitude quadrature,
    so the driver–harmonic correlation of the two photon numbers is that of a mixture over the quadrature: the Wigner
    samples with the ordered photon number reproduce it (the distance falls with n̄), the Husimi samples double the
    driver's noise and the mutual information at every n̄, and the P function of a coherent driver has no correlation.

    The keys at the top level (``photons_ensemble``, ``traced_deviation``, ``mandel_ensemble``,
    ``mutual_information_ensemble``, ``mutual_information_ratio``, ``joint_disagreement``, ``traced_agree``,
    ``joint_differ``) are those of the Wigner sampling, the one whose traced numbers are exact."""
    ex = fock_sfa_state(deriv, driver, order_index, coupling=coupling)
    A = ex["joint_distribution"]
    table = {}
    for name in ("wigner", "husimi", "p"):
        en = ensemble_joint_distribution(deriv, driver, order_index, coupling=coupling,
                                         n_samples=n_samples, n_h=ex["n_h"], rng=rng, sampling=name)
        B = en["joint_distribution"]
        n = min(A.shape[0], B.shape[0])
        m = min(A.shape[1], B.shape[1])
        table[name] = {"photons": en["photons"], "mandel_q": en["mandel_q"],
                       "traced_deviation": float(en["photons"] / max(ex["photons"], 1e-300) - 1.0),
                       "mandel_deviation": float(en["mandel_q"] - ex["mandel_q"]),
                       "driver_variance": en["driver_variance"],
                       "mutual_information_bits": en["mutual_information_bits"],
                       "joint_disagreement": float(0.5 * np.sum(np.abs(A[:n, :m] / A[:n, :m].sum() - B[:n, :m] / B[:n, :m].sum())))}
    w = table["wigner"]
    d_traced = float(abs(ex["photons"] / max(w["photons"], 1e-300) - 1.0))
    nd = np.arange(A.shape[0])
    md = float(np.sum(ex["p_driver"] * nd))
    return {"photons_exact": ex["photons"], "photons_ensemble": w["photons"], "traced_deviation": d_traced,
            "mandel_exact": ex["mandel_q"], "mandel_ensemble": w["mandel_q"],
            "mutual_information_exact": ex["mutual_information_bits"],
            "mutual_information_ensemble": w["mutual_information_bits"],
            "mutual_information_ratio": float(ex["mutual_information_bits"] / max(w["mutual_information_bits"], 1e-12)),
            "joint_disagreement": w["joint_disagreement"], "nbar": ex["nbar"], "truncation_residual": ex["truncation_residual"],
            "driver_variance_exact": float(np.sum(ex["p_driver"] * nd**2) - md**2),
            "traced_agree": bool(d_traced < 0.05), "joint_differ": bool(w["joint_disagreement"] > 0.05),
            "sampling": "wigner", "ensembles": table,
            "scope": ("for a response in the amplitude quadrature the Wigner-sampled ensemble gives the traced harmonic "
                      "numbers exactly and the joint photon-number distribution up to a distance that falls with nbar; "
                      "the Husimi and P ensembles are off by relative order 1/nbar in the traced numbers, with twice "
                      "and none of the driver-harmonic mutual information")}
