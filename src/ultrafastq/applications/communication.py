# SPDX-License-Identifier: MIT
"""Quantum communication with harmonic combs: CV-QKD key rates and
MBQC resource counting, directly from covariance matrices.

Every engine's output becomes a quantum channel: pass any
:class:`~ultrafastq.gaussian_multimode.MultimodeGaussianState` (or any
two-mode covariance) and get the asymptotic Gaussian secret-key rate
under collective attacks (Devetak–Winter), homodyne detection, direct
or reverse reconciliation.

Conventions: the library's covariances are Var(vacuum) = ½; key-rate
formulas live in shot-noise units (vacuum = 1), so σ_SNU = 2Σ — the
conversion is internal and pinned by an exact identity test (an
engine-built lossy TMSV must reproduce the analytic entanglement-based
channel to 1e-10). Standard-form reduction uses the local invariants
a = √det A, b = √det B and the singular values of C (signed by det C);
this is exact for twin-beam-like pairs, which is what every engine in
the library emits.

Anchors (test suite): pure TMSV gives χ_BE = 0 and
K = I_AB = log₂cosh 2r exactly; reverse reconciliation stays positive
for ALL transmissions at zero excess noise; the direct-reconciliation
threshold converges to the 3 dB point T = ½ with increasing squeezing;
excess noise degrades and eventually kills the key.

A documented physics finding: a SINGLE harmonic pair extracted from a
multimode entangled comb (e.g. one Mollow q⁺/q'⁻ pair) carries excess
noise from its traced-out siblings — its key rate can be negative even
when the comb as a whole is strongly entangled. Clean per-pair
channels require block-diagonal pair structure (PTC twin beams) or
supermode extraction; :func:`comb_multiplexed_key_rate` reports both
the per-pair rates and the positive-rate total.

:func:`mbqc_resource_depth` is an illustrative squeezing-limited
resource counter for CV cluster computation (Lyubarov bridge): each
gate teleportation adds one nullifier variance of noise; the tolerable
depth at a fixed noise budget therefore DOUBLES per 3.01 dB of
cluster squeezing.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from ..gaussian_multimode import MultimodeGaussianState

# ---------------------------------------------------------------------------
# Gaussian entropy machinery (shot-noise units)
# ---------------------------------------------------------------------------

def bosonic_entropy(nu: float) -> float:
    """von Neumann entropy contribution g(ν) of a symplectic
    eigenvalue (SNU; g(1) = 0)."""
    nu = max(float(nu), 1.0 + 1e-15)
    return float(((nu + 1) / 2) * np.log2((nu + 1) / 2)
                 - ((nu - 1) / 2) * np.log2((nu - 1) / 2))


def _symplectic_eigenvalues(sigma: np.ndarray) -> np.ndarray:
    """Symplectic eigenvalues of an SNU covariance (each ±ν pair
    counted ONCE)."""
    n = sigma.shape[0] // 2
    Om = np.zeros((2 * n, 2 * n))
    for k in range(n):
        Om[2 * k, 2 * k + 1] = 1.0
        Om[2 * k + 1, 2 * k] = -1.0
    ev = np.sort(np.abs(np.real_if_close(
        np.linalg.eigvals(1j * Om @ sigma))))
    return ev[::2]


def standard_form_invariants(sigma_pair: np.ndarray
                             ) -> tuple[float, float, float, float]:
    """(a, b, c_x, c_p) of a two-mode SNU covariance from local
    invariants (exact for twin-beam-like pairs)."""
    A = sigma_pair[:2, :2]
    B = sigma_pair[2:, 2:]
    C = sigma_pair[:2, 2:]
    a = float(np.sqrt(max(np.linalg.det(A), 1.0)))
    b = float(np.sqrt(max(np.linalg.det(B), 1.0)))
    s = np.linalg.svd(C, compute_uv=False)
    sign = np.sign(np.linalg.det(C)) if abs(np.linalg.det(C)) > 0 \
        else 1.0
    return a, b, float(s[0]), float(sign * s[1])


# ---------------------------------------------------------------------------
# key rates
# ---------------------------------------------------------------------------

PROTOCOLS = ("squeezed_homodyne", "coherent_homodyne", "coherent_heterodyne")


def protocol_terms(a: float, b: float, cx: float, cp: Optional[float] = None, protocol: str = "squeezed_homodyne",
                   reconciliation: str = "reverse") -> dict:
    """Mutual information and Holevo bound of the entanglement-based
    covariance in standard form ``diag(a,a) ⊕ diag(b,b)`` with correlations
    ``diag(c_x, c_p)`` (shot-noise units; ``c_p = −c_x`` for a TMSV-like
    state, ``c_p`` defaults to ``−c_x``), for the three Gaussian protocols
    (Laudenbach *et al.*, Adv. Quantum Technol. 1, 1800011 (2018)):

    * ``squeezed_homodyne`` — Alice homodyne (squeezed states), Bob homodyne
      of the x quadrature: ``I_AB = ½log₂[a/(a − c_x²/b)]``; reverse-
      reconciliation Holevo bound ``χ = g(ν₁)+g(ν₂)−g(ν₃)`` with
      ``ν₃ = √[a(a − c_x²/b)]``.
    * ``coherent_homodyne`` — Alice heterodyne (coherent states), Bob
      homodyne: ``I_AB = ½log₂[b/(b − c_x²/(a+1))]``; same χ.
    * ``coherent_heterodyne`` — Alice and Bob heterodyne:
      ``I_AB = ½log₂[(b+1)/(b+1−c_x²/(a+1))] + ½log₂[(b+1)/(b+1−c_p²/(a+1))]``,
      ``ν₃ = √[(a − c_x²/(b+1))(a − c_p²/(b+1))]``.

    The mutual information is that of the two measurements and does not
    depend on the reconciliation direction.  Direct reconciliation conditions
    Eve's state on Alice's outcome, so ν₃ is the symplectic eigenvalue of
    Bob's mode given Alice's measurement: ``√[b(b − c_x²/a)]`` for her
    homodyne (``squeezed_homodyne``) and
    ``√[(b − c_x²/(a+1))(b − c_p²/(a+1))]`` for her heterodyne (the two
    coherent-state protocols).
    """
    if protocol not in PROTOCOLS:
        raise ValueError(f"protocol must be one of {PROTOCOLS}")
    cp = -cx if cp is None else cp
    sig = np.array([[a, 0, cx, 0], [0, a, 0, cp], [cx, 0, b, 0], [0, cp, 0, b]])
    s_ab = float(sum(bosonic_entropy(nu) for nu in _symplectic_eigenvalues(sig)))
    if reconciliation not in ("reverse", "direct"):
        raise ValueError("reconciliation must be 'reverse' or 'direct'")
    reverse = reconciliation == "reverse"
    def g(nu):
        return bosonic_entropy(nu) if nu > 1 else 0.0
    # ν₃: the mode of the other party given the outcome of the party whose data are the reference
    alice_heterodyne = np.sqrt(max((b - cx**2 / (a + 1)) * (b - cp**2 / (a + 1)), 1e-300))
    if protocol == "squeezed_homodyne":
        i_ab = 0.5 * np.log2(a / (a - cx**2 / b))
        nu3 = np.sqrt(max(a * (a - cx**2 / b), 1e-300)) if reverse else np.sqrt(max(b * (b - cx**2 / a), 1e-300))
    elif protocol == "coherent_homodyne":
        i_ab = 0.5 * np.log2(b / (b - cx**2 / (a + 1)))
        nu3 = np.sqrt(max(a * (a - cx**2 / b), 1e-300)) if reverse else alice_heterodyne
    else:  # coherent_heterodyne
        i_ab = 0.5 * np.log2((b + 1) / (b + 1 - cx**2 / (a + 1))) + 0.5 * np.log2((b + 1) / (b + 1 - cp**2 / (a + 1)))
        nu3 = np.sqrt(max((a - cx**2 / (b + 1)) * (a - cp**2 / (b + 1)), 1e-300)) if reverse else alice_heterodyne
    chi = s_ab - g(nu3)
    return {"mutual_information": float(i_ab), "holevo_bound": float(chi), "protocol": protocol,
            "reconciliation": reconciliation, "nu_conditional": float(nu3)}


def gaussian_key_rate(
    sigma_pair: np.ndarray,
    reconciliation: str = "reverse",
    beta: float = 1.0,
    protocol: str = "squeezed_homodyne",
) -> dict:
    """Asymptotic secret-key rate of a two-mode Gaussian state (SNU
    covariance) under collective attacks, ``K = β I_AB − χ_E``, for the
    protocol named in ``protocol`` (see :func:`protocol_terms`).  The
    default, ``squeezed_homodyne`` (entanglement-based, homodyne detection
    on both sides), is the protocol behind the comb resource comparisons of
    the paper; ``coherent_homodyne`` is the standard GG02 coherent-state
    protocol used by the finite-size module.

    At this covariance level ``key_rate`` is the signed Devetak-Winter
    difference, negative where no key can be distilled (the per-pair rates
    of :func:`comb_multiplexed_key_rate` use the sign).  The protocol-level
    rates (:func:`tmsv_channel_key_rate` and :mod:`.qkd_finite_size`) report
    ``max(0, ·)`` with a ``positive_key`` flag and keep the signed value as
    ``secret_fraction_signed``.
    """
    a, b, cx, cp = standard_form_invariants(sigma_pair)
    terms = protocol_terms(a, b, cx, cp, protocol, reconciliation)
    return {
        "key_rate": float(beta * terms["mutual_information"] - terms["holevo_bound"]),
        "mutual_information": terms["mutual_information"],
        "holevo_bound": terms["holevo_bound"],
        "invariants": {"a": a, "b": b, "c_x": cx, "c_p": cp},
        "reconciliation": reconciliation,
        "protocol": protocol,
        "beta": float(beta),
    }


def protocol_comparison(sigma_pair: np.ndarray, beta: float = 1.0) -> dict:
    """Key rate, mutual information and Holevo bound of the same covariance
    under the three protocols."""
    return {p: gaussian_key_rate(sigma_pair, "reverse", beta, p) for p in PROTOCOLS}


def key_rate_from_state(
    state: MultimodeGaussianState,
    mode_a: int,
    mode_b: int,
    transmission: Optional[float] = None,
    reconciliation: str = "reverse",
    beta: float = 1.0,
    protocol: str = "squeezed_homodyne",
) -> dict:
    """Key rate of a mode pair of ANY library state (Var = ½
    convention; optional extra loss on Bob's mode before detection)."""
    st = state
    if transmission is not None:
        etas = [1.0] * st.n_modes
        etas[mode_b] = float(transmission)
        st = st.loss(etas)
    red = st.reduced([mode_a, mode_b])
    return gaussian_key_rate(2.0 * red.cov, reconciliation, beta, protocol)


def tmsv_channel_key_rate(
    r: float,
    transmission: float,
    excess_noise: float = 0.0,
    reconciliation: str = "reverse",
    beta: float = 1.0,
    protocol: str = "squeezed_homodyne",
) -> dict:
    """Analytic entanglement-based TMSV channel (the anchor path):
    a = V = cosh 2r, b = T(V−1) + 1 + Tε, c = √T √(V²−1).

    ``key_rate`` is the secret-key rate and is never negative. Where the Devetak-Winter difference ``β I_AB − χ`` is
    negative no key can be distilled: the rate is 0 and ``positive_key`` is False. This happens with direct
    reconciliation beyond 3 dB of loss, or with too much excess noise. The signed difference is
    ``secret_fraction_signed``; its zero crossing is the protocol's threshold."""
    V = np.cosh(2.0 * r)
    T = float(transmission)
    c = np.sqrt(T) * np.sqrt(V**2 - 1.0)
    b = T * (V - 1.0) + 1.0 + T * float(excess_noise)
    sig = np.array([[V, 0, c, 0], [0, V, 0, -c],
                    [c, 0, b, 0], [0, -c, 0, b]])
    out = gaussian_key_rate(sig, reconciliation, beta, protocol)
    signed = out["key_rate"]
    out["secret_fraction_signed"] = signed
    out["key_rate"] = max(signed, 0.0)
    out["positive_key"] = bool(signed > 0.0)
    return out


def comb_multiplexed_key_rate(
    state: MultimodeGaussianState,
    pairs: Sequence[tuple[int, int]],
    transmission: float = 1.0,
    reconciliation: str = "reverse",
    beta: float = 1.0,
    protocol: str = "squeezed_homodyne",
) -> dict:
    """Wavelength-multiplexed key rate of an entangled comb: per-pair
    rates (Bob's modes through the channel) and the total over pairs
    with positive rate. Negative per-pair rates are reported, not
    summed — a single harmonic of a multimode comb can carry sibling
    excess noise (see module docstring)."""
    per_pair = []
    for (i, j) in pairs:
        out = key_rate_from_state(state, i, j,
                                  transmission=transmission,
                                  reconciliation=reconciliation,
                                  beta=beta, protocol=protocol)
        per_pair.append(out["key_rate"])
    per_pair = np.array(per_pair)
    return {
        "per_pair": per_pair,
        "total_positive": float(per_pair[per_pair > 0].sum()),
        "n_positive": int((per_pair > 0).sum()),
        "pairs": list(pairs),
    }


# ---------------------------------------------------------------------------
# MBQC resource counter (Lyubarov bridge)
# ---------------------------------------------------------------------------

def mbqc_resource_depth(
    nullifier_db: float,
    noise_budget: float = 0.5,
) -> dict:
    """Squeezing-limited depth of CV measurement-based computation
    (illustrative model): each gate teleportation adds one cluster
    nullifier variance V_n = ½·10^(−dB/10); the tolerable depth at an
    accumulated-noise budget (default: one vacuum unit, ½) is
    ``depth = floor(budget / V_n)`` — doubling per 3.01 dB."""
    v_null = 0.5 * 10.0 ** (-float(nullifier_db) / 10.0)
    depth = int(np.floor(float(noise_budget) / v_null))
    return {
        "depth": depth,
        "nullifier_variance": float(v_null),
        "noise_budget": float(noise_budget),
        "db_per_doubling": float(10.0 * np.log10(2.0)),
    }
