# SPDX-License-Identifier: MIT
"""Library-wide conventions (level 0).

Every quadrature, ordering, sign and unit convention of the library is
defined here and nowhere else.  Physics functions read these constants; they
never take a convention as an argument.  :func:`describe` returns the
machine-readable form that typed results carry in their provenance.
"""

from __future__ import annotations

from typing import Any

import numpy as np

QUADRATURE = "xpxp"
VACUUM_VAR = 0.5
SYMPLECTIC = "omega_block"
ANNIHILATION = "a = (x + i p) / sqrt(2)"
TIME_ORDER = "retarded"
UNITS = "atomic"
EMISSION_SIGN = "alpha = -i g int d(t) exp(i omega t) dt"
LOSS_MAP = "sigma -> G sigma G + (I - G^2)/2, mu -> G mu, G = diag(sqrt(eta_k)) (x) I_2"
PAIR_MOMENT = "M = -g^2 int int K_T(t, t') exp(i(omega t + omega' t')) with the time-ordered connected correlator"
DB_SIGN = {
    "gaussian_modules": "-10 log10(2 V_min); positive = below vacuum",
    "measure": "10 log10(V / 0.5); negative = below vacuum",
}


def omega(n_modes: int) -> np.ndarray:
    """The symplectic form Ω = ⊕_k [[0, 1], [-1, 0]] in the xpxp ordering.

    Parameters
    ----------
    n_modes : int
        The number of bosonic modes.

    Returns
    -------
    numpy.ndarray
        The ``(2 n_modes, 2 n_modes)`` symplectic form.

    Examples
    --------
    >>> from ultrafastq.conventions import omega
    >>> omega(1).tolist()
    [[0.0, 1.0], [-1.0, 0.0]]
    >>> omega(2).shape
    (4, 4)
    """
    block = np.array([[0.0, 1.0], [-1.0, 0.0]])
    return np.kron(np.eye(int(n_modes)), block)


def vacuum_covariance(n_modes: int) -> np.ndarray:
    """Vacuum covariance ½·I in the xpxp ordering.

    Parameters
    ----------
    n_modes : int
        The number of bosonic modes.

    Returns
    -------
    numpy.ndarray
        The ``(2 n_modes, 2 n_modes)`` covariance of the vacuum, ``VACUUM_VAR`` times the identity.

    Examples
    --------
    >>> from ultrafastq.conventions import vacuum_covariance
    >>> vacuum_covariance(1).tolist()
    [[0.5, 0.0], [0.0, 0.5]]
    """
    return VACUUM_VAR * np.eye(2 * int(n_modes))


def describe() -> dict[str, Any]:
    """Machine-readable convention record for result provenance."""
    return {
        "quadrature": QUADRATURE,
        "vacuum_variance": VACUUM_VAR,
        "symplectic": SYMPLECTIC,
        "annihilation": ANNIHILATION,
        "time_order": TIME_ORDER,
        "units": UNITS,
        "emission_sign": EMISSION_SIGN,
        "loss_map": LOSS_MAP,
        "pair_moment": PAIR_MOMENT,
        "db_sign": dict(DB_SIGN),
    }


__all__ = ["QUADRATURE", "VACUUM_VAR", "SYMPLECTIC", "ANNIHILATION", "TIME_ORDER", "UNITS", "EMISSION_SIGN",
           "LOSS_MAP", "PAIR_MOMENT", "DB_SIGN", "omega", "vacuum_covariance", "describe"]
