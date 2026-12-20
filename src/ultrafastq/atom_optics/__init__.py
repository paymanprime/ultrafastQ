# SPDX-License-Identifier: MIT
"""Atom optics (level 2): atomic four-wave mixing and matter-wave twin beams on the Gaussian core.

The physics is the Bogoliubov evolution the library has always done, with a
different gain model, a different loss model and the ``atom`` carrier in the
mode registry.  The light–atom dictionary is a documented, tested table, and
the observable that matter-wave experiments report — the number-difference
variance — carries its own name, distinct from two-quadrature squeezing.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from ..gaussian_multimode import MultimodeGaussianState, two_mode_squeezer_symplectic
from ..modes import Mode


def _twin_beam_state(r: float, carrier: str, labels: tuple, center: float, meta: dict) -> MultimodeGaussianState:
    st = MultimodeGaussianState.vacuum(2).apply_symplectic(two_mode_squeezer_symplectic(2, 0, 1, float(r)))
    st.modes = tuple(Mode(carrier, lab, center=float(center), basis="schmidt", meta=dict(meta)) for lab in labels)
    return st


@dataclass(frozen=True)
class FourWaveMixingSource:
    """Double-Λ four-wave mixing in an atomic vapour: gain G = cosh²r from the pump Rabi frequency, detuning and
    optical depth (a phenomenological single-Schmidt-mode gain law; the survey's cascaded stages multiply gains)."""

    rabi: float = 1.0
    detuning: float = 1.0
    optical_depth: float = 10.0
    omega: float = 0.057

    def gain_parameter(self) -> float:
        """r with cosh²r = 1 + optical_depth · rabi² / (4 (detuning² + rabi²))."""
        G = 1.0 + self.optical_depth * self.rabi**2 / (4.0 * (self.detuning**2 + self.rabi**2))
        return float(np.arccosh(np.sqrt(G)))

    def state(self) -> MultimodeGaussianState:
        return _twin_beam_state(self.gain_parameter(), "frequency", (("probe",), ("conjugate",)), self.omega,
                                {"gain": self.gain_parameter(), "source": "fwm"})

    @classmethod
    def preset(cls, name: str) -> "FourWaveMixingSource":
        """Named configurations: 'rb85_d1' (hot 85Rb, D1 line, the McCormick 2007 configuration in its phenomenological
        gain law), 'rb85_d1_high_od' (higher optical depth), 'cs_d1'."""
        table = {"rb85_d1": dict(rabi=1.0, detuning=1.0, optical_depth=10.0, omega=0.0573),
                 "rb85_d1_high_od": dict(rabi=1.0, detuning=1.0, optical_depth=40.0, omega=0.0573),
                 "cs_d1": dict(rabi=1.0, detuning=1.5, optical_depth=15.0, omega=0.0510)}
        if name not in table:
            raise ValueError(f"unknown preset {name!r}; one of {sorted(table)}")
        return cls(**table[name])

    def dual_seeded(self, seed_probe: float, seed_conjugate: float) -> MultimodeGaussianState:
        """Seeding both arms displaces the twin-beam state.  Unseeded twin beams are perfectly number-correlated
        (NRF = 0); with equal real seeds the intensity-difference fluctuation is the squeezed x_probe − x_conjugate
        combination and the NRF tends to the quadrature level e^{−2r} for bright seeds; unequal seeds mix in the
        anti-squeezed combination."""
        st = self.state()
        d = np.zeros(4)
        d[0], d[2] = np.sqrt(2.0) * float(seed_probe), np.sqrt(2.0) * float(seed_conjugate)
        return MultimodeGaussianState(st.mean + d, st.cov, modes=st.modes)

    def intensity_difference_squeezing_db(self, efficiency: float = 1.0) -> float:
        """Relative-intensity squeezing in dB: 10 log10(NRF) with NRF = 1 - eta for ideal twin beams. At unit
        efficiency the twin beams are perfectly number-correlated (NRF = 0, to rounding): the squeezing is -inf dB."""
        nrf = noise_reduction_factor(self.state(), efficiency)["nrf"]
        if nrf <= 1e-12:
            return -math.inf
        return float(10.0 * np.log10(nrf))

    def cascaded(self, stages: int) -> MultimodeGaussianState:
        """Cascaded FWM: the Bogoliubov coefficients multiply, so r adds stage by stage."""
        return _twin_beam_state(stages * self.gain_parameter(), "frequency", (("probe",), ("conjugate",)), self.omega,
                                {"gain": stages * self.gain_parameter(), "stages": stages})


@dataclass(frozen=True)
class MatterWaveTwinBeams:
    """Collisional pair production in a condensate: Bogoliubov gain r = g_coll · density · time (ħ = 1) on the ``atom``
    carrier, with detection efficiency as the loss of the atoms that are not counted. The pairs are created at the
    condensate's mean-field energy g n, the coefficient of a†_k a†_−k in the Bogoliubov Hamiltonian, so the gain grows
    with the density itself."""

    collision_coupling: float = 0.1
    density: float = 1.0
    time: float = 1.0
    momentum: float = 0.5

    def gain_parameter(self) -> float:
        """r = g n t: the mean-field pair-creation rate g n over the collision time."""
        return float(self.collision_coupling * self.density * self.time)

    def state(self) -> MultimodeGaussianState:
        return _twin_beam_state(self.gain_parameter(), "atom", (("+k",), ("-k",)), self.momentum,
                                {"gain": self.gain_parameter(), "source": "collisions"})


def number_difference_variance(state: MultimodeGaussianState, pair: tuple = (0, 1)) -> dict:
    """Var(n_a − n_b) and its Poisson reference ⟨n_a⟩ + ⟨n_b⟩: sub-Poissonian when the ratio (the NRF) is below one.
    This is the matter-wave observable; it is not two-quadrature squeezing."""
    from ..gaussian_multimode.harmonics import intensity_covariance
    C = np.asarray(intensity_covariance(state))
    n = state.mean_photon_numbers()
    a, b = pair
    var = float(C[a, a] + C[b, b] - 2 * C[a, b])
    ref = float(n[a] + n[b])
    return {"variance": var, "poisson_reference": ref, "nrf": var / ref if ref > 0 else float("nan"),
            "sub_poissonian": bool(var < ref)}


def noise_reduction_factor(state: MultimodeGaussianState, efficiency: float = 1.0, pair: tuple = (0, 1)) -> dict:
    """NRF after detection efficiency η on both arms: 1 − η for ideal twin beams."""
    lossy = state.loss([efficiency] * state.n_modes)
    out = number_difference_variance(lossy, pair)
    out["ideal_twin_beam_nrf"] = 1.0 - float(efficiency)
    return out


def light_atom_dictionary() -> dict:
    """The correspondence the two domains share, and the one entry they do not."""
    return {
        "pair production": {"light": "parametric down-conversion / FWM gain r", "atoms": "collisional Bogoliubov gain r"},
        "carrier": {"light": "frequency or spatial mode", "atoms": "momentum mode (Mode carrier 'atom')"},
        "loss": {"light": "transmission eta", "atoms": "detection efficiency and trap loss eta"},
        "entanglement": {"light": "log-negativity 2r/ln 2 of the pair", "atoms": "the same, carrier-blind"},
        "reported squeezing": {"light": "two-quadrature squeezing (homodyne)",
                               "atoms": "number-difference variance (NRF) — NOT two-quadrature squeezing"},
    }


__all__ = ["FourWaveMixingSource", "MatterWaveTwinBeams", "number_difference_variance", "noise_reduction_factor",
           "light_atom_dictionary"]
