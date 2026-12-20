from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PositivePSamples:
    """Positive-P samples: arrays alpha, beta of shape (n_samples, modes); normally ordered moments are averages of
    products of alpha and beta (β plays the role of α* on the doubled phase space)."""
    alpha: np.ndarray
    beta: np.ndarray
    label: str = "positive_p"

    @property
    def n_samples(self) -> int:
        return int(self.alpha.shape[0])

    def moments(self, order: int = 2):
        """First and second moments in the library's convention (``ultrafastq.states.protocol.Moments``), estimated from
        the samples: ``alpha_i = E[α_i]``, ``normal[i, j] = E[β_i α_j] − E[β_i] E[α_j]``, ``pair[i, j] = E[α_i α_j] −
        E[α_i] E[α_j]`` (plugin API 1.0, the representation protocol).  Estimates with sampling errors: the capability
        makes no squeezing claims from them.  Higher orders are refused."""
        if order > 2:
            raise NotImplementedError("positive-P samples give the moments to second order here")
        from ultrafastq.states.protocol import Moments
        a, b = self.alpha, self.beta
        n = a.shape[0]
        ma, mb = a.mean(axis=0), b.mean(axis=0)
        return Moments(alpha=ma, normal=(b.T @ a) / n - np.outer(mb, ma), pair=(a.T @ a) / n - np.outer(ma, ma), order=2)


def positive_p_thermal(mean_photon: float, n_samples: int = 20000, seed: int = 0) -> PositivePSamples:
    """Thermal state: the P function is a Gaussian of variance n̄, so β = α* (a diagonal positive-P distribution)."""
    rng = np.random.default_rng(seed)
    a = np.sqrt(float(mean_photon) / 2.0) * (rng.normal(size=(n_samples, 1)) + 1j * rng.normal(size=(n_samples, 1)))
    return PositivePSamples(a, a.conj())


def positive_p_tmsv(r: float, n_samples: int = 20000, seed: int = 0) -> PositivePSamples:
    """Two-mode squeezed vacuum from the exact Gaussian positive-P representation of a state with no P function:
    the samples are the standard doubled-phase-space Gaussian, with the cross moments ⟨α₁β₂⟩ = 0 and
    ⟨α₁α₂⟩ = sinh r cosh r, ⟨β₁α₁⟩ = sinh² r (Drummond & Gardiner 1980; Gardiner & Zoller ch. 4)."""
    rng = np.random.default_rng(seed)
    n = int(n_samples)
    s, c = np.sinh(float(r)), np.cosh(float(r))
    x = (rng.normal(size=(n, 1)) + 1j * rng.normal(size=(n, 1))) / np.sqrt(2.0)   # circular, <|x|^2> = 1
    y = (rng.normal(size=(n, 1)) + 1j * rng.normal(size=(n, 1))) / np.sqrt(2.0)
    rho = np.sqrt(s * c / 2.0)
    theta = np.arccos(np.tanh(float(r)))      # <beta_i alpha_i> = 2 rho^2 cos(theta) = sinh^2 r
    alpha = rho * np.concatenate([x + y.conj(), y + x.conj()], axis=1)
    beta = rho * np.concatenate([np.exp(1j * theta) * x.conj() + np.exp(-1j * theta) * y,
                                 np.exp(1j * theta) * y.conj() + np.exp(-1j * theta) * x], axis=1)
    return PositivePSamples(alpha, beta)


def sampled_moments(st: PositivePSamples, **kw) -> dict:
    """Normally ordered moments with standard errors: ⟨n_i⟩ = ⟨β_i α_i⟩, ⟨n_i²⟩_{normal} = ⟨β_i² α_i²⟩, g⁽²⁾, and
    ⟨α₁α₂⟩ (the pair amplitude).  Squeezing is deliberately not computed (capability flag)."""
    a, b = st.alpha, st.beta
    n = a.shape[0]
    nn = np.real(b * a)
    n2 = np.real(b * b * a * a)
    mean = nn.mean(axis=0)
    mean_err = nn.std(axis=0, ddof=1) / np.sqrt(n)
    g2 = n2.mean(axis=0) / np.maximum(mean**2, 1e-300)
    pair = complex(np.mean(a[:, 0] * a[:, 1])) if a.shape[1] > 1 else 0.0
    return {"mean_photon": mean, "mean_photon_err": mean_err, "g2": g2, "pair_amplitude": pair, "n_samples": n,
            "note": "stochastic positive-P estimates; no squeezing claims by capability flag"}
