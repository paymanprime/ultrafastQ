# SPDX-License-Identifier: MIT
"""Scaling laws as objects: formula, parameters, domain, derivation and the checks that test them.

A :class:`ScalingLaw` refuses arguments outside its domain and returns an ``uq.UncertainValue`` (with the law's own
model contributions where it states a range).  The registry holds the laws of the paper and of the library:

| name | statement |
|---|---|
| ``three_step_cutoff`` | N_c = (I_p + 3.17 U_p)/omega (tunnelling regime) |
| ``quantum_cutoff`` | N_c = (1.32 I_p + 3.17 U_p)/omega (Lewenstein et al. 1994, I_p/U_p small) |
| ``saturation_rate`` | w(F_sat) = ln 10 sqrt(pi s) / tau: the rate at which a pulse of effective duration tau saturates |
| ``depletion_time_clamp`` | I_d/I_sat = [2 sqrt(pi s) (F_p/F_d - 1)^{1/2} / ln 10]^{2/s} (``casestudies.depletion_time_clamp_estimate``) |
| ``ordering_error`` | leading relative error k^2 g^{(k-1)} / (g^{(k)} nbar) of a Husimi average of a k-photon observable |
| ``collective_share`` | s(N) = s_1 / [s_1 + N F (1 - s_1)], F the normalized coherent gain abs(sum_j exp(i theta_j))^2 / N^2 (the paper's form) |
| ``collective_share_pair`` | s(N) = s_1 / [s_1 + (1 + (N - 1) F)(1 - s_1)], the same law with F the pair phase correlation |
| ``certification_ratio`` | N/N_inf -> [(1 + 1/rho)^2 + (kappa_s + kappa_n/rho^2)/2] / (1 + kappa_s/2) |
| ``clamp_level`` | N_end = N_c(c I_sat) with c = 1.2-1.7 in the clamp regime (0.35-0.7 I_sat, steep rates) |
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Callable, Mapping

from ..uq import Budget, Contribution, UncertainValue

__all__ = ["ScalingLaw", "register_law", "get_law", "list_laws"]

AU_INTENSITY = 3.50944758e16


@dataclass(frozen=True)
class ScalingLaw:
    name: str
    formula: Callable[..., float]
    parameters: Mapping[str, str]
    domain: Callable[..., bool]
    derived_in: str
    checks: tuple = ()
    model_range: Callable[..., tuple] | None = None
    note: str = ""
    extra: dict = field(default_factory=dict)

    def evaluate(self, **kw) -> float:
        import inspect
        sig = inspect.signature(self.formula).parameters
        required = [p for p in self.parameters if p in sig and sig[p].default is inspect.Parameter.empty]
        missing = [p for p in required if p not in kw]
        if missing:
            raise TypeError(f"{self.name}: missing parameters {missing}")
        if not self.domain(**kw):
            raise ValueError(f"{self.name}: arguments outside the law's domain ({self.note or 'see derived_in'})")
        return float(self.formula(**kw))

    def __call__(self, **kw) -> UncertainValue:
        v = self.evaluate(**kw)
        contribs = ()
        if self.model_range is not None:
            lo, hi = self.model_range(**kw)
            contribs = (Contribution(f"{self.name}: stated range", "model", max(v - lo, 0.0), max(hi - v, 0.0)),)
        return UncertainValue(v, Budget(contribs), (), self.name)


_LAWS: dict = {}


def register_law(law: ScalingLaw, replace: bool = False) -> ScalingLaw:
    if law.name in _LAWS and not replace:
        raise ValueError(f"law {law.name!r} is already registered")
    _LAWS[law.name] = law
    return law


def get_law(name: str) -> ScalingLaw:
    return _LAWS[name]


def list_laws() -> list:
    return sorted(_LAWS)


def _up(intensity_wcm2, omega):
    return float(intensity_wcm2) / AU_INTENSITY / (4.0 * float(omega) ** 2)


def _g(state, k):
    if k <= 0:
        return 1.0
    if state == "bsv":
        return float(math.prod(range(2 * k - 1, 0, -2)))
    if state == "thermal":
        return float(math.factorial(k))
    if state == "coherent":
        return 1.0
    raise ValueError("state must be bsv, thermal or coherent")


def _register_defaults():
    register_law(ScalingLaw(
        "three_step_cutoff", lambda Ip, omega, intensity_wcm2: (Ip + 3.17 * _up(intensity_wcm2, omega)) / omega,
        {"Ip": "ionization potential (a.u.)", "omega": "driver frequency (a.u.)", "intensity_wcm2": "peak intensity (W/cm^2)"},
        lambda Ip, omega, intensity_wcm2: math.sqrt(Ip / (2 * _up(intensity_wcm2, omega))) < 1.0,
        "Corkum 1993", ("test_scaling_laws_clamp_theory::test_cutoff_laws", "scaling_laws/three_step_cutoff_from_classical_returns"), note="Keldysh parameter below 1"))
    register_law(ScalingLaw(
        "quantum_cutoff", lambda Ip, omega, intensity_wcm2: (1.32 * Ip + 3.17 * _up(intensity_wcm2, omega)) / omega,
        {"Ip": "ionization potential (a.u.)", "omega": "driver frequency (a.u.)", "intensity_wcm2": "peak intensity (W/cm^2)"},
        lambda Ip, omega, intensity_wcm2: Ip / _up(intensity_wcm2, omega) < 2.0,
        "Lewenstein et al. 1994", ("test_scaling_laws_clamp_theory::test_cutoff_laws", "scaling_laws/quantum_cutoff_against_the_sfa"), note="I_p/U_p below about 2"))
    register_law(ScalingLaw(
        "saturation_rate", lambda slope, tau: math.log(10) * math.sqrt(math.pi * slope) / tau,
        {"slope": "local slope s = d ln w / d ln F of the rate", "tau": "effective duration of the pulse (a.u.)"},
        lambda slope, tau: slope > 0 and tau > 0, "manuscript, 'why c is about 1.5'; SM depletion-time argument",
        ("test_scaling_laws_clamp_theory::test_saturation_and_depletion_laws", "scaling_laws/saturation_rate_at_the_computed_saturation")))
    register_law(ScalingLaw(
        "depletion_time_clamp", lambda slope, field_ratio=1.2: _depletion_estimate(slope, field_ratio),
        {"slope": "local slope s of the rate", "field_ratio": "F_p/F_d, peak over depletion-time field"},
        lambda slope, field_ratio=1.2: slope > 0 and field_ratio > 1.0, "SM depletion-time argument",
        ("test_scaling_laws_clamp_theory::test_saturation_and_depletion_laws", "scaling_laws/depletion_time_clamp_against_the_unbiased_c")))
    register_law(ScalingLaw(
        "ordering_error", lambda k, nbar, state="bsv": k * k * _g(state, k - 1) / (_g(state, k) * nbar),
        {"k": "photon order of the observable", "nbar": "mean photon number", "state": "bsv, thermal or coherent"},
        lambda k, nbar, state="bsv": k >= 1 and nbar > 0, "ensembles.ordering",
        ("test_scaling_laws_clamp_theory::test_ordering_error_law_matches_the_library", "scaling_laws/ordering_error_against_the_exact_husimi_average")))
    register_law(ScalingLaw(
        "collective_share", lambda s1, n_emitters, F: s1 / (s1 + n_emitters * F * (1.0 - s1)),
        {"s1": "fluctuation share of one emitter", "n_emitters": "number of emitters", "F": "phase-matching factor"},
        lambda s1, n_emitters, F: 0.0 <= s1 <= 1.0 and n_emitters >= 1 and F >= 0.0, "manuscript R2(ii)",
        ("test_scaling_laws_clamp_theory::test_collective_and_certification_laws", "scaling_laws/collective_share_against_the_n_emitter_monte_carlo"),
        note="exact, with F the normalized coherent gain |sum_j exp(i theta_j)|^2 / N^2"))
    register_law(ScalingLaw(
        "collective_share_pair", lambda s1, n_emitters, F: s1 / (s1 + (1.0 + (n_emitters - 1.0) * F) * (1.0 - s1)),
        {"s1": "fluctuation share of one emitter", "n_emitters": "number of emitters",
         "F": "pair phase correlation: |sum_j exp(i theta_j)|^2 = N + N (N - 1) F"},
        lambda s1, n_emitters, F: 0.0 <= s1 <= 1.0 and n_emitters >= 1 and -1.0 / max(n_emitters - 1.0, 1.0) <= F <= 1.0,
        "correlations.collective (non-fluctuating driver)", ("test_collective_emission_shared_driver::test_non_fluctuating_driver_laws",
                                                             "scaling_laws/collective_share_against_the_n_emitter_monte_carlo"),
        note="the same law as collective_share with N F_gain = 1 + (N - 1) F_pair"))
    register_law(ScalingLaw(
        "certification_ratio",
        lambda rho, kappa_s=0.0, kappa_n=0.0: ((1 + 1 / rho) ** 2 + 0.5 * (kappa_s + kappa_n / rho**2)) / (1 + 0.5 * kappa_s),
        {"rho": "ratio of quantum to intrinsic noise per event", "kappa_s": "excess kurtosis of the signal",
         "kappa_n": "excess kurtosis of the noise"},
        lambda rho, kappa_s=0.0, kappa_n=0.0: rho > 0, "manuscript R3; casestudies.certification_criterion",
        ("test_scaling_laws_clamp_theory::test_collective_and_certification_laws", "scaling_laws/certification_ratio_is_the_small_signal_limit")))
    register_law(ScalingLaw(
        "clamp_level", lambda Ip, omega, i_sat_wcm2, mean_over_isat, c=1.4: (Ip + 3.17 * _up(c * i_sat_wcm2, omega)) / omega,
        {"Ip": "ionization potential (a.u.)", "omega": "driver frequency (a.u.)", "i_sat_wcm2": "saturation intensity",
         "mean_over_isat": "mean intensity in units of I_sat", "c": "clamp factor (1.2-1.7)"},
        lambda Ip, omega, i_sat_wcm2, mean_over_isat, c=1.4: 0.35 <= mean_over_isat <= 0.7 and 1.0 <= c <= 2.0,
        "the manuscript's clamp (three-step form of the level)", ("test_scaling_laws_clamp_theory::test_clamp_level_law",
                                                         "scaling_laws/clamp_level_lies_below_the_stored_ends_by_the_end_offset"),
        model_range=lambda Ip, omega, i_sat_wcm2, mean_over_isat, c=1.4: (
            (Ip + 3.17 * _up(1.2 * i_sat_wcm2, omega)) / omega, (Ip + 3.17 * _up(1.7 * i_sat_wcm2, omega)) / omega),
        note="clamp regime: 0.35-0.7 I_sat"))


def _depletion_estimate(slope, field_ratio, survival_integral=1.0):
    """I_d/I_sat = [2 survival_integral sqrt(pi s) (F_p/F_d - 1)^{1/2} / ln 10]^{2/s}, with the rising-edge slope of a
    sin^2 envelope (the closed form of ``casestudies.depletion_time_clamp_estimate``, kept here so that the law has no
    dependence on the case studies)."""
    s = float(slope)
    return float((2 * float(survival_integral) * math.sqrt(math.pi * s) * math.sqrt(float(field_ratio) - 1.0)
                  / math.log(10)) ** (2 / s))


_register_defaults()
