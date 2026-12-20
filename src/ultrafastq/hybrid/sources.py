# SPDX-License-Identifier: MIT
"""Matter engines as hybrid sources: the driven two-level emitter, Jaynes–Cummings, PINEM ladders."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional

import numpy as np
from scipy.special import gammaln, jv

from ..capability import Capability, CostModel
from .dynamics import HybridGenerator, field_operators, propagate
from .spec import FieldSpec, Frame, MatterLevel, MatterSpec
from .state import HybridState

SX = np.array([[0.0, 1.0], [1.0, 0.0]], dtype=complex)
SZ = np.array([[1.0, 0.0], [0.0, -1.0]], dtype=complex)
SP = np.array([[0.0, 1.0], [0.0, 0.0]], dtype=complex)


#: weight of a coherent state that a Fock cut may leave out
COHERENT_CUT_TOLERANCE = 1e-6


def coherent_vector(alpha: complex, dim: int) -> np.ndarray:
    """Fock amplitudes of the coherent state |α⟩ on ``dim`` levels, built in logarithms (neither αⁿ nor n! overflows)
    and normalized.  ``ValueError`` when the cut leaves out more than 1e-6 of the state's weight: the normalized
    vector would be another state."""
    dim, a = int(dim), complex(alpha)
    if dim < 1:
        raise ValueError("a Fock space has at least one level")
    n = np.arange(dim)
    if a == 0:
        return np.eye(dim)[0]
    mod = np.exp(-0.5 * abs(a) ** 2 + n * np.log(abs(a)) - 0.5 * gammaln(n + 1))
    weight = float(np.sum(mod**2))
    if weight < 1.0 - COHERENT_CUT_TOLERANCE:
        raise ValueError(f"{dim} Fock levels hold {weight:.6f} of the coherent state of |alpha| = {abs(a):.4g} "
                         f"({abs(a) ** 2:.4g} photons): raise the cut")
    v = mod * (np.sign(a.real) ** n if a.imag == 0 else np.exp(1j * np.angle(a) * n))
    return v / np.sqrt(weight)


@dataclass(frozen=True)
class TwoLevelEmitterSource:
    """The driven two-level emitter coupled to one mode — the exact joint problem of the identity registry's oracle."""

    g: float = 0.0025
    omega_c: float = 1.0
    delta: float = 1.2
    rabi: float = 0.5
    n_cycles: float = 6.0
    pts_per_cycle: int = 120
    n_fock: int = 24

    def grid(self) -> np.ndarray:
        n_t = int(self.n_cycles * self.pts_per_cycle) + 1
        return np.linspace(0.0, self.n_cycles * 2 * np.pi, n_t)

    def generator(self) -> HybridGenerator:
        T = self.n_cycles * 2 * np.pi
        a, ad = field_operators(self.n_fock)

        def h_matter(t):
            return 0.5 * self.delta * SZ + self.rabi * np.sin(np.pi * t / T) ** 2 * np.cos(t) * SX

        return HybridGenerator(MatterSpec.two_level(self.delta), FieldSpec(dims=(self.n_fock,)), h_matter,
                               self.omega_c * ad @ a, couplings=((self.g, SX, a + ad),))

    def emitter_correlations(self) -> dict:
        """The emitter alone (no field): its trajectory, step propagators, mean dipole and connected two-time kernel
        with the same midpoint scheme as the joint propagation — the order-2/3 source data of the cumulant ladder."""
        from scipy.linalg import expm
        t = self.grid()
        T = self.n_cycles * 2 * np.pi
        dt = t[1] - t[0]
        n_t = t.size

        def h_atom(tt):
            return 0.5 * self.delta * SZ + self.rabi * np.sin(np.pi * tt / T) ** 2 * np.cos(tt) * SX

        psi = np.zeros((n_t, 2), dtype=complex)
        psi[0] = [0.0, 1.0]
        Us = []
        for k in range(1, n_t):
            U = expm(-1j * dt * h_atom(0.5 * (t[k] + t[k - 1])))
            Us.append(U)
            psi[k] = U @ psi[k - 1]
        d_mean = np.array([np.real(np.conj(psi[k]) @ SX @ psi[k]) for k in range(n_t)])
        K = np.zeros((n_t, n_t), dtype=complex)
        for j in range(n_t):
            phi = SX @ psi[j]
            for k in range(j, n_t):
                if k > j:
                    phi = Us[k - 1] @ phi
                K[k, j] = complex(np.conj(psi[k]) @ SX @ phi) - d_mean[k] * d_mean[j]
        K = K + np.triu(K.conj().T, 1)
        return {"t": t, "d_mean": d_mean, "kernel": K, "psi": psi, "propagators": Us, "omega_c": float(self.omega_c), "g": float(self.g)}

    def exact_joint(self, **kw: Any) -> HybridState:
        gen = self.generator()
        psi0 = HybridState.product(np.array([0.0, 1.0]), np.eye(self.n_fock)[0], gen.matter, gen.field)
        st = propagate(psi0, gen, self.grid(), method=kw.get("method", "expm"))
        # rotating-frame read-out of the mode at the final time (as the oracle does)
        tf = self.grid()[-1]
        a, _ = field_operators(self.n_fock)
        rot = np.kron(np.eye(2), np.diag(np.exp(1j * self.omega_c * tf * np.arange(self.n_fock))))
        return HybridState(rot @ st.data, st.matter, st.field, pure=True)

    def capability(self) -> Capability:
        return Capability("hybrid.TwoLevelEmitterSource", frozenset({"state:H", "exact_joint"}), frozenset(),
                          {"n_fock": (4, 64), "n_emitted": (0.0, 0.1)}, CostModel("n_t * (2 n_fock)^3", 3.0), flags=("closed_system",))


@dataclass(frozen=True)
class JaynesCummingsSource:
    """Resonant Jaynes–Cummings: vacuum Rabi oscillations at 2g, the unit-test anchor of the core."""

    g: float = 0.3
    detuning: float = 0.0
    n_fock: int = 4

    def generator(self) -> HybridGenerator:
        a, ad = field_operators(self.n_fock)
        return HybridGenerator(MatterSpec.two_level(self.detuning), FieldSpec(dims=(self.n_fock,)),
                               lambda t: 0.5 * self.detuning * SZ, np.zeros((self.n_fock, self.n_fock), complex),
                               couplings=((self.g, SP, a), (self.g, SP.T.copy(), ad)))

    def exact_joint(self, t_end: float = 5.0, n_steps: int = 500, **kw: Any) -> HybridState:
        gen = self.generator()
        psi0 = HybridState.product(np.array([1.0, 0.0]), np.eye(self.n_fock)[0], gen.matter, gen.field)
        return propagate(psi0, gen, np.linspace(0.0, t_end, n_steps + 1), method="expm")

    def excited_population(self, t: float) -> float:
        """P_e(t) = cos²(g t) at resonance (closed form)."""
        return float(np.cos(self.g * t) ** 2)


@dataclass(frozen=True)
class PINEMSource:
    """Free-electron–photon coupling on an energy ladder: H = g_Q b† a + g_Q* b a† for unit interaction time.

    ``b`` lowers the electron energy index by one (a shift operator); with a
    coherent field of amplitude α the classical limit gives the Bessel comb
    P_n = J_n(2|g_Q α|)², the analytic anchor of the ladder.  ``|g_Q| > 1`` marks
    the regime in which electron and field entangle strongly.
    """

    g_quantum: complex = 0.1
    n_sidebands: int = 10
    n_fock: int = 30
    field_alpha: Optional[complex] = None        # None: vacuum

    def __post_init__(self) -> None:
        if self.field_alpha:                         # the cut must hold the field: ``ValueError`` names the weight it holds
            coherent_vector(self.field_alpha, self.n_fock)

    def spec(self) -> tuple:
        return MatterSpec.ladder(self.n_sidebands), FieldSpec(dims=(self.n_fock,))

    def shift_operator(self) -> np.ndarray:
        d = 2 * self.n_sidebands + 1
        return np.diag(np.ones(d - 1), 1).astype(complex)         # b: |n> -> |n-1> (lowers the index)

    def generator(self) -> HybridGenerator:
        m, f = self.spec()
        a, ad = field_operators(self.n_fock)
        b = self.shift_operator()
        g = complex(self.g_quantum)
        return HybridGenerator(m, f, lambda t: np.zeros((m.dim, m.dim), complex), np.zeros((f.dim, f.dim), complex),
                               couplings=((g, b.conj().T, a), (np.conj(g), b, ad)))

    def exact_joint(self, n_steps: int = 1, **kw: Any) -> HybridState:
        """The joint electron–field state after the unit interaction time, exp(−iH)|E₀⟩ ⊗ |field⟩.

        H is time independent, so one exponential is exact: dense ``expm`` up to 256 dimensions, sparse
        ``expm_multiply`` above. ``n_steps`` > 1 splits the unit time into equal steps of the same exponential, which
        changes the state only at round-off."""
        gen = self.generator()
        m, f = self.spec()
        e0 = np.zeros(m.dim, complex)
        e0[self.n_sidebands] = 1.0                                  # the zero-loss peak
        fld = coherent_vector(self.field_alpha, f.dim) if self.field_alpha else np.eye(f.dim)[0]
        psi0 = HybridState.product(e0, fld, m, f)
        return propagate(psi0, gen, np.linspace(0.0, 1.0, n_steps + 1), method="krylov" if m.dim * f.dim > 256 else "expm")

    def energy_comb(self, state: HybridState) -> np.ndarray:
        return np.real(np.diag(state.reduced_matter_dm()))

    def bessel_comb(self) -> np.ndarray:
        g = abs(complex(self.g_quantum)) * abs(self.field_alpha or 0.0)
        n = np.arange(-self.n_sidebands, self.n_sidebands + 1)
        return jv(n, 2.0 * g) ** 2

    def edge_population(self, state: HybridState) -> float:
        comb = self.energy_comb(state)
        return float(comb[0] + comb[-1])

    def capability(self) -> Capability:
        return Capability("hybrid.PINEMSource", frozenset({"state:H", "exact_joint", "energy_comb"}), frozenset(),
                          {"n_sidebands": (1, 200), "edge_population": (0.0, 1e-6)}, CostModel("n_sidebands * n_fock", 1.0),
                          flags=("closed_system", "shift_structure"))


@dataclass(frozen=True)
class IonizationBackActionSource:
    """Back-action of an ionization event on a bright driver, in the displaced frame.

    Matter: {neutral, ionized}.  The ionization amplitude depends on the field
    through its quadrature, linearized around the classical amplitude:
    ``H_int = g_ion |i><n| ⊗ (1 + kappa x̂) + h.c.`` with ``x̂ = (a + a†)/√2`` the
    deviation quadrature of the displaced frame.  ``kappa`` is the logarithmic
    derivative of the ionization amplitude with respect to the field (an ADK
    rate gives ``kappa = d ln √Γ / dE`` at the working field); ``g_ion`` sets the
    ionization probability.  Conditioning on the ionized state returns the
    driver's conditional state, which is displaced and squeezed relative to
    the unconditional one: the back-action.
    """

    g_ion: float = 0.05
    kappa: float = 0.3
    alpha: complex = 0.0                     # the removed classical amplitude (recorded in the frame)
    n_fock: int = 30
    t_end: float = 1.0
    n_steps: int = 200

    def spec(self) -> tuple:
        return (MatterSpec((MatterLevel("neutral", 0.0), MatterLevel("ionized", 0.0)), "few_level"),
                FieldSpec(dims=(self.n_fock,), frame=Frame.DISPLACED, displacement=complex(self.alpha)))

    def generator(self) -> HybridGenerator:
        m, f = self.spec()
        a, ad = field_operators(self.n_fock)
        x = (a + ad) / np.sqrt(2.0)
        up = np.array([[0.0, 0.0], [1.0, 0.0]], dtype=complex)          # |ionized><neutral|
        coupling = np.eye(self.n_fock, dtype=complex) + self.kappa * x
        return HybridGenerator(m, f, lambda t: np.zeros((2, 2), complex), np.zeros((self.n_fock, self.n_fock), complex),
                               couplings=((self.g_ion, up, coupling), (self.g_ion, up.T.copy(), coupling)))

    def exact_joint(self, **kw: Any) -> HybridState:
        m, f = self.spec()
        psi0 = HybridState.product(np.array([1.0, 0.0]), np.eye(self.n_fock)[0], m, f)
        return propagate(psi0, self.generator(), np.linspace(0.0, self.t_end, self.n_steps + 1), method="expm")

    @staticmethod
    def kappa_from_adk(field_amplitude: float, ionization_potential: float, *, quadrature_scale: float) -> float:
        """The logarithmic derivative of the ADK ionization amplitude √Γ with respect to the field,
        κ = ½ d ln Γ/dE = (2 I_p)^{3/2} / (3 E²), converted to the mode's quadrature unit (the field per unit x̂)."""
        E, ip = float(field_amplitude), float(ionization_potential)
        return float((2.0 * ip) ** 1.5 / (3.0 * E**2) * quadrature_scale)

    def conditional_driver(self, state: HybridState) -> tuple:
        """Conditional field state after an ionization event (projected on |ionized>) and the ionization probability."""
        from .operations import condition
        P = np.diag([0.0, 1.0]).astype(complex)
        return condition(state, P, "matter")

    def capability(self) -> Capability:
        return Capability("hybrid.IonizationBackActionSource", frozenset({"state:H", "exact_joint", "back_action"}),
                          frozenset(), {"n_fock": (4, 128), "ionization_probability": (0.0, 0.5)},
                          CostModel("n_steps * (2 n_fock)^3", 3.0), flags=("linearized_rate", "displaced_frame"))


def heralded_photon_statistics(state: HybridState, loss_index: int, n_sidebands: int, n_fock: int) -> dict:
    """Photon statistics of the field heralded by an electron energy loss of ``loss_index`` quanta (the Feist 2022
    protocol): the conditional photon distribution, its heralded g⁽²⁾(0), and the coincidence-to-accidental ratio
    against the product of the marginals."""
    from .operations import fock_projectors, joint_distribution
    energy = fock_projectors(2 * n_sidebands + 1)
    photons = fock_projectors(n_fock)
    J = joint_distribution(state, energy, photons)
    row = n_sidebands - int(loss_index)
    p_cond = J[row] / max(J[row].sum(), 1e-300)
    n = np.arange(n_fock)
    mean = float(p_cond @ n)
    g2 = float((p_cond @ (n * (n - 1))) / mean**2) if mean > 0 else float("nan")
    marg_e, marg_p = J.sum(axis=1), J.sum(axis=0)
    coincidence = float(J[row, int(loss_index)])
    accidental = float(marg_e[row] * marg_p[int(loss_index)])
    return {"conditional_distribution": p_cond, "heralded_g2": g2, "mean_photons": mean, "coincidence": coincidence,
            "accidental": accidental, "car": coincidence / accidental if accidental > 0 else float("inf"), "joint": J}


__all__ = ["coherent_vector", "TwoLevelEmitterSource", "JaynesCummingsSource", "PINEMSource",
           "IonizationBackActionSource", "heralded_photon_statistics"]
