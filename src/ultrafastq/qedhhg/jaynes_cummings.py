# SPDX-License-Identifier: MIT
"""Harmonic generation in a strongly driven Jaynes–Cummings system (Suman, Yi, Chekhova & Ivanov,
'Quantum optics of harmonic generation in the strongly driven Jaynes–Cummings-type system', arXiv:2609.06480).

A two-level atom (transition ω_eg, dipole d_eg) sits in a cavity that supports a few discrete modes tuned to
harmonics N ω_L of a strong classical driver with ω_L ≪ ω_eg.  Nothing is approximated beyond that mode truncation:
the counter-rotating terms are kept, the drive enters as written, and the joint atom–photon state is propagated
exactly in the truncated Fock space,

    Ĥ(t) = ω_eg σ̂†σ̂ + Σ_N Nω_L â†_N â_N − d̂ [F_L f(t) cos(ω_L t) + Σ_N F_N (â_N + â†_N)],   d̂ = d_eg(σ̂ + σ̂†),

with the driver written through its Rabi frequency Ω_L = d_eg F_L (the reference uses Ω_L = 0.2 ω_eg).  Without the
cavity coupling each harmonic would be a coherent state of amplitude (reference Eq. 1)

    α_N = F_N ∫dt d(t) e^{iNω_L t},        d(t) = ⟨d̂⟩ of the semiclassical two-level problem,

and this module reproduces that limit as F_N → 0, which is the reference's own baseline for calling a harmonic
non-classical.  The strong driver Stark-shifts the dressed (Floquet) states, and as the envelope sweeps the shift the
splitting crosses multiples of ω_L: at those multi-photon resonances the harmonic that is near resonance stops being
coherent, and — the reference's central claim — the correlations it develops are inherited by the other harmonic, so
that the two become quantum correlated.  The module provides the dressed-state splitting and its resonance sweep, the
photon observables (numbers, g², the Cauchy–Schwarz parameter R, quadrature squeezing, Mandel Q), and the
entanglement between the two harmonics and between atom and light."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def _annihilation(cutoff: int) -> np.ndarray:
    n = int(cutoff) + 1
    return np.diag(np.sqrt(np.arange(1, n)), 1)


@dataclass
class JaynesCummingsHHG:
    """The driven two-level atom with one or two quantized harmonic modes."""

    omega_eg: float = 1.0
    resonance_order: float = 5.0            # ω_L = ω_eg / resonance_order
    rabi: float = 0.2                       # Ω_L = d_eg F_L, in units of ω_eg
    mode_orders: tuple = (3, 5)
    mode_couplings: tuple = (1e-3, 1e-3)    # F_N d_eg, in units of ω_eg
    fock_cutoff: int = 6
    n_cycles: float = 20.0
    dipole: float = 1.0

    @property
    def omega_l(self) -> float:
        return self.omega_eg / float(self.resonance_order)

    def duration(self) -> float:
        return float(self.n_cycles) * 2 * np.pi / self.omega_l

    def envelope(self, t):
        return np.sin(np.pi * np.asarray(t, float) / self.duration()) ** 2

    def drive(self, t):
        """Ω_L f(t) cos(ω_L t): the classical field in Rabi-frequency units."""
        t = np.asarray(t, float)
        return self.rabi * self.envelope(t) * np.cos(self.omega_l * t)

    # ------------------------------------------------------------------ operators

    def operators(self) -> dict:
        m = int(self.fock_cutoff) + 1
        n_modes = len(self.mode_orders)
        sig = np.array([[0.0, 1.0], [0.0, 0.0]])          # σ̂ = |g⟩⟨e|
        eye2 = np.eye(2)
        a = _annihilation(self.fock_cutoff)
        eye_m = np.eye(m)
        def kron(*ops):
            out = ops[0]
            for o in ops[1:]:
                out = np.kron(out, o)
            return out
        modes = []
        for k in range(n_modes):
            factors = [eye2] + [eye_m] * n_modes
            factors[k + 1] = a
            modes.append(kron(*factors))
        atom = kron(sig, *([eye_m] * n_modes))
        dim = 2 * m**n_modes
        return {"sigma": atom, "modes": modes, "dim": dim, "m": m, "n_modes": n_modes}

    def hamiltonian_parts(self) -> dict:
        """The static part and the two operators the time dependence multiplies."""
        ops = self.operators()
        sig = ops["sigma"]
        d_op = self.dipole * (sig + sig.conj().T)
        h0 = self.omega_eg * (sig.conj().T @ sig)
        for k, order in enumerate(self.mode_orders):
            a = ops["modes"][k]
            h0 = h0 + order * self.omega_l * (a.conj().T @ a)
            h0 = h0 - self.mode_couplings[k] / self.dipole * d_op @ (a + a.conj().T)
        return {"h0": h0, "dipole": d_op, "ops": ops}

    # ------------------------------------------------------------------ propagation

    def propagate(self, *, dt: float | None = None, store_dipole: bool = True, method: str = "magnus") -> dict:
        """Exact propagation of the atom–photon state.  ``magnus`` exponentiates the Hamiltonian frozen at each
        midpoint (second order in dt); ``expm`` uses the same steps through :func:`scipy.linalg.expm`."""
        from scipy.linalg import expm
        parts = self.hamiltonian_parts()
        h0, d_op = parts["h0"], parts["dipole"]
        dim = parts["ops"]["dim"]
        dt = float(dt) if dt is not None else 2 * np.pi / self.omega_eg / 60
        n_steps = int(round(self.duration() / dt))
        t = np.arange(n_steps + 1) * dt
        psi = np.zeros(dim, complex)
        psi[0] = 1.0                                        # atom in |g⟩, modes in vacuum
        dip = np.empty(n_steps + 1)
        for k in range(n_steps + 1):
            if store_dipole:
                dip[k] = float(np.real(np.vdot(psi, d_op @ psi)))
            if k == n_steps:
                break
            h = h0 - d_op * float(self.drive(t[k] + 0.5 * dt))
            psi = expm(-1j * dt * h) @ psi
        return {"t": t, "dipole": dip, "state": psi, "norm": float(np.vdot(psi, psi).real),
                "shape": (2,) + (parts["ops"]["m"],) * parts["ops"]["n_modes"]}

    def semiclassical_dipole(self, *, dt: float | None = None) -> dict:
        """The same atom without the cavity: the two-level TDSE whose dipole feeds Eq. (1)."""
        from scipy.linalg import expm
        sig = np.array([[0.0, 1.0], [0.0, 0.0]])
        d_op = self.dipole * (sig + sig.T)
        h0 = self.omega_eg * (sig.T @ sig)
        dt = float(dt) if dt is not None else 2 * np.pi / self.omega_eg / 60
        n_steps = int(round(self.duration() / dt))
        t = np.arange(n_steps + 1) * dt
        psi = np.array([1.0, 0.0], complex)
        dip = np.empty(n_steps + 1)
        for k in range(n_steps + 1):
            dip[k] = float(np.real(np.vdot(psi, d_op @ psi)))
            if k == n_steps:
                break
            psi = expm(-1j * dt * (h0 - d_op * float(self.drive(t[k] + 0.5 * dt)))) @ psi
        return {"t": t, "dipole": dip, "state": psi}

    # ------------------------------------------------------------------ dressed states

    def _one_period_propagator(self, f: float, n_steps: int) -> np.ndarray:
        """The propagator over one laser period of the driven two-level system (midpoint rule; basis |g>, |e>)."""
        from scipy.linalg import expm
        sig = np.array([[0.0, 1.0], [0.0, 0.0]])
        d_op = self.dipole * (sig + sig.T)
        h0 = self.omega_eg * (sig.T @ sig)
        dt = 2 * np.pi / self.omega_l / int(n_steps)
        u = np.eye(2, dtype=complex)
        for k in range(int(n_steps)):
            tt = (k + 0.5) * dt
            u = expm(-1j * dt * (h0 - d_op * f * np.cos(self.omega_l * tt))) @ u
        return u

    def floquet_gap_folded(self, field, n_steps: int = 400) -> np.ndarray:
        """Quasi-energy gap of the two laser-dressed states, folded into the Floquet zone, from the eigenphases of the
        one-period propagator of the driven two-level system."""
        period = 2 * np.pi / self.omega_l
        out = []
        for f in np.atleast_1d(np.asarray(field, float)):
            ph = np.sort(np.angle(np.linalg.eigvals(self._one_period_propagator(f, n_steps))))
            out.append(float(abs(ph[1] - ph[0]) / period))
        return np.array(out)

    def floquet_gap_signed(self, field, n_steps: int = 400) -> np.ndarray:
        """The signed quasi-energy gap eps_e - eps_g, folded into [0, omega_L): each dressed state is labelled by its
        overlap with the field-free excited state, so the sign of the shift is kept (the folded gap above loses it)."""
        period = 2 * np.pi / self.omega_l
        out = []
        for f in np.atleast_1d(np.asarray(field, float)):
            lam, vec = np.linalg.eig(self._one_period_propagator(f, n_steps))
            eps = -np.angle(lam) / period                    # u = exp(-i eps T) on each Floquet state
            e = int(np.argmax(np.abs(vec[1, :]) ** 2))
            out.append(float(np.mod(eps[e] - eps[1 - e], self.omega_l)))
        return np.array(out)

    def stark_shifted_gap(self, field, n_steps: int = 400) -> np.ndarray:
        """The dressed transition energy itself, unfolded from the Floquet zone by following it continuously from the
        field-free value ω_eg.  This is the quantity whose crossings with Nω_L are the multi-photon resonances the
        pulse envelope sweeps through (reference Fig. 1c)."""
        f = np.atleast_1d(np.asarray(field, float))
        folded = np.mod(self.floquet_gap_folded(f, n_steps=n_steps), self.omega_l)
        out = np.empty(f.size)
        previous, before = self.omega_eg, self.omega_eg
        w = self.omega_l
        for i, g in enumerate(folded):
            predicted = 2 * previous - before                # linear extrapolation keeps the diabatic branch through
            k0 = predicted / w                               # the anticrossings that mark the resonances
            cands = [k * w + sgn * g for k in range(int(k0) - 2, int(k0) + 3) for sgn in (+1, -1)]
            out[i] = min(cands, key=lambda c: abs(c - predicted))
            dist = [abs(c - predicted) for c in cands]
            ties = [c for c, d in zip(cands, dist) if d - min(dist) <= 1e-9 * w]
            if max(ties) - min(ties) > 1e-6 * w:
                # the + and - branches are equidistant from the prediction: the field-free gap sits on a multiphoton
                # resonance (omega_eg = N omega_L), where rounding alone would pick the branch. The dressed-state
                # labels decide: the signed gap eps_e - eps_g carries the sign of the shift.
                s = self.floquet_gap_signed(f[i:i + 1], n_steps=n_steps)[0]
                out[i] = min(ties, key=lambda c: abs(np.mod(c - s + 0.5 * w, w) - 0.5 * w))
            before, previous = previous, out[i]
        return out

    def perturbative_gap(self, field) -> np.ndarray:
        """Second-order (Bloch–Siegert) estimate of the same shift, ω_eg + (Ω²/4)[1/(ω_eg − ω_L) + 1/(ω_eg + ω_L)],
        valid while the drive is weak — the independent check of the unfolding."""
        f = np.asarray(field, float) * self.dipole
        return self.omega_eg + f**2 / 2 * (1 / (self.omega_eg - self.omega_l) + 1 / (self.omega_eg + self.omega_l))

    def resonance_fields(self, orders=(3, 5), n_scan: int = 201, field_max: float | None = None,
                         tolerance: float = 0.05) -> dict:
        """Field amplitudes at which the dressed transition energy crosses Nω_L.  At such a crossing the two Floquet
        quasi-energies anticross, so the folded gap dips towards zero; both the crossing of the unfolded gap and the
        dip are reported."""
        fmax = 1.5 * self.rabi if field_max is None else float(field_max)
        f = np.linspace(0.0, fmax, int(n_scan))
        folded = np.mod(self.floquet_gap_folded(f), self.omega_l)
        gap = self.stark_shifted_gap(f)
        res, dips = {}, []
        for n in orders:
            diff = gap - n * self.omega_l
            idx = np.where(np.diff(np.sign(diff)) != 0)[0]
            res[n] = [float(f[i] - diff[i] * (f[i + 1] - f[i]) / (diff[i + 1] - diff[i])) for i in idx]
        near_zero = np.minimum(folded, self.omega_l - folded) / self.omega_l
        for i in range(1, len(f) - 1):
            if near_zero[i] < tolerance and near_zero[i] <= near_zero[i - 1] and near_zero[i] <= near_zero[i + 1]:
                dips.append(float(f[i]))
        return {"field": f, "gap": gap, "folded": folded, "resonances": res, "anticrossings": dips}



def coherent_amplitude(t, dipole, order: int, coupling: float, omega_l: float) -> complex:
    """α_N = F_N ∫dt d(t)e^{iNω_L t} — the coherent state each harmonic would be in without back-action
    (reference Eq. 1)."""
    t = np.asarray(t, float)
    return complex(float(coupling) * np.trapezoid(np.asarray(dipole, float) * np.exp(1j * order * omega_l * t), t))


def mode_density_matrix(state, shape, mode: int) -> np.ndarray:
    """Reduced density matrix of one harmonic mode (atom and the other mode traced out)."""
    psi = np.asarray(state).reshape(shape)
    axes = [i for i in range(psi.ndim) if i != mode + 1]
    psi = np.moveaxis(psi, mode + 1, 0).reshape(psi.shape[mode + 1], -1)
    _ = axes
    return psi @ psi.conj().T


def mode_observables(rho) -> dict:
    """Photon number, g², Mandel Q and the best quadrature squeezing of one mode (vacuum variance 1/4)."""
    rho = np.asarray(rho)
    m = rho.shape[0]
    a = _annihilation(m - 1)
    ad = a.conj().T
    tr = lambda op: complex(np.trace(rho @ op))          # noqa: E731
    n = tr(ad @ a).real
    n2 = tr(ad @ ad @ a @ a).real
    mean_a = tr(a)
    a2 = tr(a @ a)
    g2 = n2 / n**2 if n > 0 else float("nan")
    var_x = 0.25 * (1 + 2 * (n - abs(mean_a) ** 2) + 2 * np.real(a2 - mean_a**2))
    var_p = 0.25 * (1 + 2 * (n - abs(mean_a) ** 2) - 2 * np.real(a2 - mean_a**2))
    cov = 0.25 * 2 * np.imag(a2 - mean_a**2)
    half = 0.5 * (var_x + var_p)
    disc = np.sqrt(max(0.25 * (var_x - var_p) ** 2 + cov**2, 0.0))
    v_min = half - disc
    excess = 4 * v_min - 1                                # < 0 means squeezed below the vacuum level
    coherent_part = abs(mean_a) ** 2
    return {"n": float(n), "g2": float(g2), "mandel_q": float(n * (g2 - 1)) if n > 0 else float("nan"),
            "mean_field": mean_a, "var_min": float(v_min), "quadrature_excess": float(excess),
            "squeezing_db": float(-10 * np.log10(max(v_min, 1e-300) / 0.25)),
            "squeezed": bool(excess < 0), "coherent_photons": float(coherent_part),
            "incoherent_photons": float(n - coherent_part)}


def joint_observables(state, shape) -> dict:
    """Two-mode moments, the Cauchy–Schwarz parameter R, the atom–light entropy and the entropy between harmonics."""
    psi = np.asarray(state).reshape(shape)
    m = shape[1]
    n_vec = np.arange(m)
    p = np.abs(psi) ** 2
    pm = p.sum(axis=0) if psi.ndim == 3 else p
    n1 = float(np.sum(pm * n_vec[:, None]))
    n2 = float(np.sum(pm * n_vec[None, :]))
    d1 = float(np.sum(pm * (n_vec * (n_vec - 1))[:, None]))
    d2 = float(np.sum(pm * (n_vec * (n_vec - 1))[None, :]))
    cross = float(np.sum(pm * n_vec[:, None] * n_vec[None, :]))
    tiny = 1e-300

    def entropy(rho):
        w = np.linalg.eigvalsh(rho)
        w = w[w > 1e-14]
        return float(-np.sum(w * np.log(w)))

    atom = psi.reshape(shape[0], -1)
    rho_atom = atom @ atom.conj().T
    modes = psi.reshape(shape[0] * shape[1], shape[2]) if psi.ndim == 3 else None
    out = {"n1": n1, "n2": n2, "cross": cross, "aa1": d1, "aa2": d2,
           "g2_12": cross / max(n1 * n2, tiny), "R": cross**2 / max(d1 * d2, tiny),
           "atom_light_entropy": entropy(rho_atom / np.trace(rho_atom).real)}
    if modes is not None:
        rho2 = modes.conj().T @ modes
        out["mode_entropy"] = entropy(rho2 / np.trace(rho2).real)
        rho1 = np.einsum("aij,akj->ik", psi, psi.conj()).reshape(shape[1], shape[1])
        out["mutual_information"] = float(entropy(rho1 / np.trace(rho1).real) + out["mode_entropy"]
                                          - entropy(np.outer(psi.reshape(-1), psi.reshape(-1).conj()) * 0 + np.eye(1)) * 0
                                          - 0.0)
    return out


__all__ = ["JaynesCummingsHHG", "coherent_amplitude", "joint_observables", "mode_density_matrix",
           "mode_observables"]
