# SPDX-License-Identifier: MIT
"""Quantized-continuum propagation of the harmonics emitted under bright-squeezed-vacuum driving (watch-list item
``bsv_hhg_multimode_continuum``; de-la-Peña, Appel, Ciappina, Neufeld & Rubio, arXiv:2609.20559).

:class:`ultrafastq.qhhg.BSVDrivenTLS` treats the harmonic continuum as an *ensemble of coherent branches*: on each
quadrature branch of the driver the emitter follows a classical field and every harmonic mode ends in a coherent
state, so the correlation maps C⁽²⁾ and C⁽³⁾ come from averaging products of branch intensities.  This module does
the complementary calculation — the harmonic modes are quantized and propagated with the emitter,

    Ĥ(t) = (Δ/2)σ̂_z + Σ_q ω_q â†_qâ_q − σ̂_x[E_p(t) + Σ_q λ_q(â_q + â†_q)],

one branch at a time, and the branch results are averaged as the driver's quadrature distribution demands.  The
promotion rule for the watch-list item is that such a propagation must reproduce the branch ensemble as the coupling
goes to zero, which is what :func:`weak_coupling_scan` measures; at finite coupling the difference is the emitter's
own dipole fluctuations and the back-action of the emitted light, neither of which the branch ensemble carries."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np


def _mode_operators(cutoff: int) -> np.ndarray:
    n = int(cutoff) + 1
    return np.diag(np.sqrt(np.arange(1, n)), 1)


@dataclass
class ContinuumBSV:
    """Emitter plus a handful of quantized harmonic modes, driven branch by branch."""

    gap: float = 8.0
    omega_L: float = 1.0
    rabi: float = 2.0
    phi: float = 0.0
    orders: tuple = (3.0, 5.0, 7.0)
    coupling: float = 5e-3
    cutoff: int = 1
    cycles: float = 3.0
    steps: int = 400
    n_branches: int = 16
    envelope: str = "flat"
    n_emitters: int = 1
    _cache: dict = field(default_factory=dict, repr=False)

    def branch_nodes(self) -> tuple:
        from numpy.polynomial.hermite import hermgauss
        x, w = hermgauss(int(self.n_branches))
        return x, w / np.sqrt(np.pi)

    def times(self) -> np.ndarray:
        return np.linspace(0.0, 2 * np.pi * self.cycles / self.omega_L, int(self.steps) + 1)

    def branch_field(self, p: float, t: np.ndarray) -> np.ndarray:
        env = np.ones_like(t) if self.envelope == "flat" else np.sin(np.pi * t / t[-1]) ** 2
        return np.sqrt(2.0) * self.rabi * float(p) * np.sin(self.omega_L * t - self.phi / 2) * env

    def _operators(self):
        m = int(self.cutoff) + 1
        n_modes = len(self.orders)
        # N identical emitters driven in phase share the symmetric (Dicke) subspace of total spin N/2: sigma_z and
        # sigma_x of one emitter become 2J_z and 2J_x of the collective spin (dimension N + 1); N = 1 is the two-level
        # emitter.
        jj = 0.5 * int(self.n_emitters)
        mz = np.arange(jj, -jj - 1, -1)
        jp = np.diag(np.sqrt(jj * (jj + 1) - mz[1:] * (mz[1:] + 1)), 1)
        sz = 2 * np.diag(mz)
        sx = jp + jp.T
        eye2, eye_m = np.eye(len(mz)), np.eye(m)

        def kron(*ops):
            out = ops[0]
            for o in ops[1:]:
                out = np.kron(out, o)
            return out
        a_ops = []
        for k in range(n_modes):
            fac = [eye2] + [eye_m] * n_modes
            fac[k + 1] = _mode_operators(self.cutoff)
            a_ops.append(kron(*fac))
        return {"sz": kron(sz, *([eye_m] * n_modes)), "sx": kron(sx, *([eye_m] * n_modes)), "a": a_ops,
                "dim": len(mz) * m**n_modes, "n_spin": len(mz)}

    def propagate_branch(self, p: float) -> np.ndarray:
        """Joint emitter–continuum state after the pulse on one quadrature branch."""
        from scipy.linalg import expm
        ops = self._operators()
        sz, sx, a = ops["sz"], ops["sx"], ops["a"]
        h_modes = sum(float(w) * self.omega_L * (ai.conj().T @ ai) for w, ai in zip(self.orders, a))
        coupling = sum(float(self.coupling) * (ai + ai.conj().T) for ai in a)
        t = self.times()
        dt = t[1] - t[0]
        field = self.branch_field(p, t)
        psi = np.zeros(ops["dim"], complex)
        # all emitters in the lower state (spin projection -N/2, the last spin index), all modes empty
        psi[(ops["n_spin"] - 1) * (ops["dim"] // ops["n_spin"])] = 1.0
        h0 = 0.5 * self.gap * sz + h_modes
        for k in range(int(self.steps)):
            e_mid = 0.5 * (field[k] + field[k + 1])
            h = h0 - sx * e_mid - sx @ coupling
            psi = expm(-1j * dt * h) @ psi
        return psi

    def correlations(self) -> dict:
        """Mode occupations and the normally ordered C⁽²⁾ map of the quantized continuum, averaged over branches, and
        the same quantities built from the *coherent* part of each branch alone — the piece the branch ensemble
        keeps.  The difference between the two is the emitter's own dipole fluctuation, which the ensemble drops."""
        ops = self._operators()
        a = ops["a"]
        x, w = self.branch_nodes()
        n_modes = len(self.orders)
        n = np.zeros(n_modes)
        c2 = np.zeros((n_modes, n_modes))
        n_coh = np.zeros(n_modes)
        c2_coh = np.zeros((n_modes, n_modes))
        for p, weight in zip(x, w):
            psi = self.propagate_branch(float(p))
            av = [ai @ psi for ai in a]
            mean = np.array([complex(np.vdot(psi, v)) for v in av])
            intens = np.abs(mean) ** 2
            for i in range(n_modes):
                n[i] += weight * float(np.real(np.vdot(av[i], av[i])))
                n_coh[i] += weight * intens[i]
                for j in range(n_modes):
                    v = a[j] @ av[i]
                    c2[i, j] += weight * float(np.real(np.vdot(v, v)))
                    c2_coh[i, j] += weight * intens[i] * intens[j]
        return {"orders": np.asarray(self.orders, float), "n": n, "C2": c2, "g2": c2 / np.outer(n, n),
                "n_coherent": n_coh, "C2_coherent": c2_coh, "g2_coherent": c2_coh / np.outer(n_coh, n_coh),
                "incoherent_fraction": 1 - n_coh / n}

    def branch_reference(self, n_nodes: int | None = None) -> dict:
        """The branch ensemble for the same emitter and driver, from :class:`BSVDrivenTLS`."""
        from .bsv_driven_tls import BSVDrivenTLS
        tls = BSVDrivenTLS(gap=self.gap, omega_L=self.omega_L, rabi=self.rabi, phi=self.phi, cycles=self.cycles,
                           steps_per_cycle=max(int(self.steps / self.cycles), 100), envelope=self.envelope)
        nodes = int(self.n_branches if n_nodes is None else n_nodes)
        return tls.correlation_spectrum(np.asarray(self.orders, float), order=2, n_nodes=nodes)


def weak_coupling_scan(model: ContinuumBSV, couplings=(2e-2, 1e-2, 5e-3)) -> dict:
    """Difference between the quantized continuum's g⁽²⁾ and the branch ensemble's as the coupling is reduced — the
    limit the watch-list item asks for."""
    ref = model.branch_reference()["g"]
    out = {"couplings": [], "max_deviation": [], "g2_continuum": [], "g2_branch": ref}
    for lam in couplings:
        m = ContinuumBSV(**{**model.__dict__, "coupling": float(lam), "_cache": {}})
        g = m.correlations()["g2"]
        out["couplings"].append(float(lam))
        out["max_deviation"].append(float(np.max(np.abs(g - ref))))
        out["g2_continuum"].append(g)
    return out


def collective_fluctuation_share(single_emitter_share, n_emitters, coherence: float = 1.0):
    """Share of a harmonic's photons that comes from the emitters' dipole fluctuations for N emitters: coherent emission
    adds in amplitude (N^2, times the phase-matching or coherence factor F <= 1), fluctuations add in intensity (N), so
    s(N) = s1 / [s1 + N F (1 - s1)].  For F = 1 (identical emitters in phase) this is what the exact collective
    propagation of :class:`ContinuumBSV` with ``n_emitters = N`` gives at weak coupling; for random phases F ~ 1/N and
    the share stays at its single-emitter value."""
    s1 = np.asarray(single_emitter_share, float)
    n = np.asarray(n_emitters, float)
    return s1 / (s1 + n * float(coherence) * (1 - s1))


def crossover_emitters(single_emitter_share, target_share: float = 0.1, coherence: float = 1.0):
    """Number of emitters (times the coherence factor) above which the fluctuation share falls below ``target_share``,
    i.e. above which the branch ensemble is accurate to that level for the photon number."""
    s1 = np.asarray(single_emitter_share, float)
    return s1 * (1 - target_share) / (target_share * (1 - s1) * float(coherence))


__all__ = ["ContinuumBSV", "collective_fluctuation_share", "crossover_emitters", "weak_coupling_scan"]
