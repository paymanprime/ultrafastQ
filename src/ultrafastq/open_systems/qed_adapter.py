# SPDX-License-Identifier: MIT
"""Open joint electron-field dynamics of the few-mode QED engine.

``qedhhg.HarmonicModeQED`` propagates the electron and two quantized harmonic modes, psi(x, n_1, n_2), with an absorbing
mask that removes the ionized part.  Here that evolution is the no-jump part of a trace-preserving quantum-jump
unravelling with two kinds of channel:

* an ionization sink: the mask's norm loss is the no-jump evolution of jumps L_x = sqrt(2 W(x)) |sink><x| (one per grid
  point); a sink jump picks the absorption point x with weight sum_n |psi(x, n)|^2 (1 - mask(x)^2) and keeps the photon
  state psi(x, ., .) there, which then evolves under the photon-only master equation (mode energies and loss) to the end
  of the pulse;
* harmonic photon loss L_q = sqrt(kappa_q) a_q: the no-jump evolution damps the Fock components by
  exp(-kappa_q n_q dt / 2); a jump applies a_q.

Trajectories use waiting times (Dalibard, Castin and Molmer 1992): the unnormalized state evolves without jumps until
its squared norm falls below a uniform random number; the channel of the jump is drawn in proportion to its norm loss in
that step. The average over trajectories of the final two-mode photon density matrix is the emitted light, now including
the part that left with the ionized electron; the jump records allow conditioning (no ionization, a given number of lost
photons: ``TrajectoryResult.condition`` with ``keep_rdms=True``). For kappa = 0 the trajectories without a sink jump
follow the closed engine exactly, and the fraction of sink jumps estimates the closed engine's absorbed norm.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Sequence

import numpy as np

__all__ = ["OpenHarmonicQED", "photon_master_equation", "TrajectoryResult"]


def photon_master_equation(rho: np.ndarray, freqs: Sequence[float], kappa: Sequence[float], duration: float,
                           n_steps: int = 200) -> np.ndarray:
    """Evolve a two-mode photon density matrix rho[i, j, k, l] = <i j| rho |k l> for ``duration`` under
    H = sum_q w_q n_q and the dissipators kappa_q D[a_q] (exact matrix exponential of the Liouvillian)."""
    from scipy.linalg import expm
    m = rho.shape[0]
    a = np.diag(np.sqrt(np.arange(1, m)), 1)
    eye = np.eye(m)
    A = [np.kron(a, eye), np.kron(eye, a)]
    num = np.diag(np.arange(m)).astype(float)
    H = freqs[0] * np.kron(num, eye) + freqs[1] * np.kron(eye, num)
    d = m * m
    Id = np.eye(d)
    L = -1j * (np.kron(H, Id) - np.kron(Id, H.T))
    for k, Aq in zip(kappa, A):
        if k == 0:
            continue
        AdA = Aq.conj().T @ Aq
        L = L + k * (np.kron(Aq, Aq.conj()) - 0.5 * np.kron(AdA, Id) - 0.5 * np.kron(Id, AdA.T))
    r = rho.reshape(d, d)
    out = (expm(L * float(duration)) @ r.reshape(-1)).reshape(d, d)
    return out.reshape(m, m, m, m)


@dataclass
class TrajectoryResult:
    photon_rdm: np.ndarray                       # averaged two-mode photon density matrix (trace 1)
    sink_fraction: float
    photon_jumps: np.ndarray                     # mean number of photon-loss jumps per mode
    records: list = field(default_factory=list)  # per trajectory: (sink jump time or None, [(time, mode), ...])
    conditioned: dict = field(default_factory=dict)
    rdms: list = field(default_factory=list)     # per trajectory: its final photon density matrix (keep_rdms=True)

    def photon_numbers(self) -> np.ndarray:
        m = self.photon_rdm.shape[0]
        n = np.arange(m)
        diag = np.real(np.einsum("ijij->ij", self.photon_rdm))
        return np.array([np.sum(diag.sum(axis=1) * n), np.sum(diag.sum(axis=0) * n)])

    def condition(self, predicate) -> dict:
        """The emitted light conditioned on the jump record: the average photon density matrix of the
        trajectories whose record satisfies ``predicate(record)``, with record = (sink jump time or None, [(time, mode),
        ...]), and the estimated probability of that record.  Needs ``trajectories(keep_records=True, keep_rdms=True)``.
        Examples: no ionization, ``lambda r: r[0] is None``; ionized after t, ``lambda r: r[0] is not None and r[0] > t``;
        exactly k photons lost from mode q, ``lambda r: sum(1 for _, mq in r[1] if mq == q) == k``."""
        if not self.records or len(self.rdms) != len(self.records):
            raise ValueError("conditioning needs trajectories(keep_records=True, keep_rdms=True)")
        sel = [k for k, rec in enumerate(self.records) if predicate(rec)]
        n = len(self.records)
        p = len(sel) / n
        rdm = sum(self.rdms[k] for k in sel) / len(sel) if sel else None
        return {"rdm": rdm, "probability": p, "probability_se": float(np.sqrt(max(p * (1 - p), 0.0) / n)), "n": len(sel)}


@dataclass
class OpenHarmonicQED:
    """Quantum-jump trajectories of a ``qedhhg.HarmonicModeQED`` problem with an ionization sink and photon loss
    rates ``kappa`` (a.u., one per harmonic mode)."""
    qed: object
    kappa: tuple = (0.0, 0.0)
    order: int = 4

    def _pieces(self):
        q = self.qed
        g = q.atom.grid
        m = q.fock_cutoff + 1
        quad, qmat = q._quadrature_basis()
        return {"g": g, "m": m, "gs": q.atom.ground_state(kinetic="spectral", self_energy_modes=len(q.orders))["psi"],
                "mask": q.atom.mask(), "freqs": q.mode_frequencies(),
                "quad": quad, "qmat": qmat, "c": q.mode_couplings(),
                "v_static": q.atom.static_potential() + 0.5 * q.coupling**2 * g.x**2}

    def _sub_step_factory(self, P):
        q, g, m = self.qed, P["g"], P["m"]
        n_vec = np.arange(m)
        freqs, quad, qmat, c, v_static = P["freqs"], P["quad"], P["qmat"], P["c"], P["v_static"]
        cache: dict = {}

        def sub_step(psi, t_mid, h):                 # the closed engine's symmetric step, unchanged
            key = round(h, 15)
            if key not in cache:
                cache[key] = (np.exp(-0.5j * h * g.kinetic)[:, None, None],
                              np.exp(-0.5j * h * (freqs[0] * n_vec[:, None] + freqs[1] * n_vec[None, :]))[None, :, :])
            half_kin, phase_half = cache[key]
            fm = float(q.envelope(np.array([t_mid]))[0])
            em = q.field * fm * np.cos(q.omega * t_mid)
            psi = np.fft.ifft(half_kin * np.fft.fft(psi, axis=0), axis=0)
            psi = psi * np.exp(-1j * h * (v_static + g.x * em))[:, None, None]
            psi = psi * phase_half
            u = (g.x * fm)[:, None, None]
            psi = np.einsum("ij,xjk->xik", qmat.conj().T, psi)
            psi = np.einsum("kj,xij->xik", qmat.conj().T, psi)
            psi = psi * np.exp(-1j * h * u * (c[0] * quad[None, :, None] + c[1] * quad[None, None, :]))
            psi = np.einsum("ij,xjk->xik", qmat, psi)
            psi = np.einsum("kj,xij->xik", qmat, psi)
            psi = psi * phase_half
            return np.fft.ifft(half_kin * np.fft.fft(psi, axis=0), axis=0)
        return sub_step

    def trajectories(self, n_traj: int = 100, *, rng=None, keep_records: bool = True,
                     keep_states: bool = False, keep_rdms: bool = False) -> TrajectoryResult:
        rng = np.random.default_rng(0) if rng is None else rng
        P = self._pieces()
        g, m = P["g"], P["m"]
        sub_step = self._sub_step_factory(P)
        dt = float(self.qed.dt)
        n_steps = int(round(self.qed.duration() / dt))
        T_end = n_steps * dt
        if int(self.order) == 4:
            w1 = 1.0 / (2.0 - 2.0 ** (1.0 / 3.0))
            weights = (w1, 1.0 - 2 * w1, w1)
        else:
            weights = (1.0,)
        mask = P["mask"][:, None, None]
        n1 = np.arange(m)[None, :, None]
        n2 = np.arange(m)[None, None, :]
        k1, k2 = float(self.kappa[0]), float(self.kappa[1])
        damp = np.exp(-0.5 * dt * (k1 * n1 + k2 * n2))
        a = np.diag(np.sqrt(np.arange(1, m)), 1)
        rdm_sum = np.zeros((m, m, m, m), complex)
        rdm_no_sink = np.zeros((m, m, m, m), complex)
        n_sink, jumps = 0, np.zeros(2)
        records, finals, rdms = [], [], []
        for _ in range(int(n_traj)):
            psi = np.zeros((g.n, m, m), complex)
            psi[:, 0, 0] = P["gs"]
            r = rng.uniform()
            rec_sink, rec_ph = None, []
            for k in range(n_steps):
                t_here = k * dt
                for w in weights:
                    h = w * dt
                    psi = sub_step(psi, t_here + 0.5 * h, h)
                    t_here += h
                N0 = float(np.sum(np.abs(psi) ** 2) * g.spacing)
                nq = np.array([np.sum(np.abs(psi) ** 2 * n1), np.sum(np.abs(psi) ** 2 * n2)]) * g.spacing
                pre_mask = psi * damp
                N1 = float(np.sum(np.abs(pre_mask) ** 2) * g.spacing)
                psi = pre_mask * mask
                N2 = float(np.sum(np.abs(psi) ** 2) * g.spacing)
                if N2 >= r:
                    continue
                # a jump in this step: photon loss (N0 - N1, split by kappa_q <n_q>) or the sink (N1 - N2)
                d_ph, d_sink = max(N0 - N1, 0.0), max(N1 - N2, 0.0)
                share = np.array([k1 * nq[0], k2 * nq[1]])
                u = rng.uniform() * (d_ph + d_sink)
                t_jump = (k + 1) * dt
                if u < d_sink:
                    wx = np.sum(np.abs(pre_mask) ** 2, axis=(1, 2)) * (1.0 - P["mask"] ** 2)
                    x = rng.choice(g.n, p=wx / wx.sum())
                    ph = pre_mask[x]
                    ph = ph / np.linalg.norm(ph)
                    rho = np.einsum("ij,kl->ijkl", ph, ph.conj())
                    rho = photon_master_equation(rho, P["freqs"], (k1, k2), T_end - t_jump)
                    rdm_sum += rho
                    if keep_rdms:
                        rdms.append(rho)
                    n_sink += 1
                    rec_sink = t_jump
                    break
                qsel = 0 if rng.uniform() * share.sum() < share[0] else 1
                psi = np.einsum("ij,xjk->xik", a, psi) if qsel == 0 else np.einsum("kj,xij->xik", a, psi)
                psi = psi / np.sqrt(np.sum(np.abs(psi) ** 2) * g.spacing)
                jumps[qsel] += 1
                rec_ph.append((t_jump, qsel))
                r = rng.uniform()
            if rec_sink is None:
                psi = psi / np.sqrt(np.sum(np.abs(psi) ** 2) * g.spacing)
                r_ns = np.einsum("xij,xkl->ijkl", psi, psi.conj()) * g.spacing
                rdm_sum += r_ns
                rdm_no_sink += r_ns
                if keep_rdms:
                    rdms.append(r_ns)
                if keep_states:
                    finals.append(psi.copy())
            if keep_records:
                records.append((rec_sink, rec_ph))
        n = float(n_traj)
        out = TrajectoryResult(rdm_sum / n, n_sink / n, jumps / n, records, rdms=rdms)
        n_ns = int(n_traj) - n_sink
        out.conditioned["no_sink_rdm"] = rdm_no_sink / n_ns if n_ns else None      # conditioned on no ionization
        out.conditioned["n_no_sink"] = n_ns
        if keep_states:
            out.conditioned["no_sink_final_states"] = finals
        return out
