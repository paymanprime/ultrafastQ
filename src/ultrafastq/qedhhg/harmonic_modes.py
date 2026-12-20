# SPDX-License-Identifier: MIT
"""Two second-quantized harmonic modes driven by a classical laser: entanglement between emitted harmonics
(de-la-Peña, Appel, Rubio & Neufeld, 'Second-quantized numerical simulations of tunable entanglement in quantum high
harmonic generation', arXiv:2512.03987).

One active electron in a soft-Coulomb well sits at the centre of a cavity whose modes are kept only at two harmonics
of the driver, ω_i = pω_L and ω_j = qω_L.  In the displaced frame of the reference's Appendix A the driving coherent
state becomes a classical field and the two quantized modes start in vacuum, so (reference Eqs. 1–2)

    Ĥ(t) = −∂²_x/2 + V(x) + (λ²/2)N_modes x² + Σ_n ω_n â†_n â_n + x̂f(t)[Σ_n λ√(ω_n/2)(â_n + â†_n) + E₀cos(ω_L t)],

with λ = √(8π/L_C) and λ√(ω_n/2) = √(4πω_n/L_C).  The modes are populated only by the interaction.  At the end of the
pulse the photon state is conditioned on the electron having returned to its ground state (reference Eqs. C2–C3),
the ground state of the field-free Hamiltonian that is propagated (the Fourier kinetic energy and the self-energy of both
modes),
|φ⟩ = ⟨g|Ψ(t_F)⟩ normalised, and the quantum correlations are read from it:

    g²_ij = ⟨â†_iâ†_jâ_iâ_j⟩/⟨â†_iâ_i⟩⟨â†_jâ_j⟩,     R_ij = ⟨â†_iâ†_jâ_iâ_j⟩²/⟨â†²_iâ²_i⟩⟨â†²_jâ²_j⟩,

R_ij > 1 violating the Cauchy–Schwarz inequality that every classical two-mode state obeys, and so witnessing
non-classical inter-harmonic correlations.  Because a real beam illuminates many atoms at different intensities, the
reference averages the photon state over the focal intensity distribution (its Eqs. 4–7), ρ_tot(I₀) = ∫dI g(I)ρ(I)
with g(I) = 1/[I ln(I₀/I_min)] — a weight that is uniform in ln I — and shows that this changes the qualitative
behaviour of R.

The propagation is a symmetric Trotter split of the electron kinetic energy (Fourier), the x-diagonal potential and
driver, the free-mode phases (diagonal in Fock space) and the light–matter coupling.  The last is diagonal in the
quadrature basis of each mode, which is fixed, so the step costs two small dense transforms per mode.  An independent
Krylov propagation of the same sparse Hamiltonian is provided for checking."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .atoms import ModelAtom
from .envelopes import duration_letter, envelope_letter

AU_INTENSITY_W_CM2 = 3.50944758e16


def field_from_intensity(intensity_w_cm2: float) -> float:
    return float(np.sqrt(float(intensity_w_cm2) / AU_INTENSITY_W_CM2))


def intensity_from_field(field: float) -> float:
    return float(field**2 * AU_INTENSITY_W_CM2)


def _mode_operators(cutoff: int):
    n = int(cutoff) + 1
    a = np.diag(np.sqrt(np.arange(1, n)), 1)
    return a, a.conj().T


@dataclass
class HarmonicModeQED:
    """Electron plus two quantized harmonic modes under a classical driver."""

    atom: ModelAtom
    omega: float = 0.057
    orders: tuple = (3, 5)
    intensity_w_cm2: float = 1.0e14
    fock_cutoff: int = 2
    dt: float = 0.05
    cycles: float | None = None

    @property
    def coupling(self) -> float:
        return self.atom.coupling

    @property
    def field(self) -> float:
        return field_from_intensity(self.intensity_w_cm2)

    def mode_frequencies(self) -> np.ndarray:
        return np.array([o * self.omega for o in self.orders], float)

    def mode_couplings(self) -> np.ndarray:
        """λ√(ω_n/2) = √(4πω_n/L_C)."""
        return self.coupling * np.sqrt(self.mode_frequencies() / 2)

    def duration(self) -> float:
        return duration_letter(self.omega) if self.cycles is None else float(self.cycles) * 2 * np.pi / self.omega

    def envelope(self, t):
        if self.cycles is None:
            return envelope_letter(t, self.omega)
        T = self.duration()
        return np.sin(np.pi * np.asarray(t, float) / T) ** 2

    def _quadrature_basis(self):
        """Eigenbasis of (â + â†) in the truncated Fock space, shared by both modes."""
        a, ad = _mode_operators(self.fock_cutoff)
        w, q = np.linalg.eigh(a + ad)
        return w, q

    def propagate(self, *, keep_state: bool = False, order: int = 4) -> dict:
        """Trotter propagation of the electron–two-mode wavefunction.  ``order`` selects the symmetric second-order
        step or Yoshida's fourth-order composition of it; the fourth order is the default because the two-photon
        amplitudes that carry the correlation measures are far more delicate than the photon numbers."""
        g = self.atom.grid
        m = self.fock_cutoff + 1
        gs = self.atom.ground_state(kinetic="spectral", self_energy_modes=len(self.orders))   # stationary
        psi = np.zeros((g.n, m, m), complex)
        psi[:, 0, 0] = gs["psi"]
        dt = float(self.dt)
        n_steps = int(round(self.duration() / dt))
        t = np.arange(n_steps + 1) * dt
        f_env = self.envelope(t)
        mask = self.atom.mask()[:, None, None]
        freqs = self.mode_frequencies()
        n_vec = np.arange(m)
        quad, qmat = self._quadrature_basis()
        c = self.mode_couplings()
        v_static = self.atom.static_potential() + 0.5 * self.coupling**2 * g.x**2
        cache: dict = {}

        def sub_step(psi, t_mid, h):
            """Symmetric second-order step of length h with the Hamiltonian frozen at t_mid."""
            key = round(h, 15)
            if key not in cache:
                cache[key] = (np.exp(-0.5j * h * g.kinetic)[:, None, None],
                              np.exp(-0.5j * h * (freqs[0] * n_vec[:, None] + freqs[1] * n_vec[None, :]))[None, :, :])
            half_kin, phase_half = cache[key]
            fm = float(self.envelope(np.array([t_mid]))[0])
            em = self.field * fm * np.cos(self.omega * t_mid)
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

        if int(order) == 4:
            w1 = 1.0 / (2.0 - 2.0 ** (1.0 / 3.0))
            weights = (w1, 1.0 - 2 * w1, w1)
        else:
            weights = (1.0,)
        dipole = np.empty(n_steps + 1)
        for k in range(n_steps + 1):
            dipole[k] = float(np.sum(np.sum(np.abs(psi) ** 2, axis=(1, 2)) * g.x) * g.spacing)
            if k == n_steps:
                break
            t_here = t[k]
            for w in weights:
                h = w * dt
                psi = sub_step(psi, t_here + 0.5 * h, h)
                t_here += h
            psi = psi * mask
        phot = np.einsum("x,xij->ij", gs["psi"].conj(), psi) * g.spacing
        weight = float(np.real(np.vdot(phot, phot)))
        # two-mode photon density matrix traced over the electron (bound and unabsorbed continuum): the emitted light
        # without conditioning on the atom's final state, from which the coherent part |<a>|^2 and the dipole-fluctuation
        # part <a^dag a> - |<a>|^2 of each harmonic follow
        rdm = np.einsum("xij,xkl->ijkl", psi, psi.conj()) * g.spacing
        out = {"t": t, "dipole": dipole, "envelope": f_env, "field": self.field * f_env * np.cos(self.omega * t),
               "photon_state": phot / np.sqrt(weight), "ground_state_weight": weight,
               "photon_rdm": rdm, "norm": float(np.sum(np.abs(psi) ** 2) * g.spacing), "trotter_order": int(order)}
        if keep_state:
            out["state"] = psi
        return out

    def krylov_reference(self, *, steps_per_dt: int = 1) -> dict:
        """The same evolution from the sparse Hamiltonian with a Krylov exponential — an independent propagator."""
        import scipy.sparse as sp
        from scipy.sparse.linalg import expm_multiply
        g = self.atom.grid
        m = self.fock_cutoff + 1
        a, ad = _mode_operators(self.fock_cutoff)
        n_op = np.diag(np.arange(m).astype(float))
        freqs = self.mode_frequencies()
        c = self.mode_couplings()
        h_ph = sp.kron(sp.csr_matrix(freqs[0] * n_op), sp.identity(m)) + sp.kron(sp.identity(m), sp.csr_matrix(freqs[1] * n_op))
        coup = sp.kron(sp.csr_matrix(c[0] * (a + ad)), sp.identity(m)) + sp.kron(sp.identity(m), sp.csr_matrix(c[1] * (a + ad)))
        h_el = g.laplacian_matrix() + sp.diags(self.atom.static_potential() + 0.5 * self.coupling**2 * g.x**2)
        x_op = sp.diags(g.x)
        base = sp.kron(h_el, sp.identity(m * m)) + sp.kron(sp.identity(g.n), h_ph)
        gs = self.atom.ground_state(kinetic="finite_difference", self_energy_modes=len(self.orders))
        psi = np.zeros((g.n, m * m), complex)
        psi[:, 0] = gs["psi"]
        psi = psi.reshape(-1)
        dt = float(self.dt) * int(steps_per_dt)
        n_steps = int(round(self.duration() / dt))
        t = np.arange(n_steps + 1) * dt
        f = self.envelope(t)
        e_t = self.field * f * np.cos(self.omega * t)
        for k in range(n_steps):
            fm, em = 0.5 * (f[k] + f[k + 1]), 0.5 * (e_t[k] + e_t[k + 1])
            h = base + sp.kron(x_op, fm * coup) + sp.kron(sp.diags(g.x * em), sp.identity(m * m))
            psi = expm_multiply(-1j * dt * h.tocsc(), psi)
        psi = psi.reshape(g.n, m, m)
        phot = np.einsum("x,xij->ij", gs["psi"].conj(), psi) * g.spacing
        w = float(np.real(np.vdot(phot, phot)))
        return {"photon_state": phot / np.sqrt(w), "ground_state_weight": w}


def photon_observables(photon_state) -> dict:
    """Normally ordered moments of the two-mode photon state and the correlation measures built from them."""
    p = np.abs(np.asarray(photon_state)) ** 2
    m = p.shape[0]
    n1 = np.arange(m)[:, None] * np.ones((1, m))
    n2 = np.ones((m, 1)) * np.arange(m)[None, :]
    mean1, mean2 = float(np.sum(p * n1)), float(np.sum(p * n2))
    d1 = float(np.sum(p * n1 * (n1 - 1)))
    d2 = float(np.sum(p * n2 * (n2 - 1)))
    cross = float(np.sum(p * n1 * n2))
    tiny = 1e-300
    return {"n1": mean1, "n2": mean2, "aa1": d1, "aa2": d2, "cross": cross,
            "g2_11": d1 / max(mean1**2, tiny), "g2_22": d2 / max(mean2**2, tiny),
            "g2_12": cross / max(mean1 * mean2, tiny),
            "R": cross**2 / max(d1 * d2, tiny)}


def focal_weights(intensities) -> np.ndarray:
    """Weights of the focal distribution g(I) = 1/[I ln(I₀/I_min)] on a given intensity grid (uniform in ln I)."""
    i = np.asarray(intensities, float)
    w = 1.0 / i
    return w / np.sum(w)


def focal_average(observables, intensities) -> dict:
    """Moments of the focal-averaged mixed state ρ_tot and its R parameter (reference Eqs. 5–7)."""
    w = focal_weights(intensities)
    keys = ("n1", "n2", "aa1", "aa2", "cross")
    av = {k: float(np.sum(w * np.array([o[k] for o in observables]))) for k in keys}
    tiny = 1e-300
    av.update({"g2_12": av["cross"] / max(av["n1"] * av["n2"], tiny),
               "g2_11": av["aa1"] / max(av["n1"] ** 2, tiny), "g2_22": av["aa2"] / max(av["n2"] ** 2, tiny),
               "R": av["cross"] ** 2 / max(av["aa1"] * av["aa2"], tiny), "weights": w})
    return av


def log_intensity_grid(peak_w_cm2: float, min_w_cm2: float = 0.32e14, n: int = 12) -> np.ndarray:
    """The focal grid: log-uniform from I_min to the peak intensity (the reference's I_min = 0.32e14 W/cm²)."""
    return np.exp(np.linspace(np.log(float(min_w_cm2)), np.log(float(peak_w_cm2)), int(n)))


def cauchy_schwarz_violation(observables) -> bool:
    """R > 1: the two-mode Cauchy–Schwarz inequality is violated, so the state is non-classical."""
    return bool(observables["R"] > 1.0)


__all__ = ["AU_INTENSITY_W_CM2", "HarmonicModeQED", "cauchy_schwarz_violation", "field_from_intensity", "grid_certificate", "adaptive_fock_cutoff", "fock_tail_weights",
           "focal_average", "focal_weights", "intensity_from_field", "log_intensity_grid", "photon_observables"]


def fluctuation_share_from_rdm(rdm) -> dict:
    """Coherent and fluctuation parts of each mode of a two-mode photon density matrix rho[i, j, k, l] (row i, j; column
    k, l): n = <a^dag a>, coherent part |<a>|^2, fluctuation share 1 - |<a>|^2 / n, all normalized to the state's
    trace (the norm left in the box)."""
    r = np.asarray(rdm)
    m = r.shape[0]
    tr = float(np.real(np.einsum("ijij->", r)))
    a = np.diag(np.sqrt(np.arange(1, m)), 1)
    out = {}
    for k, name in ((0, "mode1"), (1, "mode2")):
        if k == 0:
            mean_a = np.einsum("ik,ijkj->", a, r)
            n = np.einsum("ik,ijkj->", a.T @ a, r)
        else:
            mean_a = np.einsum("jl,ijil->", a, r)
            n = np.einsum("jl,ijil->", a.T @ a, r)
        n = float(np.real(n)) / tr
        coh = float(abs(mean_a) ** 2) / tr**2
        out[name] = {"n": n, "coherent": coh, "fluctuation": n - coh, "share": 1 - coh / n if n > 0 else float("nan")}
    out["trace"] = tr
    return out


def grid_certificate(spacings=(0.15, 0.10, 0.075, 0.05, 0.025), *, observable: str = "R", tolerance: float = 0.01,
                     relative: bool = True, intensity_w_cm2: float = 1e14, coupling: float = 0.05, cycles: float = 2.0,
                     box: float = 60.0, absorber: float = 12.0, dt: float = 0.04, fock_cutoff: int = 7):
    """Grid certificate of a photon observable of the two-mode engine: the engine is run on the reference
    problem of the paper (one-dimensional atom, third and fifth harmonics, 1e14 W/cm^2, coupling 0.05, two cycles, box
    60 a.u., absorber 12 a.u., dt 0.04) at the grid ``spacings`` (coarse to fine) until ``observable`` of
    :func:`photon_observables` (the Cauchy-Schwarz ratio ``"R"`` by default) changes by at most ``tolerance`` between
    consecutive spacings.  Returns (the observables at the finest spacing reached, the ``uq.Certificate``)."""
    from ..uq import certify
    from .atoms import ElectronGrid, ModelAtom

    def run(spacing):
        atom = ModelAtom(ElectronGrid(length=float(box), spacing=float(spacing)), coupling=float(coupling),
                         absorber_width=float(absorber))
        qed = HarmonicModeQED(atom, intensity_w_cm2=float(intensity_w_cm2), fock_cutoff=int(fock_cutoff), dt=float(dt),
                              cycles=float(cycles))
        return photon_observables(qed.propagate()["photon_state"])
    return certify(run, lambda obs: float(obs[observable]), f"grid spacing ({observable})", tuple(spacings),
                   float(tolerance), relative=relative, note=f"two-mode engine, {fock_cutoff} quanta per mode")


def fock_tail_weights(photon_state) -> tuple:
    """Probability in the top Fock level of each mode, summed over the other mode: (tail of mode 1, tail of mode 2)."""
    P = np.abs(np.asarray(photon_state)) ** 2
    P = P / max(P.sum(), 1e-300)
    return float(P[-1, :].sum()), float(P[:, -1].sum())


def _stable(hist, tol: float, confirm: int) -> bool:
    """The last ``confirm`` relative changes of the observable are all at most ``tol``."""
    if len(hist) < confirm + 1:
        return False
    vals = [h[2] for h in hist[-(confirm + 1):]]
    if not all(np.isfinite(vals)):
        return False
    return all(abs(vals[i + 1] - vals[i]) <= tol * abs(vals[i + 1]) for i in range(confirm))


def adaptive_fock_cutoff(*, tail_weight: float = 1e-8, start: int = 2, max_cutoff: int = 10, step: int = 1,
                         observable: str = "R", observable_tolerance=None, confirm: int = 2, intensity_w_cm2: float = 1e14,
                         coupling: float = 0.05,
                         cycles: float = 2.0, box: float = 60.0, absorber: float = 12.0, dt: float = 0.04, spacing: float = 0.15):
    """Adaptive Fock truncation of the two-mode engine: the cutoff (quanta per mode) rises from ``start`` until the
    photon-number tail of both modes (the weight of their top Fock level, :func:`fock_tail_weights`) is at most
    ``tail_weight``, on the paper's reference problem (defaults as in :func:`grid_certificate`), and, with
    ``observable_tolerance``, until ``observable`` also changes by at most that relative amount between consecutive
    cutoffs, ``confirm`` times in a row (a single small change can be a chance crossing of an oscillation). A small tail
    alone does not converge ratios of higher moments: the Cauchy-Schwarz ratio R, built from second-order moments, needs
    several quanta per mode beyond the point where the tail weight is negligible, and is undefined below two quanta per
    mode (recorded as NaN). Returns (the observables at the last cutoff with the history of (cutoff, tail weight,
    observable), the ``uq.Certificate``)."""
    from ..uq import Certificate
    from .atoms import ElectronGrid, ModelAtom
    hist, obs = [], None
    m = int(start)
    while m <= int(max_cutoff):
        atom = ModelAtom(ElectronGrid(length=float(box), spacing=float(spacing)), coupling=float(coupling),
                         absorber_width=float(absorber))
        qed = HarmonicModeQED(atom, intensity_w_cm2=float(intensity_w_cm2), fock_cutoff=m, dt=float(dt), cycles=float(cycles))
        phot = qed.propagate()["photon_state"]
        obs = photon_observables(phot)
        tail = max(fock_tail_weights(phot))
        val = float(obs[observable]) if (m >= 2 or observable not in ("R", "g2_11", "g2_22", "g2_12")) else float("nan")
        hist.append((m, tail, val))
        tail_ok = tail <= float(tail_weight)
        obs_ok = observable_tolerance is None or _stable(hist, float(observable_tolerance), int(confirm))
        if tail_ok and obs_ok:
            break
        m += int(step)
    tail_ok = bool(hist and hist[-1][1] <= float(tail_weight))
    obs_ok = observable_tolerance is None or _stable(hist, float(observable_tolerance), int(confirm))
    cert = Certificate("fock_cutoff", tuple(h[0] for h in hist), tuple(h[1] for h in hist), float(tail_weight),
                       bool(tail_ok and obs_ok),
                       f"photon-number tail weight per mode; {observable} = " + ", ".join(f"{h[2]:.6g}" for h in hist))
    return {"observables": obs, "history": hist, "cutoff": hist[-1][0] if hist else None}, cert
