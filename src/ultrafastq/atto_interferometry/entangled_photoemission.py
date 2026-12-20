# SPDX-License-Identifier: MIT
"""Complete retrieval of attosecond photoemission dynamics from the photoelectron's reduced density matrix, when the
photoelectron is entangled with an unresolved ion (Berkane, Taïeb, Granveau, Salières, Bourassin-Bouchet, Lévêque &
Caillat, Phys. Rev. A 111, L041101 (2025); arXiv:2407.14139).

After ionization the pair is |ψ⟩ = Σ_v ∫dε A_v(ε) |ε⟩|χ_v⟩, and a measurement blind to the ion — KRAKEN or mixed-FROG,
which the library reconstructs in `measure` — gives only the photoelectron's reduced density matrix

    ρ(ε, ε′) = Σ_v A_v*(ε) A_v(ε′),        σ(ε) = ρ(ε, ε),        p = tr ρ² / (tr ρ)².

The retrieval rests on purification.  The Schmidt modes of ρ, B_m(ε) = √Λ_m f_m(ε), are a valid set of channel
amplitudes for an a-priori unknown orthonormal basis of the unresolved degree of freedom, and they are related to the
true A_v by a unitary (Hughston–Jozsa–Wootters).  The energy–time analysis of the reference,

    b_m(t) = ∫dε B_m(ε) e^{−iεt},      𝓑_m(ε; t) = (1/2π) ∫_{−∞}^{t} dt′ b_m(t′) e^{iεt′},
    ρ(ε, ε′; t) = Σ_m 𝓑_m*(ε; t) 𝓑_m(ε′; t),      I(t) = (1/2π) Σ_m |b_m(t)|²,

is linear in the amplitudes and sums over the channel index, so it is invariant under that unitary: the time-resolved
density matrix, the purity p(t), the Schmidt weights w_m(t) and the ionization rate I(t) built from the measured ρ alone
equal those built from the true channels.  That is the whole content of "complete retrieval", and
:func:`time_resolved_rdm` checks it directly (:func:`compare_retrieval`).

The demonstration source is the scheme the reference uses: an H₂-like molecule ionized by two identical XUV pulses
(54.29 eV, 1.60 fs sin² envelopes) whose separation τ tunes the ion–photoelectron entanglement against the vibrational
period.  Here the channel amplitudes come from first-order perturbation theory with a flat continuum,
A_v(ε) ∝ ⟨χ_v⁺|χ_0⟩ Ẽ(ε + I_p + E_v⁺ − E_0⁺), with Morse vibrational states of H₂ and H₂⁺ — a Franck–Condon model rather
than the reference's two-dimensional TDSE, so its purities and Schmidt weights are close to, not equal to, the reported
ones.  For a flat continuum the Wigner delay vanishes and the retrieved rate reproduces the pulse intensity exactly."""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

EV = 1.0 / 27.211386245988          # one electronvolt in hartree
FS = 1.0 / 0.02418884326585747      # one femtosecond in atomic units of time
CM = 1.0 / 219474.6313632           # one wavenumber in hartree
MU_H2 = 1836.15267343 / 2.0         # reduced nuclear mass of H2 (a.u.)

# Morse parameters (r_e in bohr, ω_e and ω_e x_e in cm⁻¹): ground-state H₂ and the ionic ground state H₂⁺
H2_NEUTRAL = (1.4011, 4401.21, 121.33)
H2_ION = (1.9972, 2321.7, 66.2)


# ------------------------------------------------------------------ vibronic source model

def morse_vibrational_states(r_e: float, we_cm: float, wexe_cm: float, *, mu: float = MU_H2,
                             r: Optional[np.ndarray] = None, n_states: int = 17) -> dict:
    """Vibrational eigenstates of a Morse oscillator V = D(1 − e^{−a(r−r_e)})² on a grid (finite differences), with
    D = ω_e²/(4ω_e x_e) and a = √(2μ ω_e x_e); the energies approach ω_e(v+½) − ω_e x_e(v+½)²."""
    r = np.linspace(0.5, 7.0, 1400) if r is None else np.asarray(r, float)
    we, wexe = we_cm * CM, wexe_cm * CM
    D = we**2 / (4.0 * wexe)
    a = np.sqrt(2.0 * mu * wexe)
    V = D * (1.0 - np.exp(-a * (r - r_e))) ** 2
    dr = r[1] - r[0]
    main = 1.0 / (mu * dr**2) + V
    off = -0.5 / (mu * dr**2) * np.ones(r.size - 1)
    from scipy.linalg import eigh_tridiagonal
    E, psi = eigh_tridiagonal(main, off, select="i", select_range=(0, int(n_states) - 1))
    psi = psi / np.sqrt(dr)
    psi *= np.sign(psi[np.argmax(np.abs(psi), axis=0), np.arange(psi.shape[1])])
    return {"r": r, "energies": E, "states": psi, "dr": dr}


def franck_condon_amplitudes(n_levels: int = 17, *, neutral=H2_NEUTRAL, ion=H2_ION) -> dict:
    """⟨χ_v⁺|χ_0⟩ between the neutral vibrational ground state and the first ``n_levels`` ionic states, with the
    ionic vibrational energies relative to v = 0."""
    r = np.linspace(0.5, 7.0, 1400)
    n0 = morse_vibrational_states(*neutral, r=r, n_states=1)
    ni = morse_vibrational_states(*ion, r=r, n_states=int(n_levels))
    fc = ni["states"].T @ n0["states"][:, 0] * n0["dr"]
    e = ni["energies"] - ni["energies"][0]
    return {"amplitudes": fc, "ion_energies": e, "gap01_ev": float((e[1] - e[0]) / EV),
            "period01_fs": float(2 * np.pi / (e[1] - e[0]) / FS)}


def xuv_double_pulse_spectrum(omega: np.ndarray, *, omega0_ev: float = 54.29, duration_fs: float = 1.60,
                              delay_fs: float = 0.0, n_t: int = 4096) -> np.ndarray:
    """Positive-frequency spectrum Ẽ(ω) = ∫ E(t) e^{iωt} dt of one or two identical sin²-envelope XUV pulses
    (full duration ``duration_fs``), the second delayed by ``delay_fs``."""
    T = duration_fs * FS
    tau = delay_fs * FS
    t = np.linspace(-T / 2, T / 2 + tau, int(n_t))
    dt = t[1] - t[0]

    def env(x):
        return np.where(np.abs(x) <= T / 2, np.cos(np.pi * x / T) ** 2, 0.0)

    w0 = omega0_ev * EV
    field = (env(t) + (env(t - tau) if tau > 0 else 0.0)) * np.exp(-1j * w0 * t)
    return (np.exp(1j * np.outer(np.asarray(omega, float), t)) @ field) * dt


def vibronic_amplitudes(eps: np.ndarray, *, delay_fs: float = 0.0, n_levels: int = 17, ip_ev: float = 15.43,
                        omega0_ev: float = 54.29, duration_fs: float = 1.60) -> dict:
    """Channel amplitudes A_v(ε) = ⟨χ_v⁺|χ_0⟩ Ẽ(ε + I_p + E_v⁺) (flat continuum, first order), on an energy grid in
    hartree."""
    fc = franck_condon_amplitudes(n_levels)
    eps = np.asarray(eps, float)
    A = np.array([c * xuv_double_pulse_spectrum(eps + ip_ev * EV + e, omega0_ev=omega0_ev, duration_fs=duration_fs,
                                                delay_fs=delay_fs)
                  for c, e in zip(fc["amplitudes"], fc["ion_energies"])])
    return {"eps": eps, "amplitudes": A, "franck_condon": fc, "delay_fs": float(delay_fs)}


# ------------------------------------------------------------------ analysis of a photoelectron RDM

def photoelectron_rdm(amplitudes: np.ndarray, eps: np.ndarray) -> np.ndarray:
    """ρ(ε, ε′) = Σ_v A_v*(ε) A_v(ε′) on the grid, weighted by √dε on each side so that matrix algebra is integration."""
    de = float(eps[1] - eps[0])
    A = np.asarray(amplitudes, complex) * np.sqrt(de)
    return A.conj().T @ A


def purity(rho: np.ndarray) -> float:
    """p = tr ρ² / (tr ρ)²."""
    rho = np.asarray(rho, complex)
    tr = np.real(np.trace(rho))
    return float(np.real(np.sum(rho * rho.T)) / tr**2)


def ion_purity(amplitudes: np.ndarray, eps: np.ndarray) -> float:
    """Purity of the ion's reduced state ρ_ion(v, v′) = ∫dε A_v(ε) conj(A_v′(ε)) — equal to the photoelectron's for a
    pure bipartite state (the Schmidt spectra coincide)."""
    de = float(eps[1] - eps[0])
    A = np.asarray(amplitudes, complex)
    return purity(A @ A.conj().T * de)


def schmidt_modes(rho: np.ndarray, eps: np.ndarray, *, tol: float = 1e-12) -> dict:
    """Purification: B_m(ε) = √Λ_m f_m(ε) from the eigenvectors of ρ, with weights W_m = Λ_m / tr ρ, ordered by
    weight.  Returned as amplitudes on the grid, in the same convention as the channel amplitudes."""
    de = float(eps[1] - eps[0])
    w, v = np.linalg.eigh(np.asarray(rho, complex))
    order = np.argsort(w)[::-1]
    w, v = w[order], v[:, order]
    keep = w > tol * max(w[0], 1e-300)
    lam = w[keep]
    # ρ = A†A with A rows the amplitudes; the equivalent amplitude rows are √Λ_m f_m*
    B = (np.sqrt(lam)[:, None] * v[:, keep].conj().T) / np.sqrt(de)
    return {"weights": lam / lam.sum(), "eigenvalues": lam, "amplitudes": B, "spectra": np.abs(B) ** 2,
            "n_modes": int(keep.sum())}


def time_resolved_rdm(amplitudes: np.ndarray, eps: np.ndarray, t: np.ndarray, *, center: Optional[float] = None,
                      snapshot_times: Sequence[float] = ()) -> dict:
    """The energy–time analysis of the reference applied to any set of channel amplitudes (true channels or Schmidt
    modes): temporal amplitudes b_m(t), the build-up amplitudes 𝓑_m(ε; t), and from them the purity p(t), the
    Schmidt weights w_m(t), the ionization rate I(t) and the density matrix at chosen times.  Energies are measured
    from ``center`` so that the temporal amplitudes are slow envelopes; nothing observable depends on that choice."""
    A = np.asarray(amplitudes, complex)
    eps = np.asarray(eps, float)
    t = np.asarray(t, float)
    e0 = float(np.mean(eps)) if center is None else float(center)
    de = float(eps[1] - eps[0])
    dt = float(t[1] - t[0])
    ph = np.exp(-1j * np.outer(t, eps - e0))                                  # (T, E)
    b = A @ ph.T * de                                                           # (M, T)
    rate = np.sum(np.abs(b) ** 2, axis=0) / (2 * np.pi)
    purities, total, weights, snaps = [], [], [], {}
    Bt = np.zeros(A.shape, complex)                                             # 𝓑_m(ε; t), cumulative
    snap_idx = {int(np.argmin(np.abs(t - s))): s for s in snapshot_times}
    for k in range(t.size):
        Bt += np.outer(b[:, k], np.conj(ph[k])) * dt / (2 * np.pi)
        G = Bt.conj() @ Bt.T * de                                              # Gram matrix of the modes
        tr = float(np.real(np.trace(G)))
        if tr > 0:
            ev = np.clip(np.linalg.eigvalsh(0.5 * (G + G.conj().T)), 0, None)
            purities.append(float(np.sum(ev**2) / tr**2))
            weights.append(np.sort(ev)[::-1][:4] / max(tr, 1e-300))
        else:
            purities.append(np.nan)
            weights.append(np.full(4, np.nan))
        total.append(tr)
        if k in snap_idx:
            snaps[snap_idx[k]] = Bt.conj().T @ Bt * de
    purities = np.asarray(purities)
    return {"t": t, "temporal_amplitudes": b, "rate": rate, "purity": purities, "yield": np.asarray(total),
            "weights": np.asarray(weights), "final_amplitudes": Bt, "snapshots": snaps, "center": e0}


def entanglement_speed(t: np.ndarray, p: np.ndarray, *, min_yield_fraction: float = 0.01,
                       yields: Optional[np.ndarray] = None) -> dict:
    """Largest decoherence rate −dp/dt and when it occurs, ignoring the earliest times where the purity of a nearly
    empty state is ill-defined."""
    t = np.asarray(t, float)
    p = np.asarray(p, float)
    ok = np.isfinite(p)
    if yields is not None:
        ok &= np.asarray(yields) >= min_yield_fraction * np.nanmax(yields)
    dp = np.gradient(np.where(ok, p, np.nan), t)
    k = int(np.nanargmin(dp))
    return {"max_rate": float(-dp[k]), "time": float(t[k])}


def compare_retrieval(amplitudes: np.ndarray, eps: np.ndarray, t: np.ndarray,
                      snapshot_times: Sequence[float] = ()) -> dict:
    """Run the energy–time analysis twice — on the true channel amplitudes and on the Schmidt modes of the measured
    density matrix alone — and report the largest differences in purity, rate and snapshot density matrices."""
    rho = photoelectron_rdm(amplitudes, eps)
    sm = schmidt_modes(rho, eps)
    true = time_resolved_rdm(amplitudes, eps, t, snapshot_times=snapshot_times)
    retr = time_resolved_rdm(sm["amplitudes"], eps, t, snapshot_times=snapshot_times)
    ok = np.isfinite(true["purity"]) & np.isfinite(retr["purity"]) & (true["yield"] > 1e-3 * true["yield"].max())
    snap_diff = max([float(np.max(np.abs(true["snapshots"][s] - retr["snapshots"][s]))) /
                     float(np.max(np.abs(true["snapshots"][s]))) for s in true["snapshots"]] or [0.0])
    return {"true": true, "retrieved": retr, "schmidt": sm,
            "purity_difference": float(np.max(np.abs(true["purity"][ok] - retr["purity"][ok]))),
            "rate_difference": float(np.max(np.abs(true["rate"] - retr["rate"])) / np.max(true["rate"])),
            "snapshot_difference": snap_diff}


__all__ = ["FS", "EV", "compare_retrieval", "entanglement_speed", "franck_condon_amplitudes", "ion_purity",
           "morse_vibrational_states", "photoelectron_rdm", "purity", "schmidt_modes", "time_resolved_rdm",
           "vibronic_amplitudes", "xuv_double_pulse_spectrum"]
