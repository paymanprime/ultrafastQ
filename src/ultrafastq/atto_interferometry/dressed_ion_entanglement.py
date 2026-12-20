# SPDX-License-Identifier: MIT
"""Entanglement between a photoelectron and a light-dressed ion (Nandi et al., 'Generation of entanglement using a
short-wavelength seeded free-electron laser', Sci. Adv. 10, eado0668 (2024); Stenquist & Dahlström, 'Harnessing time
symmetry to fundamentally alter entanglement in photoionization', Phys. Rev. Research 7, 013270 (2025)).

An intense extreme-ultraviolet pulse ionizes an atom and, tuned to a transition of the ion, keeps driving the ion it
leaves behind.  An electron born at t₀ is followed by the ion's Rabi dressing over the rest of the pulse, so the ion
ends in cos(θ/2)|g⟩ − i sin(θ/2)|e⟩ with θ(t₀) = ∫_{t₀}^∞ Ω(t) dt, and the joint state is

    |Ψ⟩ = ∫dε [c_g(ε)|g⟩ + c_e(ε)|e⟩] |ε⟩,   c_{g,e}(ε) ∝ ∫dt₀ a(t₀) e^{iεt₀} {cos, −i sin}(θ(t₀)/2),

with a(t₀) the ionization amplitude.  The total photoelectron spectrum shows the Grobe–Eberly (Autler–Townes) doublet,
split by the dressing strength, and the electron is entangled with the dressed ion: the first reference observed this
at a seeded free-electron laser, with the spectrum revealing the dressed-state dynamics.  The second shows why a
coincidence measurement of the field-free ion cannot see it for an ordinary (even) envelope — the channel-resolved
electron distributions look alike — and that an odd envelope, antisymmetric in time and of zero area, makes them
distinct, turning the parity of the pulse's time symmetry into a handle on the entanglement."""

from __future__ import annotations

import numpy as np


def envelope(t, kind: str = "even", duration: float = 1.0) -> np.ndarray:
    """Gaussian dressing envelope (even) or its antisymmetric counterpart (odd, zero area, equal peak magnitude)."""
    x = np.asarray(t, float) / float(duration)
    g = np.exp(-(x**2))
    return g if kind == "even" else x * g * np.sqrt(2 * np.e)


def channel_amplitudes(energies, *, kind: str = "even", rabi: float = 4.0, duration: float = 1.0,
                       n_t: int = 4001, span: float = 6.0) -> tuple:
    """c_g(ε) and c_e(ε) for an electron released with a Gaussian ionization amplitude while the ion is dressed by
    Ω(t) = rabi · envelope(t); energies measured from the line centre, in units of 1/duration."""
    t = np.linspace(-span * duration, span * duration, int(n_t))
    dt = t[1] - t[0]
    om = float(rabi) * envelope(t, kind, duration)
    cum = np.cumsum(om) * dt
    theta = cum[-1] - cum
    ion = np.exp(-(t / float(duration)) ** 2)
    ph = np.exp(1j * np.outer(np.asarray(energies, float), t))
    cg = (ph * (ion * np.cos(theta / 2))[None, :]).sum(1) * dt
    ce = (ph * (-1j * ion * np.sin(theta / 2))[None, :]).sum(1) * dt
    return cg, ce


def ion_state(energies, cg, ce) -> dict:
    """Reduced density matrix of the ion, its entanglement entropy with the electron (nats) and purity."""
    de = float(np.asarray(energies)[1] - np.asarray(energies)[0])
    pg = float(np.sum(np.abs(cg) ** 2) * de)
    pe = float(np.sum(np.abs(ce) ** 2) * de)
    x = complex(np.sum(cg * np.conj(ce)) * de)
    rho = np.array([[pg, x], [np.conj(x), pe]]) / (pg + pe)
    w = np.clip(np.real(np.linalg.eigvalsh(rho)), 1e-16, 1.0)
    return {"rho": rho, "entropy": float(-np.sum(w * np.log(w))), "purity": float(np.sum(w**2)),
            "p_ground": float(np.real(rho[0, 0])), "p_excited": float(np.real(rho[1, 1]))}


def doublet_splitting(energies, cg, ce, *, height: float = 0.2) -> float:
    """Separation of the outermost peaks of the total spectrum (zero if unresolved)."""
    from scipy.signal import find_peaks
    tot = np.abs(cg) ** 2 + np.abs(ce) ** 2
    pk, _ = find_peaks(tot, height=float(height) * tot.max())
    e = np.asarray(energies, float)
    return float(e[pk].max() - e[pk].min()) if len(pk) > 1 else 0.0


def channel_distinguishability(cg, ce) -> float:
    """Total-variation distance between the electron spectra recorded in coincidence with |g⟩ and with |e⟩."""
    a = np.abs(cg) ** 2
    b = np.abs(ce) ** 2
    return float(0.5 * np.sum(np.abs(a / a.sum() - b / b.sum())))


def envelope_area(kind: str = "even", duration: float = 1.0, rabi: float = 1.0) -> float:
    """Pulse area ∫Ω dt: √π·rabi·duration for the even envelope, zero for the odd one."""
    t = np.linspace(-8 * duration, 8 * duration, 20001)
    return float(np.trapezoid(float(rabi) * envelope(t, kind, duration), t))


__all__ = ["channel_amplitudes", "channel_distinguishability", "doublet_splitting", "envelope", "envelope_area",
           "ion_state"]


AU_INTENSITY_W_CM2 = 3.50944758e16
AU_ENERGY_EV = 27.211386245988
AU_TIME_FS = 0.02418884326585747


def hydrogenic_dipole_1s2p(charge: float = 2.0) -> float:
    """⟨1s|z|2p₀⟩ = 2⁷√2/3⁵ / Z (atomic units): 0.745 for hydrogen, 0.372 for He⁺."""
    return float(2**7 * np.sqrt(2) / 3**5 / float(charge))


def rabi_physical(intensity_wcm2: float, *, charge: float = 2.0) -> dict:
    """Resonant Rabi frequency of the hydrogenic 1s–2p transition (He⁺ by default) at a given intensity: Ω = d·E,
    the Autler–Townes splitting ħΩ in eV and the Rabi period in fs."""
    field = float(np.sqrt(float(intensity_wcm2) / AU_INTENSITY_W_CM2))
    omega_r = hydrogenic_dipole_1s2p(charge) * field
    return {"rabi_au": omega_r, "splitting_ev": omega_r * AU_ENERGY_EV, "period_fs": 2 * np.pi / omega_r * AU_TIME_FS,
            "field_au": field}


def fermi_entanglement(intensity_wcm2: float = 1.25e13, pulse_fwhm_fs: float = 50.0, *, kind: str = "even",
                       n_energies: int = 1201, n_t: int = 2001) -> dict:
    """Electron–ion entanglement for He⁺ dressed on its 1s–2p transition at a seeded-FEL intensity: the model of
    :func:`channel_amplitudes` with the Gaussian field envelope of an intensity FWHM ``pulse_fwhm_fs`` and the
    physical Rabi frequency; returns the dimensionless dressing Ω₀τ, the entropy and its ratio to the two-level bound
    ln 2, and the splitting and Rabi period."""
    r = rabi_physical(intensity_wcm2)
    tau_fs = float(pulse_fwhm_fs) / np.sqrt(2 * np.log(2))
    dressing = r["rabi_au"] * tau_fs / AU_TIME_FS
    eps = np.linspace(-25, 25, int(n_energies))
    cg, ce = channel_amplitudes(eps, kind=kind, rabi=float(dressing), n_t=int(n_t))
    st = ion_state(eps, cg, ce)
    return {**r, "dressing": float(dressing), "entropy": float(st["entropy"]),
            "entropy_over_bound": float(st["entropy"] / np.log(2))}
