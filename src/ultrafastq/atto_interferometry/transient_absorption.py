# SPDX-License-Identifier: MIT
"""Attosecond transient absorption of quantum-fluctuating XUV light in IR-dressed helium.

Mor, Yaffe, Shonfeld, Deutsch, Even Tzur and Dudovich, *Attosecond transient quantum fluctuations*, Research Square
rs-9463610/v1 (2026) — PREPRINT.  Bright squeezed vacuum (BSV) at half the driver frequency perturbs high-harmonic
generation in xenon; the half-integer harmonics ``2N ± ½`` carry the BSV's zero-mean fluctuations, shot by shot.  The
attosecond pulses excite helium dressed by a phase-locked IR field, and the transmitted spectrum is recorded on every
shot at every XUV-IR delay: ``I = |E_in + E_gen|²``, the generated field being linear in the input,
``E_gen(ω, Δt) = ∫ χ_eff(ω; Ω, Δt) E_in(Ω) dΩ``.  The dressed atom mixes harmonics of one comb two IR photons apart
(four-wave mixing, oscillating at ``2ω_IR`` with the delay) or four (six-wave mixing, ``4ω_IR``): for the zero-mean
half-integer harmonics the oscillation of the mean signal is carried entirely by the field-field covariance
``Re Cov(E_in, E_gen)``.

* :data:`HELIUM_SINGLET_EV`, :func:`helium_levels`, :class:`HeliumModel` — the singlet levels of helium (NIST ASD
  energies) with transition dipoles of the single-active-electron Tong-Lin potential (:mod:`ultrafastq.tdse3d`);
* :func:`dressed_kernel` — the dressed atom's response per unit amplitude of every tooth of the XUV comb at every
  delay: the excited amplitudes driven at first order by the XUV and to all orders by the IR (Strang splitting, the
  IR coupling exponentiated in the eigenbasis of the dipole matrix, the free decay after the IR summed in closed
  form), batched over teeth and delays;
* :func:`bsv_comb`, :func:`squeezed_vacuum_amplitudes` — the shot-by-shot XUV comb of BSV-perturbed HHG from
  :mod:`ultrafastq.semiclassical.perturbed_hhg` (odd, half-integer and even teeth, their SFA amplitudes and phases);
* :func:`ata_shots`, :func:`ata_statistics` — the transmitted spectra of every shot at chosen delays with the true
  input and generated fields, and their statistics at every delay;
* the analysis of the preprint, each step checked against the true fields: :func:`mean_decomposition` (the mean
  signal as input, generated, mean-mean and covariance terms), :func:`covariance_quadratures` (``Re Cov(A, B) =
  ⟨δX_A δX_B⟩ + ⟨δP_A δP_B⟩``), :func:`ratio_from_correlation` (the root of ``C r² − r + C = 0``),
  :func:`delay_analysis` (DC, the ``2ω_IR`` oscillation amplitude A and phase Φ by a band filter and the Hilbert
  transform), :func:`retrieve_generated` (``⟨|E_gen|²⟩ = ½[DC − √(DC² − A²)]`` and the shot amplitudes),
  :func:`reconstruct_time_domain` and :func:`histogram_collapse` (the delay invariance of the normalized statistics);
  :func:`alpha_components` and :func:`generated_power` show what the retrieval measures when both four-wave-mixing
  directions feed a harmonic (``|α_{+2} + α_{−2}*|²``, not ``|α_{+2}|² + |α_{−2}|²``).

The deterministic toy :func:`~ultrafastq.atto_interferometry.quantum_noise.stochastic_ata` is the analytic limit of
this chain (one α per frequency, no atom).  In the simulation the half-integer harmonics obey ``E_gen = α E_in`` to
10⁻³ of the generated power (the ratio relation and the delay invariance of the normalized histograms hold with it),
the retrieval ``½[DC − √(DC² − A²)]`` returns the interfering combination of the two mixing directions, and the bright
odd harmonics leak a small coherent field into the half-integer windows through the dressed atom's broadband
response, which dominates only the shots whose half-integer field is nearly zero.  Model scope: bound singlet states
(the continuum, autoionization and the IR coupling of the ground state are left out; a common linewidth stands for
ionization and resolution), the XUV at first order, the thin-medium generated field.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from ..semiclassical.perturbed_hhg import AU_EV, line_amplitudes, periodic_response, response_lines
from ..semiclassical.sfa import orbit_partition

__all__ = ["HELIUM_IP_EV", "HELIUM_SINGLET_EV", "HeliumModel", "alpha_components", "ata_shots", "ata_statistics",
           "bsv_comb", "covariance_quadratures", "generated_power",
           "delay_analysis", "dressed_kernel", "helium_levels", "histogram_collapse", "mean_decomposition",
           "ratio_from_correlation", "reconstruct_time_domain", "retrieve_generated", "squeezed_vacuum_amplitudes"]

AU_FS = 0.02418884326585747
AU_INTENSITY = 3.50944758e16
C_AU = 137.035999084
HC_EV_NM = 1239.84193

#: Singlet levels of He I (eV above the ground state), NIST Atomic Spectra Database (levels of He I, retrieved
#: 2026-10-12): (configuration) -> energy.  The ionization limit is :data:`HELIUM_IP_EV`.
HELIUM_SINGLET_EV: dict[str, float] = {
    "1s2": 0.0,
    "1s2s": 20.615774823, "1s3s": 22.920317359, "1s4s": 23.673570590, "1s5s": 24.0112149898, "1s6s": 24.1911602752,
    "1s7s": 24.2982859057, "1s8s": 24.3671800778,
    "1s2p": 21.2180227112, "1s3p": 23.08701852960, "1s4p": 23.74207006880, "1s5p": 24.04580040653,
    "1s6p": 24.21100267716, "1s7p": 24.31070817873, "1s8p": 24.375466697350,
    "1s3d": 23.07407479777, "1s4d": 23.73633503536, "1s5d": 24.042803412125, "1s6d": 24.209249793955,
    "1s7d": 24.309597381304, "1s8d": 24.374719544511,
    "1s4f": 23.737009722091, "1s5f": 24.043155648442, "1s6f": 24.2094557657828, "1s7f": 24.3097278970701,
    "1s8f": 24.3748073302369,
}
HELIUM_IP_EV = 24.587389011          # He I ionization energy (NIST ASD)
F_2P_DRAKE = 0.2761647               # 1¹S–2¹P oscillator strength of helium (Drake; Grabowski and Chernoff 0.27616499)
_L = "spdf"


def helium_levels(n_max: int = 7, l_max: int = 2) -> list:
    """The ground state and the singlet levels ``1snl`` with ``n ≤ n_max``, ``l ≤ l_max`` (``n_max ≤ 8``, ``l_max ≤ 3``):
    a list of ``(label, n, l, energy_ev)``, the ground state first."""
    out = [("1s2", 1, 0, 0.0)]
    for l in range(0, int(l_max) + 1):
        for n in range(max(2, l + 1), int(n_max) + 1):
            lab = f"1s{n}{_L[l]}"
            out.append((lab, n, l, HELIUM_SINGLET_EV[lab]))
    return out


@dataclass
class HeliumModel:
    """Few-level helium: NIST singlet energies and single-active-electron transition dipoles (z, m = 0) of the
    Tong-Lin He potential; ``gamma`` is the linewidth (FWHM, a.u.) of every excited state."""
    labels: list
    n: np.ndarray
    l: np.ndarray
    energies: np.ndarray          # a.u., ground state 0
    z: np.ndarray                 # a.u., the dipole matrix <a|z|b>
    gamma: float
    sae_energies: np.ndarray      # a.u., the model potential's own levels (diagnostic)

    @classmethod
    def build(cls, n_max: int = 7, l_max: int = 2, linewidth_ev: float = 0.02, *, dr: float = 0.05,
              r_max: Optional[float] = None, f_2p: Optional[float] = F_2P_DRAKE) -> "HeliumModel":
        """The levels of :func:`helium_levels` with radial functions of :func:`ultrafastq.tdse3d.states.bound_states`
        for ``TongLin("He")`` on a radial grid of step ``dr`` to ``r_max`` (default ``6 n_max² + 40``).  The
        single-active-electron model gives the excited-excited dipoles (one-electron transitions of the outer
        electron) but underestimates the ground-state transitions of two-electron helium (1¹S–2¹P: 0.177 against
        0.2762); with ``f_2p`` the ground-state dipoles are rescaled by one factor so that the 1¹S–2¹P oscillator
        strength is ``f_2p`` (Drake's value by default; ``None`` keeps the model's)."""
        from ..tdse3d.grid import RadialGrid
        from ..tdse3d.potentials import TongLin
        from ..tdse3d.states import bound_states

        lev = helium_levels(n_max, l_max)
        pot = TongLin("He")
        r_max = float(6 * n_max**2 + 40) if r_max is None else float(r_max)
        grid = RadialGrid(dr=float(dr), r_max=r_max, z_origin=pot.z_origin)
        r = grid.r
        radial, sae = {}, {}
        for l in range(0, int(l_max) + 1):
            k = int(n_max) - l if l > 0 else int(n_max)              # n = l+1 … n_max (1s … n_max s for l = 0)
            vals, vecs = bound_states(grid, pot, l, k=k)
            for i in range(k):
                n = l + 1 + i
                radial[(n, l)] = vecs[i]
                sae[(n, l)] = vals[i]
        N = len(lev)
        z = np.zeros((N, N))
        for a, (_, na, la, _) in enumerate(lev):
            for b, (_, nb, lb, _) in enumerate(lev):
                if lb == la + 1:
                    ang = (la + 1) / np.sqrt((2 * la + 1) * (2 * la + 3))
                    z[a, b] = z[b, a] = ang * float(np.sum(radial[(na, la)] * r * radial[(nb, lb)]) * grid.dr)
        if f_2p is not None:
            k2p = [x[0] for x in lev].index("1s2p")
            f_model = 2 * lev[k2p][3] / AU_EV * z[0, k2p] ** 2
            z[0, :] *= np.sqrt(float(f_2p) / f_model)
            z[:, 0] = z[0, :]
        return cls(labels=[x[0] for x in lev], n=np.array([x[1] for x in lev]), l=np.array([x[2] for x in lev]),
                   energies=np.array([x[3] for x in lev]) / AU_EV, z=z, gamma=float(linewidth_ev) / AU_EV,
                   sae_energies=np.array([sae[(x[1], x[2])] for x in lev]))

    def oscillator_strengths(self) -> dict:
        """Absorption oscillator strengths from the ground state, ``f = 2 ΔE |⟨g|z|e⟩|²`` (m = 0, linear
        polarization), by label."""
        return {lab: float(2 * self.energies[k] * self.z[0, k] ** 2) for k, lab in enumerate(self.labels) if self.l[k] == 1}


def _gauss_env(t, fwhm):
    return np.exp(-2.0 * np.log(2.0) * (np.asarray(t, float) / float(fwhm)) ** 2)    # amplitude, intensity FWHM fwhm


def dressed_kernel(model: HeliumModel, teeth: Sequence[float], delays: Sequence[float], omega_grid: Sequence[float], *,
                   omega_ir: float, ir_intensity: float = 2e12, ir_fwhm: float = 30.0 / AU_FS, ir_phase: float = 0.0,
                   xuv_fwhm: float = 10.0 / AU_FS, dt: float = 0.5, chunk: int = 400) -> dict:
    """The dressed atom's dipole spectrum per unit amplitude of each tooth of the XUV comb, at every delay.

    The XUV is ``Re Σ_k a_k g(t) e^{−iΩ_k t}`` (``g`` Gaussian of intensity FWHM ``xuv_fwhm``, centred at t = 0) and
    the IR ``E_IR(t) = E f(t − Δt) cos(ω_IR (t − Δt) + ir_phase)`` (Gaussian ``f`` of FWHM ``ir_fwhm``, peak intensity
    ``ir_intensity`` W/cm²): positive delays put the IR after the XUV, and the IR carrier moves with its envelope
    (phase-locked to the HHG driver whose crest is at t = 0).  The excited amplitudes obey, at first order in the
    XUV (rotating frame of each tooth, ground state at energy 0 and amplitude 1),
    ``i ḃ_e = (E_e − Ω_k − iΓ/2) b_e + Σ_e' z_ee' E_IR b_e' + ½ z_eg g(t)``, integrated by Strang splitting (the IR
    step exact in the eigenbasis of the excited-state dipole matrix, the source by the trapezoid rule); after the IR
    the free decay is summed in closed form.  All (a.u.): teeth Ω_k, delays, the spectrometer frequencies
    ``omega_grid``, ``omega_ir``.

    Returns
    -------
    dict
        ``"d"`` — the dipole spectra ``d̃_k(ω, Δt) = ∫ Σ_e z_ge c_e e^{iωt} dt`` (``(n_teeth, n_delays, n_omega)``),
        ``"E_in"`` — the input spectra per unit tooth amplitude (``(n_teeth, n_omega)``), and the inputs.
    """
    Om = np.asarray(teeth, float)
    tau = np.asarray(delays, float)
    w = np.asarray(omega_grid, float)
    nk, nd = Om.size, tau.size
    E = model.energies[1:]
    zx = model.z[1:, 1:]
    zg = model.z[0, 1:]
    lam, V = np.linalg.eigh(zx)
    Eir = np.sqrt(float(ir_intensity) / AU_INTENSITY)
    t0 = -3.0 * float(xuv_fwhm)
    t1 = float(tau.max()) + 2.5 * float(ir_fwhm)
    nt = int(np.ceil((t1 - t0) / float(dt)))
    t = t0 + float(dt) * np.arange(nt + 1)
    Dh = np.exp(-1j * (E[:, None, None] - Om[None, None, :] - 0.5j * model.gamma) * float(dt) / 2)  # (n_e, 1, n_k)
    b = np.zeros((E.size, nd, nk), complex)
    src = lambda s: (-0.5j * float(dt) * 0.5 * _gauss_env(s, xuv_fwhm)) * zg[:, None, None]       # noqa: E731
    dspec = np.zeros((nk, nd, w.size), complex)
    rel = w[None, :] - Om[:, None]                                                   # ω − Ω_k, (n_k, n_ω)
    buf_t, buf_d = [], []

    def flush():
        if not buf_t:
            return
        ts = np.array(buf_t)                                                           # (n_s,)
        D = np.array(buf_d)                                                            # (n_s, n_d, n_k)
        wts = np.full(ts.size, float(dt))
        for k in range(nk):
            ph = np.exp(1j * np.outer(ts, rel[k])) * wts[:, None]                      # (n_s, n_ω)
            dspec[k] += D[:, :, k].T @ ph
        buf_t.clear()
        buf_d.clear()

    def record(s, bb, weight=1.0):
        buf_t.append(s)
        buf_d.append(weight * (zg @ bb.reshape(E.size, -1)).reshape(nd, nk))

    ne = E.size
    VT = np.ascontiguousarray(V.T)
    record(t[0], b, 0.5)
    for i in range(nt):
        s0, s1 = t[i], t[i + 1]
        tm = 0.5 * (s0 + s1)
        ef = Eir * _gauss_env(tm - tau, ir_fwhm) * np.cos(omega_ir * (tm - tau) + ir_phase)
        b = Dh * (b + src(s0))
        y = (VT @ b.reshape(ne, -1)).reshape(ne, nd, nk) * np.exp(-1j * np.outer(lam, ef) * float(dt))[:, :, None]
        b = Dh * (V @ y.reshape(ne, -1)).reshape(ne, nd, nk) + src(s1)
        record(s1, b, 0.5 if i == nt - 1 else 1.0)
        if len(buf_t) >= int(chunk):
            flush()
    flush()
    # the free decay after t1: Σ_e z_ge b_e(t1) e^{iΔ t1} · i/(ω − E_e + iΓ/2) in the tooth frame
    tail = np.einsum("e,edk,ekw->kdw", zg, b,
                     1j / (w[None, None, :] - E[:, None, None] + 0.5j * model.gamma) * np.ones((1, nk, 1)))
    dspec += tail * np.exp(1j * rel * t1)[:, None, :]
    # the input spectra: ½ ∫ g(t) e^{i(ω − Ω_k) t} dt
    sig_t = float(xuv_fwhm) / (2 * np.sqrt(np.log(2.0)))
    E_in = 0.5 * np.sqrt(2 * np.pi) * sig_t * np.exp(-0.5 * (sig_t * rel) ** 2)
    return {"d": dspec, "E_in": E_in, "teeth": Om, "delays": tau, "omega": w, "omega_ir": float(omega_ir),
            "ir_intensity": float(ir_intensity)}


def squeezed_vacuum_amplitudes(n_shots: int, n_photons: float = 1e8, *, n_modes: int = 1, phase: float = np.pi,
                               rng: Optional[np.random.Generator] = None) -> np.ndarray:
    """Shot-by-shot amplitudes ``α`` (``(n_shots, n_modes)``) of single-mode (degenerate) squeezed vacuum with
    ``sinh²r = n_photons``: Wigner samples of the vacuum (covariance I/2) through the squeezer of
    :func:`~ultrafastq.gaussian_multimode.squeezer_symplectic`, oriented so that ``⟨α²⟩ = e^{iθ} sinh r cosh r``
    (``θ = phase``; θ = π is the squeezer's own orientation, the p quadrature amplified)."""
    from ..gaussian_multimode import squeezer_symplectic

    rng = rng or np.random.default_rng(0)
    r = float(np.arcsinh(np.sqrt(float(n_photons))))
    S = squeezer_symplectic([r], [0.5 * (float(phase) - np.pi)])
    z = (np.sqrt(0.5) * rng.standard_normal((int(n_shots), int(n_modes), 2))) @ S.T
    return (z[..., 0] + 1j * z[..., 1]) / np.sqrt(2.0)


def bsv_comb(*, intensity: float = 1e14, wavelength_nm: float = 800.0, ionization_potential: float = 0.4458,
             bsv_intensity: float = 1e9, teeth: Sequence[float] = tuple(np.arange(12.5, 19.01, 0.5)),
             max_order: int = 4) -> dict:
    """The XUV comb of HHG in a gas (xenon by default) driven by ``E₀ cos ωt`` and perturbed by degenerate BSV at
    ω/2: the line coefficients of :func:`~ultrafastq.semiclassical.perturbed_hhg.periodic_response` (short orbits,
    edge-safe partition) at the ``teeth`` (orders: odd, half-integer ``2N ± ½``, even).  ``"amplitudes"`` turns BSV
    amplitudes α (:func:`squeezed_vacuum_amplitudes`, field scaled to the mean intensity ``bsv_intensity``) into tooth
    amplitudes."""
    w = HC_EV_NM / float(wavelength_nm) / AU_EV
    E0 = float(np.sqrt(float(intensity) / AU_INTENSITY))
    part = orbit_partition(w, Ip=ionization_potential, E0=E0)
    pr = periodic_response(E0, w, ionization_potential, [0.5 * w], max_order=int(max_order),
                           excursion_weight=part["short"], tau_max=part["tau_max_short"])
    q = np.asarray(teeth, float)
    lines = [ln for ln in response_lines(pr, q.min() - 0.01, q.max() + 0.01, names=["b"])
             if np.min(np.abs(q - ln["q"])) < 1e-9]
    scale = float(np.sqrt(float(bsv_intensity) / AU_INTENSITY))

    def amplitudes(alpha: np.ndarray, n_photons: float = 1e8) -> np.ndarray:
        """Tooth amplitudes ``(n_shots, n_teeth)`` for BSV amplitudes ``α`` (``(n_shots,)``)."""
        norm = np.sqrt(np.sinh(np.arcsinh(np.sqrt(n_photons))) ** 2 + 0.5)
        la = line_amplitudes(lines, [0.5 * w], (scale * np.asarray(alpha) / norm)[:, None])
        out = np.zeros((la["amplitudes"].shape[0], q.size), complex)
        for j, qq in enumerate(la["q"]):
            out[:, int(np.argmin(np.abs(q - qq)))] = la["amplitudes"][:, 0, j]
        return out

    return {"teeth": q, "omega": w, "lines": lines, "amplitudes": amplitudes,
            "groups": ["odd" if abs(x - round(x)) < 1e-9 and round(x) % 2 else ("even" if abs(x - round(x)) < 1e-9
                       else ("2N+1/2" if int(np.floor(x)) % 2 == 0 else "2N-1/2")) for x in q]}


def _gen_kernel(kernel: dict, density_length: float) -> np.ndarray:
    """``K = −(2πiωNL/c) d̃``: the generated field per unit tooth amplitude (``(n_teeth, n_delays, n_ω)``)."""
    w = kernel["omega"]
    return -(2j * np.pi * w / C_AU) * float(density_length) * kernel["d"]


def ata_shots(kernel: dict, tooth_amplitudes: np.ndarray, *, density_length: float = 0.02,
              delay_indices: Sequence[int] = (0,)) -> dict:
    """Transmitted spectra of every shot at the delays ``delay_indices``: ``E_in(ω) = Σ_k a_k E_in,k(ω)``,
    ``E_gen(ω, Δt) = Σ_k a_k K_k(ω, Δt)`` with the thin-medium kernel ``K = −(2πiωNL/c) d̃`` (``NL`` =
    ``density_length``, atoms per a.u.²; the polarization is ``−N d̃``) and ``I = |E_in + E_gen|²``.
    ``tooth_amplitudes``: ``(n_shots, n_teeth)``.  Returns ``"E_in"`` (``(n_shots, n_ω)``), ``"E_gen"`` and ``"I"``
    (``(n_shots, n_sel, n_ω)``); for the statistics over all delays use :func:`ata_statistics`."""
    a = np.asarray(tooth_amplitudes, complex)
    sel = np.asarray(delay_indices, int)
    K = _gen_kernel(kernel, density_length)[:, sel, :]
    E_in = a @ kernel["E_in"]
    E_gen = np.einsum("sk,kdw->sdw", a, K)
    I = np.abs(E_in[:, None, :] + E_gen) ** 2
    return {"E_in": E_in, "E_gen": E_gen, "I": I, "delays": kernel["delays"][sel], "omega": kernel["omega"]}


def ata_statistics(kernel: dict, tooth_amplitudes: np.ndarray, *, density_length: float = 0.02) -> dict:
    """Shot statistics of the transmitted spectra at every delay, one delay at a time (``(n_delays, n_ω)`` each):
    ``"mean_I"``, ``"var_I"``, the terms of :func:`mean_decomposition` and the true ratio of the field-field
    correlation, ``"C"`` = ``⟨|E_in||E_gen|⟩/⟨|E_in|² + |E_gen|²⟩``, with ``"alpha"`` = ``⟨E_gen E_in*⟩/⟨|E_in|²⟩`` (the
    deterministic coefficient of ``E_gen = α E_in``) and ``"alpha_residual"``, the share of ``⟨|E_gen|²⟩`` that
    ``α E_in`` does not explain."""
    a = np.asarray(tooth_amplitudes, complex)
    K = _gen_kernel(kernel, density_length)
    E_in = a @ kernel["E_in"]
    nd = K.shape[1]
    keys = ("mean_I", "var_I", "input", "generated", "mean_mean", "covariance", "C", "alpha", "alpha_residual")
    out = {k: np.zeros((nd, E_in.shape[1]), complex if k == "alpha" else float) for k in keys}
    pin = (np.abs(E_in) ** 2).mean(axis=0)
    for d in range(nd):
        E_gen = a @ K[:, d, :]
        I = np.abs(E_in + E_gen) ** 2
        dec = mean_decomposition(E_in, E_gen)
        out["mean_I"][d], out["var_I"][d] = I.mean(axis=0), I.var(axis=0)
        for k in ("input", "generated", "mean_mean", "covariance"):
            out[k][d] = dec[k]
        out["C"][d] = (np.abs(E_in) * np.abs(E_gen)).mean(axis=0) / (np.abs(E_in) ** 2 + np.abs(E_gen) ** 2).mean(axis=0)
        al = (E_gen * np.conj(E_in)).mean(axis=0) / pin
        out["alpha"][d] = al
        out["alpha_residual"][d] = (np.abs(E_gen - al * E_in) ** 2).mean(axis=0) / (np.abs(E_gen) ** 2).mean(axis=0)
    out["delays"], out["omega"] = kernel["delays"], kernel["omega"]
    return out


# ---------------------------------------------------------------------------------------------------------------------
# the analysis of the preprint
# ---------------------------------------------------------------------------------------------------------------------

def mean_decomposition(E_in: np.ndarray, E_gen: np.ndarray) -> dict:
    """``⟨I⟩ = ⟨|E_in|²⟩ + ⟨|E_gen|²⟩ + 2 Re(⟨E_in⟩⟨E_gen⟩*) + 2 Re Cov(E_in, E_gen)`` over shots (the first axis), with
    ``Cov(A, B) = ⟨δA δB*⟩``: the mean-mean (coherent) and covariance (fluctuation) parts of the interference.
    Returns the four terms, their sum and the directly averaged ``"mean_I"``."""
    A, B = np.asarray(E_in), np.asarray(E_gen)
    mA, mB = A.mean(axis=0), B.mean(axis=0)
    cov = ((A - mA) * np.conj(B - mB)).mean(axis=0)
    terms = {"input": (np.abs(A) ** 2).mean(axis=0), "generated": (np.abs(B) ** 2).mean(axis=0),
             "mean_mean": 2 * np.real(mA * np.conj(mB)), "covariance": 2 * np.real(cov)}
    terms["sum"] = terms["input"] + terms["generated"] + terms["mean_mean"] + terms["covariance"]
    terms["mean_I"] = (np.abs(A + B) ** 2).mean(axis=0)
    return terms


def covariance_quadratures(A: np.ndarray, B: np.ndarray) -> dict:
    """``Re Cov(A, B) = ⟨δX_A δX_B⟩ + ⟨δP_A δP_B⟩`` (X, P the real and imaginary parts): both sides."""
    dA, dB = A - A.mean(axis=0), B - B.mean(axis=0)
    return {"re_cov": np.real((dA * np.conj(dB)).mean(axis=0)),
            "quadratures": (dA.real * dB.real).mean(axis=0) + (dA.imag * dB.imag).mean(axis=0)}


def ratio_from_correlation(C: np.ndarray) -> np.ndarray:
    """The perturbative root ``r = (1 − √(1 − 4C²))/(2C)`` of ``C r² − r + C = 0``, ``C = ⟨|E_in||E_gen|⟩/⟨|E_in|² +
    |E_gen|²⟩`` and ``r = |E_gen|/|E_in|`` (the generated field a fixed fraction of the input on every shot)."""
    C = np.asarray(C, float)
    return (1 - np.sqrt(np.clip(1 - 4 * C**2, 0.0, None))) / (2 * C)


def delay_analysis(delays: np.ndarray, signal: np.ndarray, omega_ir: float, *, harmonic: int = 2,
                   flat: float = 0.25, sigma: float = 0.35) -> dict:
    """DC, oscillation amplitude A and phase Φ of a delay scan ``signal(Δt, …)`` (first axis the delays, uniformly
    spaced): ``⟨I⟩ = DC + A cos Φ``.  The scan is Fourier transformed along the delay; the positive band around
    ``harmonic·ω_IR`` (flat to ``± flat·ω_IR``, Gaussian tails of rms ``sigma·ω_IR``) gives, transformed back, the
    analytic signal ``A e^{iΦ}``/2 (the Hilbert-transform route of the preprint), and the band below ``flat·ω_IR`` the
    DC.  The scan should span a whole number of oscillation periods: otherwise the leakage of the discrete transform
    biases A (by 18 % for 4.5 periods of ``2ω_IR`` in the helium simulation).  Returns ``"DC"``, ``"A"``, ``"Phi"``
    (shapes of ``signal``)."""
    tau = np.asarray(delays, float)
    y = np.asarray(signal, float)
    n = tau.size
    f = 2 * np.pi * np.fft.fftfreq(n, d=float(tau[1] - tau[0]))
    Y = np.fft.fft(y, axis=0)
    wc = harmonic * float(omega_ir)

    def band(center):
        d = np.abs(f - center) - flat * float(omega_ir)
        return np.where(d <= 0, 1.0, np.exp(-0.5 * (d / (sigma * float(omega_ir))) ** 2))
    shape = (n,) + (1,) * (y.ndim - 1)
    osc = np.fft.ifft(Y * band(wc).reshape(shape), axis=0)
    dc = np.real(np.fft.ifft(Y * band(0.0).reshape(shape), axis=0))
    return {"DC": dc, "A": 2 * np.abs(osc), "Phi": np.angle(osc)}


def alpha_components(alpha: np.ndarray, delays: np.ndarray, omega_ir: float, harmonics: Sequence[int] = (0, 2, -2, 4, -4)
                     ) -> dict:
    """The delay harmonics of the deterministic coefficient ``α(Δt) = Σ_n α_n e^{inω_IR Δt}`` (least squares along the
    first axis): ``α_{+2}`` comes from teeth two IR photons below (absorbing them), ``α_{−2}`` from teeth above.
    Returns ``{n: α_n}``."""
    tau = np.asarray(delays, float)
    X = np.column_stack([np.exp(1j * n * float(omega_ir) * tau) for n in harmonics])
    coef, *_ = np.linalg.lstsq(X, np.asarray(alpha).reshape(tau.size, -1), rcond=None)
    shape = np.asarray(alpha).shape[1:]
    return {n: coef[k].reshape(shape) for k, n in enumerate(harmonics)}


def generated_power(P_in: np.ndarray, comps: dict) -> dict:
    """What the retrieval measures and what is generated: with ``E_gen = α E_in`` and both four-wave-mixing
    directions, the ``2ω_IR`` oscillation of ``P_in |1 + α|²`` is that of a single component
    ``α_eff = α_{+2} + α_{−2}* (1 + α_0)/(1 + α_0)*``, so ``½[DC − √(DC² − A²)] ≈ P_in |α_eff|²`` (``"effective"``),
    while the oscillating generated power is ``P_in (|α_{+2}|² + |α_{−2}|²)`` (``"total"``): the two agree when one
    direction dominates."""
    a0, ap, am = comps[0], comps[2], comps[-2]
    eff = np.asarray(P_in) * np.abs(ap + np.conj(am) * (1 + a0) / np.conj(1 + a0)) ** 2
    return {"effective": eff, "total": np.asarray(P_in) * (np.abs(ap) ** 2 + np.abs(am) ** 2)}


def retrieve_generated(DC: np.ndarray, A: np.ndarray, Phi: Optional[np.ndarray] = None,
                       shots: Optional[np.ndarray] = None) -> dict:
    """``⟨|E_gen|²⟩ = ½[DC − √(DC² − A²)]`` (the perturbative root of ``x + y = DC``, ``2√(xy) = A``) and, with the
    phase Φ and shot intensities ``I⁽ᵏ⁾`` at the same delay, the shot amplitudes
    ``|E_gen⁽ᵏ⁾| = √(I⁽ᵏ⁾ [DC − √(DC² − A²)] / (2[DC + A cos Φ]))``."""
    DC, A = np.asarray(DC, float), np.asarray(A, float)
    root = np.sqrt(np.clip(DC**2 - A**2, 0.0, None))
    out = {"mean_gen_sq": 0.5 * (DC - root), "mean_in_sq": 0.5 * (DC + root)}
    if shots is not None and Phi is not None:
        out["shot_amplitudes"] = np.sqrt(np.asarray(shots, float) * (DC - root) / (2 * (DC + A * np.cos(Phi))))
    return out


def reconstruct_time_domain(omega: np.ndarray, amplitudes: np.ndarray, phases: np.ndarray, t: np.ndarray) -> np.ndarray:
    """``E(t) = Σ_ω |E(ω)| e^{−i(ωt − Φ(ω))}`` for spectra ``(…, n_ω)``: the shot-by-shot generated field with the
    shot-averaged spectral phase (the preprint's Eq. 37, here in the convention ``e^{−iωt}`` of a positive-frequency
    field)."""
    ph = np.exp(-1j * (np.outer(np.asarray(omega, float), np.asarray(t, float))))      # (n_ω, n_t)
    return (np.asarray(amplitudes) * np.exp(1j * np.asarray(phases))) @ ph


def histogram_collapse(samples: np.ndarray, *, bins: int = 40) -> dict:
    """Delay invariance of the normalized statistics: for shots ``(n_shots, n_delays)``, the histograms of
    ``I/⟨I⟩`` at every delay and their largest Kolmogorov-Smirnov distance to the delay-averaged one
    (``"ks_max"``), with ``"g2"`` per delay."""
    x = np.asarray(samples, float)
    nrm = x / x.mean(axis=0, keepdims=True)
    pooled = np.sort(nrm.ravel())
    ks = []
    for d in range(nrm.shape[1]):
        s = np.sort(nrm[:, d])
        cdf_s = np.searchsorted(s, pooled, side="right") / s.size
        cdf_p = np.arange(1, pooled.size + 1) / pooled.size
        ks.append(float(np.max(np.abs(cdf_s - cdf_p))))
    return {"ks": np.array(ks), "ks_max": float(max(ks)), "g2": (x**2).mean(axis=0) / x.mean(axis=0) ** 2}
