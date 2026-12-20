# SPDX-License-Identifier: MIT
"""The jet: collective emission of a real medium under a shared quantum driver, and the second-order closure of
collective emission against its third-order cumulants.

:mod:`.collective` decomposes the intensity of N emitters that share one driver sample into a coherent, a shared-driver
and an intrinsic part, given the mean dipole m and the intrinsic variance v of one emitter at every driver sample.  This
module supplies m and v for a real jet and the geometry that fixes how many emitters radiate together.

**Emitters per coherence cell.**  An element of a jet of thickness L and density rho at transverse position r carries
the harmonic dipole m(r) b(r), with b the longitudinal build-up of
:func:`~ultrafastq.propagation.macroscopic_bsv.phase_matching_amplitude` at the element's ionization (|b|^2 is the
phase-matching factor of the paper's propagation level).  Its coherent emission concentrates in the forward lobe; by
Parseval's theorem, int dOmega |A|^2 = (lambda_q^2) int d^2r |rho L m b|^2 for a field A(q_perp) that varies slowly over
lambda_q, so area elements add in intensity (as in :mod:`~ultrafastq.propagation.macroscopic_bsv`) and the coherent power
per emitter is (dP_1/dOmega)_fwd rho L lambda_q^2 |m b|^2.  The intrinsic fluctuations of each emitter radiate its whole
dipole pattern, (8 pi / 3)(dP_1/dOmega)_fwd v, attenuated by the jet as light emitted along it, tau_q.  Per emitter the
jet radiates

    N_c |m b|^2 + tau_q v,       N_c = 3 rho L lambda_q^2 / (8 pi)

when the detector collects the incoherent light over the full sphere: N_c is the number of emitters per coherence cell,
and this collection gives the largest intrinsic share of any detector that collects the whole coherent beam.  A
detector of (dipole-weighted) acceptance Omega, not narrower than the coherent beam, gives N_c = rho L lambda_q^2 / Omega.

**The jet.**  The driver's shots are the nodes of its intensity law (M-mode BSV: the Gamma law, with both signs of the
field, so that the odd harmonics change sign from shot to shot; a coherent driver: one shot), the thin target at focus
has shells of relative intensity u uniform in ln u (area weights du/u), and each shell at each shot has the local
intensity I u, the dipole m = sign sqrt(S_q(I u)) of a single-atom grid (``macroscopic_bsv.single_atom_grid``: the SFA
with depletion or a medium of ``ultrafastq.media``), the ionization of the grid's table and the intrinsic variance v of either a
single-emitter share s_1 (constant, or a function of the local intensity: v = m^2 s_1 / (1 - s_1)) or a grid that
carries its own intrinsic table: :func:`qed_emitter_grid` builds one from the few-mode QED engine
(``qedhhg.HarmonicModeQED``: the coherent part |<a>|^2 and the fluctuation <a^dag a> - |<a>|^2 of one atom's harmonic
modes, the photon state traced over the electron).

**The generalized share.**  With A = sum w m^2, V = sum w v and B = sum w |b|^2 m^2 over shots and shells,

    s_jet = tau V / (tau V + N_c B) = s_bar / [s_bar + (1 - s_bar) G],   s_bar = V / (V + A),   G = N_c F_eff / tau,

exactly, with F_eff = B / A the yield-weighted phase matching (the ratio of the phase-matched to the bare focal yield
of ``propagation.quantum_phase_matching``): the paper's law s_1/[s_1 + N F (1 - s_1)] holds for an inhomogeneous jet
with s_1 replaced by its photon-weighted average over the focal volume and the shots and N F by the jet's gain G.

**The closure.**  The intensity needs only the first two cumulants of the dipoles; photon statistics need more.  The
second-order closure treats the intrinsic fluctuations of each driver branch as Gaussian, so that
<a^dag2 a^2> = |beta|^4 + 4|beta|^2 n + 2 Re(beta^*2 M) + 2 n^2 + |M|^2 per branch; the exact fourth moment differs by
4 Re(beta^* kappa_21) + kappa_22, the third-order cumulant kappa_21 = <da^dag da da> times the coherent amplitude and
the fourth-order cumulant.  :func:`closure_scan` measures both against the exact propagation of N identical two-level
emitters driven in phase (``qhhg.bsv_continuum.ContinuumBSV``, the Dicke subspace) under BSV, branch by branch, and the
global closure that treats the driver's fluctuations at second order too: its third-order cumulants vanish by the
driver's parity symmetry (a branch and its mirror flip the sign of every odd moment), so they cannot diagnose it.
"""
from __future__ import annotations

from typing import Callable, Optional, Sequence, Union

import numpy as np

__all__ = ["emitters_per_coherence_cell", "absorption_limited_gain", "jet_shells", "jet_decomposition", "jet_scan",
           "qed_emitter_grid", "closure_scan", "branch_moments"]

_HC_EV_NM = 1239.84193


def emitters_per_coherence_cell(harmonic: float, *, pressure_bar: float, length_m: float, wavelength_nm: float = 800.0,
                                acceptance_sr: Optional[float] = None) -> float:
    """N_c = rho L lambda_q^2 / Omega, Omega = 8 pi / 3 for the full sphere (the default), else the detector's
    dipole-weighted acceptance (module docstring); rho from the pressure at 273 K, as in the propagation level."""
    from ..propagation.phasematching import RHO_ATM
    lam_q = float(wavelength_nm) * 1e-9 / float(harmonic)
    omega = 8 * np.pi / 3 if acceptance_sr is None else min(float(acceptance_sr), 8 * np.pi / 3)
    return float(float(pressure_bar) * RHO_ATM * float(length_m) * lam_q**2 / omega)


def absorption_limited_gain(harmonic: float, eta: float = 0.0, *, gas: str = "Ar", pressure_bar: float = 0.01,
                            wavelength_nm: float = 800.0, acceptance_sr: Optional[float] = None) -> float:
    """The gain G = N_c F / tau of a jet much longer than the absorption length at a uniform ionization eta:
    G_inf = rho lambda_q^2 / [Omega L_abs (Delta k^2 + 1/(4 L_abs^2))], with Omega = 8 pi / 3 (the dipole pattern over
    the full sphere) unless ``acceptance_sr`` is smaller.

    Delta k and L_abs are those of :func:`ultrafastq.propagation.macroscopic_bsv.phase_matching_amplitude`. The
    mismatch is the neutral-gas term q k_1 Delta n (1 - eta), where Delta n = GAS_DELTA_N_800[gas] * pressure_bar is
    the driver's refractive index above the harmonic's (taken as 1), minus the plasma term (q - 1/q) r_e lambda rho
    eta. It has no geometric (Gouy) or dipole phase.

    At the default eta = 0 the gain therefore includes the neutral mismatch q k_1 Delta n, so it stays below the
    phase-matched value: for H19 of 800 nm in argon it is 1.26e5 against 2.79e5. It reaches
    4 lambda_q^2 / (Omega sigma_q) = 3 lambda_q^2 / (2 pi sigma_q) over the full sphere only at the ionization where
    the plasma cancels the neutral dispersion (Delta k = 0, about 3.8 % in argon, close to
    :func:`ultrafastq.propagation.phasematching.critical_ionization`).

    Both dispersion terms and 1/L_abs scale with the pressure, so G_inf does not depend on it at any eta. Only the
    last absorption lengths radiate, and the coherent emitters per cell are those of a column of cross-section
    lambda_q^2 and length of the order of L_abs."""
    from ..propagation.macroscopic_bsv import phase_matching_amplitude
    from ..propagation.phasematching import RHO_ATM
    pm = phase_matching_amplitude([float(harmonic)], np.array([float(eta)]), gas=gas, pressure_bar=pressure_bar, length_m=1.0,
                                  wavelength_nm=wavelength_nm)
    dk, l_abs = float(pm["delta_k"][0, 0]), float(np.asarray(pm["l_abs"]).ravel()[0])
    if not np.isfinite(l_abs):
        raise ValueError(f"H{harmonic:g} of {wavelength_nm:g} nm is not absorbed in {gas} at {pressure_bar:g} bar (a harmonic below "
                         "the ionization threshold of the gas has no photoabsorption, propagation.xuv_cross_section): a jet has "
                         "no absorption-limited gain for it")
    lam_q = float(wavelength_nm) * 1e-9 / float(harmonic)
    omega = 8 * np.pi / 3 if acceptance_sr is None else min(float(acceptance_sr), 8 * np.pi / 3)
    return float(float(pressure_bar) * RHO_ATM * lam_q**2 / (omega * l_abs * (dk**2 + 0.25 / l_abs**2)))


def _shots(mean_wcm2: float, n_modes: float, n_shots: int, tail: float):
    """Shot intensities, signs and weights: the Gamma law of M-mode BSV with both signs of the field (equal weights), or
    one shot of a coherent driver (``n_modes`` = 0)."""
    if float(n_modes) <= 0:
        return np.array([float(mean_wcm2)]), np.array([1.0]), np.array([1.0])
    from ..propagation.quantum_phase_matching import _shot_quadrature
    I, w = _shot_quadrature(float(mean_wcm2), float(n_modes), int(n_shots), float(tail))
    return np.concatenate([I, I]), np.concatenate([np.ones_like(I), -np.ones_like(I)]), np.concatenate([w, w]) / 2


def jet_shells(grid: dict, mean_wcm2: float, harmonic: float, *, n_modes: float = 1.0,
               share: Union[None, float, Callable] = None, gas: str = "Ar", pressure_bar: float = 0.01, length_m: float = 1e-3,
               wavelength_nm: float = 800.0, plasma: str = "peak", phase_matching: str = "full", focal: bool = True,
               focal_nodes: int = 48, u_min: float = 1e-3, n_shots: int = 200, tail: float = 1e-7,
               acceptance_sr: Optional[float] = None) -> dict:
    """The samples of a real jet (module docstring): for every shot (rows) and focal shell (columns) the dipole ``m``, the
    build-up ``b`` and the intrinsic variance ``v``, with the shot weights ``w``, the shell weights ``a``, the
    transmission ``tau`` and ``N_c``.  Shots above the grid's top are clipped to it (reported as
    ``probability_clipped``).  ``phase_matching``: ``"full"`` (at the local ionization), ``"no_plasma"`` or ``"none"``
    (b = 1, tau = 1).  ``focal`` False puts the whole target at the shot's intensity."""
    from ..propagation.macroscopic_bsv import _interp_log, phase_matching_amplitude
    from ..propagation.quantum_phase_matching import focal_nodes as _focal_nodes
    h = np.asarray(grid["harmonics"], float)
    if np.size(grid["intensities"]) < 2:
        raise ValueError("the single-atom grid needs at least two intensities (its spectra are interpolated in log I)")
    col = int(np.argmin(np.abs(h - float(harmonic))))
    I, sign, w = _shots(mean_wcm2, n_modes, n_shots, tail)
    top = float(grid["intensities"][-1])
    clipped = float(np.sum(w[I > top]))
    I = np.minimum(I, top)
    u, a = _focal_nodes(int(focal_nodes), float(u_min)) if focal else (np.array([1.0]), np.array([1.0]))
    loc = (I[:, None] * u[None, :]).ravel()
    spec, _, _ = _interp_log(grid, loc)
    S = spec[:, col].reshape(I.size, u.size)
    m = sign[:, None] * np.sqrt(np.maximum(S, 0.0))
    if "intrinsic" in grid:
        vgrid = {"intensities": grid["intensities"], "spectra": grid["intrinsic"]}
        v = _interp_log(vgrid, loc)[0][:, col].reshape(I.size, u.size)
        src = "the grid's intrinsic table"
    elif share is None:
        v, src = np.zeros_like(S), "none"
    else:
        s1 = share(loc).reshape(I.size, u.size) if callable(share) else np.full(S.shape, float(share))
        v, src = S * s1 / (1.0 - s1), "single-emitter share"
    eta_key = "eta_peak" if plasma == "peak" else "eta_end"
    Ig = np.asarray(grid["intensities"], float)
    eta = np.interp(np.log(np.clip(loc, Ig[0], Ig[-1])), np.log(Ig), np.asarray(grid[eta_key], float))
    if phase_matching == "none":
        b, tau = np.ones_like(S, dtype=complex), 1.0
    else:
        e = np.zeros_like(eta) if phase_matching == "no_plasma" else eta
        pm = phase_matching_amplitude([float(harmonic)], e, gas=gas, pressure_bar=pressure_bar, length_m=length_m,
                                      wavelength_nm=wavelength_nm)
        b, tau = pm["b"][:, 0].reshape(I.size, u.size), float(pm["tau"][0])
    nc = emitters_per_coherence_cell(float(harmonic), pressure_bar=pressure_bar, length_m=length_m, wavelength_nm=wavelength_nm,
                                     acceptance_sr=acceptance_sr)
    return {"harmonic": float(harmonic), "grid_harmonic": float(h[col]), "I": I, "sign": sign, "w": w, "u": u, "a": a, "m": m,
            "b": b, "v": v, "tau": tau,
            "N_c": nc, "eta": eta.reshape(I.size, u.size), "probability_clipped": clipped, "intrinsic_source": src,
            "settings": {"mean_wcm2": float(mean_wcm2), "n_modes": float(n_modes), "gas": gas, "pressure_bar": float(pressure_bar),
                         "length_m": float(length_m), "wavelength_nm": float(wavelength_nm), "plasma": plasma,
                         "phase_matching": phase_matching, "focal": bool(focal), "focal_nodes": int(focal_nodes),
                         "u_min": float(u_min), "n_shots": int(n_shots), "acceptance_sr": acceptance_sr}}


def jet_decomposition(jet: dict) -> dict:
    """The coherent, shared and intrinsic parts per emitter of a jet of :func:`jet_shells`, its share, and the
    generalized law (module docstring) with its ingredients: ``s_bar``, ``F_eff``, ``gain`` G = N_c F_eff / tau and
    ``law`` s_bar / [s_bar + (1 - s_bar) G], equal to ``share`` up to rounding."""
    w, a, nc, tau = jet["w"], jet["a"], float(jet["N_c"]), float(jet["tau"])
    c = jet["b"] * jet["m"]
    mean_c = w @ c                                                    # per shell: the driver-averaged field
    coherent = nc * float(a @ np.abs(mean_c) ** 2)
    B = float(a @ (w @ np.abs(c) ** 2))
    shared = nc * B - coherent
    A = float(a @ (w @ jet["m"] ** 2))
    V = float(a @ (w @ jet["v"]))
    intrinsic = tau * V
    total = coherent + shared + intrinsic
    s_bar = V / (V + A) if V + A > 0 else 0.0
    F_eff = B / A if A > 0 else float("nan")
    gain = nc * F_eff / tau
    law = s_bar / (s_bar + (1 - s_bar) * gain) if s_bar > 0 else 0.0
    return {"coherent": coherent, "shared": shared, "intrinsic": intrinsic, "total": total,
            "share": intrinsic / total if total > 0 else float("nan"), "s_bar": s_bar, "F_eff": F_eff, "tau": tau, "N_c": nc,
            "gain": gain, "law": law, "bare_yield": A, "phase_matched_yield": B,
            "probability_clipped": jet["probability_clipped"]}


def jet_scan(grid: dict, mean_wcm2: float, harmonic: float, *, pressures_bar: Sequence[float] = (0.001, 0.01, 0.1, 1.0),
             lengths_m: Sequence[float] = (1e-4, 1e-3, 1e-2), **kw) -> dict:
    """The jet's gain and share over pressure (rows) and length (columns), with and without focal averaging."""
    rows: dict = {"pressures_bar": [float(p) for p in pressures_bar], "lengths_m": [float(x) for x in lengths_m]}
    for key, foc in (("focal", True), ("no_focal", False)):
        G, S, F, Nc = [], [], [], []
        for p in pressures_bar:
            g_, s_, f_, n_ = [], [], [], []
            for L in lengths_m:
                d = jet_decomposition(jet_shells(grid, mean_wcm2, harmonic, pressure_bar=float(p), length_m=float(L), focal=foc, **kw))
                g_.append(d["gain"])
                s_.append(d["share"])
                f_.append(d["F_eff"])
                n_.append(d["N_c"])
            G.append(g_)
            S.append(s_)
            F.append(f_)
            Nc.append(n_)
        rows[key] = {"gain": G, "share": S, "F_eff": F, "N_c": Nc}
    return rows


def qed_emitter_grid(intensities_wcm2: Sequence[float], *, orders: tuple = (13, 15), omega: float = 0.057, cycles: float = 2.0,
                     box: float = 90.0, spacing: float = 0.15, coupling: float = 0.05, absorber_width: float = 15.0,
                     fock_cutoff: int = 2, dt: float = 0.04, potential: str = "neon") -> dict:
    """A single-atom grid from the few-mode QED engine: at every intensity one 1D atom (``qedhhg.ModelAtom``) with two
    quantized harmonic modes (``qedhhg.HarmonicModeQED``, fourth-order propagation), the photon state traced over the
    electron; ``spectra`` the coherent part |<a_q>|^2 of each mode, ``intrinsic`` the fluctuation <a^dag a> - |<a>|^2
    (both in photons at the coupling, whose square they scale with), ``share`` their ratio to the photon number, and the
    ionization (the norm absorbed at the box edge) as ``eta_peak`` and ``eta_end``.  The format of
    ``propagation.macroscopic_bsv.single_atom_grid``, so that :func:`jet_shells` takes it."""
    from ..qedhhg import ElectronGrid, HarmonicModeQED, ModelAtom
    from ..qedhhg.harmonic_modes import fluctuation_share_from_rdm
    I = np.asarray(intensities_wcm2, float)
    coh, fl, sh, eta = [], [], [], []
    ip = None
    for i in I:
        atom = ModelAtom(ElectronGrid(float(box), float(spacing)), potential=potential, coupling=float(coupling),
                         absorber_width=float(absorber_width))
        q = HarmonicModeQED(atom, omega=float(omega), orders=tuple(orders), intensity_w_cm2=float(i), fock_cutoff=int(fock_cutoff),
                            dt=float(dt), cycles=float(cycles))
        out = q.propagate(order=4)
        f = fluctuation_share_from_rdm(out["photon_rdm"])
        coh.append([f["mode1"]["coherent"], f["mode2"]["coherent"]])
        fl.append([f["mode1"]["fluctuation"], f["mode2"]["fluctuation"]])
        sh.append([f["mode1"]["share"], f["mode2"]["share"]])
        eta.append(1.0 - float(out["norm"]))
        if ip is None:
            ip = float(atom.ground_state()["ionization_potential"])
    e = np.clip(np.array(eta), 0.0, 1.0)
    return {"intensities": I, "harmonics": np.asarray(orders, float), "spectra": np.array(coh), "intrinsic": np.array(fl),
            "share": np.array(sh), "eta_peak": e, "eta_end": e, "Ip": ip, "omega": float(omega), "n_cycles": float(cycles),
            "rate_model": None, "medium": f"qedhhg.HarmonicModeQED ({potential} model atom)",
            "settings": {"box": box, "spacing": spacing, "coupling": coupling, "absorber_width": absorber_width,
                         "fock_cutoff": fock_cutoff, "dt": dt, "cycles": cycles}}


def branch_moments(psi: np.ndarray, a_op: np.ndarray) -> dict:
    """The moments of one mode in a pure state: <a>, <a^dag a>, <a a>, <a a a>, <a^dag a a>, <a^dag2 a^2>, and the
    connected cumulants n = <da^dag da>, M = <da da>, kappa_21 = <da^dag da da>, kappa_3 = <da^3> and
    kappa_22 = <da^dag2 da^2> - 2 n^2 - |M|^2."""
    av = a_op @ psi
    aav = a_op @ av
    aaav = a_op @ aav
    b = complex(np.vdot(psi, av))
    n_full = float(np.real(np.vdot(av, av)))
    aa = complex(np.vdot(psi, aav))
    aaa = complex(np.vdot(psi, aaav))
    daa = complex(np.vdot(av, aav))
    dd_aa = float(np.real(np.vdot(aav, aav)))
    n = n_full - abs(b) ** 2
    M = aa - b**2
    k21 = daa - np.conj(b) * aa - 2 * b * n_full + 2 * abs(b) ** 2 * b
    k3 = aaa - 3 * aa * b + 2 * b**3
    # <da^dag2 da^2> from the full moments: expand a = b + da
    c22 = dd_aa - 4 * abs(b) ** 2 * n - 2 * np.real(np.conj(b) ** 2 * M) - 4 * np.real(np.conj(b) * k21) - abs(b) ** 4
    return {"beta": b, "n_full": n_full, "aa": aa, "aaa": aaa, "daa": daa, "dd_aa": dd_aa, "n": n, "M": M, "kappa_21": k21,
            "kappa_3": k3, "kappa_22": float(c22 - 2 * n**2 - abs(M) ** 2)}


def closure_scan(n_emitters: Sequence[int] = (1, 2, 3, 4), *, orders: tuple = (3.0, 5.0), gap: float = 8.0, rabi: float = 2.0,
                 coupling: float = 5e-3, cutoff: int = 2, cycles: float = 2.0, steps: int = 300, n_branches: int = 64,
                 envelope: str = "flat") -> dict:
    """The second-order closure of collective emission against the exact propagation of N two-level emitters driven
    in phase under single-mode BSV (module docstring), for every N and harmonic:

    * ``g2_exact`` and ``g2_closure`` (intrinsic fluctuations Gaussian in each branch) with the relative error
      ``closure_error`` = (exact - closure) / exact, split into the third-order term ``third_order`` =
      E[4 Re(beta^* kappa_21)] / E[<a^dag2 a^2>] and the fourth-order rest ``fourth_order``;
    * ``share``: the intrinsic share of the photons, and ``deficit``: E|kappa_21| / E[n]^(3/2) per branch;
    * the global closure (the driver's fluctuations at second order too): ``g2_global_closure`` from the overall
      mean, variance and pair moment, and ``global_third_cumulants`` (the largest of |kappa_3| and |kappa_21| of the
      branch-averaged field over n^(3/2)), which vanish by the driver's parity."""
    from ..qhhg.bsv_continuum import ContinuumBSV
    out: dict = {"n_emitters": [int(n) for n in n_emitters], "orders": [float(o) for o in orders], "per_n": []}
    for N in n_emitters:
        model = ContinuumBSV(gap=gap, rabi=rabi, orders=tuple(orders), coupling=coupling, cutoff=cutoff, cycles=cycles, steps=steps,
                             n_branches=n_branches, envelope=envelope, n_emitters=int(N))
        ops = model._operators()
        x, wt = model.branch_nodes()
        mom = [[None] * len(x) for _ in orders]
        for k, p in enumerate(x):
            psi = model.propagate_branch(float(p))
            for j in range(len(orders)):
                mom[j][k] = branch_moments(psi, ops["a"][j])
        row: dict = {"n_emitters": int(N)}
        for j, q in enumerate(orders):
            ms = mom[j]
            E = lambda key: np.sum(wt * np.array([mm[key] for mm in ms]))          # noqa: E731
            n_full, dd_aa = float(np.real(E("n_full"))), float(np.real(E("dd_aa")))
            G = np.array([abs(mm["beta"]) ** 4 + 4 * abs(mm["beta"]) ** 2 * mm["n"] + 2 * np.real(np.conj(mm["beta"]) ** 2 * mm["M"])
                          + 2 * mm["n"] ** 2 + abs(mm["M"]) ** 2 for mm in ms])
            t3 = np.array([4 * np.real(np.conj(mm["beta"]) * mm["kappa_21"]) for mm in ms])
            g_ex = dd_aa / n_full**2
            g_cl = float(np.sum(wt * G)) / n_full**2
            third = float(np.sum(wt * t3)) / dd_aa
            err = (g_ex - g_cl) / g_ex
            n_int = float(np.real(E("n")))
            deficit = float(np.sum(wt * np.abs([mm["kappa_21"] for mm in ms]))) / max(n_int, 1e-300) ** 1.5
            # the global closure: one Gaussian over branches and fluctuations
            bg, aag, aaag, daag = E("beta"), E("aa"), E("aaa"), E("daa")
            ng = n_full - abs(bg) ** 2
            Mg = aag - bg**2
            k21g = daag - np.conj(bg) * aag - 2 * bg * n_full + 2 * abs(bg) ** 2 * bg
            k3g = aaag - 3 * aag * bg + 2 * bg**3
            g_glob = (abs(bg) ** 4 + 4 * abs(bg) ** 2 * ng + 2 * np.real(np.conj(bg) ** 2 * Mg) + 2 * ng**2 + abs(Mg) ** 2) / n_full**2
            row[f"H{int(q)}"] = {"g2_exact": g_ex, "g2_closure": g_cl, "closure_error": err, "third_order": third,
                                 "fourth_order": err - third, "share": n_int / n_full, "deficit": deficit,
                                 "g2_global_closure": float(g_glob),
                                 "global_third_cumulants": float(max(abs(k3g), abs(k21g)) / max(ng, 1e-300) ** 1.5),
                                 "global_mean_over_rms": float(abs(bg) / np.sqrt(max(ng, 1e-300)))}
        out["per_n"].append(row)
    out["settings"] = {"gap": gap, "rabi": rabi, "coupling": coupling, "cutoff": cutoff, "cycles": cycles, "steps": steps,
                       "n_branches": n_branches, "envelope": envelope}
    return out
