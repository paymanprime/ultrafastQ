# SPDX-License-Identifier: MIT
"""Continuum and autoionizing states in the transient-absorption kernel of helium.

The kernel of :mod:`~ultrafastq.atto_interferometry.transient_absorption` holds the bound singlets of helium. This
module adds what the XUV and the IR reach beyond them:

* **the continuum near threshold** -- pseudo-states 1s eps l' on an energy grid above 24.587 eV, with the energy-normalized
  single-active-electron continuum of :mod:`ultrafastq.tdse3d.continuum` (the Tong-Lin potential of the bound states):
  dipoles from the ground state (XUV) and from every bound state (IR, both ways, to all orders); continuum-continuum
  couplings are left out, and each pseudo-state carries a damping of the order of its spacing so that the discrete set
  absorbs like a continuum;
* **the direct-ionization background** at the XUV energies, sum_j |<g|z|E_j>|^2 / (omega - E_j + i0) over the same
  continuum: closed form, not dressed (one IR photon does not reach a bound state from it);
* **autoionizing states** at complex energies E_r - i Gamma/2 whose dipole from the ground state carries the Fano phase:
  z_r^2 = |z_r|^2 e^{i phi} with q = -cot(phi/2) (Ott et al., Science 340, 716 (2013)) and |z_r|^2 = sigma_bg (q^2 + 1)
  Gamma / (8 pi alpha omega), so that without the IR the absorption is sigma_bg (q + eps)^2 / (1 + eps^2) on the background
  sigma_bg of the model's own continuum; dark states and IR couplings among them are inputs (with their provenance).

The resonance parameters of the two lowest 1P doubly excited states (:data:`DOMKE_1996`) are those of Domke et al.,
Phys. Rev. A 53, 1424 (1996), as tabulated in Table 1 of arXiv:1709.07639 (read 2026-10-12): sp2+ (2s2p) at 60.15 eV,
q = -2.77, Gamma = 36 meV; sp3+ at 63.66 eV, q = -2.58, Gamma = 8 meV.  Their spacing sets the 1.2 fs beat of the
two-electron wave packet (Ott et al., Nature 516, 374 (2014)).

Checks (``tests/test_fano.py``): with the continuum and the resonances switched off :func:`dressed_kernel_fano` is the
2.19.0 kernel; without the IR the absorption of a resonance is the Fano profile with its q; the single-active-electron
oscillator strengths of bound states and continuum sum to one (Thomas-Reiche-Kuhn); a delayed IR coupling the two
resonances through a dark state makes the absorption beat at h / (E_sp3+ - E_sp2+) = 1.18 fs.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

from .transient_absorption import AU_INTENSITY, C_AU, HELIUM_IP_EV, HeliumModel, _gauss_env

__all__ = ["DOMKE_1996", "FanoResonance", "FanoHelium", "fano_phase", "fano_profile", "dressed_kernel_fano",
           "absorption_cross_section", "helium_oscillator_strength_sum"]

AU_EV = 27.211386245988
FINE_STRUCTURE = 1.0 / C_AU

#: Fano parameters of the two lowest 1P doubly excited states of helium: Domke et al., PRA 53, 1424 (1996), via
#: Table 1 of arXiv:1709.07639 (read 2026-10-12).
DOMKE_1996 = {
    "sp2+": {"energy_ev": 60.15, "gamma_mev": 36.0, "q": -2.77},
    "sp3+": {"energy_ev": 63.66, "gamma_mev": 8.0, "q": -2.58},
}
DOMKE_1996_SOURCE = ("Domke, Schulz, Remmers, Kaindl and Wintgen, Phys. Rev. A 53, 1424 (1996); values from Table 1 of "
                     "arXiv:1709.07639, read 2026-10-12")


def fano_phase(q: float) -> float:
    """The dipole phase phi of a Fano line, q = -cot(phi/2): cos phi = (q^2 - 1)/(q^2 + 1), sin phi = -2q/(q^2 + 1)."""
    q = float(q)
    return float(np.arctan2(-2.0 * q, q * q - 1.0))


def fano_profile(eps, q: float):
    """(q + eps)^2 / (1 + eps^2)."""
    eps = np.asarray(eps, float)
    return (float(q) + eps) ** 2 / (1.0 + eps**2)


@dataclass(frozen=True)
class FanoResonance:
    """An autoionizing (``q`` given) or dark (``q`` None: no dipole from the ground state) state at energy ``energy``
    (a.u.) with width ``gamma`` (FWHM, a.u.)."""
    label: str
    energy: float
    gamma: float
    q: Optional[float] = None
    source: str = ""


@dataclass
class FanoHelium:
    """The bound helium kernel with continuum pseudo-states near threshold, the direct-ionization background
    and resonances (see the module docstring)."""
    base: HeliumModel
    cont_energies: np.ndarray = field(default_factory=lambda: np.zeros(0))
    cont_l: np.ndarray = field(default_factory=lambda: np.zeros(0, int))
    cont_zg: np.ndarray = field(default_factory=lambda: np.zeros(0))
    cont_zb: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))      # (bound excited, continuum)
    cont_gamma: float = 0.0
    bg_energies: np.ndarray = field(default_factory=lambda: np.zeros(0))
    bg_weights: np.ndarray = field(default_factory=lambda: np.zeros(0))          # |<g|z|E_j>|^2 dE
    resonances: tuple = ()
    res_zg: np.ndarray = field(default_factory=lambda: np.zeros(0, complex))
    res_coupling: np.ndarray = field(default_factory=lambda: np.zeros((0, 0)))   # IR dipoles among the resonances
    ground_scale: float = 1.0
    include_background: bool = False
    provenance: dict = field(default_factory=dict)

    @classmethod
    def build(cls, base: HeliumModel, *, continuum: bool = True, threshold_window_ev: tuple = (24.84, 29.64), dE_ev: float = 0.1,
              cont_gamma_ev: Optional[float] = None, background: bool = True, background_ev: tuple = (35.0, 160.0),
              background_dE_ev: float = 0.05, resonances: Sequence[FanoResonance] = (),
              res_coupling: Optional[np.ndarray] = None) -> "FanoHelium":
        """Build the model: continuum pseudo-states in ``threshold_window_ev`` (spacing ``dE_ev``, damping
        ``cont_gamma_ev``, default three spacings), the background over ``background_ev`` and the ``resonances`` with
        their IR couplings ``res_coupling``.  The windows start above threshold (the matching radius of a Coulomb wave
        grows as 2 / k^3 at low energy; below 24.84 eV the Rydberg states of the base model take over), and the
        background starts at 35 eV: its absorption at the XUV energies is local, its dispersion from the omitted
        near-threshold continuum a smooth offset.  The ground-state dipoles of the continuum are scaled by the factor that
        the base model applies to its bound ones (two-electron helium against the single-active-electron model)."""
        from ..tdse3d.continuum import _bound, _cos_coupling, continuum_grid, radial_dipole, scattering_state
        from ..tdse3d.potentials import TongLin
        pot = TongLin("He")
        # the scale of the ground-state dipoles of the base model (Drake's f(1s2-1s2p) over the model's)
        k2p = base.labels.index("1s2p")
        base_unscaled = HeliumModel.build(n_max=int(base.n.max()), l_max=int(base.l.max()), linewidth_ev=base.gamma * AU_EV,
                                          f_2p=None)
        scale = float(base.z[0, k2p] / base_unscaled.z[0, k2p])
        prov = {"continuum": "single-active-electron Tong-Lin He, tdse3d.continuum (energy-normalized, length form)",
                "ground_scale": f"{scale:.6f}: the base model's ratio of Drake's 1s2-1s2p dipole to the model's"}
        out = cls(base=base, ground_scale=scale, provenance=prov)
        Ip = HELIUM_IP_EV / AU_EV
        if continuum:
            E = np.arange(threshold_window_ev[0], threshold_window_ev[1] + 1e-9, dE_ev) / AU_EV - Ip   # photoelectron energies
            E = E[E > 1e-4]
            lmax_b = int(base.l.max())
            ls = list(range(0, lmax_b + 2))
            gr = continuum_grid(pot, E, lmax=max(ls))
            bound_c = {}
            for lab, n, l in zip(base.labels[1:], base.n[1:], base.l[1:]):
                bound_c[(int(n), int(l))] = _bound(pot, gr, int(n), int(l))[1]
            g_c = _bound(pot, gr, 1, 0)[1]
            ens, lls, zg, zb = [], [], [], []
            sq = np.sqrt(dE_ev / AU_EV)
            for lp in ls:
                for e in E:
                    st = scattering_state(pot, float(e), lp, grid=gr)
                    ens.append(float(e) + Ip)
                    lls.append(lp)
                    zg.append(scale * _cos_coupling(0, lp, 0) * radial_dipole(g_c, st) * sq if lp == 1 else 0.0)
                    col = []
                    for n, l in zip(base.n[1:], base.l[1:]):
                        a = _cos_coupling(int(l), lp, 0)
                        col.append(a * radial_dipole(bound_c[(int(n), int(l))], st) * sq if a else 0.0)
                    zb.append(col)
            out.cont_energies = np.array(ens)
            out.cont_l = np.array(lls)
            out.cont_zg = np.array(zg)
            out.cont_zb = np.array(zb).T
            out.cont_gamma = float(3.0 * dE_ev if cont_gamma_ev is None else cont_gamma_ev) / AU_EV   # ripple ~ 2 e^{-3 pi}
        if background or resonances:
            Eb = np.arange(background_ev[0], background_ev[1] + 1e-9, background_dE_ev) / AU_EV - Ip
            Eb = Eb[Eb > 1e-4]
            grb = continuum_grid(pot, Eb, lmax=1)
            g_b = _bound(pot, grb, 1, 0)[1]
            R = np.array([radial_dipole(g_b, scattering_state(pot, float(e), 1, grid=grb)) for e in Eb])
            out.bg_energies = Eb + Ip
            out.bg_weights = (scale * _cos_coupling(0, 1, 0) * R) ** 2 * (background_dE_ev / AU_EV)
            out.include_background = bool(background)
            prov["background"] = f"{background_ev[0]}-{background_ev[1]} eV in steps of {background_dE_ev} eV"
        if resonances:
            zr = []
            for r in resonances:
                if r.q is None:
                    zr.append(0.0 + 0.0j)
                    continue
                sbg = out.background_sigma(np.array([r.energy]))[0]
                mag2 = sbg * (r.q**2 + 1.0) * r.gamma / (8.0 * np.pi * FINE_STRUCTURE * r.energy)
                zr.append(np.sqrt(mag2) * np.exp(0.5j * fano_phase(r.q)))
            out.resonances = tuple(resonances)
            out.res_zg = np.array(zr, complex)
            out.res_coupling = np.zeros((len(resonances), len(resonances))) if res_coupling is None else np.asarray(res_coupling, float)
            prov["resonances"] = {r.label: r.source for r in resonances}
        return out

    def background_chi(self, omega: np.ndarray, eta: Optional[float] = None) -> np.ndarray:
        """chi_bg(omega) = sum_j w_j / (omega - E_j + i eta/2) with eta four background spacings by default (the
        ripple of the discrete sum is then 2 e^{-4 pi} = 7e-6 of the smooth part)."""
        w = np.asarray(omega, float)
        if self.bg_energies.size == 0:
            return np.zeros(w.size, complex)
        e = 4.0 * float(np.mean(np.diff(self.bg_energies))) if eta is None else float(eta)
        return (self.bg_weights[None, :] / (w[:, None] - self.bg_energies[None, :] + 0.5j * e)).sum(axis=1)

    def background_sigma(self, omega: np.ndarray) -> np.ndarray:
        """The direct photoionization cross-section of the background (a.u.), -(4 pi omega / c) Im chi_bg."""
        w = np.asarray(omega, float)
        return -(4 * np.pi * w / C_AU) * np.imag(self.background_chi(w))


def dressed_kernel_fano(model: FanoHelium, teeth: Sequence[float], delays: Sequence[float], omega_grid: Sequence[float], *,
                        omega_ir: float, ir_intensity: float = 2e12, ir_fwhm: float = 30.0 / 0.02418884326585747,
                        ir_phase: float = 0.0, xuv_fwhm: float = 10.0 / 0.02418884326585747, dt: float = 0.5,
                        chunk: int = 400) -> dict:
    """:func:`~ultrafastq.atto_interferometry.transient_absorption.dressed_kernel` for :class:`FanoHelium`: the
    excited amplitudes of the bound states, the continuum pseudo-states and the resonances, each with its own width,
    complex ground-state dipoles for the resonances, the IR couplings bound-bound, bound-continuum and among the
    resonances to all orders, plus the undressed background chi_bg(omega) E_in(omega).  Same conventions and returns."""
    base = model.base
    Om = np.asarray(teeth, float)
    tau = np.asarray(delays, float)
    w = np.asarray(omega_grid, float)
    nk, nd = Om.size, tau.size
    nb, nc, nr = base.energies.size - 1, model.cont_energies.size, len(model.resonances)
    E = np.concatenate([base.energies[1:], model.cont_energies, np.array([r.energy for r in model.resonances], float)])
    G = np.concatenate([np.full(nb, base.gamma), np.full(nc, model.cont_gamma), np.array([r.gamma for r in model.resonances], float)])
    zg = np.concatenate([base.z[0, 1:].astype(complex), model.cont_zg.astype(complex), model.res_zg]) if (nc or nr) else base.z[0, 1:]
    ne = E.size
    zx = np.zeros((ne, ne))
    zx[:nb, :nb] = base.z[1:, 1:]
    if nc:
        zx[:nb, nb:nb + nc] = model.cont_zb
        zx[nb:nb + nc, :nb] = model.cont_zb.T
    if nr:
        zx[nb + nc:, nb + nc:] = model.res_coupling
    lam, V = np.linalg.eigh(zx)
    Eir = np.sqrt(float(ir_intensity) / AU_INTENSITY)
    t0 = -3.0 * float(xuv_fwhm)
    t1 = float(tau.max()) + 2.5 * float(ir_fwhm)
    nt = int(np.ceil((t1 - t0) / float(dt)))
    t = t0 + float(dt) * np.arange(nt + 1)
    Dh = np.exp(-1j * (E[:, None, None] - Om[None, None, :] - 0.5j * G[:, None, None]) * float(dt) / 2)
    b = np.zeros((ne, nd, nk), complex)
    src = lambda s: (-0.5j * float(dt) * 0.5 * _gauss_env(s, xuv_fwhm)) * zg[:, None, None]       # noqa: E731
    dspec = np.zeros((nk, nd, w.size), complex)
    rel = w[None, :] - Om[:, None]
    buf_t, buf_d = [], []

    def flush():
        if not buf_t:
            return
        ts = np.array(buf_t)
        D = np.array(buf_d)
        wts = np.full(ts.size, float(dt))
        for k in range(nk):
            ph = np.exp(1j * np.outer(ts, rel[k])) * wts[:, None]
            dspec[k] += D[:, :, k].T @ ph
        buf_t.clear()
        buf_d.clear()

    def record(s, bb, weight=1.0):
        buf_t.append(s)
        buf_d.append(weight * (zg @ bb.reshape(ne, -1)).reshape(nd, nk))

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
    tail = np.einsum("e,edk,ekw->kdw", zg, b, 1j / (w[None, None, :] - E[:, None, None] + 0.5j * G[:, None, None]) * np.ones((1, nk, 1)))
    dspec += tail * np.exp(1j * rel * t1)[:, None, :]
    sig_t = float(xuv_fwhm) / (2 * np.sqrt(np.log(2.0)))
    E_in = 0.5 * np.sqrt(2 * np.pi) * sig_t * np.exp(-0.5 * (sig_t * rel) ** 2)
    if model.include_background:
        dspec += (model.background_chi(w)[None, :] * E_in)[:, None, :]
    return {"d": dspec, "E_in": E_in, "teeth": Om, "delays": tau, "omega": w, "omega_ir": float(omega_ir),
            "ir_intensity": float(ir_intensity)}


def absorption_cross_section(kernel: dict, tooth: int = 0) -> np.ndarray:
    """sigma(omega, delay) = -(4 pi omega / c) Im[d(omega) / E_in(omega)] for one tooth (a.u.; ``(n_delays, n_omega)``)."""
    d = kernel["d"][tooth]
    Ein = kernel["E_in"][tooth]
    w = kernel["omega"]
    return -(4 * np.pi * w[None, :] / C_AU) * np.imag(d / Ein[None, :])


def helium_oscillator_strength_sum(n_max: int = 25, *, e_max: float = 60.0, dE: float = 0.02) -> dict:
    """The Thomas-Reiche-Kuhn sum of the single-active-electron helium (Tong-Lin): sum_n f(1s-np) over the bound p
    states plus int df/dE over the 1s eps p continuum (photoelectron energies up to ``e_max`` a.u., with the E^-7/2
    tail beyond), which is one for one active electron."""
    from ..tdse3d.continuum import _bound, continuum_grid, radial_dipole, scattering_state
    from ..tdse3d.fedvr import FEDVRGrid, fedvr_bound_states
    from ..tdse3d.potentials import TongLin
    pot = TongLin("He")
    b = [0.0]
    while b[-1] < 2.0 - 1e-12:
        b.append(min(2.0, b[-1] + 0.1))
    h = 0.1
    while b[-1] < 4 * n_max**2 + 60 - 1e-12:
        h = min(h * 1.25, 2.0)
        b.append(min(4 * n_max**2 + 60.0, b[-1] + h))
    g = FEDVRGrid(np.asarray(b), 10)
    E0, v0 = fedvr_bound_states(g, pot, 0, k=1, sigma=-4.0)
    Ep, vp = fedvr_bound_states(g, pot, 1, k=int(n_max) - 1, sigma=-0.6)
    f_bound = (2.0 / 3.0) * (Ep - E0[0]) * (vp @ (g.r * v0[0])) ** 2
    Es = np.arange(dE, e_max + 1e-12, dE)
    gr = continuum_grid(pot, Es, lmax=1, points_per_wavelength=10.0)
    g0 = _bound(pot, gr, 1, 0)[1]
    R = np.array([radial_dipole(g0, scattering_state(pot, float(e), 1, grid=gr)) for e in Es])
    dfdE = (2.0 / 3.0) * (Es - E0[0]) * R**2
    f_cont = float(np.trapezoid(np.concatenate([[dfdE[0]], dfdE]), np.concatenate([[0.0], Es])))
    tail = float(dfdE[-1] * Es[-1] / 2.5)                  # int_E^inf c E'^-7/2 dE' = c E^-5/2 / 2.5 = dfdE(E) E / 2.5
    n_tail = float(f_bound[-1] * n_max**3 / (2.0 * (n_max + 0.5) ** 2)) if f_bound.size else 0.0   # f_n ~ n^-3 beyond n_max
    return {"bound": float(f_bound.sum()), "bound_tail": n_tail, "continuum": f_cont, "continuum_tail": tail,
            "total": float(f_bound.sum() + n_tail + f_cont + tail), "f_2p": float(f_bound[0])}
