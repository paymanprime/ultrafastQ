# SPDX-License-Identifier: MIT
"""Independent-code (IC) comparisons of the detector POVMs and of the open-system QED engine. They replace the three
Strawberry Fields comparisons, which version 0.23.0 cannot run with SciPy 1.14 or later.

1. ``compare_pnr_povm`` -- photon-number-resolving detection.  Library: ``povm.from_pnr`` (the efficiency as a binomial
   pre-channel, then the detector's assignment matrix, ideal resolution here) through ``qhhg.HarmonicState.detect`` on
   every mode of the resonant and multipath combs of :mod:`.walrus`.  The Walrus: the reduced single-mode Gaussian state
   (``thewalrus.quantum.reduced_gaussian``), the pure-loss channel (``thewalrus.symplectic.loss``) and the photon-number
   probabilities by hafnians (``thewalrus.quantum.probabilities``).
2. ``compare_homodyne_povm`` -- balanced homodyne detection.  Library: ``povm.from_homodyne`` (the effective efficiency
   eta xi^2 as loss, the quadrature x_theta = x cos(theta) + p sin(theta)) through ``HarmonicState.detect`` on displaced
   squeezed thermal states (closed-form Gaussian marginals) and on the signal of a twin beam heralded by a click on its
   idler (``HarmonicState.condition_on_click``: a signed mixture of Gaussians).  QuTiP 5: the same states built in Fock
   space (``displace``, ``squeeze``, ``thermal_dm``; the twin beam's Schmidt sum, the idler's loss and the click
   projector 1 - |0><0|, the partial trace), the loss as amplitude damping integrated by ``mesolve``, the rotation
   exp(-i theta n), and the marginal <x|rho|x> from the Hermite functions of the Fock basis.
3. ``compare_open_qed`` -- the open joint electron-field dynamics of ``open_systems.qed_adapter``.  Library: the
   no-jump evolution of ``OpenHarmonicQED.trajectories`` (the closed engine's Yoshida-split step, the absorbing mask as
   the ionization sink, the damping exp(-kappa n dt / 2) of the photon-loss channels), forced by a generator that never
   draws a jump, the absorbed norm of ``HarmonicModeQED.propagate``, and ``photon_master_equation``.  QuTiP 5: the same
   Hamiltonian (spectral kinetic energy, the potential with the dipole self-energy, the classical driver and the
   coupling to the two quantized modes) with the effective non-Hermitian Hamiltonian H - (i/2) sum_k L_k^dag L_k of the
   sink jumps L_x = sqrt(2 W(x)) |sink><x| (W = -ln(mask)/dt, the rate the library's mask applies per step) and of the
   photon losses sqrt(kappa_q) a_q, integrated by ``sesolve``; ``mesolve`` for the photon-only master equation.

The validator of the library record ``independent_codes`` runs every comparison of :data:`CHECKS`
(``benchmarks.independent``); the comparison protocols are in ``benchmarks/data/external/protocols.json``.
"""
from __future__ import annotations

import math
import time

import numpy as np

__all__ = ["CHECKS", "compare_pnr_povm", "compare_homodyne_povm", "compare_open_qed"]


def _qutip():
    try:
        import qutip
    except ImportError:
        return None
    return qutip


# ------------------------------------------------------------------------------------------------ 1. PNR (The Walrus)
def compare_pnr_povm(etas=(1.0, 0.6, 0.3), n_max: int = 40) -> dict:
    """P(k), k <= ``n_max``, of an ideal-resolution PNR detector of efficiency eta on every mode of the resonant (4
    modes) and multipath (4 modes) combs: library POVM against The Walrus's hafnian probabilities of the lossy reduced
    state.  The library's P(n) is truncated once the dropped weight w is <= 1e-10 (``HarmonicState.detect``), which
    bounds |P_lib(k) - P(k)| by w; the deviation is reported beyond w."""
    from ...measure.detectors import PNRDetector
    from ...povm.adapters import from_pnr
    from .walrus import _harmonic_state, _lossy, _to_walrus, _walrus, multipath_comb, resonant_comb
    tw = _walrus()
    if tw is None:
        return {"available": False, "passed": True}
    thewalrus, twq, tws = tw
    t0 = time.perf_counter()
    worst, worst_raw, n_cases = 0.0, 0.0, 0
    for name, st in (("resonant", resonant_comb()), ("multipath", multipath_comb()[0])):
        hs = _harmonic_state(st)
        mu, cov = _to_walrus(st)
        for eta in etas:
            povm = from_pnr(PNRDetector(efficiency=float(eta), resolution_sigma=0.0), int(n_max))
            for i in range(st.n_modes):
                p_lib = np.asarray(hs.detect(povm, i), float)
                w = max(1.0 - float(p_lib.sum()), 0.0)
                mu_i, cov_i = twq.reduced_gaussian(mu, cov, [i])
                mu_l, cov_l = _lossy(mu_i, cov_i, [float(eta)], tws)
                p_tw = np.real(np.asarray(twq.probabilities(mu_l, cov_l, cutoff=int(n_max) + 1, hbar=2), complex))
                raw = float(np.max(np.abs(p_lib - p_tw)))
                worst_raw = max(worst_raw, raw)
                worst = max(worst, raw - w)
                n_cases += 1
    tol = 1e-12
    return {"available": True, "passed": bool(worst < tol), "max": worst, "max_raw": worst_raw, "tolerance": tol,
            "n_cases": n_cases, "seconds": time.perf_counter() - t0,
            "deviation_definition": f"max over {n_cases} (state, eta, mode) cases and k <= {n_max} of |P_lib(k) - P_TW(k)| minus "
                                    "the photon-number weight w the library's truncation drops"}


# ------------------------------------------------------------------------------------------------ 2. homodyne (QuTiP)
def _hermite_functions(n: int, x: np.ndarray) -> np.ndarray:
    """psi_k(x), k < n, of the oscillator with vacuum variance 1/2 (a = (x + i p)/sqrt2), by the stable recurrence."""
    psi = np.zeros((n, x.size))
    psi[0] = np.pi ** -0.25 * np.exp(-x**2 / 2)
    if n > 1:
        psi[1] = math.sqrt(2.0) * x * psi[0]
    for k in range(1, n - 1):
        psi[k + 1] = math.sqrt(2.0 / (k + 1)) * x * psi[k] - math.sqrt(k / (k + 1)) * psi[k - 1]
    return psi


def _qutip_marginal(qt, rho, theta: float, grid: np.ndarray) -> np.ndarray:
    n = rho.shape[0]
    u = (-1j * float(theta) * qt.num(n)).expm()
    r = (u * rho * u.dag()).full()
    psi = _hermite_functions(n, grid)
    return np.real(np.einsum("mx,mn,nx->x", psi, r, psi))


def _qutip_loss(qt, rho, eta: float, op=None):
    """Pure loss of transmission eta as amplitude damping, d rho/dt = D[a] rho integrated to t = -ln(eta)."""
    if eta >= 1.0:
        return rho
    a = qt.destroy(rho.shape[0]) if op is None else op
    zero = qt.qzero(rho.dims[0])
    return qt.mesolve(zero, rho, [0.0, -math.log(eta)], c_ops=[a], options={"atol": 1e-13, "rtol": 1e-11}).states[-1]


def compare_homodyne_povm(grid=None) -> dict:
    """P(x_theta) of the library's homodyne POVM against QuTiP: (a) two displaced squeezed thermal states at efficiency
    1 and 0.7 with mode overlap 0.9, at theta = 0, pi/4, pi/2 and 2; (b) the signal of a twin beam (r = 0.6) heralded by
    a click on its idler (detector efficiency 1 and 0.8), at homodyne efficiency 1 and 0.7, and the herald probability.
    Deviations relative to the peak of the QuTiP marginal."""
    qt = _qutip()
    if qt is None:
        return {"available": False, "passed": True}
    from ...gaussian_multimode import MultimodeGaussianState
    from ...povm.adapters import from_homodyne
    from .walrus import _harmonic_state
    t0 = time.perf_counter()
    x = np.linspace(-7.0, 7.0, 281) if grid is None else np.asarray(grid, float)
    dev = {"gaussian": 0.0, "heralded": 0.0, "herald_probability": 0.0}
    n_fock = 120
    for (x0, p0, r, phi, nth) in ((1.2, -0.7, 0.6, 0.4, 0.3), (0.0, 1.5, 0.9, -0.9, 0.0)):
        rot = np.array([[math.cos(phi), -math.sin(phi)], [math.sin(phi), math.cos(phi)]])
        cov = (nth + 0.5) * rot @ np.diag([math.exp(-2 * r), math.exp(2 * r)]) @ rot.T
        hs = _harmonic_state(MultimodeGaussianState(np.array([x0, p0]), cov))
        alpha = (x0 + 1j * p0) / math.sqrt(2.0)
        s = qt.squeeze(n_fock, r * np.exp(2j * phi))
        d = qt.displace(n_fock, alpha)
        rho = d * s * qt.thermal_dm(n_fock, nth) * s.dag() * d.dag()
        for eta, xi in ((1.0, 1.0), (0.7, 0.9)):
            rl = _qutip_loss(qt, rho, eta * xi**2)
            for theta in (0.0, math.pi / 4, math.pi / 2, 2.0):
                p_lib = np.asarray(hs.detect(from_homodyne(theta, x, efficiency=eta, mode_overlap=xi), 0), float)
                p_q = _qutip_marginal(qt, rl, theta, x)
                dev["gaussian"] = max(dev["gaussian"], float(np.max(np.abs(p_lib - p_q)) / np.max(p_q)))
    r, n2 = 0.6, 40
    c = [math.tanh(r) ** k / math.cosh(r) for k in range(n2)]
    ket = sum(c[k] * qt.tensor(qt.basis(n2, k), qt.basis(n2, k)) for k in range(n2))
    rho2 = ket * ket.dag()
    ch, sh = math.cosh(2 * r), math.sinh(2 * r)
    cov2 = 0.5 * np.array([[ch, 0, sh, 0], [0, ch, 0, -sh], [sh, 0, ch, 0], [0, -sh, 0, ch]])
    hs2 = _harmonic_state(MultimodeGaussianState(np.zeros(4), cov2))
    idler = qt.tensor(qt.qeye(n2), qt.destroy(n2))
    click = qt.tensor(qt.qeye(n2), qt.qeye(n2) - qt.basis(n2, 0) * qt.basis(n2, 0).dag())
    for eta_c in (1.0, 0.8):
        rl = _qutip_loss(qt, rho2, eta_c, op=idler)
        rc = click * rl * click
        pc_q = float(np.real(rc.tr()))
        rs = rc.ptrace(0) / pc_q
        cond, pc_lib = hs2.condition_on_click(1, efficiency=eta_c)
        dev["herald_probability"] = max(dev["herald_probability"], abs(float(pc_lib) - pc_q))
        for eta in (1.0, 0.7):
            p_q = _qutip_marginal(qt, _qutip_loss(qt, rs, eta), 0.0, x)
            p_lib = np.asarray(cond.detect(from_homodyne(0.0, x, efficiency=eta), 0), float)
            dev["heralded"] = max(dev["heralded"], float(np.max(np.abs(p_lib - p_q)) / np.max(p_q)))
    tol = {"gaussian": 1e-7, "heralded": 1e-9, "herald_probability": 1e-10}
    worst = max(dev[k] / tol[k] for k in dev)
    return {"available": True, "passed": bool(worst < 1.0), "deviations": dev, "tolerance": tol, "worst_ratio": worst,
            "seconds": time.perf_counter() - t0,
            "deviation_definition": "max over the grid x in [-7, 7] (281 points) of |P_lib(x_theta) - P_QuTiP(x_theta)| / max P_QuTiP; "
                                    "the herald probability absolute"}


# ------------------------------------------------------------------------------------------------ 3. open QED (QuTiP)
class _NoJump:
    """A generator that never draws a jump: every uniform number is 0, below any norm, so the trajectory follows the
    no-jump evolution to the end (the conditional state given no jump)."""

    def uniform(self, *args, **kwargs):
        return 0.0

    def choice(self, *args, **kwargs):
        raise RuntimeError("no jump is drawn")


def _qed_problem(dt: float, mask_power: float = 1.0):
    from ...qedhhg import ElectronGrid, HarmonicModeQED, ModelAtom

    class _Atom(ModelAtom):                                     # mask^(1/2) per half step keeps the absorption rate
        def mask(self):
            return super().mask() ** float(mask_power)
    atom = _Atom(ElectronGrid(length=32.4, spacing=0.8), absorber_width=8.0, coupling=0.05)
    return HarmonicModeQED(atom, intensity_w_cm2=4e14, cycles=1.0, dt=float(dt), fock_cutoff=1)


def _photon_numbers(rdm: np.ndarray) -> np.ndarray:
    m = rdm.shape[0]
    d = np.real(np.einsum("ijij->ij", rdm))
    return np.array([d.sum(axis=1) @ np.arange(m), d.sum(axis=0) @ np.arange(m)])


def _qutip_qed(qt, qed, kappa):
    """The library's problem in QuTiP: the electron on its grid plus a sink state, two Fock modes; the effective
    non-Hermitian Hamiltonian of the sink and photon-loss jumps, integrated by sesolve.  Returns the final (unnormalized)
    state and the projector on the grid."""
    from ...open_systems.qed_adapter import OpenHarmonicQED
    P = OpenHarmonicQED(qed, kappa=tuple(kappa))._pieces()
    g, m = P["g"], P["m"]
    n = g.n
    f = np.fft.fft(np.eye(n), axis=0)
    kin = np.fft.ifft(np.diag(g.kinetic) @ f, axis=0)           # the propagator's spectral kinetic energy
    kin = 0.5 * (kin + kin.conj().T)
    de = n + 1
    he = np.zeros((de, de), complex)
    he[:n, :n] = kin + np.diag(P["v_static"])
    xe = np.zeros((de, de))
    xe[:n, :n] = np.diag(g.x)
    a = qt.destroy(m)
    one = qt.qeye(m)
    a1, a2 = qt.tensor(a, one), qt.tensor(one, a)
    fr, cpl = P["freqs"], P["c"]
    eye_e, eye_p = qt.qeye(de), qt.tensor(one, one)
    h0 = qt.tensor(qt.Qobj(he), eye_p) + qt.tensor(eye_e, fr[0] * a1.dag() * a1 + fr[1] * a2.dag() * a2)
    hx = qt.tensor(qt.Qobj(xe), eye_p)
    hc = qt.tensor(qt.Qobj(xe), cpl[0] * (a1 + a1.dag()) + cpl[1] * (a2 + a2.dag()))
    dt = float(qed.dt)
    t_end = int(round(qed.duration() / dt)) * dt
    tl = np.linspace(0.0, t_end, 20001)
    fe = np.asarray(qed.envelope(tl), float)
    w = -np.log(P["mask"]) / dt
    decay = []
    for j in range(n):
        if w[j] > 0:
            jump = np.zeros((de, de))
            jump[n, j] = math.sqrt(2 * w[j])
            decay.append(qt.tensor(qt.Qobj(jump), eye_p))
    for k, aq in zip(kappa, (a1, a2)):
        if k > 0:
            decay.append(math.sqrt(k) * qt.tensor(eye_e, aq))
    h0 = h0 - 0.5j * sum(c.dag() * c for c in decay)
    h = [h0, [hx, qt.coefficient(qed.field * fe * np.cos(qed.omega * tl), tlist=tl)], [hc, qt.coefficient(fe, tlist=tl)]]
    psi0 = np.zeros(de, complex)
    psi0[:n] = P["gs"] * math.sqrt(g.spacing)
    ket0 = qt.tensor(qt.Qobj(psi0), qt.basis(m, 0), qt.basis(m, 0))
    res = qt.sesolve(h, ket0, [0.0, t_end], options={"atol": 1e-12, "rtol": 1e-10, "nsteps": 10**7, "max_step": 0.1,
                                                      "normalize_output": False})
    return res.states[-1]


def compare_open_qed(kappa=(0.05, 0.05)) -> dict:
    """The open-system QED engine against QuTiP on a small grid (40 points, 32.4 a.u., absorber 8 a.u.; coupling 0.05,
    4e14 W/cm^2, one cycle at 800 nm, Fock cutoff 1, dt = 0.02): (a) the absorbed norm of the closed engine; (b) the
    photon state conditioned on no jump without photon loss, (c) with photon loss ``kappa``; (d) the photon-only master
    equation of the post-sink evolution on a random two-mode density matrix.  The library's splitting error is estimated
    by the step dt/2 at the same rates (``trotter`` diagnostics)."""
    qt = _qutip()
    if qt is None:
        return {"available": False, "passed": True}
    from ...open_systems.qed_adapter import OpenHarmonicQED, photon_master_equation
    t0 = time.perf_counter()
    qed = _qed_problem(0.02)
    half = _qed_problem(0.01, mask_power=0.5)
    dev, trotter = {}, {}
    # (a) the absorbed norm: the closed engine against the sink population of QuTiP
    cl, cl2 = qed.propagate(), half.propagate()
    psi = _qutip_qed(qt, qed, (0.0, 0.0))
    absorbed_q = 1.0 - float(np.real(psi.norm()) ** 2)
    dev["absorbed_norm"] = abs((1.0 - cl["norm"]) / absorbed_q - 1.0)
    trotter["absorbed_norm"] = abs((1.0 - cl2["norm"]) / (1.0 - cl["norm"]) - 1.0)
    # (b, c) the photon state given no jump, without and with photon loss
    n_q = {}
    for key, kap in (("no_jump", (0.0, 0.0)), ("no_jump_lossy", tuple(kappa))):
        lib = OpenHarmonicQED(qed, kappa=kap).trajectories(1, rng=_NoJump(), keep_records=False).photon_rdm
        lib2 = OpenHarmonicQED(half, kappa=kap).trajectories(1, rng=_NoJump(), keep_records=False).photon_rdm
        ps = psi if key == "no_jump" else _qutip_qed(qt, qed, kap)
        rho = (ps * ps.dag()).ptrace([1, 2])
        rho = (rho / rho.tr()).full().reshape(lib.shape)
        nl, nq, n2 = _photon_numbers(lib), _photon_numbers(rho), _photon_numbers(lib2)
        n_q[key] = nq.tolist()
        dev[f"photon_numbers_{key}"] = float(np.max(np.abs(nl / nq - 1.0)))
        dev[f"photon_rdm_{key}"] = float(np.max(np.abs(lib - rho)))
        trotter[f"photon_numbers_{key}"] = float(np.max(np.abs(n2 / nl - 1.0)))
    # (d) the photon-only master equation of the post-sink evolution
    rng = np.random.default_rng(3)
    mat = rng.normal(size=(9, 9)) + 1j * rng.normal(size=(9, 9))
    rho0 = mat @ mat.conj().T
    rho0 /= np.trace(rho0)
    out = photon_master_equation(rho0.reshape(3, 3, 3, 3), (0.2, 0.35), (0.03, 0.01), 40.0).reshape(9, 9)
    a, one = qt.destroy(3), qt.qeye(3)
    h = 0.2 * qt.tensor(a.dag() * a, one) + 0.35 * qt.tensor(one, a.dag() * a)
    ref = qt.mesolve(h, qt.Qobj(rho0, dims=[[3, 3], [3, 3]]), [0.0, 40.0],
                     c_ops=[math.sqrt(0.03) * qt.tensor(a, one), math.sqrt(0.01) * qt.tensor(one, a)],
                     options={"atol": 1e-13, "rtol": 1e-12}).states[-1].full()
    dev["photon_master_equation"] = float(np.max(np.abs(out - ref)))
    tol = {"absorbed_norm": 1e-3, "photon_numbers_no_jump": 1e-4, "photon_rdm_no_jump": 1e-6,
           "photon_numbers_no_jump_lossy": 2e-3, "photon_rdm_no_jump_lossy": 1e-4, "photon_master_equation": 1e-8}
    worst = max(dev[k] / tol[k] for k in dev)
    return {"available": True, "passed": bool(worst < 1.0), "deviations": dev, "tolerance": tol, "worst_ratio": worst,
            "trotter": trotter, "absorbed_norm": absorbed_q, "photon_numbers_qutip": n_q, "seconds": time.perf_counter() - t0,
            "deviation_definition": "relative deviations of the absorbed norm and of the photon numbers, absolute ones of the "
                                    "photon density-matrix elements; trotter: the library's change from dt to dt/2 at the same rates"}


CHECKS = [
    {"check": "pnr_povm_agrees_with_the_walrus",
     "code": "thewalrus",
     "value": "max",
     "function": "compare_pnr_povm",
     "kind": "reference",
     "parameter_source": "independent code: The Walrus (photon-number probabilities of the lossy reduced Gaussian state by "
                         "hafnians, thewalrus.quantum.probabilities with thewalrus.symplectic.loss)",
     "expected": "max |P_lib(k) - P_TW(k)| - w < 1e-12 for k <= 40, every mode of the resonant and multipath combs and "
                 "eta = 1, 0.6, 0.3 (w <= 1e-10 the weight the library's truncation drops)",
     "observables": ["photon-count distribution of an ideal-resolution PNR detector of efficiency eta "
                     "(povm.from_pnr through qhhg.HarmonicState.detect)"],
     "justification": "Both sides are exact: the library thins the photon-number distribution of the mode binomially (the "
                      "efficiency pre-channel of the POVM) and The Walrus applies the pure-loss channel to the covariance "
                      "and evaluates hafnians; the observed agreement is about 1e-13 beyond the truncation weight, so 1e-12 "
                      "covers round-off while any convention error (loss on the wrong mode, xpxp against xxpp, hbar) moves "
                      "probabilities by more than 1e-3."},
    {"check": "homodyne_povm_agrees_with_qutip",
     "code": "qutip",
     "value": "worst_ratio",
     "function": "compare_homodyne_povm",
     "kind": "reference",
     "parameter_source": "independent code: QuTiP 5 (the states built in Fock space, the loss by mesolve, the marginal from "
                         "the Fock basis)",
     "expected": "max |P_lib - P_QuTiP| / max P_QuTiP below 1e-7 for displaced squeezed thermal states (two states, four "
                 "phases, eta xi^2 = 1 and 0.567) and below 1e-9 for the click-heralded twin-beam signal; the herald "
                 "probability within 1e-10 (worst_ratio < 1: the largest deviation over its tolerance)",
     "observables": ["homodyne distribution P(x_theta) of the efficiency- and overlap-limited POVM (povm.from_homodyne "
                     "through HarmonicState.detect)",
                     "the same on the signal of a twin beam conditioned on an idler click (HarmonicState.condition_on_click: "
                     "a signed Gaussian mixture)", "the click probability"],
     "justification": "The library's marginals are closed forms (Gaussian, or a signed sum of Gaussians); QuTiP's states "
                      "are truncated at 120 (single mode) and 40 (twin beam) photons and lossy through an ODE at rtol "
                      "1e-11. The observed deviations are 1e-8 (the truncation of QuTiP's squeeze operator, 2e-5 at 70 "
                      "photons) and 1e-11 for the heralded states, so the tolerances leave an order of magnitude while a "
                      "convention error in the phase (theta against -theta), the vacuum variance or the efficiency moves the "
                      "marginals by more than 1e-2."},
    {"check": "open_qed_engine_agrees_with_qutip",
     "code": "qutip",
     "value": "worst_ratio",
     "function": "compare_open_qed",
     "kind": "reference",
     "parameter_source": "independent code: QuTiP 5 (sesolve with the effective non-Hermitian Hamiltonian of the sink and "
                         "photon-loss jumps; mesolve for the photon-only master equation)",
     "expected": "on a 40-point grid at 4e14 W/cm^2: the absorbed norm within 1e-3 (relative), the no-jump photon numbers "
                 "within 1e-4 without and 2e-3 with photon loss (kappa = 0.05), the photon density-matrix elements within "
                 "1e-6 and 1e-4, the photon-only master equation within 1e-8 (worst_ratio < 1)",
     "observables": ["the norm absorbed by the ionization sink (HarmonicModeQED.propagate)",
                     "the two-mode photon state conditioned on no jump, kappa = 0 and 0.05 (OpenHarmonicQED.trajectories with a "
                     "generator that draws no jump)",
                     "the photon-only master equation after a sink jump (open_systems.qed_adapter.photon_master_equation)"],
     "justification": "QuTiP integrates the continuous equations at rtol 1e-10; the library's propagation is the Yoshida "
                      "split of the closed engine, whose error the step dt/2 at the same rates measures (reported as trotter: "
                      "about 2e-5 for the absorbed norm and the photon numbers, 5e-4 with photon loss, whose damping is a "
                      "first-order split, kappa dt = 1e-3). The tolerances leave a factor of 2-50 above that; a wrong "
                      "absorption rate, coupling or damping convention moves the results by 1e-2 or more."},
]
