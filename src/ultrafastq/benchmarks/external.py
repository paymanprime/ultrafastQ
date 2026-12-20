# SPDX-License-Identifier: MIT
"""Validation of the library against independent codes and published numerical results.

* The Walrus (Gupt, Izaac & Quesada) for Gaussian-state quantities: symplectic eigenvalues, mean photon numbers,
  logarithmic negativity, the loss channel and photon-number probabilities, after converting the library's xpxp,
  vacuum-½ convention to The Walrus's xxpp, ħ = 2 convention.
* QuTiP for Fock-space states and dynamics: the photon-number distribution of a displaced squeezed state, the Wigner
  function of a cat state and a cat state under loss (Lindblad master equation).
* An independent Crank–Nicolson solver of the one-dimensional time-dependent Schrödinger equation against the
  library's split-operator solver: ground-state energy, ionization and the harmonic spectrum.
* Published exact static-field ionization rates of ground-state hydrogen (complex scaling) against the library's
  ADK and PPT rates.

Every comparison returns the largest deviation and the quantities compared; the external packages are optional, and a
comparison whose package is missing reports that instead of a number."""

from __future__ import annotations

import numpy as np

# ---------------------------------------------------------------- conventions


def xpxp_to_walrus(mean, cov):
    """Library (xpxp, vacuum covariance ½) → The Walrus (xxpp, ħ = 2, vacuum covariance 1)."""
    n = len(mean) // 2
    perm = np.r_[np.arange(0, 2 * n, 2), np.arange(1, 2 * n, 2)]
    return np.sqrt(2) * np.asarray(mean, float)[perm], 2 * np.asarray(cov, float)[np.ix_(perm, perm)]


def random_gaussian_state(n_modes: int, rng, *, thermal: float = 0.3, squeeze: float = 0.6, displacement: float = 0.8):
    """A random mixed Gaussian state: thermal noise, single-mode squeezing, a random passive network and displacement
    (library convention)."""
    from ..gaussian_multimode import MultimodeGaussianState
    nu = 0.5 + thermal * rng.random(n_modes)
    cov = np.diag(np.repeat(nu, 2))
    r = squeeze * rng.random(n_modes)
    sq = np.zeros((2 * n_modes, 2 * n_modes))
    for k in range(n_modes):
        sq[2 * k, 2 * k], sq[2 * k + 1, 2 * k + 1] = np.exp(-r[k]), np.exp(r[k])
    a = rng.normal(size=(n_modes, n_modes)) + 1j * rng.normal(size=(n_modes, n_modes))
    u, _ = np.linalg.qr(a)
    o = np.zeros((2 * n_modes, 2 * n_modes))
    for i in range(n_modes):
        for j in range(n_modes):
            o[2 * i:2 * i + 2, 2 * j:2 * j + 2] = [[u[i, j].real, -u[i, j].imag], [u[i, j].imag, u[i, j].real]]
    s = o @ sq
    return MultimodeGaussianState(displacement * rng.normal(size=2 * n_modes), s @ cov @ s.T)


# ---------------------------------------------------------------- The Walrus


def compare_thewalrus(seed: int = 0, n_states: int = 6) -> dict:
    try:
        import thewalrus.decompositions as twd
        import thewalrus.quantum as twq
        import thewalrus.symplectic as tws
    except ImportError:
        return {"available": False}
    rng = np.random.default_rng(int(seed))
    dev = {"symplectic_eigenvalues": 0.0, "mean_photon_numbers": 0.0, "log_negativity": 0.0, "loss_channel": 0.0,
           "photon_probabilities": 0.0}
    for k in range(int(n_states)):
        n = 2 + k % 3
        st = random_gaussian_state(n, rng)
        mu_w, cov_w = xpxp_to_walrus(st.mean, st.cov)
        dev["symplectic_eigenvalues"] = max(dev["symplectic_eigenvalues"], float(np.max(np.abs(
            np.sort(2 * st.symplectic_eigenvalues()) - np.sort(twd.symplectic_eigenvals(cov_w))))))
        dev["mean_photon_numbers"] = max(dev["mean_photon_numbers"], float(np.max(np.abs(
            st.mean_photon_numbers() - twq.photon_number_mean_vector(mu_w, cov_w, hbar=2)))))
        ln_lib = st.log_negativity([0]) * np.log(2)     # the multimode core reports ebits (base 2); The Walrus nats
        ln_w = twq.log_negativity(cov_w, modes_A=[0], hbar=2)
        dev["log_negativity"] = max(dev["log_negativity"], abs(ln_lib - ln_w))
        etas = list(0.3 + 0.6 * rng.random(n))
        lossy = st.loss(etas)
        m2, c2 = mu_w.copy(), cov_w.copy()
        for mode, eta in enumerate(etas):
            m2, c2 = tws.loss(m2, c2, eta, mode, hbar=2)
        lm, lc = xpxp_to_walrus(lossy.mean, lossy.cov)
        dev["loss_channel"] = max(dev["loss_channel"], float(max(np.max(np.abs(lm - m2)), np.max(np.abs(lc - c2)))))
    # single-mode photon-number probabilities of a displaced squeezed state against the library's Fock route
    from ..nongaussian import SumOfGaussians
    from ..nongaussian.witnesses import photon_number_distribution
    r, alpha = 0.4, 1.1
    cov1 = 0.5 * np.diag([np.exp(-2 * r), np.exp(2 * r)])
    mean1 = np.array([np.sqrt(2) * alpha, 0.0])
    lib = photon_number_distribution(SumOfGaussians.from_gaussian(mean1, cov1), n_max=12)
    mu_w, cov_w = xpxp_to_walrus(mean1, cov1)
    ref = np.real(twq.probabilities(mu_w, cov_w, 13, hbar=2))
    dev["photon_probabilities"] = float(np.max(np.abs(np.asarray(lib)[:13] - ref[:13])))
    return {"available": True, **dev, "max": float(max(dev.values()))}


# ---------------------------------------------------------------- QuTiP


def compare_qutip() -> dict:
    try:
        import qutip
    except ImportError:
        return {"available": False}
    from ..nongaussian import SumOfGaussians
    from ..nongaussian.witnesses import photon_number_distribution
    out = {}
    n_fock = 60
    # displaced squeezed state: photon-number distribution
    r, alpha = 0.4, 1.1
    cov1 = 0.5 * np.diag([np.exp(-2 * r), np.exp(2 * r)])
    lib = np.asarray(photon_number_distribution(SumOfGaussians.from_gaussian(np.array([np.sqrt(2) * alpha, 0.0]), cov1), n_max=12))
    psi = qutip.displace(n_fock, alpha) * qutip.squeeze(n_fock, r) * qutip.basis(n_fock, 0)
    ref = np.abs(psi.full().ravel()) ** 2
    out["displaced_squeezed_distribution"] = float(np.max(np.abs(lib[:13] - ref[:13])))
    # cat state: Wigner function on a grid
    a0 = 1.5
    cat = SumOfGaussians.coherent_superposition([a0, -a0], [1.0, 1.0])
    x = np.linspace(-3, 3, 13)
    w_lib = np.asarray(cat.wigner(x, np.array([0.0]))).ravel()
    psi_c = (qutip.coherent(n_fock, a0) + qutip.coherent(n_fock, -a0)).unit()
    w_q = qutip.wigner(psi_c, x, np.array([0.0]), g=np.sqrt(2)).ravel()
    out["cat_wigner"] = float(np.max(np.abs(w_lib.ravel() - w_q)))
    # cat state under loss: Lindblad master equation against the Gaussian loss channel of each component
    eta = 0.7
    lossy = cat.loss(eta) if callable(getattr(cat, "loss", None)) else None
    if lossy is not None:
        kappa, tmax = 1.0, -np.log(eta)
        a = qutip.destroy(n_fock)
        res = qutip.mesolve(qutip.qzero(n_fock), qutip.ket2dm(psi_c), [0, tmax], [np.sqrt(kappa) * a])
        w_ref = qutip.wigner(res.states[-1], x, np.array([0.0]), g=np.sqrt(2)).ravel()
        w_lossy = np.asarray(lossy.wigner(x, np.array([0.0]))).ravel()
        out["cat_under_loss_wigner"] = float(np.max(np.abs(w_lossy - w_ref)))
    return {"available": True, **out, "max": float(max(out.values()))}


# ---------------------------------------------------------------- independent TDSE algorithm


def crank_nicolson_tdse(E0: float, omega: float, *, n_cycles: float = 4.0, soft_core: float = np.sqrt(2.0),
                        x_max: float = 200.0, n_x: int = 2048, dt: float = 0.05, mask_fraction: float = 0.2) -> dict:
    """Independent one-dimensional solver: second-order finite differences, Crank–Nicolson steps in the length gauge,
    the pulse E₀ sin²(πt/τ) cos ωt, a cos^{1/8} mask, ground state by imaginary-time relaxation; returns the
    ground-state energy, the ionization (norm lost plus population beyond |x| = 20) and the dipole-acceleration
    spectrum with a sin² window — the same field, mask and definitions as the library's split-operator solver."""
    from scipy.linalg import solve_banded
    x = np.linspace(-x_max, x_max, int(n_x))
    h = x[1] - x[0]
    v = -1.0 / np.sqrt(x**2 + soft_core**2)
    kin = 1.0 / h**2
    # imaginary-time relaxation for the ground state
    psi = np.exp(-np.abs(x)).astype(complex)
    for _ in range(3000):
        lap = np.zeros_like(psi)
        lap[1:-1] = (psi[2:] - 2 * psi[1:-1] + psi[:-2]) / h**2
        psi = psi - 0.02 * (-0.5 * lap + v * psi)
        psi /= np.sqrt(np.sum(np.abs(psi) ** 2) * h)
    lap = np.zeros_like(psi)
    lap[1:-1] = (psi[2:] - 2 * psi[1:-1] + psi[:-2]) / h**2
    e0 = float(np.real(np.sum(np.conj(psi) * (-0.5 * lap + v * psi)) * h))
    ground = psi.copy()
    period = 2 * np.pi / float(omega)
    t_end = float(n_cycles) * period
    n_t = int(round(t_end / dt))
    t = np.arange(n_t) * dt
    field = float(E0) * np.sin(np.pi * t / t_end) ** 2 * np.cos(float(omega) * t)
    edge = mask_fraction * x_max
    mask = np.where(np.abs(x) > x_max - edge, np.clip(np.cos(np.pi / 2 * (np.abs(x) - (x_max - edge)) / edge), 0, 1) ** 0.125, 1.0)
    acc = np.zeros(n_t)
    dvdx = x / (x**2 + soft_core**2) ** 1.5
    for i in range(n_t):
        diag = kin + v + field[i] * x
        ab = np.zeros((3, x.size), complex)
        ab[0, 1:] = 1j * dt / 2 * (-0.5 * kin)
        ab[1, :] = 1 + 1j * dt / 2 * diag
        ab[2, :-1] = 1j * dt / 2 * (-0.5 * kin)
        rhs = (1 - 1j * dt / 2 * diag) * psi
        rhs[1:] += -1j * dt / 2 * (-0.5 * kin) * psi[:-1]
        rhs[:-1] += -1j * dt / 2 * (-0.5 * kin) * psi[1:]
        psi = solve_banded((1, 1), ab, rhs) * mask
        acc[i] = float(np.real(np.sum(np.abs(psi) ** 2 * (-dvdx)) * h)) - field[i] * float(np.sum(np.abs(psi) ** 2) * h)
    rho = np.abs(psi) ** 2
    ion = float(1.0 - np.sum(rho) * h + np.sum(rho[np.abs(x) > 20.0]) * h)   # norm lost + population beyond |x| = 20
    _ = ground
    win = np.sin(np.pi * t / t[-1]) ** 2
    spec = np.abs(np.fft.rfft(acc * win)) ** 2
    harm = np.fft.rfftfreq(n_t, dt) * 2 * np.pi / float(omega)
    return {"ground_energy": e0, "ionization": ion, "harmonics": harm, "spectrum": spec}


def compare_tdse_algorithms(E0: float = 0.0534, omega: float = 0.057, n_cycles: float = 4.0) -> dict:
    """Library split-operator TDSE against the independent Crank–Nicolson solver in the same model."""
    from ..media.tdse1d import TDSEAtom1D
    cn = crank_nicolson_tdse(E0, omega, n_cycles=n_cycles)
    atom = TDSEAtom1D()
    lib = atom.response(E0, omega, n_cycles=n_cycles, pts_per_cycle=400)
    out = {"ground_energy_cn": cn["ground_energy"], "ionization_cn": cn["ionization"],
           "ground_energy_library": float(atom.E0_bound)}
    for key in ("ground_energy", "ionization_fraction", "ionization"):
        if key in lib:
            out[f"{key}_library"] = float(lib[key])
    h_lib, s_lib = np.asarray(lib["harmonics"]), np.asarray(lib["spectrum"])
    sel = [q for q in range(1, 30, 2)]
    y_lib = np.array([s_lib[np.argmin(np.abs(h_lib - q))] for q in sel])
    y_cn = np.array([cn["spectrum"][np.argmin(np.abs(cn["harmonics"] - q))] for q in sel])
    y_lib, y_cn = y_lib / y_lib.max(), y_cn / y_cn.max()
    plateau = [i for i, q in enumerate(sel) if 5 <= q <= 21]
    out["plateau_log_rms"] = float(np.sqrt(np.mean(np.log10(y_lib[plateau] / y_cn[plateau]) ** 2)))
    out["orders"], out["library"], out["crank_nicolson"] = sel, y_lib.tolist(), y_cn.tolist()
    return out


# ---------------------------------------------------------------- published static-field rates of hydrogen

#: Ground-state hydrogen in a static field: the exact ionization rates in atomic units, the widths -2 Im E of the 1s
#: Stark resonance from complex scaling, to five digits. F = 0.04 to 0.10 are the values of Jentschura, Phys. Rev. A 64,
#: 013403 (2001), Table I, within its stated uncertainties; F = 0.06 to 0.5 are those of Scrinzi, Phys. Rev. A 61,
#: 041402 (2000), as tabulated by Peng & Starace, J. Chem. Phys. 125, 154311 (2006), Table IV (5.1508e-4, 4.5397e-3,
#: 1.45e-2 and 5.60e-1), within one unit of the last digit printed there. ``tests/test_static_rates_hydrogen.py``
#: recomputes the five widths by complex scaling in parabolic coordinates. The rate models ``exact_static`` and
#: ``ppt_exact`` interpolate the rounded table ``strong_field.ionization_rates.HYDROGEN_EXACT_STATIC_RATES``, which
#: lies within 0.7 % of these widths.
HYDROGEN_STATIC_RATES = {0.04: 3.8927e-6, 0.06: 5.1508e-4, 0.08: 4.5397e-3, 0.10: 1.4538e-2, 0.50: 5.5949e-1}


def compare_static_rates() -> dict:
    """The library's static ADK rate 4/F e^{−2/3F} and the PPT rate in the static limit against the exact rates."""
    from ..semiclassical.sfa import adk_rate_absolute
    from ..strong_field.ionization_rates import ppt_rate
    rows = []
    for f, exact in HYDROGEN_STATIC_RATES.items():
        adk = float(adk_rate_absolute(np.array([f]), 0.5)[0])
        ppt_static = float(ppt_rate(f, 1e-5, 0.5)) / np.sqrt(3 * f / np.pi)
        rows.append({"field": f, "exact": exact, "adk": adk, "ppt_static": ppt_static, "adk_over_exact": adk / exact})
    return {"rows": rows}


__all__ = ["HYDROGEN_STATIC_RATES", "compare_qutip", "compare_static_rates", "compare_tdse_algorithms",
           "compare_thewalrus", "crank_nicolson_tdse", "random_gaussian_state", "xpxp_to_walrus"]
