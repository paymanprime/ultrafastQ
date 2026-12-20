# SPDX-License-Identifier: MIT
"""Advanced dynamics: quantized-field SFA, cavity-QED HHG, free-electron
cat/GKP state generation.

* :func:`qsfa_fock_mode` — the Lange–Madsen decoupled-mode quantized-field
  formulation (PRA 111, 013113 (2025)): each harmonic mode evolves under
  an effective quadratic generator derived from the time-dependent dipole
  source, in a small Fock space (N ≈ 3–5 populated; g₀ = 4×10⁻⁸ a.u. sets
  the physical coupling scale).  Returns the mode state with Mandel Q and
  squeezing diagnostics — only |0⟩ and |2⟩ appreciably populated in the
  weak-coupling minimal-squeezing approximation, the paper's hallmark.
* :func:`cavity_hhg_spectrum` — Pauli–Fierz-type cavity-embedded HHG in a
  minimal few-level + cavity-mode model: a driven anharmonic emitter
  (three-level ladder standing in for bound + continuum dynamics) coupled
  to one quantized cavity mode with loss; the free-space limit g → 0
  recovers the bare emitter spectrum, and cavity coupling reshapes
  harmonic buildup (mesolve-based; the genuinely dissipative engine).
* :class:`FreeElectronCatGenerator` — free-electron-heralded cat/GKP-like
  photonic state generation (Dahan et al., PRX 13, 031001 (2023) scheme
  family): a modulated electron comb acts as a conditional displacement
  gate; postselecting the electron energy heralds non-Gaussian photonic
  states, with Wigner negativity and (for GKP-like targets) effective
  squeezing diagnostics.

Everything here requires QuTiP.
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from ..qutip_bridge.core import _require_qutip, check_truncation

try:
    import qutip as qt

    HAS_QUTIP = True
except ImportError:  # pragma: no cover
    qt = None
    HAS_QUTIP = False


LANGE_MADSEN_G0 = 4.0e-8  # single-photon coupling, a.u. (PRA 111, 013113)


# ---------------------------------------------------------------------------
# Lange–Madsen decoupled-mode quantized-field SFA
# ---------------------------------------------------------------------------

def qsfa_fock_mode(
    dipole_t: np.ndarray,
    t: np.ndarray,
    omega_mode: float,
    g0: float = LANGE_MADSEN_G0,
    n_max: int = 6,
    include_two_photon: bool = True,
) -> dict:
    """Quantized-field SFA for one decoupled harmonic mode (small Fock).

    In the decoupled-mode approximation the mode evolves under the
    time-dependent linear + quadratic generator sourced by the dipole (the quadratic term optional)::

        H(t) = i g₀ d(t) (a† e^{iωt} − a e^{−iωt}) + g₀² d(t)² (a†² e^{2iωt} + a² e^{−2iωt})

    integrated with ``sesolve`` from vacuum.  With g₀ = 4×10⁻⁸ a.u. only
    |0⟩ and |2⟩ acquire appreciable population beyond the coherent |1⟩
    amplitude — the paper's minimal-squeezing-approximation structure —
    and N ≈ 3–6 suffices (truncation checked).

    Parameters
    ----------
    dipole_t, t : numpy.ndarray
        Dipole expectation ⟨d(t)⟩ on a time grid (a.u.).
    omega_mode : float
        Mode frequency (a.u.).
    g0 : float
        Single-photon coupling (default: the paper's 4×10⁻⁸ a.u.).
    n_max : int
        Fock cutoff (default 6 per the paper's N ≈ 3–5 finding).
    include_two_photon : bool
        Include the squeezing (two-photon) term; False gives the pure
        displacement limit — the analytic anchor (coherent state with
        α = g₀∫d(t)e^{iωt}dt).

    Returns
    -------
    dict
        ``"state"`` (ket), ``"populations"``, ``"mandel_q"``,
        ``"squeezing_db"``, ``"alpha_analytic"`` — the displacement-limit
        prediction for cross-checking.
    """
    _require_qutip()
    a = qt.destroy(n_max)

    def d_interp(tt):
        return np.interp(tt, t, dipole_t)

    def H_func(tt, args=None):
        d = d_interp(tt)
        H1 = 1j * g0 * d * (
            a.dag() * np.exp(1j * omega_mode * tt)
            - a * np.exp(-1j * omega_mode * tt)
        )
        if include_two_photon:
            H1 = H1 + g0**2 * d**2 * (
                a.dag() ** 2 * np.exp(2j * omega_mode * tt)
                + a**2 * np.exp(-2j * omega_mode * tt)
            )
        return H1

    psi0 = qt.basis(n_max, 0)
    res = qt.sesolve(qt.QobjEvo(H_func), psi0, t, options={"store_states": True})
    psi = res.states[-1]
    check_truncation(psi)

    from ..qutip_bridge.core import mandel_q_qobj, squeezing_db_qobj

    pops = np.abs(psi.full().ravel()) ** 2
    alpha_analytic = complex(g0 * np.trapezoid(dipole_t * np.exp(1j * omega_mode * t), t))
    return {
        "state": psi,
        "populations": pops,
        "mandel_q": mandel_q_qobj(psi),
        "squeezing_db": squeezing_db_qobj(psi),
        "alpha_analytic": alpha_analytic,
    }


# ---------------------------------------------------------------------------
# Cavity-QED-embedded HHG (minimal Pauli–Fierz-type model)
# ---------------------------------------------------------------------------

def cavity_hhg_spectrum(
    E0: float,
    omega_drive: float,
    level_energies: Sequence[float] = (0.0, 0.5, 1.1),
    dipole_couplings: Sequence[float] = (1.0, 0.7),
    g_cavity: float = 0.0,
    omega_cavity: float = 1.5,
    kappa: float = 0.05,
    n_cavity: int = 6,
    n_cycles: float = 8.0,
    pts_per_cycle: int = 60,
) -> dict:
    """Driven few-level emitter in a lossy cavity: harmonic response.

    A minimal Pauli–Fierz-type cavity-HHG model: an anharmonic three-level
    ladder (energies ε₀ < ε₁ < ε₂, nearest-neighbor dipoles) driven
    classically at ω_drive, coupled to one quantized cavity mode at
    ω_cavity with strength g and loss κ, evolved with ``mesolve``.  The
    radiated spectrum comes from the dipole-expectation acceleration; the
    g → 0 limit recovers the bare-emitter spectrum exactly (the
    analytic anchor), and finite g reshapes emission at the cavity
    resonance.

    Returns
    -------
    dict
        ``"harmonics"``, ``"spectrum"``, ``"cavity_photons_final"``,
        ``"dipole_t"``, ``"times"``.
    """
    _require_qutip()
    nl = len(level_energies)
    Hm = qt.Qobj(np.diag(level_energies))
    dip = np.zeros((nl, nl))
    for i, dc in enumerate(dipole_couplings):
        dip[i, i + 1] = dip[i + 1, i] = dc
    Dm = qt.Qobj(dip)

    a = qt.tensor(qt.qeye(nl), qt.destroy(n_cavity))
    D = qt.tensor(Dm, qt.qeye(n_cavity))
    H0 = qt.tensor(Hm, qt.qeye(n_cavity)) + omega_cavity * a.dag() * a
    H0 = H0 + g_cavity * D * (a + a.dag())

    T = 2 * np.pi / omega_drive
    times = np.linspace(0.0, n_cycles * T, int(n_cycles * pts_per_cycle))
    envelope = np.sin(np.pi * times / times[-1]) ** 2

    def drive(tt, args=None):
        env = np.interp(tt, times, envelope)
        return E0 * env * np.cos(omega_drive * tt)

    H = [H0, [D, drive]]
    psi0 = qt.tensor(qt.basis(nl, 0), qt.basis(n_cavity, 0))
    c_ops = [np.sqrt(kappa) * a] if kappa > 0 else []
    res = qt.mesolve(H, psi0, times, c_ops=c_ops, e_ops=[D, a.dag() * a])

    d_t = np.real(np.array(res.expect[0]))
    dt = times[1] - times[0]
    w = np.hanning(len(times))
    om = np.fft.rfftfreq(len(times), dt) * 2 * np.pi
    spec = np.abs(om**2 * np.fft.rfft(d_t * w)) ** 2          # acceleration taken spectrally (−Ω² d)
    freqs = om / omega_drive
    return {
        "harmonics": freqs,
        "spectrum": spec,
        "cavity_photons_final": float(np.real(res.expect[1][-1])),
        "dipole_t": d_t,
        "times": times,
    }


# ---------------------------------------------------------------------------
# Free-electron cat/GKP-like state generation
# ---------------------------------------------------------------------------

class FreeElectronCatGenerator:
    """Electron-heralded non-Gaussian photonic states (cat/GKP family).

    A free electron pre-shaped into a coherent superposition of ladder
    states acts, through the PINEM interaction ``S = exp(g b†a − g* b a†)``,
    as a *conditional displacement* gate on the photonic mode: each
    electron ladder component displaces the field differently, and
    postselecting the final electron energy heralds a coherent-state
    superposition — cat states for two-component electron combs, and
    grid-like (GKP-direction) states for many-tooth combs
    (Dahan et al., PRX 13, 031001 (2023) scheme family).

    Parameters
    ----------
    g : complex
        PINEM coupling per interaction (|g| > 0.1 is the paper's cat
        threshold; larger separates the components more).
    n_electron, n_photon : int
        Ladder and Fock dimensions.
    """

    def __init__(self, g: complex, n_electron: int = 16, n_photon: int = 50):
        _require_qutip()
        from .engines import QPinemInteraction

        self._pin = QPinemInteraction(g=g, n_electron=n_electron,
                                      n_photon=n_photon)
        self.g = complex(g)
        self.n_e = n_electron
        self.n_ph = n_photon

    def comb_electron(self, teeth: Sequence[int],
                      phases: Optional[Sequence[float]] = None) -> "qt.Qobj":
        """Electron in an equal-weight superposition of ladder teeth."""
        dim = 2 * self.n_e + 1
        phases = phases if phases is not None else [0.0] * len(teeth)
        ket = sum(
            np.exp(1j * ph) * qt.basis(dim, self.n_e + k)
            for k, ph in zip(teeth, phases)
        )
        return ket.unit()

    def heralded_state(
        self,
        photon_input: "qt.Qobj",
        electron_teeth: Sequence[int],
        herald_sideband: int = 0,
        n_passes: int = 1,
    ) -> dict:
        """Scatter a comb electron off the mode and herald on its energy.

        Parameters
        ----------
        photon_input : qutip.Qobj
            Input photonic ket (vacuum, coherent, squeezed...).
        electron_teeth : sequence of int
            Ladder components of the pre-shaped electron.
        herald_sideband : int
            Detected final electron energy (ladder units).
        n_passes : int
            Repeated interactions (state grows more non-Gaussian).

        Returns
        -------
        dict
            ``"photon_state"`` (density matrix), ``"herald_probability"``,
            ``"wigner_negativity"`` — integrated |W| − 1 on a grid, the
            non-Gaussianity certificate.
        """
        e = self.comb_electron(electron_teeth)
        state = photon_input
        prob = 1.0
        for _ in range(n_passes):
            joint = (self._pin.S * qt.tensor(e, state if state.isket else state)) \
                if state.isket else None
            if joint is None:
                # density-matrix pass: S ρ S†
                rho_j = self._pin.S * qt.tensor(e.proj(), state) * self._pin.S.dag()
                proj = qt.tensor(
                    qt.basis(2 * self.n_e + 1, self.n_e + herald_sideband).proj(),
                    qt.qeye(self.n_ph),
                )
                cond = proj * rho_j * proj
                p = float(np.real(cond.tr()))
                if p < 1e-12:
                    raise ValueError("herald probability ~ 0")
                state = (cond / p).ptrace(1)
                prob *= p
                continue
            proj = qt.tensor(
                qt.basis(2 * self.n_e + 1, self.n_e + herald_sideband).proj(),
                qt.qeye(self.n_ph),
            )
            cond = proj * joint
            p = float(np.real(cond.norm() ** 2))
            if p < 1e-12:
                raise ValueError("herald probability ~ 0")
            state = (cond / cond.norm()).ptrace(1)
            prob *= p

        xv = np.linspace(-6.5, 6.5, 161)
        W = qt.wigner(state, xv, xv)
        dx = xv[1] - xv[0]
        neg = float(np.abs(W).sum() * dx * dx - 1.0)
        return {
            "photon_state": state,
            "herald_probability": prob,
            "wigner_negativity": max(neg, 0.0),
        }
