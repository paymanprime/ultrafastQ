# SPDX-License-Identifier: MIT
"""QuTiP-backed dynamics engines for extreme quantum optics.

The `dynamics` module: the small-Fock-space regimes
where master-equation and Schrödinger solvers are both tractable and
physically natural.

* :func:`harmonic_buildup` — dissipative harmonic-mode buildup with the
  squeeze + number generator structure of Lange & Madsen, PRA 111, 013113
  (2025), Eq. (35): ``⟨Ŵ²⟩ = B(a²e^{−iφ} + a†²e^{iφ}) + C a†a + D aa†``
  evolved under ``mesolve`` with cavity loss ``√κ a`` — the dissipative
  extension the survey identified as novel.
* :class:`QPinemInteraction` — the free-electron–photon scattering operator
  ``S = exp(g b† a − g* b a†)`` with electron energy-ladder operators
  (Dahan et al.; Ben Hayun et al., Sci. Adv. 7, eabe4270 (2021)); for a
  coherent drive |β⟩ the comb is the classical one, ``P_k = J_k²(2|gβ|)``,
  up to a quantum correction of order |g|² (0.033 in probability at
  g = 0.5, β = 3), and equals it in the limit g → 0 at fixed gβ.
* :func:`ion_photoelectron_decoherence` — Lindblad model of purity decay
  for an ion–photoelectron pair (KRAKEN companion; Laurell et al., PRR 4,
  033220 (2022) context), with concurrence and purity tracking.
* :func:`jaynes_cummings_hhg_mode` — minimal JC reduction used in quantum-
  HHG cavity discussions: a two-level emitter exchanging excitation with a
  single harmonic mode, with loss.

Conventions: matter-first tensor ordering (``matter ⊗ field``).  The
truncations are checked: :func:`harmonic_buildup` with
:func:`ultrafastq.qutip_bridge.check_truncation`, and
:meth:`QPinemInteraction.scatter` on the edge sidebands of the electron
ladder and the top Fock state (a warning above 10⁻⁶).
QuTiP is required for everything here.
"""

from __future__ import annotations

import warnings
from typing import Optional, Sequence

import numpy as np

from ..qutip_bridge.core import _require_qutip, check_truncation

try:
    import qutip as qt

    HAS_QUTIP = True
except ImportError:  # pragma: no cover
    qt = None
    HAS_QUTIP = False


# ---------------------------------------------------------------------------
# Dissipative harmonic-mode buildup (Lange–Madsen generator + loss)
# ---------------------------------------------------------------------------

def harmonic_buildup(
    B: complex,
    C: float,
    D: float,
    kappa: float = 0.0,
    n_max: int = 40,
    t_final: float = 1.0,
    n_t: int = 200,
    initial: Optional["qt.Qobj"] = None,
) -> dict:
    """Evolve one harmonic mode under the squeeze+number effective generator.

    The interaction-picture generator abstracted from the quantized-field
    SFA (Lange & Madsen 2025, Eq. (35) structure),

    ``H_eff = B a†² + B* a² + C a†a + D a a†``,

    produces a displaced-squeezed-thermal mode; adding photon loss at rate
    ``κ`` (collapse operator ``√κ a``) gives the dissipative buildup that
    pure-state treatments in the literature omit.

    Parameters
    ----------
    B : complex
        Two-photon (squeezing) coefficient; its phase sets the squeezing
        angle.
    C, D : float
        Normal- and anti-ordered number coefficients (D contributes a
        c-number plus a†a; both kept for fidelity to the paper's form).
    kappa : float
        Photon loss rate (0 recovers unitary evolution).
    n_max : int
        Fock cutoff (a warning if the top state is populated above 1e−6).
    t_final, n_t : float, int
        Evolution horizon and time-grid size.
    initial : qutip.Qobj, optional
        Initial state (default: vacuum).

    Returns
    -------
    dict
        ``"times"``, ``"mean_n"``, ``"g2"``, ``"squeezing_db"`` arrays and
        ``"final_state"`` (density matrix).
    """
    _require_qutip()
    a = qt.destroy(n_max)
    H = B * a.dag() ** 2 + np.conj(B) * a**2 + C * a.dag() * a + D * a * a.dag()
    c_ops = [np.sqrt(kappa) * a] if kappa > 0 else []
    rho0 = initial if initial is not None else qt.basis(n_max, 0)
    times = np.linspace(0.0, t_final, n_t)
    res = qt.mesolve(H, rho0, times, c_ops=c_ops, options={"store_states": True})

    from ..qutip_bridge.core import g2_qobj, squeezing_db_qobj

    mean_n, g2s, sq = [], [], []
    num = qt.num(n_max)
    for st in res.states:
        mean_n.append(float(np.real(qt.expect(num, st))))
        g2s.append(g2_qobj(st))
        sq.append(squeezing_db_qobj(st))
    check_truncation(res.states[-1])
    return {
        "times": times,
        "mean_n": np.array(mean_n),
        "g2": np.array(g2s),
        "squeezing_db": np.array(sq),
        "final_state": res.states[-1],
    }


# ---------------------------------------------------------------------------
# Free-electron quantum optics: Q-PINEM scattering operator
# ---------------------------------------------------------------------------

class QPinemInteraction:
    """Quantum PINEM: electron energy ladder coupled to one photon mode.

    Implements the scattering operator

    ``S = exp(g b† a − g* b a†)``

    with the electron ladder operator ``b|k⟩ = |k−1⟩`` (energy loss of one
    ℏω; unitary shift on a truncated ladder) and photon operators a, a†.
    Convention fixed as: ``b† a`` = electron gains energy, photon absorbed.
    The sign/ordering convention varies between papers (see the
    caveat); this class documents and fixes one internally.

    Parameters
    ----------
    g : complex
        Coupling constant (dimensionless); |g| > 1 is the strong-coupling
        quantum regime.
    n_electron : int
        Electron sidebands kept on each side (ladder dimension 2n+1).
    n_photon : int
        Photon Fock cutoff.

    The generator conserves k + n (electron index plus photon number, also on the truncated spaces), so ``S`` is built
    as the direct sum of the exponentials of its tridiagonal blocks of fixed k + n and stored sparse: exact, and for
    ``n_electron=12, n_photon=144`` well under a second.

    ``S`` is unitary on the truncated spaces, so a scattered state is normalized whatever the cutoffs: a ladder shorter
    than the comb (about ±2|g|√n̄ sidebands) or a Fock space that does not hold the light gives wrong probabilities of
    unit sum.  :meth:`scatter` therefore warns when an edge sideband or the top Fock state holds more than
    ``TRUNCATION_TOL``, and :meth:`truncation` returns those populations.
    """

    #: the population of an edge sideband or of the top Fock state above which :meth:`scatter` warns
    TRUNCATION_TOL = 1e-6

    def __init__(self, g: complex, n_electron: int = 20, n_photon: int = 40):
        _require_qutip()
        self.g = complex(g)
        self.n_e = int(n_electron)
        self.n_ph = int(n_photon)
        dim_e = 2 * self.n_e + 1
        # electron ladder shift operator (truncated unitary): b|k> = |k-1>
        shift = np.zeros((dim_e, dim_e))
        for k in range(1, dim_e):
            shift[k - 1, k] = 1.0
        self._b = qt.Qobj(shift)
        self._a = qt.destroy(self.n_ph)
        self.S = self._scattering_operator(dim_e)

    def _scattering_operator(self, dim_e: int) -> "qt.Qobj":
        """exp(g b†a − g* b a†) block by block: b†a maps (k, n) to (k + 1, n − 1) with √n, b a† maps (k, n) to
        (k − 1, n + 1) with √(n + 1), both inside the sector k + n = N."""
        from scipy.linalg import expm
        from scipy.sparse import csr_matrix
        nph, g = self.n_ph, self.g
        rows, cols, vals = [], [], []
        for total in range(dim_e + nph - 1):
            ks = np.arange(max(0, total - nph + 1), min(dim_e - 1, total) + 1)      # n = total - k in range
            m = ks.size
            G = np.zeros((m, m), dtype=complex)
            for i in range(m - 1):                                               # (k, n) -> (k + 1, n - 1)
                n = total - ks[i]
                G[i + 1, i] = g * np.sqrt(n)
                G[i, i + 1] = -np.conj(g) * np.sqrt(n)                           # (k + 1, n - 1) -> (k, n)
            E = expm(G) if m > 1 else np.ones((1, 1), dtype=complex)
            flat = ks * nph + (total - ks)
            rows.append(np.repeat(flat, m))
            cols.append(np.tile(flat, m))
            vals.append(E.ravel())
        D = dim_e * nph
        mat = csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(D, D))
        return qt.Qobj(mat, dims=[[dim_e, nph], [dim_e, nph]])

    def electron_zero(self) -> "qt.Qobj":
        """Electron in the central (zero-loss) ladder state."""
        return qt.basis(2 * self.n_e + 1, self.n_e)

    def truncation(self, scattered: "qt.Qobj") -> dict:
        """What the cutoffs leave out of a scattered state (a ket or a density matrix of electron ⊗ photon):
        ``edge_sidebands``, the populations of the lowest and the highest level of the ladder, and ``top_fock``, that
        of the top Fock state.  Either one above ``TRUNCATION_TOL`` says that the state is that of the truncated
        model: raise ``n_electron`` or ``n_photon``."""
        diag = np.real(scattered.diag()) if scattered.isoper else np.abs(scattered.full().ravel()) ** 2
        p = np.asarray(diag, float).reshape(2 * self.n_e + 1, self.n_ph)
        return {"edge_sidebands": (float(p[0].sum()), float(p[-1].sum())), "top_fock": float(p[:, -1].sum())}

    def _warn_if_truncated(self, scattered: "qt.Qobj", photon_state: "qt.Qobj") -> None:
        t = self.truncation(scattered)
        top_in = float(np.real(photon_state.diag()[-1])) if photon_state.isoper else float(abs(photon_state.full()[-1, 0]) ** 2)
        tol = float(self.TRUNCATION_TOL)
        if max(t["edge_sidebands"]) > tol:
            warnings.warn(f"QPinemInteraction: the ladder of ±{self.n_e} sidebands is too short for this interaction: "
                          f"its edge sidebands hold {t['edge_sidebands'][0]:.1e} and {t['edge_sidebands'][1]:.1e} of "
                          f"the electron (> {tol:.0e}), so the comb is that of the truncated ladder; raise n_electron",
                          UserWarning, stacklevel=3)
        if max(t["top_fock"], top_in) > tol:
            warnings.warn(f"QPinemInteraction: the Fock space of {self.n_ph} states does not hold the light: its top "
                          f"state holds {top_in:.1e} before and {t['top_fock']:.1e} after the interaction "
                          f"(> {tol:.0e}); raise n_photon", UserWarning, stacklevel=3)

    def scatter(self, photon_state: "qt.Qobj",
                electron_state: Optional["qt.Qobj"] = None) -> "qt.Qobj":
        """Apply S to ``electron ⊗ photon``: the scattered ket for kets, and S (ρ_e ⊗ ρ_ph) S† when either state is a
        density matrix (mixed light such as ``qutip.thermal_dm``).  Warns (``UserWarning``) when an edge sideband or
        the top Fock state holds more than ``TRUNCATION_TOL`` (:meth:`truncation`)."""
        e = electron_state if electron_state is not None else self.electron_zero()
        if photon_state.isoper or e.isoper:
            rho = qt.tensor(e if e.isoper else e.proj(), photon_state if photon_state.isoper else photon_state.proj())
            out = self.S * rho * self.S.dag()
            out = out / out.tr()
        else:
            out = (self.S * qt.tensor(e, photon_state)).unit()
        self._warn_if_truncated(out, photon_state)
        return out

    def sideband_probabilities(self, photon_state: "qt.Qobj") -> np.ndarray:
        """Electron energy-comb probabilities P(k), k = −n_e..+n_e.

        For a coherent photon state |β⟩ with the effective coupling
        ``g_eff = g β`` the comb tends to the classical PINEM comb
        ``P_k = |J_k(2|g_eff|)|²`` as g → 0 at fixed g_eff — the analytic
        anchor.  At finite g it differs at order |g|², the quantum
        correction (the mean shifts to −|g|², the variance is
        |g|²(2n̄ + 1)); the cutoffs do not change that difference.
        ``photon_state`` may be a ket or a density matrix; since S
        conserves k + n, the comb depends on the photon-number
        distribution only.
        """
        out = self.scatter(photon_state)
        rho_e = out.ptrace(0)
        return np.real(np.diag(rho_e.full()))

    def electron_photon_entanglement(self, photon_state: "qt.Qobj") -> float:
        """Von Neumann entanglement entropy (bits) after scattering, for a pure photon state (a ket): the entropy
        of the electron's reduced state measures entanglement only when the joint state is pure."""
        if photon_state.isoper:
            raise ValueError("electron_photon_entanglement needs a pure photon state (a ket): for mixed light the "
                             "entropy of the electron's reduced state is not an entanglement measure")
        out = self.scatter(photon_state)
        rho_e = out.ptrace(0)
        evals = np.clip(np.real(np.linalg.eigvalsh(rho_e.full())), 0, 1)
        evals = evals[evals > 1e-14]
        return float(-np.sum(evals * np.log2(evals)))

    def heralded_photon_state(
        self, photon_state: "qt.Qobj", electron_sideband: int
    ) -> "qt.Qobj":
        """Photon state conditioned on detecting the electron at sideband k.

        The electron-heralding primitive behind free-electron cat/GKP
        generation proposals (Dahan et al., PRX 13, 031001 (2023)).
        """
        out = self.scatter(photon_state)
        proj = qt.tensor(qt.basis(2 * self.n_e + 1, self.n_e + electron_sideband).proj(), qt.qeye(self.n_ph))
        conditioned = proj * out * proj if out.isoper else proj * out
        photon = conditioned.ptrace(1)
        norm = photon.tr()
        if norm < 1e-14:
            raise ValueError("herald probability ~ 0 at this sideband")
        return photon / norm


def pinem_coupling_from_field(
    Ez_profile: np.ndarray,
    z: np.ndarray,
    omega: float,
    velocity: float,
    e_charge_over_hbar: float = 1.0,
) -> complex:
    """PINEM coupling ``g = (e/ℏω) ∫ dz′ e^{−iωz′/v} E_z(z′)``.

    ``Ez_profile`` is the amplitude of the field component along the electron's path in the convention
    ``E(z, t) = E_z(z) e^{−iωt} + c.c.`` (García de Abajo & Di Giulio, ACS Photonics 8, 945 (2021), arXiv:2010.13510):
    half the peak amplitude of the real field, ``E_z = E_0/2`` for ``E(z, t) = E_0(z) cos ωt``.  With it the
    sidebands of a classical field are ``P_k = J_k²(2|g|)``, and their edge at ``k = ±2|g|`` is the largest energy the
    real field gives a classical electron, ``e |∫ dz′ E_0(z′) cos(ωz′/v + φ)|`` at the best arrival phase φ, in units
    of ℏω.  A profile given as the peak amplitude ``E_0`` returns twice the coupling.

    Pure NumPy; the phase-matched longitudinal field integral sets the
    electron–photon coupling.  In vacuum-coupling terms ``|g_Q|² = ∫Γ(ω)dω``
    links to the EELS loss probability.
    """
    phase = np.exp(-1j * omega * z / velocity)
    return complex(
        (e_charge_over_hbar / omega) * np.trapezoid(Ez_profile * phase, z)
    )


# ---------------------------------------------------------------------------
# Lindblad ion–photoelectron decoherence
# ---------------------------------------------------------------------------

def ion_photoelectron_decoherence(
    coupling: float = 0.0,
    dephasing_rates: Sequence[float] = (0.1, 0.1),
    t_final: float = 10.0,
    n_t: int = 200,
    initial_concurrence_angle: float = np.pi / 4,
) -> dict:
    """Purity and concurrence decay of an entangled ion–photoelectron pair.

    A minimal two-qubit Lindblad model: the ion (spin–orbit doublet) and a
    two-level reduction of the photoelectron (two energy bins) start in
    ``cos θ|01⟩ + sin θ|10⟩`` and dephase locally at the given rates —
    the mechanism bounding the purities that KRAKEN reconstructs.

    Parameters
    ----------
    coupling : float
        Residual coherent ion–electron coupling (σz⊗σz strength).
    dephasing_rates : (float, float)
        Local σz dephasing rates (ion, electron).
    initial_concurrence_angle : float
        θ = π/4 gives the maximally entangled Bell-like state.

    Returns
    -------
    dict
        ``"times"``, ``"purity"``, ``"concurrence"``, ``"final_state"``.
    """
    _require_qutip()
    sz = qt.sigmaz()
    up, dn = qt.basis(2, 0), qt.basis(2, 1)
    th = initial_concurrence_angle
    psi0 = (np.cos(th) * qt.tensor(up, dn) + np.sin(th) * qt.tensor(dn, up)).unit()
    H = coupling * qt.tensor(sz, sz)
    g1, g2r = dephasing_rates
    c_ops = [
        np.sqrt(g1) * qt.tensor(sz, qt.qeye(2)),
        np.sqrt(g2r) * qt.tensor(qt.qeye(2), sz),
    ]
    times = np.linspace(0.0, t_final, n_t)
    res = qt.mesolve(H, psi0, times, c_ops=c_ops, options={"store_states": True})
    pur, conc = [], []
    for st in res.states:
        pur.append(float(np.real((st * st).tr())))
        conc.append(float(qt.concurrence(st)))
    return {
        "times": times,
        "purity": np.array(pur),
        "concurrence": np.array(conc),
        "final_state": res.states[-1],
    }


# ---------------------------------------------------------------------------
# Minimal Jaynes–Cummings harmonic-mode exchange
# ---------------------------------------------------------------------------

def jaynes_cummings_hhg_mode(
    g: float,
    detuning: float = 0.0,
    kappa: float = 0.0,
    n_max: int = 15,
    t_final: float = 20.0,
    n_t: int = 400,
) -> dict:
    """Two-level emitter exchanging excitation with one harmonic mode.

    The JC reduction used in cavity-QED discussions of harmonic buildup:
    ``H = Δ σ†σ + g(σ† a + σ a†)`` with photon loss κ; vacuum Rabi
    oscillations at 2g (Δ = κ = 0) are the analytic anchor.

    Returns
    -------
    dict
        ``"times"``, ``"excited_population"``, ``"mean_n"``.
    """
    _require_qutip()
    sm = qt.tensor(qt.destroy(2), qt.qeye(n_max))
    a = qt.tensor(qt.qeye(2), qt.destroy(n_max))
    H = detuning * sm.dag() * sm + g * (sm.dag() * a + sm * a.dag())
    # qutip convention: destroy(2)|1⟩ = |0⟩, so the excited state is
    # basis(2, 1) with sm = destroy — start excited ⊗ vacuum.
    psi0 = qt.tensor(qt.basis(2, 1), qt.basis(n_max, 0))
    c_ops = [np.sqrt(kappa) * a] if kappa > 0 else []
    times = np.linspace(0.0, t_final, n_t)
    res = qt.mesolve(H, psi0, times, c_ops=c_ops,
                     e_ops=[sm.dag() * sm, a.dag() * a])
    return {
        "times": times,
        "excited_population": np.array(res.expect[0]),
        "mean_n": np.array(res.expect[1]),
    }
