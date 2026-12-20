# SPDX-License-Identifier: MIT
"""Independent-code (IC) comparisons of ultrafastQ's Fock-space, non-Gaussian and QED engines with QuTiP 5.

Each ``compare_<name>()`` computes a quantity with the library and the same quantity with QuTiP, which builds its own
operators and states and integrates the dynamics with its own solvers.  None of these comparisons repeats one of
``benchmarks/external.py:compare_qutip`` (displaced-squeezed P(n), cat-state Wigner function, cat state under loss) or
of the records_survey checks ``rabbitt_dressing_against_qutip``, ``conditioned_driver_against_qutip`` and
``dicke_cascade_against_qutip_piqs``.  The Fock-space Kerr engine (``nongaussian.bsv_mixture.kerr_component_negativity``)
is not compared: it computes the Kerr exponential and the Wigner function with QuTiP itself, so a comparison with
QuTiP would test only its Kraus loss channel, and ``kerr_bsv`` has no Fock-space engine (a mean-field map of
Husimi samples, approximate by design).

1. ``compare_photon_subtracted_added_squeezed_vacuum``: ``nongaussian.photon_subtract`` and ``photon_add`` on squeezed
   vacuum (P(n), Wigner values, ⟨n⟩, success weights, the Biswas–Agarwal closed form) against â Ŝ|0⟩ and â† Ŝ|0⟩ built
   from QuTiP operators.
2. ``compare_click_heralded_state``: ``nongaussian.herald_click``, the signal state of a two-mode Gaussian state
   conditioned on an on/off click of efficiency η.  It is compared with the click POVM 1 − (1 − η)^n̂ applied to the
   two-mode Fock state in QuTiP, followed by ``ptrace``.
3. ``compare_jc_floquet_gap``: the dressed-state (Floquet) quasi-energy gap of the driven two-level atom of
   ``qedhhg.jaynes_cummings``, folded, signed and unfolded, against ``qutip.FloquetBasis``.
4. ``compare_jc_driven_propagation``: ``JaynesCummingsHHG.propagate`` (atom plus two quantized harmonic modes under the
   classical drive, counter-rotating terms kept) against ``qutip.sesolve``.  Compared: the final state, photon numbers,
   mean fields, the excited population, the atom–light entropy and the dipole time series.
5. ``compare_hybrid_matter_field_states``: hybrid matter ⊗ field states of the ``hybrid`` core (``PINEMSource``,
   ``IonizationBackActionSource``).  The library's entanglement entropy, reduced density matrices, heralded photon
   statistics and conditioned driver are compared with QuTiP's matrix exponential followed by ``ptrace``, ``entropy_vn``
   and projection.

QuTiP runs with ``auto_tidyup`` off (``_exact``).  Its default drops sparse entries below 1e-14, which biased the
heralded ⟨n⟩ of comparison 3 by −3.1e-11 once the two-mode density matrix became sparse (N ≥ 48).  The library and
The Walrus agreed to 1e-15 throughout.

Tolerances follow from the numerics of each comparison, as stated with each function.  Where both sides use the same
Hamiltonian in the same truncated space with exact exponentials or closed forms, the agreement is at round-off and
the tolerance is 1e-10.  Where an ODE solver is involved, the solver's spread across tolerances is measured.  Where
the library uses a second-order time step, its O(dt²) error is removed by Richardson extrapolation from two step
sizes; the extrapolated value is held to 1e-9 and the observed order to 2 ± 0.05.  Where the library integrates on a
grid, its quadrature error is bounded from the state itself.  Every comparison returns the quantities it compared,
their deviations with definitions, the tolerances, the error estimates behind them, the parameters and the wall time.

The validator of the library record ``independent_codes`` runs every comparison of :data:`CHECKS`
(``benchmarks.independent``).
"""
from __future__ import annotations

import time

import numpy as np

__all__ = ["compare_photon_subtracted_added_squeezed_vacuum", "compare_click_heralded_state", "compare_jc_floquet_gap",
           "compare_jc_driven_propagation", "compare_hybrid_matter_field_states", "CHECKS"]


# ----------------------------------------------------------------------------------------------------- helpers

def _qutip():
    try:
        import qutip
        return qutip
    except ImportError:
        return None


def _exact(qt):
    """Context in which the QuTiP references run: ``auto_tidyup`` off.

    By default QuTiP drops entries below 1e-14 from sparse results.  From the two-mode dimension 48² = 2304 up,
    ``ket2dm`` returns a sparse (CSR) matrix, and the herald comparison then loses up to 2.5e-14 per entry.  Weighted
    by n, that biases the heralded ⟨n⟩ by −3.1e-11 (measured at N = 48 and 56; dense storage gives 5e-15, in
    agreement with the library and The Walrus).  Library calls run under QuTiP's default settings."""
    return qt.CoreOptions(auto_tidyup=False)


def _solver(tol: float) -> dict:
    """QuTiP solver options: a ninth-order Verner integrator at absolute and relative tolerance ``tol``.  The default
    Adams integrator stalls near 1e-8 in the state for the driven problems here (measured), which is far above the
    comparison level."""
    return {"atol": tol, "rtol": tol, "nsteps": 10**7, "method": "vern9", "store_final_state": True}


def _finish(deviations: dict, tolerance: dict, definitions: dict, t0: float, **extra) -> dict:
    """Assemble a result: pass when every deviation is within its tolerance.  Extra criteria (convergence orders)
    are passed as deviation/tolerance pairs too."""
    ratios = {k: (deviations[k] / tolerance[k] if tolerance[k] > 0 else float("inf")) for k in deviations}
    passed = all(np.isfinite(deviations[k]) and deviations[k] <= tolerance[k] for k in deviations)
    return {"available": True, "passed": bool(passed), "deviations": deviations, "tolerance": tolerance,
            "definitions": definitions, "worst_ratio": float(max(ratios.values())), **extra,
            "seconds": float(time.perf_counter() - t0)}


def _fock_wigner_radial(n: int, rho: np.ndarray) -> np.ndarray:
    """W_|n⟩ at radius ρ (vacuum variance ½): ((−1)^n/π) L_n(2ρ²) e^{−ρ²}."""
    from scipy.special import eval_laguerre
    return ((-1.0) ** n / np.pi) * eval_laguerre(n, 2 * rho**2) * np.exp(-rho**2)


def _pn_quadrature_bound(state, n_max: int, n_grid: int = 601) -> float:
    """Bound on the error of ``nongaussian.photon_number_distribution`` for ``state``.

    The library evaluates P(n) = 2π∫ W W_|n⟩ by the trapezoid rule on the square ``state._grid(n_grid)``, with
    half-width ``ext`` about ``state.origin``.  For these Gaussian-type integrands the discretization error is
    spectrally small: a 1201-point grid on the same square changes P(n) by < 1e-15 (measured).  The error is
    therefore the omitted integral outside the square, which is bounded by
    |2π∫_out W W_n| ≤ 2π · max_{z out}|W_n(z)| · ∫_out |W|.
    ``∫_out|W|`` is integrated on four boundary-aligned rectangles reaching 12 σ_max beyond the square.
    ``max|W_n|`` is taken over radii beyond the shortest distance from the phase-space origin to the edge of the
    square, where the Fock Wigner functions are centred."""
    x, _ = state._grid(n_grid)
    ext = float(x[-1] - state.origin[0])
    ox, op = (float(v) for v in state.origin)
    smax = max(float(np.sqrt(np.max(np.linalg.eigvalsh(c.sigma)))) for c in state.components)
    far = ext + 12.0 * smax
    near = np.linspace(ext, far, 401)
    full = np.linspace(-far, far, 801)
    inner = np.linspace(-ext, ext, 401)
    tail = 0.0
    for u, v in ((near, full), (-near[::-1], full), (inner, near), (inner, -near[::-1])):
        W = np.abs(state.wigner(ox + u, op + v))
        tail += float(np.trapezoid(np.trapezoid(W, v, axis=1), u))
    d = max(ext - max(abs(ox), abs(op)), 0.0)
    rho = np.linspace(d, d + 40.0, 8001)
    wmax = max(float(np.max(np.abs(_fock_wigner_radial(n, rho)))) for n in range(n_max + 1))
    return float(2 * np.pi * wmax * tail)


# ------------------------------------------------- 1. photon-subtracted and photon-added squeezed vacuum

def compare_photon_subtracted_added_squeezed_vacuum() -> dict:
    """â S|0⟩ and â† S|0⟩ for squeezed vacuum: ``nongaussian.photon_subtract`` / ``photon_add`` against QuTiP.

    Library: the output state is the squeezed single photon S|1⟩, represented as a polynomial × Gaussian in phase
    space.  The library computes its Wigner function in closed form, ⟨n⟩ from closed-form moments, P(n) for n ≤ 20
    by 601-point trapezoid quadrature of 2π∫W W_|n⟩ (``photon_number_distribution``), and the success weights
    sinh²r and cosh²r.  The Biswas–Agarwal closed form ``pssv_wigner_reference`` is compared as well.

    QuTiP: ψ = op · squeeze(N, ξ) · basis(N, 0) with op = destroy(N) or create(N), N = 140.  The success weight is
    ‖ψ‖², and ψ is normalised before P(n) = |⟨n|ψ⟩|², W = qt.wigner(ψ, x, p, g = √2) and ⟨n⟩ = expect(num) are
    taken.  The literal operator is applied, so the library's identity â S|0⟩ ∝ â† S|0⟩ ∝ S|1⟩ is tested, not
    assumed.

    Convention mapping, verified by this comparison at three squeezing angles: the library's S(r, θ) has symplectic
    R(θ/2) diag(e^r, e^{−r}) R(θ/2)ᵀ, with the anti-squeezed axis at θ/2.  QuTiP's squeeze(ξ) = exp[(ξ* â² − ξ â†²)/2]
    squeezes the quadrature at arg(ξ)/2.  Hence S_lib(r, θ) = qt.squeeze(N, −r e^{iθ}).  For the Wigner function,
    x = (â + â†)/√2 (vacuum variance ½, ħ = 1) corresponds to g = √2; QuTiP returns W[p, x] and the library W[x, p].

    Tolerances: 1e-10 for the Wigner values, ⟨n⟩ and the weights.  These are closed forms on the library side, QuTiP
    uses exact operators, and the truncation changes them by < 1e-13 between N = 140 and N = 180 (measured).  For
    P(n) the tolerance is the library's quadrature bound from ``_pn_quadrature_bound``, plus 1e-12 for summation
    round-off, plus the measured truncation change."""
    qt = _qutip()
    if qt is None:
        return {"available": False}
    from ultrafastq.nongaussian import photon_add, photon_number_distribution, photon_subtract, pssv_wigner_reference
    from ultrafastq.nongaussian.witnesses import photon_number_moments

    t0 = time.perf_counter()
    N, N_check, n_max = 140, 180, 20
    cases = [(0.6, 0.0), (0.6, 0.9), (0.85, -1.2)]
    x = np.array([-2.0, -0.7, 0.0, 0.3, 1.1, 2.4])
    p = np.array([-1.3, 0.0, 0.45, 1.6])

    def reference(kind, r, th, dim):
        with _exact(qt):
            op = qt.destroy(dim) if kind == "subtract" else qt.create(dim)
            ket = op * qt.squeeze(dim, -r * np.exp(1j * th)) * qt.basis(dim, 0)
            weight = float(ket.norm() ** 2)
            ket = ket.unit()
            return {"P": np.abs(ket.full().ravel()[:n_max + 1]) ** 2, "W": qt.wigner(ket, x, p, g=np.sqrt(2)).T,
                    "n": float(np.real(qt.expect(qt.num(dim), ket))), "weight": weight}

    dev = {"photon_number_distribution": 0.0, "wigner": 0.0, "biswas_agarwal_wigner": 0.0, "mean_photon_number": 0.0,
           "success_weight": 0.0}
    trunc, bound = 0.0, 0.0
    for r, th in cases:
        for kind in ("subtract", "add"):
            out = (photon_subtract if kind == "subtract" else photon_add)("squeezed_vacuum", r=r, theta=th)
            st = out["state"]
            ref = reference(kind, r, th, N)
            chk = reference(kind, r, th, N_check)
            trunc = max(trunc, float(np.max(np.abs(ref["P"] - chk["P"]))), float(np.max(np.abs(ref["W"] - chk["W"]))),
                        abs(ref["n"] - chk["n"]), abs(ref["weight"] - chk["weight"]))
            pn = np.asarray(photon_number_distribution(st, n_max=n_max))
            dev["photon_number_distribution"] = max(dev["photon_number_distribution"], float(np.max(np.abs(pn - ref["P"]))))
            dev["wigner"] = max(dev["wigner"], float(np.max(np.abs(st.wigner(x, p) - ref["W"]))))
            dev["biswas_agarwal_wigner"] = max(dev["biswas_agarwal_wigner"],
                                               float(np.max(np.abs(pssv_wigner_reference(x, p, r, th) - ref["W"]))))
            dev["mean_photon_number"] = max(dev["mean_photon_number"], abs(photon_number_moments(st)["mean_n"] - ref["n"]))
            dev["success_weight"] = max(dev["success_weight"], abs(float(out["success_weight"]) - ref["weight"]))
            bound = max(bound, _pn_quadrature_bound(st, n_max))   # per state: their equality is under test
    tol = {k: 1e-10 for k in dev}
    tol["photon_number_distribution"] = bound + 1e-12 + trunc
    return _finish(dev, tol, {
        "photon_number_distribution": f"max over n <= {n_max} and the six states of |P_lib(n) - P_QuTiP(n)|",
        "wigner": "max over the 6 x 4 points and the six states of |W_lib(x, p) - W_QuTiP(x, p)| (x-p measure, vacuum variance 1/2)",
        "biswas_agarwal_wigner": "the same for the library's closed form pssv_wigner_reference",
        "mean_photon_number": "max |<n>_lib - <n>_QuTiP|",
        "success_weight": "max |success_weight_lib - ||op S|0>||^2|  (sinh^2 r subtracted, cosh^2 r added)"}, t0,
        error_estimates={"qutip_truncation_140_vs_180": trunc, "library_pn_quadrature_bound": bound},
        parameters={"cases (r, theta)": cases, "operations": ["subtract", "add"], "N_qutip": N, "n_max": n_max,
                    "x": x.tolist(), "p": p.tolist(),
                    "convention": "S_lib(r, theta) = qutip.squeeze(N, -r exp(i theta)); W: qutip.wigner(g = sqrt 2).T"},
        library=["nongaussian.photon_subtract", "nongaussian.photon_add", "nongaussian.photon_number_distribution",
                 "nongaussian.witnesses.photon_number_moments", "nongaussian.pssv_wigner_reference",
                 "SumOfGaussians.wigner"])


# ------------------------------------------------------------------------ 2. click-heralded Gaussian state

def compare_click_heralded_state() -> dict:
    """Signal of a two-mode Gaussian state heralded by an on/off click of efficiency η on the idler:
    ``nongaussian.herald_click`` against QuTiP.

    Library: the input state is the vacuum, then the idler is squeezed (``squeezer_symplectic([0, r_i])``), then the
    two-mode squeezer ``two_mode_squeezer_symplectic(2, 0, 1, r)`` acts, then the signal is displaced by β.
    ``herald_click`` returns the conditioned signal [ρ_s − P₀ ρ_s|vac]/(1 − P₀), a signed sum of two Gaussians,
    with efficiency entering as loss on the idler, together with the herald probability 1 − P₀.  The comparison
    reads P(n) (n ≤ 15, grid quadrature), the Wigner function at points (closed form) and ⟨n⟩ (closed form).

    QuTiP, in a two-mode Fock space with N = 40 per mode: |0,0⟩, then squeeze(N, r_i) on the idler, then ``sesolve``
    with H = i r (â†b̂† − âb̂) over t ∈ [0, 1], which gives exp[r(â†b̂† − âb̂)], then displace(N, β) on the signal.
    The click POVM on the idler is Π = 1 − Σ_n (1 − η)^n |n⟩⟨n|; then p_click = Tr[(1 ⊗ Π)ρ] and
    ρ_s = Tr_i[(1 ⊗ Π)ρ]/p_click.

    Convention mapping, pinned by the input-covariance observable.  The library's diag(e^{−r}, e^{r}) single-mode
    squeezer is qt.squeeze(+r), i.e. its symplectics describe U†âU for the unitary U applied to the state.  In that
    convention its two-mode squeezer (x_a → cosh r x_a + sinh r x_b, p_a → cosh r p_a − sinh r p_b) is
    U = exp[r(â†b̂† − âb̂)].  The library's docstring writes exp[r(âᵢâⱼ − h.c.)], which is the inverse (r → −r): the
    sign of the cross-correlations differs.  This is a documentation discrepancy, harmless for twin-beam photon
    statistics, but it matters once displacements or phases are combined.  Wigner: g = √2, transposed.

    Tolerances: 1e-10 for the herald probability, Wigner values, ⟨n⟩ and input covariance, which are exact on both
    sides; the QuTiP truncation change from N = 40 to N = 48 is measured and < 1e-11.  For P(n) the tolerance is the
    library's quadrature bound (``_pn_quadrature_bound``).  Its 601-point square spans ±6σ of the broadest component,
    while the Fock Wigner functions for n ≤ 15 still have support there (radius √(2n + 1) ≈ 5.6).  The library
    deviation is therefore ~1e-9, from domain truncation only: a finer grid on the same square reproduces it, and
    The Walrus agrees with QuTiP to 1e-14 (measured while building this check)."""
    qt = _qutip()
    if qt is None:
        return {"available": False}
    from ultrafastq.gaussian_multimode import MultimodeGaussianState
    from ultrafastq.gaussian_multimode.core import squeezer_symplectic, two_mode_squeezer_symplectic
    from ultrafastq.nongaussian import herald_click, photon_number_distribution
    from ultrafastq.nongaussian.witnesses import photon_number_moments

    t0 = time.perf_counter()
    N, N_check, n_max = 40, 48, 15
    cases = [(0.6, 0.5 + 0.2j, 0.3, 0.7), (0.5, 0.0, 0.0, 1.0), (0.8, -0.4j, 0.0, 0.5)]
    x = np.array([-1.5, -0.4, 0.0, 0.6, 1.8])
    p = np.array([-1.1, 0.0, 0.35, 1.4])

    def library_input(r, beta, r_i):
        st = MultimodeGaussianState.vacuum(2)
        if r_i:
            st = st.apply_symplectic(squeezer_symplectic([0.0, r_i]))
        return st.apply_symplectic(two_mode_squeezer_symplectic(2, 0, 1, r)).displace([beta, 0.0])

    def reference(r, beta, r_i, eta, dim):
        with _exact(qt):
            a = qt.tensor(qt.destroy(dim), qt.qeye(dim))
            b = qt.tensor(qt.qeye(dim), qt.destroy(dim))
            psi = qt.tensor(qt.basis(dim, 0), qt.basis(dim, 0))
            if r_i:
                psi = qt.tensor(qt.qeye(dim), qt.squeeze(dim, r_i)) * psi
            psi = qt.sesolve(1j * r * (a.dag() * b.dag() - a * b), psi, [0.0, 1.0], options=_solver(1e-14)).final_state
            psi = qt.tensor(qt.displace(dim, beta), qt.qeye(dim)) * psi
            quads = [(a + a.dag()) / np.sqrt(2), -1j * (a - a.dag()) / np.sqrt(2),
                     (b + b.dag()) / np.sqrt(2), -1j * (b - b.dag()) / np.sqrt(2)]          # xpxp, as the library
            mean = np.array([qt.expect(q, psi) for q in quads]).real
            cov = (np.array([[0.5 * qt.expect(q1 * q2 + q2 * q1, psi) for q2 in quads] for q1 in quads]).real
                   - np.outer(mean, mean))
            click = qt.tensor(qt.qeye(dim), qt.qdiags([1.0 - (1.0 - eta) ** np.arange(dim)], [0]))
            num = (click * qt.ket2dm(psi)).ptrace(0)
            pc = float(np.real(num.tr()))
            rs = num / pc
            return {"p_click": pc, "P": np.real(rs.diag())[:n_max + 1], "W": qt.wigner(rs, x, p, g=np.sqrt(2)).T,
                    "n": float(np.real(qt.expect(qt.num(dim), rs))), "mean": mean, "cov": cov}

    dev = {"herald_probability": 0.0, "photon_number_distribution": 0.0, "wigner": 0.0, "mean_photon_number": 0.0,
           "input_covariance": 0.0}
    trunc, bound = 0.0, 0.0
    for r, beta, r_i, eta in cases:
        st = library_input(r, beta, r_i)
        h = herald_click(st, [0], [1], efficiency=eta)
        sig = h["state"]
        ref = reference(r, beta, r_i, eta, N)
        chk = reference(r, beta, r_i, eta, N_check)
        trunc = max(trunc, abs(ref["p_click"] - chk["p_click"]), float(np.max(np.abs(ref["P"] - chk["P"]))),
                    float(np.max(np.abs(ref["W"] - chk["W"]))), abs(ref["n"] - chk["n"]),
                    float(np.max(np.abs(ref["cov"] - chk["cov"]))))
        dev["herald_probability"] = max(dev["herald_probability"], abs(float(h["herald_probability"]) - ref["p_click"]))
        pn = np.asarray(photon_number_distribution(sig, n_max=n_max))
        dev["photon_number_distribution"] = max(dev["photon_number_distribution"], float(np.max(np.abs(pn - ref["P"]))))
        dev["wigner"] = max(dev["wigner"], float(np.max(np.abs(sig.wigner(x, p) - ref["W"]))))
        dev["mean_photon_number"] = max(dev["mean_photon_number"], abs(photon_number_moments(sig)["mean_n"] - ref["n"]))
        dev["input_covariance"] = max(dev["input_covariance"], float(np.max(np.abs(st.cov - ref["cov"]))),
                                      float(np.max(np.abs(st.mean - ref["mean"]))))
        bound = max(bound, _pn_quadrature_bound(sig, n_max))
    tol = {k: 1e-10 for k in dev}
    tol["photon_number_distribution"] = bound + 1e-12 + trunc
    return _finish(dev, tol, {
        "herald_probability": "max over the cases of |P_click,lib - Tr[(1 x Pi) rho]_QuTiP|",
        "photon_number_distribution": f"max over n <= {n_max} and the cases of |P_lib(n) - P_QuTiP(n)| of the heralded signal",
        "wigner": "max over the 5 x 4 points and the cases of |W_lib - W_QuTiP| of the heralded signal",
        "mean_photon_number": "max |<n>_lib - <n>_QuTiP| of the heralded signal",
        "input_covariance": "max |entry| of (mean, covariance)_lib - (mean, covariance)_QuTiP of the two-mode input (xpxp, vacuum 1/2)"},
        t0, error_estimates={"qutip_truncation_40_vs_48": trunc, "library_pn_quadrature_bound": bound},
        parameters={"cases (r, beta, r_idler, efficiency)": [(r, str(b), ri, e) for r, b, ri, e in cases], "N_qutip": N,
                    "n_max": n_max, "x": x.tolist(), "p": p.tolist(),
                    "convention": "library two-mode squeezer = exp[r(a^dag b^dag - a b)]; squeezer_symplectic(r) = qutip.squeeze(+r); "
                                  "click POVM 1 - (1 - eta)^n on the idler"},
        library=["nongaussian.herald_click", "nongaussian.photon_number_distribution", "nongaussian.witnesses.photon_number_moments",
                 "gaussian_multimode.MultimodeGaussianState", "gaussian_multimode.core.two_mode_squeezer_symplectic",
                 "gaussian_multimode.core.squeezer_symplectic"])


# -------------------------------------------------------------- 3. Jaynes-Cummings: dressed-state Floquet gap

def compare_jc_floquet_gap() -> dict:
    """Floquet quasi-energy gap of the driven two-level atom of ``qedhhg.JaynesCummingsHHG`` against
    ``qutip.FloquetBasis``.

    Hamiltonian, as the library writes it: H(t) = ω_eg σ̂†σ̂ − d_eg(σ̂ + σ̂†) F cos(ω_L t), with ω_eg = 1, ω_L = ω_eg/5,
    d_eg = 1 and period T = 2π/ω_L.  The library builds the one-period propagator from ``n_steps`` midpoint-frozen
    exponentials (second order in dt).  ``floquet_gap_folded`` is |Δ eigenphase|/T.  ``floquet_gap_signed`` is
    ε_e − ε_g mod ω_L, labelling the dressed state by its overlap with |e⟩.  ``stark_shifted_gap`` unfolds that gap
    by continuity from ω_eg.

    QuTiP: FloquetBasis(H, T) with H built from QuTiP's own two-level operators, where |e⟩ = basis(2, 0) and
    σ̂₋ = sigmam(), so ω_eg σ̂₊σ̂₋ − d_eg F cos(ω_L t) σ̂ₓ (σ̂ + σ̂† = σ̂ₓ in both conventions).  The gaps are basis
    independent.  ``e_quasi`` gives the folded gap |ε₁ − ε₀|.  The signed gap labels the mode with the larger
    |⟨e|f_k(0)⟩|².  The unfolded gap is the signed gap plus kω_L, with k chosen nearest the second-order
    Bloch–Siegert estimate ω_eg + (F d_eg)²/2 [1/(ω_eg − ω_L) + 1/(ω_eg + ω_L)], which is written here
    independently of the library.

    Criteria:
    * Richardson-extrapolated library value [4g(800) − g(400)]/3 against QuTiP, held to 1e-9 (ω_eg units).  Its
      O(dt⁴) remainder is 3e-11 (the (800, 1600) pair gives 2e-12, a ratio of 16).  QuTiP's quasi-energies change
      by 6e-14 between solver tolerances 1e-11 and 1e-13.
    * Observed order log₂[dev(400)/dev(800)] within 2 ± 0.05, the midpoint scheme's.
    * The deviation at the library default n_steps = 400 (~1.4e-6) is reported with the library's own estimate
      (4/3)|g(400) − g(800)|."""
    qt = _qutip()
    if qt is None:
        return {"available": False}
    from ultrafastq.qedhhg import JaynesCummingsHHG

    t0 = time.perf_counter()
    jc = JaynesCummingsHHG()
    wl, wg, d = jc.omega_l, jc.omega_eg, jc.dipole
    T = 2 * np.pi / wl
    fields = np.array([0.05, 0.12, 0.20, 0.27])
    H0 = wg * qt.sigmap() * qt.sigmam()
    D = d * qt.sigmax()

    def reference(tol):
        folded, signed = [], []
        for f in fields:
            with _exact(qt):
                H = qt.QobjEvo([H0, [-f * D, lambda t, w=wl: np.cos(w * t)]])
                fb = qt.FloquetBasis(H, T, options={k: v for k, v in _solver(tol).items() if k != "store_final_state"})
                e = np.asarray(fb.e_quasi, float)
                ie = int(np.argmax([abs(m.full().ravel()[0]) ** 2 for m in fb.mode(0.0)]))   # overlap with |e> = basis(2, 0)
            folded.append(abs(e[1] - e[0]))
            signed.append(float(np.mod(e[ie] - e[1 - ie], wl)))
        signed = np.array(signed)
        bs = wg + (fields * d) ** 2 / 2 * (1 / (wg - wl) + 1 / (wg + wl))
        return {"folded": np.array(folded), "signed": signed, "unfolded": signed + np.round((bs - signed) / wl) * wl}

    ref = reference(1e-13)
    loose = reference(1e-11)
    spread = max(float(np.max(np.abs(ref[k] - loose[k]))) for k in ref)
    lib = {n: {"folded": jc.floquet_gap_folded(fields, n_steps=n), "signed": jc.floquet_gap_signed(fields, n_steps=n),
               "unfolded": jc.stark_shifted_gap(fields, n_steps=n)} for n in (400, 800)}
    dev, est, rich, order = {}, {}, {}, {}
    for k in ("folded", "signed", "unfolded"):
        e400 = float(np.max(np.abs(lib[400][k] - ref[k])))
        e800 = float(np.max(np.abs(lib[800][k] - ref[k])))
        dev[k] = e400
        est[k] = float(np.max(np.abs(lib[400][k] - lib[800][k]))) * 4 / 3
        rich[k] = float(np.max(np.abs((4 * lib[800][k] - lib[400][k]) / 3 - ref[k])))
        order[k] = float(np.log2(e400 / e800))
    deviations = {f"{k}_gap_richardson": rich[k] for k in rich}
    deviations.update({f"{k}_gap_order_minus_2": abs(order[k] - 2.0) for k in order})
    tolerance = {k: (1e-9 if k.endswith("richardson") else 0.05) for k in deviations}
    return _finish(deviations, tolerance, {
        "<gap>_gap_richardson": "max over fields of |[4 g_lib(800) - g_lib(400)]/3 - g_QuTiP| (omega_eg units), g = folded, "
                                "signed or unfolded (stark_shifted_gap) dressed-state gap",
        "<gap>_gap_order_minus_2": "|log2(dev(400)/dev(800)) - 2|, dev(n) = max over fields of |g_lib(n) - g_QuTiP|"},
        t0, default_step_deviation=dev, default_step_error_estimate=est, observed_order=order,
        error_estimates={"qutip_floquet_spread_1e-11_vs_1e-13": spread},
        values={"fields": fields.tolist(), "qutip_unfolded_gap": ref["unfolded"].tolist(),
                "library_unfolded_gap_400": lib[400]["unfolded"].tolist()},
        parameters={"omega_eg": wg, "omega_l": wl, "dipole": d, "fields": fields.tolist(), "n_steps": [400, 800],
                    "qutip": "FloquetBasis(H, T), vern9 atol = rtol = 1e-13",
                    "convention": "QuTiP |e> = basis(2, 0), sigma_- = sigmam(); library |g> = index 0; gaps are basis independent"},
        library=["qedhhg.JaynesCummingsHHG.floquet_gap_folded", "qedhhg.JaynesCummingsHHG.floquet_gap_signed",
                 "qedhhg.JaynesCummingsHHG.stark_shifted_gap"])


# ---------------------------------------------------------- 4. Jaynes-Cummings: driven atom-cavity propagation

def compare_jc_driven_propagation() -> dict:
    """Driven two-level atom coupled to two quantized harmonic modes (orders 3 and 5): ``JaynesCummingsHHG.propagate``
    against ``qutip.sesolve``.

    Hamiltonian, as the library writes it, with counter-rotating terms kept:
    H(t) = ω_eg σ̂†σ̂ + Σ_N Nω_L â_N†â_N − Σ_N F_N d_eg (σ̂ + σ̂†)(â_N + â_N†) − d_eg(σ̂ + σ̂†) Ω_L sin²(πt/τ) cos(ω_L t),
    with τ = n_cycles · 2π/ω_L.  The initial state is the atom in |g⟩ and both modes in the vacuum.  The library
    steps with midpoint-frozen exponentials (scipy expm, second order in dt).

    QuTiP: the same H from QuTiP's own operators (tensor order atom ⊗ mode 3 ⊗ mode 5, |g⟩ = basis(2, 1),
    σ̂ = sigmam()), integrated by ``sesolve`` with vern9 at atol = rtol = 1e-14.  The dipole d_eg σ̂ₓ is recorded at
    the library's times.  The final state is reduced with ptrace for n_N, ⟨â_N⟩, P_e and entropy_vn(ρ_atom) (nats,
    matching ``joint_observables``).  State vectors are compared after mapping the library's atom index a to 1 − a.

    The library runs at its default dt₀ = 2π/(60 ω_eg), at dt₀/2 and at dt₀/4.

    Criteria:
    * Richardson-extrapolated library values [4X(dt₀/4) − X(dt₀/2)]/3 against QuTiP, held to 1e-9 absolute, for the
      final state (2-norm distance), the observables (O(1e-4 to 1e-2)) and the dipole series at the dt₀ times.  The
      QuTiP solution changes by ~2e-11 between tolerances 1e-12 and 1e-14.  The O(dt⁴) remainder, estimated from the
      convergence ratio ρ = dev(dt₀/2)/dev(dt₀/4) as |ρ − 4| dev(dt₀/2)/12, is ~1e-10.  At the coarser pair (dt₀,
      dt₀/2) the same estimate is 1.4e-9 for the state and the dipole series: the observables extrapolate to 1e-11
      there, but the state does not reach 1e-9.  That is why the finer pair is used.
    * Observed order of the final-state distance, log₂[dev(dt₀/2)/dev(dt₀/4)], within 2 ± 0.05.
    The deviations at the library default dt₀ are reported."""
    qt = _qutip()
    if qt is None:
        return {"available": False}
    from ultrafastq.qedhhg import JaynesCummingsHHG, joint_observables, mode_density_matrix, mode_observables

    t0 = time.perf_counter()
    jc = JaynesCummingsHHG(mode_orders=(3, 5), mode_couplings=(0.02, 0.02), fock_cutoff=4, n_cycles=4.0)
    m = jc.fock_cutoff + 1
    dt0 = 2 * np.pi / jc.omega_eg / 60                       # the library default
    tau = jc.duration()

    sm = qt.tensor(qt.sigmam(), qt.qeye(m), qt.qeye(m))
    modes = [qt.tensor(qt.qeye(2), qt.destroy(m), qt.qeye(m)), qt.tensor(qt.qeye(2), qt.qeye(m), qt.destroy(m))]
    sx = sm + sm.dag()
    H0 = jc.omega_eg * sm.dag() * sm
    for order, g, a in zip(jc.mode_orders, jc.mode_couplings, modes):
        H0 = H0 + order * jc.omega_l * a.dag() * a - g * sx * (a + a.dag())

    def drive(t, rabi=jc.rabi, wl=jc.omega_l):
        return -rabi * np.sin(np.pi * t / tau) ** 2 * np.cos(wl * t)
    H = qt.QobjEvo([H0, [jc.dipole * sx, drive]])
    psi0 = qt.tensor(qt.basis(2, 1), qt.basis(m, 0), qt.basis(m, 0))
    n_steps = int(round(tau / dt0))
    t_grid = np.arange(n_steps + 1) * dt0                    # the library's coarse grid

    def reference(tol):
        with _exact(qt):
            res = qt.sesolve(H, psi0, t_grid, e_ops=[jc.dipole * sx], options=_solver(tol))
            psi = res.final_state
            ra = psi.ptrace(0)
            obs = []
            for k in (1, 2):
                rk = psi.ptrace(k)
                ak = complex(qt.expect(qt.destroy(m), rk))
                obs += [float(np.real(qt.expect(qt.num(m), rk))), ak.real, ak.imag]
            obs += [float(np.real(qt.expect(qt.basis(2, 0).proj(), ra))), float(qt.entropy_vn(ra))]
            return {"state": psi.full().ravel(), "obs": np.array(obs), "dipole": np.real(np.asarray(res.expect[0]))}

    ref = reference(1e-14)
    loose = reference(1e-12)
    spread = max(float(np.linalg.norm(ref["state"] - loose["state"])), float(np.max(np.abs(ref["obs"] - loose["obs"]))),
                 float(np.max(np.abs(ref["dipole"] - loose["dipole"]))))

    def library(dt):
        out = jc.propagate(dt=dt)
        psi, shape = out["state"], out["shape"]
        obs = []
        for k in (0, 1):
            o = mode_observables(mode_density_matrix(psi, shape, k))
            obs += [o["n"], o["mean_field"].real, o["mean_field"].imag]
        obs += [float(np.sum(np.abs(psi.reshape(shape)[1]) ** 2)), joint_observables(psi, shape)["atom_light_entropy"]]
        state_q = psi.reshape(shape)[::-1].ravel()          # library atom index a (|g> = 0) -> QuTiP index 1 - a
        return {"state": state_q, "obs": np.array(obs), "dipole": out["dipole"], "t": out["t"]}

    L1, L2, L4 = library(dt0), library(dt0 / 2), library(dt0 / 4)
    if not (np.allclose(L1["t"], t_grid) and np.allclose(L2["t"][::2], t_grid) and np.allclose(L4["t"][::4], t_grid)):
        raise RuntimeError("the library's time grid is not the expected one")
    names = ["n_mode3", "re_a_mode3", "im_a_mode3", "n_mode5", "re_a_mode5", "im_a_mode5", "excited_population",
             "atom_light_entropy"]
    d1, d2, d4 = (float(np.linalg.norm(L["state"] - ref["state"])) for L in (L1, L2, L4))
    rich_obs = np.abs((4 * L4["obs"] - L2["obs"]) / 3 - ref["obs"])
    rich_dip = (4 * L4["dipole"][::4] - L2["dipole"][::2]) / 3
    ratio = d2 / d4
    deviations = {"state_richardson": float(np.linalg.norm((4 * L4["state"] - L2["state"]) / 3 - ref["state"])),
                  "observables_richardson": float(np.max(rich_obs)),
                  "dipole_series_richardson": float(np.max(np.abs(rich_dip - ref["dipole"]))),
                  "state_order_minus_2": abs(float(np.log2(ratio)) - 2.0)}
    tolerance = {"state_richardson": 1e-9, "observables_richardson": 1e-9, "dipole_series_richardson": 1e-9,
                 "state_order_minus_2": 0.05}
    return _finish(deviations, tolerance, {
        "state_richardson": "|| [4 psi_lib(dt0/4) - psi_lib(dt0/2)]/3 - psi_QuTiP ||_2 at the final time (lab frame, same "
                            "global phase)",
        "observables_richardson": "max over n_N, Re/Im <a_N> (N = 3, 5), P_e and the atom-light entropy (nats) of "
                                  "|Richardson_lib - QuTiP|",
        "dipole_series_richardson": "max over the dt0 grid of |Richardson_lib <d>(t) - QuTiP <d>(t)|",
        "state_order_minus_2": "|log2(||psi_lib(dt0/2) - psi_Q|| / ||psi_lib(dt0/4) - psi_Q||) - 2|"}, t0,
        default_step_deviation={"state": d1, "observables": dict(zip(names, np.abs(L1["obs"] - ref["obs"]).tolist())),
                                "dipole_series": float(np.max(np.abs(L1["dipole"] - ref["dipole"])))},
        observed_order={"dt0_to_dt0/2": float(np.log2(d1 / d2)), "dt0/2_to_dt0/4": float(np.log2(ratio))},
        error_estimates={"qutip_solver_spread_1e-12_vs_1e-14": spread,
                         "richardson_remainder_estimate": abs(ratio - 4.0) * d2 / 12.0,
                         "richardson_remainder_estimate_coarse_pair": abs(d1 / d2 - 4.0) * d1 / 12.0},
        values=dict(zip(names, ref["obs"].tolist())),
        parameters={"omega_eg": jc.omega_eg, "omega_l": jc.omega_l, "rabi": jc.rabi, "mode_orders": jc.mode_orders,
                    "mode_couplings": jc.mode_couplings, "fock_cutoff": jc.fock_cutoff, "n_cycles": jc.n_cycles,
                    "dt": [dt0, dt0 / 2, dt0 / 4], "qutip": "sesolve, vern9 atol = rtol = 1e-14",
                    "convention": "QuTiP |g> = basis(2, 1), sigma = sigmam(); library |g> = index 0; lab frame on both sides"},
        library=["qedhhg.JaynesCummingsHHG.propagate", "qedhhg.mode_density_matrix", "qedhhg.mode_observables",
                 "qedhhg.joint_observables"])


# ---------------------------------------------------------------------------- 5. hybrid matter-field states

def compare_hybrid_matter_field_states() -> dict:
    """Matter ⊗ field states of the ``hybrid`` core against QuTiP.  Compared: entanglement entropy, reduced density
    matrices, heralded photon statistics and the conditioned driver.

    PINEM (``PINEMSource``, electron energy ladder ⊗ photon mode, H = g b̂†⊗â + g* b̂⊗â†, unit interaction time).
    In QuTiP the ladder operator is b̂ = qdiags(1, offset 1), with b̂|k⟩ = |k − 1⟩ as in the library.  The initial
    state is |n_s⟩ ⊗ |α⟩ with qt.coherent(N, α, method = 'analytic').  That is the library's normalised truncated
    analytic coherent vector.  QuTiP's default operator method, D(α)|0⟩ in the truncated space, differs from it by
    2.3e-7 at N = 20 and α = 1.5; the difference is reported, and the matching definition is used.
    ψ = (−iH).expm() ψ₀.  Compared:
    * entanglement(state, "entropy") (bits, from Schmidt values) against entropy_vn(ptrace(ψ, 0), base = 2);
    * energy_comb (the diagonal of the reduced electron state) against the diagonal of ptrace(ψ, 0);
    * reduce_field against ptrace(ψ, 1), element by element;
    * heralded_photon_statistics(loss of one quantum) against the photon distribution and g² of
      ptrace(P ψ, 1)/p, with P = |n_s − 1⟩⟨n_s − 1| ⊗ 1.
    Ionization back-action (``IonizationBackActionSource``, {neutral, ionized} ⊗ the deviation mode of the displaced
    frame, H = g(|i⟩⟨n| + h.c.) ⊗ (1 + κx̂), x̂ = qt.position(N) = (â + â†)/√2): exp(−iHt)|n, 0⟩ in QuTiP, projected on
    |i⟩.  Compared: the ionization probability, the conditional field state (ptrace), its ⟨x̂⟩ and Var x̂ (the
    back-action displacement and squeezing), and the entanglement entropy.

    Tolerance 1e-10.  Both sides use the same Hamiltonian in the same truncated space, exponentiated exactly.  The
    library's 200 midpoint steps of a time-independent H compose to exp(−iHt), and it uses Krylov expm_multiply
    above dimension 256 and dense expm below; both paths are exercised.  The residual is round-off: ≤ 1.2e-13 in
    the state, accumulated over the 200 Krylov steps at dimension 300.  Entropies carry eigenvalue round-off times
    |ln w|, which is ≲ 1e-12."""
    qt = _qutip()
    if qt is None:
        return {"available": False}
    from ultrafastq.hybrid import (
        IonizationBackActionSource,
        PINEMSource,
        entanglement,
        heralded_photon_statistics,
        reduce_field,
    )

    t0 = time.perf_counter()
    # dimensions 260 and 300 run the library's Krylov path, 132 its dense-expm path; heralded_photon_statistics costs
    # (d_matter d_field)^4 through joint_distribution, which keeps the dimensions at a few hundred
    pinem_cases = [(0.35, 1.2, 6, 20), (0.6, None, 5, 12), (0.25 * np.exp(0.4j), 1.5, 7, 20)]
    ion_cases = [(0.05, 0.3, 30, 1.0), (0.3, 0.6, 30, 1.0)]
    dev = {"pinem_entanglement_entropy_bits": 0.0, "pinem_energy_comb": 0.0, "pinem_reduced_field_dm": 0.0,
           "pinem_heralded_distribution": 0.0, "pinem_heralded_g2": 0.0, "ion_probability": 0.0,
           "ion_conditional_field_dm": 0.0, "ion_conditional_x_mean": 0.0, "ion_conditional_x_variance": 0.0,
           "ion_entanglement_entropy_bits": 0.0}
    coherent_method_gap, values = 0.0, []

    def pinem_reference(g, alpha, ns, nf):
        with _exact(qt):
            d = 2 * ns + 1
            b = qt.qdiags([np.ones(d - 1)], [1])                          # b|k> = |k - 1>: lowers the energy index
            a = qt.destroy(nf)
            H = complex(g) * qt.tensor(b.dag(), a) + np.conj(complex(g)) * qt.tensor(b, a.dag())
            fld = qt.coherent(nf, alpha, method="analytic") if alpha else qt.basis(nf, 0)
            gap = float((qt.coherent(nf, alpha) - fld).norm()) if alpha else 0.0
            psi = (-1j * H).expm() * qt.tensor(qt.basis(d, ns), fld)
            rm, rf = psi.ptrace(0), psi.ptrace(1)
            heralded = (qt.tensor(qt.basis(d, ns - 1).proj(), qt.qeye(nf)) * psi).unit().ptrace(1)
            return {"S": float(qt.entropy_vn(rm, base=2)), "comb": np.real(rm.diag()), "rho_f": rf.full(),
                    "P_heralded": np.real(heralded.diag()), "coherent_gap": gap}

    def ion_reference(g, kappa, nf, t_end):
        with _exact(qt):
            x = qt.position(nf)
            up = qt.basis(2, 1) * qt.basis(2, 0).dag()                       # |ionized><neutral|, neutral = index 0
            H = g * qt.tensor(up + up.dag(), qt.qeye(nf) + kappa * x)
            psi = (-1j * H * t_end).expm() * qt.tensor(qt.basis(2, 0), qt.basis(nf, 0))
            c = qt.tensor(qt.basis(2, 1).proj(), qt.qeye(nf)) * psi
            rq = c.unit().ptrace(1)
            xm = float(np.real(qt.expect(x, rq)))
            return {"p": float(c.norm() ** 2), "rho_f": rq.full(), "x_mean": xm,
                    "x_var": float(np.real(qt.expect(x * x, rq))) - xm**2, "S": float(qt.entropy_vn(psi.ptrace(0), base=2)),
                    "x": x.full()}

    for g, alpha, ns, nf in pinem_cases:
        src = PINEMSource(g_quantum=g, n_sidebands=ns, n_fock=nf, field_alpha=alpha)
        st = src.exact_joint()
        ref = pinem_reference(g, alpha, ns, nf)
        coherent_method_gap = max(coherent_method_gap, ref["coherent_gap"])
        dev["pinem_entanglement_entropy_bits"] = max(dev["pinem_entanglement_entropy_bits"],
                                                     abs(float(entanglement(st, "entropy")) - ref["S"]))
        dev["pinem_energy_comb"] = max(dev["pinem_energy_comb"], float(np.max(np.abs(src.energy_comb(st) - ref["comb"]))))
        dev["pinem_reduced_field_dm"] = max(dev["pinem_reduced_field_dm"], float(np.max(np.abs(reduce_field(st) - ref["rho_f"]))))
        her = heralded_photon_statistics(st, 1, ns, nf)
        pc = ref["P_heralded"]
        n = np.arange(nf)
        g2 = float(pc @ (n * (n - 1)) / (pc @ n) ** 2)
        dev["pinem_heralded_distribution"] = max(dev["pinem_heralded_distribution"],
                                                 float(np.max(np.abs(her["conditional_distribution"] - pc))))
        dev["pinem_heralded_g2"] = max(dev["pinem_heralded_g2"], abs(float(her["heralded_g2"]) - g2))
        values.append({"source": "PINEM", "g": str(g), "alpha": alpha, "entropy_bits": ref["S"], "heralded_g2": g2,
                       "library_method": "krylov" if (2 * ns + 1) * nf > 256 else "expm"})
    for g, kappa, nf, t_end in ion_cases:
        src = IonizationBackActionSource(g_ion=g, kappa=kappa, n_fock=nf, t_end=t_end)
        st = src.exact_joint()
        cond, p = src.conditional_driver(st)
        rho_l = cond.reduced_field_dm()
        ref = ion_reference(g, kappa, nf, t_end)
        xm_l = float(np.real(np.trace(rho_l @ ref["x"])))
        vx_l = float(np.real(np.trace(rho_l @ ref["x"] @ ref["x"]))) - xm_l**2
        dev["ion_probability"] = max(dev["ion_probability"], abs(p - ref["p"]))
        dev["ion_conditional_field_dm"] = max(dev["ion_conditional_field_dm"], float(np.max(np.abs(rho_l - ref["rho_f"]))))
        dev["ion_conditional_x_mean"] = max(dev["ion_conditional_x_mean"], abs(xm_l - ref["x_mean"]))
        dev["ion_conditional_x_variance"] = max(dev["ion_conditional_x_variance"], abs(vx_l - ref["x_var"]))
        dev["ion_entanglement_entropy_bits"] = max(dev["ion_entanglement_entropy_bits"],
                                                   abs(float(entanglement(st, "entropy")) - ref["S"]))
        values.append({"source": "ionization", "g_ion": g, "kappa": kappa, "probability": ref["p"],
                       "x_mean": ref["x_mean"], "x_variance": ref["x_var"]})
    return _finish(dev, {k: 1e-10 for k in dev}, {
        "pinem_entanglement_entropy_bits": "max |S_lib - S_QuTiP| of the electron|photon cut, bits",
        "pinem_energy_comb": "max |P_lib(k) - P_QuTiP(k)| of the electron energy distribution",
        "pinem_reduced_field_dm": "max |entry| of rho_field,lib - ptrace(psi, 1)",
        "pinem_heralded_distribution": "max |P_lib(n | one quantum lost) - P_QuTiP(n | one quantum lost)|",
        "pinem_heralded_g2": "|g2_lib - g2_QuTiP| of the heralded field",
        "ion_probability": "|p_ion,lib - p_ion,QuTiP|",
        "ion_conditional_field_dm": "max |entry| of the conditional field density matrices",
        "ion_conditional_x_mean": "|<x>_lib - <x>_QuTiP| of the conditional driver (deviation quadrature, x = (a + a^dag)/sqrt 2)",
        "ion_conditional_x_variance": "|Var x_lib - Var x_QuTiP| of the conditional driver",
        "ion_entanglement_entropy_bits": "max |S_lib - S_QuTiP|, neutral/ionized | field cut, bits"}, t0,
        error_estimates={"qutip_coherent_operator_vs_analytic": coherent_method_gap}, values=values,
        parameters={"pinem_cases (g, alpha, n_sidebands, n_fock)": [(str(g), a, s, f) for g, a, s, f in pinem_cases],
                    "ion_cases (g_ion, kappa, n_fock, t_end)": ion_cases,
                    "qutip": "(-i H t).expm(), ptrace, entropy_vn(base = 2), qdiags, position, coherent(method = 'analytic')",
                    "convention": "matter (x) field ordering on both sides; ladder b|k> = |k-1>; neutral = index 0, ionized = 1"},
        library=["hybrid.PINEMSource.exact_joint", "hybrid.PINEMSource.energy_comb", "hybrid.entanglement",
                 "hybrid.reduce_field", "hybrid.heralded_photon_statistics", "hybrid.IonizationBackActionSource.exact_joint",
                 "hybrid.IonizationBackActionSource.conditional_driver", "hybrid.HybridState.reduced_field_dm",
                 "hybrid.propagate"])


# ----------------------------------------------------------------------------------------------------- CHECKS

CHECKS = [
    {"check": "photon_subtracted_and_added_squeezed_vacuum_against_qutip",
     "code": "qutip",
     "value": "worst_ratio",
     "function": "compare_photon_subtracted_added_squeezed_vacuum",
     "kind": "reference",
     "parameter_source": "independent code: QuTiP 5 (destroy/create applied to squeeze(-r e^{i theta}) |0>, Fock-space "
                         "P(n), wigner, expect)",
     "expected": "Wigner values, Biswas-Agarwal closed form, <n> and success weights within 1e-10; P(n), n <= 20, within "
                 "the library's quadrature bound (computed per state; 4.9e-12 here); 3 squeezings x {subtracted, added}",
     "observables": ["P(n), n <= 20", "W(x, p) at 24 points", "Biswas-Agarwal W(x, p)", "<n>", "success weight"],
     "justification": "The library's Wigner function, <n> and weights are closed forms, and QuTiP's exact operators at N = 140 "
                      "differ by < 1e-13 from N = 180, so agreement is at round-off and 1e-10 allows round-off headroom.  The "
                      "library's P(n) is a trapezoid quadrature on a +-6 sigma square.  Its error is the omitted integral, "
                      "bounded by 2 pi max|W_n| int_out|W|, which is evaluated for each state.  The comparison also verifies "
                      "the squeeze convention S_lib(r, theta) = qutip.squeeze(-r e^{i theta}) at three angles."},
    {"check": "click_heralded_gaussian_state_against_qutip",
     "code": "qutip",
     "value": "worst_ratio",
     "function": "compare_click_heralded_state",
     "kind": "reference",
     "parameter_source": "independent code: QuTiP 5 (two-mode Fock space: two-mode squeezing by sesolve, click POVM "
                         "1 - (1 - eta)^n, ptrace)",
     "expected": "herald probability, Wigner values, <n> and the two-mode input moments within 1e-10; P(n), n <= 15, within "
                 "the library's quadrature bound (computed per state; 6.5e-9 here); 3 cases (seeded and squeezed twin "
                 "beams, eta = 0.5-1)",
     "observables": ["herald probability", "heralded P(n), n <= 15", "heralded W(x, p) at 20 points", "heralded <n>",
                     "two-mode input mean and covariance"],
     "justification": "Both sides are exact representations of the same state, Gaussian conditioning on one side and the "
                      "Fock-space POVM on the other.  QuTiP's truncation changes the results by < 1e-11 from N = 40 to 48, so "
                      "1e-10 holds for the closed-form quantities.  The library's P(n) carries the domain truncation of its "
                      "+-6 sigma quadrature square (up to 2e-9 here), bounded per state; The Walrus agrees with QuTiP to "
                      "1e-14 on these P(n).  Finding: in the U^dag a U convention of its single-mode squeezer (= "
                      "qutip.squeeze(+r)), the library's two_mode_squeezer_symplectic implements exp[r(a^dag b^dag - a b)], "
                      "the inverse of the exp[r(a_i a_j - h.c.)] its docstring states (opposite sign of the x_a x_b "
                      "correlation)."},
    {"check": "jaynes_cummings_floquet_gap_against_qutip_floquet",
     "code": "qutip",
     "value": "worst_ratio",
     "function": "compare_jc_floquet_gap",
     "kind": "reference",
     "parameter_source": "independent code: QuTiP 5 (FloquetBasis quasi-energies and Floquet modes of the driven two-level atom)",
     "expected": "the Richardson-extrapolated (400, 800 steps) folded, signed and unfolded dressed gaps within 1e-9 "
                 "omega_eg at F = 0.05-0.27, and the observed convergence order 2 +- 0.05; the default 400-step error "
                 "(~1.4e-6) is reported",
     "observables": ["folded quasi-energy gap", "signed gap eps_e - eps_g mod omega_L", "Stark-shifted (unfolded) gap"],
     "justification": "The library's one-period propagator is a second-order midpoint product, so its error is C dt^2.  "
                      "Richardson extrapolation removes that term and leaves O(dt^4) ~ 3e-11.  QuTiP's quasi-energies change "
                      "by 6e-14 between solver tolerances 1e-11 and 1e-13.  The tolerance of 1e-9 therefore has 30x headroom.  "
                      "A wrong Hamiltonian would be off by >= 1e-3 (dropping the counter-rotating terms shifts the gap by "
                      "1e-3 to 3e-2 here) and a wrong branch by omega_L = 0.2.  The order test confirms that the "
                      "default-step deviation is the scheme's discretization error and nothing else."},
    {"check": "jaynes_cummings_driven_cavity_against_qutip_sesolve",
     "code": "qutip",
     "value": "worst_ratio",
     "function": "compare_jc_driven_propagation",
     "kind": "reference",
     "parameter_source": "independent code: QuTiP 5 (sesolve of the driven atom with two quantized harmonic modes, ptrace, "
                         "entropy_vn)",
     "expected": "the Richardson-extrapolated (dt0/2, dt0/4) final state, photon numbers, mean fields, excited "
                 "population, atom-light entropy and dipole series within 1e-9, and the observed order 2 +- 0.05; the "
                 "deviations at the library default dt0 = 2 pi/60 are reported",
     "observables": ["final atom-photon state", "n_3, n_5", "<a_3>, <a_5>", "P_e", "atom-light entropy", "dipole <d>(t)"],
     "justification": "Both sides use the same Hamiltonian in the same truncated space, so the only differences are the "
                      "library's O(dt^2) midpoint error, which extrapolation removes, and the ODE error of QuTiP's vern9 "
                      "(spread ~2e-11 between tolerances 1e-12 and 1e-14).  The O(dt^4) remainder estimated from the "
                      "convergence ratio is ~1e-10 for the (dt0/2, dt0/4) pair, so 1e-9 is ~10x the combined estimate.  For "
                      "the (dt0, dt0/2) pair the estimate is 1.4e-9, which is why that pair is not used for the state.  "
                      "QuTiP's default Adams integrator stalls at ~1e-8 here and is not used."},
    {"check": "hybrid_matter_field_states_against_qutip",
     "code": "qutip",
     "value": "worst_ratio",
     "function": "compare_hybrid_matter_field_states",
     "kind": "reference",
     "parameter_source": "independent code: QuTiP 5 (matrix exponential of the matter-field Hamiltonian, ptrace, "
                         "entropy_vn, projection)",
     "expected": "entanglement entropies, reduced density matrices, energy comb, heralded photon statistics, ionization "
                 "probability and conditional driver moments within 1e-10 (3 PINEM and 2 back-action cases)",
     "observables": ["entanglement entropy (bits)", "electron energy comb", "reduced field density matrix",
                     "heralded P(n) and g2", "ionization probability", "conditional field density matrix, <x>, Var x"],
     "justification": "The Hamiltonian, truncation and initial state are the same on both sides and both exponentiate exactly.  "
                      "The library composes 200 steps of a time-independent H, by Krylov or dense expm, and QuTiP uses "
                      "expm, so the residual is round-off (<= 1.2e-13 in the state on the Krylov path, <= 1e-12 in the "
                      "entropies).  1e-10 leaves ~100x headroom."},
]

