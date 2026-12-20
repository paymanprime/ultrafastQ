# SPDX-License-Identifier: MIT
"""Maxwell propagation through thick crystals (solids.maxwell_thick) with Sellmeier and Tauc-Lorentz dispersion
(solids.sellmeier). Every check is a closed form, an exact identity or a convergence check; each tolerance is stated
with its basis before the comparison."""
import numpy as np
from scipy.linalg import solve_banded

from ultrafastq.solids.materials import list_materials, material
from ultrafastq.solids.maxwell_film import C_AU, SBEMedium
from ultrafastq.solids.maxwell_thick import (
    BatchedSBEMedium,
    CompositeMedium,
    LorentzPoleMedium,
    discrete_epsilon,
    film_limit,
    grid_wavenumber,
    harmonic_steady_state,
    harmonic_vs_closed_form,
    pml_reflection,
    propagate_thick,
    slab_vs_fresnel,
)
from ultrafastq.solids.sellmeier import (
    BOHR_PER_MICRON,
    GASE_O_KATO,
    LINBO3_D_SHOJI,
    LINBO3_E_ZELMON,
    LorentzPoles,
    Sellmeier,
    TaucLorentz,
    chi2_from_d,
    fit_lorentz_poles,
    omega_from_wavelength,
    published_sellmeier,
    sellmeier_pole,
)
from ultrafastq.solids.tight_binding import rice_mele

LN = LINBO3_E_ZELMON.poles()


# ----------------------------------------------------------------------------------------------- dielectric models
def test_sellmeier_terms_are_exact_lorentz_poles():
    """B lambda^2 / (lambda^2 - C) = B w0^2 / (w0^2 - w^2) with w0 = 2 pi c / sqrt(C): the poles reproduce every
    published formula to round-off (1e-13 relative), and Kato's form A + sum B / (lambda^2 - C) maps exactly."""
    for s in published_sellmeier().values():
        lo, hi = s.wavelength_range_um
        lam = np.linspace(lo, min(hi, 20.0), 300)
        lam = lam[np.min(np.abs(lam[:, None] ** 2 - np.asarray(s.C)[None, :]), axis=1) > 1.0]   # away from the IR poles
        n2 = s.n_squared(lam)
        assert np.max(np.abs(s.poles().epsilon(omega_from_wavelength(lam)) - n2) / np.abs(n2)) < 1e-13
    lam = np.linspace(0.8, 20.0, 200)
    kato = 10.6409 + 0.3788 / (lam**2 - 0.1232) + 7090.7 / (lam**2 - 2216.3)          # Kato et al. (2013), o ray
    assert np.max(np.abs(GASE_O_KATO.n_squared(lam) / kato - 1)) < 1e-13
    assert abs(sellmeier_pole(1.0, 1.0)[0] / float(omega_from_wavelength(1.0)) - 1) < 1e-15
    assert abs(float(chi2_from_d(25.2)) - 2 * 25.2e-12 * 5.14220675e11 / (4 * np.pi)) < 1e-15
    assert LINBO3_D_SHOJI["d33"][1.064] == 25.2


def test_tauc_lorentz_closed_form_is_the_kramers_kronig_transform():
    """The closed eps_1 of Jellison and Modine (with the erratum) equals the numerical principal value of the
    Kramers-Kronig integral of eps_2 to the quadrature's accuracy (requested 1e-13; tolerance 1e-9), below, at and above
    the gap.  The parameters are illustrative, not a published set."""
    tl = TaucLorentz(A=100.0, E0=3.5, C=2.5, Eg=1.3, eps_inf=1.2)
    E = np.array([0.3, 1.0, 1.29, 1.31, 2.0, 3.5, 6.0, 12.0])
    assert np.max(np.abs(tl.epsilon1(E) - tl.epsilon1_kramers_kronig(E))) < 1e-9
    assert np.all(tl.epsilon2(np.array([0.5, 1.0, 1.3])) == 0.0) and np.all(tl.epsilon2(np.array([1.4, 3.0])) > 0)


def test_lorentz_pole_fit_recovers_poles_and_reports_its_error():
    """An exactly two-pole dielectric function is fitted back to 1e-8 with its poles to 1e-6 (an exact
    representation; least-squares tolerances 1e-12); a Tauc-Lorentz function below its gap (0.2-1.2 eV) is fitted with
    passive poles (strengths and widths non-negative), and the reported largest deviation is the deviation of the
    returned poles over the window (identity, 1e-12)."""
    true = LorentzPoles(1.5, (0.1, 0.3), (2.0, 1.0), (0.01, 0.05))
    w = np.linspace(0.02, 0.2, 120)
    fit = fit_lorentz_poles(true.epsilon(w), w, 2)
    assert fit["max_abs_error"] < 1e-8
    order = np.argsort(fit["poles"].omega0)
    for got, want in ((fit["poles"].omega0, true.omega0), (fit["poles"].strength, true.strength), (fit["poles"].gamma, true.gamma)):
        assert np.max(np.abs(np.asarray(got)[order] / np.asarray(want) - 1)) < 1e-6
    assert abs(fit["poles"].eps_inf - 1.5) < 1e-6
    tl = TaucLorentz(A=100.0, E0=3.5, C=2.5, Eg=1.3, eps_inf=1.2)
    wtl = np.linspace(0.2, 1.2, 100) / 27.211386245988
    f2 = fit_lorentz_poles(tl.epsilon, wtl, 2, n_starts=0)
    p = f2["poles"]
    assert min(p.strength) >= 0 and min(p.gamma) >= 0 and min(p.omega0) > 0
    wc = np.linspace(wtl[0], wtl[-1], 2001)
    assert abs(f2["max_abs_error"] - np.max(np.abs(p.epsilon(wc) - tl.epsilon(wc)))) < 1e-12


def test_dielectric_registry_entries():
    """The four optical-constant entries of the materials registry (kind "dielectric") build a Material without a band
    model whose meta carries the published Sellmeier set and its exact poles (identical to solids.sellmeier's, 1e-15),
    the LiNbO3 e entry with the d33 of Shoji et al.; the crystals without a published band model (GaSe, LiNbO3) and
    amorphous silicon remain absent under their bare names."""
    reg = list_materials()
    keys = {"LiNbO3:e-Sellmeier": "LiNbO3 (congruent) e", "LiNbO3:o-Sellmeier": "LiNbO3 (congruent) o",
            "GaSe:o-Sellmeier": "GaSe o", "GaSe:e-Sellmeier": "GaSe e"}
    w = omega_from_wavelength(np.array([1.0, 1.5, 2.0]))
    for name, key in keys.items():
        assert reg[name]["kind"] == "dielectric" and reg[name]["reference"]
        m = material(name)
        assert m.model is None and m.meta["kind"] == "dielectric" and isinstance(m.meta["sellmeier"], Sellmeier)
        assert m.meta["sellmeier"].reference in m.references
        assert np.max(np.abs(m.meta["poles"].epsilon(w) - published_sellmeier()[key].poles().epsilon(w))) < 1e-15
    assert material("LiNbO3:e-Sellmeier").meta["d33_pm_per_V"] == LINBO3_D_SHOJI["d33"]
    for absent in ("GaSe", "LiNbO3", "a-Si"):
        assert absent not in reg


def test_grid_dispersion_closed_forms():
    """The leapfrog pole update has eps_d(w) = eps(w) with w^2 -> (2/dt)^2 sin^2(w dt/2): second order in dt (error
    ratio 4 +- 0.5 on halving dt); in vacuum at the magic step S = 1 the grid wavenumber is w / c exactly (1e-14); and the
    grid's phase mismatch of second-harmonic generation in LiNbO3 converges to the Sellmeier one at second order."""
    w = omega_from_wavelength(np.array([0.8, 1.064, 2.0]))
    e1 = np.abs(discrete_epsilon(LN, w, 0.4) - LN.epsilon(w))
    e2 = np.abs(discrete_epsilon(LN, w, 0.2) - LN.epsilon(w))
    assert np.all(np.abs(e1 / e2 - 4) < 0.5)
    dz = 50.0
    assert np.max(np.abs(grid_wavenumber(1.0, w, dz, dz / C_AU) / (w / C_AU) - 1)) < 1e-14
    w1 = float(omega_from_wavelength(1.064))
    dk_true = 2 * w1 / C_AU * (np.sqrt(LN.epsilon(2 * w1).real) - np.sqrt(LN.epsilon(w1).real))
    errs = []
    for dz in (200.0, 100.0):
        dt = 0.5 * dz / C_AU
        dk = grid_wavenumber(discrete_epsilon(LN, 2 * w1, dt), 2 * w1, dz, dt) - 2 * grid_wavenumber(discrete_epsilon(LN, w1, dt), w1, dz, dt)
        errs.append(abs(dk / dk_true - 1))
    assert abs(errs[0] / errs[1] - 4) < 0.5


def test_harmonic_closed_form_solves_the_grid_equation():
    """The discrete Green sum of harmonic_steady_state (with the vacuum face) equals a direct frequency-domain solve of
    the grid's harmonic equation E_{n+1} - 2 E_n + E_{n-1} + 4 sin^2(Omega dt / 2) eps_d / S^2 E_n = P_n on a finite grid
    (vacuum before node 0, outgoing waves at both ends, a tapered nonlinear region), for q = 2 and 3, within 1e-11 of
    the largest amplitude (both exact; the banded solve is backward stable)."""
    S = 0.5
    for q, lam_um in ((2, 1.064), (3, 2.0)):
        w = float(omega_from_wavelength(lam_um))
        dz = 2 * np.pi * C_AU / (q * w) / float(np.sqrt(LN.epsilon(q * w).real)) / 18.0
        dt = S * dz / C_AU
        eps_q = complex(discrete_epsilon(LN, q * w, dt))
        k = grid_wavenumber(eps_q, q * w, dz, dt)
        k0 = grid_wavenumber(1.0, q * w, dz, dt)
        k1 = grid_wavenumber(discrete_epsilon(LN, w, dt), w, dz, dt)
        Mv, Nm, Nr = 40, 700, 500
        idx = np.arange(-Mv, Nm)
        prof = np.where(idx < 0, 0.0, np.cos(0.5 * np.pi * np.clip((idx - 400) / 100.0, 0, 1)) ** 2) * (idx < Nr)
        beta = 4 * np.sin(0.5 * q * w * dt) ** 2 / S**2 * np.where(idx < 0, 1.0, eps_q)
        ab = np.zeros((3, idx.size), complex)
        ab[0, 1:], ab[2, :-1], ab[1] = 1.0, 1.0, -2.0 + beta
        ab[1, 0] += np.exp(1j * k0 * dz)                                                # outgoing into the vacuum
        ab[1, -1] += np.exp(1j * k * dz)                                                # outgoing into the crystal
        E = solve_banded((1, 1), ab, prof * np.exp(1j * q * k1 * idx * dz))
        nodes = np.arange(0, Nm, 7)
        F = harmonic_steady_state(q, complex(k1), complex(k), prof[Mv:], nodes, dz, k_front=complex(k0))
        assert np.max(np.abs(F - E[Mv + nodes])) < 1e-11 * np.max(np.abs(E[Mv + nodes]))


# ------------------------------------------------------------------------------------------------------- the slab
def test_multipole_sellmeier_slab_matches_fresnel_with_second_order_convergence():
    """A 0.5 um slab of LiNbO3 (extraordinary ray, the three poles of Zelmon et al.) transmits as the closed-form
    Fabry-Perot slab with the Sellmeier dispersion at the frequencies of 1.085-2.53 um and beyond.  The grid's leading
    error is the phase |k_grid - k| d accumulated across the slab; the transmission error stays below twice it, falls at
    second order (ratio 4 +- 1 on halving dz), and the energy balance closes within 1e-4 (the E^2 flux quadrature is
    accurate to (k dz)^2 / 24 = 1e-4 at the shortest vacuum wavelength of the band on the coarse grid)."""
    errs = []
    for dz in (150.0, 75.0):
        r = slab_vs_fresnel(LINBO3_E_ZELMON, 1.5, 0.5, dz)
        assert r["n_freq"] >= 10 and r["band_um"][0] < 1.085 and r["band_um"][1] > 2.53
        assert r["error"] < 2 * r["phase_error"] and r["balance"] < 1e-4
        errs.append(r["error"])
    assert 3.0 < errs[0] / errs[1] < 5.0


def test_background_eps_inf_slab_and_semi_infinite_crystal():
    """(i) GaSe (o ray, Kato et al. 2013: two poles on the background eps_inf = 4.37, the D update) as a 1 um slab
    transmits as the closed-form slab at 2-5 um within twice the grid's phase error, with the energy balance within 1e-4;
    (ii) a semi-infinite LiNbO3 crystal (the crystal runs into the right layer): the energy entering it, the Poynting
    flux recorded inside, closes the balance at second order (ratio 4 +- 1 on halving dz)."""
    assert abs(LorentzPoleMedium(GASE_O_KATO).eps_inf - GASE_O_KATO.A) < 1e-15
    g = slab_vs_fresnel(GASE_O_KATO, 3.0, 1.0, 300.0, tau=600.0, t0=2600.0, t_end=8000.0)
    assert g["error"] < 2 * g["phase_error"] and g["balance"] < 1e-4
    w1 = float(omega_from_wavelength(1.5))

    def pulse(t):
        t = np.asarray(t, float)
        return 0.01 * np.exp(-((t - 1300.0) / 300.0) ** 2) * np.sin(w1 * (t - 1300.0))
    bal = []
    for dz in (150.0, 75.0):
        fl = propagate_thick(LorentzPoleMedium(LINBO3_E_ZELMON), pulse, 3000.0, thickness=0.5 * BOHR_PER_MICRON, dz=dz, back="medium")["fluence"]
        bal.append(abs(fl["incident"] - fl["transmitted"] - fl["reflected"] - fl["work_on_medium"]) / fl["incident"])
    assert 3.0 < bal[0] / bal[1] < 5.0


def test_pml_reflection_of_a_broadband_pulse():
    """A single-cycle pulse (spectrum 0.01-0.25 a.u.) against the 20-cell CPML (cubic grading, design reflection 1e-8):
    the reflected field stays below 1e-5 of the incident peak (the design target, -100 dB), also with the
    complex-frequency-shifted stretching (kappa_max = 2, alpha_max = 0.01), at least ten times below the first-order Mur
    end of maxwell_film on the same grid, and a 40-cell layer reflects at least four times less."""
    def single_cycle(t, t0=80.0, s=12.0):
        x = (np.asarray(t, float) - t0) / s
        return 0.01 * (-x) * np.exp(-0.5 * x * x)
    r20 = pml_reflection(single_cycle, 260.0, dz=40.0, pml_cells=20)["max_relative"]
    cfs = pml_reflection(single_cycle, 260.0, dz=40.0, pml_cells=20, pml_kappa=2.0, pml_alpha=0.01)["max_relative"]
    r40 = pml_reflection(single_cycle, 260.0, dz=40.0, pml_cells=40)["max_relative"]
    mur = pml_reflection(single_cycle, 260.0, dz=40.0, boundary="mur")["max_relative"]
    assert r20 < 1e-5 and cfs < 1e-5 and r20 < mur / 10 and r40 < r20 / 4


# ---------------------------------------------------------------------------------------------- harmonic generation
def test_second_harmonic_follows_the_phase_matching_law():
    """Second harmonic of 1.064 um in LiNbO3 (e ray, chi2 from d33 = 25.2 pm/V of Shoji et al.), plane wave, undepleted
    pump, over 3.3 coherence lengths at 41 depths.  (i) The complex amplitudes equal the grid's exact undepleted solution
    (the discrete Green function with the front face) within 1e-4 of their largest value (the budget: layer reflection
    and depletion ~1e-6, the residual approach to the steady state); (ii) the intensity follows L^2 sinc^2(Delta k L / 2)
    with the grid's Delta k within 1e-3 of its maximum (the plane-wave law's own corrections are a background (Delta k /
    4 k_2)^2 plus the free wave of the vacuum face, ((Delta k / (k_2 + k_0))^2 / 4, together ~3e-4); (iii) the harmonic
    stays below 1e-2 of the pump (undepleted)."""
    r = harmonic_vs_closed_form(2, 1.064, float(chi2_from_d(LINBO3_D_SHOJI["d33"][1.064])), 2e-5)
    assert r["exact"] < 1e-4 and r["law"] < 1e-3 and r["harmonic_over_pump"] < 1e-2


def test_third_harmonic_follows_the_phase_matching_law():
    """Third harmonic of 2.0 um in LiNbO3 (e ray; an illustrative chi3 = 0.5 a.u., no published value used) over 3.3
    coherence lengths: the same three checks and tolerances as the second harmonic."""
    r = harmonic_vs_closed_form(3, 2.0, 0.5, 1e-4)
    assert r["exact"] < 1e-4 and r["law"] < 1e-3 and r["harmonic_over_pump"] < 1e-2


def test_energy_balance_with_chi2_and_chi3():
    """A 1.5 um pulse through 0.5 um of LiNbO3 with chi2 (d33 = 25.2 pm/V) and an illustrative chi3 = 100 a.u.: the
    second harmonic carries more than 5e-4 of the transmitted energy, the balance incident = transmitted + reflected +
    work closes within 1e-4 (as for the linear slab), and the work left in the lossless medium is below 1e-4."""
    r = slab_vs_fresnel(LINBO3_E_ZELMON, 1.5, 0.5, 150.0, E0=0.005, chi2=float(chi2_from_d(25.2)), chi3=100.0)
    assert r["share_2w"] > 5e-4 and r["balance"] < 1e-4 and abs(r["work"]) < 1e-4


# ---------------------------------------------------------------- cell maxwell-thick-film-limit: the thin-film limit
def test_c11_thick_crystal_reduces_to_the_film_model():
    """Cell maxwell-thick-film-limit. A film of one node (40 bohr, L / lambda = 3e-3): (i) with maxwell_film's Mur ends
    and grid, the thick solver equals propagate_film to round-off, for the film's Lorentz medium (1e-16) and for SBE
    cells advanced as one batch against the film's node-by-node SBE (fields 1e-15 absolute against an incident 3e-3,
    currents 1e-10 relative); (ii) with the thick solver's own CPML ends, the transmitted field differs from the film's
    by the film's Mur error, measured on the vacuum runs (within 10 %)."""
    r = film_limit()
    assert r["lorentz"] < 1e-16 and r["fields"] < 1e-15 and r["currents"] < 1e-10
    assert abs(r["pml_difference"] / r["mur_error"] - 1) < 0.1


def test_batched_sbe_cells_equal_the_film_cells():
    """The batched SBE step equals maxwell_film.SBEMedium node by node (1e-14 relative), whatever the chunking (one node
    per chunk or all at once: identical to round-off), and a composite medium returns the sum of its currents."""
    rng = np.random.default_rng(7)
    sbe = dict(cell_density=1e-4, n_k=8, T2=150.0, T1=400.0, n_sub=2)
    film, one, allc = SBEMedium(rice_mele(), **sbe), BatchedSBEMedium(rice_mele(), chunk_points=8, **sbe), BatchedSBEMedium(rice_mele(), **sbe)
    for m in (film, one, allc):
        m.start(5, 0.3)
    for _ in range(25):
        E = rng.normal(scale=3e-3, size=5)
        j0, j1, j2 = film.step(E), one.step(E), allc.step(E)
        scale = np.max(np.abs(j0))
        assert np.max(np.abs(j1 - j0)) < 1e-14 * scale and np.max(np.abs(j2 - j0)) < 1e-14 * scale
    assert np.max(np.abs(one.rho - film.rho)) < 1e-14
    comp, p, s = CompositeMedium(LorentzPoleMedium(LN), BatchedSBEMedium(rice_mele(), **sbe)), LorentzPoleMedium(LN), BatchedSBEMedium(rice_mele(), **sbe)
    for m in (comp, p, s):
        m.start(3, 0.3)
    for _ in range(5):
        E = rng.normal(scale=3e-3, size=3)
        assert np.max(np.abs(comp.step(E) - (p.step(E) + s.step(E)))) < 1e-18
    assert comp.eps_inf == 1.0
