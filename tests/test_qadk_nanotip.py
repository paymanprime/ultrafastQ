"""Quantum-ADK ionization, multiphoton boosts and nanotip post-selection."""

import numpy as np
import pytest

from ultrafastq.applications import (
    NanotipMedium,
    cutoff_energy_scaling,
    edge_sharpness,
    postselected_spectra,
    spectrum_cutoff_energy,
)
from ultrafastq.drivers import BSVDriver, CoherentDriver, ThermalDriver
from ultrafastq.semiclassical import (
    infer_intensity_from_boost,
    infer_nonlinearity_from_boost,
    ionization_conditioned_state,
    keldysh_parameter,
    multiphoton_boost,
    qadk_rate,
)
from ultrafastq.utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au

IP_NA = 5.139 / 27.211386


def test_multiphoton_closed_forms_and_inference():
    assert np.allclose([multiphoton_boost(BSVDriver(1), n)["boost"] for n in (2, 3, 4)], [3, 15, 105])
    assert np.isclose(multiphoton_boost(ThermalDriver(), 4)["boost"], 24.0) and np.isclose(multiphoton_boost(BSVDriver(4), 5)["boost"], 22.5)
    assert multiphoton_boost(BSVDriver(4), 5)["route"].startswith("closed form")
    inf = infer_nonlinearity_from_boost(BSVDriver(4), 23.7)
    assert inf["bracketed"] and 4.9 < inf["n_photons"] < 5.2
    assert not infer_nonlinearity_from_boost(BSVDriver(4), 1e12)["bracketed"]                     # beyond the n ≤ 12 range


def test_tunnelling_boost_ordering_intensity_dependence_and_conditioning():
    E0 = intensity_wcm2_to_E0_au(1e11)
    b = {k: qadk_rate(d, E0, IP_NA)["I_eff_over_I_mean"] for k, d in (("coh", CoherentDriver()), ("m4", BSVDriver(4)), ("th", ThermalDriver()), ("m1", BSVDriver(1)))}
    assert abs(b["coh"] - 1) < 0.01 and b["coh"] < b["m4"] < b["th"] < b["m1"]
    assert qadk_rate(BSVDriver(1), intensity_wcm2_to_E0_au(1e13), IP_NA)["I_eff_over_I_mean"] < b["m1"]
    inf = infer_intensity_from_boost(BSVDriver(1), 5.0, IP_NA)
    assert inf["bracketed"] and 1e9 < inf["intensity_wcm2"] < 1e14
    c = ionization_conditioned_state(BSVDriver(4), intensity_wcm2_to_E0_au(3e10), IP_NA, p_ion_scale=1e3)
    assert c["conditioned_over_mean_intensity"] > 3 and 0 < c["mutual_information_over_H_ion"] < 1
    assert np.isclose(keldysh_parameter(intensity_wcm2_to_E0_au(1e14), wavelength_nm_to_omega_au(800.0), 0.5), 1.067, atol=0.01)   # argon at 1e14, 800 nm


def test_nanotip_postselection_and_cutoffs():
    w = wavelength_nm_to_omega_au(1600.0)
    tip = NanotipMedium(4.5, enhancement=10.0)
    E0 = intensity_wcm2_to_E0_au(2e11)
    en = np.linspace(0.005, 4.0, 300)
    coh = tip.spectrum(E0, w, en, n_cycles=4, pts_per_cycle=60)
    assert abs(spectrum_cutoff_energy(en, coh["spectrum"]) / coh["cutoff_classical"] - 1) < 0.15         # coherent cutoff at 10 U_p + 0.54 I_p
    ps = postselected_spectra(BSVDriver(1), tip, E0, w, en, n_samples=12, n_cycles=4, pts_per_cycle=60)
    bins = [b for b in ps["bins"] if b["cutoff_classical"] < 0.9 * en[-1]]
    cuts = [spectrum_cutoff_energy(en, b["spectrum"], fraction_of_max=0.05) for b in bins]            # the experiment's 5 %-cut-off
    assert len(cuts) >= 3 and all(a < b for a, b in zip(cuts, cuts[1:]))
    assert all(abs(c / b["cutoff_classical"] - 1) < 0.35 for c, b in zip(cuts[1:], bins[1:]))          # bins recover their classical cutoff
    assert edge_sharpness(en, coh["spectrum"]) > edge_sharpness(en, ps["shot_averaged"])
    sc = cutoff_energy_scaling(CoherentDriver(), tip, [E0 * f for f in (0.7, 1.0, 1.4)], w, en, n_samples=1, n_cycles=4, pts_per_cycle=60)
    assert 0.7 < sc["exponent_coherent"] < 1.05                                                        # cutoff ∝ U_p ∝ pulse energy (offset by I_p)


def test_nanotip_counts_the_emission_of_a_shot_once():
    """The number of electrons of a shot is its tunnelling weight: the direct shape has unit integral over the energy
    grid, so the yield grows with the local field as the weight does (logarithmic slope 2 kappa^3/3E - 1 = 4.3 at the
    record's field, within 0.4 with the plateau), not as the weight times the SFA's own probability. The local field
    over the barrier-suppression field of the work function is returned (3.5 here: the weight is extrapolated)."""
    w = wavelength_nm_to_omega_au(1600.0)
    tip = NanotipMedium(4.5, enhancement=10.0)
    en = np.linspace(0.01, 6.0, 600)
    rows = [tip.spectrum(intensity_wcm2_to_E0_au(i), w, en) for i in (1e11, 1.5e11, 2e11, 3e11, 4e11)]
    for r in rows:
        assert abs(np.trapezoid(r["direct"], en) / r["weight"] - 1) < 1e-12
    ln_e = np.log([r["E_local"] for r in rows])
    slope = np.polyfit(ln_e, np.log([np.trapezoid(r["spectrum"], en) for r in rows]), 1)[0]
    slope_w = np.polyfit(ln_e, np.log([r["weight"] for r in rows]), 1)[0]
    kappa = np.sqrt(2 * tip.Ip)
    assert abs(slope_w - (2 * kappa**3 / (3 * rows[2]["E_local"]) - 1)) < 0.2 and abs(slope - slope_w) < 0.4
    assert rows[2]["E_local_over_bsi"] == pytest.approx(rows[2]["E_local"] / (tip.Ip**2 / 4)) and 3.4 < rows[2]["E_local_over_bsi"] < 3.6


def test_nanotip_cutoff_scaling_uses_the_papers_cutoff_and_flags_the_tail():
    """(2025) fit the 5 %-cut-off of the shot-averaged spectra against the mean pulse energy (0.65 +- 0.2), while their
    post-selected cutoffs scale linearly. The shot average is a tail average: an energy grid that ends below its cutoff
    is flagged (every cut-off sits at the top of a grid that ends at 54 eV, and the fitted exponent is zero); on a grid
    that holds it, with 128 nodes, the shot-averaged exponent is sub-linear and the coherent one close to linear."""
    import warnings

    import pytest
    w = wavelength_nm_to_omega_au(1600.0)
    tip = NanotipMedium(4.5, enhancement=10.0)
    E0 = intensity_wcm2_to_E0_au(2e11)
    with pytest.warns(UserWarning, match="not a measurement"):
        bad = cutoff_energy_scaling(BSVDriver(1), tip, [E0 * f for f in (0.7, 1.0, 1.4)], w, np.linspace(0.005, 2.0, 200), n_samples=12,
                                    n_cycles=4, pts_per_cycle=60)
    assert not bad["valid"] and all(r["at_grid_top"] for r in bad["rows"]) and abs(bad["exponent"]) < 0.05
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        good = cutoff_energy_scaling(BSVDriver(1), tip, [E0 * f for f in (0.8, 1.0, 1.25)], w, np.linspace(0.005, 16.0, 800), n_samples=128,
                                     n_cycles=4, pts_per_cycle=60)
    assert good["valid"] and good["valid_coherent"] and 0.45 < good["exponent"] < 0.7 < 0.85 < good["exponent_coherent"] < 1.05
    e = np.linspace(0.0, 1.0, 11)
    assert spectrum_cutoff_energy(e, np.exp(-10 * e), fraction_of_max=0.05) == 0.2        # exp(-2) > 0.05 > exp(-3) = 0.0498
