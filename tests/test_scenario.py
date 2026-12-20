"""Scenarios (normalization, fingerprints, units, builders, validity rules)."""
import json
import math

import numpy as np
import pytest

from ultrafastq.scenario import (
    FWHM_PER_DURATION_SIN2,
    SPECIES,
    DetectorSpec,
    DriverSpec,
    MediumSpec,
    Scenario,
    TargetSpec,
    list_kinds,
    omega_from_wavelength_nm,
    wavelength_nm_from_omega,
)


def _bsv(**kw):
    return DriverSpec("bsv", 1.5e14, omega_au=0.057, n_cycles=8.0, params=kw)


def test_defaults_are_filled_so_equal_physics_has_equal_fingerprints():
    a = Scenario(_bsv(), TargetSpec("atom", "Ar"))
    b = Scenario(_bsv(n_modes=1, statistics="degenerate"), TargetSpec("atom", "Ar", "sfa", {"rate_model": "ppt_p", "depletion": True}))
    assert a == b and a.fingerprint() == b.fingerprint()
    assert dict(a.target.params)["rate_model"] == "ppt_p"                       # the species default is resolved and recorded
    assert dict(Scenario(_bsv(), TargetSpec("atom", "H")).target.params)["rate_model"] == "adk"
    c = Scenario(_bsv(), TargetSpec("atom", "Ar"), label="a label")             # the label is not part of the fingerprint
    assert c.fingerprint() == a.fingerprint()


def test_fingerprint_changes_with_every_physical_field():
    base = Scenario(_bsv(), TargetSpec("atom", "Ar"), MediumSpec("gas_jet", {"pressure_mbar": 10, "length_mm": 1, "waist_um": 50}),
                    DetectorSpec("homodyne", {"efficiency": 0.7}), {"cep": 0.0})
    variants = [base.with_(mean_intensity_wcm2=1.6e14), base.with_(n_cycles=9.0), base.with_(omega_au=0.0285), base.with_(cep=0.1),
                base.with_(driver_params={"n_modes": 2}), base.with_(target=TargetSpec("atom", "Ar", params={"rate_model": "adk_p"})),
                base.with_(medium=MediumSpec("gas_jet", {"pressure_mbar": 20, "length_mm": 1, "waist_um": 50})),
                base.with_(detector=DetectorSpec("homodyne", {"efficiency": 0.8})), base.with_(conditions={"cep": 0.5}),
                base.with_(medium=None), base.with_(detector=None)]
    prints = {v.fingerprint() for v in variants} | {base.fingerprint()}
    assert len(prints) == len(variants) + 1


def test_types_are_cast_and_bad_parameters_raise():
    assert _bsv(n_modes=2.0).param("n_modes") == 2 and isinstance(_bsv(n_modes=2.0).param("n_modes"), int)
    assert _bsv(n_modes=np.int64(3)).param("n_modes") == 3
    with pytest.raises(TypeError):
        _bsv(n_modes=1.5)
    with pytest.raises(ValueError):
        _bsv(n_modes=0)
    with pytest.raises(ValueError):
        _bsv(statistics="poisson")
    with pytest.raises(ValueError):
        _bsv(colour="red")                                                     # unknown parameter
    with pytest.raises(ValueError):
        DriverSpec("laser", 1e14, omega_au=0.057)                              # unknown kind
    with pytest.raises(ValueError):
        DriverSpec("coherent", 1e14)                                           # no carrier
    with pytest.raises(ValueError):
        DriverSpec("coherent", 1e14, omega_au=0.057, wavelength_nm=800)        # both carriers
    with pytest.raises(ValueError):
        DriverSpec("coherent", -1e14, omega_au=0.057)
    with pytest.raises(TypeError):
        Scenario(_bsv(), TargetSpec("atom", "Ar"), conditions={"x": object()})


def test_unit_closed_forms():
    d = DriverSpec("coherent", 1e14, wavelength_nm=800.0, n_cycles=8.0)
    assert abs(d.omega_au - 0.0569542) < 1e-6 and abs(d.wavelength - 800.0) < 1e-9
    assert abs(wavelength_nm_from_omega(0.057) - 799.3577) < 1e-3 and abs(omega_from_wavelength_nm(799.3577) - 0.057) < 1e-7
    assert abs(d.E0_au - 0.0533803) < 1e-6                                     # sqrt(1e14 / 3.50944758e16)
    assert abs(d.period_fs - 2.66851) < 1e-4                                   # lambda / c
    assert abs(d.ponderomotive_au - d.E0_au**2 / (4 * d.omega_au**2)) < 1e-15
    # the intensity FWHM of a sin^2 field envelope: numerical half maximum of sin^4
    t = np.linspace(0, 1, 2_000_001)
    above = t[np.sin(np.pi * t) ** 4 >= 0.5]
    assert abs((above[-1] - above[0]) - FWHM_PER_DURATION_SIN2) < 1e-5 and abs(FWHM_PER_DURATION_SIN2 - 0.3640567) < 1e-6
    f = DriverSpec.from_fwhm("coherent", 1e14, 25.0, wavelength_nm=800.0)
    assert abs(f.intensity_fwhm_fs - 25.0) < 1e-10


def test_json_round_trip_and_with():
    sc = Scenario(_bsv(n_modes=3), TargetSpec("atom", "Ar"), MediumSpec("gas_jet", {"pressure_mbar": 10, "length_mm": 1, "waist_um": 50}),
                  DetectorSpec("spectrometer", {"resolution_orders": 0.2}), {"delay_fs": 1.5, "tags": ["a", "b"]}, label="test")
    back = Scenario.from_json(sc.to_json())
    assert back == sc and back.fingerprint() == sc.fingerprint() and back.label == "test"
    assert json.loads(sc.to_json())["schema"] == 1
    assert sc.with_(n_cycles=10.0).driver.n_cycles == 10.0 and sc.with_(n_cycles=10.0).driver.param("n_modes") == 3
    with pytest.raises(ValueError):
        sc.with_(colour="red")


def test_builders_give_the_library_objects():
    from ultrafastq.drivers.sources import BSVDriver, CoherentDriver
    from ultrafastq.media import GasJet, TDSEAtom1D
    from ultrafastq.media.tdse3d import TDSEAtom3D
    b = Scenario(_bsv(n_modes=2, statistics="twin_beam"), TargetSpec("atom", "Ar"),
                 MediumSpec("gas_jet", {"pressure_mbar": 10, "length_mm": 1, "waist_um": 50, "position_zR": 1.0}),
                 DetectorSpec("spectrometer")).build()
    assert isinstance(b.driver, BSVDriver) and b.driver.n_modes == 2 and b.driver.statistics == "twin_beam"
    assert isinstance(b.medium, GasJet) and b.medium.Ip == SPECIES["Ar"]["Ip"] and b.medium.rate_model == "ppt_p"
    zR = math.pi * (50e-6) ** 2 / (wavelength_nm_from_omega(0.057) * 1e-9)
    assert abs(b.geometry["z_R_m"] - zR) < 1e-12 and abs(b.geometry["jet_position_m"] - zR) < 1e-12
    assert abs(b.geometry["pressure_bar"] - 0.01) < 1e-15
    assert abs(b.E0_au - math.sqrt(1.5e14 / 3.50944758e16)) < 1e-15 and b.omega_au == 0.057
    assert type(b.detector).__name__ == "SpectrometerDetector"
    assert isinstance(DriverSpec("coherent", 1e14, omega_au=0.057).build(), CoherentDriver)
    assert isinstance(TargetSpec("atom", "H", "tdse1d").build(), TDSEAtom1D)
    m3 = TargetSpec("atom", "Ar", "tdse3d").build()
    assert isinstance(m3, TDSEAtom3D) and m3.radial == "fedvr" and m3.shell == "closed" and m3.gauge == "length"
    h3 = TargetSpec("atom", "H", "tdse3d").build()
    assert h3.radial == "numerov" and h3.shell == "m0"
    from ultrafastq.measure.detectors import ClickDetector, PNRDetector
    from ultrafastq.povm.adapters import from_click_detector, from_pnr
    from ultrafastq.povm.counting import from_electron_counter
    pn = 4.0 ** np.arange(11) / np.array([math.factorial(k) for k in range(11)])
    pn = pn / pn.sum()                                                         # Poisson (mean 4) truncated at 10, normalized
    built = DetectorSpec("pnr", {"efficiency": 0.8, "resolution_sigma": 0.2, "n_max": 10}).build().probability(pn)
    direct = from_pnr(PNRDetector(efficiency=0.8, resolution_sigma=0.2), 10).probability(pn)
    assert np.allclose(built, direct, atol=0, rtol=0) and abs(np.sum(built) - np.sum(pn)) < 1e-12
    bc = DetectorSpec("click", {"efficiency": 0.6, "dark_count_prob": 0.01, "n_detectors": 4}).build().probability(pn)
    dc = from_click_detector(ClickDetector(efficiency=0.6, dark_count_prob=0.01), 4).probability(pn)
    assert np.array_equal(bc, dc)
    be = DetectorSpec("electron_counter", {"n_max": 20, "efficiency": 0.5, "multi_hit": 0.1}).build().probability(pn)
    de = from_electron_counter(20, efficiency=0.5, multi_hit=0.1).probability(pn)
    assert np.array_equal(be, de)


def test_validity_rules():
    with pytest.raises(ValueError):
        TargetSpec("atom", "Ar", "sfa", {"rate_model": "ppt_exact"})          # hydrogen-only rate
    with pytest.raises(ValueError):
        TargetSpec("atom", "H", "sfa", {"rate_model": "ppt_p"})               # p-shell rate on an s atom
    assert TargetSpec("atom", "H", "sfa", {"rate_model": "calibrated:hydrogen_800nm_8c_ppt_exact"}).param("rate_model").startswith("calibrated:")
    with pytest.raises(ValueError):
        TargetSpec("atom", "Ar", "tdse3d", {"gauge": "velocity", "radial": "numerov"})   # the velocity gauge on the Numerov grid
    assert TargetSpec("atom", "Ar", "tdse3d", {"gauge": "velocity", "radial": "numerov", "velocity_checked": True}).param("gauge") == "velocity"
    with pytest.raises(ValueError):
        TargetSpec("atom", "Kr", "tdse3d")                                     # no Tong-Lin potential
    with pytest.raises(ValueError):
        TargetSpec("atom", "Ar", "tdse1d")                                     # the 1D atom is parametrized for hydrogen
    with pytest.raises(ValueError):
        TargetSpec("atom", "Unobtainium")
    with pytest.raises(ValueError):
        DetectorSpec("homodyne", {"efficiency": 1.5})
    with pytest.raises(ValueError):
        DetectorSpec("spectrometer").build()                                   # needs the driver
    assert ("driver", "bsv") in list_kinds("driver") and ("target", "atom/tdse3d") in list_kinds("target")
