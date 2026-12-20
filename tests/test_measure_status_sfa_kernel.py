"""The end measure's status flags and headroom, and the windowed SFA kernel (CF)."""
import numpy as np
import pytest

from ultrafastq.semiclassical.sfa import headroom_pts_per_cycle, measured_end, sfa_dipole_response, spectrum_cutoff


def _plateau(h, end):
    return 10 ** (np.where(h <= end, 0.0, -2.0 * (h - end)) / 10)


def test_measured_end_statuses():
    h = np.linspace(0.1, 100, 2000)
    ok = measured_end(h, _plateau(h, 40.0), plateau_band=(11, 35))
    assert ok.status == "ok" and abs(ok.value - spectrum_cutoff(h, _plateau(h, 40.0), plateau_band=(11, 35))) < 1e-12
    capped = measured_end(h, _plateau(h, 200.0), plateau_band=(11, 35))
    assert capped.status == "capped" and not capped.ok
    undef = measured_end(h, _plateau(h, 40.0), plateau_band=(11, 12.5))
    assert undef.status == "undefined" and np.isnan(undef.value)


def test_headroom_rule():
    for nc in (20.0, 60.0, 200.0):
        n = headroom_pts_per_cycle(nc, minimum=0)
        assert n % 2 == 0 and n / 2 >= 1.3 * (nc + 30) and (n - 2) / 2 < 1.3 * (nc + 30)
    assert headroom_pts_per_cycle(10.0) == 200


def test_windowed_kernel_equals_the_full_kernel_for_a_window_longer_than_the_pulse():
    a = sfa_dipole_response(0.075, 0.057, 0.5, n_cycles=4, pts_per_cycle=160, depletion=True)
    b = sfa_dipole_response(0.075, 0.057, 0.5, n_cycles=4, pts_per_cycle=160, depletion=True, excursion_max=10.0, excursion_taper=1.0)
    assert np.array_equal(a["dipole"], b["dipole"])


def test_windowed_kernel_truncation_at_eight_cycles():
    E0, w = 0.075, 0.057
    nc = (0.5 + 3.17 * E0**2 / (4 * w * w)) / w
    full = sfa_dipole_response(E0, w, 0.5, n_cycles=8, pts_per_cycle=220, depletion=True)
    win = sfa_dipole_response(E0, w, 0.5, n_cycles=8, pts_per_cycle=220, depletion=True, excursion_max=3.0)
    e_f = spectrum_cutoff(full["harmonics"], full["spectrum"], plateau_band=(11, nc))
    e_w = spectrum_cutoff(win["harmonics"], win["spectrum"], plateau_band=(11, nc))
    assert abs(e_f - e_w) < 0.1


@pytest.mark.crosscheck
def test_clamp_factor_defaults_are_unchanged_and_report_end_flags():
    from ultrafastq.casestudies import clamp_factor
    r = clamp_factor(Ip=0.5, omega=0.057, n_cycles=8.0, rate_model="adk", n_samples=24)
    assert abs(r["c"] - 1.332) < 2e-3 and r["end_flags"]["headroom"] == "factor"
    assert sum(r["end_flags"]["saturation"].values()) == len(r["saturation"])
