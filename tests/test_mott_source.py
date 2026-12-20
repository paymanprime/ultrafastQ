"""The driven Hubbard chain as a second-order source and its free-band limit."""
import numpy as np
import pytest

from ultrafastq.capability import UnsupportedCapability
from ultrafastq.theory import HubbardHHG, free_band_current, kernel_strength, mott_source, particle_numbers

KW = dict(n_cycles=2.0, pts_per_cycle=12)
T0, E0, OM = 0.026, 0.008, 0.0075


def test_free_limit_matches_the_band():
    m = HubbardHHG(L=6, t0=T0, U=0.0)
    assert abs(particle_numbers(m)["total"] - 6) < 1e-9
    s = mott_source(m, E0, OM, [1, 3], **KW)
    fb = free_band_current(m, E0, OM, times=s.t, **KW)
    assert np.max(np.abs(s.d_mean - fb["current"])) < 1e-10 * np.max(np.abs(fb["current"]))
    assert kernel_strength(s) < 1e-10
    assert fb["n_electrons"] == 6 and np.all(np.diff(fb["orbital_energies"]) >= -1e-12)


def test_source_protocol_and_interaction():
    s = mott_source(HubbardHHG(L=4, t0=T0, U=10 * T0), E0, OM, [1, 3], **KW)
    assert s.order == 2 and s.name == "mott" and s.meta["regime"] == "mott"
    assert abs(s.meta["U_over_bandwidth"] - 2.5) < 1e-12
    assert s.cumulants(2) is not None
    with pytest.raises(UnsupportedCapability):
        s.cumulants(3)
    band = mott_source(HubbardHHG(L=4, t0=T0, U=T0), E0, OM, [1, 3], **KW)
    assert band.meta["regime"] == "band" and band.meta["hubbard_gap_estimate"] == 0.0
    assert kernel_strength(s) > 1e-6
