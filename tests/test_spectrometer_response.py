"""XUV spectrometer response and the recorded end."""
import numpy as np

from ultrafastq.povm import (
    SpectrometerResponse,
    ccd_quantum_efficiency,
    filter_transmission,
    grating_efficiency,
    recorded_end,
)


def test_filters_pass_their_windows_and_block_beyond_the_edges():
    assert filter_transmission("Al", 200.0, 50.0) > 0.4 and filter_transmission("Al", 200.0, 90.0) < 1e-2
    assert filter_transmission("Zr", 200.0, 120.0) > 0.3 and filter_transmission("Zr", 200.0, 40.0) < 1e-2
    assert filter_transmission("C", 100.0, 250.0) > 0.4 and filter_transmission("C", 100.0, 320.0) < 1e-2


def test_response_is_a_product_in_the_unit_interval():
    e = np.geomspace(5.0, 500.0, 200)
    r = SpectrometerResponse(filters=(("Al", 200.0),))(e)
    assert np.all((r >= 0) & (r <= 1))
    assert np.allclose(r, filter_transmission("Al", 200.0, e) * grating_efficiency(e) * ccd_quantum_efficiency(e))


def test_recorded_end_is_cut_by_a_filter_edge():
    h = np.linspace(0, 80, 8001)
    s = np.where(h < 60, 1.0, 1e-6)                    # a flat plateau to H60, then nothing
    ideal = recorded_end(h, s, dynamic_range_db=30.0)
    resp = SpectrometerResponse(filters=(("Al", 200.0),))
    al20 = recorded_end(h, s, response=resp, dynamic_range_db=20.0)
    al30 = recorded_end(h, s, response=resp, dynamic_range_db=30.0)
    assert ideal["order"] == 60.0                       # the order-60 bin [59.5, 60.5) holds plateau signal
    assert al20["order"] <= 48.0                        # the 72.7 eV edge is H46.9 at 800 nm
    assert al20["order"] < al30["order"] < ideal["order"]   # about -35 dB beyond the edge: more range, more orders
