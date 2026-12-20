"""Electron-ion entanglement with a light-dressed ion."""
import numpy as np

from ultrafastq.atto_interferometry import (
    channel_amplitudes,
    channel_distinguishability,
    doublet_splitting,
    envelope_area,
    ion_state,
)


def test_dressed_ion_entanglement():
    eps = np.linspace(-20, 20, 801)
    weak = channel_amplitudes(eps, rabi=0.5, n_t=2001)
    strong = channel_amplitudes(eps, rabi=8.0, n_t=2001)
    assert doublet_splitting(eps, *weak) == 0.0 and doublet_splitting(eps, *strong) > 3.0
    s_w, s_s = ion_state(eps, *weak), ion_state(eps, *strong)
    assert 0 <= s_w["entropy"] < s_s["entropy"] <= np.log(2) + 1e-9
    assert abs(np.trace(s_s["rho"]) - 1) < 1e-12
    odd = channel_amplitudes(eps, kind="odd", rabi=8.0, n_t=2001)
    assert channel_distinguishability(*odd) > channel_distinguishability(*strong)
    assert abs(envelope_area("odd")) < 1e-9 and abs(envelope_area("even") - np.sqrt(np.pi)) < 1e-6
