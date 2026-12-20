# SPDX-License-Identifier: MIT
"""``dynamics.QPinemInteraction`` with mixed light: a photon density matrix is scattered as S (ρ_e ⊗ ρ_ph) S†, where the
method refused it before ("partial trace is not defined on non-square maps")."""

import warnings

import numpy as np
import pytest

qt = pytest.importorskip("qutip")

from ultrafastq.dynamics import QPinemInteraction  # noqa: E402

N_PH = 40


@pytest.fixture(scope="module")
def q():
    return QPinemInteraction(0.5, 20, N_PH)


def test_thermal_light_is_the_mixture_of_its_fock_states(q):
    th = qt.thermal_dm(N_PH, 2.0)
    P = q.sideband_probabilities(th)
    pn = np.real(np.diag(th.full()))
    with warnings.catch_warnings():
        # the identity is that of the truncated model, so it sums every Fock state of the space; the top ones are
        # not held by it, and `scatter` says so for each
        warnings.simplefilter("ignore", UserWarning)
        mix = sum(pn[n] * q.sideband_probabilities(qt.basis(N_PH, n)) for n in range(N_PH))
    with pytest.warns(UserWarning, match="raise n_photon"):
        q.sideband_probabilities(qt.basis(N_PH, N_PH - 1))
    assert abs(P.sum() - 1.0) < 1e-12
    assert np.max(np.abs(P - mix)) < 1e-12                       # linear in ρ: the Fock states' ladders, weighted


def test_the_comb_depends_on_the_photon_numbers_only(q):
    th = qt.thermal_dm(N_PH, 2.0)
    pn = np.real(np.diag(th.full()))
    ket = sum(np.sqrt(pn[n]) * qt.basis(N_PH, n) for n in range(N_PH)).unit()   # a pure state, same P(n)
    assert np.max(np.abs(q.sideband_probabilities(ket) - q.sideband_probabilities(th))) < 1e-12
    coh = qt.coherent(N_PH, 1.5)
    assert np.max(np.abs(q.sideband_probabilities(coh) - q.sideband_probabilities(qt.ket2dm(coh)))) < 1e-12


def test_heralding_and_entanglement_with_a_density_matrix(q):
    coh = qt.coherent(N_PH, 1.5)
    a, b = q.heralded_photon_state(coh, 1), q.heralded_photon_state(qt.ket2dm(coh), 1)
    assert np.max(np.abs(a.full() - b.full())) < 1e-12
    with pytest.raises(ValueError, match="pure photon state"):
        q.electron_photon_entanglement(qt.thermal_dm(N_PH, 2.0))
