"""The dressed transition energy of the Jaynes-Cummings model follows the branch of the Stark shift even when the
field-free gap sits on a multiphoton resonance (omega_eg = 5 omega_L). There the + and - branches are equidistant from
the field-free value at the first field, where last-bit rounding can pick either of them."""
import numpy as np

from ultrafastq.qedhhg import JaynesCummingsHHG


def _jc():
    return JaynesCummingsHHG(resonance_order=5.0, rabi=0.2, mode_orders=(3, 5), mode_couplings=(1e-3, 1e-3), fock_cutoff=4, n_cycles=8.0)


def test_on_a_resonance_the_branch_follows_the_second_order_shift():
    jc = _jc()
    assert jc.omega_eg == 5 * jc.omega_l
    f = np.array([0.02, 0.05])
    assert np.max(np.abs(jc.stark_shifted_gap(f) / jc.perturbative_gap(f) - 1)) < 1e-5


def test_the_signed_gap_is_the_folded_gap_with_its_sign():
    jc = _jc()
    f = np.array([0.02, 0.05, 0.3])
    w = jc.omega_l
    signed, folded = jc.floquet_gap_signed(f), np.mod(jc.floquet_gap_folded(f), w)
    assert np.allclose(np.minimum(np.abs(signed - folded), np.abs(signed - (w - folded))), 0.0, atol=1e-12)
    assert np.all(signed < 0.5 * w) and np.all(np.diff(signed) > 0)          # the shift is upward and grows with the field
