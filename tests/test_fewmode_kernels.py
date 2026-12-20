"""The compiled complex-field kernel, the absorber mask on any box, and adaptive Fock truncation."""
import numpy as np
import pytest


def test_compiled_complex_kernel_equals_the_numpy_loop():
    pytest.importorskip("numba")
    from ultrafastq.semiclassical.sfa_complex import sfa_dipole_complex
    w, nc = 0.057, 4.0
    T = nc * 2 * np.pi / w

    def env(t):
        return np.sin(np.pi * np.asarray(t) / T) ** 2
    a, b = 2.4 + 0.3j, 2.2 - 0.6j

    def f(t):
        return 0.01 * env(t) * (a * np.exp(-1j * w * t) + b * np.exp(1j * w * t))

    def fp(t):
        return 0.01 * env(t) * (np.conj(b) * np.exp(-1j * w * t) + np.conj(a) * np.exp(1j * w * t))
    rn = sfa_dipole_complex(f, fp, w, 0.5, n_cycles=nc, pts_per_cycle=120, backend="numpy")
    rb = sfa_dipole_complex(f, fp, w, 0.5, n_cycles=nc, pts_per_cycle=120, backend="numba")
    assert np.max(np.abs(rb["dipole"] - rn["dipole"])) / np.max(np.abs(rn["dipole"])) < 1e-12


def test_absorber_mask_is_finite_when_the_box_is_not_a_multiple_of_the_spacing():
    import ultrafastq.qedhhg as Q
    for L, sp in ((40.0, 0.3), (60.0, 0.15), (50.0, 0.35)):
        m = Q.ModelAtom(Q.ElectronGrid(length=L, spacing=sp), absorber_width=8.0).mask()
        assert np.all(np.isfinite(m)) and m.max() == 1.0 and m.min() >= 0.0


def test_fock_tail_weights():
    from ultrafastq.qedhhg import fock_tail_weights
    phot = np.zeros((3, 3), complex)
    phot[0, 0], phot[2, 1], phot[1, 2] = np.sqrt(0.9), np.sqrt(0.06), np.sqrt(0.04)
    t1, t2 = fock_tail_weights(phot)
    assert t1 == pytest.approx(0.06) and t2 == pytest.approx(0.04)


@pytest.mark.crosscheck
def test_adaptive_fock_cutoff_on_a_reduced_reference_problem():
    """The tail falls with the cutoff; R is undefined below two quanta; with a 1 % tolerance confirmed twice R needs
    more quanta than the tail weight alone."""
    from ultrafastq.qedhhg import adaptive_fock_cutoff
    kw = dict(box=40.0, absorber=8.0, spacing=0.3, cycles=1.0, dt=0.05)
    res, cert = adaptive_fock_cutoff(tail_weight=1e-6, start=1, max_cutoff=4, **kw)
    assert np.isnan(res["history"][0][2]) and cert.converged and res["cutoff"] == 2
    res2, cert2 = adaptive_fock_cutoff(tail_weight=1e-8, observable_tolerance=0.01, start=2, max_cutoff=6, **kw)
    tails = [h[1] for h in res2["history"]]
    assert all(b < a for a, b in zip(tails, tails[1:])) and res2["cutoff"] > 2
