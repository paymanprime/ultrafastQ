"""Stochastic pump depletion of high-gain PDC (truncated Wigner, shared pump) and the transverse
modes from the pump's profile (OAM sectors, high gain)."""
import numpy as np

from ultrafastq.bsv_source.depletion_spatial import (
    depleted_pdc_shots,
    law_eberly_schmidt_number,
    spatial_modes_vs_gain,
    spatial_schmidt,
)


def test_undepleted_shots_reproduce_the_squeezed_vacuum_moments():
    r = np.array([2.5, 1.5, 0.8])
    out = depleted_pdc_shots(r, np.inf, n_shots=400000, rng=np.random.default_rng(11))
    N = out["photons"]
    se_mean = N.std() / np.sqrt(N.size)
    assert abs(out["mean_photons"] - out["undepleted_mean"]) < 4 * se_mean
    assert abs(out["g2"] / out["undepleted_g2"] - 1) < 0.02
    one = depleted_pdc_shots(np.array([1.2]), np.inf, n_shots=400000, rng=np.random.default_rng(3))
    assert abs(one["undepleted_g2"] - (3 + 1 / np.sinh(1.2) ** 2)) < 1e-12        # 3 + 1/n of single-mode BSV


def test_the_pump_pays_for_every_pair_and_depletion_saturates_the_tail():
    r = np.array([3.0, 2.0, 1.0])
    prev_mean, prev_g2 = np.inf, np.inf
    for Np in (1e5, 1e3, 3e2):
        d = depleted_pdc_shots(r, Np, n_shots=20000, rng=np.random.default_rng(2))
        assert np.max(np.abs(d["pump_left"] + 0.5 * d["photons"] - Np)) < 1e-9 * Np
        assert np.all(d["pump_left"] >= -1e-9 * Np) and d["mean_photons"] <= 2 * Np
        assert d["mean_photons"] < prev_mean and d["g2"] < prev_g2
        prev_mean, prev_g2 = d["mean_photons"], d["g2"]


def test_gaussian_kernel_gives_the_law_eberly_number():
    for w in (1.0, 3.0):
        g = spatial_schmidt(w, 50.0, 10.0, kernel="gauss", n_q=120)
        assert abs(g["schmidt_number"] / law_eberly_schmidt_number(w, 50.0, 10.0) - 1) < 0.01


def test_oam_sectors_against_a_cartesian_decomposition():
    """The Schmidt number of the exact (sinc) amplitude from the OAM sectors against the singular values of the full
    two-dimensional amplitude on a Cartesian grid (no angular decomposition): within 0.5 %."""
    w, L, kp = 3.0, 50.0, 10.0
    sec = spatial_schmidt(w, L, kp, n_q=120)["schmidt_number"]
    N, qm = 36, 6.0
    q = np.linspace(-qm, qm, N)
    QX, QY = np.meshgrid(q, q, indexing="ij")
    qx, qy = QX.ravel(), QY.ravel()
    psi = (np.exp(-((qx[:, None] + qx[None, :]) ** 2 + (qy[:, None] + qy[None, :]) ** 2) * w**2 / 4)
           * np.sinc(L * ((qx[:, None] - qx[None, :]) ** 2 + (qy[:, None] - qy[None, :]) ** 2) / (4 * kp) / np.pi))
    lam = np.linalg.svd(psi, compute_uv=False) ** 2
    lam /= lam.sum()
    assert abs(sec / (1 / np.sum(lam**2)) - 1) < 0.005


def test_transverse_modes_narrow_with_gain():
    kw = dict(n_q=24, l_max=4, n_phi=32, n_z=8)
    low = spatial_modes_vs_gain(0.02, 1.0, 50.0, 10.0, **kw)
    high = spatial_modes_vs_gain(3.0, 1.0, 50.0, 10.0, **kw)
    assert abs(low["mode_number"] / low["low_gain_schmidt_number"] - 1) < 0.01
    assert high["mode_number"] < 0.8 * low["mode_number"]


def test_exact_kernel_departs_from_law_eberly_both_ways():
    """The corrected module docstring: the exact sinc kernel has more modes than the Law-Eberly closed form for a tight
    pump and fewer for a wide one."""
    tight = spatial_schmidt(0.3, 50.0, 10.0, n_q=120)["schmidt_number"]
    wide = spatial_schmidt(8.0, 50.0, 10.0, n_q=120)["schmidt_number"]
    assert tight > 3 * law_eberly_schmidt_number(0.3, 50.0, 10.0)
    assert wide < 0.6 * law_eberly_schmidt_number(8.0, 50.0, 10.0)
