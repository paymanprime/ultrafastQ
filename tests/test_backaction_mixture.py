"""The joint driver-harmonic mixture with back-action, and the fixed-driver diagnostic."""
import numpy as np

from ultrafastq.qhhg.backaction_mixture import fixed_driver_validity, joint_driver_harmonic_mixture, shot_bookkeeping

IP, W = 0.5792, 0.057


def yield_fn(Y0):
    return lambda I: Y0 * (np.asarray(I, float) / 1.5e14) ** 4


def ion_fn(I):
    return 0.02 * np.minimum((np.asarray(I, float) / 1.5e14) ** 6, 50.0)


def test_bookkeeping_and_limits():
    b = shot_bookkeeping(1e12, 19, 1000, 1e8, 22.0)
    assert abs(b["balance"]) / 1e12 < 1e-15 and b["n_out"] < 1e12
    kw = dict(mean_photons=1e12, mean_intensity_wcm2=1.5e14, Ip=IP, omega=W, eta_d=0.1)
    f = joint_driver_harmonic_mixture(lambda I: 0 * np.asarray(I), lambda I: 0 * np.asarray(I), 19, coherent=True, n_atoms=0, **kw)
    assert f["depletion_fraction"] == 0 and f["shift"] == 0 and f["mean_out"] == 1e12


def test_conditioning():
    kw = dict(mean_photons=1e12, mean_intensity_wcm2=1.5e14, Ip=IP, omega=W, eta_d=0.1, n_atoms=1e8)
    c = joint_driver_harmonic_mixture(yield_fn(10.0), ion_fn, 19, coherent=True, photon_statistics="fixed", **kw)
    ek = (10.0 - np.exp(-1.0) * 10.0 * 0.9) / (1 - np.exp(-1.0))
    assert abs(c["shift"] + 19 * (ek - 10.0)) < 1e-9 and c["shift_selection"] == 0.0
    # a coherent driver's photon-number noise: the selection offsets p/q of the paid photons (p: local yield exponent)
    pw = joint_driver_harmonic_mixture(lambda I: 10.0 * (np.asarray(I, float) / 1.5e14) ** 4, ion_fn, 19, coherent=True, **kw)
    assert abs(pw["shift_selection"] / -pw["shift_paid_photons"] - 4 / 19) < 1e-6
    z = joint_driver_harmonic_mixture(lambda I: 0 * np.asarray(I, float), ion_fn, 19, coherent=True, **kw)
    assert z["shift_selection"] == 0.0 and np.isfinite(z["shift"])
    b = joint_driver_harmonic_mixture(yield_fn(1e3), ion_fn, 19, n_modes=1, **kw)
    assert b["shift"] > 0 and b["u_given_click"] > 1 and b["shift_selection"] > 1e6 * abs(b["shift_paid_photons"])


def test_fixed_driver_diagnostic():
    assert fixed_driver_validity(0.001)["verdict"] == "valid"
    assert fixed_driver_validity(0.05)["verdict"] == "marginal"
    assert fixed_driver_validity(0.5)["verdict"] == "invalid"


def test_conditioned_kittens_and_their_washout():
    from ultrafastq.qed.conditioned_mixtures import conditioned_driver_wigner, washout_curve, wigner_negativity
    from ultrafastq.qed.conditioning import conditioned_cat
    r = washout_curve(1.0, [0.0, 1.0, 3.0], n_grid=161, n_shots=61)
    assert r["negativity"][0] > 0.1 and r["negativity"][1] < 0.1 * r["negativity"][0] and r["negativity"][2] < 1e-4
    assert r["marginal_deviation"].max() < 1e-6
    x, p = np.linspace(-6, 8, 161), np.linspace(-6, 6, 161)
    W = conditioned_driver_wigner([0.0, 0.0], [1.0, 1.0], [1.0, 1.0], x, p, frame="shot")
    assert abs(wigner_negativity(W, x, p) - wigner_negativity(conditioned_cat(0, 1.0).wigner(x, p), x, p)) < 1e-12
