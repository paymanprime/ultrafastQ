"""Fixes from the normal-order correction runs: the positive-P route reports a diverged average instead of raising, and
the exact QED engine gives the driver's photon number (for the back-action diagnostic)."""
import numpy as np


def test_positive_p_route_reports_divergence_instead_of_raising():
    from ultrafastq.phasespace import squeezed_vacuum, squeezing_for_nbar
    from ultrafastq.qhhg.routes import run_route
    state = squeezed_vacuum(squeezing_for_nbar(1.0))

    def overflowing(alpha, beta):                     # an observable continued to complex fields that overflows
        a = np.asarray(alpha, complex).reshape(np.shape(alpha)[0], -1)
        with np.errstate(over="ignore"):
            return np.exp(800.0 * np.abs(a[:, :1]) ** 2)
    overflowing.capabilities = frozenset({"complex_field"})
    r = run_route("positive-p", overflowing, state, n=400, rng=np.random.default_rng(1))
    assert r.validity.verdict == "invalid" and not r.validity.diagnostics["standard_error_finite"][2]
    assert len(r.budget.contributions) == 0 and "diverged" in r.validity.note

    def tame(alpha, beta):
        a = np.asarray(alpha, complex).reshape(np.shape(alpha)[0], -1)
        b = np.asarray(beta, complex).reshape(a.shape)
        return (a[:, :1] * b[:, :1]).real
    tame.capabilities = frozenset({"complex_field"})
    t = run_route("positive-p", tame, state, n=4000, rng=np.random.default_rng(2))
    assert t.validity.diagnostics["finite_samples"][2] and t.validity.diagnostics["standard_error_finite"][2]
    assert len(t.budget.contributions) == 1


def test_qed_driver_photon_number_of_the_initial_state():
    """CF: the photon number of the squeezed coherent driver on the grid equals alpha0^2 + sinh^2 xi."""
    import ultrafastq.qedhhg as Q
    for a0, xi in ((1.0, 0.0), (2.0, 0.3), (4.0, 0.5)):
        qed = Q.SingleModeQED(Q.ModelAtom(Q.ElectronGrid(length=40.0, spacing=0.4)), alpha0=a0, squeezing=xi, cycles=1.0, dt=0.1)
        assert abs(qed.photon_number(qed.initial_state()) - (a0**2 + np.sinh(xi) ** 2)) < 1e-5
