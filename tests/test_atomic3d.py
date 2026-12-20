# SPDX-License-Identifier: MIT
"""The connected dipole kernel of the 3D atom as an emission source.

Tolerances: exact equality where two routes perform the same floating-point operations (the solver's compiled kernels,
independent members of one stack); 1e-12 relative for one run of about 1,100 steps and 1e-11 for two runs where the
routes differ in the order of operations (round-off, n x 10 eps); against a dense eigendecomposition the bound
10 eps [n (1 + h E_max/4) + tau E_max] relative to the sum rule (n Crank-Nicolson steps h, whose condition number is
1 + h E_max/4, and the Weyl bound eps E_max on every eigenvalue over the span tau, E_max the spectral radius of the
grid's Hamiltonian); -1e-10 times the largest eigenvalue for the smallest eigenvalue of a kernel of n_src <= 20 source
times (n_src x n_steps x 10 eps).  The mode moments of two routes are compared on their Cauchy-Schwarz scale
X = g^2 (sum_k |P_qk|)^2 max K(t, t) (|N|, |M| <= X), within 1e-11 X (two runs)."""
import numpy as np
import pytest

from ultrafastq.sources.atomic3d import (
    StackPropagator,
    dipole_kernel_3d,
    field_free_photon_numbers,
    kernel_budget_3d,
    mode_moments_3d,
    run_stack,
    sum_over_states_kernel,
    tdse3d_source,
)
from ultrafastq.tdse3d.propagate import HAVE_NUMBA
from ultrafastq.tdse3d.pulses import LibraryPulse
from ultrafastq.tdse3d.solver import TDSE3D
from ultrafastq.tdse3d.states import bound_states

PULSE = LibraryPulse(0.1, 0.114, 1)                 # one cycle of 400 nm, 3.5e14 W/cm^2


def _rel(a, b):
    return float(np.max(np.abs(np.asarray(a) - np.asarray(b))) / np.max(np.abs(b)))


def _eig_bound(kd, ref):
    """10 eps [n (1 + h E_max/4) + tau E_max] for the n steps and the span tau of a kernel run (module docstring)."""
    n, h, E = kd["n_sub"] * (kd["t_full"].size - 1), kd["dt"], ref["spectral_radius"]
    return 10 * np.finfo(float).eps * (n * (1 + h * E / 4) + (kd["t_full"][-1] - kd["t_full"][0]) * E)


@pytest.fixture(scope="module")
def driven():
    """Hydrogen on a small grid whose absorber removes 2.5 % of the norm during the pulse; the kernel with a source
    time every 3 of the 40 samples (n_t - 1 = 39 = 3 x 13)."""
    s = TDSE3D(l_max=8, dr=0.2, r_abs=20.0, width=15.0, n_bound=3, l_bound=2)
    run = s.run(PULSE, dt=0.05, pts_per_cycle=40)
    kd = dipole_kernel_3d(s, PULSE, run["t"], stride=3, dt=0.05)
    ka = dipole_kernel_3d(s, PULSE, run["t"], stride=13, dt=0.05, operator="acceleration")
    return s, run, kd, ka


def test_one_state_of_the_stack_is_the_solver_and_members_are_independent(driven):
    s, run, _, _ = driven
    psi = np.zeros((len(s.l_values), s.grid.n), complex)
    psi[0] = s.phi_init
    one = run_stack(s, psi, PULSE, run["t"], dt=0.05)
    for key in ("dipole", "acceleration", "norm", "phi"):
        assert _rel(one[key][0], run[key]) <= 1e-12
        if one["backend"] == "numba":                              # the solver's kernels, operation for operation
            assert np.array_equal(one[key][0], run[key])
    _, s_states = bound_states(s.grid, s.potential, 0, k=2)
    _, p_states = bound_states(s.grid, s.potential, 1, k=1)
    stack = np.zeros((3, len(s.l_values), s.grid.n), complex)
    stack[0, 0], stack[1, 0], stack[2, 1] = s_states[0], s_states[1], p_states[0]
    together = run_stack(s, stack, PULSE, run["t"], dt=0.05)
    for i in range(3):
        alone = run_stack(s, stack[i], PULSE, run["t"], dt=0.05)
        for key in ("phi", "dipole"):
            assert _rel(together[key][i], alone[key][0]) <= 1e-12
            if together["backend"] == "numba":                     # one compiled kernel per row, whatever the stack
                assert np.array_equal(together[key][i], alone[key][0])


def test_kernel_mean_is_the_solver_dipole_and_acceleration(driven):
    _, run, kd, ka = driven
    assert _rel(kd["mean_full"], run["dipole"]) <= 1e-12 and _rel(ka["mean_full"], run["acceleration"]) <= 1e-12
    assert np.max(np.abs(kd["norm"] - run["norm"])) <= 1e-12
    if kd["backend"] == "numba":
        assert np.array_equal(kd["mean_full"], run["dipole"]) and np.array_equal(ka["mean_full"], run["acceleration"])
    assert np.array_equal(kd["t"], run["t"][::3]) and np.array_equal(kd["mean"], kd["mean_full"][::3])


@pytest.mark.parametrize("operator", ["dipole", "acceleration"])
def test_field_free_kernel_is_the_sum_over_states(operator):
    """K(t, t') = sum_n |<n|O|0>|^2 exp(-i (w_n - w_0)(t - t')), w = (4/h) arctan(h E/4), over the eigenstates of the
    same discretized Hamiltonian; the mean vanishes identically (the state stays in l = 0)."""
    s = TDSE3D(l_max=2, dr=0.2, r_abs=30.0, width=10.0, imag_ampl=0.0, n_bound=2, l_bound=1)
    t = np.linspace(0.0, 20.0, 101)
    psi0 = sum_over_states_kernel(s, t[:2], operator=operator)["psi0"]
    kd = dipole_kernel_3d(s, np.zeros_like(t), t, stride=5, dt=0.05, operator=operator, psi0=psi0)
    ref = sum_over_states_kernel(s, kd["t"], h=kd["dt"], operator=operator)
    assert np.max(np.abs(kd["kernel"] - ref["kernel"])) <= _eig_bound(kd, ref) * ref["sum_rule"]
    assert np.all(kd["mean_full"] == 0.0)


def test_driven_kernel_is_a_covariance(driven):
    """Hermitian, and positive semidefinite although the absorber makes every step a contraction (module docstring);
    the precondition is that the absorber acts (it removes more than 1 % of the norm here)."""
    _, run, kd, ka = driven
    assert run["norm"][-1] < 0.99
    for k in (kd, ka):
        K = k["kernel"]
        assert np.array_equal(K, K.conj().T)
        ev = np.linalg.eigvalsh(K)
        assert ev.min() >= -1e-10 * ev.max()


def test_upper_triangle_is_the_backward_propagation():
    """K(t_j, t_k) = conj K(t_k, t_j) from an independent route: without the absorber the kernel is the Gram matrix
    <X_k|X_j> - m_k m_j of X_j = U(0, t_j) d psi(t_j), each back-propagated with the inverse step S^-1 = conj S conj."""
    s = TDSE3D(l_max=6, dr=0.2, r_abs=30.0, width=10.0, imag_ampl=0.0, n_bound=2, l_bound=1)
    t = s.run(PULSE, dt=0.05, pts_per_cycle=40, stop_after=1)["t"]
    kd = dipole_kernel_3d(s, PULSE, t, stride=5, dt=0.05)
    n_sub, h = kd["n_sub"], kd["dt"]
    prop = StackPropagator(s, h)
    keep = np.arange(0, t.size, 5)
    psi = np.zeros((1, len(s.l_values), s.grid.n), complex)
    psi[0, 0] = s.phi_init
    dpsi, mean = [], []
    for k in range(keep[-1] + 1):
        if k in keep:
            dpsi.append(prop.apply_cos(psi[0], prop.r))
            mean.append(prop.expect_cos(psi, prop.r)[0])
        if k < keep[-1]:
            for j in range(n_sub):
                prop.step(psi, float(PULSE.field(np.array([t[k] + (j + 0.5) * h]))[0]))
    R = keep.size
    back = np.zeros((R, len(s.l_values), s.grid.n), complex)       # row i holds source R - 1 - i
    n_in = 0
    for k in range(keep[-1], -1, -1):
        if k in keep:
            back[n_in] = np.conj(dpsi[int(np.searchsorted(keep, k))])
            n_in += 1
        if k > 0:
            for j in range(n_sub - 1, -1, -1):
                prop.step(back[:n_in], float(PULSE.field(np.array([t[k - 1] + (j + 0.5) * h]))[0]))
    X = np.conj(back[::-1]).reshape(R, -1)
    gram = (np.conj(X) @ X.T) * s.grid.dr - np.outer(mean, mean)
    assert np.max(np.abs(kd["kernel"] - gram)) <= 1e-11 * np.max(np.abs(gram))


def test_cost_and_memory_follow_the_closed_form_linear_in_the_source_times(driven):
    s, run, kd, ka = driven
    L, N, n_t = len(s.l_values), s.grid.n, run["t"].size
    for k in (kd, ka):
        b = kernel_budget_3d(L, N, n_t, k["n_sub"], k["stride"])
        assert k["n_sources"] == b["n_sources"] and k["state_steps"] == b["state_steps"]
        assert k["memory_bytes"] == b["memory_bytes"] + b["kernel_bytes"]
        assert k["single_runs"] == 1 + k["n_sources"] / 2          # stride (R - 1) = n_t - 1: R/2 + 1 single runs
    assert (kd["n_sources"], ka["n_sources"]) == (14, 4)


@pytest.mark.skipif(not HAVE_NUMBA, reason="the FE-DVR solver needs numba")
def test_fedvr_grid():
    """The same on the FE-DVR grid: the mean is the FE-DVR solver's dipole; the field-free kernel the sum over states."""
    from ultrafastq.tdse3d.fedvr import TDSE3DFEDVR
    f = TDSE3DFEDVR(l_max=6, order=8, r_abs=20.0, width=15.0, n_bound=2, l_bound=1)
    run = f.run(PULSE, dt=0.05, pts_per_cycle=40)
    kd = dipole_kernel_3d(f, PULSE, run["t"], stride=13, dt=0.05)
    assert _rel(kd["mean_full"], run["dipole"]) <= 1e-12 and np.array_equal(kd["mean_full"], run["dipole"])
    ev = np.linalg.eigvalsh(kd["kernel"])
    assert kd["grid"] == "fedvr" and ev.min() >= -1e-10 * ev.max()
    g = TDSE3DFEDVR(l_max=2, order=8, r_abs=30.0, width=10.0, imag_ampl=0.0, n_bound=2, l_bound=1)
    t = np.linspace(0.0, 20.0, 101)
    psi0 = sum_over_states_kernel(g, t[:2])["psi0"]
    k0 = dipole_kernel_3d(g, np.zeros_like(t), t, stride=5, dt=0.05, psi0=psi0)
    ref = sum_over_states_kernel(g, k0["t"], h=k0["dt"])
    assert np.max(np.abs(k0["kernel"] - ref["kernel"])) <= _eig_bound(k0, ref) * ref["sum_rule"]


def test_numpy_reference_backend():
    """Without numba the stack runs the solver's NumPy reference (the same operations, broadcast over the stack): equal
    to the NumPy solver and to the compiled route to round-off."""
    s = TDSE3D(l_max=4, dr=0.25, r_abs=20.0, width=10.0, backend="numpy", n_bound=2, l_bound=1)
    run = s.run(PULSE, dt=0.1, pts_per_cycle=20)
    kn = dipole_kernel_3d(s, PULSE, run["t"], stride=2, dt=0.1)
    assert kn["backend"] == "numpy" and _rel(kn["mean_full"], run["dipole"]) <= 1e-12
    if HAVE_NUMBA:
        kc = dipole_kernel_3d(s, PULSE, run["t"], stride=2, dt=0.1, backend="numba")
        assert kc["backend"] == "numba" and _rel(kn["kernel"], kc["kernel"]) <= 1e-11


def test_field_free_kernel_of_a_2p_state_has_both_blocks():
    """A 2p initial state couples to the s and the d block: the kernel is the sum over the states of both."""
    s = TDSE3D(l_max=3, dr=0.2, r_abs=30.0, width=10.0, imag_ampl=0.0, n_init=2, l_init=1, n_bound=2, l_bound=1)
    t = np.linspace(0.0, 20.0, 101)
    kd = dipole_kernel_3d(s, np.zeros_like(t), t, stride=5, dt=0.05, psi0=sum_over_states_kernel(s, t[:2])["psi0"])
    ref = sum_over_states_kernel(s, kd["t"], h=kd["dt"])
    assert sorted(ref["weights"]) == [0, 2]
    assert np.max(np.abs(kd["kernel"] - ref["kernel"])) <= _eig_bound(kd, ref) * ref["sum_rule"]


def _scale(t_src, orders, omega, env, kmax):
    """The Cauchy-Schwarz scale X_q = (sum_k |P_qk|)^2 max K(t, t) of the contraction (coupling 1)."""
    from ultrafastq.numerics import quadrature
    P = np.exp(1j * np.outer(np.asarray(orders) * omega, t_src)) * (quadrature.weights(t_src) * env)[None, :]
    return np.sum(np.abs(P), axis=1) ** 2 * kmax


def test_accumulator_route_equals_the_kernel_route(driven):
    """The moments of the modes from the accumulators equal those of the stored kernel (cumulants_from_kernel) on the
    same source times, with the absorber, with and without an envelope, for the dipole and the acceleration."""
    from ultrafastq.correlations import cumulants_from_kernel
    from ultrafastq.modes import harmonic_spec
    s, run, kd, ka = driven
    modes = harmonic_spec(0.114, [3, 5])
    for k, op in ((kd, "dipole"), (ka, "acceleration")):
        for env_full in (np.ones(run["t"].size), np.sin(np.pi * run["t"] / PULSE.tau) ** 2):
            e = env_full[::k["stride"]]
            ref = cumulants_from_kernel(e * k["mean"], k["kernel"] * np.outer(e, e), k["t"], modes, 1.0).moments()
            acc = mode_moments_3d(s, PULSE, run["t"], orders=[3, 5], omega=0.114, stride=k["stride"], dt=0.05, operator=op,
                                  envelope=env_full)
            X = _scale(k["t"], [3, 5], 0.114, e, max(np.max(np.real(np.diag(k["kernel"]))), np.max(k["mean"] ** 2)))
            assert np.all(np.abs(acc["normal"] - ref.normal) <= 1e-11 * np.sqrt(np.outer(X, X)))
            assert np.all(np.abs(acc["pair"] - ref.pair) <= 1e-11 * np.sqrt(np.outer(X, X)))
            assert np.all(np.abs(acc["alpha"] - ref.alpha) <= 1e-11 * np.sqrt(X))
            assert acc["n_states"] == 3 and acc["single_runs"] == 3.0


def test_accumulator_route_at_every_step_does_not_alias():
    """Field-free 1s, 800 nm, two cycles, the coupling switched with sin^2: with a source time at every step the
    accumulator photon numbers are the trapezoid sum of the closed form on those times (within 1e-11 X) and its time
    integral within 1e-3 (the Euler-Maclaurin error of a smooth integrand at the step, about h^4 Omega^4/120, lies far
    below), while source times every 2.2 a.u. alias the ground state's fluctuations to more than ten times the limit."""
    w = 45.5634 / 800.0
    tau = 2 * 2 * np.pi / w
    s = TDSE3D(l_max=1, dr=0.2, r_abs=30.0, width=10.0, imag_ampl=0.0, n_bound=1, l_bound=0)
    t = np.linspace(0.0, tau, 4801)                                 # a source time at every step, tau included
    env = np.sin(np.pi * t / tau) ** 2
    orders = [3, 9, 21]
    ref = sum_over_states_kernel(s, t[:2])
    acc = mode_moments_3d(s, np.zeros_like(t), t, orders=orders, omega=w, dt=0.05, envelope=env, psi0=ref["psi0"])
    N = np.real(np.diag(acc["normal"]))
    step = field_free_photon_numbers(s, t, orders=orders, omega=w, h=acc["dt"], envelope=env)["N"]
    limit = field_free_photon_numbers(s, orders=orders, omega=w, tau=tau, h=acc["dt"])["N"]
    coarse = field_free_photon_numbers(s, t[::48], orders=orders, omega=w, h=acc["dt"], envelope=env[::48])["N"]
    assert acc["n_sub"] == 1 and acc["n_sources"] == t.size
    assert np.all(np.abs(N - step) <= 1e-11 * _scale(t, orders, w, env, ref["sum_rule"]))
    assert np.max(np.abs(N / limit - 1)) <= 1e-3 and np.min(coarse / limit) > 10


def test_source_interface_and_physical_gaussian_state(driven):
    """An order-2 KernelSource; its Gaussian state of H3 and H5 is physical (N >= 0 from the positive kernel,
    |M|^2 = O(g^4) below N = O(g^2) at g = 1e-3)."""
    from ultrafastq.sources import KernelSource
    from ultrafastq.sources.atomic import gaussian_covariance
    s, run, kd, _ = driven
    src = tdse3d_source(s, PULSE, run["t"], orders=[3, 5], coupling=1e-3, stride=3)
    assert isinstance(src, KernelSource) and src.order == 2 and src.name == "tdse3d_atomic"
    assert np.array_equal(src.kernel, kd["kernel"]) and src.meta["state_steps"] == kd["state_steps"]
    nu = gaussian_covariance(src.cumulants().moments())["symplectic_eigenvalues"]
    assert np.all(nu >= 0.5 - 1e-12) and np.any(nu > 0.5 + 1e-12)
