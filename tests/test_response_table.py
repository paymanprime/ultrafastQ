"""

Tolerances are fixed before the computation: round-off identities at 1e-9 to 1e-14 of the scale stated in each test, or
within the round-off bound of a windowed transform (:func:`_roundoff`); the h^4 convergence of the cubic splines as a
ratio of at least 8 when the spacing halves (16 asymptotically; 3 for the linear options, 4 asymptotically); and the
table's own leave-one-out estimate with factor 1: the refit at doubled spacing errs by about 2^4 times more than the
table between its nodes."""
import numpy as np
import pytest

from ultrafastq.media.response_table import (
    ResponseTable,
    focal_average,
    interpolation_error,
    merged_spectrum,
    sfa_response,
    tdse1d_response,
)

IP_AR = 0.5792
OMEGA_800 = 45.563352529 / 800.0
AU_I = 3.50944758e16
ORDERS = np.arange(11.0, 40.0, 2.0)
SHORT_ORDERS = np.arange(13.0, 36.0, 2.0)


@pytest.fixture(scope="module")
def sfa_fast():
    return sfa_response(IP_AR, 4, pts_per_cycle=128)


@pytest.fixture(scope="module")
def sfa_short():
    return sfa_response(IP_AR, 4, pts_per_cycle=128, trajectories="short")


@pytest.fixture(scope="module")
def table3d(sfa_fast):
    """Argon's SFA (4-cycle sin^2, 128 samples per cycle) on 3 intensities, 4 CEPs and 2 wavelengths."""
    return ResponseTable.build(sfa_fast, np.geomspace(1e14, 3e14, 3), np.linspace(0.0, 2 * np.pi, 4, endpoint=False),
                               (790.0, 810.0), ORDERS)


@pytest.fixture(scope="module")
def table_short(sfa_short):
    """The short orbits of argon's SFA on 17 intensities from 1e14 to 3e14 W/cm^2 (800 nm, CEP 0).  On 9 nodes the
    orders passing through the cutoffs of the half-cycles are not resolved (relative estimates up to 2), outside the
    regime where the leave-one-out estimate is conservative (module docstring)."""
    return ResponseTable.build(sfa_short, np.geomspace(1e14, 3e14, 17), orders=SHORT_ORDERS)


def _order_scale(D):
    return np.abs(D).reshape(D.shape[0], -1).max(axis=1)


def _roundoff(t, x, Omega, t_c, power):
    """The round-off bound of a windowed transform at the frequencies Omega: eps (1 + max |Omega (t - t_c)|) Omega^power
    dt sum |x| (the phase argument's own error times the l1 norm of the windowed signal, with the derivative factor)."""
    t = np.asarray(t, float)
    return (np.finfo(float).eps * (1 + Omega * np.max(np.abs(t - t_c))) * Omega**power * (t[1] - t[0])
            * np.sum(np.abs(x)))


# ------------------------------------------------------------------------------------------------ the amplitude
def test_sfa_adapter_is_the_sfa_amplitude_at_its_samples_and_the_padded_transform_at_the_orders(sfa_fast):
    """At the SFA's sampling frequencies D = conj(A_k) exp(-i Omega_k t_c); at the integer orders D equals the
    transform zero-padded to a period of 8 cycles, where the orders are samples (both within the round-off bound of the
    transform, :func:`_roundoff`)."""
    from ultrafastq.semiclassical.sfa import sfa_dipole_response
    I, cep, n_c = 2e14, 0.7, 4
    t_c = 0.5 * n_c * 2 * np.pi / OMEGA_800
    r = sfa_dipole_response(np.sqrt(I / AU_I), OMEGA_800, IP_AR, n_cycles=n_c, pts_per_cycle=128, depletion=True,
                            cep=cep - OMEGA_800 * t_c)
    axis, vals, extras = sfa_fast(I, cep, 800.0)
    A, h = np.asarray(r["amplitude"]), np.asarray(r["harmonics"])
    t, d = np.asarray(r["t"]), np.asarray(r["dipole"])
    x = d * np.hanning(t.size)
    integer = np.abs(axis - np.rint(axis)) < 1e-9
    k = np.searchsorted(h, axis[~integer])
    assert np.max(np.abs(h[k] - axis[~integer])) < 1e-12
    ref = np.conj(A[k]) * np.exp(-1j * h[k] * OMEGA_800 * t_c)
    assert np.all(np.abs(vals[~integer] - ref) <= _roundoff(t, x, h[k] * OMEGA_800, t_c, 2))
    M = 8 * (t.size - 1) // n_c                                 # M dt = 8 periods: bins every 1/8 order
    X = np.fft.rfft(x, M) * (t[1] - t[0])
    q = axis[integer]
    pad = -(q * OMEGA_800) ** 2 * np.conj(X[(8 * q).astype(int)]) * np.exp(-1j * q * OMEGA_800 * t_c)
    assert np.all(np.abs(vals[integer] - pad) <= _roundoff(t, x, q * OMEGA_800, t_c, 2))
    assert 0.0 <= extras["eta_peak"] <= extras["eta_end"] <= 1.0


def test_tdse1d_adapter_matches_the_atom_and_is_antiperiodic_in_the_cep():
    """The soft-core atom: at the integer orders (samples of its record) D = conj(A) exp(-i q omega t_c) with A the
    atom's own amplitude (within the round-off bound of the transform), and D(phi + pi) = -D(phi) (parity; 1e-9 of the
    largest order).  The point x = -x_max of the periodic FFT grid is its own mirror image, where the potential x E(t)
    is odd, and the mask leaves 0.0094 of the wave there (cos(pi/2)^(1/8) in floating point): it breaks parity at about
    1.5e-9, so the test sets it to zero, which makes the grid exactly symmetric."""
    from ultrafastq.media import TDSEAtom1D
    atom = TDSEAtom1D(x_max=60.0, n_x=256, dt=0.1)
    atom.mask[0] = 0.0
    resp = tdse1d_response(atom, n_cycles=2, pts_per_cycle=64)
    I, n_c = 1e14, 2
    E0 = np.sqrt(I / AU_I)
    tau = n_c * 2 * np.pi / OMEGA_800
    out = atom.response(E0, OMEGA_800, n_cycles=n_c, pts_per_cycle=64,
                        field_fn=lambda t: E0 * np.sin(np.pi * t / tau) ** 2 * np.cos(OMEGA_800 * (t - 0.5 * tau)))
    axis, d0, _ = resp(I, 0.0, 800.0)
    _, dpi, extras = resp(I, np.pi, 800.0)
    A = np.asarray(out["amplitude"])
    q = np.arange(1.0, 32.0)
    D = d0[np.searchsorted(axis, q)]
    assert np.max(np.abs(axis[np.searchsorted(axis, q)] - q)) < 1e-12
    ref = np.conj(A[(n_c * q).astype(int) - 1]) * np.exp(-1j * q * OMEGA_800 * 0.5 * tau)
    t = np.asarray(out["t"])
    x = np.asarray(out["acceleration"]) * np.sin(np.pi * t / t[-1]) ** 2
    assert np.all(np.abs(D - ref) <= _roundoff(t, x, q * OMEGA_800, 0.5 * tau, 0))
    odd = np.arange(1.0, 32.0, 2.0)
    i = np.searchsorted(axis, odd)
    assert np.max(np.abs(d0[i] + dpi[i])) < 1e-9 * np.max(np.abs(d0[i]))
    assert "ionization_fraction" in extras and "ground_state_depletion" in extras


def test_read_rules():
    """'exact' takes the sample at the order, 'peak' the largest sample within half an order, 'band' the square root of
    the trapezoid over [q - 1/2, q + 1/2) with the exact phase (identities)."""
    axis = np.arange(1.0, 30.001, 0.125)
    spec = (1 + axis) * np.exp(0.3j * axis) * (1.2 + np.cos(2 * np.pi * (axis - 0.2)))
    q = np.array([5.0, 6.0, 17.0])
    tabs = {r: ResponseTable.build(lambda I, c, lam: (axis, spec), [1e14], orders=q, read=r)
            for r in ("exact", "peak", "band")}
    ex = spec[np.searchsorted(axis, q)]
    assert np.array_equal(tabs["exact"].D[:, 0, 0, 0], ex)
    windows = [(axis > qq - 0.5) & (axis < qq + 0.5) for qq in q]
    pk = [spec[m][np.argmax(np.abs(spec[m]))] for m in windows]
    assert np.array_equal(tabs["peak"].D[:, 0, 0, 0], np.array(pk))
    bands = [(axis >= qq - 0.5) & (axis < qq + 0.5) for qq in q]
    band = np.array([np.sqrt(np.trapezoid(np.abs(spec[m]) ** 2, axis[m])) for m in bands])
    assert np.max(np.abs(tabs["band"].D[:, 0, 0, 0] - band * np.exp(1j * np.angle(ex)))) < 1e-14 * np.max(band)


# ------------------------------------------------------------------------------------------------ interpolation
def test_nodes_are_reproduced(table3d):
    """Every node of the intensity-CEP-wavelength table, in both modes (1e-12 of each order's largest amplitude)."""
    I, C, L = table3d.intensities, table3d.ceps, table3d.wavelengths
    grid = np.meshgrid(np.arange(I.size), np.arange(C.size), np.arange(L.size), indexing="ij")
    ii, jj, kk = (g.ravel() for g in grid)
    ref = table3d.D[:, ii, jj, kk].T
    for mode in ("logphase", "complex"):
        v = table3d(I[ii], C[jj], L[kk], mode=mode)
        assert np.max(np.abs(v - ref) / _order_scale(table3d.D)) < 1e-12


def test_cep_antiperiodicity_of_the_sfa_and_of_the_interpolant(table3d):
    """Inversion symmetry: D(phi + pi) = -D(phi) at the nodes of argon's SFA (round-off, 1e-11 of the table's largest
    amplitude).  On exactly antiperiodic data (the nodes at pi and 3 pi/2 set to minus those at 0 and pi/2) the
    interpolant keeps the identity and the period 2 pi between the nodes, in both modes (1e-12 of each order's
    largest amplitude)."""
    D = table3d.D
    assert np.max(np.abs(D[:, :, 2:] + D[:, :, :2])) < 1e-11 * np.max(np.abs(D))
    Ds = D.copy()
    Ds[:, :, 2:] = -D[:, :, :2]
    sym = ResponseTable(table3d.orders, table3d.intensities, Ds, ceps=table3d.ceps, wavelengths=table3d.wavelengths)
    rng = np.random.default_rng(7)
    I = np.exp(rng.uniform(np.log(1e14), np.log(3e14), 25))
    c = rng.uniform(-7.0, 7.0, 25)
    lam = rng.uniform(790.0, 810.0, 25)
    scale = _order_scale(Ds)
    for mode in ("logphase", "complex"):
        a = sym(I, c, lam, mode=mode)
        assert np.max(np.abs(a + sym(I, c + np.pi, lam, mode=mode)) / scale) < 1e-12
        assert np.max(np.abs(a - sym(I, c + 2 * np.pi, lam, mode=mode)) / scale) < 1e-12


def _closed_form(I, c, lam, q):
    x = np.log(np.asarray(I, float) / 1e14)
    y = (np.asarray(lam, float) - 800.0) / 100.0
    g = np.exp(0.5 * np.sin(1.3 * x) + 0.2 * np.cos(c) + 0.3 * np.sin(1.5 * y)
               + 1j * (2.0 * x + 0.8 * np.cos(1.1 * x) + 0.1 * np.sin(c) + 0.6 * np.cos(1.2 * y) + 0.05 * q * x))
    return g * np.exp(-1j * q * np.asarray(c, float)) / q


def _closed_table(I=(1e14,), C=(0.0,), L=(800.0,)):
    q = np.array([11.0, 13.0])
    return ResponseTable.build(lambda i, c, lam: (q, _closed_form(i, c, lam, q)), I, C, L, q)


def test_closed_form_converges_as_h4_and_the_estimate_bounds_the_error():
    """A smooth closed-form response, one axis at a time: halving the spacing divides the largest error by at least 8
    (cubic splines in ln I and lambda, the periodic spline in the de-rotated CEP; at least 3 for the linear options),
    and in every interval the error stays below the leave-one-out estimate of the bracketing nodes (factor 1)."""
    q = np.array([11.0, 13.0])
    xf = np.linspace(0.0, 3.0, 601)
    cf = np.linspace(0.0, 2 * np.pi, 401)
    lf = np.linspace(700.0, 900.0, 401)
    def ev_i(t, kw):
        return t(1e14 * np.exp(xf), **kw), _closed_form(1e14 * np.exp(xf)[:, None], 0.0, 800.0, q)

    def ev_c(t, kw):
        return t(1e14, cf, **kw), _closed_form(1e14, cf[:, None], 800.0, q)

    def ev_l(t, kw):
        return t(1e14, None, lf, **kw), _closed_form(1e14, 0.0, lf[:, None], q)
    cases = {"intensity": (lambda n: _closed_table(I=1e14 * np.exp(np.linspace(0.0, 3.0, n))), (9, 17), ev_i),
             "cep": (lambda n: _closed_table(C=np.linspace(0.0, 2 * np.pi, n, endpoint=False)), (8, 16), ev_c),
             "wavelength": (lambda n: _closed_table(L=np.linspace(700.0, 900.0, n)), (9, 17), ev_l)}
    points = {"intensity": (1e14 * np.exp(xf), None, None), "cep": (1e14, cf, None), "wavelength": (1e14, None, lf)}
    for axis, (make, (n1, n2), ev) in cases.items():
        for mode in ("logphase", "complex"):
            kinds = ("cubic", "linear") if axis in ("intensity", "wavelength") else ("cubic",)
            for wk in kinds:
                kw = {"mode": mode, f"{axis}_kind": wk} if axis != "cep" else {"mode": mode}
                errs = []
                for n in (n1, n2):
                    t = make(n)
                    v, ref = ev(t, kw)
                    errs.append(np.max(np.abs(v - ref)) / np.max(np.abs(ref)))
                assert errs[0] / errs[1] >= (3.0 if wk == "linear" else 8.0), (axis, mode, wk, errs)
                t = make(n1)
                v, ref = ev(t, kw)
                err = interpolation_error(t, **kw)
                est = t.error_at(err, *points[axis])
                assert np.all(np.abs(v - ref) <= est), (axis, mode, wk)


def test_shapes_and_points_outside_the_table():
    """Scalars give one row; beyond the intensity nodes 'raise' raises, 'nan' gives NaN rows, 'clip' the end node; a
    single CEP node extrapolates by the carrier factor exp(-i m_q (phi - phi_0)) (an identity, 1e-14)."""
    t = _closed_table(I=1e14 * np.exp(np.linspace(0.0, 3.0, 9)))
    top = 1e14 * np.exp(3.0)
    assert t(2e14).shape == (2,) and t(np.full((2, 3), 2e14)).shape == (2, 3, 2)
    with pytest.raises(ValueError):
        t(1.01 * top)
    v = t(np.array([0.5e14, 2e14]), outside="nan")
    assert np.isnan(v[0]).all() and np.isfinite(v[1]).all()
    assert np.array_equal(t(1.01 * top, outside="clip"), t(top))
    with pytest.raises(ValueError):
        t(2e14, 0.7)
    node = t.intensities[4]
    carried = np.exp(-0.7j * t.orders) * t.D[:, 4, 0, 0]
    assert np.max(np.abs(t(node, 0.7, outside="extrapolate") - carried)) < 1e-14 * np.max(np.abs(t.D))


def test_phase_is_unwrapped_past_a_dip_and_the_dip_takes_the_complex_interpolant():
    """D = exp((0.3 + 1.2i) x) on x = ln(I/I_0) = 0..8, except a dip node (x = 4) of amplitude 1e-6 with its phase
    turned by pi.  The chain skips the dip and fills its log-amplitude and phase linearly, so away from it the
    log-phase spline is exact (linear data: 1e-12); in the two intervals on either side it is the complex interpolant
    (1e-14); the dip node itself is reproduced (1e-12 of the table's largest amplitude)."""
    x = np.arange(9.0)
    D = np.exp((0.3 + 1.2j) * x)
    D[4] = 1e-6 * np.exp((0.3 + 1.2j) * 4 + 1j * np.pi)
    t = ResponseTable([11.0], 1e14 * np.exp(x), D[None, :, None, None])
    xf = np.linspace(0.0, 8.0, 801)
    v = t(1e14 * np.exp(xf))[:, 0]
    cx = t(1e14 * np.exp(xf), mode="complex")[:, 0]
    far = (xf <= 3.0) | (xf >= 5.0)
    true = np.exp((0.3 + 1.2j) * xf)
    assert np.max(np.abs(v[far] - true[far]) / np.abs(true[far])) < 1e-12
    assert np.max(np.abs(v[~far] - cx[~far])) < 1e-14 * np.max(np.abs(D))
    assert abs(t(1e14 * np.exp(4.0))[0] - D[4]) < 1e-12 * np.max(np.abs(D))


def test_held_out_intensities_of_the_sfa_lie_within_the_estimate(table_short, sfa_short):
    """Argon's short orbits computed directly at the geometric midpoints of the 17 nodes: the interpolated amplitude
    differs by at most the table's absolute leave-one-out estimate, and its log-amplitude and phase by at most the
    relative estimate (|delta D / D| bounds both to first order), each carried to the point as the larger of the two
    bracketing nodes (factor 1), in both modes."""
    I = table_short.intensities
    mid = np.sqrt(I[1:] * I[:-1])
    direct = ResponseTable.build(sfa_short, mid, orders=SHORT_ORDERS).D[:, :, 0, 0].T
    for mode in ("logphase", "complex"):
        err = interpolation_error(table_short, mode=mode)
        v = table_short(mid, mode=mode)
        e_abs = table_short.error_at(err, mid)
        e_rel = table_short.error_at(err["relative"], mid)
        assert np.all(np.abs(v - direct) <= e_abs), mode
        assert np.all(np.abs(np.log(np.abs(v) / np.abs(direct))) <= e_rel), mode
        assert np.all(np.abs(np.angle(v / direct)) <= e_rel), mode


# ------------------------------------------------------------------------------------------------ focal averages
def test_focal_average_at_the_nodes_is_the_direct_sum(sfa_fast):
    """A table whose intensities are the focal nodes (6 shells from 1e14 to 3e14 W/cm^2): its focal average equals
    sum_k w_k |D_k|^2 of the nodes, for the thin target and the Gaussian focus (1e-12)."""
    from ultrafastq.ensembles.core import focal_volume
    ens = focal_volume(6, peak=3e14, geometry="thin", i_min_fraction=1.0 / 3.0)
    nodes = np.array([m["intensity"] for m in ens.members])
    tab = ResponseTable.build(sfa_fast, nodes, orders=ORDERS)
    for geometry in ("thin", "gaussian_beam"):
        fa = focal_average(tab, 3e14, geometry, 6, i_min_fraction=1.0 / 3.0)
        direct = fa["weights"] @ np.abs(tab.D[:, :, 0, 0].T) ** 2
        assert np.array_equal(fa["intensities"], nodes) and fa["below_fraction"] == 0.0
        assert np.max(np.abs(fa["yield"] / direct - 1)) < 1e-12


def test_focal_average_between_the_nodes_within_its_bound(table_short, sfa_short):
    """Focal nodes between the table's nodes: the table's average and the direct SFA sum at the same nodes differ by
    at most sum_k w_k (2 |D_k| e_k + e_k^2) of the leave-one-out estimate (factor 1)."""
    fa = focal_average(table_short, 3e14, "thin", 6, i_min_fraction=1.0 / 3.0, error="auto", response=sfa_short)
    assert np.all(np.abs(fa["yield"] - fa["direct"]) <= fa["error"])
    lo = focal_average(table_short, 3e14, "thin", 6, i_min_fraction=0.1)
    assert 0.0 < lo["below_fraction"] < 1.0                     # shells below the table count zero


# ------------------------------------------------------------------------------------------------ files and grids
def test_save_and_load_bit_for_bit(sfa_fast, table3d, tmp_path):
    tab = ResponseTable.build(sfa_fast, [1e14, 2e14], orders=ORDERS, keep_spectra=True, medium="argon")
    for t, name in ((tab, "a.npz"), (table3d, "b.npz")):
        t.save(tmp_path / name)
        u = ResponseTable.load(tmp_path / name)
        for attr in ("orders", "intensities", "ceps", "wavelengths", "D", "cep_winding"):
            a, b = getattr(t, attr), getattr(u, attr)
            assert a.dtype == b.dtype and a.tobytes() == b.tobytes()
        assert u.meta == t.meta and set(u.extras) == set(t.extras)
        assert all(t.extras[k].tobytes() == u.extras[k].tobytes() for k in t.extras)
        assert (t.dense is None) == (u.dense is None)
        if t.dense is not None:
            assert all(t.dense[k].tobytes() == u.dense[k].tobytes() for k in t.dense)
        pts = (np.geomspace(t.intensities[0], t.intensities[-1], 5), 0.3 if t.ceps.size > 1 else None,
               t.wavelengths.mean() if t.wavelengths.size > 1 else None)
        assert np.array_equal(t(*pts), u(*pts))
    assert tab.meta["medium"] == "argon" and tab.meta["library_version"] and tab.meta["n_cycles"] == 4.0
    g = tab.to_grid()
    assert g["spectra"].shape == (2, tab.dense["harmonics"].size) and set(g) >= {"eta_peak", "eta_end", "Ip", "omega"}


def test_grid_round_trip_and_the_band_yields_of_harmonic_rz():
    """single_atom_grid -> from_grid -> to_grid returns the grid unchanged (keys, arrays bit for bit, scalars); the
    table's |D_q|^2 are harmonic_rz's band yields (round-off, 1e-14)."""
    from ultrafastq.propagation.harmonic_rz import _band_yields
    from ultrafastq.propagation.macroscopic_bsv import single_atom_grid
    grid = single_atom_grid(np.geomspace(1e14, 3e14, 3), Ip=IP_AR, omega=0.057, n_cycles=2, pts_per_cycle=64)
    tab = ResponseTable.from_grid(grid)
    back = tab.to_grid()
    assert list(back) == list(grid)
    for k, v in grid.items():
        if isinstance(v, np.ndarray):
            assert back[k].dtype == v.dtype and back[k].tobytes() == v.tobytes(), k
        else:
            assert back[k] == v, k
    q = np.arange(11, 21, 2)
    B = _band_yields(grid, q)
    sel = np.searchsorted(tab.orders, q)
    assert np.max(np.abs(np.abs(tab.D[sel, :, 0, 0].T) ** 2 - B) / B.max()) < 1e-14
    assert tab.meta["phase"] == "absent" and abs(tab.wavelengths[0] - 45.563352529 / 0.057) < 1e-9


def test_merged_spectrum_lists_each_integer_order_once():
    t = np.linspace(0.0, 2 * 2 * np.pi / OMEGA_800, 128, endpoint=False)
    axis, vals = merged_spectrum(t, np.cos(OMEGA_800 * t), OMEGA_800, t_center=t[-1] / 2)
    ints = axis[np.abs(axis - np.rint(axis)) < 1e-9]
    assert np.array_equal(ints, np.arange(1.0, ints.max() + 1.0)) and np.all(np.diff(axis) > 0)


# ------------------------------------------------------------------------------------------------ harmonic_rz
def _power_law_grid(n_I=12):
    """A single-atom grid whose band yields are exact power laws of the intensity, S(h, I) = g(h) (I / 1e14)^3, without
    ionization."""
    I = np.geomspace(1e13, 1e15, n_I)
    h = np.arange(0.0625, 60.0, 0.0625)
    g = np.exp(-((h % 2.0) - 1.0) ** 2 / 0.05) * np.exp(-h / 30.0)
    return {"intensities": I, "harmonics": h, "spectra": g[None, :] * (I[:, None] / 1e14) ** 3,
            "eta_end": np.zeros(n_I), "eta_peak": np.zeros(n_I), "Ip": IP_AR, "omega": 0.057, "n_cycles": 8.0,
            "rate_model": "adk"}


def test_macroscopic_hhg_with_a_table_is_the_default_path_for_a_power_law_grid():
    """Band yields that are exact power laws of the intensity (both interpolants exact) and no phase: the table path of
    harmonic_rz.macroscopic_hhg equals its default path without the model dipole phase, in a jet where phase matching
    matters (0.5 mm at 10 mbar; 1e-12)."""
    from ultrafastq.propagation.harmonic_rz import macroscopic_hhg
    grid = _power_law_grid()
    orders = np.arange(15, 42, 2)
    tab = ResponseTable.from_grid(grid, orders=orders.astype(float))
    kw = dict(I_peak_wcm2=2e14, w0=50e-6, jet_length=0.5e-3, pressure_bar=0.01, n_z=20, n_r=64, orders=orders)
    a = macroscopic_hhg(grid, dipole_phase=False, **kw)
    b = macroscopic_hhg(grid, table=tab, **kw)
    assert np.max(np.abs(b["yield"] / a["yield"] - 1)) < 1e-12
    assert np.max(np.abs(b["thin_limit"] / a["thin_limit"] - 1)) < 1e-12


def test_macroscopic_hhg_with_an_sfa_table_radiates_the_focal_integral(sfa_fast):
    """A thin jet (20 um at 1 mbar, w0 = 50 um) with the table's complex sources radiates the incoherent focal integral
    of the table's |D_q|^2 (Parseval; the tolerance 0.01 of the default path's test in test_harmonic_propagation_rz)."""
    from ultrafastq.propagation.harmonic_rz import macroscopic_hhg
    orders = np.arange(15, 42, 2)
    tab = ResponseTable.build(sfa_fast, np.geomspace(1e13, 2.5e14, 16), orders=orders.astype(float),
                              keep_spectra=True)
    r = macroscopic_hhg(tab.to_grid(), table=tab, I_peak_wcm2=2e14, w0=50e-6, jet_length=20e-6, pressure_bar=0.001,
                        n_z=30, n_r=96, orders=orders)
    assert np.all(np.abs(r["yield"] / r["thin_limit"] - 1) < 0.01)
