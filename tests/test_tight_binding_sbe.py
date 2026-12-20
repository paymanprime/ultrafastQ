"""Tight-binding models and the multi-band SBE in the velocity gauge (CF checks)."""
import numpy as np
import pytest

from ultrafastq.solids import (
    CrystalMedium,
    Material,
    monkhorst_pack,
    rice_mele,
    sbe_length_gauge_1d,
    sbe_velocity_gauge,
    single_band_chain,
)

W, E0, NC = 0.0285, 0.004, 4.0
T = NC * 2 * np.pi / W


def _field(tt):
    tt = np.asarray(tt, float)
    return E0 * np.sin(np.pi * tt / T) ** 2 * np.cos(W * tt)


def test_tight_binding_closed_forms():
    m = rice_mele(delta=0.06, t1=0.05, t2=0.03)
    k = np.linspace(-np.pi / 8, np.pi / 8, 33)[:, None]
    E, _ = m.bands(k)
    assert np.min(E[:, 1] - E[:, 0]) == pytest.approx(2 * np.sqrt(0.03**2 + 0.02**2), rel=1e-12)
    c = single_band_chain(a=8.0, t=0.02)
    assert np.allclose(c.H(k)[:, 0, 0].real, -0.04 * np.cos(8.0 * k[:, 0]), atol=1e-15)
    num = (m.H(k + 1e-6) - m.H(k - 1e-6)) / 2e-6
    assert np.max(np.abs(m.grad_H(k)[:, 0] - num)) < 1e-9
    kp, w = monkhorst_pack(m, 8)
    assert np.isclose(w.sum(), 1.0) and np.allclose(np.sort(kp[:, 0]), -np.sort(kp[:, 0])[::-1])


def test_hermiticity_is_checked_for_every_cell_index():
    """Before, only H(0) was tested: t(+a) = -t with t(-a) = -2t gives a real H(0) but no Hermitian H(k) elsewhere."""
    from ultrafastq.solids import TightBinding
    lat, t = np.array([[8.0]]), 0.02
    bad = {(0,): np.zeros((1, 1)), (1,): np.array([[-t]]), (-1,): np.array([[-2 * t]])}
    H = (-t * np.exp(1j * 8.0 * 0.3) - 2 * t * np.exp(-1j * 8.0 * 0.3))                  # H(k = 0.3) of that set
    assert abs(H - np.conj(H)) > 1e-3                                                     # not Hermitian at k != 0
    for hop in (bad, {(0,): np.zeros((1, 1)), (1,): np.array([[-t]])}, {(0,): np.array([[1j * t]]), (1,): np.array([[-t]]), (-1,): np.array([[-t]])}):
        with pytest.raises(ValueError, match="cell index"):
            TightBinding(hop, lat)
    ok = TightBinding({(0,): np.zeros((1, 1)), (1,): np.array([[-1j * t]]), (-1,): np.array([[1j * t]])}, lat)
    k = np.linspace(-0.4, 0.4, 9)[:, None]
    assert np.allclose(ok.H(k)[:, 0, 0].imag, 0.0, atol=1e-15)
    A, _, hop, r0 = _rm_rotated()
    r1 = np.zeros((2, 2, 1), complex)
    r1[0, 1, 0] = 0.04 + 0.01j
    with pytest.raises(ValueError, match="position elements"):
        TightBinding(hop, A.lattice, position_elements={(0,): r0, (1,): r1, (-1,): r1})
    TightBinding(hop, A.lattice, position_elements={(0,): r0, (1,): r1, (-1,): np.conj(np.transpose(r1, (1, 0, 2)))})


def test_velocity_and_length_gauge_agree_and_converge_in_the_time_step():
    m = rice_mele()
    errs = []
    for ppc in (400, 800):
        t = np.linspace(0, T, int(NC * ppc) + 1)
        v = sbe_velocity_gauge(m, _field, t, n_k=64)
        lg = sbe_length_gauge_1d(m, _field, t, n_k=64)
        errs.append(np.max(np.abs(v["current"] - lg["current"])) / np.max(np.abs(v["current"])))
    assert errs[1] < 1e-4 and errs[0] / errs[1] > 3.0                  # second order in dt


def test_the_length_gauge_divides_its_step_inside_the_stability_limit_of_the_k_derivative():
    """RK4 with the spectral k-derivative is stable only for |E| (n_k a / 2) dt < 2.83: on a grid where that product
    is 4.5 the solver divides each step (max|E| (n_k a / 2) dt_sub <= 1) and agrees with the velocity gauge on a
    grid eight times finer."""
    m = rice_mele()
    t = np.linspace(0, T, int(NC * 200) + 1)
    product = E0 * (256 * 8.0 / 2) * (t[1] - t[0])
    assert product > 2.83
    lg = sbe_length_gauge_1d(m, _field, t, n_k=256)
    v = sbe_velocity_gauge(m, _field, np.linspace(0, T, int(NC * 1600) + 1), n_k=256, record_every=8)
    assert lg["substeps"] == int(np.ceil(product)) and np.all(np.isfinite(lg["current"]))
    assert np.max(np.abs(v["current"] - lg["current"])) < 2e-3 * np.max(np.abs(v["current"]))
    assert sbe_length_gauge_1d(m, _field, np.linspace(0, T, int(NC * 800) + 1)[:50], n_k=64)["substeps"] == 1


def test_relaxation_times_that_break_positivity_are_refused():
    """With populations relaxing at 1/T1 the coherences decay at 1/(2 T1) at least: T2 > 2 T1 (or no dephasing with
    a finite T1) is refused by every solver, and T2 = 2 T1 keeps the density matrix positive."""
    from ultrafastq.solids.band_models import BandModel
    from ultrafastq.solids.dephasing import relax_band_basis
    from ultrafastq.solids.sbe import check_relaxation_times
    from ultrafastq.solids.sbe_bands import sbe_band_basis
    from ultrafastq.solids.sbe_tools import sbe_velocity_gauge_batch
    m = rice_mele()
    t = np.linspace(0, T, int(NC * 100) + 1)
    for bad in (dict(T1=100.0, T2=1000.0), dict(T1=20.0, T2=None), dict(T1=20.0, T2=np.inf)):
        with pytest.raises(ValueError, match="2 T1"):
            sbe_velocity_gauge(m, _field, t[:20], n_k=8, **bad)
        with pytest.raises(ValueError, match="2 T1"):
            sbe_velocity_gauge_batch(m, [_field], t[:20], n_k=8, **bad)
        with pytest.raises(ValueError, match="2 T1"):
            sbe_band_basis(BandModel.from_tight_binding(m), _field, t[:20], n_k=8, **bad)
        with pytest.raises(ValueError, match="2 T1"):
            relax_band_basis(np.zeros((1, 2, 2), complex), np.zeros((1, 2)), 1.0, occ=np.array([1.0, 0.0]), **bad)
    for good in (dict(T1=100.0, T2=200.0), dict(T1=None, T2=50.0), dict(T1=np.inf, T2=np.inf), dict(T1=None, T2=None)):
        check_relaxation_times(good["T2"], good["T1"])
    # one relaxation step of a pure state: positive at T2 = 2 T1, negative beyond
    rb = 0.5 * np.ones((1, 2, 2), complex)
    ok = relax_band_basis(rb.copy(), np.zeros((1, 2)), 100.0, T2=200.0, T1=100.0, occ=np.array([1.0, 0.0]))
    assert np.linalg.eigvalsh(ok[0]).min() > -1e-12
    off = np.exp(-100.0 / 1000.0) * 0.5                                   # the same step with T2 = 10 T1
    bad = np.array([[1.0 - 0.5 * np.exp(-1.0), off], [off, 0.5 * np.exp(-1.0)]])
    assert np.linalg.eigvalsh(bad).min() < -0.05


def test_unitarity_and_zero_field():
    m = rice_mele(separation=2.0)
    t = np.linspace(0, T, int(NC * 200) + 1)
    v = sbe_velocity_gauge(m, _field, t, n_k=48)
    assert np.max(np.abs(v["trace"] - 1)) < 1e-12 and v["conduction_population"][-1] > 0
    z = sbe_velocity_gauge(m, lambda x: 0 * np.asarray(x), t[:100], n_k=48)
    assert np.max(np.abs(z["current"])) < 1e-14 and np.max(np.abs(z["conduction_population"])) < 1e-14
    with pytest.raises(ValueError):
        sbe_length_gauge_1d(m, _field, t, n_k=16)


def test_bloch_oscillation_frequency():
    """CF: a single band in a static field F oscillates at omega_B = F a."""
    c = single_band_chain(a=8.0, t=0.02)
    F, rise = 0.002, 200.0
    tt = np.linspace(0, 8000.0, 80001)
    r = sbe_velocity_gauge(c, lambda x: F * np.clip(np.asarray(x) / rise, 0, 1), tt, k_points=np.array([[0.1]]))
    j = r["current"][tt > 2 * rise]
    ts = tt[tt > 2 * rise]
    spec = np.abs(np.fft.rfft((j - j.mean()) * np.hanning(len(j))))
    fr = 2 * np.pi * np.fft.rfftfreq(len(j), ts[1] - ts[0])
    assert abs(fr[np.argmax(spec[1:]) + 1] - F * 8.0) <= fr[1]


def test_crystal_medium_in_an_ensemble_and_the_damage_flag():
    from ultrafastq.drivers import BSVDriver
    from ultrafastq.experiment import run_experiment
    med = CrystalMedium(Material("test", rice_mele(), T2=2 * np.pi / W, damage_threshold_wcm2=2e12), n_k=32)
    r = run_experiment(BSVDriver(1), med, 0.002, W, n_samples=4, mode="intensity", n_cycles=2.0, pts_per_cycle=160)
    assert np.all(np.isfinite(r["spectrum"])) and 0 <= r["ionization_fraction"] < 1
    assert med.response(0.012, W, n_cycles=2.0, pts_per_cycle=160)["validity"] == "beyond damage threshold"
    assert med.max_field_amplitude() == pytest.approx(np.sqrt(2e12 / 3.50944758e16))


def _rm_rotated(theta=0.7):
    from ultrafastq.solids import TightBinding, rice_mele
    A = rice_mele(separation=2.5)
    tau = A.positions
    U = np.array([[np.cos(theta), -np.sin(theta) * np.exp(0.3j)], [np.sin(theta) * np.exp(-0.3j), np.cos(theta)]])
    hop = {n: U.conj().T @ np.asarray(T, complex) @ U for n, T in A.hoppings.items()}
    r0 = np.zeros((2, 2, 1), complex)
    r0[:, :, 0] = U.conj().T @ np.diag(tau[:, 0]) @ U
    return A, TightBinding(hop, A.lattice, positions=np.zeros((2, 1)), position_elements={(0,): r0}), hop, r0


def test_off_diagonal_positions_are_the_same_crystal():
    """A displaced-orbital chain, the same chain with its positions in the connection, and the chain in a rotated
    orbital basis (off-diagonal positions) carry the same current up to the second-order step error."""
    from ultrafastq.solids import sbe_velocity_gauge
    A, C, _, _ = _rm_rotated()
    assert C.has_connection
    w0, E0, nc = 0.014, 0.003, 2.0
    T = nc * 2 * np.pi / w0
    def f(t):
        return E0 * np.sin(np.pi * np.clip(np.asarray(t) / T, 0, 1)) ** 2 * np.cos(w0 * np.asarray(t))
    err = []
    for dt in (1.0, 0.5):
        t = np.arange(0, T, dt)
        ja = sbe_velocity_gauge(A, f, t, n_k=32, record_every=int(round(2 / dt)))["current"]
        jc = sbe_velocity_gauge(C, f, t, n_k=32, record_every=int(round(2 / dt)))["current"]
        err.append(np.max(np.abs(jc - ja)) / np.max(np.abs(ja)))
    assert err[0] < 3e-4 and 3.5 < err[0] / err[1] < 4.5


def test_wannier90_r_round_trip(tmp_path):
    from ultrafastq.solids import TightBinding, read_wannier90_hr, write_wannier90_hr, write_wannier90_r
    from ultrafastq.solids.wannier import BOHR_ANGSTROM
    A, _, hop, r0 = _rm_rotated()
    r1 = np.zeros((2, 2, 1), complex)
    r1[0, 1, 0] = 0.04 + 0.01j
    C = TightBinding(hop, A.lattice, position_elements={(0,): r0, (1,): r1, (-1,): np.conj(np.transpose(r1, (1, 0, 2)))})
    deg = {k: (2 if k == (0,) else 1) for k in hop}
    write_wannier90_hr(C, str(tmp_path / "m_hr.dat"), degeneracies=deg)
    write_wannier90_r(C, str(tmp_path / "m_r.dat"), degeneracies=deg)
    lat = np.eye(3)
    lat[0, 0] = C.lattice[0, 0] * BOHR_ANGSTROM
    D = read_wannier90_hr(str(tmp_path / "m_hr.dat"), lat, dim=1, r_path=str(tmp_path / "m_r.dat"))
    k = np.linspace(-0.4, 0.4, 7)[:, None]
    assert np.max(np.abs(D.H(k) - C.H(k))) < 1e-12 and np.max(np.abs(D.connection(k) - C.connection(k))) < 1e-12
    assert np.allclose(D.positions, C.positions)


def test_topological_invariants_and_edge_states():
    """CF: SSH Zak phases 0 and pi; one charge per Thouless pump cycle; Qi-Wu-Zhang Chern numbers 0, +1, -1, 0;
    two edge zero modes in the topological SSH chain and none in the trivial one."""
    from ultrafastq.solids import chern_number, edge_states, qi_wu_zhang, rice_mele, zak_phase
    assert abs(zak_phase(rice_mele(t1=0.05, t2=0.03, delta=0.0))) < 1e-10
    assert abs(abs(zak_phase(rice_mele(t1=0.03, t2=0.05, delta=0.0))) - np.pi) < 1e-10
    phis = np.linspace(0, 2 * np.pi, 41)
    g = np.unwrap([zak_phase(rice_mele(t1=0.04 + 0.02 * np.cos(p), t2=0.04 - 0.02 * np.cos(p), delta=0.04 * np.sin(p))) for p in phis])
    assert abs(abs(g[-1] - g[0]) / (2 * np.pi) - 1) < 1e-6
    assert [round(chern_number(qi_wu_zhang(m), n_k=16)) for m in (-3.0, -1.0, 1.0, 3.0)] == [0, 1, -1, 0]
    top = edge_states(rice_mele(t1=0.03, t2=0.05, delta=0.0), n_cells=60, window=(-0.01, 0.01))
    triv = edge_states(rice_mele(t1=0.05, t2=0.03, delta=0.0), n_cells=60, window=(-0.01, 0.01))
    assert len(top["energies"]) == 2 and np.max(np.abs(top["energies"])) < 1e-10 and np.all(top["edge_weight"] > 0.95)
    assert len(triv["energies"]) == 0


def test_open_chain_bulk_current_matches_the_periodic_sbe():
    """The bulk current per cell of an open trivial chain (length gauge, real space) approaches the periodic SBE
    current (velocity gauge, k space); the edge and bulk parts add up to the total."""
    from ultrafastq.solids import chain_hhg, rice_mele, sbe_velocity_gauge
    m = rice_mele(t1=0.05, t2=0.03, delta=0.06, separation=2.5)
    w0, E0, nc = 0.014, 0.003, 2.0
    T = nc * 2 * np.pi / w0
    def f(t):
        return E0 * np.sin(np.pi * np.clip(np.asarray(t) / T, 0, 1)) ** 2 * np.cos(w0 * np.asarray(t))
    t = np.arange(0, T, 1.0)
    c = chain_hhg(m, 60, f, t, edge_cells=8, record_every=2)
    s = sbe_velocity_gauge(m, f, t, n_k=60, record_every=2)
    assert np.max(np.abs(c["current_edges"] + c["current_bulk"] - c["current"])) < 1e-12
    jb = c["current_bulk"] / c["n_bulk_cells"]
    assert np.sqrt(np.mean((jb - s["current"]) ** 2)) / np.sqrt(np.mean(s["current"] ** 2)) < 0.03
