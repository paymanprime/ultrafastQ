"""The Poisson kernel of the Hartree-Fock core at high multipoles, the reader of RMT's mid-step field, the
tilted-molecule solver without numba, the orders and tolerances of the reproduction manifest, and the records of the
QRS, SCID and GPU runs, the converged-plateau runs and the TDCIS, UPPE and orbit runs."""
import os
import subprocess
import sys

import numpy as np
import pytest


def test_the_poisson_kernel_is_finite_at_the_multipoles_of_xenon():
    """the six strong-field TDCIS runs stopped at R^(2k+1) on a 250 bohr box (OverflowError for k >= 58): the boundary
    term is formed from (r/R)^k beyond the double range, equal to the extended-precision one, and unchanged below it."""
    from ultrafastq.benchmarks.long_runs.tdcis_uppe_orbits import _hartree_fock_high_multipoles
    from ultrafastq.manybody.hartree_fock import RadialPoisson, atomic_grid
    r = _hartree_fock_high_multipoles("tdcis_xenon_hhg")
    assert r.passed and r.computed <= 1e-12, r.detail
    P = RadialPoisson(atomic_grid(30, 250.0, h_max=4.0))
    first = next(k for k in range(400) if not P._plain(k))
    assert first == 58                                          # (2k + 1) log10(250) reaches the double range there
    src = np.random.default_rng(3).standard_normal((2, P.n))
    for k in (first, 122):
        assert np.all(np.isfinite(P.kernel(k))) and np.all(np.isfinite(P.potential_of(src, k, full=True)))
    V = P.potentials(src[:, None, :], [first])[:, 0, :]
    W = P.potential_of(src, first, full=True)[:, :P.n]
    assert float(np.max(np.abs(V - W)) / np.max(np.abs(W))) < 1e-12


def test_rmt_mid_step_field_is_read_and_a_drifting_shift_refused():
    from ultrafastq.benchmarks.long_runs.tdcis_uppe_orbits import _rmt_mid_step
    r = _rmt_mid_step("tdcis_xenon_hhg")
    assert r.passed and r.computed <= 1e-4, r.detail


def test_the_reader_takes_rmts_own_layout():
    """RMT's own test run (the operator's build of git b8090be, tests/data/rmt_mid_step): the field at t + dt/2 (dt =
    0.01), the dipole at t, every 0.2 a.u.; the reader takes the constant offset."""
    from pathlib import Path

    from ultrafastq.benchmarks.independent.external_outputs import read_rmt, rmt_absorption_cross_section
    run = read_rmt(Path(__file__).resolve().parent / "data" / "rmt_mid_step")
    assert run["suffix"] == "xet300000000" and run["config"]["final_t"] == pytest.approx(10.0)
    tz, tf = np.asarray(run["length"]["t"]), np.asarray(run["field"]["t"])
    assert tz.size == tf.size == 50 and np.allclose(tf - tz, 0.005, rtol=0, atol=1e-12)
    r = rmt_absorption_cross_section(run, np.linspace(2.0, 6.0, 9), sign=1)
    assert r["field_time_offset"] == pytest.approx(0.005, abs=1e-12) and np.all(np.isfinite(r["sigma"]))


def test_absorption_cross_section_on_its_own_field_samples():
    """tdcis.absorption_cross_section with t_field: each transform on its own samples; without it the field on the
    dipole's samples, bit for bit."""
    from ultrafastq.manybody.tdcis import absorption_cross_section
    dt = 0.02
    t = dt * np.arange(6001)
    tc, tau, w0 = 0.5 * t[-1], 4.0, 3.0

    def field(tt):
        return 1e-3 * np.exp(-((tt - tc) / tau) ** 2) * np.cos(w0 * (tt - tc))
    d = 0.3 * np.convolve(field(t), np.exp(-0.2 * t) * np.sin(2.9 * t), mode="full")[: t.size] * dt
    om = np.linspace(2.5, 3.5, 41)
    same = absorption_cross_section(t, d, field(t), om, damping=0.01)
    again = absorption_cross_section(t, d, field(t), om, damping=0.01, t_field=None)
    assert all(np.array_equal(same[k], again[k]) for k in same)
    mid = absorption_cross_section(t, d, field(t + 0.5 * dt), om, damping=0.01, t_field=t + 0.5 * dt)
    a, b = mid["sigma"], same["sigma"]
    assert float(np.max(np.abs(a - b)) / np.max(np.abs(b))) < 1e-3


def test_the_tilted_molecule_imports_without_numba():
    """The container of the converged-plateau runs installed the wheel without numba and the tilted-molecule solver
    imported numba's kernel by name: without numba the name exists and is None, and the solver takes the numpy kernel."""
    code = ("import sys; sys.modules['numba'] = None\n"
            "import ultrafastq.tdse3d.molecular as m\n"
            "import ultrafastq.tdse3d.molecular_tilted as mt\n"
            "from ultrafastq.tdse3d.molecular import _aniso_numba, _aniso_numpy\n"
            "assert m._HAVE_NUMBA is False and _aniso_numba is None and callable(_aniso_numpy)\n"
            "print('ok')\n")
    env = dict(os.environ)
    src = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "src")
    env["PYTHONPATH"] = os.pathsep.join([src] + ([env["PYTHONPATH"]] if env.get("PYTHONPATH") else []))
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=300)
    assert out.returncode == 0 and out.stdout.strip().endswith("ok"), out.stderr[-2000:]


def test_the_manifest_has_the_orders_level_2_found_missing():
    """Level 2 on the cluster found eighteen reads of other rules' outputs without the order: the manifest has them, and
    the rules of the long runs, without a cycle."""
    from graphlib import TopologicalSorter

    from ultrafastq.reproduce import load_manifest
    root = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
    if not os.path.exists(os.path.join(root, "reproduce.toml")):
        pytest.skip("no checkout")
    rules = {r["name"]: r for r in load_manifest(root)["rules"]}
    need = {"validation_suite": {"positive_p_gauge", "multimode_wigner_jet", "tdse3d_methods", "coulomb_sfa", "quantum_orbits",
                                 "cylindrical_electron", "jet_geometry_g2", "depleted_attosecond_trains", "certificates", "consistency_cells",
                                 "engine_numbers_sfa", "converged_plateau_analysis", "tdcis_uppe_orbits_analysis"},
            "certificates": {"sfa_electron_clamp"}, "bunching_photoelectrons_analysis": {"harmonic_statistics_runs"}, "headroom_replicas_analysis": {"native_tdse3d_argon_grids"},
            "native_tdse3d_analysis": {"fock_convergence"}, "engines_qrs_molecular": {"h2plus_hhg"},
            "engines_orbits": {"bunching_photoelectrons_analysis", "engine_numbers_sfa"}, "engine_numbers_sfa": {"bunching_photoelectrons_analysis"},
            "converged_plateau_analysis": {"bunching_400_samples_analysis", "bunching_photoelectrons_analysis", "engine_numbers_sfa"}}
    for name, deps in need.items():
        assert deps <= set(rules[name]["after"]), (name, deps - set(rules[name]["after"]))
    list(TopologicalSorter({n: set(r["after"]) for n, r in rules.items()}).static_order())
    for name in ("qrs_scid_gpu_runs", "converged_plateau_runs", "tdcis_uppe_orbits_runs"):
        assert rules[name]["level"] == 3 and rules[name]["outputs"]
    # engines_manybody: 1e-8, 1e-5 (the xenon, RMT and absorber runs of 2026-10-31, the platform moves values near zero)
    assert rules["engines_manybody"]["atol"] == pytest.approx(1e-5) and rules["sfa_electron_clamp"]["rtol"] == pytest.approx(3e-5)


def test_three_sets_of_runs_compute_their_checks():
    """Three sets of runs compute their checks from their packaged analyses, every check carries its metadata, and the
    checks that fail are the recorded ones."""
    from ultrafastq.benchmarks import limits
    from ultrafastq.benchmarks.long_runs import set_checks
    from ultrafastq.benchmarks.validation import _CHECK_META, KNOWN_FAILURES
    counts = {"qrs_scid_gpu": 9, "converged_plateau": 21, "tdcis_uppe_orbits": 22}
    res = {}
    for name, n in counts.items():
        rs = set_checks(name)
        assert len(rs) == n, (name, len(rs))
        for r in rs:
            key = (r.benchmark, r.check)
            assert key in _CHECK_META, key
            assert r.passed or key in KNOWN_FAILURES or limits.status(*key, bool(r.passed)) != "check", key
            res[f"{r.benchmark}/{r.check}"] = r
    assert res["tdse3d_against_scid/native_agrees_with_scid_tdse"].passed
    assert res["tdse3d_against_scid/native_agrees_with_scid_tdse"].computed < 0.1
    assert res["qrs_against_3d/qrs_within_3db_of_3d_harmonics"].computed == pytest.approx(4.57, abs=0.01)
    assert res["photoelectron_plateau_3d/plateau_height_against_qrs_on_converged_grids"].computed == pytest.approx(np.log10(10.24), abs=0.002)
    assert res["clamp_factor_estimators/tdse1d_c_within_0p1_of_the_derived"].passed
    assert res["clamp_factor_estimators/tdse1d_c_within_0p1_of_the_derived"].computed == pytest.approx(1.209, abs=0.001)
    assert not res["photoelectron_plateau_3d/end_at_2p8_isat_against_the_surface"].passed
    assert res["coulomb_orbits_against_3d/orbits_against_etraj"].passed and res["tdcis_xenon_hhg/rmt_cross_sections_scored"].passed
    assert res["tdcis_xenon_hhg/rmt_cross_sections_scored"].computed == pytest.approx(0.66, abs=0.01)
    assert res["uppe_against_luna/uppe_against_luna"].computed == pytest.approx(1.757e-3, rel=1e-3)
