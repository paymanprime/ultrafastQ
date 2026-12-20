"""Watch-list item bsv_hhg_multimode_continuum: quantized harmonic continuum beside the branch ensemble."""
import numpy as np

from ultrafastq.qhhg import ContinuumBSV

# the coherent-part agreement needs enough quadrature nodes: six leave the diagonal of g2 off by ~1.6
BASE = dict(orders=(3.0, 5.0), cutoff=2, steps=300, n_branches=8, cycles=2.0)


def test_continuum_matches_the_branch_ensemble_in_its_coherent_part():
    m = ContinuumBSV(coupling=5e-3, **BASE)
    c = m.correlations()
    ref = m.branch_reference()["g"]
    assert np.max(np.abs(c["g2_coherent"] - ref)) < 0.1
    assert np.all(c["n"] >= c["n_coherent"] - 1e-18)
    assert np.all(c["incoherent_fraction"] > 0)


def test_the_gap_is_coupling_independent():
    a = ContinuumBSV(coupling=1e-2, **BASE).correlations()
    b = ContinuumBSV(coupling=2e-3, **BASE).correlations()
    assert np.max(np.abs(a["g2"] - b["g2"])) < 0.5
    assert np.max(np.abs(a["incoherent_fraction"] - b["incoherent_fraction"])) < 0.02


def test_cutoff_and_shapes():
    thin = ContinuumBSV(coupling=1e-2, **{**BASE, "cutoff": 1}).correlations()
    assert abs(thin["C2"][0, 0]) < 1e-30 and thin["C2"][0, 1] > 0
    m = ContinuumBSV(coupling=1e-2, **BASE)
    assert m._operators()["dim"] == 2 * 3 * 3
    psi = m.propagate_branch(0.5)
    assert abs(np.vdot(psi, psi) - 1) < 1e-6


def test_collective_share_law():
    """N identical emitters driven in phase: fluctuation share s1/[s1 + N(1 - s1)]."""
    import numpy as np

    from ultrafastq.qhhg.bsv_continuum import ContinuumBSV, collective_fluctuation_share, crossover_emitters
    kw = dict(orders=(3.0, 5.0), cutoff=1, steps=200, cycles=2.0, n_branches=16, coupling=5e-3)
    s1 = ContinuumBSV(**kw).correlations()["incoherent_fraction"]
    s3 = ContinuumBSV(**kw, n_emitters=3).correlations()["incoherent_fraction"]
    assert np.max(np.abs(s3 - collective_fluctuation_share(s1, 3))) < 1e-3
    assert abs(float(collective_fluctuation_share(0.5, 9)) - 0.1) < 1e-12
    assert abs(float(crossover_emitters(0.5)) - 9.0) < 1e-12
