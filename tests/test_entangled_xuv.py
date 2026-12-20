"""Watch-list item attosecond_entangled_xuv: conditioned covariances, witnesses and shot budgets."""
import numpy as np

from ultrafastq.qhhg import (
    certification_rate,
    condition_on_homodyne,
    duan_variances,
    entanglement_witnesses,
    logarithmic_negativity,
    partial_transpose,
    ppt_symplectic_eigenvalue,
    three_mode_shared_drive,
    three_mode_squeezed_chain,
    two_mode_squeezed_covariance,
    witness_shot_budget,
)


def test_two_mode_squeezed_witnesses():
    for r in (0.0, 0.4, 1.0):
        cov = two_mode_squeezed_covariance(r)
        w = entanglement_witnesses(cov)
        assert abs(w["duan"] - 2 * np.exp(-2 * r)) < 1e-9
        assert abs(w["log_negativity"] - 2 * r) < 1e-9
        assert abs(w["purity"] - 1) < 1e-9
        assert w["entangled"] == (r > 0)
        assert abs(ppt_symplectic_eigenvalue(cov) - 0.5 * np.exp(-2 * r)) < 1e-9
    v = two_mode_squeezed_covariance(0.5)
    assert np.allclose(partial_transpose(partial_transpose(v)), v)
    assert abs(logarithmic_negativity(two_mode_squeezed_covariance(0.0, thermal=1.0))) < 1e-12


def test_conditioning():
    chain = three_mode_squeezed_chain(0.7, 0.5)
    assert chain.shape == (6, 6)
    pair = chain[np.ix_([0, 1, 2, 3], [0, 1, 2, 3])]
    assert not entanglement_witnesses(pair)["entangled"]
    for q in ("x", "p"):
        cond = condition_on_homodyne(chain, 2, quadrature=q)
        assert cond.shape == (4, 4)
        assert entanglement_witnesses(cond)["entangled"]
    classical = three_mode_shared_drive(0.9, 0.7, 1.5)
    cond = condition_on_homodyne(classical, 2)
    assert not entanglement_witnesses(cond)["entangled"]
    assert abs(entanglement_witnesses(cond)["purity"] - 1) < 1e-9
    wide = condition_on_homodyne(classical, 2, resolution=1e6)
    assert np.allclose(wide, classical[np.ix_([0, 1, 2, 3], [0, 1, 2, 3])], atol=1e-4)


def test_shot_budget():
    cov = condition_on_homodyne(three_mode_squeezed_chain(0.6, 0.6), 2)
    d = duan_variances(cov)
    assert abs(d["sum"] - entanglement_witnesses(cov)["duan"]) < 1e-12
    b = witness_shot_budget(cov, n_sigma=3.0)
    assert b["certifiable"] and b["total_shots"] == 2 * b["shots_per_setting"]
    n = int(np.ceil(b["shots_per_setting"]))
    assert certification_rate(cov, n, n_trials=300, seed=3) > 0.9
    assert not witness_shot_budget(two_mode_squeezed_covariance(0.0), n_sigma=3.0)["certifiable"]
    small = witness_shot_budget(two_mode_squeezed_covariance(0.05), n_sigma=3.0)["shots_per_setting"]
    large = witness_shot_budget(two_mode_squeezed_covariance(0.5), n_sigma=3.0)["shots_per_setting"]
    assert small > 10 * large
