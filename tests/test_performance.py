"""Scaling report: kernels time within plausible power laws and the report renders."""

from ultrafastq.benchmarks import scaling_report


def test_scaling_report_quick():
    rows = scaling_report(quick=True, include_fock=False)
    kernels = {r["kernel"]: r for r in rows}
    assert {"sfa_dipole", "gaussian_core", "bloch_messiah", "lcog_wigner", "ensemble_nodes"} <= set(kernels)
    for r in rows:
        assert len(r["sizes"]) == len(r["times"]) and all(t > 0 for t in r["times"])
        assert "exponent_asymptotic" in r and r["bottleneck"]
    # the O(n_t^2) loop and the O(K) evaluation are visible even at small sizes
    assert 1.2 < kernels["sfa_dipole"]["exponent"] < 2.5
    assert 0.6 < kernels["lcog_wigner"]["exponent"] < 1.4
    assert 0.5 < kernels["ensemble_nodes"]["exponent"] < 1.5
    import ultrafastq.benchmarks.performance as perf
    assert "O(n_t" in perf.__doc__ and "O(N" in perf.__doc__


def test_scaling_report_formats():
    rows = scaling_report(quick=True, include_fock=False, fmt="latex")
    assert rows.count("\\\\") == 5
