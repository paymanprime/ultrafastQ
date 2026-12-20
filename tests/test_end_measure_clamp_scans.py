"""The end measure at the edges of the range and its statuses, the saturation of the TDSE media in the clamp scans, the
reproduction's comparison of outputs that predate a key, the workers of parallel.map, and the records of the two rounds."""
import json

import numpy as np
import pytest


def _spectrum(h, end, floor_db):
    """A plateau at 0 dB to ``end``, a fall of 3 dB per order, and a flat floor ``floor_db`` below the plateau."""
    s = np.where(h <= end, 0.0, -3.0 * (h - end))
    return 10.0 ** (np.maximum(s, -float(floor_db)) / 10.0)


def test_moving_average_shortens_its_window_at_the_ends():
    from ultrafastq.numerics.spectra import moving_average
    y = np.full(9, -40.0)
    assert np.allclose(moving_average(y, 5), y, rtol=0, atol=1e-12)      # a constant stays constant up to the ends
    assert np.allclose(moving_average(np.arange(6.0), 3), [0.5, 1.0, 2.0, 3.0, 4.0, 4.5])
    z = np.convolve(y, np.ones(5) / 5, mode="same")                      # the zero-padded average: 0.6 and 0.8 of it
    assert np.allclose(z[[0, 1, -2, -1]], [-24.0, -32.0, -32.0, -24.0])
    assert moving_average(y, 1) is not None and np.array_equal(moving_average(y, 1), y)


def test_a_floor_at_the_top_reads_as_plateau_only_with_zero_padding():
    """A floor 40 dB below the plateau, the band's threshold 25 dB below: the zero-padded average lifts the last two
    samples to -24 and -32 dB, so the unshortened end is the top of the range; the shortened one is the true end."""
    from ultrafastq.semiclassical.sfa import spectrum_cutoff
    h = np.arange(0.0, 200.25, 0.25)
    S = _spectrum(h, 60.0, 40.0)
    unshortened = spectrum_cutoff(h, S, plateau_band=(11.0, 55.0))
    fixed = spectrum_cutoff(h, S, plateau_band=(11.0, 55.0), edges="shortened")
    assert unshortened == pytest.approx(200.0)
    assert 60.0 < fixed < 70.0
    with pytest.raises(ValueError):
        spectrum_cutoff(h, S, plateau_band=(11.0, 55.0), edges="mirror")


def test_measured_end_tells_capped_from_floor():
    from ultrafastq.semiclassical.sfa import measured_end
    h = np.arange(0.0, 200.25, 0.25)
    ok = measured_end(h, _spectrum(h, 60.0, 60.0), plateau_band=(11.0, 55.0), n_c_max=55.0)
    assert ok.status == "ok" and 60.0 < ok.value < 70.0
    flat = _spectrum(h, 60.0, 10.0)                                       # a floor 10 dB down: never 25 dB below the plateau
    assert measured_end(h, flat, plateau_band=(11.0, 55.0)).status == "capped"          # without the member's cutoff
    fl = measured_end(h, flat, plateau_band=(11.0, 55.0), n_c_max=55.0)               # the range has the headroom 110.5
    assert fl.status == "floor" and not fl.ok
    cap = measured_end(h, flat, plateau_band=(11.0, 55.0), n_c_max=130.0)             # headroom 208 above the top: too short
    assert cap.status == "capped"
    # a member whose cutoff N_c lies beyond the top: its plateau's images fold back down to 2 top - N_c
    S = _spectrum(h, 60.0, 60.0)                                          # its end lies at H68
    assert measured_end(h, S, plateau_band=(11.0, 55.0), n_c_max=340.0).status == "capped"    # images down to H60
    assert measured_end(h, S, plateau_band=(11.0, 55.0), n_c_max=250.0).status == "ok"        # images above H150 only


def test_clamp_scans_take_the_ground_state_depletion():
    from ultrafastq.casestudies import _depletion
    assert _depletion({"ionization_fraction": 0.3, "ground_state_depletion": 0.5}) == 0.5
    assert _depletion({"ionization_fraction": 0.3}) == 0.3                          # the SFA reports only its ionization
    assert _depletion({"ionization_fraction": 0.3, "ground_state_depletion": None}) == 0.3


def test_a_key_only_the_rerun_writes_is_added_not_a_difference(tmp_path):
    from ultrafastq.reproduce import compare_files
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    a.write_text(json.dumps({"x": 1.0, "rows": [{"y": 2.0}]}))
    b.write_text(json.dumps({"x": 1.0, "rows": [{"y": 2.0, "n_samples": 24}], "label": "p"}))
    c = compare_files(a, b)
    assert c["status"] == "within" and sorted(c["added"]) == ["/label", "/rows/0/n_samples"]
    b.write_text(json.dumps({"rows": [{"y": 2.0}]}))                                 # a key the rerun lacks still differs
    assert compare_files(a, b)["status"] == "differs"


def test_parallel_map_starts_no_more_workers_than_items(monkeypatch):
    import concurrent.futures as cf

    from ultrafastq import parallel
    seen = []
    real = cf.ThreadPoolExecutor

    class Spy(real):
        def __init__(self, max_workers=None, **kw):
            seen.append(max_workers)
            super().__init__(max_workers=max_workers, **kw)
    monkeypatch.setattr(cf, "ThreadPoolExecutor", Spy)
    assert parallel.map(abs, [-1, -2, -3], jobs=64, backend="threads") == [1, 2, 3]
    assert seen == [3]


def test_the_runs_of_2026_10_15():
    """The two sets of runs returned 2026-10-15 compute their checks from their packaged analyses, every check carries
    its metadata, and the checks that fail are the recorded ones."""
    from ultrafastq.benchmarks import limits
    from ultrafastq.benchmarks.long_runs import set_checks
    from ultrafastq.benchmarks.validation import _CHECK_META, KNOWN_FAILURES
    for name, n in (("headroom_replicas", 23), ("bunching_400_samples", 14)):
        res = set_checks(name)
        assert len(res) == n
        for r in res:
            assert (r.benchmark, r.check) in _CHECK_META, r.check
            assert (r.passed or (r.benchmark, r.check) in KNOWN_FAILURES
                    or limits.status(r.benchmark, r.check, bool(r.passed)) != "check"), r.check
    r9 = {r.check: r for r in set_checks("headroom_replicas")}
    assert r9["velocity_rows_with_the_output_by_the_headroom_match_qprop"].passed and r9["velocity_rows_with_the_output_by_the_headroom_match_qprop"].computed < 0.02
    assert r9["xenon_c_in_the_band_with_the_output_by_the_headroom"].computed == pytest.approx(1.42, abs=0.01)
    r10 = {r.check: r for r in set_checks("bunching_400_samples")}
    assert not r10["prediction_877f0f4a_within_its_budget"].passed                  # the registered rule: |pull| <= 2
    assert r10["prediction_877f0f4a_within_its_budget"].computed == pytest.approx(4.37, abs=0.01)   # as the registry scored it
