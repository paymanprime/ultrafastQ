"""Refusal telemetry, backends and batching, structured Gaussian algebra, distributed execution, the
performance harness and the capacity matrix, and compressed-sensing tomography."""

import os
import tempfile

import numpy as np
import pytest

from ultrafastq.benchmarks import capacity_matrix, performance_dashboard, scaling_measurement
from ultrafastq.capability import (
    RefusalEvent,
    clear_refusals,
    enable_telemetry,
    record_refusal,
    refusal_log,
    refusal_report,
)
from ultrafastq.expdata import compressed_sensing_reconstruct, random_pauli_observables, sample_complexity
from ultrafastq.gaussian_multimode import (
    MultimodeGaussianState,
    StructuredCovariance,
    detect_structure,
    two_mode_squeezer_symplectic,
)
from ultrafastq.numerics import backend_report, batched, certification_allowed, contract_order2, set_backend
from ultrafastq.parallel_distributed import distributed_map, item_seed, resume


def test_refusal_telemetry_is_opt_in_local_and_ranked():
    clear_refusals()
    enable_telemetry(False)
    record_refusal(RefusalEvent("BudgetExceeded", "e", "t", "rank", 10, 5))
    assert refusal_log() == []                                                        # off by default
    enable_telemetry(True)
    record_refusal(RefusalEvent("BudgetExceeded", "hybrid", "state:H", "matter_rank", 128, 64))
    record_refusal(RefusalEvent("BudgetExceeded", "hybrid", "state:H", "matter_rank", 512, 64))
    record_refusal(RefusalEvent("BudgetExceeded", "qhhg", "pairs", "grid_points", 600, 400))
    rep = refusal_report()
    assert rep["n_events"] == 3 and rep["ranked"][0][0] == "matter_rank" and rep["ranked"][0][1]["max_ratio"] == 8.0
    assert len(rep["seeded_backlog"]) == 4 and all("note" in e.context for e in rep["seeded_backlog"])
    enable_telemetry(False)
    clear_refusals()


def test_backends_reference_and_batching():
    rep = {b.name: b for b in backend_report()}
    assert rep["numpy"].available and rep["numpy"].deterministic and certification_allowed()
    with pytest.raises(ValueError):
        set_backend("cuda")
    for name in ("jax", "torch"):
        if not rep[name].available:
            with pytest.raises(ImportError):
                set_backend(name)
    assert set_backend("numpy") == "numpy"
    rng = np.random.default_rng(0)
    K = rng.normal(size=(100, 100)) + 1j * rng.normal(size=(100, 100))
    K = K + K.conj().T
    t = np.linspace(0, 5, 100)
    E = np.exp(1j * np.outer([1.0, 2.0], t))
    w = np.full(100, t[1] - t[0])
    assert np.allclose(contract_order2(K, w, E), np.conj(E * w) @ K @ (E * w).T)
    assert batched(lambda x: x * 2, range(11), chunk=4) == [2 * x for x in range(11)]


def test_structured_gaussian_algebra_equals_dense_and_scales():
    S = two_mode_squeezer_symplectic(2, 0, 1, 0.5)
    blk = S @ (0.5 * np.eye(4)) @ S.T
    sc = StructuredCovariance.block([blk] * 500)                                    # 1000 modes
    nu = sc.symplectic_eigenvalues(k=4)
    assert np.allclose(nu, 0.5, atol=1e-10)                                          # pure: every symplectic eigenvalue is 1/2
    small = StructuredCovariance.block([blk] * 3)
    dense = MultimodeGaussianState(np.zeros(12), small.to_dense())
    assert np.isclose(small.log_negativity([0]), dense.log_negativity([0]), atol=1e-9)
    assert detect_structure(small.to_dense()).kind == "block"
    rng = np.random.default_rng(1)
    U = np.linalg.qr(rng.normal(size=(200, 2)))[0]
    lr = StructuredCovariance.lowrank_plus_diagonal(U, np.diag([0.8, -0.3]), np.full(200, 0.5))
    sm = lr.supermodes(2)
    assert np.allclose(np.sort(sm["weights"]), [-0.3, 0.8]) and detect_structure(lr.to_dense()).kind == "lowrank_plus_diagonal"
    assert np.allclose(lr.matvec(np.ones(200)), lr.to_dense() @ np.ones(200))
    with pytest.raises(Exception):
        StructuredCovariance.block([blk] * 5000).to_dense(budget_modes=100)


def _work(x, rng):
    return float(x + rng.normal())


def test_distributed_map_is_worker_invariant_and_resumable():
    work = _work
    a = distributed_map(work, range(12), workers=1, base_seed=3, chunk=4)
    b = distributed_map(work, range(12), workers=2, base_seed=3, chunk=5)
    assert a["results"] == b["results"] and b["provenance"]["workers"] == 2 and b["provenance"]["executor"] == "process"
    ck = os.path.join(tempfile.mkdtemp(), "ck.json")
    part = distributed_map(work, range(12), base_seed=3, chunk=4, checkpoint=ck)
    full = distributed_map(work, range(12), base_seed=3, chunk=4, checkpoint=ck)
    assert part["results"] == full["results"] == a["results"]
    assert part["provenance"]["resumed"] == 0 and full["provenance"]["resumed"] == 12     # a run that started without one
    assert item_seed(3, 4).normal() == item_seed(3, 4).normal() and item_seed(3, 4).normal() != item_seed(3, 5).normal()


def _draw_array(x, rng):
    return rng.normal(size=(2, 3)).astype(np.float32) + x


def _draw_record(x, rng):
    z = rng.normal(size=2) + 1j * rng.normal(size=2)
    return {"amp": z, "n": np.int64(x), "norm": np.float64(np.abs(z).sum()), "pair": (int(x), float(z.real[0])),
            "even": np.bool_(x % 2 == 0), "tags": ["a", None], 3: z[0]}


def _identical(a, b) -> bool:
    if isinstance(a, np.ndarray):
        return isinstance(b, np.ndarray) and a.dtype == b.dtype and a.shape == b.shape and bool(np.array_equal(a, b))
    if isinstance(a, dict):
        return type(b) is dict and list(a) == list(b) and all(_identical(a[k], b[k]) for k in a)
    if isinstance(a, (list, tuple)):
        return type(b) is type(a) and len(a) == len(b) and all(_identical(x, y) for x, y in zip(a, b))
    return type(b) is type(a) and a == b


@pytest.mark.parametrize("fn", [_work, _draw_array, _draw_record])
def test_a_resumed_run_equals_an_uninterrupted_one(tmp_path, fn):
    """A run interrupted after its first chunk and resumed from the checkpoint returns what an uninterrupted run
    returns, value for value and type for type: arrays with their dtype and shape, complex arrays, NumPy scalars,
    tuples and mappings."""
    import json
    whole = distributed_map(fn, range(8), base_seed=11, chunk=3)
    ck = tmp_path / "ck.json"
    first = distributed_map(fn, range(8), base_seed=11, chunk=3, checkpoint=str(ck))
    assert first["provenance"]["resumed"] == 0 and all(_identical(a, b) for a, b in zip(whole["results"], first["results"]))
    saved = json.loads(ck.read_text())
    saved["results"] = {k: v for k, v in saved["results"].items() if int(k) < 3}             # the state after the first chunk
    ck.write_text(json.dumps(saved))
    again = distributed_map(fn, range(8), base_seed=11, chunk=3, checkpoint=str(ck))
    assert again["provenance"]["resumed"] == 3 and len(again["provenance"]["chunk_seconds"]) == 2
    assert all(_identical(a, b) for a, b in zip(whole["results"], again["results"]))
    restored = resume(str(ck))
    assert sorted(restored["results"]) == list(range(8)) and _identical(restored["results"][5], whole["results"][5])
    assert resume(str(tmp_path / "none.json")) is None
    with pytest.raises(ValueError, match="another run"):                                     # another seed
        distributed_map(fn, range(8), base_seed=12, chunk=3, checkpoint=str(ck))
    with pytest.raises(ValueError, match="another run"):                                     # another number of items
        distributed_map(fn, range(9), base_seed=11, chunk=3, checkpoint=str(ck))


def test_performance_harness_and_capacity_matrix():
    rec = scaling_measurement(lambda n: np.linalg.matrix_power(np.eye(n), 2), [64, 128, 256], 2.0, name="matmul", repeats=1)
    assert rec.kernel == "matmul" and len(rec.seconds) == 3 and rec.date and rec.machine
    synthetic = scaling_measurement(lambda n: None, [1, 2, 4], 0.0, name="null", repeats=1)
    rows = performance_dashboard([rec], history=[rec])["rows"]
    assert rows[0]["prefactor_ratio"] == pytest.approx(1.0) and not rows[0]["regression"]
    cap = capacity_matrix([rec, synthetic])
    outcomes = {r.core.split(" ")[0]: r.outcome for r in cap}
    assert outcomes["gaussian_multimode"] == "widened" and outcomes["hybrid"] == "widened"   # held until S3.2 measured it
    assert all(r.identity and r.physics_regime for r in cap)


def test_compressed_sensing_recovers_a_low_rank_state():
    rng = np.random.default_rng(4)
    d = 16
    psi = rng.normal(size=d) + 1j * rng.normal(size=d)
    psi /= np.linalg.norm(psi)
    rho_true = np.outer(psi, psi.conj())
    sc = sample_complexity(d, 1)
    assert sc["compressed"] < sc["full_tomography"] and sc["saving"] > 1.0
    ops = random_pauli_observables(d, sc["compressed"], rng)
    y = [float(np.real(np.trace(rho_true @ O))) for O in ops]
    rho, rep = compressed_sensing_reconstruct(ops, y, d, rank=1, iterations=800, model=rho_true)
    assert rep.fidelity_to_model > 0.995 and np.isclose(np.trace(rho).real, 1.0) and np.linalg.eigvalsh(rho).min() > -1e-10
