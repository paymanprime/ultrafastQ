"""Environments, containers and determinism. The locked environments pin every requirement with hashes and were written
by the recorded commands; the container definitions install them; the source keeps the determinism rules; the repeat
check reproduces a record bit for bit."""
import pickle
import re
from pathlib import Path

import pytest

from ultrafastq import determinism as D
from ultrafastq import release as R

ROOT = Path(__file__).resolve().parents[1]


def test_the_locked_environments_are_complete_and_consistent():
    rep = R.lock_report(ROOT)
    assert rep["problems"] == [], rep["problems"]
    assert set(rep["locks"]) == set(R.LOCKS) and R.LOCK_PYTHON == "3.12"
    for name in R.LOCKS:
        text = (ROOT / "requirements" / f"{name}.txt").read_text()
        assert " ".join(R.lock_command(name)) in text                       # regenerated exactly by tools/update_locks.py
        assert re.search(r"^numpy==", text, re.M) and re.search(r"^scipy==", text, re.M)
    assert rep["locks"]["validation"]["pins"] > rep["locks"]["test"]["pins"] > rep["locks"]["core"]["pins"]


def test_the_container_definitions_install_the_locked_environments():
    d = ROOT / "docker"
    cpu, tex, cuda, qprop = ((d / f).read_text() for f in ("Dockerfile", "Dockerfile.tex", "Dockerfile.cuda", "Dockerfile.qprop"))
    assert "--require-hashes --no-deps -r /tmp/requirements.txt" in cpu and "requirements/validation.txt" in cpu
    assert "requirements/paper.txt" in tex and "texlive-publishers" in tex and '"paper", "check"' in tex
    assert "requirements/cuda.txt" in cuda and "--require-hashes" in cuda
    refs = (ROOT / "src/ultrafastq/benchmarks/data/external/references.json").read_text()
    sha = re.search(r'"qprop_source_sha256": "([0-9a-f]{64})"', refs).group(1)      # the tarball the rounds built
    assert sha in qprop and "sha256sum -c" in qprop and sha in (ROOT / "apptainer/qprop.def").read_text()
    for text in (cpu, tex, cuda):
        assert all(f"{v}=1" in text for v in D.THREAD_VARIABLES)
    sif = (ROOT / "apptainer/ultrafastq.def").read_text()
    assert "From: ghcr.io/ultrafastq/ultrafastq:{{ VERSION }}" in sif and "%arguments" in sif
    assert (ROOT / "apptainer/qprop.def").is_file()
    ignore = (ROOT / ".dockerignore").read_text()
    assert ".pytest_cache" in ignore and "__pycache__" in ignore


def test_the_workflows_build_the_images_and_use_the_locks():
    wf = ROOT / ".github/workflows"
    if not wf.is_dir():
        pytest.skip("the CI workflows are not in this checkout")
    rel = (wf / "release.yml").read_text()
    assert "docker/build-push-action" in rel and "ghcr.io/ultrafastq/ultrafastq" in rel and "images.txt" in rel
    ci = (wf / "ci.yml").read_text()
    assert "--require-hashes --no-deps -r requirements/validation.txt" in ci and "ultrafastq release locks" in ci
    assert "docker/Dockerfile.cuda" in (wf / "containers.yml").read_text()


def test_the_determinism_rules_hold():
    rep = D.scan()
    assert rep["problems"] == [], rep["problems"]
    assert rep["global_state"] == [] and rep["fastmath"] == [] and rep["arpack"] == []
    assert rep["unseeded"] == sorted(D.UNSEEDED_DEFAULTS)


def test_the_determinism_scan_finds_violations(tmp_path):
    (tmp_path / "bad.py").write_text("import numpy as np\nimport random\n\n\ndef f():\n    np.random.seed(1)\n"
                                     "    return np.random.default_rng().normal()\n")
    (tmp_path / "kern.py").write_text("from numba import njit\n\n\n@njit(fastmath=True)\ndef g(x):\n    return x\n")
    (tmp_path / "eig.py").write_text("from scipy.sparse.linalg import eigsh\n\n\ndef h(a):\n    return eigsh(a, k=1)\n\n\n"
                                     "def k(a, v):\n    return eigsh(a, k=1, v0=v)\n")
    # a generator built from a parameter whose default is None draws from the operating system's entropy as well; a
    # parameter with a seed as its default, and a generator passed on as an object, do not
    (tmp_path / "param.py").write_text("import numpy as np\n\n\nclass C:\n    def sample(self, n, rng=None):\n"
                                       "        rng = np.random.default_rng(rng)\n        return rng.normal(size=n)\n\n\n"
                                       "def keyword(n, seed=None):\n    return np.random.default_rng(seed=seed).normal(size=n)\n\n\n"
                                       "def seeded(n, seed=0):\n    return np.random.default_rng(seed).normal(size=n)\n\n\n"
                                       "def passed(n, rng):\n    return np.random.default_rng(rng).normal(size=n)\n")
    rep = D.scan(tmp_path)
    assert rep["arpack"] == ["eig.py:5: eigsh() without v0"]
    assert any("import random" in g for g in rep["global_state"]) and any("np.random.seed" in g for g in rep["global_state"])
    assert rep["fastmath"] and ("bad.py", "f") in rep["unseeded"]
    assert ("param.py", "C.sample") in rep["unseeded"] and ("param.py", "keyword") in rep["unseeded"]
    assert ("param.py", "seeded") not in rep["unseeded"] and ("param.py", "passed") not in rep["unseeded"]
    assert any("not in UNSEEDED_DEFAULTS" in p for p in rep["problems"])


def test_pin_threads():
    env = {"OMP_NUM_THREADS": "8"}
    old = D.pin_threads(1, env)
    assert old["OMP_NUM_THREADS"] == "8" and all(env[v] == "1" for v in D.THREAD_VARIABLES)


def test_the_repeat_check_reproduces_a_record(validation_suite, tmp_path):
    """Two runs on this machine give a record bit for bit.  Against the stored suite, which another processor may have
    computed, no verdict changes and a value moves by round-off at most (1.3e-16 was measured between two processors
    for a check of spasibko2017)."""
    ref = tmp_path / "suite.pkl"
    ref.write_bytes(pickle.dumps(validation_suite))
    first = tmp_path / "first.pkl"
    rep = D.repeat_check(str(ref), ["spasibko2017", "heimerl2024"], src=str(ROOT / "src"), save=str(first))
    assert not rep["errors"] and sorted(rep["identical"] + rep["differ"]) == ["heimerl2024", "spasibko2017"]
    for key in rep["differ"]:
        assert all(what == "value" and rel is not None and rel < 1e-9 for _, what, rel in rep["records"][key]["diffs"]), \
            rep["records"][key]
    again = D.repeat_check(str(first), ["spasibko2017"], src=str(ROOT / "src"))
    assert again["identical"] == ["spasibko2017"] and not again["differ"] and not again["errors"]


def test_the_eigensolvers_repeat_bit_for_bit():
    """ARPACK draws a random start vector, with which the QED engine's model atom and the 3D TDSE's bound states repeat
    only to round-off between two calls. With a fixed start vector they repeat exactly."""
    from ultrafastq.qedhhg import ElectronGrid, ModelAtom
    from ultrafastq.tdse3d.fedvr import FEDVRGrid, fedvr_bound_states
    from ultrafastq.tdse3d.potentials import Coulomb
    atom = ModelAtom(ElectronGrid(length=40.0, spacing=0.5))
    a, b = atom.ground_state(), atom.ground_state()
    assert a["energy"] == b["energy"] and (a["psi"] == b["psi"]).all()
    import numpy as np
    g = FEDVRGrid(np.linspace(0.0, 30.0, 16), order=8)
    e1, c1 = fedvr_bound_states(g, Coulomb(), 0, k=2)
    e2, c2 = fedvr_bound_states(g, Coulomb(), 0, k=2)
    assert (e1 == e2).all() and (c1 == c2).all() and abs(e1[0] + 0.5) < 1e-6

