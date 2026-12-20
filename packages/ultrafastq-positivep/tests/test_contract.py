"""The plugin against the contract of ultrafastQ's plugin API 1.0: the manifest, the representation protocol, its
moments, and the evidence it declares (its record, the core identity, its tests)."""
from pathlib import Path

import numpy as np
import ultrafastq_positivep as P
from ultrafastq.plugins import contract_check, read_manifest

ROOT = Path(__file__).resolve().parents[1]


def test_the_plugin_keeps_the_contract_of_plugin_api_1_0():
    P.register()
    r = contract_check(P.example(), manifest=ROOT / "pyproject.toml")
    assert r["passed"], r
    classes = {c for e in r["evidence"] for c in e.get("classes", {})}
    assert "CF" in classes and "identity" in classes


def test_the_manifest_of_the_module_is_the_manifest_of_the_project():
    assert read_manifest(P) == read_manifest(ROOT / "pyproject.toml")


def test_the_moments_follow_the_library_convention():
    m = P.positive_p_tmsv(0.6, 100000).moments()
    s, c = np.sinh(0.6), np.cosh(0.6)
    assert m.normal.shape == (2, 2) and m.pair.shape == (2, 2)
    assert abs(m.normal[0, 0] - s**2) < 0.05 and abs(m.pair[0, 1] - s * c) < 0.05
