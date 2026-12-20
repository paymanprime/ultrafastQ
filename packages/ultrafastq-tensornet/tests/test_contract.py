"""The plugin against the contract of ultrafastQ's plugin API 1.0: the manifest, the representation protocol (an MPS of
matter refuses field moments, a declared refusal), and the evidence it declares (its record, its tests)."""
from pathlib import Path

import pytest
import ultrafastq_tensornet as T
from ultrafastq.plugins import contract_check, read_manifest

ROOT = Path(__file__).resolve().parents[1]


def test_the_plugin_keeps_the_contract_of_plugin_api_1_0():
    T.register()
    r = contract_check(T.example(), manifest=ROOT / "pyproject.toml")
    assert r["passed"], r
    assert any(e["test"] == "records/tensornet_heisenberg_ed" and e["classes"] == {"CF": 4} for e in r["evidence"])


def test_the_manifest_of_the_module_is_the_manifest_of_the_project():
    assert read_manifest(T) == read_manifest(ROOT / "pyproject.toml")


def test_an_mps_of_matter_refuses_field_moments():
    with pytest.raises(NotImplementedError):
        T.example().moments()
