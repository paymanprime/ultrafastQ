"""Accuracy targets: consistency and validation against independent physics, each with a target."""
from ultrafastq.benchmarks import accuracy_targets


def test_targets_static_rows():
    rows = accuracy_targets()
    groups = {r["group"] for r in rows}
    assert groups == {"consistency", "validation"}
    assert all(r["target"] for r in rows)
    assert all(r["achieved"] for r in rows)
    assert any("tdse3d_hydrogen" in r["source"] for r in rows)
