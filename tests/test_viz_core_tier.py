"""The visual layer in the core tier: its tier, the names of its registrars and scene types, and the types of its
public signatures."""
import re
from pathlib import Path

import pytest

from ultrafastq import api_stability, viz

ROOT = Path(__file__).resolve().parents[1]

#: each public name with the module that defines it, under that same name
DEFINED = {"register_glyph": "ultrafastq.viz.glyphs", "MechanismView": "ultrafastq.viz.mechanisms.registry",
           "ViewParam": "ultrafastq.viz.mechanisms.registry", "AdapterSpec": "ultrafastq.viz.adapters.spec",
           "card_scene": "ultrafastq.viz.cards", "EnergyLevel": "ultrafastq.viz.scene"}
#: names the layer does not export: each would be a second name of one of the above, or collide with another object
NOT_NAMES = ("glyph", "View", "ParamSpec", "Spec", "card", "Level")


def test_the_layer_is_in_the_core_tier():
    assert api_stability.stability("viz") == "core" and api_stability.stability("viz.draw") == "core"
    assert "viz" in api_stability.CORE and "viz" not in api_stability.EXPERIMENTAL
    assert "viz" not in api_stability.PROMOTION_CANDIDATES
    assert "`viz`" in (ROOT / "DEPRECATION_POLICY.md").read_text(encoding="utf-8").split("## Promotion rule")[0]


@pytest.mark.parametrize("name", sorted(DEFINED))
def test_a_public_name_is_the_name_of_its_definition(name):
    obj = getattr(viz, name)
    assert name in viz.__all__ and obj.__name__ == obj.__qualname__ == name and obj.__module__ == DEFINED[name]


@pytest.mark.parametrize("name", NOT_NAMES)
def test_no_second_name(name):
    assert name not in viz.__all__ and not hasattr(viz, name)


def test_the_types_of_the_public_signatures_are_exported():
    for name in ("FieldSpec", "UnitSpec", "Computed", "InsetSpec", "GlyphSpec", "Theme", "ViewParam", "AdapterSpec"):
        assert name in viz.__all__ and isinstance(getattr(viz, name), type), name


def test_the_library_uses_only_the_public_names():
    """No module of the package, no file of the plugin template, no test, no tool and no tutorial imports or calls a
    name the layer does not export."""
    names = "|".join(NOT_NAMES)
    pattern = re.compile(rf"from ultrafastq\.viz[\w.]* import [^\n]*\b({names})\b(?!_)|\bviz\.({names})\b(?!_)")
    hits = [f"{p.relative_to(ROOT)}:{i}" for d in ("src", "tests", "tools", "tutorials/_sources")
            for p in sorted((ROOT / d).rglob("*")) if p.suffix in (".py", ".tmpl") and p.name != Path(__file__).name
            for i, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1) if pattern.search(line)]
    assert not hits, hits
