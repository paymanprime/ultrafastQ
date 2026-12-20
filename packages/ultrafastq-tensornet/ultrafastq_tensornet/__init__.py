"""A matrix-product-state representation for ultrafastQ, from outside the library (plugin API 1.0).

Everything this package touches in ultrafastQ is public: the state protocol, the conversion lattice, the
capability registry, the plugin registry.  If it needed anything else, that would be a defect in the extension API.
The manifest (``PLUGIN_MANIFEST``, the same as ``[tool.ultrafastq.plugin]`` of pyproject.toml) declares its evidence:
the validation record :class:`HeisenbergRecord` (exact diagonalization) and the package's tests.
"""

from __future__ import annotations

from .records import HeisenbergRecord, heisenberg_ground_state
from .state import MatrixProductState, mps_from_dense

__version__ = "0.2.0"

#: The manifest of the plugin (plugin API 1.0).
PLUGIN_MANIFEST = {"name": "ultrafastq-tensornet", "api": "1.0", "kind": "representation",
                   "level": "matter/matrix-product-state",
                   "approximations": ["SVD truncation to a bond dimension, with the discarded weight reported"],
                   "capabilities": ["expect", "two_point", "entanglement_entropy", "dense"],
                   "evidence": ["records/tensornet_heisenberg_ed", "tests/test_tensornet.py", "tests/test_contract.py"]}

__all__ = ["MatrixProductState", "mps_from_dense", "HeisenbergRecord", "heisenberg_ground_state", "example", "register",
           "PLUGIN_MANIFEST"]


def example() -> MatrixProductState:
    """The ground state of a four-site Heisenberg chain as an MPS: the object the contract harness checks."""
    psi, _ = heisenberg_ground_state(4)
    return mps_from_dense(psi, 2, 4)


def register() -> dict:
    """Entry point: register the representation's conversion edges and capability with the library, and, for plugin
    API 1.0, the representation and its validation record in the plugin registry."""
    from ultrafastq.capability import Capability, CostModel, register_capability
    from ultrafastq.plugins import register_plugin
    from ultrafastq.states.convert import CONVERSIONS, REPRESENTATIONS, register_conversion, register_representation

    if "MPS" not in REPRESENTATIONS:
        register_representation("MPS", lambda st: type(st).__name__ == "MatrixProductState")
    if ("MPS", "dense") not in CONVERSIONS:
        register_conversion("MPS", "dense", lambda st, budget, **kw: st.to_dense(**kw))
    try:
        register_capability(Capability("ultrafastq_tensornet.MatrixProductState", frozenset({"state:MPS", "matter_correlators"}),
                                       frozenset({"carrier:site"}), {"sites": (1, 200), "bond_dimension": (1, 1024)},
                                       CostModel("sites * chi^3", 1.0), provenance="derived", flags=("plugin", "svd_compressed")))
    except ValueError:
        pass
    register_plugin("representation", "ultrafastq_tensornet.MatrixProductState", MatrixProductState)
    register_plugin("validator", "tensornet_heisenberg_ed", HeisenbergRecord())
    return {"representation": "MPS", "conversions": [("MPS", "dense")], "capability": "ultrafastq_tensornet.MatrixProductState",
            "api_defects_found": ["states.convert.register_representation was missing and was added to the library"],
            "plugins": {"representation": "ultrafastq_tensornet.MatrixProductState", "validator": "tensornet_heisenberg_ed"}}
