"""ultrafastq-positivep: a positive-P (Drummond–Gardiner) sampler as an external representation (archetype A3; plugin
API 1.0). The sampler draws (α, β*) pairs for states with a classical P function (coherent, thermal, their mixtures) and
for a two-mode squeezed vacuum by the exact Gaussian positive-P kernel; moments come with statistical error bars. Its
capability is flagged ``no_squeezing_claims``: the planner will never route a squeezing or minimum-variance query to it
— sampled normally ordered moments cannot certify below-vacuum noise at finite sample size (S5.C). The manifest
(``PLUGIN_MANIFEST``, the same as ``[tool.ultrafastq.plugin]`` of pyproject.toml) declares its evidence: the validation
record :class:`MomentsRecord`, the core identity ``positive_p_thermal_vs_gaussian_core`` and the package's tests."""

from __future__ import annotations

from .records import MomentsRecord
from .sampler import PositivePSamples, positive_p_thermal, positive_p_tmsv, sampled_moments

__version__ = "0.2.0"

#: The manifest of the plugin (plugin API 1.0).
PLUGIN_MANIFEST = {"name": "ultrafastq-positivep", "api": "1.0", "kind": "representation",
                   "level": "states/positive-p-sampling",
                   "approximations": ["stochastic sampling: moments with standard errors",
                                      "the exact Gaussian positive-P kernel of the two-mode squeezed vacuum"],
                   "capabilities": ["moments:2", "no_squeezing_claims"],
                   "evidence": ["records/positivep_moments", "identities/positive_p_thermal_vs_gaussian_core",
                                "tests/test_positivep.py", "tests/test_contract.py"]}


def example() -> PositivePSamples:
    """A small sample of a thermal state (two photons on average): the object the contract harness checks."""
    return positive_p_thermal(2.0, 2000)


def register() -> dict:
    """The entry point: the representation and its conversion to moments, the capability, and, for plugin API 1.0, the
    representation and the validation record in the plugin registry."""
    from ultrafastq.capability import Capability, CostModel, register_capability
    from ultrafastq.plugins import register_plugin
    from ultrafastq.states.convert import CONVERSIONS, REPRESENTATIONS, register_conversion, register_representation

    if "positive_p" not in REPRESENTATIONS:
        register_representation("positive_p", lambda st: type(st).__name__ == "PositivePSamples")
    if ("positive_p", "moments") not in CONVERSIONS:
        register_conversion("positive_p", "moments", lambda st, budget, **kw: sampled_moments(st, **kw))
    try:
        register_capability(Capability("ultrafastq_positivep.PositivePSamples", frozenset({"state:positive_p", "mean_photon_number", "g2"}),
                                       frozenset({"carrier:frequency"}), {"n_samples": (100, 10_000_000)},
                                       CostModel("n_samples * modes", 1.0), provenance="derived",
                                       flags=("plugin", "stochastic", "no_squeezing_claims")))
    except ValueError:
        pass
    register_plugin("representation", "ultrafastq_positivep.PositivePSamples", PositivePSamples)
    register_plugin("validator", "positivep_moments", MomentsRecord())
    return {"representation": "positive_p", "conversions": [("positive_p", "moments")],
            "capability": "ultrafastq_positivep.PositivePSamples", "flags": ["no_squeezing_claims"],
            "plugins": {"representation": "ultrafastq_positivep.PositivePSamples", "validator": "positivep_moments"}}


__all__ = ["PositivePSamples", "positive_p_thermal", "positive_p_tmsv", "sampled_moments", "MomentsRecord", "example",
           "register", "PLUGIN_MANIFEST"]
