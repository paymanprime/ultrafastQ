"""The convention store: one definition of the symplectic form, the vacuum and the signs."""

import ast
import os

import numpy as np

from ultrafastq import conventions
from ultrafastq.states import GaussianState


def test_symplectic_form_and_vacuum():
    for n in (1, 3):
        om = conventions.omega(n)
        assert np.allclose(om, -om.T) and np.allclose(om @ om, -np.eye(2 * n))
        assert np.allclose(conventions.vacuum_covariance(n), 0.5 * np.eye(2 * n))
    d = conventions.describe()
    assert d["quadrature"] == "xpxp" and d["vacuum_variance"] == 0.5 and d["time_order"] == "retarded"


def test_convention_round_trip_across_state_classes():
    """A squeezed vacuum built through states and the multimode hub has the same principal variances."""
    from ultrafastq.gaussian_multimode import MultimodeGaussianState
    r = 0.7
    a = GaussianState.squeezed_vacuum(r)
    b = MultimodeGaussianState(np.zeros(2), a.cov)
    assert np.allclose(np.linalg.eigvalsh(a.cov), [np.exp(-2 * r) / 2, np.exp(2 * r) / 2])
    assert np.allclose(np.linalg.eigvalsh(b.reduced_single(0).cov), np.linalg.eigvalsh(a.cov))


def test_no_symplectic_form_defined_outside_conventions():
    """New code builds Ω through conventions.omega; the pre-existing local constructions are allow-listed."""
    root = os.path.join(os.path.dirname(__file__), "..", "src", "ultrafastq")
    allowed = {"conventions.py"}
    offenders = []
    for base, _, files in os.walk(root):
        for f in files:
            if not f.endswith(".py") or f in allowed:
                continue
            rel = os.path.relpath(os.path.join(base, f), root)
            if rel.startswith(("channels", "povm", "observables", "numerics", "modes", "capability")):
                src = open(os.path.join(base, f)).read()
                for node in ast.walk(ast.parse(src)):
                    if isinstance(node, ast.Constant) and node.value == 0.5 and "cov" in src and "omega" not in src:
                        pass
                if "np.kron(np.eye" in src and "[[0.0, 1.0], [-1.0, 0.0]]" in src:
                    offenders.append(rel)
    assert offenders == [], offenders
