# SPDX-License-Identifier: MIT
"""Example objects for the classes whose constructors need arrays.

The adapters name an example constructor expression for every class they draw (``AdapterEntry.example``); the
docs' contact sheets and the tests build the objects from it with :func:`example_object`. A class whose constructor
needs arrays from a computation names one of the functions here; each imports what it calls when it runs.
"""

from __future__ import annotations

import importlib
from functools import lru_cache
from typing import Any

__all__ = ["example_object", "example_namespace", "kernel_source", "pair_source", "field_object", "fedvr_atom",
           "polarized_atom", "nondipole_atom", "ecs_atom", "tdcis_engine", "vector_tdcis_engine", "tdcasscf_engine",
           "molecular_channels"]

#: the namespaces an example expression may name
NAMESPACES = ("drivers", "media", "measure", "povm", "modes", "channels", "dynamics", "xray_qo", "fields", "sources",
              "qhhg", "hybrid", "atom_optics", "strong_field", "atto_interferometry", "applications", "propagation",
              "solids", "open_systems", "qedhhg", "states", "correlations", "ensembles",
              # layer 0: the pulses and engines of the tutorials
              "tdse3d", "manybody", "theory", "qed", "semiclassical", "nongaussian", "gaussian_multimode", "phasespace")
#: modules an example reaches through its namespace (``tdse3d.polarized.PolarizedPulse``)
SUBMODULES = ("tdse3d.polarized", "tdse3d.pulses", "tdse3d.irecs", "tdse3d.fedvr", "theory.bloch_quantum_optics",
              "theory.hubbard_hhg", "theory.harmonic_state", "manybody.vibronic", "manybody.molecular_channels")


def example_namespace() -> dict[str, Any]:
    """The names an example expression may use: the library's namespaces, NumPy as ``np``, this module as
    ``examples`` and the visual layer as ``viz``."""
    import numpy as np
    ns: dict[str, Any] = {n: importlib.import_module(f"ultrafastq.{n}") for n in NAMESPACES}
    for sub in SUBMODULES:                              # reached as attributes of their namespaces
        importlib.import_module(f"ultrafastq.{sub}")
    ns["np"] = np
    ns["examples"] = importlib.import_module(__name__)
    ns["viz"] = importlib.import_module("ultrafastq.viz")
    return ns


def example_object(expression: str) -> Any:
    """The object an example builds: an expression (``"drivers.BSVDriver(n_modes=2)"``), or statements ending in
    the expression of the object (``"ks = sources.two_level_source()\nqhhg.PairSource(ks.d_mean, ...)"``: an
    object built in steps is written out, not hidden in a helper). The examples are the library's own,
    written next to each adapter."""
    import ast
    ns = example_namespace()
    tree = ast.parse(expression, mode="exec")
    if len(tree.body) == 1 and isinstance(tree.body[0], ast.Expr):
        return eval(expression, ns)                     # noqa: S307 - the library's own example expressions
    *steps, last = tree.body
    if not isinstance(last, ast.Expr):
        raise ValueError(f"an example ends in the expression of its object: {expression!r}")
    exec(compile(ast.Module(body=steps, type_ignores=[]), "<example>", "exec"), ns)       # noqa: S102 - the same
    return eval(compile(ast.Expression(body=last.value), "<example>", "eval"), ns)        # noqa: S307


@lru_cache(maxsize=1)
def kernel_source() -> Any:
    """The driven two-level emitter as a kernel source (``sources.two_level_source()``, order 3)."""
    from ...sources import two_level_source
    return two_level_source()


@lru_cache(maxsize=1)
def pair_source() -> Any:
    """A pair source on the first three harmonics of the two-level emitter's kernel."""
    from ...qhhg import PairSource
    ks = kernel_source()
    return PairSource(ks.d_mean, ks.kernel, ks.t, 1.0, [1, 2, 3], ks.coupling)


def field_object() -> Any:
    """The field of a two-mode BSV driver on 1024 points (``fields.from_driver``)."""
    from ...drivers import BSVDriver
    from ...fields import from_driver
    return from_driver(BSVDriver(n_modes=2), 0.05, 0.057, n_t=1024)


# -- layer 0: small engines, built on small grids -------------------------------------------------------------------

@lru_cache(maxsize=1)
def _small_fedvr_grid() -> Any:
    import numpy as np

    from ...tdse3d.fedvr import FEDVRGrid
    return FEDVRGrid(np.arange(0.0, 30.0 + 1e-9, 2.0), 8)


def fedvr_atom() -> Any:
    """Hydrogen on a FE-DVR grid of 15 elements to 30 bohr (``tdse3d.TDSE3DFEDVR``)."""
    import numpy as np

    from ...tdse3d.fedvr import TDSE3DFEDVR
    return TDSE3DFEDVR(l_max=6, bounds=np.arange(0.0, 30.0 + 1e-9, 2.0), order=8, r_abs=22.0, width=8.0, n_bound=3,
                       l_bound=2)


def polarized_atom() -> Any:
    """Hydrogen in a polarized field, l ≤ 4, on 15 elements to 30 bohr (``tdse3d.PolarizedAtom``)."""
    import numpy as np

    from ...tdse3d.polarized import PolarizedAtom
    return PolarizedAtom(l_max=4, bounds=np.arange(0.0, 30.0 + 1e-9, 2.0), order=8, r_abs=22.0, width=8.0, n_bound=3,
                         l_bound=2)


def nondipole_atom() -> Any:
    """Hydrogen beyond the dipole approximation, l ≤ 4 (``tdse3d.NondipoleAtom``)."""
    import numpy as np

    from ...tdse3d.nondipole3d import NondipoleAtom
    return NondipoleAtom(l_max=4, m_max=1, bounds=np.arange(0.0, 30.0 + 1e-9, 2.0), order=8, r_abs=22.0, width=8.0,
                         n_bound=3, l_bound=2)


def ecs_atom() -> Any:
    """Hydrogen in the velocity gauge with exterior complex scaling beyond 20 bohr (``tdse3d.irecs``)."""
    import numpy as np

    from ...tdse3d.irecs import ECSRadialBasis, ECSVelocityAtom
    return ECSVelocityAtom(basis=ECSRadialBasis(np.arange(0.0, 20.0 + 1e-9, 2.0), order=8, R0=20.0, theta=0.4,
                                                n_inf=20, alpha=0.5), l_max=1, n_bound=2)


def tdcis_engine() -> Any:
    """TDCIS of hydrogen's 1s hole on a small grid (``manybody.TDCIS``)."""
    from ...manybody.hartree_fock import CentralPotentialReference
    from ...manybody.tdcis import TDCIS
    from ...tdse3d.potentials import Coulomb
    return TDCIS(CentralPotentialReference(Coulomb(1.0), _small_fedvr_grid()), hole_states=[(1, 0, 0.5, 0.5)],
                 spin="spin_orbital", l_max=2, e_cut=30.0)


def vector_tdcis_engine() -> Any:
    """TDCIS in a vector field, hydrogen's 1s hole (``manybody.VectorTDCIS``)."""
    from ...manybody.hartree_fock import CentralPotentialReference
    from ...manybody.tdcis_vector import VectorTDCIS
    from ...tdse3d.potentials import Coulomb
    return VectorTDCIS(CentralPotentialReference(Coulomb(1.0), _small_fedvr_grid()), hole_states=[(1, 0, 0.5, 0.5)],
                       spin="spin_orbital", l_max=2, e_cut=30.0)


@lru_cache(maxsize=1)
def _helium() -> Any:
    from ...manybody import hartree_fock
    return hartree_fock("He", r_max=20.0)


def tdcasscf_engine() -> Any:
    """TD-CASSCF of helium, partial waves l ≤ 1, one orbital (``manybody.TDCASSCF``)."""
    from ...manybody.tdcasscf import TDCASSCF, PartialWaveSpace
    return TDCASSCF(PartialWaveSpace(_helium(), 1), (0,))


@lru_cache(maxsize=1)
def molecular_channels() -> Any:
    """Helium as a one-centre molecule: single-centre Hartree-Fock and its 1s channel (``manybody``)."""
    from ...manybody.molecular_channels import (
        MolecularChannels,
        SingleCentreBasis,
        SingleCentreHF,
        space_without_nucleus,
    )
    he = _helium()
    basis = SingleCentreBasis(space_without_nucleus(he.grid, 2), [0], full_radial=True)
    hf = SingleCentreHF(basis, [(0.0, 2.0)], {0: 1}).scf(tol=1e-10, comm_tol=1e-8)
    return MolecularChannels(hf, [(0, 0)], e_cut=3.0)
