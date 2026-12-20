# SPDX-License-Identifier: MIT
"""Structure data of linear molecules through PySCF, an optional dependency.

:func:`linear_molecule_from_pyscf` runs a self-consistent field (ROHF by default) for atoms on the z axis (positions
in bohr) and returns:
* the point charges in the form of ``tdse3d.molecular`` (``centres``);
* the nuclear repulsion and the total energy;
* the orbital energies and the Koopmans ionization potential -eps_HOMO.

For one electron the SCF is exact within the basis. So H2+ is the independent-code check of the partial-wave solver:
PySCF converges from above with the basis (+1.2e-5 hartree at aug-cc-pV5Z at R = 2 bohr), the grid solver with l_max
and dr.

**Not provided:** a single-active-electron potential for many-electron molecules. Bare point charges cannot
represent the screened potential, and the lowest state of such a model is not the HOMO of, e.g., N2. A screened model
(fitted effective charges with a radial screening, as the Tong-Lin potentials of the atoms) is future work.
"""
from __future__ import annotations

from typing import Any, Sequence

import numpy as np

__all__ = ["linear_molecule_from_pyscf", "PYSCF_AVAILABLE"]

try:
    import pyscf  # noqa: F401
    PYSCF_AVAILABLE = True
except ImportError:                                                  # pragma: no cover
    PYSCF_AVAILABLE = False


def linear_molecule_from_pyscf(atoms: Sequence[tuple[str, float]], *, charge: int = 0, spin: int | None = None, basis: str = "aug-cc-pvtz",
                               method: str = "rohf") -> dict[str, Any]:
    """``atoms`` = [(symbol, z_bohr), ...] on the axis. Returns the structure data of the docstring."""
    if not PYSCF_AVAILABLE:
        raise ImportError("PySCF is an optional dependency: pip install pyscf")
    from pyscf import gto, scf
    from pyscf.data.elements import charge as nuclear_charge
    geom = "; ".join(f"{sym} 0 0 {float(z)}" for sym, z in atoms)
    n_el = sum(nuclear_charge(sym) for sym, _ in atoms) - int(charge)
    spin = int(n_el % 2) if spin is None else int(spin)
    mol = gto.M(atom=geom, unit="Bohr", charge=int(charge), spin=spin, basis=basis, verbose=0)
    mf = {"rohf": scf.ROHF, "uhf": scf.UHF, "rhf": scf.RHF}[method.lower()](mol).run()
    mo_e = np.asarray(mf.mo_energy)
    occ = np.asarray(mf.mo_occ)
    if mo_e.ndim == 2:                                               # UHF: alpha and beta
        homo = float(max(mo_e[s][occ[s] > 0].max() for s in range(2)))
    else:
        homo = float(mo_e[occ > 0].max())
    return {"centres": [(float(z), float(nuclear_charge(sym))) for sym, z in atoms], "e_tot": float(mf.e_tot), "e_nuc": float(mol.energy_nuc()),
            "e_electronic": float(mf.e_tot - mol.energy_nuc()), "mo_energy": mo_e, "homo_energy": homo, "ionization_potential": -homo,
            "basis": basis, "method": method, "n_electrons": int(n_el)}
