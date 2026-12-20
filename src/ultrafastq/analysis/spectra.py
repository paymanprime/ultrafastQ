# SPDX-License-Identifier: MIT
"""The shared spectral measure (plan Section 5.5): implemented in the layer-0 :mod:`numerics.spectra` so that every
solver can use it, and re-exported here under that name."""
from ..numerics.spectra import cutoff_order, plateau_level_db, spectrum_from_acceleration

__all__ = ["spectrum_from_acceleration", "plateau_level_db", "cutoff_order"]
