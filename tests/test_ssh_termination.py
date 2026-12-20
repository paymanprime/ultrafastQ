"""The SSH contrasts between the phases are termination effects: a ring with uniform spacing gives identical results
in the two hopping patterns, unequal intra- and intercell distances give a geometric contrast, and the topology flags
say so."""
import numpy as np

from ultrafastq.benchmarks.topology_flags import TOPOLOGY_SIGNATURES
from ultrafastq.media import SSHChain
from ultrafastq.media.sbe_multiband import harmonic_yields
from ultrafastq.qed import squeezing_spectrum


def _h3(v, w, **kw):
    grid = np.linspace(0.05, 0.11, 7)
    sq = squeezing_spectrum(SSHChain(n_cells=8, v=v, w=w, **kw), 0.002, 0.02, grid, coupling=0.05, n_cycles=3,
                            pts_per_cycle=40, gauge="velocity" if kw.get("periodic") else "length")
    return harmonic_yields({"harmonics": sq["harmonics"], "spectrum": sq["spectrum"]}, (3,))[3]


def test_ring_relabelling_and_geometry():
    a, b = _h3(0.06, 0.10, periodic=True), _h3(0.10, 0.06, periodic=True)
    assert abs(a / b - 1) < 1e-9
    c, d = _h3(0.06, 0.10, periodic=True, intracell_offset=0.4), _h3(0.10, 0.06, periodic=True, intracell_offset=0.4)
    assert abs(c / d - 1) > 1e-3
    assert _h3(0.06, 0.10) / _h3(0.10, 0.06) > 10


def test_flags():
    assert TOPOLOGY_SIGNATURES["open_chain_harmonic_contrast"]["topology_specific"]
    assert not TOPOLOGY_SIGNATURES["bulk_dipole_geometry_contrast"]["topology_specific"]
