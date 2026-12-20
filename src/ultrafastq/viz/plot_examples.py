# SPDX-License-Identifier: MIT
"""The example of every restyled plot of the visual layer: the inputs a user would make, then the plot, as a user would
type it (:mod:`ultrafastq.viz.snippets`).

Each example is drawn by the gallery, which prints it, and by the plot's baseline ``plot_<name>``
(:func:`ultrafastq.viz.testing.result_figure`), so that the two cannot disagree. Every example assumes ``import numpy
as np`` and ``from ultrafastq import viz``; ``buildup`` needs QuTiP.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Mapping

__all__ = ["PLOT_EXAMPLE_CODE"]

_RUN = '''from ultrafastq.drivers import BSVDriver
from ultrafastq.experiment import run_experiment
from ultrafastq.media import GasJet
from ultrafastq.utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au

E0, omega = intensity_wcm2_to_E0_au(1.5e14), wavelength_nm_to_omega_au(800.0)   # 1.5e14 W/cm², 800 nm
run = run_experiment(BSVDriver(1), GasJet(0.579), E0, omega, n_samples=8)
'''

#: plot name (after ``plot_``) -> the code that draws it
PLOT_EXAMPLE_CODE: Mapping[str, str] = MappingProxyType({
    "wigner": '''from ultrafastq.qed import CoherentSuperposition

viz.plot_wigner(CoherentSuperposition([2.0 + 0j, -2.0 + 0j], [1.0, 1.0]), title="an even cat")''',

    "photon_statistics": '''from ultrafastq.states import coherent_pn, thermal_pn

viz.plot_photon_statistics({"coherent": coherent_pn(2.0, 40), "thermal": thermal_pn(4.0, 300)})''',

    "intensity_distribution": '''from ultrafastq.drivers import BSVDriver, CoherentDriver, ThermalDriver

viz.plot_intensity_distribution([CoherentDriver(), ThermalDriver(), BSVDriver(1)])''',

    "spectra": _RUN + '''viz.plot_spectra({"BSV": (run["harmonics"], run["spectrum"]),
                  "mean field": (run["harmonics"], run["classical_spectrum"])},
                 cutoffs={"BSV": run["cutoff_knee"]}, reference="mean field")''',

    "experiment": _RUN + "viz.plot_experiment(run)",

    "trajectories": '''from ultrafastq.semiclassical import classical_trajectories, ponderomotive_energy
from ultrafastq.utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au

E0, omega = intensity_wcm2_to_E0_au(1.5e14), wavelength_nm_to_omega_au(800.0)   # 1.5e14 W/cm², 800 nm
viz.plot_trajectories(classical_trajectories(E0, omega), up=ponderomotive_energy(E0, omega))''',

    "density_matrix": '''from ultrafastq.measure import spin_orbit_channels

E = np.linspace(0, 10, 201)
viz.plot_density_matrix(spin_orbit_channels(E, 5.0, 0.5, splitting=2.0), E)''',

    "kraken_traces": '''from ultrafastq.measure import gaussian_wavepacket, kraken_signal, photoelectron_density_matrix

E = np.linspace(0, 10, 201)
rho = photoelectron_density_matrix(E, [gaussian_wavepacket(E, 5.0, 0.6)])
delays = np.linspace(0, 40, 80)
viz.plot_kraken_traces(kraken_signal(rho, E, 8 * (E[1] - E[0]), delays), E, delays)''',

    "homodyne_tomogram": '''from ultrafastq.states import GaussianState

viz.plot_homodyne_tomogram(GaussianState.squeezed_vacuum(0.9), phases=np.linspace(0, np.pi, 61),
                           x_grid=np.linspace(-5, 5, 201))''',

    "schmidt_weights": '''from ultrafastq.theory import sfpg_jsa, sfpg_schmidt_analysis

g = np.linspace(0.05, 1.4, 120)
viz.plot_schmidt_weights(sfpg_schmidt_analysis(sfpg_jsa(g, g, q=3, omega0=0.4, pump_sigma=0.01)))''',

    "buildup": '''from ultrafastq.dynamics import harmonic_buildup

viz.plot_buildup(harmonic_buildup(B=0.1, C=0.0, D=0.0, n_max=30, t_final=0.5, n_t=20))''',

    "sideband_comb": '''from ultrafastq.dynamics import pinem_amplitudes

viz.plot_sideband_comb(pinem_amplitudes(0.8, n_max=8))''',

    "jsa": '''from ultrafastq.theory import sfpg_jsa

ws = np.linspace(0.05, 1.4, 100)
viz.plot_jsa(sfpg_jsa(ws, ws, q=1, omega0=1.0, pump_sigma=0.02), ws, ws)''',

    "rabbitt": '''from ultrafastq.expdesign import rabbitt_sidebands

delays = np.linspace(0, 300, 400)
viz.plot_rabbitt(rabbitt_sidebands(delays, 0.057, atomic_phase=0.4), delays)''',
})
