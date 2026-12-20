# SPDX-License-Identifier: MIT
"""ultrafastQ: composable research toolkit for extreme quantum optics.

Subpackages
-----------
states
    Shared quantum-state layer: photon statistics, Gaussian phase space,
    Wigner functions of coherent, thermal, squeezed/BSV and cat states.
drivers
    Light sources with a unified interface: coherent, amplitude/phase
    squeezed, single/multimode BSV, thermal, pump-probe two-color.
media
    Interaction targets with a unified spectrum interface: gas jets (SFA),
    Bloch solids, two-band semiconductors, Mott insulators.
measure
    Measurement schemes: homodyne/heterodyne, squeezing measurements,
    g2 inequalities, EMCCD detection, HOM interferometry, click
    conditioning.
experiment
    ``run_experiment(driver, medium, ...)``: the driver x medium x
    measurement composition point.
semiclassical
    Classical-driver strong-field baseline (three-step model, Lewenstein
    SFA) - the analytic limit of the quantum frameworks.
qhhg
    Quantum-light-driven HHG (photon-statistics ensemble picture).
qed
    QED conditioning framework (displacement picture, HHG cat states,
    fundamental-harmonic entanglement).
utils
    Atomic-unit conversions and strong-field helpers.
"""

from . import (
    analysis,
    api_stability,
    applications,
    atom_optics,
    atto_interferometry,
    benchmarks,
    bsv_source,
    capability,
    casestudies,
    channels,
    chiral_qhhg,
    citation,
    cli,
    conventions,
    correlations,
    determinism,
    drivers,
    dynamics,
    ensembles,
    expdata,
    expdesign,
    experiment,
    gaussian_multimode,
    hhg_click_statistics,
    hybrid,
    interop,
    kerr_bsv,
    measure,
    media,
    modes,
    nongaussian,
    numerics,
    observables,
    open_systems,
    optimize,
    paper,
    parallel,
    parallel_distributed,
    photonic_time_crystal,
    plugins,
    povm,
    propagation,
    provenance,
    qed,
    qedhhg,
    qhhg,
    qshhg_sidebands,
    quantum_streaking,
    questions,
    qutip_bridge,
    recipes,
    release,
    reproduce,
    resonant_hhg_entangler,
    results,
    router,
    scenario,
    semiclassical,
    serialization,
    sources,
    states,
    strong_field,
    structured_light,
    su11_interferometer,
    symmetry,
    theory,
    units,
    utils,
    viz,
    workflows,
    xray_qo,
)
from .citation import cite
from .experiment import (
    ati_spectrum_quantum_driver,
    ensemble_convergence,
    ensemble_node_statistics_error,
    ensemble_survival,
    harmonic_quantum_state,
    run_experiment,
    set_node_scheme,
)

__version__ = "3.3.2"
__all__ = [
    "analysis", "applications", "atto_interferometry", "benchmarks", "bsv_source", "chiral_qhhg", "drivers", "dynamics", "expdata", "expdesign", "experiment", "gaussian_multimode", "hhg_click_statistics", "kerr_bsv", "measure", "nongaussian", "media", "optimize", "photonic_time_crystal", "propagation",
    "qed", "qedhhg", "qhhg", "qshhg_sidebands", "quantum_streaking", "qutip_bridge", "resonant_hhg_entangler", "semiclassical", "states", "structured_light", "su11_interferometer", "theory",
    "utils", "viz", "xray_qo",
    "api_stability", "casestudies", "cli", "interop", "paper", "parallel", "plugins", "provenance", "recipes", "release", "reproduce", "results", "workflows", "serialization", "units",
    "conventions", "determinism", "modes", "numerics", "capability", "channels", "povm", "observables", "correlations", "ensembles", "hybrid", "open_systems", "symmetry", "atom_optics", "parallel_distributed", "questions", "router", "scenario", "sources", "strong_field", "run_experiment", "ensemble_survival", "ensemble_convergence", "harmonic_quantum_state", "ati_spectrum_quantum_driver", "ensemble_node_statistics_error", "set_node_scheme", "citation", "cite", "__version__",
]
