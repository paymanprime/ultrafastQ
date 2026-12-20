# SPDX-License-Identifier: MIT
"""The example of every result view of the visual layer: the producer's call, then the view drawn, as a user would type
it (:mod:`ultrafastq.viz.snippets`).

Each example is the view's :attr:`ResultView.example`; the gallery prints it and draws what it draws, the baselines
``res_<view>`` and their tests draw the same code (:func:`ultrafastq.viz.testing.result_example`). Every example
assumes ``import numpy as np`` and ``from ultrafastq import viz``. The comments say why an example takes the values
it does (each settled in a review of the figures). ``helicity_spectrum`` runs 16 shots, about 80 s; every other
example takes under 4 s.
"""

from __future__ import annotations

from types import MappingProxyType
from typing import Mapping

__all__ = ["RESULT_EXAMPLE_CODE", "SLOW_EXAMPLES"]

_AU = ("from ultrafastq.utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au\n\n"
       "E0, omega = intensity_wcm2_to_E0_au(1.5e14), wavelength_nm_to_omega_au(800.0)   # 1.5e14 W/cm², 800 nm\n")

_ROUTE = '''from ultrafastq.phasespace import squeezed_vacuum, squeezing_for_nbar
from ultrafastq.qhhg.routes import run_route
from ultrafastq.qo_core.types import FieldMap, ResponseBatch
from ultrafastq.theory.expansion import DerivativeSpec


class _FourthPower:
    """A response model whose observable is the peak field to the fourth power."""

    name = "fourth-power"
    capabilities = frozenset()

    def response(self, fields, observables):
        return ResponseBatch({"harmonic_intensities": np.array([[np.abs(f.amplitudes[0]) ** 4] for f in fields])})


fm = FieldMap(0.057, 100.0, (lambda t: np.ones_like(np.asarray(t, float)),), (0.01,))
sv = squeezed_vacuum(squeezing_for_nbar(2.0), field_map=fm)
route = run_route("husimi+moyal", _FourthPower(), sv, order=2, method="quadrature", n_per_dim=12,
                  spec=DerivativeSpec(rel_step=0.3, levels=3))
'''

_RABBITT = '''from ultrafastq.analysis.retrieval import rabbitt_sidebands_model

# RABBITT sidebands: t_q = t₀ + (dt/dq)(q − q̄), S_q = a (1 + c cos 2ω(τ − t_q))
tau, orders, w0 = np.linspace(-60, 60, 21), [14, 16, 18], 0.057
names = ("t₀ (a.u.)", "dt/dq (a.u. per order)", "a", "c")
'''

_HYBRID = '''from ultrafastq.hybrid import HybridState, JaynesCummingsSource
from ultrafastq.hybrid.dynamics import propagate_converged
from ultrafastq.hybrid.sources import coherent_vector

# an excited atom and a coherent field |α|² = 2 in 15 Fock levels (2.5e-8 left in the top level), the time step refined
# by propagate_converged
gen = JaynesCummingsSource(g=0.3, n_fock=15).generator()
psi0 = HybridState.product(np.array([1.0, 0.0]), coherent_vector(np.sqrt(2.0), 15), gen.matter, gen.field)
state = propagate_converged(psi0, gen, 4.0, (40, 80, 160), lambda s: float(np.sum(np.abs(s.tensor()[0]) ** 2)),
                            tol=1e-5)[0]
'''

_SAMPLES = '''from ultrafastq.drivers import BSVDriver, sample_drive

samples = sample_drive(BSVDriver(1), "wigner", 16, method="quadrature", nbar=2.0)
'''

#: the example of each result view of the visual layer: view name -> code
RESULT_EXAMPLE_CODE: Mapping[str, str] = MappingProxyType({
    "spectrum": '''from ultrafastq.drivers import BSVDriver
from ultrafastq.experiment import run_experiment
from ultrafastq.media import GasJet
''' + _AU + '''
spectrum = run_experiment(BSVDriver(1), GasJet(0.579), E0, omega, n_samples=8, typed=True)
viz.draw(spectrum)''',

    "gaussian_result": '''from ultrafastq.drivers import ThermalDriver
from ultrafastq.experiment import harmonic_quantum_state
from ultrafastq.media import GasJet
''' + _AU + '''
# in the displacement picture (component="coherent", exact for this P-representable driver) each node's harmonics
# are coherent, and the thermal law's mixture carries their spread as excess noise
state = harmonic_quantum_state(ThermalDriver(), GasJet(0.579), E0, omega, orders=(9, 11, 13), n_samples=6,
                               coupling=500.0, component="coherent", typed=True)
viz.draw(state)''',

    "certification": '''from ultrafastq.atto_interferometry.eos_detection import certify_eos, sample_eos_run
from ultrafastq.atto_interferometry.field_fluctuations import eos_sampling_variance
from ultrafastq.results import Certification

ev = eos_sampling_variance(1e8, squeeze_M=2.0, tau=np.linspace(0, 1 / 40e12, 64, endpoint=False))
run = sample_eos_run(ev["ratio"], 0.02, 1e8, 10 ** 6, np.random.default_rng(4))
test = certify_eos(run, ev["tau"], ev["modulation_frequency"], n_null=4096)
viz.draw(Certification.from_test(test, test="certify_eos"))''',

    "design_estimate": '''from ultrafastq.qhhg import shots_to_certify_sub_sql

viz.draw(shots_to_certify_sub_sql(0.8))''',

    "helicity_spectrum": '''from ultrafastq.applications import forbidden_harmonic_spectrum
from ultrafastq.media import BicircularDriver, SBEMedium, gapped_graphene

medium = SBEMedium(gapped_graphene(m=0.03), n_k=8, T2=100.0, dt_max=0.25, grid="lattice")
# a linearly polarized squeezed-vacuum mode at ω breaks the dynamical symmetry shot by shot, so photon counting and
# the mean field differ at the forbidden orders; 8 cycles and 16 shots (about 80 s)
driver = BicircularDriver(0.012, 0.012, 0.057, quantum_frequency=1, quantum_polarization="linear_x",
                          sigma_max=0.004, sigma_min=0.0005)
spectrum = forbidden_harmonic_spectrum(driver, medium, orders=range(1, 7), n_samples=16, n_cycles=8,
                                       pts_per_cycle=32, typed=True)
viz.draw(spectrum)''',

    "chain_response": '''from ultrafastq.media import SSHChain
from ultrafastq.qed.current_correlation import squeezing_spectrum
from ultrafastq.results import ChainResponse

chain = SSHChain(n_cells=8, v=0.06, w=0.10)
sq = squeezing_spectrum(chain, 0.003, 0.0285, np.linspace(0.02, 0.2, 40), n_cycles=4, pts_per_cycle=60)
viz.draw(ChainResponse.from_squeezing(chain, sq))''',

    "propagation_record": '''from ultrafastq.drivers import BSVDriver
from ultrafastq.media import GasJet
from ultrafastq.propagation import propagate_driver_state
''' + _AU + '''
record = propagate_driver_state(BSVDriver(1), GasJet(0.579), E0, omega, 1e-6, 2e5, n_slices=5, n_samples=4,
                                typed=True, n_photons=2e12, n_cycles=4, pts_per_cycle=100)
viz.draw(record)''',

    "mode_spectrum": '''from ultrafastq.bsv_source import double_gaussian_jsa, gain_dependent_modes

om = np.linspace(-4, 4, 48)
viz.draw(gain_dependent_modes(double_gaussian_jsa(om, 1.0, 0.25), 3.0, omega=om, typed=True))''',

    "drive_samples": _SAMPLES + "viz.draw(samples)",

    "drive_estimate": _SAMPLES.replace("import BSVDriver, sample_drive", "import BSVDriver, normal_order_moment, "
                                                                        "sample_drive") +
    'viz.draw(normal_order_moment(samples, 1, 1), reference=2.0, reference_label="n̄ =")',

    "unfolding": '''from ultrafastq.measure.response import efficiency_confusion

cm = efficiency_confusion(0.7, 6)
p = np.exp(-1.5) * 1.5 ** np.arange(7) / np.array([1, 1, 2, 6, 24, 120, 720])
viz.draw(cm.invert(cm.apply(p / p.sum()))[1], truth=p / p.sum(), truth_label="Poisson(1.5), cut at 6")''',

    "mixture_moments": '''from ultrafastq.channels import MixtureMoments, fibre
from ultrafastq.gaussian_multimode import MultimodeGaussianState

state = MultimodeGaussianState(np.array([2.0, 0.0]), 0.5 * np.eye(2))
viz.draw(MixtureMoments.from_state(state).through(fibre(1.0, gawbs_phase_variance_per_length=0.3)))''',

    "propagation_result": '''from ultrafastq.channels import GaussianChannel, propagate
from ultrafastq.gaussian_multimode import MultimodeGaussianState

state = MultimodeGaussianState(np.zeros(2), np.diag([0.5 * np.exp(-1.0), 0.5 * np.exp(1.0)]))   # squeezed, r = 0.5
layout = [GaussianChannel.rotation([0.3]), GaussianChannel.loss([0.8])]
viz.draw(propagate(state, layout, record=True))''',

    "response_batch": '''from ultrafastq.drivers import BSVDriver, sample_drive
from ultrafastq.media import GasJet
from ultrafastq.qo_core.adapters import MediumResponse
''' + _AU + '''
draws = sample_drive(BSVDriver(1), "husimi", 6, method="plain", mean_E0=E0, omega=omega, n_cycles=4)
response = MediumResponse(GasJet(0.579), omega, n_cycles=4, pts_per_cycle=100, orders=tuple(range(1, 40, 2)))
viz.draw(response.response(draws.field_fns(), ("harmonic_intensities", "harmonic_amplitudes")))''',

    "validity_report": _ROUTE + "viz.draw(route.validity)",

    "route_result": _ROUTE + 'viz.draw(route, reference=14.0, reference_label="⟨a†²a²⟩ = 3n̄² + n̄ =")',

    "observable_result": '''from ultrafastq.observables import evaluate
from ultrafastq.states import GaussianState

viz.draw(evaluate("min_variance", GaussianState.squeezed_vacuum(0.5)), reference=float(np.exp(-1.0) / 2),
         reference_label="e⁻²ʳ/2 =")''',

    "markov_report": '''from ultrafastq.open_systems.generators import MarkovReport

viz.draw(MarkovReport.from_bath(0.02, 1.0))''',

    "open_result": '''from ultrafastq.open_systems import LindbladGenerator, decay, evolve

# |e> = index 0 decays into |g> = index 1 (σ₋ = |g><e|); the atom starts in |g>, driven at Ω = 0.8 (H = Ω σ_x / 2) and
# damped at Γ = 0.5: P_e rises towards Ω²/(2Ω² + Γ²) = 0.418
sx = np.array([[0, 1], [1, 0]], complex)
sm = np.array([[0, 0], [1, 0]], complex)
pe = np.diag([1.0, 0.0]).astype(complex)
gen = LindbladGenerator(0.4 * sx, (decay(0.5, sm),))
t = np.linspace(0.0, 12.0, 61)
result = evolve(gen, np.array([0.0, 1.0]), t, backend="trajectories", n_trajectories=200, observables={"P_e": pe})
viz.draw(result, time_unit="a.u.; 1/Γ = 2", ylabel="P_e (excited population)")''',

    "few_mode_fit": '''from ultrafastq.open_systems.io_modes import few_mode_fit

x = np.linspace(-10, 10, 201)
y = 1.0 / ((x + 2) ** 2 + 0.25) + 0.5 / ((x - 3) ** 2 + 1.0) + 0.02 * np.random.default_rng(3).standard_normal(201)
viz.draw(few_mode_fit(x, y, 2), x=x, y=y)''',

    "mqed_report": '''from ultrafastq.open_systems import channel_from_green_function

w = np.linspace(0.0569, 0.0571, 51)
viz.draw(channel_from_green_function(np.full(w.shape, 1.0 + 2e-4j), w, 1e4, omega0=0.057)[1])''',

    "hybrid_diagnostics": _HYBRID + "viz.draw(state.diagnostics, state=state)",

    "compatibility": '''from ultrafastq.modes import Mode, compatible

a = (Mode("frequency", 3), Mode("frequency", 5))
b = (Mode("frequency", 3), Mode("frequency", 7))
viz.draw(compatible(a, b), specs=(a, b))''',

    "amortized_gaussian": '''from ultrafastq.analysis import AmortizedGaussian
''' + _RABBITT + '''rng = np.random.default_rng(2)


def simulate(theta):
    return rabbitt_sidebands_model(theta, tau, orders, w0) + 0.05 * rng.standard_normal((3, tau.size))


def summary(d):
    F = d @ np.exp(-2j * w0 * tau)
    return np.concatenate([np.real(F), np.imag(F), d.mean(axis=1)])


thetas = np.column_stack([rng.uniform(-5, 5, 300), rng.uniform(-1, 1, 300), rng.uniform(0.8, 1.2, 300),
                          rng.uniform(0.4, 0.8, 300)])
amortized = AmortizedGaussian(summary, quadratic=True).fit(thetas, [simulate(t) for t in thetas])
truth = np.array([1.0, 0.3, 1.0, 0.6])
viz.draw(amortized, data=simulate(truth), truth=truth, names=names)''',

    "inverse_problem": '''from ultrafastq.analysis import InverseProblem
''' + _RABBITT + '''rng = np.random.default_rng(11)
truth = np.array([3.0, 1.2, 1.0, 0.6])
data = rabbitt_sidebands_model(truth, tau, orders, w0) + 0.03 * rng.standard_normal((len(orders), tau.size))
problem = InverseProblem(lambda th: rabbitt_sidebands_model(th, tau, orders, w0), data, 0.03,
                         np.array([0.0, 0.0, 1.0, 0.5]), np.array([50.0, 10.0, 1.0, 1.0]), names=names)
viz.draw(problem, fit=problem.map([0.0, 0.0, 0.9, 0.5]))''',

    "detector_model": '''from ultrafastq.measure import ClickDetector
from ultrafastq.povm import from_click_detector

povm = from_click_detector(ClickDetector(efficiency=0.8), 1)
viz.draw(povm.adjoint(np.linspace(0.2, 2.4, 12), 20), povm=povm)     # n ≤ 20: the tail below 1e-6 at |α|² = 5.8''',

    "experiment": '''from ultrafastq.drivers import BSVDriver
from ultrafastq.experiment import run_experiment
from ultrafastq.media import GasJet
''' + _AU + '''
run = run_experiment(BSVDriver(1), GasJet(0.579), E0, omega, n_samples=8)
viz.draw(run)''',

    "trajectories": '''from ultrafastq.semiclassical import classical_trajectories
''' + _AU + '''
viz.draw(classical_trajectories(E0, omega), E0=E0, omega=omega)''',

    "force_panels": '''from ultrafastq.qhhg import photon_statistics_force
''' + _AU + '''
viz.draw(photon_statistics_force(E0, omega, 0.1 * E0), delta_E_over_E0=0.1, birth_phase=0.3)''',

    "buildup_result": '''from ultrafastq.dynamics import harmonic_buildup

viz.draw(harmonic_buildup(0.3 + 0.0j, 0.0, 0.0, n_max=30, t_final=1.0, n_t=60))''',

    "rabbitt_trace": '''from ultrafastq.expdesign import rabbitt_sidebands
from ultrafastq.utils import wavelength_nm_to_omega_au

omega = wavelength_nm_to_omega_au(800.0)
delays = np.linspace(0.0, 2 * np.pi / omega, 81)
trace = rabbitt_sidebands(delays, omega, atomic_phase=0.6, ir_phase_noise_std=0.5, rng=np.random.default_rng(0))
viz.draw(trace, delays=delays, input_phase=0.6)''',

    "schmidt_weights": '''from ultrafastq.theory import sfpg_schmidt_analysis
from ultrafastq.theory.sfpg import sfpg_jsa

# a window that holds the JSA: the plateau ends at 0.6 q ω₀, so the pairs span 0.8 to 1.2 with exponential edges, and
# the Schmidt number K changes by 1 % from ±0.3 to ±0.4
w = np.linspace(0.6, 1.4, 161)
viz.draw(sfpg_schmidt_analysis(sfpg_jsa(w, w, 2, 1.0, 0.02)), window=(0.6, 1.4))''',
})

#: the examples that take more than a few seconds, with their measured seconds
SLOW_EXAMPLES: Mapping[str, float] = MappingProxyType({"helicity_spectrum": 78.0})
