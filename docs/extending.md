# Extending ultrafastQ: the archetypes

An extension that lives outside the library is a plugin: it implements plugin API 1.0
([`plugin_api.md`](plugin_api.md)), declares a manifest (its kind, its place in the model hierarchy, its approximations,
capabilities and evidence), and passes the contract harness (`ultrafastq plugin check`). `ultrafastq plugin new NAME`
writes one from the template; the two packages of `packages/` are converted examples, and [`plugins.md`](plugins.md)
lists them with their evidence. The archetypes below are the contracts inside the library.

Every extension proves itself the same way (rule R5 of the architecture): one analytic anchor or oracle, one
cross-module identity in an overlapping limit (`benchmarks.identities.Identity`), one capability entry
(`capability.register_capability`), and provenance where a published number enters. The skeletons below are
the contracts; each is exercised by a shipped example named in its heading.

## A1 — a new medium (shipped example: `theory.hubbard_hhg`)

```python
from ultrafastq.capability import Capability, CostModel, register_capability
from ultrafastq.correlations import cumulants_from_kernel
from ultrafastq.modes import harmonic_spec

class MyMaterial:
    name = "my material"
    def response(self, E0, omega, **kw) -> dict: ...                      # MediumProtocol: classical spectrum
    def cumulants(self, E0, omega, coupling, orders):                     # EmissionSource: the ladder
        d_mean, kernel, t = self.dipole_and_connected_correlation(E0, omega)
        return cumulants_from_kernel(d_mean, kernel, t, harmonic_spec(omega, orders), coupling)

register_capability(Capability("mymaterial", frozenset({"source:2", "state:G"}), frozenset({"carrier:frequency"}),
                               {"field": (0.0, 0.05)}, CostModel("n_t^2", 2.0)))
```
You get: every driver and ensemble, the Gaussian route through the one covariance builder, propagation, detection,
click statistics and certification budgets. Prove: a closed-form limit and one identity against an independent route.

## A3 — a new representation (shipped precedent: `hybrid.HybridState`)

Implement `StateProtocol` (`states.protocol`): `moments()`, `reduced()`, `apply(channel)`, `probability(povm)`, `to(rep,
**budget)` that *refuses* with a diagnostic (`states.protocol.StateMethods` provides the last three, as the library's
Gaussian and hybrid states use it). Register a conversion edge with `states.convert.register_conversion` into at least
one existing representation and an identity in the overlapping limit (the hybrid core's first identity was the two-level
oracle it reproduces). Carry truncation evidence on every construction, as `HybridDiagnostics` does.

## A5 — a new channel (shipped example: `channels.GaussianChannel.amplifier`)

Provide `X, Y, d` (Gaussian), Kraus operators (`channels.KrausChannel`) or a component map; `classify()` and
`bounds()` come from the base class for Gaussian channels. Anchor: the physicality margin is non-negative and the
channel composes multiplicatively with a loss. It then works as a detector `pre` stage, in `propagate` layouts and
under `StochasticChannel`.

## A6 — a new detector (shipped example: `povm.from_click_detector`)

```python
from ultrafastq.povm import POVM, OutcomeSpec, EfficiencyChannel
def my_detector_povm(eta, n_max):
    def kernel(pn): ...                                   # probabilities over the outcomes
    return POVM("mine", OutcomeSpec("discrete", size=n_max + 1), kernel, pre=(EfficiencyChannel(eta),))
```
The order of `pre` is physics: efficiency, then jitter as photon redistribution (`JitterChannel`), then the
threshold in the kernel. You get sampling, Fisher information, and every certification estimator.

## A9 — a new mode carrier (shipped example: the `atom` carrier)

Add the name to `modes.CARRIERS`, build specs with `Mode(carrier, label, center, ...)`, and the Schmidt machinery,
basis changes, mode filters and mode-selective measurements apply unchanged; `schmidt(kernel, carrier=...)` is
carrier-blind by construction (tested).

## A11 — a new hybrid source (shipped examples: `hybrid.TwoLevelEmitterSource`, `hybrid.PINEMSource`)

Provide `generator()` returning a `HybridGenerator` (matter Hamiltonian, field Hamiltonian, coupling terms) and
`exact_joint()` returning a `HybridState`; declare a `capability()` with regime bounds (top-Fock population, edge
population of a ladder). Anchor against a closed form (vacuum Rabi, the Bessel comb) and, where a Gaussian limit
exists, against the connected-kernel route through the field moments.

## What not to add natively

Molecular electronic structure, 3D Maxwell propagation, and composable security proofs enter through typed imports
(`hybrid.MatterImport`, `results` provenance) and are excluded from the `quantitative` validation kind.
