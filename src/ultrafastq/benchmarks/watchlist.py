# SPDX-License-Identifier: MIT
"""The frontier watch-list: survey items that the library deliberately does not model quantitatively yet, each carried
with its reference, the engine that would host it, its current status and a promotion rule — the concrete observable or
published dataset whose availability turns it into a record or a core extension. A test enforces that every provisional
item has a rule, so nothing sits on the list without a route off it.

:func:`promotion_state` gives promoted, not promotable (import only), due (an awaited dataset has arrived: the rule is
met and a test fails until the item is promoted), waiting for data, or waiting for an implementation (the rule asks for
a computation); :func:`watchlist_report` lists every item with its state, data, questions and predictions, and the
evidence graph carries the items as nodes."""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Optional


@dataclass(frozen=True)
class WatchItem:
    key: str
    reference: str
    topic: str
    status: str                       # "provisional" | "import_only" | "promoted"
    host_engine: str                  # the namespace that would carry the quantitative version
    promotion_rule: str               # what evidence promotes the item
    promoted_to: Optional[str] = None
    tags: tuple = field(default_factory=tuple)
    datasets: tuple = ()              # the data whose arrival meets the promotion rule (uqdata keys; acquisition targets until they arrive)
    questions: tuple = ()             # the questions (capabilities) the item concerns; their predictions are the item's predictions


WATCHLIST: tuple = (
    WatchItem("stov_hhg", "Gui et al., Nat. Photon. 15, 608 (2021); Chong et al., Nat. Photon. 14, 350 (2020)", "spatiotemporal optical vortices in harmonic generation",
              "promoted", "modes.spatiotemporal", "a mode carrier with a product overlap rule and STOV mode functions", promoted_to="modes.stov_mode", tags=("structured_light",)),
    WatchItem("self_torque_time_resolved", "Rego et al., Science 364, eaaw9486 (2019)", "time-dependent OAM of harmonics from delayed vortex drivers",
              "promoted", "structured_light.certification", "the OAM-versus-time law with the crossing slope as the signature", promoted_to="structured_light.self_torque", tags=("structured_light",)),
    WatchItem("locally_chiral_quantum", "Ayuso et al., Nat. Photon. 13, 866 (2019)", "quantum-optical description of enantiosensitive emission in synthetic chiral light",
              "promoted", "structured_light.certification", "a published dissymmetry measured with a characterized molecular response; the response is computed in structured_light.local_chirality from three non-coplanar transition dipoles, with the orientation average verified against sampling", tags=("structured_light", "chirality"), promoted_to="structured_light.local_chirality"),
    WatchItem("high_d_oam_bell", "Dada et al., Nat. Phys. 7, 677 (2011)", "CGLMP violations with OAM entanglement up to d = 12",
              "promoted", "structured_light.certification", "the CGLMP value reproduces the published maximally entangled values", promoted_to="structured_light.cglmp_value", tags=("structured_light",)),
    WatchItem("quantum_illumination_receiver", "Tan et al., Phys. Rev. Lett. 101, 253601 (2008); Zhuang et al. 2017", "a receiver reaching the 6 dB exponent advantage",
              "provisional", "applications.quantum_imaging", "a receiver POVM whose error probability is computed on the library's Gaussian states rather than the asymptotic exponent", tags=("applications",)),
    WatchItem("dissipative_many_body", "Verstraete, Wolf & Cirac, Nat. Phys. 5, 633 (2009); Poyatos, Cirac & Zoller, PRL 77, 4728 (1996)", "engineered dissipation preparing entangled many-body states",
              "promoted", "open_systems", "the steady state of the engineered generator equals the target", promoted_to="open_systems.dissipative_preparation", tags=("open_systems",)),
    WatchItem("attosecond_entangled_xuv", "Stammer et al., Phys. Rev. Lett. 128, 123603 (2022) and follow-ups", "entanglement between harmonic modes conditioned on IR measurement",
              "provisional", "hhg_quantum", "an experiment reporting a conditioned harmonic-harmonic covariance or an entanglement witness with its shot budget; the machinery is in qhhg.entangled_xuv with checks under sloan2025, so only the measured covariance is missing", tags=("hhg",)),
    WatchItem("quantum_hhg_in_solids_squeezed_driver", "Gorlach et al., Nat. Phys. 19, 1689 (2023)", "high harmonics driven by bright squeezed vacuum",
              "promoted", "hhg_quantum", "a published harmonic yield or spectrum with the driver's measured photon statistics; supplied by Rasputnyi et al., Nat. Phys. 20, 1960 (2024), whose measured single-mode BSV distribution and harmonic enhancements are implemented in qhhg.bsv_solid_hhg (record rasputnyi2024)", tags=("hhg", "sources"), promoted_to="qhhg.bsv_solid_hhg"),
    WatchItem("free_electron_qubits", "Reinhardt & Kaminer, ACS Photon. 8, 2634 (2021)", "free-electron energy-ladder qubits and their coupling to light",
              "promoted", "free_electron", "a demonstrated coherent control experiment with characterized decoherence: Echternkamp et al., Nat. Phys. 12, 1000 (2016), implemented in dynamics.free_electron_ramsey with jitter, dispersion and leakage analysis (record echternkamp2016)", tags=("free_electron",), promoted_to="dynamics.free_electron_ramsey"),
    WatchItem("positive_p_squeezing", "Drummond & Gardiner, J. Phys. A 13, 2353 (1980)", "positive-P sampling of squeezed states",
              "import_only", "packages/ultrafastq-positivep", "not promotable: the sampler makes no squeezing claims by capability flag; use the Gaussian core", tags=("representations",)),
    WatchItem("x_ray_parametric_down_conversion_entanglement", "Sofer et al., PRX 9, 031033 (2019)", "entanglement witness for X-ray photon pairs",
              "provisional", "xray_qo", "a published coincidence covariance beyond the rate; the witness, the detector and accidental corrections and the coincidence budget are in xray_qo.pair_covariance (checks under goodrich2023), so only the measured covariance is missing", tags=("xray",)),
    WatchItem("phase_space_approximation_limits", "Gothelf, Madsen & Lange, arXiv:2602.04370 (2026)", "limitations of the approximative phase-space (Husimi-averaged) description in strong-field quantum optics",
              "promoted", "qhhg.app_validity", "the paper's validity criterion in a form that can be evaluated on a library emitter; the exactly solvable counterpart — the diagonal approximation failing once the response varies across the Husimi width — is implemented", tags=("hhg", "validity"), promoted_to="qhhg.app_validity"),
    WatchItem("continuous_variable_electron_tomography", "Fang, Kuttruff, Zhao, Moehrle, Hommelhoff & Baum, arXiv:2606.25397 (2026)", "tomography of free electrons without discrete sidebands, from two spectrally shifted laser waves",
              "promoted", "dynamics.electron_tomography", "an explicit inversion map from the measured interference pattern to the density matrix, which the preprint does not supply; the discrete-ladder reconstruction is implemented", tags=("free_electron", "inference"), promoted_to="dynamics.cv_electron_tomography"),
    WatchItem("electron_tomography_well_posedness", "Oberender, arXiv:2603.15058 (2026)", "well-posedness and instability of the PINEM density-matrix inverse problem",
              "promoted", "dynamics.electron_tomography", "the stability estimates and their regularization, which would tell the reconstruction how much of the recovered coherence is data and how much is prior", tags=("free_electron", "inference"), promoted_to="dynamics.cv_electron_tomography"),
    WatchItem("christandl_renner_confidence_regions", "Christandl & Renner, Phys. Rev. Lett. 109, 120403 (2012) (arXiv:1108.5329)", "confidence regions built by extending credibility regions for a symmetric prior: proved rather than asymptotic, but much larger",
              "promoted", "expdata.confidence_regions", "the explicit region-enlargement factor and its evaluation cost; the library implements the likelihood-ratio construction of Blume-Kohout instead, whose threshold bound is asymptotic but nearly optimal in size", tags=("inference",), promoted_to="expdata.cr_confidence"),
    WatchItem("bsv_heralded_matter_states", "Imai, New J. Phys. (2026) (arXiv:2605.30224)", "quadrature-heralded macroscopic quantum states of matter under BSV driving",
              "promoted", "theory.bsv_matter", "a measured heralded state (spin Wigner function or Fisher information) with its quadrature resolution; the external-field theory, the Dicke filter and the stroboscopic cat are implemented, and the generic entry points take any matter engine", promoted_to="theory.heralded_matter_state", tags=("sources", "matter")),
    WatchItem("bsv_strong_field_ionization", "Jiang et al., Nature 654, 356 (2026) (arXiv:2604.05783); arXiv:2604.06703", "ionization yield boosted by the driver's intensity statistics",
              "promoted", "strong_field.bsv_ionization", "the boost is the effective-intensity ratio of the intensity distribution; a quantitative check needs the measured momentum spectra and the driver's mode number. The spider-like holographic enhancement of Liu et al. (arXiv:2604.06703) needs trajectory-pair coherence, which is not modelled", promoted_to="strong_field.effective_intensity", tags=("sources", "strong_field")),
    WatchItem("bsv_interferometric_asymmetry", "arXiv:2604.12646 (2026)", "interferometrically enhanced photoelectron asymmetry under BSV driving",
              "promoted", "strong_field.bsv_ionization", "a measured asymmetry against reference amplitude; the phase-symmetry argument and the reference-restored asymmetry are implemented", promoted_to="strong_field.asymmetry_under_bsv", tags=("strong_field",)),
    WatchItem("ati_photon_erasure", "arXiv:2605.31160 (2026)", "above-threshold ionization as photon subtraction from the driver, heralding cat states",
              "promoted", "strong_field.bsv_ionization", "a measured heralded Wigner function; the subtraction algebra and the cat fidelity are implemented", promoted_to="strong_field.ati_photon_erasure", tags=("strong_field", "nongaussian")),
    WatchItem("bsv_autler_townes", "arXiv:2606.07324 (2026)", "anomalous Autler-Townes splitting in resonant multiphoton ionization driven by BSV",
              "promoted", "strong_field.bsv_ionization", "a measured splitting distribution; the order-conditioned law (mean growing as Gamma(n+1)/Gamma(n+1/2), rms Omega sqrt(2n+1), half-normal at order zero) is implemented", promoted_to="strong_field.autler_townes_bsv", tags=("strong_field",)),
    WatchItem("sfpg_phase_matched_yield", "Sloan et al., arXiv:2309.16466 (2023)", "macroscopic phase-matched pair yield of a gas-filled waveguide (thousands of pairs per shot)",
              "promoted", "qhhg.strong_field_pairs", "a gas dispersion model in the propagation stack, or published angle-resolved pair counts; the single-emitter pair map, cutoffs, Cherenkov angle and biphoton state are in qhhg.SFPGSource", tags=("hhg", "xray"), promoted_to="qhhg.sfpg_phase_matching"),
    WatchItem("bsv_hhg_multimode_continuum", "de-la-Peña et al., arXiv:2609.20559 (2026)", "converged multimode Fock propagation of the harmonic continuum under BSV driving (C(2)/C(3) ring and star patterns)",
              "provisional", "qhhg.bsv_driven_tls", "the published correlation maps as data; the continuum propagation is in qhhg.bsv_continuum and shows that only the *coherent* part of its C(2) returns the branch ensemble, the rest being emitter dipole fluctuations whose share does not fall with the coupling; the driver back-action, Wigner negativity and the branch-ensemble spectra are in qhhg.BSVDrivenTLS", tags=("hhg", "sources")),
    WatchItem("quantum_oam_sorting_efficiency", "Berkhout et al., PRL 105, 153601 (2010); Mirhosseini et al. 2013", "single-photon OAM sorter POVM with measured crosstalk",
              "promoted", "povm", "a sorter POVM with efficiency and crosstalk parameters", promoted_to="povm.from_mode_sorter", tags=("povm", "structured_light")),
)


# the data and questions of the items: (datasets, questions) by key
_LINKS = {
    "attosecond_entangled_xuv": (("conditioned_harmonic_covariance",), ("conditioned_harmonic_state", "harmonic_entanglement")),
    "x_ray_parametric_down_conversion_entanglement": (("xray_pdc_coincidence_covariance",), ()),
    "bsv_hhg_multimode_continuum": (("delapena2026_correlation_maps",), ("harmonic_statistics",)),
    "quantum_hhg_in_solids_squeezed_driver": (("rasputnyi2024",), ()),
}
WATCHLIST = tuple(replace(w, datasets=_LINKS[w.key][0], questions=_LINKS[w.key][1]) if w.key in _LINKS else w for w in WATCHLIST)


def promotion_state(item: WatchItem, available: Optional[set] = None) -> tuple:
    """(state, detail) of an item: ``promoted``; ``not promotable`` (import only); ``due`` when a dataset its rule
    awaits has arrived (``available``: the shipped uqdata keys, read from the library when None); ``waiting for data``;
    or ``waiting for an implementation`` when the rule asks for a computation, not data."""
    if item.status == "promoted":
        return "promoted", f"to {item.promoted_to}"
    if item.status == "import_only":
        return "not promotable", item.promotion_rule
    if available is None:
        from ..expdata.uqdata import list_datasets
        available = set(list_datasets())
    arrived = [d for d in item.datasets if d in available]
    if arrived:
        return "due", f"{', '.join(arrived)} arrived: the promotion rule is met"
    if item.datasets:
        return "waiting for data", ", ".join(item.datasets)
    return "waiting for an implementation", item.promotion_rule


def watchlist_report(available: Optional[set] = None, registry=None) -> list:
    """Every item with its promotion state, the datasets it awaits (and whether each has arrived), the questions it
    concerns and their predictions (id prefix: open, scored, superseded or withdrawn)."""
    from .predictions import prediction_status, project_registry
    if available is None:
        from ..expdata.uqdata import list_datasets
        available = set(list_datasets())
    ents = (registry or project_registry()).entries()
    superseded = {e["registration"]["supersedes"]["id"] for e in ents if e["registration"].get("supersedes")}
    out = []
    for w in WATCHLIST:
        state, detail = promotion_state(w, available)
        preds = {e["id"][:8]: prediction_status(e, superseded) for e in ents if e["registration"]["question"] in w.questions}
        out.append({"key": w.key, "topic": w.topic, "reference": w.reference, "status": w.status, "state": state, "detail": detail,
                    "where": w.promoted_to or w.host_engine, "datasets": {d: d in available for d in w.datasets},
                    "questions": list(w.questions), "predictions": dict(sorted(preds.items())), "promotion_rule": w.promotion_rule})
    return out


def watchlist(*, status: Optional[str] = None) -> list:
    """The watch-list, optionally filtered by status."""
    return [w for w in WATCHLIST if status is None or w.status == status]


def promotion_rules() -> dict:
    return {w.key: w.promotion_rule for w in WATCHLIST}


def watchlist_table(fmt: str = "text") -> str:
    """The watch-list as a table: key, status, where the item lives (its promotion target once promoted, otherwise
    the engine that would host it) and the promotion rule.  The LaTeX form escapes every field, since rules quote
    module paths."""
    rows = [(w.key, w.status, w.promoted_to or w.host_engine, w.promotion_rule) for w in WATCHLIST]
    if fmt == "latex":
        def esc(x: str) -> str:
            out = str(x)
            for a, b in (("\\", r"\textbackslash{}"), ("_", r"\_"), ("&", r"\&"), ("%", r"\%"), ("#", r"\#"),
                         ("^", r"\^{}"), ("~", r"\~{}")):
                out = out.replace(a, b)
            return out
        body = " \\\\\n".join(f"\\texttt{{{esc(k)}}} & {esc(s)} & \\texttt{{{esc(h)}}} & {esc(r)}"
                                for k, s, h, r in rows)
        return ("\\begin{tabular}{llp{3cm}p{7cm}}\nkey & status & where & promotion rule \\\\\\hline\n" + body
                + " \\\\\n\\end{tabular}")
    return "\n".join(f"{k:45s} {s:12s} {h:32s} {r}" for k, s, h, r in rows)

__all__ = ["WatchItem", "WATCHLIST", "watchlist", "promotion_rules", "watchlist_table", "promotion_state", "watchlist_report"]
