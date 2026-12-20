# SPDX-License-Identifier: MIT
"""Curated experimental benchmark records from the anchor papers.

The "benchmark numbers in tests" philosophy, promoted to a data
resource: each :class:`BenchmarkDataset` records a paper's headline
quantitative results with full provenance, units, and an explicit
CONFIDENCE flag, and is paired with a validator (see
:mod:`.validation`) that runs the corresponding ultrafastQ models
against it.

PROVENANCE STANCE (read this)
-----------------------------
The shipped values are **headline numbers transcribed from the papers'
reported results** — they are NOT figure digitizations. Entries carry
``confidence``:

* ``"headline"`` — a number stated directly in the paper's
  abstract/text (e.g. Constant et al.'s 4×10⁻⁵ conversion efficiency).
* ``"approximate"`` — an order-of-magnitude or representative value
  consistent with the paper, used to anchor qualitative behavior.

For quantitative curve-level validation, digitize the relevant figures
yourself and attach them with :func:`load_digitized_csv` (schema:
columns ``x, y[, y_err]``, comment lines with ``#``); the validators
automatically prefer attached digitized data where present, and
:func:`ultrafastq.benchmarks.residuals_against_digitized` reports RMS and
chi-square residuals against them.  No digitized curves ship with the
library.  Every validation check is classified
(:data:`ultrafastq.benchmarks.KINDS`); each record lists in
``missing_for_quantitative`` the experimental parameters it would need for
a check of kind ``"quantitative"``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

import numpy as np


@dataclass
class BenchmarkDataset:
    """One paper's benchmark record."""

    key: str
    paper: str
    year: int
    reference: str                       # journal ref or arXiv id
    doi: str
    platform: str
    quantities: dict                     # name -> {value, unit, confidence, note}
    qualitative: list = field(default_factory=list)
    notes: str = ""
    digitized: Optional[dict] = None     # attached via load_digitized_csv
    library_record: bool = False         # validates the library itself (closed forms, independent code, its own runs): no source paper, no DOI
    # What the record would need for a *quantitative* comparison (a
    # prediction with the paper's parameters against a measured value with
    # a residual); empty when the record is analytic/reference-only.
    missing_for_quantitative: list = field(default_factory=list)
    # Structured provenance stance: "peer-reviewed" or "preprint".  Set
    # explicitly or derived once, at construction, from the DOI prefix
    # (10.48550/arXiv. is arXiv's registrant code) and the reference string.
    provenance: Optional[str] = None

    def __post_init__(self):
        if self.provenance is None:
            doi = (self.doi or "").lower()
            ref = (self.reference or "").upper()
            is_preprint = doi.startswith("10.48550/arxiv") or ("PREPRINT" in ref and "PEER-REVIEWED" not in ref)
            self.provenance = "preprint" if is_preprint else "peer-reviewed"
        if self.provenance not in ("peer-reviewed", "preprint"):
            raise ValueError(f"provenance must be 'peer-reviewed' or 'preprint', got {self.provenance!r}")

    def summary(self) -> str:
        lines = [f"{self.paper} ({self.year}) — {self.reference}",
                 f"  platform: {self.platform}"]
        for k, v in self.quantities.items():
            lines.append(f"  {k}: {v['value']} {v.get('unit', '')} "
                         f"[{v['confidence']}]")
        for q in self.qualitative:
            lines.append(f"  * {q}")
        return "\n".join(lines)

_REGISTRY: dict[str, BenchmarkDataset] = {}

def _register(ds: BenchmarkDataset) -> None:
    _REGISTRY[ds.key] = ds

# ---------------------------------------------------------------------------
# quantum-optical HHG anchor papers
# ---------------------------------------------------------------------------

_register(BenchmarkDataset(
    key="theidel2024",
    missing_for_quantitative=['mean photon numbers per harmonic channel', 'measured shot-to-shot covariance matrix', 'driver intensity and focusing'],
    paper="Theidel et al., 'Evidence of the quantum optical nature of "
          "high-harmonic generation'",
    year=2024,
    reference="PRX Quantum 5, 040319",
    doi="10.1103/PRXQuantum.5.040319",
    platform="semiconductor thin-film HHG, multi-channel photon counting",
    quantities={
        "cs_ratio_min": {
            "value": 1.0, "unit": "",
            "confidence": "headline",
            "note": "Cauchy-Schwarz cross-correlation ratio exceeds the "
                    "classical bound (>1) between harmonic channels",
        },
        "schmidt_number_max": {
            "value": 3.0, "unit": "modes",
            "confidence": "approximate",
            "note": "low-dimensional multimode structure of the "
                    "shot-to-shot covariance (few effective modes)",
        },
    },
    qualitative=[
        "harmonic quantum state consistent with a DISPLACED SQUEEZED "
        "state (bright carrier + sub-vacuum quadrature)",
        "cross-channel intensity correlations violate the "
        "Cauchy-Schwarz inequality",
        "shot-to-shot covariance is dominated by few supermodes "
        "(low Schmidt number)",
        "thin sample: single-emitter-layer regime, propagation "
        "minimized by design",
    ],
    notes="Followed by PRR 7, 033223 (2025) (displaced squeezed state) "
          "and arXiv:2411.02311 (multimode).",
))

_register(BenchmarkDataset(
    key="rasputnyi2024",
    missing_for_quantitative=["the single-shot harmonic yield against the shot intensity and the BSV intensity calibration: the Source Data (docs/data/rasputnyi2024) give mean yields against mean intensity, and their power-law orders differ from the coherent ones by up to 1.6 (docs/data/rasputnyi2024_orders.py)"],
    paper="Rasputnyi et al., 'High-harmonic generation by a bright "
          "squeezed vacuum'",
    year=2024,
    reference="Nat. Phys. 20, 1960",
    doi="10.1038/s41567-024-02659-x",
    platform="BSV-driven HHG in thin solids (x-cut 6 um Mg:LN; "
             "1 um a-Si), single-spatiotemporal-mode BSV",
    quantities={
        "driver_g2": {
            "value": 3.0, "unit": "",
            "confidence": "headline",
            "note": "single-mode BSV intensity correlations g2 = 3 "
                    "(thermal-squared photon statistics of the driver)",
        },
        "photon_number_span_max": {
            "value": 2e13, "unit": "photons/pulse",
            "confidence": "headline",
            "note": "per-pulse driver photon number fluctuates from ~0 "
                    "to 2e13 shot-to-shot",
        },
        "sample_thickness_um": {
            "value": 6.0, "unit": "um",
            "confidence": "headline",
            "note": "Mg:LN sample; thin BY DESIGN to avoid "
                    "propagation/phase-matching effects on the "
                    "quantum driver",
        },
    },
    qualitative=[
        "harmonics driven by BSV inherit heavy-tailed, "
        "super-Poissonian statistics",
        "BSV extends the effective cutoff relative to a coherent "
        "driver of equal mean intensity (intensity-tail sampling)",
        "thin samples chosen specifically to avoid propagation - "
        "thick-medium BSV HHG is decoherence-limited "
        "(cf. arXiv:2509.19608)",
    ],
))

_register(BenchmarkDataset(
    key="heimerl2024",
    missing_for_quantitative=['measured probability of >= 30-electron events (histogram)', 'effective nonlinearity order from the coherent-drive power law'],
    paper="Heimerl et al., 'Multiphoton electron emission with "
          "non-classical light'",
    year=2024,
    reference="Nat. Phys. 20 (2024)",
    doi="10.1038/s41567-024-02472-6",
    platform="metal nanotip multiphoton photoemission driven by BSV "
             "vs coherent light",
    quantities={
        "mean_electrons": {
            "value": 0.27, "unit": "electrons/pulse",
            "confidence": "headline",
            "note": "benchmark operating point: sub-unity mean "
                    "electron yield",
        },
        "extreme_threshold": {
            "value": 30, "unit": "electrons",
            "confidence": "headline",
            "note": "extreme events: >= 30 electrons in a single pulse "
                    "observed at 0.27 mean under BSV drive",
        },
        "p_extreme_bsv_min": {
            "value": 1e-8, "unit": "",
            "confidence": "approximate",
            "note": "BSV tail probability floor used as the library "
                    "anchor; Poissonian equivalent is < 1e-40",
        },
        "nonlinearity_order": {
            "value": 4, "unit": "photons",
            "confidence": "approximate",
            "note": "effective multiphoton order of the emission "
                    "process at the operating wavelength",
        },
    },
    qualitative=[
        "electron-number distribution under BSV drive is extremely "
        "heavy-tailed: dozens of electrons at sub-unity mean",
        "equivalent Poissonian probabilities are tens of orders of "
        "magnitude smaller - driver statistics imprint on matter",
        "electron g2 >> 1 (strong bunching) under BSV, ~1 under "
        "coherent drive",
    ],
))

_register(BenchmarkDataset(
    key="theidel2026",
    missing_for_quantitative=['measured click probabilities per order', 'detector efficiencies'],
    paper="Theidel et al., 'Sub-Poissonian Statistics and Quantum "
          "Non-Gaussianity from High-Harmonic Generation'",
    year=2026,
    reference="arXiv:2602.10882 (v3) -- PREPRINT",
    doi="10.48550/arXiv.2602.10882",
    platform="HHG click statistics, three double-digit orders, "
             "interorder heralded measurements",
    quantities={
        "heralded_mandel_q_max": {
            "value": 0.0, "unit": "",
            "confidence": "headline",
            "note": "interorder-heralded states are sub-Poissonian "
                    "(Q < 0)",
        },
        "qng_witnessed": {
            "value": 1, "unit": "bool",
            "confidence": "headline",
            "note": "a quantum non-Gaussian state is witnessed from "
                    "click statistics",
        },
        "qng_depth_near_bound": {
            "value": 2.0, "unit": "dB",
            "confidence": "approximate",
            "note": "QNG depth approaches the critical bound 0 at high "
                    "impurity",
        },
    },
    qualitative=[
        "click-statistics witness operators certify non-classicality "
        "of double-digit harmonic orders",
        "interorder heralding engineers the quantum state of one "
        "order via detection on another",
        "Wigner negativity is INFERRED, not directly measured (loss); "
        "QNG depth is the loss-robust quantifier",
    ],
    notes="PREPRINT provenance; promote once peer-reviewed.",
))

_register(BenchmarkDataset(
    key="manceau2017",
    missing_for_quantitative=['first-stage parametric gain (or internal photon number)', 'internal transmission between the amplifiers', 'measured sensitivity vs detection loss (curve)'],
    paper="Manceau, Leuchs, Khalili & Chekhova, 'Detection-Loss "
          "Tolerant Supersensitive Phase Measurement with an SU(1,1) "
          "Interferometer'",
    year=2017,
    reference="PRL 119, 223604 (2017) -- PEER-REVIEWED",
    doi="10.1103/PhysRevLett.119.223604",
    platform="unseeded SU(1,1), two cascaded degenerate parametric "
             "amplifiers, direct detection",
    quantities={
        "db_below_snl": {
            "value": 2.3, "unit": "dB",
            "confidence": "headline",
            "note": "phase sensitivity overcoming the shot-noise limit",
        },
        "gain_unbalance": {
            "value": 2.0, "unit": "",
            "confidence": "headline",
            "note": "second amplifier gain exceeds the first by x2",
        },
        "detection_loss_tolerated": {
            "value": 0.80, "unit": "",
            "confidence": "headline",
            "note": "supersensitivity preserved at 80% detection loss",
        },
    },
    qualitative=[
        "gain unbalancing amplifies the phase signal above detection "
        "noise BEFORE the lossy detector",
        "internal losses are not protected",
    ],
    notes="Peer-reviewed anchor for the su11_interferometer module.",
))

_register(BenchmarkDataset(
    key="frascella2021",
    missing_for_quantitative=['parametric gain', 'internal transmission', 'measured dB-below-SNL vs detection loss (curve)'],
    paper="Frascella, Agne, Khalili & Chekhova, 'Overcoming detection "
          "loss and noise in squeezing-based optical sensing'",
    year=2021,
    reference="npj Quantum Information 7, 72 (2021) -- PEER-REVIEWED",
    doi="10.1038/s41534-021-00407-0",
    platform="squeezing-based sensing with parametric amplification "
             "before detection",
    quantities={
        "db_below_snl_at_50pct_loss": {
            "value": 3.0, "unit": "dB",
            "confidence": "approximate",
            "note": "~3 dB below SNL retained at 50% detection loss",
        },
        "max_detection_loss": {
            "value": 0.87, "unit": "",
            "confidence": "approximate",
            "note": "sub-shot-noise sensing tolerant to ~87% loss",
        },
    },
    qualitative=[
        "loss-tolerance by pre-detection parametric amplification",
    ],
    notes="Peer-reviewed anchor for loss_tolerance_curve.",
))

_register(BenchmarkDataset(
    key="kern2026",
    missing_for_quantitative=['pump bandwidth / crystal length or the Schmidt number (to predict rather than fit t_char and gain)', 'measured duration histogram'],
    paper="Kern, Nisim, Birk, Rasputnyi, Behar, Chen, Kaminer, Sidorenko, "
          "Cohen & Krüger, 'Single-shot pulse retrieval of femtosecond "
          "bright squeezed vacuum'",
    year=2026,
    reference="Optica 13, 395 (2026) -- PEER-REVIEWED",
    doi="10.1364/OPTICA.580767",
    platform="high-gain PDC, single-shot spectral interferometry of "
             "femtosecond BSV pulses",
    quantities={
        "mean_duration_fs": {
            "value": 27.2, "unit": "fs",
            "confidence": "headline",
            "note": "ensemble-mean single-shot pulse duration",
        },
        "duration_std_fs": {
            "value": 5.5, "unit": "fs",
            "confidence": "headline",
            "note": "shot-to-shot duration standard deviation",
        },
        "phase_ambiguity_rad": {
            "value": 3.14159, "unit": "rad",
            "confidence": "headline",
            "note": "retrieved global phase defined only mod pi "
                    "(E -> -E invariance of BSV)",
        },
    },
    qualitative=[
        "single-shot temporal structure of BSV: stochastic "
        "superposition of Schmidt temporal modes",
        "duration fluctuations arise from mode beating; single-mode "
        "limit has fixed pulse shape",
    ],
    notes="Peer-reviewed anchor for the bsv_source module.",
))

_register(BenchmarkDataset(
    key="yi2025",
    paper="Yi, Klimkin, Brown, Smirnova, Patchkovskii, Babushkin & "
          "Ivanov, 'Generation of Massively Entangled Bright States "
          "of Light during Harmonic Generation in Resonant Media'",
    year=2025,
    reference="PRX 15, 011023 (2025) -- PEER-REVIEWED",
    doi="10.1103/PhysRevX.15.011023",
    platform="near-resonant medium, strong classical pump, "
             "dressed-state emission channels",
    quantities={
        "resonance_enhancement_max": {
            "value": 1.0, "unit": "",
            "confidence": "headline",
            "note": "pair (bridge) channel maximal on resonance: "
                    "R = Omega^2/(Omega^2+Delta^2)",
        },
        "bridge_generates_squeezing": {
            "value": 1, "unit": "bool",
            "confidence": "headline",
            "note": "harmonics bridging dressed states are squeezed/"
                    "entangled even with a purely classical driver",
        },
        "pump_shape_control": {
            "value": 1, "unit": "bool",
            "confidence": "headline",
            "note": "entanglement controllable by the pump pulse "
                    "shape via the instantaneous mixing angle",
        },
    },
    qualitative=[
        "'massively entangled' (the paper's term): every harmonic-vs-rest "
        "bipartition of the comb carries log-negativity; the library's rank-one "
        "comb is one squeezed supermode distributed by a passive network, so "
        "this is automatic (multipartite_structure: 1 squeezed supermode)",
        "diagonal (same-dressed-state) emission stays coherent; the "
        "bridge channel is the quantum resource",
    ],
    notes="Peer-reviewed anchor for the resonant_hhg_entangler module.",
))

_register(BenchmarkDataset(
    key="stammer2026_streaking",
    paper="Stammer, Rivera-Dean, Pisanty & Lewenstein, 'Attosecond "
          "metrology of bright quantum light'; Zhou & He, 'Attosecond "
          "Access to the Quantum Noise of Light'",
    year=2026,
    reference="arXiv:2607.06395; arXiv:2604.13485 -- PREPRINTS",
    doi="10.48550/arXiv.2607.06395",
    platform="attosecond streaking of a squeezed-coherent IR dressing "
             "field; photoelectron momentum moments",
    quantities={
        "variance_modulation_frequency": {
            "value": 2.0, "unit": "omega",
            "confidence": "headline",
            "note": "second central moment modulates at 2w for "
                    "squeezed light; flat for coherent",
        },
        "retrieved_coherent_phase": {
            "value": 0.786, "unit": "rad",
            "confidence": "headline",
            "note": "Zhou-He TDSE-confirmed retrieval",
        },
        "retrieved_squeeze_phase": {
            "value": 1.572, "unit": "rad",
            "confidence": "headline",
            "note": "Zhou-He TDSE-confirmed retrieval",
        },
    },
    qualitative=[
        "certifies sub-shot-noise squeezing where g2(0) is blind "
        "(multimode squeezed light mimics thermal statistics)",
        "first moment carries only the coherent displacement "
        "(squeezing-blind)",
    ],
    notes="PREPRINT provenance; promote once peer-reviewed.",
))

_register(BenchmarkDataset(
    key="lemieux2025",
    missing_for_quantitative=['measured sideband g2 values per order', 'BSV seed mode number and seed/pump ratio'],
    paper="Lemieux et al., 'Photon bunching in high-harmonic emission "
          "controlled by quantum light'",
    year=2025,
    reference="Nature Photonics 19, 767 (2025) -- PEER-REVIEWED",
    doi="10.1038/s41566-025-01673-6",
    platform="ZnO high-harmonic sidebands perturbed by bright "
             "squeezed vacuum",
    quantities={
        "sideband_g2_first_order": {
            "value": 3.0, "unit": "",
            "confidence": "approximate",
            "note": "single-mode BSV-seeded first-order sideband "
                    "inherits g2 = 3 (multimode reduces toward "
                    "1 + 2/M)",
        },
        "super_bunching_threshold": {
            "value": 2.0, "unit": "",
            "confidence": "headline",
            "note": "sideband comb exceeds thermal bunching, growing "
                    "with mixing order",
        },
    },
    qualitative=[
        "harmonic photon statistics controlled by the quantum seed",
        "super-bunching cascade: g2_m = Gamma(M/2+2m)Gamma(M/2)/"
        "Gamma(M/2+m)^2 grows steeply with the mixing order m",
    ],
    notes="Peer-reviewed anchor for qshhg_sidebands; closed-form "
          "channel theory from Boroumand et al. arXiv:2505.22536 "
          "(PREPRINT).",
))

_register(BenchmarkDataset(
    key="riveradean2025",
    paper="Rivera-Dean, Stammer, Ciappina & Lewenstein, 'Structured "
          "Squeezed Light Allows for High-Harmonic Generation in "
          "Classically Forbidden Geometries'",
    year=2025,
    reference="PRL 135, 013801 (2025) -- PEER-REVIEWED",
    doi="10.1103/4hdl-bdwj",
    platform="circularly polarized driver + squeezed orthogonal "
             "polarization mode; ellipticity-gated HHG response",
    quantities={
        "forbidden_activation": {
            "value": 1, "unit": "bool",
            "confidence": "headline",
            "note": "HHG activated in the classically forbidden "
                    "circular geometry by quantum fluctuations",
        },
        "squeezing_controls_yield": {
            "value": 1, "unit": "bool",
            "confidence": "headline",
            "note": "yield grows monotonically with orthogonal-mode "
                    "squeezing",
        },
    },
    qualitative=[
        "fluctuation-induced symmetry breaking: the orthogonal field "
        "is mean-free -- the yield is driven by its variance",
        "classical bright limit recovers the forbidden geometry "
        "(relative fluctuations vanish)",
        "bicircular quantum leakage into 3n lines: arXiv:2603.24377 "
        "(PREPRINT)",
    ],
    notes="Peer-reviewed anchor for the chiral_qhhg module.",
))

_register(BenchmarkDataset(
    key="rasputnyi2026",
    paper="Rasputnyi, Karuseichyk, Leuchs, Tani, Seletskiy & Chekhova, "
          "'Kerr-induced non-Gaussianity of a bright ultrafast quantum "
          "state'",
    year=2026,
    reference="Optica 13, 1232-1237 (2026); arXiv:2512.17797 -- PEER-REVIEWED (status verified 2026-09-02)",
    doi="10.1364/OPTICA.599324",
    platform="25-fs BSV (N ~ 1e12 photons) through a Kerr medium; "
             "single-shot f-2f Husimi sampling",
    quantities={
        "photons_per_pulse": {
            "value": 1e12, "unit": "",
            "confidence": "headline",
            "note": "macroscopic BSV pulse",
        },
        "pulse_duration_fs": {
            "value": 25.0, "unit": "fs",
            "confidence": "headline",
            "note": "ultrafast BSV",
        },
        "deterministic_s_shape": {
            "value": 1, "unit": "bool",
            "confidence": "headline",
            "note": "Gaussian -> S-shaped Husimi with the "
                    "intensity-dependent nonlinear phase; "
                    "deterministic (no post-selection)",
        },
    },
    qualitative=[
        "Wigner negativity NOT observable: BSV is mixed under minute "
        "loss; the state is rigorously a mixture of pure squeezed "
        "coherent states whose components carry loss-tolerant "
        "Kerr-induced negativity",
        "the Kerr unitary commutes with n: photon statistics exactly "
        "invariant -- only phase-space shape changes",
    ],
    notes="Peer-reviewed (Optica 13, 1232 (2026)).",
    missing_for_quantitative=[
        "total nonlinear (Kerr) phase of the 25-fs pulse in the medium",
        "optical loss between the Kerr medium and the f-2f sampler",
        "measured Husimi S-shape parameters (amplitude-phase correlation) with uncertainties",
        "technical (excess) noise level that masks the global Wigner negativity",
    ]
))

_register(BenchmarkDataset(
    key="lyubarov2025",
    paper="Lyubarov, Gorlach, Segal, Birk, Nemirovsky-Levy, Plotnik & "
          "Segev, photonic-time-crystal vacuum amplification and "
          "continuous-variable cluster states",
    year=2025,
    reference="Optica Quantum 3, 366 (2025) -- PEER-REVIEWED "
              "(citation per gap-analysis survey); lineage: Lyubarov "
              "et al., Science 377, 425 (2022)",
    doi="10.1364/OPTICAQ.3.000366",
    platform="time-periodic index modulation; momentum band gap; "
             "parametric vacuum amplification (theory-forward: no "
             "measurement-level anchors -- formula-level only)",
    quantities={
        "gap_half_width": {
            "value": 0.5, "unit": "delta*Omega",
            "confidence": "headline",
            "note": "first Mathieu tongue: kappa = delta Omega/2",
        },
        "max_growth_rate": {
            "value": 1.0, "unit": "kappa",
            "confidence": "headline",
            "note": "g = sqrt(kappa^2 - Delta^2), maximal at gap "
                    "center",
        },
    },
    qualitative=[
        "each (k, -k) pair two-mode squeezed: broadband twin-beam BSV",
        "multi-frequency modulation wires pairs into CV cluster "
        "states; nullifier law Var = 0.5 e^{-2r}",
        "optical-frequency PTCs require modulation beyond current "
        "experiments",
    ],
    notes="Formula-level anchors, cross-checked against exact Floquet "
          "monodromy.",
))

# ---------------------------------------------------------------------------
# classical macroscopic-HHG anchors (propagation module oracles)
# ---------------------------------------------------------------------------

_register(BenchmarkDataset(
    key="spasibko2017",
    paper="Spasibko, Kopylov, Krutyanskiy, Murzina, Leuchs, Chekhova, 'Multiphoton effects enhanced due to ultrafast photon-number fluctuations'",
    year=2017,
    reference="PRL 119, 223603",
    doi="10.1103/PhysRevLett.119.223603",
    platform="second-, third- and fourth-harmonic generation in LiNbO3 from spectrally filtered BSV (1600 nm, 5 kHz) versus a post-selected pseudo-coherent source",
    quantities={
        "g2_bsv": {"value": 2.97, "unit": "", "uncertainty": 0.06, "confidence": "headline", "note": "Methods; theory (2n-1)!! = 3"},
        "g3_bsv": {"value": 14.8, "unit": "", "uncertainty": 0.6, "confidence": "headline", "note": "theory 15"},
        "g4_bsv": {"value": 108.0, "unit": "", "uncertainty": 9.0, "confidence": "headline", "note": "theory 105"},
        "enhancement_shg": {"value": 2.86, "unit": "", "uncertainty": 0.08, "confidence": "headline", "note": "Table I, A_BSV/A_ps"},
        "enhancement_thg": {"value": 13.6, "unit": "", "uncertainty": 0.8, "confidence": "headline", "note": "Table I"},
        "enhancement_fhg": {"value": 71.0, "unit": "", "uncertainty": 6.0, "confidence": "headline", "note": "Table I; FH generated with reduced g4 = 69 +- 2"},
        "fhg_bunching": {"value": 110.0, "unit": "", "uncertainty": 20.0, "confidence": "headline", "note": "measured g2 of the fourth harmonic (text); theory for ideal BSV 184"},
        "thermal_enhancement_shg_thg_fhg": {"value": [2.0, 2.5, 4.0], "unit": "", "confidence": "approximate", "note": "BSV versus thermal-statistics BSV, no uncertainties given; theory (2n-1)!!/n! = 1.5, 2.5, 4.4"},
    },
    qualitative=["n-photon rates scale as g^(n) of the pump", "harmonic bunching g2_{n omega} = g^(2n)/(g^(n))^2"],
    notes="Peer-reviewed. Numbers with uncertainties transcribed from Table I and the Methods of the open-access arXiv version (1705.07159); shipped as CSV files under benchmarks/data and attached through load_digitized_csv, so the quantitative checks exercise the digitized-data path.",
))

_register(BenchmarkDataset(
    key="prabhu2026",
    paper="Prabhu, Dixit, 'Sensing quantum fluctuations via forbidden harmonics in quantum materials'",
    year=2026,
    reference="Phys. Rev. B (accepted 17 August 2026)",
    doi="10.1103/v886-ypf7",
    platform="theory: graphene driven by counter-rotating omega/2omega bicircular light with a squeezed component; helicity-resolved harmonic spectra and intensity correlations",
    quantities={
        "forbidden_orders": {"value": [3, 6, 9], "unit": "harmonic order", "confidence": "headline",
                              "note": "orders 3n forbidden for the classical bicircular field by the dynamical symmetry"},
        "allowed_helicity": {"value": {"3n+1": +1, "3n-1": -1}, "unit": "", "confidence": "headline",
                              "note": "alternating helicity of the allowed orders"},
        "activated_g2_excess": {"value": 1.0, "unit": "", "confidence": "approximate",
                                 "note": "forbidden harmonics show strongly enhanced super-Poissonian statistics; the fluctuation-induced part obeys g2 = 3 in linear response"},
    },
    qualitative=["squeezing-induced fluctuations of a component with a polarization profile different from the classical component break the dynamical symmetry and activate the forbidden orders",
                 "relative-phase-controlled helicity switching of the lowest activated orders",
                 "forbidden harmonics transduce the non-classical statistics of the squeezed driving mode"],
    notes="Peer-reviewed (accepted); arXiv:2605.28236 (Stammer, Rivera-Dean, Kim, Chacon, Gao, Granados, 'Symmetry breaking by quantum light in solid-state high-harmonic generation') is a distinct work that this paper cites, not the preprint of this record; it shares the engines and awaits its own record. Parameters of the published calculation not fully transcribed; the checks are symmetry anchors and signatures with chosen parameters (gapped graphene m = 0.03 a.u., E = 0.012 a.u., 800 nm).",
))

_register(BenchmarkDataset(
    key="lange2026ssh",
    paper="Lange, Madsen, 'Edge states and quantum optical high-harmonic generation from topological insulators'",
    year=2026,
    reference="arXiv:2602.16454 (PREPRINT)",
    doi="10.48550/arXiv.2602.16454",
    platform="theory: finite Su-Schrieffer-Heeger chain (trivial and topological phases, edge states) with a quantum-optical treatment of the emitted harmonics",
    quantities={
        "winding_number": {"value": {"topological": 1, "trivial": 0}, "unit": "", "confidence": "headline", "note": "bulk invariant of the chiral chain"},
        "edge_states": {"value": 2, "unit": "states", "confidence": "headline", "note": "zero-energy edge states of the open topological chain, energies ~ (v/w)^N"},
        "squeezing_at_gap": {"value": True, "unit": "", "confidence": "headline", "note": "harmonics squeezed at the band-gap frequency in both phases"},
        "squeezing_discrimination": {"value": "short chains only", "unit": "", "confidence": "headline",
                                      "note": "both the degree of squeezing and the harmonic spectrum discriminate the phases only through the edge states of the open chain; both contrasts decay with the chain length, and a ring with uniform site spacing gives identical results in the two phases"},
    },
    qualitative=["the strength of the dipole coupling governs the nonclassical response", "bulk-edge overlap grows in short topological chains"],
    notes="Preprint (checked 2026-09-04). Checks use chosen parameters (v = 0.06, w = 0.10 a.u., a = 5, drive 0.02 a.u. so that the gap 0.080 a.u. is the fourth harmonic).",
    missing_for_quantitative=["validity: see neufeld2023topology and benchmarks.topology_flags - bulk harmonic signatures, including near-gap squeezing, are not topology-specific"]))

_register(BenchmarkDataset(
    key="liu2026",
    paper="Liu, Zhang, Wang, Yuan, 'Theory of high-harmonic generation with quantum light'",
    year=2026,
    reference="Phys. Rev. Research 8, 023326",
    doi="10.1103/y3gr-tsns",
    platform="theory: fully quantum HHG for arbitrary driving fields from the dipole-correlation operator; mean-field plus fluctuation decomposition; harmonic photon statistics inherited from the driver",
    quantities={
        "coherent_limit": {"value": 1.0, "unit": "", "confidence": "headline", "note": "for a coherent driver the fluctuation part reduces to the vacuum contribution of order 1/nbar"},
        "statistics_inheritance": {"value": "g2_q - 1 = (2 p_q)^2 Var(dq)", "unit": "", "confidence": "headline",
                                    "note": "intra-harmonic bunching from the driver's relative amplitude variance in linear response (p_q the amplitude exponent)"},
        "ordering_squeezed_vacuum": {"value": 3.0, "unit": "", "confidence": "headline", "note": "normally ordered g2 = 3 + 1/nbar; the Husimi (anti-normal) average gives (3 nbar + 2)/(nbar + 1)"},
    },
    qualitative=["the fluctuation component of the dipole-correlation operator carries the response to zero-mean drivers",
                 "harmonic photon statistics inherit the driver's statistics order by order"],
    notes="Peer-reviewed. Checks are closed-form limits of the operator expansion (coherent limit, linear-response inheritance, moment ordering) and the documented validity edge for large relative fluctuations.",
))

_register(BenchmarkDataset(
    key="riveradean2026",
    paper="Rivera-Dean, Kanti, ..., Krueger, Tzallas, 'Propagation effects in high harmonic generation media driven by bright squeezed vacuum light'",
    year=2026,
    reference="Nature Communications (2026)",
    doi="10.1038/s41467-026-75173-8",
    platform="theory: fully quantized propagation of bright squeezed vacuum through an argon medium; ionization and photon loss decohere the driver and the harmonics and cap the useful propagation length",
    quantities={
        "decoherence_with_length": {"value": True, "unit": "", "confidence": "headline", "note": "coherence and purity of the driver decrease along the medium; squeezing converts into phase diffusion"},
        "maximum_propagation_length": {"value": "finite", "unit": "", "confidence": "headline", "note": "nonclassical harmonics survive only up to a length set by loss and dephasing"},
        "narrow_distribution_robustness": {"value": True, "unit": "", "confidence": "approximate", "note": "drivers with narrower intensity distributions decohere less"},
    },
    qualitative=["ionization loss and plasma dephasing are node dependent", "the harmonic nonclassicality is bounded by the lossless value and decays with length"],
    notes="Peer-reviewed. Checks are Gaussian-channel signatures with chosen parameters (the SFA of a hydrogen-like atom in a gas with argon's dispersion and absorption, 1.5e14 W/cm^2, 2e19 cm^-3, 0.1 mm), the channel-composition closed form and the Constant formula for the harmonic of one node of fixed ionization.",
))

_register(BenchmarkDataset(
    key="jiang2026",
    paper="Jiang, Pan, Wu et al., 'Nonlinear atomic tunnelling boosted by bright squeezed vacuum'",
    year=2026,
    reference="Nature 654, 356",
    doi="10.1038/s41586-026-10485-9",
    platform="experiment: strong-field ionization of sodium atoms by bright squeezed vacuum with g2 = 1.5, compared with coherent pulses of equal effect",
    quantities={"wavelength_nm": {"value": 1580.0, "unit": "nm", "confidence": "headline", "note": "Methods, experimental details"},
                "coherent_peak_intensity": {"value": 1e13, "unit": "W/cm^2", "confidence": "approximate", "note": "estimated in the interaction region (Methods); no BSV focal intensity given"},

        "effective_intensity_boost": {"value": 23.7, "unit": "", "confidence": "headline",
                                       "note": "300 nJ of BSV (g2 = 1.5) ionizes like a 7.1 uJ coherent pulse: pulse-energy ratio 23.7"},
        "driver_g2": {"value": 1.5, "unit": "", "confidence": "headline", "note": "multimode BSV; g2 = 1 + 2/M gives M = 4 in the gamma-law picture"},
        "photoelectron_broadening": {"value": True, "unit": "", "confidence": "headline", "note": "broadened photoelectron energy spectrum under BSV"},
    },
    qualitative=["the tunnelling boost is a tail effect of the photon statistics", "light-electron entanglement after ionization (QADK theory)"],
    notes="Peer-reviewed. Wavelength 1,580 nm and a coherent peak intensity of about 1e13 W/cm^2 in the interaction region are transcribed from the Methods; the BSV focal intensity is not given, so the boost is compared through the driver's normalized intensity moments (multiphoton regime) and the tunnelling (ADK) average, with the effective nonlinearity inferred from the measured boost. Source-Data availability to be verified before attaching curves.",
))

_register(BenchmarkDataset(
    key="heimerl2025",
    paper="Heimerl, Rasputnyi, Poelloth, Meier, Chekhova, Hommelhoff, 'Quantum light drives electrons strongly at metal needle tips'",
    year=2025,
    reference="Nature Physics 21, 1899",
    doi="10.1038/s41567-025-03087-1",
    platform="experiment: strong-field photoemission from a tungsten needle tip driven by bright squeezed vacuum (1600 nm, ~25 fs, ~1e11 photons per pulse, 1 kHz), photon-number-resolved per shot",
    quantities={
        "plateau_only_under_postselection": {"value": True, "unit": "", "confidence": "headline",
                                              "note": "the strong-field plateau and cutoff appear only when shots are post-selected by photon number; shot-averaged spectra show no plateau"},
        "cutoff_exponent": {"value": 0.65, "unit": "", "uncertainty": 0.2, "confidence": "headline",
                             "note": "fitted power-law exponent of the 5 %-cut-off of the shot-averaged spectra (count rate at 5 % of each "
                                     "spectrum's maximum) versus the mean BSV pulse energy (Fig. 2b); the post-selected cutoffs grow linearly "
                                     "with the post-selected photon number, as under coherent driving (Fig. 3c)"},
        "pulse_energy_range_nj": {"value": [3.2, 17.0], "unit": "nJ", "confidence": "headline", "note": "electron spectra versus pulse energy (Source Data Figs. 2 and 3)"},
    },
    qualitative=["electrons driven by bright squeezed vacuum behave as if driven by an ensemble of coherent states"],
    notes="Peer-reviewed; open Source Data (Figs. 2 and 3). Attach the digitized cutoff-versus-energy curve as benchmarks/data/heimerl2025_cutoff.csv (columns x = pulse energy nJ, y = cutoff eV, yerr) to promote the exponent check to a quantitative one; the shipped checks are signatures of the post-selection picture with chosen tip parameters (W, 4.5 eV, enhancement 10).",
))

_register(BenchmarkDataset(
    key="sharapova2020",
    paper="Sharapova, Frascella, Riabinin, Perez, Tikhonova, Lemieux, Boyd, Leuchs, Chekhova, 'Properties of bright squeezed vacuum at increasing brightness'",
    year=2020,
    reference="Phys. Rev. Research 2, 013371",
    doi="10.1103/PhysRevResearch.2.013371",
    platform="theory and experiment: high-gain parametric down-conversion with gain-dependent Schmidt modes; coupled integro-differential equations exchanging the (k,t) and (omega,z) representations",
    quantities={
        "mode_number_decrease": {"value": True, "unit": "", "confidence": "headline",
                                  "note": "the effective mode number decreases with parametric gain; the fixed-shape Schmidt picture cannot reproduce the observed spectral broadening"},
        "mode_reshaping": {"value": True, "unit": "", "confidence": "headline",
                            "note": "the Schmidt mode shapes evolve along the crystal at high gain"},
        "spectral_broadening_percent": {"value": 27.0, "unit": "%", "confidence": "approximate",
                                         "note": "gain-induced spectral broadening measured by Spasibko, Iskhakov, Chekhova, Opt. Express 20, 7507 (2012) in a collinear degenerate configuration"},
    },
    qualitative=["a separable joint spectral amplitude gives a single mode whose shape is gain independent",
                 "broadening of the marginal requires a z-dependent phase mismatch; with a z-independent joint amplitude the marginal narrows as the lowest mode comes to dominate"],
    notes="Peer-reviewed. The library's checks are the closed-form low-gain limit, the separable-source identity and the qualitative gain dependence with chosen parameters (Gaussian pump, group-velocity mismatch); the published spectra are not transcribed.",
))

_register(BenchmarkDataset(
    key="thekkadath2024",
    paper="Thekkadath et al., 'Gain-induced group delay in spontaneous parametric down-conversion'",
    year=2024,
    reference="Phys. Rev. Lett. 133, 203601",
    doi="10.1103/PhysRevLett.133.203601",
    platform="theory and experiment: time ordering in high-gain parametric down-conversion; the amplified modes acquire a gain-dependent spectral phase and their group delay shifts with parametric gain",
    quantities={
        "delay_grows_with_gain": {"value": True, "unit": "", "confidence": "headline",
                                   "note": "the group delay of the down-converted modes increases with parametric gain; it is absent in the time-ordering-neglected treatment"},
        "commuting_limit": {"value": 0.0, "unit": "", "confidence": "headline",
                             "note": "no correction when the generators at different positions commute (a z-independent joint amplitude)"},
    },
    qualitative=["the first-order (time-ordering-neglected) treatment misplaces the mode phases at high gain",
                 "the second Magnus term captures the leading correction while the series converges"],
    notes="Peer-reviewed. The library's checks are the closed-form commuting limit, the linear growth of the Magnus ratio with gain, the improvement of the second-order over the first-order single exponential, and the qualitative growth of the group delay with chosen parameters; the measured delays are not transcribed. Theory context: Quesada and Sipe; Christ, Brecht, Mauerer, Silberhorn, New J. Phys. 15, 053038 (2013).",
))

_register(BenchmarkDataset(
    key="manceau2019",
    paper="Manceau, Spasibko, Leuchs, Filip, Chekhova, 'Indefinite-mean Pareto photon distribution from amplified quantum noise'",
    year=2019,
    reference="Phys. Rev. Lett. 123, 123606",
    doi="10.1103/PhysRevLett.123.123606",
    platform="experiment: supercontinuum and optical harmonics pumped by bright squeezed vacuum; photon-number distributions of the output",
    quantities={
        "pareto_exponent": {"value": 1.31, "unit": "", "confidence": "headline",
                             "note": "P(N) ~ N^-beta with beta = 1.31 for supercontinuum pumped by bright squeezed vacuum; below two, so the mean of the untruncated law is undefined"},
        "parametric_gain": {"value": 15.3, "unit": "", "uncertainty": 0.5, "confidence": "headline", "note": "gain of the pump squeezer"},
        "harmonics_definite_moments": {"value": True, "unit": "", "confidence": "headline",
                                        "note": "optical harmonics from the same pump give heavy-tailed distributions whose moments remain definite"},
    },
    qualitative=["the exponent is tunable through the experimental conditions",
                 "single-photon subtraction from such a distribution is a quantum-thermodynamic resource"],
    notes="Peer-reviewed. Convention: the reported exponent is that of P(N) ~ N^-beta, so a moment of order m exists only for beta > m+1 (tail index beta-1 > m); the checks are the closed-form truncated moments, the Hill estimator round trip and the divergence of the sample mean, with the measured beta as the target.",
))

_register(BenchmarkDataset(
    key="horoshko2019",
    paper="Horoshko, La Volpe, Arzani, Treps, Fabre, Kolobov, 'Bloch-Messiah reduction for twin beams of light'",
    year=2019,
    reference="Phys. Rev. A 100, 013837",
    doi="10.1103/PhysRevA.100.013837",
    platform="theory: Bloch-Messiah (Euler) reduction of the Gaussian unitary of non-degenerate parametric down-conversion",
    quantities={
        "eigenvalue_multiplicity": {"value": 2, "unit": "", "confidence": "headline",
                                     "note": "for twin beams every squeezing eigenvalue has multiplicity at least two, so the supermodes inside each subspace are fixed only up to a rotation"},
        "degenerate_source_multiplicity": {"value": 1, "unit": "", "confidence": "headline",
                                            "note": "a degenerate (single-beam) squeezer has non-degenerate eigenvalues and a unique supermode basis"},
    },
    qualitative=["the eigenmode ambiguity is removed by a further physical requirement, such as localization in the signal and idler arms"],
    notes="Peer-reviewed. Checks are closed-form multiplicity patterns of constructed symplectics and of a physical twin-beam source, plus the arm-localization of the resolved basis.",
))

_register(BenchmarkDataset(
    key="iskhakov2012",
    paper="Iskhakov, Agafonov, Chekhova, Leuchs, 'Polarization-entangled light pulses of 10^5 photons'",
    year=2012,
    reference="Phys. Rev. Lett. 109, 150502",
    doi="10.1103/PhysRevLett.109.150502",
    platform="experiment: macroscopic polarization entanglement of bright twin beams, certified through the variances of Stokes-operator differences",
    quantities={
        "photons_per_pulse": {"value": 1e5, "unit": "photons", "confidence": "approximate",
                               "note": "polarization-entangled pulses of more than 1e5 photons"},
        "entanglement_scaling": {"value": 2.0, "unit": "power of the mean photon number", "confidence": "headline",
                                  "note": "the degree of polarization entanglement grows as the square of the mean photon number: the brighter the beam, the more entangled"},
        "noise_reduction": {"value": "below shot noise", "unit": "", "confidence": "headline",
                             "note": "the variance of the squeezed Stokes operator falls below the shot-noise level of the beam"},
    },
    qualitative=["the witness is a variance criterion on Stokes-operator differences, not a Bell test"],
    notes="Peer-reviewed. Checks are the closed-form noise reduction factor of ideal twin beams behind loss, the quadratic brightness scaling and the certification of a macroscopic beam with chosen parameters.",
))

_register(BenchmarkDataset(
    key="iskhakov2016",
    paper="Iskhakov, Usenko, Andersen, Filip, Chekhova, Leuchs, 'Heralded source of bright multi-mode mesoscopic sub-Poissonian light'",
    year=2016,
    reference="Opt. Lett. 41, 2149",
    doi="10.1364/OL.41.002149",
    platform="experiment: conditional preparation of bright sub-Poissonian light by measuring one arm of a two-colour macroscopic twin beam",
    quantities={
        "fano_factor": {"value": 0.63, "unit": "", "uncertainty": 0.01, "confidence": "headline",
                         "note": "conditional photon-number Fano factor of the heralded arm"},
        "photons_per_pulse": {"value": 6.3e5, "unit": "photons", "confidence": "headline", "note": "brightness of the heralded state"},
        "twin_beam_nrf_db": {"value": 7.8, "unit": "dB", "confidence": "headline", "note": "twin-beam noise reduction of the source"},
    },
    qualitative=["up to eight times noise suppression below the shot-noise level"],
    notes="Peer-reviewed. The ideal-correlation model relates the Fano factor to the heralding efficiency, F = 1 - eta_h; the measured F is used as an inference of that efficiency rather than as a prediction, because the difference from the twin-beam noise reduction is the correlation lost to filtering and detection.",
))

_register(BenchmarkDataset(
    key="perez2015",
    paper="Perez, Spasibko, Sharapova, Tikhonova, Leuchs, Chekhova, 'Giant narrowband twin-beam generation along the pump-energy propagation direction'; with Perez et al., Opt. Lett. 39, 2403 (2014)",
    year=2015,
    reference="Nat. Commun. 6, 7707",
    doi="10.1038/ncomms8707",
    platform="experiment: beamlike (walk-off compensated) twin-beam emission and aperture-limited single-spatial-mode bright squeezed vacuum",
    quantities={
        "enhancement": {"value": 100.0, "unit": "", "confidence": "approximate",
                         "note": "more than two orders of magnitude more generation when one twin beam is emitted along the pump Poynting vector"},
        "modes_per_beam": {"value": 2.0, "unit": "modes", "confidence": "headline", "note": "angular and spectral narrowing to fewer than two modes per beam"},
        "aperture_spatial_modes": {"value": 1.1, "unit": "modes", "confidence": "headline",
                                    "note": "1.1 spatial modes behind a hard aperture on a collinear source (Opt. Lett. 39, 2403)"},
    },
    qualitative=["removing the group-velocity mismatch improves phase matching and raises the flux"],
    notes="Peer-reviewed. The library's spectral model captures the aperture route to a single spatial mode. The flux enhancement of walk-off compensation is a high-gain transverse effect that the one-dimensional low-gain model does not contain: there the walk-off term only tilts the phase-matching ridge and leaves the acceptance unchanged (corrected; before, a closed form claimed the enhancement). The angular narrowing of beamlike emission is transverse and is not resolved either, which is stated in the engine scope.",
))

_register(BenchmarkDataset(
    key="finger2015",
    paper="Finger, Iskhakov, Joly, Chekhova, Russell, 'Raman-free, noble-gas-filled photonic-crystal fiber source for ultrafast, very bright twin-beam squeezed vacuum'",
    year=2015,
    reference="Phys. Rev. Lett. 115, 143602",
    doi="10.1103/PhysRevLett.115.143602",
    platform="experiment: four-wave mixing in an argon-filled kagome photonic-crystal fibre; twin beams without a Raman background",
    quantities={
        "photons_per_mode": {"value": 2500.0, "unit": "photons", "confidence": "headline", "note": "per-mode brightness"},
        "bandwidth_thz": {"value": 50.0, "unit": "THz", "confidence": "headline", "note": "twin-beam bandwidth"},
        "frequency_modes": {"value": 5.0, "unit": "modes", "confidence": "headline", "note": "one spatial mode and fewer than five frequency modes"},
    },
    qualitative=["a noble gas has no Raman background, so the twin beams carry no Raman noise floor"],
    notes="Peer-reviewed. The check is the mode content and the Raman-free flag of the four-wave-mixing joint amplitude with chosen fibre parameters; the absolute brightness depends on the pump energy and is not transcribed.",
))

_register(BenchmarkDataset(
    key="lemieux2016",
    paper="Lemieux, Manceau, Sharapova, Tikhonova, Boyd, Leuchs, Chekhova, 'Engineering the frequency spectrum of bright squeezed vacuum via group velocity dispersion in an SU(1,1) interferometer'",
    year=2016,
    reference="Phys. Rev. Lett. 117, 183601",
    doi="10.1103/PhysRevLett.117.183601",
    platform="theory and experiment: dispersion in the gap of a nonlinear interferometer reshapes the frequency spectrum and the Schmidt modes of the output",
    quantities={
        "spectrum_tunable": {"value": True, "unit": "", "confidence": "headline",
                              "note": "the group-velocity dispersion of the gap tunes the frequency spectrum and the Schmidt-mode content of the bright squeezed vacuum"},
    },
    qualitative=["the two amplifiers interfere with a quadratic spectral phase between them"],
    notes="Peer-reviewed. The check is that the dispersion of the gap changes the mode number and the marginal width of the output in a one-dimensional spectral model with chosen parameters.",
))

_register(BenchmarkDataset(
    key="gorlach2020",
    paper="Gorlach, Neufeld, Rivera, Cohen, Kaminer, 'The quantum-optical nature of high harmonic generation'",
    year=2020,
    reference="Nat. Commun. 11, 4598",
    doi="10.1038/s41467-020-18218-w",
    platform="theory: fully quantum description of high-harmonic generation with a quantized driving field; per-harmonic photon statistics and driver-harmonic entanglement",
    quantities={
        "classical_limit": {"value": True, "unit": "", "confidence": "headline",
                             "note": "a bright coherent driver recovers the classical harmonic amplitude, with the quantum corrections vanishing as 1/nbar"},
        "driver_harmonic_entanglement": {"value": True, "unit": "", "confidence": "headline",
                                          "note": "the driving mode and the harmonics end in an entangled state whenever the harmonic response depends on the driver field"},
        "photon_statistics": {"value": "driver dependent", "unit": "", "confidence": "headline",
                               "note": "the Mandel factor of each harmonic follows the driver's quadrature statistics"},
    },
    qualitative=["the harmonic amplitude is an operator-valued function of the driving field, so the emission is a conditional displacement"],
    notes="Peer-reviewed. The library's exact route solves the conditional-displacement problem in a truncated Fock space; the checks are the classical limit, the product-state identity when the response is field independent, and the driver-statistics dependence, with chosen parameters (argon SFA, 800 nm, 1e14 W/cm^2).",
))

_register(BenchmarkDataset(
    key="gorlach2023",
    paper="Gorlach, Even Tzur, Birk, Krueger, Rivera, Cohen, Kaminer, 'High-harmonic generation driven by quantum light'",
    year=2023,
    reference="Nat. Phys. 19, 1689",
    doi="10.1038/s41567-023-02127-y",
    platform="theory: high-harmonic generation driven by coherent, Fock, thermal and squeezed light; cutoff and yield at equal mean intensity",
    quantities={
        "yield_follows_quadrature_variance": {"value": True, "unit": "", "confidence": "headline",
                                               "note": "drivers with broader field-quadrature distributions generate more harmonic light at equal mean intensity, which is how thermal and squeezed states exceed the coherent-state cutoff"},
    },
    qualitative=["coherent and Fock drivers follow the standard cutoff law while thermal and squeezed drivers exceed it"],
    notes="Peer-reviewed. The exact route reproduces the monotonic dependence of the harmonic photon number on the driver's amplitude-quadrature variance at fixed mean amplitude; the absolute cutoff comparison needs the depleted multimode treatment of the ensemble engines and is checked there.",
))

_register(BenchmarkDataset(
    key="stammer2026_antibunching",
    paper="Stammer, Rivera-Dean, Lewenstein, 'Photon anti-bunching in high harmonic generation'; single-emitter statistics: Gombkoetoe, Foeldi, Varro, Phys. Rev. A 104, 033703 (2021)",
    year=2026,
    reference="arXiv:2606.17620 -- PREPRINT",
    doi="10.48550/arXiv.2606.17620",
    platform="theory: anti-bunched harmonic emission from a small number of emitters; the signature of high-harmonic light that no classical field ensemble can reproduce",
    quantities={
        "antibunching_predicted": {"value": True, "unit": "", "confidence": "headline",
                                    "note": "g2(0) below one for harmonic emission from a single emitter, with no semiclassical counterpart"},
        "dilution_with_emitters": {"value": 1.0, "unit": "power of the emitter number", "confidence": "headline",
                                    "note": "the coherence law dilutes the intensity correlation as 1/N, so the anti-bunching depth falls with the emitter number"},
    },
    qualitative=["bunching is reproduced by a classical ensemble of driver amplitudes; anti-bunching is not",
                 "the measurement cost grows as the square of the emitter number"],
    notes="PREPRINT provenance (arXiv:2606.17620, checked 2026-09-10); promote once peer-reviewed. The checks are closed forms of the witness (Fock states, loss invariance of g2, the coherence-law dilution and the resulting shot scaling) and the resulting statement that anti-bunching is a few-emitter observable; the predicted magnitude for a specific medium is not transcribed.",
))

_register(BenchmarkDataset(
    key="lange2025hierarchy",
    paper="Lange, Madsen, 'Hierarchy of approximations for describing quantum light from high-order harmonic generation: a Fermi-Hubbard-model study'",
    year=2025,
    reference="Phys. Rev. A 111, 013113",
    doi="10.1103/PhysRevA.111.013113",
    platform="theory: ladder of approximations for the photonic state emitted by a correlated many-electron system, with a Markov-state approximation admitting a closed-form photonic state",
    quantities={
        "markov_closed_form": {"value": True, "unit": "", "confidence": "headline",
                                "note": "replacing the emitter current correlation by white noise of the same area gives a closed-form photonic state, exact in the short-memory limit"},
        "validity_ladder": {"value": True, "unit": "", "confidence": "headline",
                             "note": "each approximation has a stated regime, so a calculation must declare which rung it stands on"},
    },
    qualitative=["the Markov state overestimates the emission once the memory time reaches the inverse emitted frequency"],
    notes="Peer-reviewed. The library's checks are the closed-form ratio 1/(1 + (omega tau)^2) between the Markov and non-Markovian photon numbers for an exponentially correlated current, its short-memory limit, and the completeness of the route decision table; the Fermi-Hubbard numbers of the paper are not transcribed.",
))

_register(BenchmarkDataset(
    key="riveradean2025mtef",
    paper="Rivera-Dean, Ciappina et al., 'Quantum electrodynamics in high-harmonic generation: multitrajectory Ehrenfest and exact quantum analysis'",
    year=2025,
    reference="J. Chem. Theory Comput. 21, 283",
    doi="10.1021/acs.jctc.4c01253",
    platform="theory: benchmark of an approximate trajectory method against the exact single-mode quantum electrodynamic solution of the same problem",
    quantities={
        "routes_agree_where_valid": {"value": True, "unit": "", "confidence": "headline",
                                      "note": "approximate and exact routes agree on the observables both can address, and separate where the approximation's assumptions fail"},
    },
    qualitative=["genuine quantum effects survive the comparison, most visibly for phase-squeezed drivers"],
    notes="Peer-reviewed. The library's check runs every route applicable to a bright coherent driver on one problem and requires them to agree inside the tolerance each documents; the trajectory method of the paper is not implemented.",
))

_register(BenchmarkDataset(
    key="cutoff_fluctuations2026",
    paper="'Nonclassical cutoff fluctuations in squeezed-light-driven high-harmonic generation'",
    year=2026,
    reference="arXiv:2605.21925 -- PREPRINT",
    doi="10.48550/arXiv.2605.21925",
    platform="theory: shot-to-shot fluctuations of the high-harmonic cutoff under a squeezed driver; the variance of the cutoff as a self-calibrating witness of sub-shot-noise driving",
    quantities={
        "sub_sql_cutoff_variance": {"value": True, "unit": "", "confidence": "headline",
                                     "note": "amplitude squeezing suppresses the shot-to-shot cutoff variance below the coherent-driver value, which no positive Glauber-Sudarshan representation allows"},
        "self_calibrating": {"value": True, "unit": "", "confidence": "headline",
                              "note": "the coherent reference is fixed by the mean photon number rather than by a separate calibration run"},
    },
    qualitative=["the cutoff transduces the driver's photon-number Fano factor when it responds linearly to the intensity"],
    notes="PREPRINT provenance (arXiv:2605.21925, checked 2026-09-10); promote once peer-reviewed. The library's checks are the Fano closed forms of the standard drivers, the coherent reference, the ponderomotive bound on the cutoff slope with depletion pulling the measured value below it, and the failure of the linear transduction for broad intensity distributions; the magnitudes reported for a specific medium are not transcribed.",
))

_register(BenchmarkDataset(
    key="lange2024correlation",
    paper="Lange, Hansen, Madsen, 'Electron-correlation-induced nonclassicality of light from high-order harmonic generation'",
    year=2024,
    reference="Phys. Rev. A 109, 033110",
    doi="10.1103/PhysRevA.109.033110",
    platform="theory: Fermi-Hubbard chain driven by a strong field; the quantum state of the emitted light from the connected current correlations of the correlated many-electron state",
    quantities={
        "uncorrelated_limit_is_coherent": {"value": True, "unit": "", "confidence": "headline",
                                            "note": "without electron-electron interaction the momentum occupations are conserved by the Peierls Hamiltonian, so the current has no fluctuation and the emitted light is exactly a coherent state"},
        "correlation_makes_light_nonclassical": {"value": True, "unit": "", "confidence": "headline",
                                                  "note": "a finite on-site interaction gives a non-vanishing connected current correlation, so the emitted mode acquires fluctuation photons and is no longer coherent"},
    },
    qualitative=["the non-classicality is tied to non-vanishing time correlations of the current operator, not to the harmonic yield"],
    notes="Peer-reviewed. Checks are the exact vanishing of the connected correlation in the uncorrelated closed-shell limit, the Hermiticity of the correlation, and the growth of the fluctuation photon number with the interaction, on a finite ring at the sizes exact diagonalization allows; the published spectra are not transcribed.",
))

_register(BenchmarkDataset(
    key="lange2025exciton",
    paper="Lange, Hansen, Madsen, 'Excitonic enhancement of squeezed light in quantum-optical high-harmonic generation from a Mott insulator'",
    year=2025,
    reference="Phys. Rev. Lett. 135, 043603",
    doi="10.1103/PhysRevLett.135.043603",
    platform="theory: extended Fermi-Hubbard chain; the nearest-neighbour interaction binds a doublon-holon (Mott) exciton and the emitted light is squeezed",
    quantities={
        "exciton_binding_grows_with_V": {"value": True, "unit": "", "confidence": "headline",
                                          "note": "the nearest-neighbour interaction binds the doublon-holon pair below the upper Hubbard band, so the brightest optical excitation moves down in energy as V grows"},
        "squeezing_from_the_interaction": {"value": True, "unit": "", "confidence": "headline",
                                            "note": "the minimum quadrature variance falls below the vacuum level as V is turned on, and the frequency of the minimum moves down with the exciton energy"},
    },
    qualitative=["squeezing appears at a distinct frequency set by the many-body excitation rather than spread over the plateau"],
    notes="Peer-reviewed. Checks are the V = 0 regression identity against the plain Hubbard model, the monotone decrease of the brightest excitation energy with V, and the appearance and deepening of squeezing with V, with chosen parameters on a finite ring (L = 4, t0 = 0.026, U = 0.26 a.u.); the published frequencies are not transcribed.",
))

_register(BenchmarkDataset(
    key="bicircular_leakage2026",
    paper="'Bicircular quantum-light high-harmonic generation: leakage into the forbidden 3n lines'",
    year=2026,
    reference="arXiv:2603.24377v2 -- PREPRINT",
    doi="10.48550/arXiv.2603.24377",
    platform="theory: omega-2omega bicircular driving with a quantum component; fluctuations of the field asymmetry leak intensity into the lines the classical selection rule forbids",
    quantities={
        "forbidden_line_intensity_linear_in_variance": {"value": 1.0, "unit": "power of the asymmetry variance", "confidence": "headline",
                                                         "note": "the forbidden amplitude is linear in the per-shot asymmetry and its mean vanishes, so the forbidden intensity is linear in the variance"},
        "classical_limit_is_dark": {"value": 0.0, "unit": "", "confidence": "headline",
                                     "note": "with no fluctuation the 3n lines vanish identically"},
    },
    qualitative=["the allowed 3n+-1 lines keep their alternating helicity while the forbidden lines are populated"],
    notes="PREPRINT provenance (arXiv:2603.24377v2, checked 2026-09-10); promote once peer-reviewed. The engine ships as chiral_qhhg.bicircular_quantum_lines; the checks are the closed-form linearity in the variance and the dark classical limit.",
))

_register(BenchmarkDataset(
    key="topology_statistics2026",
    paper="Ilin, Solntsev, Iorsh, 'Quantum optical signatures of band topology in solid-state high harmonics'",
    year=2026,
    reference="arXiv:2604.20388 -- PREPRINT",
    doi="10.48550/arXiv.2604.20388",
    platform="theory: universal Lindblad-type equation for the joint photon-matter density matrix in a weak-correlation expansion; an SSH chain in a one-sided cavity, with the quantum properties of the emitted field set by the current-current fluctuations of the material",
    quantities={
        "statistics_from_current_fluctuations": {"value": True, "unit": "", "confidence": "headline",
                                                  "note": "the field-counting statistics of the emitted harmonics follow from the current-current fluctuations of the material, without a separate Kerr mechanism"},
        "topology_enters_the_photon_statistics": {"value": True, "unit": "", "confidence": "headline",
                                                   "note": "the topological phase of the chain gives a stronger harmonic response and stronger quantum-light signatures than the trivial phase"},
    },
    qualitative=["rotating the photon space onto the driving laser separates a classically pumped lattice from a photonic vacuum",
                 "in the mesoscopic regime the genuine quantum Kerr term is higher order in the coupling and negligible beside the current fluctuations"],
    notes=("PREPRINT provenance (arXiv:2604.20388, checked 2026-09-10); promote once peer-reviewed. The registered checks are the "
           "closed forms of the field-counting estimator and the topological invariant carried with it. No check asserts that the "
           "photon-counting readout discriminates the phases more robustly than squeezing: g2 diverges for a nearly dark mode, and "
           "near the gap the trivial chain emits of order 1e-11 photons per mode, so a contrast built from those modes reports the "
           "window convention rather than the topology; the couplings at which the registered squeezing contrast of lange2026ssh is "
           "non-zero also push the linearized transfer past positivity. The scan ships as a flagged diagnostic "
           "(hhg_click_statistics.topology_counting_scan) and the comparison is left open pending the cavity geometry of the paper."),
    missing_for_quantitative=["validity: see neufeld2023topology and benchmarks.topology_flags - bulk harmonic signatures, including near-gap squeezing, are not topology-specific"]))

_register(BenchmarkDataset(
    key="pizzi2023",
    paper="Pizzi, Gorlach, Rivera, Nunnenkamp, Kaminer, 'Light emission from strongly driven many-body systems'",
    year=2023,
    reference="Nat. Phys. 19, 551",
    doi="10.1038/s41567-022-01910-7",
    platform="theory: light emitted by a strongly driven ensemble of emitters; correlations between the emitters, built by interaction or by joint coupling to the field, decide how far the emission departs from a classical state",
    quantities={
        "independent_emitters_dilute": {"value": 1.0, "unit": "power of the emitter number", "confidence": "headline",
                                         "note": "without emitter-emitter correlation every intensity correlation is diluted as 1/N, which is the coherence law"},
        "correlation_defeats_the_dilution": {"value": True, "unit": "", "confidence": "headline",
                                              "note": "fully correlated emitters radiate with the single-emitter statistics whatever their number"},
    },
    qualitative=["interrupting the correlation build-up with the strong drive controls how non-classical the emission is",
                 "high-harmonic generation can therefore diagnose correlations in a many-body system"],
    notes="Peer-reviewed. The library's checks are the exact interpolation g2(N) - 1 = [g2(1) - 1](1 + (N-1)c)/N between the coherence law at c = 0 and the undiluted limit at c = 1, verified against propagation.n_emitter_scaling; the microscopic mechanism that builds the correlation is not modelled.",
))

_register(BenchmarkDataset(
    key="lange2024noninteger",
    paper="Lange, Hansen, Madsen, 'Noninteger high-harmonic generation from extended correlated systems'",
    year=2024,
    reference="Phys. Rev. A 109, 063103",
    doi="10.1103/PhysRevA.109.063103",
    platform="theory: Fermi-Hubbard chain; emission at noninteger multiples of the drive frequency, read as the population of several Floquet states",
    quantities={
        "noninteger_lines_from_floquet_population": {"value": True, "unit": "", "confidence": "headline",
                                                      "note": "a single populated Floquet state emits only at integer harmonics; several populated states add sidebands at the quasi-energy differences"},
    },
    qualitative=["the coupling to different Floquet states depends on the pulse and on the electron-electron interaction"],
    notes="Peer-reviewed. Checks are the zero-field identity between the Floquet quasi-energies and the static eigenvalues folded into the first zone, the unitarity of the one-period propagator, and the classification of integer and noninteger peaks on a constructed spectrum; the published spectra are not transcribed.",
))

_register(BenchmarkDataset(
    key="farley2025",
    paper="Farley, Pinsolle, Reulet, 'Sensing quantum vacuum fluctuations with non-Gaussian electronic noise'",
    year=2025,
    reference="Phys. Rev. Lett. 134, 166301; arXiv:2404.06594",
    doi="10.1103/PhysRevLett.134.166301",
    platform="experiment: the shot noise of a tunnel junction modulated by the vacuum fluctuations of a resistor at ultralow temperature, detected as a third moment of the voltage in the microwave domain",
    quantities={
        "third_moment_is_absolute": {"value": True, "unit": "", "confidence": "headline",
                                      "note": "noise added by the amplification chain is independent of the source and symmetric, so it cancels from a third cumulant; the measurement is not offset by the added noise that limits second-moment measurements"},
        "vacuum_survives_at_zero_temperature": {"value": 0.5, "unit": "quanta", "confidence": "headline",
                                                 "note": "the environment keeps its zero-point half quantum as the temperature goes to zero, and that residue is what the third moment senses"},
    },
    qualitative=["a resistor terminating a transmission line acts as a one-dimensional vacuum for microwave modes",
                 "the junction noise depends on bias, so a fluctuating bias modulates it and correlates the two"],
    notes=("Peer-reviewed. This is an electronic rather than a photon-counting measurement and sits in a detection domain the "
           "library covers in this module alone; the module carries the statistics of the scheme (junction shot noise, the "
           "environment's zero-point density, the resulting third cumulant and the exact cancellation of independent added "
           "noise) and not a circuit simulator. The measured cumulant values of the paper are not transcribed: the checks are "
           "the closed-form limits and the cancellation identity, with chosen circuit parameters."),
))

_register(BenchmarkDataset(
    key="stammer2026_symmetry",
    paper="Stammer, Rivera-Dean, Kim, Chacon, Gao, Granados, 'Symmetry breaking by quantum light in solid-state high-harmonic generation'",
    year=2026,
    reference="arXiv:2605.28236 -- PREPRINT",
    doi="10.48550/arXiv.2605.28236",
    platform="theory: graphene and MoS2, two crystals of different rotational symmetry, driven by circularly polarized quantum light; the fluctuations break the dynamical symmetry of the field while leaving the crystal symmetry intact",
    quantities={
        "helicity_zero_channel": {"value": True, "unit": "", "confidence": "headline",
                                   "note": "the quantum nature of the driver opens a helicity-zero interaction channel that relaxes the classical selection rule and populates the forbidden orders"},
        "selection_rule_follows_the_rotational_order": {"value": True, "unit": "", "confidence": "headline",
                                                         "note": "a circular driver on an N-fold crystal allows q = nN +- 1, so the hexagonal and three-fold materials have different classically allowed sets"},
        "fluctuation_opened_orders": {"value": True, "unit": "", "confidence": "headline",
                                       "note": "the quantum driver adds the harmonics q = 3j: 3 and 9 in graphene, whose spectrum keeps only odd harmonics, and the orders 3j in MoS2"},
    },
    qualitative=["the crystal symmetry is preserved; only the dynamical symmetry of the driving field is broken",
                 "quantum states of light act as a degree of control over harmonic generation in solids"],
    notes=("PREPRINT provenance (arXiv:2605.28236, checked 2026-09-10); promote once peer-reviewed. This is a distinct work from "
           "prabhu2026, which it is cited alongside: that record treats bicircular light on graphene as a fluctuation sensor, "
           "while this one treats single-colour circular light on two materials of different rotational order. The checks are "
           "the classical selection rule at zero fluctuation, the helicity assignment of the allowed orders, the difference "
           "between the two materials, the orders the fluctuations open (q = 3j: 3 and 9 on the hexagonal material, whose even "
           "orders stay dark), the same lines from a model response with the crystal's symmetry, and the linearity of the "
           "intensity that the helicity-zero channel activates in the variance."),
))

_register(BenchmarkDataset(
    key="lewenstein1994",
    paper="Lewenstein, Balcou, Ivanov, L'Huillier, Corkum, 'Theory of high-harmonic generation by low-frequency laser fields'",
    year=1994,
    reference="PRA 49, 2117",
    doi="10.1103/PhysRevA.49.2117",
    platform="theory: strong-field approximation with a Gaussian bound state; saddle-point evaluation",
    quantities={
        "cutoff_law": {"value": 3.17, "unit": "U_p", "confidence": "headline",
                        "note": "harmonic cutoff at I_p + 3.17 U_p"},
        "spa_plateau_agreement_db": {"value": 3.0, "unit": "dB", "confidence": "approximate",
                                      "note": "target: stationary-phase orbit amplitudes within 3 dB of the grid SFA over the mid-plateau"},
    },
    qualitative=["short and long quantum orbits below the cutoff, coalescing at the cutoff",
                 "the plain stationary-phase approximation diverges at the cutoff (uniform approximation needed)"],
    notes="Peer-reviewed.",
))

_register(BenchmarkDataset(
    key="constant1999",
    missing_for_quantitative=["validity: see neufeld2023topology and benchmarks.topology_flags - bulk harmonic signatures, including near-gap squeezing, are not topology-specific", 'single-atom response normalization (absolute) to predict the 4e-5 efficiency'],
    paper="Constant et al., 'Optimizing high harmonic generation in "
          "absorbing gases'",
    year=1999,
    reference="PRL 82, 1668",
    doi="10.1103/PhysRevLett.82.1668",
    platform="xenon gas cell, 40 fs / 1.5 mJ / 800 nm / 1 kHz",
    quantities={
        "conversion_efficiency_h15": {
            "value": 4e-5, "unit": "",
            "confidence": "headline",
            "note": "record H15 conversion efficiency in xenon",
        },
        "criterion_length": {
            "value": 3.0, "unit": "L_abs",
            "confidence": "headline",
            "note": "optimization criterion L_med > 3 L_abs",
        },
        "criterion_coherence": {
            "value": 5.0, "unit": "L_abs",
            "confidence": "headline",
            "note": "optimization criterion L_coh > 5 L_abs",
        },
    },
    qualitative=[
        "absorption-limited yield saturates at 4*L_abs^2 "
        "(density-independent maximum)",
    ],
))

_register(BenchmarkDataset(
    key="borzsonyi2008",
    paper="Borzsonyi et al., 'Dispersion measurement of inert gases "
          "and gas mixtures at 800 nm'",
    year=2008,
    reference="Appl. Opt. 47, 4856",
    doi="10.1364/AO.47.004856",
    platform="spectral interferometry of noble gases at 800 nm",
    quantities={
        "n_minus_1_Ar": {"value": 2.8e-4, "unit": "@1 bar/273 K",
                         "confidence": "headline",
                         "note": "argon refractivity at 800 nm"},
        "n_minus_1_Ne": {"value": 6.7e-5, "unit": "@1 bar/273 K",
                         "confidence": "headline",
                         "note": "neon refractivity at 800 nm"},
        "n_minus_1_He": {"value": 3.4e-5, "unit": "@1 bar/273 K",
                         "confidence": "headline",
                         "note": "helium refractivity at 800 nm"},
    },
    qualitative=["Lorentz-Lorenz pressure scaling verified to 0.7%"],
))

_register(BenchmarkDataset(
    key="henke1993",
    paper="Henke, Gullikson & Davis, X-ray interactions tables",
    year=1993,
    reference="At. Data Nucl. Data Tables 54, 181",
    doi="10.1006/adnd.1993.1013",
    platform="tabulated XUV/X-ray photoabsorption cross-sections",
    quantities={
        "sigma_Ar_26eV": {"value": 33.0, "unit": "Mb",
                          "confidence": "approximate",
                          "note": "argon near-peak photoabsorption"},
        "sigma_Ar_cooper_48eV": {"value": 0.7, "unit": "Mb",
                                 "confidence": "approximate",
                                 "note": "argon Cooper minimum "
                                         "(photoabsorption, ~48 eV)"},
    },
    qualitative=[],
))

# ---------------------------------------------------------------------------
# nuclear quantum optics in thin-film X-ray cavities
# ---------------------------------------------------------------------------

_register(BenchmarkDataset(
    key="rohlsberger2012",
    paper="Röhlsberger, Wille, Schlage & Sahoo, 'Electromagnetically induced transparency with resonant nuclei in a "
          "cavity'",
    year=2012,
    reference="Nature 482, 199",
    doi="10.1038/nature10741",
    platform="two ensembles of 57Fe nuclei (the 14.4 keV Mössbauer resonance) in a low-finesse planar X-ray cavity, at an "
             "antinode (superradiant) and a node (subradiant) of the cavity field, probed by nuclear resonant reflectivity "
             "at grazing incidence",
    quantities={
        "transparency_window": {"value": 1.0, "unit": "", "confidence": "headline",
                                "note": "a transparency window in the nuclear resonant reflectivity when one ensemble "
                                        "sits at an antinode and one at a node of the cavity field"},
        "resonance_kev": {"value": 14.4, "unit": "keV", "confidence": "headline",
                          "note": "the 57Fe Mössbauer transition"},
    },
    qualitative=[
        "the nuclei behave as effective three-level systems with two degenerate excited levels, one superradiant and "
        "one subradiant",
        "the radiative coupling of the two ensembles by the cavity field acts as the control field of the Λ scheme and "
        "cancels the resonant absorption",
    ],
    missing_for_quantitative=["the layer system and grazing angle of the cavity, and the measured reflectivity spectra "
                              "of the primary figures",
                              "the cavity-mediated coupling of the two ensembles, an input of "
                              "xray_qo.nuclear_eit_spectrum rather than a value computed from the layer structure"],
))

# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------

def list_benchmarks() -> list[str]:
    """Registered benchmark keys."""
    return sorted(_REGISTRY)

def get_benchmark(key: str) -> BenchmarkDataset:
    if key not in _REGISTRY:
        raise KeyError(f"unknown benchmark {key!r}; available: "
                       f"{list_benchmarks()}")
    return _REGISTRY[key]

def load_digitized_csv(path: str, key: str,
                       label: str = "default") -> BenchmarkDataset:
    """Attach a user-digitized dataset (columns ``x, y[, y_err]``).

    Comment lines start with ``#``. The data is stored under
    ``dataset.digitized[label]`` and preferred by validators where
    applicable — the intended path from headline-value checks to true
    curve-level validation.
    """
    ds = get_benchmark(key)
    arr = np.loadtxt(path, delimiter=",", comments="#", ndmin=2)
    if arr.shape[1] < 2:
        raise ValueError("CSV needs at least two columns: x, y")
    rec = {"x": arr[:, 0], "y": arr[:, 1]}
    if arr.shape[1] > 2:
        rec["y_err"] = arr[:, 2]
    if ds.digitized is None:
        ds.digitized = {}
    ds.digitized[label] = rec
    return ds
