# SPDX-License-Identifier: MIT
"""Provenance registry: every model derived from an arXiv preprint.

House rule: models derived from unrefereed preprints are flagged in
docstrings, in the ``provenance`` fields of return dictionaries, in the
benchmark records, AND here, in one machine-readable place with the
publication status.  A diagnostic whose criterion rests on a preprint
labels its own output ``provisional`` through :func:`stamp`.

Status values: ``"preprint"`` (unrefereed at the time of the last
verification), ``"published"`` (peer-reviewed version located; the entry
carries the journal reference and DOI).  ``verified`` records the date of
the last status check and ``source`` where the metadata came from (the
arXiv listing; journal versions from the arXiv journal reference or an
exact-title Crossref record).  :func:`provenance_report` lists the
registry, and the test suite asserts that every arXiv identifier used in
the source is registered with a verified date, real author names and title,
and a journal reference and DOI whenever the status is ``published``;
placeholders are rejected.
"""

from __future__ import annotations

import glob
import os
import re
from pathlib import Path as _Path

PREPRINTS: dict = {
    "1705.03608": dict(
        title='H2+, HeH and H2: approximating potential curves, calculating rovibrational states',
        authors='H. Olivares-Pilon, A. V. Turbiner',
        year=2017, status="preprint", journal=None, doi=None,
        verified="2026-10-05", source="arxiv.org/pdf/1705.03608: title page and Table I (E0 and Delta E of H2+ at R = 2.0)",
        used_by=("tdse3d.molecular", "benchmarks.records_survey:molecules")),
    "1006.1824": dict(
        title='Two-center interference and ellipticity in high-order harmonic generation from H2+',
        authors='E. V. van der Zwan, M. Lein',
        year=2010, status="preprint", journal=None, doi=None,
        verified="2026-10-05", source="paper/refs.bib entry, sourced when record molecules was written (library 2.11.4); not refetched",
        used_by=("tdse3d.molecular_spectra", "benchmarks.records_survey:molecules")),
    "cond-mat/0507009": dict(
        title='Electron transport in ZnO thin films',
        authors='T. Makino, Y. Segawa, A. Tsukazaki, A. Ohtomo, M. Kawasaki',
        year=2005, status="preprint", journal=None, doi=None,
        verified="2026-10-05", source="arxiv.org/pdf/cond-mat/0507009: title page and Table I (electron effective mass 0.24 m0, citing Landolt-Boernstein vol. 17)",
        used_by=("benchmarks.records_survey:solids",)),
    "1101.3950": dict(
        title='Stability of boron nitride bilayers: Ground state energies, interlayer distances, and tight-binding description',
        authors='R. M. Ribeiro, N. M. R. Peres',
        year=2011, status="published", journal='Phys. Rev. B 83, 235312 (2011)', doi='10.1103/PhysRevB.83.235312',
        verified="2026-10-12", source="arxiv.org/pdf/1101.3950: title page (the tight-binding parameters of the hBN monolayer); journal version from the repository record of the DOI",
        used_by=("solids.materials", "benchmarks.records_methods:sbe_grids_and_films")),
    "1011.5970": dict(
        title='Full characterisation of the quantum spiral bandwidth of entangled biphotons',
        authors='F. M. Miatto, A. M. Yao, S. M. Barnett',
        year=2010, status="published", journal='Phys. Rev. A 83, 033816 (2011)', doi='10.1103/PhysRevA.83.033816',
        verified="2026-11-19", source="arxiv.org/abs/1011.5970: title, authors and the DOI of the journal version (the spiral spectrum of a thin crystal with Gaussian collection modes)",
        used_by=("structured_light.spiral",)),
    "2010.13510": dict(
        title='Optical Excitations with Electron Beams: Challenges and Opportunities',
        authors='F. J. García de Abajo, V. Di Giulio',
        year=2020, status="published", journal='ACS Photonics 8, 945 (2021)', doi='10.1021/acsphotonics.0c01950',
        verified="2026-11-19", source="arxiv.org/abs/2010.13510: title, authors and the DOI of the journal version (the coupling of a free electron to an optical field)",
        used_by=("dynamics.engines",)),
    "2112.10117": dict(
        title='Effect of interlayer coupling and symmetry on high-order harmonic generation from monolayer and bilayer hexagonal boron nitride',
        authors='D. Kim, Y. Lee, A. Chacón, D. E. Kim',
        year=2021, status="published", journal='Symmetry 14, 84 (2022)', doi='10.3390/sym14010084',
        verified="2026-10-12", source="arxiv.org/pdf/2112.10117: title page (the hBN model for harmonics); journal version from the publisher's article page (MDPI, Symmetry 14(1), 84)",
        used_by=("solids.materials", "benchmarks.records_methods:sbe_grids_and_films")),
    "1107.0075": dict(
        title='Electronic structure of silicon-based nanostructures',
        authors='G. G. Guzmán-Verri, L. C. Lew Yan Voon',
        year=2007, status="published", journal='Phys. Rev. B 76, 075131 (2007)', doi='10.1103/PhysRevB.76.075131',
        verified="2026-10-12", source="arxiv.org/pdf/1107.0075: Table I (the two-centre sp3s* parameters of silicon); posted on arXiv in 2011, after the journal version (repository record of the DOI)",
        used_by=("solids.materials", "benchmarks.records_methods:sbe_grids_and_films")),
    "1305.6089": dict(
        title='Three-band tight-binding model for monolayers of group-VIB transition metal dichalcogenides',
        authors='G.-B. Liu, W.-Y. Shan, Y. Yao, W. Yao, D. Xiao',
        year=2013, status="published", journal='Phys. Rev. B 88, 085433 (2013)', doi='10.1103/PhysRevB.88.085433',
        verified="2026-10-12", source="arxiv.org/pdf/1305.6089: Table II (the GGA and LDA parameters of MoS2); journal version from the DOI record",
        used_by=("solids.materials", "benchmarks.records_methods:sbe_grids_and_films")),
    "1806.03974": dict(
        title='Determination of the spectral variation origin in high-order harmonic generation in noble gases',
        authors='V.E. Nefedova, M.F. Ciappina, O. Finke, M. Albrecht, J. Vábek, M. Kozlová, N. Suárez, E. Pisanty, M. Lewenstein, J. Nejdl',
        year=2018, status="published", journal='Phys. Rev. A 98, 033414 (2018)', doi='10.1103/PhysRevA.98.033414',
        verified="2026-09-10", source="arxiv.org/abs/1806.03974 metadata; journal version from the arXiv journal reference or an exact-title Crossref record",
        used_by=['xray_qo']),
    "2202.08202": dict(
        title='Efficient generation of high-order harmonics in gases',
        authors="R. Weissenbilder, S. Carlström, L. Rego, C. Guo, C.M. Heyl, P. Smorenburg, E. Constant, C.L. Arnold, A. L'Huillier",
        year=2022, status="preprint", journal=None, doi=None,
        verified="2026-09-10", source="arxiv.org/abs/2202.08202 metadata; journal version from the arXiv journal reference or an exact-title Crossref record",
        used_by=['propagation']),
    "2311.01371": dict(
        title='Metrological robustness of high photon number optical cat states',
        authors='P. Stammer, T.F. Martos, M. Lewenstein, G. Rajchel-Mieldzioć',
        year=2023, status="published", journal='Quantum Sci. Technol. 9, 045047 (2024)', doi='10.1088/2058-9565/ad7881',
        verified="2026-09-10", source="arxiv.org/abs/2311.01371 metadata; journal version from the arXiv journal reference or an exact-title Crossref record",
        used_by=['nongaussian.fisher']),
    "2404.06594": dict(
        title='Sensing Quantum Vacuum Fluctuations with Non-Gaussian Electronic Noise',
        authors='C. Farley, E. Pinsolle, B. Reulet',
        year=2024, status="published", journal='Phys. Rev. Lett. 134, 166301 (2025)', doi='10.1103/PhysRevLett.134.166301',
        verified="2026-09-10", source="arxiv.org/abs/2404.06594 metadata; journal version from the arXiv journal reference or an exact-title Crossref record",
        used_by=['measure.electronic', 'benchmarks record farley2025']),
    "2411.02311": dict(
        title='Observation of a Multimode Displaced Squeezed State in High-Harmonic Generation',
        authors='D. Theidel, V. Cotte, P. Heinzel, H. Griguer, M. Weis, R. Sondenheimer, H. Merdji',
        year=2024, status="published", journal='Phys. Rev. Research 7, 033223 (2025)', doi='10.1103/6r6n-pxfp',
        verified="2026-09-10", source="arxiv.org/abs/2411.02311 metadata; journal version from the arXiv journal reference or an exact-title Crossref record",
        used_by=['benchmarks record theidel2024 (multimode follow-up of the displaced-squeezed-state observation)']),
    "2502.09427": dict(
        title='Measuring and controlling the birth of quantum attosecond pulses',
        authors='M.E. Tzur, C. Mor, N. Yaffe, M. Birk, A. Rasputnyi, O. Kneller, I. Nisim, I. Kaminer, M. Krüger, N. Dudovich, O. Cohen',
        year=2025, status="preprint", journal=None, doi=None,
        verified="2026-09-10", source="arxiv.org/abs/2502.09427 metadata; journal version from the arXiv journal reference or an exact-title Crossref record",
        used_by=['bsv_source']),
    "2503.22464": dict(
        title='Quantum light drives electrons strongly at metal needle tips',
        authors='J. Heimerl, A. Rasputnyi, J. Pölloth, S. Meier, M. Chekhova, P. Hommelhoff',
        year=2025, status="published", journal='Nat. Phys. 21, 1899 (2025)', doi='10.1038/s41567-025-03087-1',
        verified="2026-11-13", source="arxiv.org/abs/2503.22464 (the arXiv version); authors, title and DOI from the "
                                      "FAU research portal record cris.fau.de/publications/353353537; journal reference "
                                      "as the benchmarks record heimerl2025 holds it",
        used_by=['scenario preset heimerl2025 (the mean intensity at the apex, field enhancement included, the 8 um '
                 'focus, the enhancement 3.4 +- 0.6 and the 0.22 electrons detected per pulse)']),
    "2505.22536": dict(
        title='Quantum engineering of high harmonic generation',
        authors='N. Boroumand, A. Thorpe, G. Bart, L. Wang, D.N. Purschke, G. Vampa, T. Brabec',
        year=2025, status="preprint", journal=None, doi=None,
        verified="2026-09-10", source="arxiv.org/abs/2505.22536 metadata; journal version from the arXiv journal reference or an exact-title Crossref record",
        used_by=['qshhg_sidebands']),
    "2507.12288": dict(
        title='Ultra-strong Quantum Squeezing Mediated by Plasma Waves',
        authors='K. Qu, N.J. Fisch',
        year=2025, status="preprint", journal=None, doi=None,
        verified="2026-09-10", source="arxiv.org/abs/2507.12288 metadata; journal version from the arXiv journal reference or an exact-title Crossref record",
        used_by=("media.plasma",)),
    "2509.19608": dict(
        title='Propagation of intense squeezed vacuum light in non-linear media',
        authors='J. Rivera-Dean, D. Kanti, P. Stammer, S. Carlström, N. Tsatrafyllis, M.Y. Ivanov, M. Lewenstein, P. Tzallas',
        year=2025, status="preprint", journal=None, doi=None,
        verified="2026-09-10", source="arxiv.org/abs/2509.19608 metadata; journal version from the arXiv journal reference or an exact-title Crossref record",
        used_by=['propagation', 'theory']),
    "2511.01097": dict(
        title='Attosecond quantum optical interferometry',
        authors='J. Rivera-Dean, L. Petrovic, M. Lewenstein, P. Stammer',
        year=2025, status="published", journal='Rep. Prog. Phys. (2026)', doi='10.1088/1361-6633/ae5847',
        verified="2026-09-10", source="arxiv.org/abs/2511.01097 metadata; journal version from the arXiv journal reference or an exact-title Crossref record",
        used_by=['atto_interferometry']),
    "2511.18362": dict(
        title='Attosecond-resolved quantum fluctuations of light and matter',
        authors='M. Even Tzur, C. Mor, N. Yaffe, M. Birk, A. Rasputnyi, O. Kneller, I. Nisim, I. Kaminer, M. Chekhova, M. Krüger, '
                'M. Ivanov, N. Dudovich, O. Cohen',
        year=2025, status="preprint", journal=None, doi=None,
        verified="2026-11-05", source="arxiv.org/abs/2511.18362v1 metadata (submitted 2025-11-23; no journal reference listed)",
        used_by=['atto_interferometry']),
    "2512.14174": dict(
        title='High-Order Harmonic Generation with Beyond-Semiclassical Emitter Dynamics: A Strong-Field Quantum Optical Heisenberg Picture Approach',
        authors='C.S. Lange, E.E. Lassen, R.V. Gothelf, L.B. Madsen',
        year=2025, status="published", journal='Phys. Rev. A 113, 053115 (2026)', doi='10.1103/3n7b-m3vt',
        verified="2026-09-10", source="arxiv.org/abs/2512.14174 metadata; journal version from the arXiv journal reference or an exact-title Crossref record",
        used_by=['propagation.n_emitter_scaling']),
    "2512.15458": dict(
        title='Benchmarking Atomic Ionization Driven by Strong Quantum Light',
        authors='Y.J. Mao, E.R. Zhou, Y. Li, P.L. He, F. He',
        year=2025, status="preprint", journal=None, doi=None,
        verified="2026-09-10", source="arxiv.org/abs/2512.15458 metadata; journal version from the arXiv journal reference or an exact-title Crossref record",
        used_by=['qhhg.fock_sfa (validity of the Husimi picture for joint electron-photon observables)']),
    "2512.17797": dict(
        title='Kerr-induced non-Gaussianity of ultrafast bright squeezed vacuum',
        authors='A. Rasputnyi, I. Karuseichyk, G. Leuchs, D. Seletskiy, M. Chekhova',
        year=2025, status="published", journal='Optica 13, 1232 (2026)', doi='10.1364/optica.599324',
        verified="2026-09-10", source="arxiv.org/abs/2512.17797 metadata; journal version from the arXiv journal reference or an exact-title Crossref record",
        used_by=['kerr_bsv', 'nongaussian.bsv_mixture', 'benchmarks: rasputnyi2026']),
    "2605.30224": dict(
        title='Heralded ultrafast generation of macroscopic quantum states in matter with bright squeezed vacuum light',
        authors='S. Imai',
        year=2026, status="published", journal="New J. Phys. (2026)", doi="10.1088/1367-2630/ae868e",
        verified="2026-09-20", source="arxiv.org/abs/2605.30224 metadata (submitted 28 May 2026) and the IOP record of the journal version",
        used_by=("theory.bsv_matter", "benchmarks.records_survey:imai2026", "benchmarks.watchlist:bsv_heralded_matter_states")),
    "2604.06707": dict(
        title='Attosecond quantum spectroscopy with entangled photon pairs',
        authors='Z. Lyu, F. Sun, S. Yi, J. Li, H. Liu, Q. He, Q. Gong, M. Ivanov, Y. Liu',
        year=2026, status="preprint", journal=None, doi="10.48550/arXiv.2604.06707",
        verified="2026-09-20", source="arxiv.org/abs/2604.06707 metadata (submitted 8 Apr 2026)",
        used_by=("qhhg.pair_driven_spectroscopy", "benchmarks.records_survey:lyu2026")),
    "2309.14435": dict(
        title='Nonclassical states of light after high-harmonic generation in semiconductors: a Bloch-based perspective',
        authors='J. Rivera-Dean, P. Stammer, A. S. Maxwell, Th. Lamprou, A. F. Ordonez, E. Pisanty, P. Tzallas, M. Lewenstein, M. F. Ciappina',
        year=2024, status="published", journal="Phys. Rev. B 109, 035203", doi="10.1103/PhysRevB.109.035203",
        verified="2026-09-21", source="arxiv.org/pdf/2309.14435 full text and the journal reference",
        used_by=("theory.bloch_quantum_optics", "benchmarks.records_survey:riveradean2024bloch")),
    "2211.00033": dict(
        title='Entanglement and non-classical states of light in a strong-laser driven solid-state system',
        authors='J. Rivera-Dean, P. Stammer, A. S. Maxwell, Th. Lamprou, A. F. Ordonez, E. Pisanty, P. Tzallas, M. Lewenstein, M. F. Ciappina',
        year=2022, status="preprint", journal=None, doi="10.48550/arXiv.2211.00033",
        verified="2026-09-21", source="reference [72] of arXiv:2309.14435; the Wannier-Bloch companion of the Bloch-based paper, with which the survey confused its identifier",
        used_by=("theory.bloch_quantum_optics",)),
    "2407.14139": dict(
        title='Complete retrieval of attosecond photoelectron dynamics from partially coherent states in entangled photoemission',
        authors='M. Berkane, R. Taieb, G. Granveau, P. Salieres, C. Bourassin-Bouchet, C. Leveque, J. Caillat',
        year=2025, status="published", journal="Phys. Rev. A 111, L041101", doi="10.1103/PhysRevA.111.L041101",
        verified="2026-09-21", source="arxiv.org/pdf/2407.14139 full text; journal reference from the HAL deposit hal-05026394",
        used_by=("atto_interferometry.entangled_photoemission", "benchmarks.records_survey:berkane2025")),
    "2608.15859": dict(
        title='Anomalous radiation pressure in strong-field ionization driven by quantum light',
        authors='X. Mao, F. He, P.-L. He',
        year=2026, status="preprint", journal=None, doi="10.48550/arXiv.2608.15859",
        verified="2026-09-21", source="arxiv.org/html/2608.15859 (submitted 16 Aug 2026)",
        used_by=("strong_field.radiation_pressure", "benchmarks.records_survey:mao2026")),
    "2411.17377": dict(
        title='Light statistics from large ensembles of independent two-level emitters: classical and nonclassical effects',
        authors='M. Bojer, A. Cidrim, P. P. Abrantes, R. Bachelard, J. von Zanthier',
        year=2025, status="published", journal="Phys. Rev. A 112, L061701", doi="10.1103/5ts6-nlrl",
        verified="2026-09-21", source="arxiv.org/html/2411.17377 with its supplemental derivation; journal reference and DOI from the APS abstract page (published 4 December 2025)",
        used_by=("qhhg.emitter_ensemble_statistics", "benchmarks.records_survey:bojer2025")),
    "2512.12412": dict(
        title='Photoelectron chiral dichroism induced by lasers without helicity via chiral hole wave-packets',
        authors='G. Bouskila, A. Fleischer, O. Neufeld',
        year=2026, status="published", journal="Phys. Rev. Lett. 137, 113201 (2026), as 'Photoelectron Chiral Dichroism Induced by Lasers without Helicity via Excited Chiral Electronic Wave Packets'", doi="10.1103/jxjx-c8r1",
        verified="2026-09-21", source="arxiv.org/html/2512.12412 with its supplement; journal title and DOI from the APS abstract page",
        used_by=("structured_light.nonhelical_pecd", "benchmarks.records_survey:bouskila2026")),
    "2509.20876": dict(
        title='Quantum path control in high-order harmonic generation via squeezed light',
        authors='F. Wang, C. Yang, X. Cui, L. He, T. Ou, R.-B. Jin, Q. Liao, P. Lan, P. Lu',
        year=2025, status="published", journal="Phys. Rev. A 112, 043119", doi="10.1103/hph3-kzb2",
        verified="2026-09-21", source="arxiv.org/pdf/2509.20876 full text with appendices; journal reference from the APS abstract page (published 22 October 2025); the survey listed the authors from Cui onwards",
        used_by=("semiclassical.squeezed_path_control", "benchmarks.records_survey:wang2025")),
    "2508.01621": dict(
        title='Microscopic analysis of above-threshold ionization driven by squeezed light',
        authors='J. Rivera-Dean, P. Stammer, C. Figueira de Morisson Faria, M. Lewenstein',
        year=2025, status="published", journal="Phys. Rev. A 112, 063101", doi="10.1103/hb3n-h2zy",
        verified="2026-09-21", source="arxiv.org/html/2508.01621 full text with appendices; journal reference and DOI from the UCL Discovery deposit (published 1 December 2025)",
        used_by=("strong_field.squeezed_ati", "benchmarks.records_survey:riveradean2025ati")),
    "2502.11803": dict(
        title='High-order harmonic generation in a crystal driven by quantum light',
        authors='R. V. Gothelf, C. S. Lange, L. B. Madsen',
        year=2025, status="published", journal="Phys. Rev. A 111, 063105", doi="10.1103/PhysRevA.111.063105",
        verified="2026-09-21", source="arxiv.org/html/2502.11803 full text with appendices; journal reference from the APS abstract page (published 6 June 2025)",
        used_by=("theory.intraband_quantum_drive", "theory.sbe_quantum", "benchmarks.records_survey:gothelf2025crystal")),
    "2509.19022": dict(
        title='High harmonic generation from a Bose-Einstein condensate',
        authors='P. Stammer',
        year=2026, status="published", journal="J. Phys. B: At. Mol. Opt. Phys. 59, 145301 (2026)", doi="10.1088/1361-6455/ae8630",
        verified="2026-09-22", source="arxiv.org/pdf/2509.19022 (v2, with the squeezing appendix); journal and DOI from the IOPscience listing (published 14 July 2026); article number not retrieved",
        used_by=("qhhg.bec_harmonics", "benchmarks.records_survey:stammer2026bec")),
    "2409.11873": dict(
        title='Macroscopic QED and noise currents in time-varying media',
        authors='S. A. R. Horsley, R. K. Baker',
        year=2025, status="published", journal="Phys. Rev. A 111, 053511", doi="10.1103/PhysRevA.111.053511",
        verified="2026-09-22", source="arxiv.org/html/2409.11873v1 full text; journal reference from the APS abstract page (published 12 May 2025, open access)",
        used_by=("propagation.time_varying_drude", "benchmarks.records_survey:horsley2025")),
    "2506.09704": dict(
        title='Accidental coincidences in camera-based high-dimensional entanglement certification',
        authors='R. Guitter, B. Courme, C. Verniere, P. Svihra, A. Nomerotski, H. Defienne',
        year=2025, status="published", journal="Opt. Lett. 50, 7532-7535", doi="10.1364/OL.569075",
        verified="2026-09-22", source="arXiv:2506.09704 abstract and supplement snippets; journal reference and DOI from the Optica abstract page (published 8 December 2025)",
        used_by=("measure.camera_entanglement", "benchmarks.records_survey:guitter2025")),
    "2310.13078": dict(
        title='Imaging of X-ray pairs in a spontaneous parametric down-conversion process',
        authors='J. C. Goodrich, R. Mahon, J. Hanrahan, M. Dziubelski, R. A. Abrahao, S. Karmakar, K. J. Gofron, T. Caswell, D. Allan, L. Berman, A. Fluerasu, A. Nomerotski, C. DaVia, S. McSweeney',
        year=2023, status="preprint", journal="journal version: Optica 13, 135-142 (2026), 'Quantum correlation imaging via X-ray parametric down-conversion'",
        verified="2026-09-22", source="arxiv.org/html/2310.13078v1 full text; the library's numbers are those of the arXiv version; the journal version's title and venue from the Stony Brook and ORNL repositories (published 20 January 2026). The survey attributed this work to the Shwartz group; it is from Brookhaven NSLS-II and Stony Brook",
        used_by=("xray_qo.xray_spdc_imaging", "benchmarks.records_survey:goodrich2023")),
    "2601.15565": dict(
        title='Bright pulsed squeezed light for quantum-enhanced precision microscopy',
        authors='A. Terrasson, L. Madsen, J. Q. Grim, W. P. Bowen',
        year=2026, status="preprint", journal="",
        verified="2026-09-22", source="arXiv:2601.15565 abstract and introduction (submitted 22 January 2026)",
        used_by=("applications.pulsed_squeezed_microscopy", "benchmarks.records_survey:terrasson2026")),
    "PhysRevLett.111.193602": dict(
        title='Stimulated emission tomography',
        authors='M. Liscidini, J. E. Sipe',
        year=2013, status="published", journal="Phys. Rev. Lett. 111, 193602", doi="10.1103/PhysRevLett.111.193602",
        verified="2026-09-22", source="standard reference for the technique; the library implements the scan on a synthetic joint amplitude",
        used_by=("expdata.stimulated_emission_tomography", "benchmarks.records_survey:liscidini2013")),
    "2409.13614": dict(
        title='Quantum electrodynamics in high-harmonic generation: multitrajectory Ehrenfest and exact quantum analysis',
        authors='S. de-la-Pena, O. Neufeld, M. Even Tzur, O. Cohen, H. Appel, A. Rubio',
        year=2025, status="published", journal="J. Chem. Theory Comput. 21, 283-290", doi="10.1021/acs.jctc.4c01206",
        verified="2026-09-22", source="arxiv.org/html/2409.13614 full text with appendices; journal reference and DOI from the publisher record (published online 24 December 2024). Its Eq. (9) is corrected in the library: the printed Wigner exponent is positive and assigns e^{2xi} to the displaced quadrature",
        used_by=("qedhhg.single_mode", "qedhhg.atoms", "qedhhg.envelopes", "benchmarks.records_survey:delapena2025qed")),
    "2512.03987": dict(
        title='Second-quantized numerical simulations of tunable entanglement in quantum high harmonic generation',
        authors='S. de-la-Pena, H. Appel, A. Rubio, O. Neufeld',
        year=2026, status="preprint", journal="",
        verified="2026-09-22", source="arxiv.org/pdf/2512.03987 full text with supplementary appendices (dated 16 March 2026)",
        used_by=("qedhhg.harmonic_modes", "qedhhg.atoms", "qedhhg.envelopes", "benchmarks.records_survey:delapena2026entanglement")),
    "2609.06480": dict(
        title='Quantum optics of harmonic generation in the strongly driven Jaynes-Cummings-type system',
        authors='M. Suman, S. Yi, M. Chekhova, M. Ivanov',
        year=2026, status="preprint", journal="",
        verified="2026-09-22", source="arxiv.org/abs/2609.06480 and the article HTML (submitted 6 September 2026); the reference states Omega_L = 0.2 omega_eg and its Eq. (1) for the coherent harmonic amplitude, but no coupling strengths, pulse lengths or truncations",
        used_by=("qedhhg.jaynes_cummings", "benchmarks.records_survey:suman2026jc")),
    "2409.11300": dict(
        title='Electrons herald non-classical light',
        authors='G. Arend, G. Huang, A. Feist, Y. Yang, J.-W. Henke, Z. Qiu, H. Jeng, A. S. Raja, R. Haindl, R. N. Wang, T. J. Kippenberg, C. Ropers',
        year=2025, status="published", journal="Nat. Phys. 21, 1855-1862", doi="10.1038/s41567-025-03033-1",
        verified="2026-09-23", source="arXiv:2409.11300 (v2, 3 December 2025) and the journal record (published 16 October 2025): 100 keV electrons, 40 um waveguide, 250 nm impact parameter, quasi-TM00 photons at 1300-1400 nm, HBT antibunching for one-quantum heralds and two-photon coincidences for two-quantum heralds",
        used_by=("hybrid.electron_heralded_light", "benchmarks.records_survey:arend2025")),
    "2307.14153": dict(
        title='Multiphoton electron emission with non-classical light',
        authors='J. Heimerl, A. Mikhaylov, S. Meier, H. Hollerer, I. Kaminer, M. Chekhova, P. Hommelhoff',
        year=2024, status="published", journal="Nat. Phys. 20, 945-950", doi="10.1038/s41567-024-02472-6",
        verified="2026-09-23", source="arXiv:2307.14153 abstract and the journal record: up to 65 electrons from one pulse at a mean of 0.27 electrons per pulse, a Poissonian likelihood of 1e-128, and the electron distribution tailored by the number of BSV modes",
        used_by=("expdata.nanotip_bsv_emission", "theory.frameworks:bsv_photoemission_statistics", "benchmarks: heimerl2024")),
    "2403.15337": dict(
        title='High harmonic generation by a bright squeezed vacuum',
        authors='A. Rasputnyi, Z. Chen, M. Birk, O. Cohen, I. Kaminer, M. Kruger, D. Seletskiy, M. Chekhova, F. Tani',
        year=2024, status="published", journal="Nat. Phys. 20, 1960-1965", doi="10.1038/s41567-024-02659-x",
        verified="2026-09-23", source="arXiv:2403.15337 full text with methods and supplement: single-mode BSV at 1.6 um (25 fs, 2e12 photons per pulse reaching 2e13), 6 um Mg:LiNbO3 and 1 um a-Si, harmonics 4-7 enhanced 5-15 times over coherent light of the same mean intensity, g(n) = (2n-1)!!, and the Husimi-average simulation recipe of its Eqs. 6-7",
        used_by=("qhhg.bsv_solid_hhg", "benchmarks: rasputnyi2024")),
    "1605.00534": dict(
        title='Ramsey-type phase control of free-electron beams',
        authors='K. E. Echternkamp, A. Feist, S. Schafer, C. Ropers',
        year=2016, status="published", journal="Nat. Phys. 12, 1000-1004", doi="10.1038/nphys3844",
        verified="2026-09-23", source="arXiv:1605.00534 abstract and journal reference: two spatially separated near-fields with polarization-controlled relative phase give constructive and destructive quantum interference of sequential interactions with free electrons",
        used_by=("dynamics.free_electron_ramsey", "benchmarks.records_survey:echternkamp2016", "benchmarks.watchlist:free_electron_qubits")),
    "PhysRevLett.123.231107": dict(
        title='Quantum-enhanced Advanced LIGO detectors in the era of gravitational-wave astronomy',
        authors='M. Tse, H. Yu, N. Kijbunchoo, A. Fernandez-Galiana, P. Dupej, L. Barsotti et al.',
        year=2019, status="published", journal="Phys. Rev. Lett. 123, 231107", doi="10.1103/PhysRevLett.123.231107",
        verified="2026-09-23", source="journal abstract and text: up to 3 dB above 50 Hz; 2.7 dB (3.2 dB maximum) at L1 raising the BNS range 14% to 140 Mpc, 2.0 dB at H1 for 12% to 120 Mpc; detection rate up 50% and 40%; 7.2 dB generated squeezing, 7.6 dB anti-squeezing, OPO escape efficiency 0.98",
        used_by=("applications.gw_squeezing", "benchmarks.records_survey:tse2019")),
    "npjqi.2016.26": dict(
        title='(Nearly) optimal P values for all Bell inequalities',
        authors='D. Elkouss, S. Wehner',
        year=2016, status="published", journal="npj Quantum Inf. 2, 16026", doi="10.1038/npjqi.2016.26",
        verified="2026-09-23", source="cited by the detection survey for p-values without the i.i.d. assumption; the library implements the binomial bound at the local winning probability",
        used_by=("expdata.bell_pvalues", "benchmarks.records_survey:elkouss2016")),
    "nphoton.2015.195": dict(
        title='Undoing the effect of loss on quantum entanglement',
        authors='A. E. Ulanov, I. A. Fedorov, A. A. Pushkina, Y. V. Kurochkin, T. C. Ralph, A. I. Lvovsky',
        year=2015, status="published", journal="Nat. Photon. 9, 764-768", doi="10.1038/nphoton.2015.195",
        verified="2026-09-23", source="journal record and the authors' account: a heralded noiseless amplifier restores the entanglement of a lossy two-mode squeezed state, at a success rate of order one in a million",
        used_by=("channels.nla_recovery", "benchmarks.records_survey:ulanov2015")),
    "andp.202500620": dict(
        title='High-order above-threshold ionization by thermal light', authors='D. B. Milosevic, W. Becker',
        year=2026, status="published", journal="Ann. Phys. (Berlin) 538, e00620", doi="10.1002/andp.202500620",
        verified="2026-09-23", source="journal abstract: thermal light as a superposition of coherent states contains components far above the mean intensity, raising the ionization probability by many orders of magnitude",
        used_by=("strong_field.quantum_light_ionization", "benchmarks.records_survey:milosevic2026thermal")),
    "1fsq-ffsv": dict(
        title='Intensity-dependent enhancements in strong-field ionization by quantum light', authors='D. Habibovic, D. B. Milosevic',
        year=2025, status="published", journal="Phys. Rev. A 112, L051103", doi="10.1103/1fsq-ffsv",
        verified="2026-09-23", source="journal abstract: BSV as a superposition of coherent states broadens the photoelectron spectrum and shapes intensity-dependent enhancements in HATI",
        used_by=("strong_field.quantum_light_ionization", "benchmarks.records_survey:habibovic2025")),
    "yrpf-r7p6": dict(
        title='High-order above-threshold ionization by squeezed coherent light', authors='D. Habibovic, D. B. Milosevic',
        year=2026, status="published", journal="Phys. Rev. A 113, 043124", doi="10.1103/yrpf-r7p6",
        verified="2026-09-23", source="journal abstract: the squeeze and displacement amplitudes strongly influence ionization, their phases much less; Husimi-Kano averaging unifies coherent, squeezed vacuum and squeezed coherent light",
        used_by=("strong_field.quantum_light_ionization", "benchmarks.records_survey:habibovic2026")),
    "science.aao5624": dict(
        title='Attosecond-resolved photoionization of chiral molecules', authors='S. Beaulieu, A. Comby, A. Clergerie, J. Caillat, D. Descamps, N. Dudovich, B. Fabre, R. Geneaux, F. Legare, S. Petit, B. Pons, G. Porat, T. Ruchon, R. Taieb, V. Blanchet, Y. Mairesse',
        year=2017, status="published", journal="Science 358, 1288-1294", doi="10.1126/science.aao5624",
        verified="2026-09-23", source="arXiv:2004.05010 abstract and journal record: forward-backward photoionization delays in camphor that depend on the ejection angle and reach 24 as",
        used_by=("structured_light.pecd_metrology", "benchmarks.records_survey:beaulieu2017")),
    "2208.05245": dict(
        title='Light-matter entanglement after above-threshold ionization processes in atoms',
        authors='J. Rivera-Dean, P. Stammer, A. S. Maxwell, T. Lamprou, P. Tzallas, M. Lewenstein, M. F. Ciappina',
        year=2022, status="published", journal="Phys. Rev. A 106, 063705", doi="10.1103/PhysRevA.106.063705",
        verified="2026-09-23", source="journal abstract and the authors' code record: light-electron entanglement after ATI in a one-dimensional model, the displacement's dependence on the laser parameters, and the entanglement of electrons emitted in opposite directions",
        used_by=("strong_field.ati_light_entanglement", "benchmarks.records_survey:riveradean2022")),
    "PhysRevLett.134.123202": dict(
        title='Atomic double ionization with quantum light', authors='H. Liu, H. Zhang, X. Wang, J. Yuan',
        year=2025, status="published", journal="Phys. Rev. Lett. 134, 123202", doi="10.1103/PhysRevLett.134.123202",
        verified="2026-09-23", source="bibliographic record confirmed through citing papers; the survey describes a framework for a two-electron atom in light of arbitrary quantum state, which the library implements as an average of a knee model over the driver's intensity law",
        used_by=("strong_field.double_ionization_quantum", "benchmarks.records_survey:liu2025double")),
    "PhysRevX.9.031002": dict(
        title='Ultrasensitive chiral spectroscopy by dynamical symmetry breaking in high harmonic generation',
        authors='O. Neufeld, D. Ayuso, P. Decleva, M. Y. Ivanov, O. Smirnova, O. Cohen',
        year=2019, status="published", journal="Phys. Rev. X 9, 031002", doi="10.1103/PhysRevX.9.031002",
        verified="2026-09-23", source="journal abstract: forbidden harmonics emitted only by chiral media, a nearly background-free signal correlated with the enantiomeric excess, handedness from the helicity, allowed harmonics as an in-spectrum reference, and up to 99% chiral-achiral signal from electric-dipole transitions only",
        used_by=("structured_light.chiral_hhg_symmetry", "benchmarks.records_survey:neufeld2019")),
    "2303.17300": dict(
        title='Are there universal signatures of topological phases in high-harmonic generation? Probably not.',
        authors='O. Neufeld, N. Tancogne-Dejean, H. Hubener, U. De Giovannini, A. Rubio',
        year=2023, status="published", journal="Phys. Rev. X 13, 031011", doi="10.1103/PhysRevX.13.031011",
        verified="2026-09-24", source="journal abstract: HHG helicity, anomalous ellipticity, elliptical dichroism and emission delays are all unreliable signatures of topological phases; crystal symmetry and chemistry dominate",
        used_by=("benchmarks.topology_flags", "benchmarks.records_survey:neufeld2023topology")),
    "2608.20119": dict(
        title='Geometric control of cat states in high harmonic generation',
        authors='A. Gaharwar, R. Borrego-Varillas, M. F. Ciappina, A. G. Ciriolo, J. Rivera-Dean, P. Stammer, P. Tzallas, E. Pisanty, M. Lewenstein',
        year=2026, status="preprint", journal="", doi="10.48550/arXiv.2608.20119",
        verified="2026-09-24", source="arXiv abstract (submitted 20 Aug 2026): geometric and topological properties of optical cat states generated in HHG via conditioning and post-selection, controlled by structured drivers",
        used_by=("qhhg.cat_geometry", "benchmarks.records_survey:gaharwar2026")),
    "2312.04442": dict(
        title='Generation of entanglement using a short-wavelength seeded free-electron laser', authors='S. Nandi, A. Stenquist, A. Papoulia, E. Olofsson et al., J. M. Dahlstrom',
        year=2024, status="published", journal="Sci. Adv. 10, eado0668", doi="10.1126/sciadv.ado0668",
        verified="2026-09-24", source="journal abstract: a free photoelectron entangled with a light-dressed ion at a seeded FEL; the classically measured spectra reveal the dressed-state dynamics; Autler-Townes splitting proportional to the field strength near the ionic core transition",
        used_by=("atto_interferometry.dressed_ion_entanglement", "benchmarks.records_survey:nandi2024")),
    "2405.03339": dict(
        title='Harnessing time symmetry to fundamentally alter entanglement in photoionization', authors='A. Stenquist, J. M. Dahlstrom',
        year=2025, status="published", journal="Phys. Rev. Research 7, 013270", doi="10.1103/PhysRevResearch.7.013270",
        verified="2026-09-24", source="arXiv abstract (v3, 25 Feb 2025) and journal reference: the Grobe-Eberly doublet as electron-ion entanglement; odd envelopes make channel-resolved photoelectron distributions identifiable in coincidence with the field-free ion",
        used_by=("atto_interferometry.dressed_ion_entanglement", "benchmarks.records_survey:stenquist2025")),
    "s41377-025-02055-x": dict(
        title='Attosecond quantum uncertainty dynamics and ultrafast squeezed light for quantum communication',
        authors='M. Sennary, J. Rivera-Dean, M. ElKabbash, V. Pervak, M. Lewenstein, M. Th. Hassan',
        year=2025, status="published", journal="Light Sci. Appl. 14, 350", doi="10.1038/s41377-025-02055-x",
        verified="2026-09-24", source="journal abstract (published 3 Oct 2025): synthesized squeezed pulses spanning 0.33-0.73 PHz by degenerate four-wave mixing, amplitude squeezing, real-time amplitude-uncertainty dynamics, switching between amplitude and phase squeezing, and an attosecond encryption protocol",
        used_by=("applications.ultrafast_uncertainty", "benchmarks.records_survey:sennary2025")),
    "2504.13287": dict(
        title='Theory of quantum optics and optical coherence in high harmonic generation',
        authors='P. Stammer, J. Rivera-Dean, M. Lewenstein',
        year=2025, status="preprint", journal=None, doi="10.48550/arXiv.2504.13287",
        verified="2026-09-21", source="arxiv.org/abs/2504.13287 metadata and full text (submitted 17 Apr 2025)",
        used_by=("qhhg.optical_coherence", "benchmarks.records_survey:stammer2025")),
    "2512.06602": dict(
        title='High-harmonic generation driven by temporal-mode quantum states of light',
        authors='J. M. Gonzalez-Monge, F. Reibnitz Willemann, J. Feist',
        year=2025, status="preprint", journal=None, doi="10.48550/arXiv.2512.06602",
        verified="2026-09-21", source="arxiv.org/html/2512.06602 (v2, 22 Jun 2026; v1 of 7 Dec 2025 listed two authors)",
        used_by=("qhhg.temporal_mode_drive", "benchmarks.records_survey:gonzalezmonge2025")),
    "2602.04370": dict(
        title='Limitations of an approximative phase-space description in strong-field quantum optics',
        authors='R. V. Gothelf, L. B. Madsen, C. S. Lange',
        year=2026, status="published", journal="Phys. Rev. A 113, 063107", doi="10.1103/cxff-kky6",
        verified="2026-09-23", source="arXiv:2602.04370 (v1, 4 February 2026) abstract and introduction, and the journal record: the approximative positive-P representation makes the driver an incoherent mixture of coherent states, so neither sub-Poissonian statistics nor squeezing below vacuum can appear for the driver or, when dipole correlations are neglected, for the emitted field; the one-band benchmark gives an error in the quadrature variance growing with pulse duration and emitter density",
        used_by=("qhhg.app_validity", "benchmarks.records_survey:gothelf2026app", "benchmarks.watchlist:phase_space_approximation_limits")),
    "2508.17594": dict(
        title='Tomographic reconstruction of free-electron quantum states',
        authors='H. Jeng, C. Ropers',
        year=2025, status="preprint", journal=None, doi="10.48550/arXiv.2508.17594",
        verified="2026-09-20", source="arxiv.org/abs/2508.17594 metadata and full text (submitted 25 Aug 2025); durations 224 as by maximum likelihood, 245(39) as Bayesian, 203 as by network, against the original 655 as estimate",
        used_by=("dynamics.electron_tomography", "benchmarks.records_survey:jeng2025")),
    "2606.25397": dict(
        title='Quantum tomography of free electrons',
        authors='Y. Fang, J. Kuttruff, Z. Zhao, L. Moehrle, P. Hommelhoff, P. Baum',
        year=2026, status="preprint", journal=None, doi="10.48550/arXiv.2606.25397",
        verified="2026-09-23", source="arxiv.org/abs/2606.25397 abstract and announcement (submitted 24 Jun 2026, 31 pages): two monochromatic but spectrally shifted laser waves make interfering quantum paths that reveal the density matrix of arbitrary free-electron states in continuous variables, applied to Coulomb modification by a surrounding electron gas; the closed-form inversion is supplied by the library",
        used_by=("dynamics.cv_electron_tomography", "dynamics.electron_tomography", "benchmarks.records_survey:fang2026cvtomography")),
    "2603.15058": dict(
        title='Well-posedness and instability of free electron quantum tomography',
        authors='F. Oberender',
        year=2026, status="preprint", journal=None, doi="10.48550/arXiv.2603.15058",
        verified="2026-09-23", source="arxiv.org/abs/2603.15058 abstract and opening (submitted 16 Mar 2026, math.NA): reconstructing a positive semi-definite trace-one operator from its diagonal in different bases is well posed thanks to the constraint, yet admits no global stability estimate, and any estimator converges arbitrarily slowly",
        used_by=("dynamics.cv_electron_tomography", "benchmarks.records_survey:oberender2026")),
    "2512.23156": dict(
        title='Emergence of nonclassical radiation in strongly laser-driven quantum systems',
        authors='I. Gonoskov, C. Hunecke, S. Grafe',
        year=2025, status="preprint", journal=None, doi="10.48550/arXiv.2512.23156",
        verified="2026-09-20", source="arxiv.org/abs/2512.23156 metadata (submitted 29 Dec 2025); substantial text overlap with arXiv:2508.17453 per the arXiv admin note",
        used_by=("qhhg.parametric_factorization", "benchmarks.records_survey:gonoskov2025")),
    "2604.05783": dict(
        title='Quantum-boosted nonlinear tunneling driven by a bright squeezed vacuum',
        authors='Z. Jiang, S. Pan, J. Chen, M. Zhu, C. Zhao, Y. Wang, R. Zhang, J. Lu, L. Han, S. Xiong, D. Wu, W. Li, S. Jiang, H. Ni, J. Wu',
        year=2026, status="published", journal="Nature 654, 356", doi="10.1038/s41586-026-10485-9",
        verified="2026-11-06", source="arxiv.org/pdf/2604.05783 first page (the authors; the preprint of the same work); the journal "
               "reference and DOI from the survey entry, as the LPHYS'26 abstract of the work cites it (Nature 654, 356 (2026))",
        used_by=("strong_field.bsv_ionization", "benchmarks.datasets:jiang2026", "benchmarks.watchlist:bsv_strong_field_ionization")),
    "2604.06703": dict(
        title='Strong-field ionization of atoms with bright squeezed vacuum light',
        authors='H. Liu, X. Long, P. Li, Z. Lyu, Y. Liu',
        year=2026, status="preprint", journal=None, doi="10.48550/arXiv.2604.06703",
        verified="2026-09-20", source="arxiv.org/abs/2604.06703 metadata (xenon, BSV up to 10 microjoule, spider-like holographic structures)",
        used_by=("strong_field.bsv_ionization", "benchmarks.records_survey:liu2026_ionization", "benchmarks.watchlist:bsv_strong_field_ionization")),
    "2604.12646": dict(
        title='Interferometrically Enhanced Asymmetry in Strong-field Ionization with Bright Squeezed Vacuum',
        authors='G. Singh, T. Rook, J. Rivera-Dean, C. Figueira de Morisson Faria',
        year=2026, status="preprint", journal=None, doi="10.48550/arXiv.2604.12646",
        verified="2026-09-20", source="arxiv.org/abs/2604.12646 metadata (submitted 14 Apr 2026; bichromatic coherent driver plus weak BSV)",
        used_by=("strong_field.bsv_ionization", "benchmarks.records_survey:singh2026", "benchmarks.watchlist:bsv_interferometric_asymmetry")),
    "2605.31160": dict(
        title='Erasing photons from bright squeezed vacuum light via above-threshold ionization',
        authors='J. Rivera-Dean, T. Rook, G. Singh, P. Stammer, M. Khokhlova, E. Pisanty, C. Figueira de Morisson Faria',
        year=2026, status="preprint", journal=None, doi="10.48550/arXiv.2605.31160",
        verified="2026-09-20", source="arxiv.org/abs/2605.31160 metadata (submitted 29 May 2026; photoelectron detection as a heralding mechanism for large cat states)",
        used_by=("strong_field.bsv_ionization", "benchmarks.records_survey:riveradean2026_erasure", "benchmarks.watchlist:ati_photon_erasure")),
    "2606.07324": dict(
        title='Anomalous Autler-Townes Splitting in Resonant Multiphoton Ionization Driven by Bright Squeezed Vacuum',
        authors='X. Zhang, L. Li, Y. Deng, X. Lv, Y. Li, M. F. Ciappina, P. Lu, Y. Zhou',
        year=2026, status="preprint", journal=None, doi="10.48550/arXiv.2606.07324",
        verified="2026-09-20", source="arxiv.org/abs/2606.07324 metadata (submitted 5 Jun 2026; splitting grows with the ATI order)",
        used_by=("strong_field.bsv_ionization", "benchmarks.records_survey:zhang2026", "benchmarks.watchlist:bsv_autler_townes")),
    "2412.04705": dict(
        title='QuTiP 5: The Quantum Toolbox in Python',
        authors='N. Lambert, E. Giguère, P. Menczel, B. Li, P. Hopf, G. Suárez, M. Gali, J. Lishman, R. Gadhvi, R. Agarwal, A. Galicia, N. Shammah, P. Nation, J. R. Johansson, S. Ahmed, S. Cross, A. Pitchford, F. Nori',
        year=2026, status="published", journal="Physics Reports 1153, 1-62 (2026)", doi="10.1016/j.physrep.2025.10.001",
        verified="2026-09-24", source="arXiv metadata of the QuTiP 5 paper as cited by the manuscript: the package against which the library's Fock-space states, Wigner functions and a cat state under loss (Lindblad master equation) are compared",
        used_by=("benchmarks.external", "benchmarks.records_survey:qutip5")),
    "1108.5329": dict(
        title='Reliable Quantum State Tomography',
        authors='M. Christandl, R. Renner',
        year=2012, status="published", journal="Phys. Rev. Lett. 109, 120403", doi="10.1103/PhysRevLett.109.120403",
        verified="2026-09-23", source="arxiv.org/abs/1108.5329 metadata and the journal reference: a likelihood region enlarged by delta in purified distance is a confidence region at level 1 - eps with eps = (n+1)^(d^2-1) exp(-n delta^2/2), which the library implements and whose coverage it measures",
        used_by=("expdata.cr_confidence", "expdata.confidence_regions", "benchmarks.records_survey:christandl2012", "benchmarks.watchlist:christandl_renner_confidence_regions")),
    "1202.5270": dict(
        title='Robust error bars for quantum tomography',
        authors='R. Blume-Kohout',
        year=2012, status="preprint", journal=None, doi="10.48550/arXiv.1202.5270",
        verified="2026-09-20", source="ar5iv.labs.arxiv.org/html/1202.5270 full text; no journal version found as of the check date. Often mis-cited as Christandl and Renner, whose (different) construction is arXiv:1108.5329 / Phys. Rev. Lett. 109, 120403",
        used_by=("expdata.confidence_regions", "benchmarks.records_survey:blumekohout2012", "benchmarks.watchlist:christandl_renner_confidence_regions")),
    "2309.16466": dict(
        title='Entangling extreme ultraviolet photons through strong field pair generation',
        authors='J. Sloan, A. Gorlach, M. Even Tzur, N. Rivera, O. Cohen, I. Kaminer, M. Soljacic',
        year=2023, status="preprint", journal=None, doi="10.48550/arXiv.2309.16466",
        verified="2026-09-20", source="arxiv.org/abs/2309.16466 metadata; no journal version found as of the check date. Nature Photonics 19, 751 (2025) is Uddin et al., 'Noise-immune quantum correlations of intense light' (10.1038/s41566-025-01677-2), a different paper by an overlapping group",
        used_by=("qhhg.strong_field_pairs", "benchmarks.records_survey:sloan2023", "benchmarks.records_survey:sloan2025", "theory.sfpg", "benchmarks.watchlist:sfpg_phase_matched_yield")),
    "2609.20559": dict(
        title='High-order correlations and ultrafast Wigner negativities in bright-squeezed-vacuum-driven high-harmonic generation',
        authors='S. de-la-Pena, H. Appel, M. F. Ciappina, O. Neufeld, A. Rubio',
        year=2026, status="preprint", journal=None, doi="10.48550/arXiv.2609.20559",
        verified="2026-09-20", source="arxiv.org/abs/2609.20559 metadata (submitted 17 Sep 2026)",
        used_by=("qhhg.bsv_driven_tls", "benchmarks.records_survey:delapena2026", "benchmarks.watchlist:bsv_hhg_multimode_continuum")),
    "2602.10882": dict(
        title='Sub-Poissonian Statistics and Quantum Non-Gaussianity from High-Harmonic Generation',
        authors='D. Theidel, M. Nahra, I. Karuseichyk, H. Griguer, M. Weis, V. Cotte, H. Merdji',
        year=2026, status="preprint", journal=None, doi=None,
        verified="2026-09-10", source="arxiv.org/abs/2602.10882 metadata; journal version from the arXiv journal reference or an exact-title Crossref record",
        used_by=['hhg_click_statistics', 'benchmarks: theidel2026']),
    "2602.16454": dict(
        title='Edge states and quantum optical high-harmonic generation from topological insulators',
        authors='C.S. Lange, L.B. Madsen',
        year=2026, status="preprint", journal=None, doi=None,
        verified="2026-09-10", source="arxiv.org/abs/2602.16454 metadata; journal version from the arXiv journal reference or an exact-title Crossref record",
        used_by=['media.finite_chain', 'qed.current_correlation', 'benchmarks record lange2026ssh']),
    "2603.24377": dict(
        title='Fluctuation-induced symmetry breaking in high harmonic generation for bicircular quantum light',
        authors='P. Stammer, C. Granados, J. Rivera-Dean',
        year=2026, status="preprint", journal=None, doi=None,
        verified="2026-09-10", source="arxiv.org/abs/2603.24377 metadata; journal version from the arXiv journal reference or an exact-title Crossref record",
        used_by=['chiral_qhhg.bicircular_quantum_lines']),
    "2604.13485": dict(
        title='Attosecond Access to the Quantum Noise of Light',
        authors='E.R. Zhou, Y.J. Mao, P.L. He, F. He',
        year=2026, status="preprint", journal=None, doi=None,
        verified="2026-09-10", source="arxiv.org/abs/2604.13485 metadata; journal version from the arXiv journal reference or an exact-title Crossref record",
        used_by=['atto_interferometry.streaking_quantum_noise', 'benchmarks: stammer2026_streaking']),
    "2604.20388": dict(
        title='Quantum Optical Signatures of Band Topology in Solid-State High Harmonics',
        authors='D. Ilin, A.S. Solntsev, I. Iorsh',
        year=2026, status="preprint", journal=None, doi=None,
        verified="2026-09-10", source="arxiv.org/abs/2604.20388 metadata; journal version from the arXiv journal reference or an exact-title Crossref record",
        used_by=['hhg_click_statistics.topology', 'benchmarks record topology_statistics2026']),
    "2604.20672": dict(
        title='Attosecond Nonlinear Quantum Electrodynamics in Laser-Driven Plasmas via Two-Photon Synchrotron Emission',
        authors='V. Dewan, A.M. Zheltikov, J.M. Mikhailova',
        year=2026, status="published", journal='Phys. Rev. Research (2026)', doi='10.1103/ycbs-ksxh',
        verified="2026-09-10", source="arxiv.org/abs/2604.20672 metadata; journal version from the arXiv journal reference or an exact-title Crossref record",
        used_by=("media.plasma",)),
    "2605.21925": dict(
        title='Nonclassical Cutoff Fluctuations in Squeezed-Light-Driven High-Harmonic Generation',
        authors='T. Khurelbaatar, R.T. Sang, I. Litvinyuk',
        year=2026, status="preprint", journal=None, doi=None,
        verified="2026-09-10", source="arxiv.org/abs/2605.21925 metadata; journal version from the arXiv journal reference or an exact-title Crossref record",
        used_by=['nongaussian.gaussian_breakdown']),
    "2605.28236": dict(
        title='Symmetry breaking by quantum light in solid-state high-harmonic generation',
        authors='P. Stammer, J. Rivera-Dean, D. Kim, A. Chacón, W. Gao, C. Granados',
        year=2026, status="preprint", journal=None, doi=None,
        verified="2026-09-10", source="arxiv.org/abs/2605.28236 metadata; journal version from the arXiv journal reference or an exact-title Crossref record",
        used_by=['chiral_qhhg.circular_quantum_lines', 'benchmarks record stammer2026_symmetry', 'applications.forbidden_harmonics (cited as the companion of Prabhu and Dixit, PRB 2026)']),
    "2606.13447": dict(
        title='Quantum optical photoelectron interferometry',
        authors="J. Dubois, V. Cotte, R. Taïeb, C. Lévêque, J. Caillat, P. Dave, P. Salières, D. Bresteau, C. Bourassin-Bouchet, A. L'Huillier, D. Busto",
        year=2026, status="preprint", journal=None, doi=None,
        verified="2026-09-10", source="arxiv.org/abs/2606.13447 metadata; journal version from the arXiv journal reference or an exact-title Crossref record",
        used_by=['atto_interferometry.quantum_rabbitt_sidebands']),
    "2606.17620": dict(
        title='Photon anti-bunching in high harmonic generation',
        authors='P. Stammer, J. Rivera-Dean, M. Lewenstein',
        year=2026, status="preprint", journal=None, doi=None,
        verified="2026-09-10", source="arxiv.org/abs/2606.17620 metadata; journal version from the arXiv journal reference or an exact-title Crossref record",
        used_by=['hhg_click_statistics.antibunching', 'benchmarks record stammer2026_antibunching']),
    "2606.22714": dict(
        title='Emergence of Gaussian entanglement and non-Gaussianity in high-harmonic generation driven by bright squeezed light',
        authors='J. Rivera-Dean, M. Even-Tzur, M.F. Ciappina, C. Granados, O. Cohen, P. Stammer',
        year=2026, status="preprint", journal=None, doi=None,
        verified="2026-09-10", source="arxiv.org/abs/2606.22714 metadata; journal version from the arXiv journal reference or an exact-title Crossref record",
        used_by=['nongaussian.gaussian_breakdown (response-linearity criterion)']),
    "1709.07639": dict(
        title='Time-frequency representations of autoionization dynamics in helium',
        authors="D. Busto, L. Barreau, M. Isinger, M. Turconi, C. Alexandridi, A. Harth, S. Zhong, R. J. Squibb, D. Kroon, "
                "S. Plogmaker, M. Miranda, Á. Jiménez-Galán, L. Argenti, C. L. Arnold, R. Feifel, F. Martín, M. Gisselbrecht, "
                "A. L'Huillier, P. Salières",
        year=2017, status="published", journal='J. Phys. B: At. Mol. Opt. Phys. (volume and page not read)',
        doi='10.1088/1361-6455/aaa057',
        verified="2026-10-12", source="arxiv.org/abs/1709.07639 metadata (v2, 2017-12-15; the DOI as listed there) and its Table 1 "
                                      "(the parameters of Domke et al., PRA 53, 1424 (1996)); the Crossref record of the DOI could not "
                                      "be read (rate limit)",
        used_by=("atto_interferometry.fano", "benchmarks.records_engines:engines_fano")),
    "0706.2148": dict(
        title='High-harmonic generation in diatomic molecules: a quantum-orbit analysis of the interference patterns',
        authors='C. Figueira de Morisson Faria',
        year=2007, status="preprint", journal=None, doi=None,
        verified="2026-10-13", source="arxiv.org/abs/0706.2148 (submitted 2007-06-14, v2 2007-07-13, physics.atom-ph): title and "
                                      "author; the page lists no journal reference and no DOI. The later preprint 0909.1023 cites "
                                      "'C. Figueira de Morisson Faria, Phys. Rev. A 76, 043407 (2007)' without a title, which does "
                                      "not confirm a journal version",
        used_by=("semiclassical.qrs_molecular",)),
    "2108.05850": dict(
        title='B-Spline basis Hartree-Fock method for arbitrary central potentials: atoms, clusters and electron gas',
        authors="D. T. Waide, D. G. Green, G. F. Gribakin",
        year=2021, status="preprint", journal=None, doi=None,
        verified="2026-10-13", source="arxiv.org/abs/2108.05850 metadata (v1, submitted 2021-08-12, the only version listed): "
                                      "title and authors; the page lists no journal reference and no DOI. Its Table 1 lists the "
                                      "Hartree-Fock-limit energies of S. L. Saito, At. Data Nucl. Data Tables 95, 836 (2009), "
                                      "the reference values of manybody.hartree_fock.HF_REFERENCE",
        used_by=("manybody.hartree_fock", "benchmarks.records_engines_atoms:engines_manybody")),
    "2512.01712": dict(
        title='Effects of Zero-Point Motion in the High Harmonic Generation Spectrum of Solids',
        authors="A. Cárdenas, D. N. Purschke, G. G. Brown, P. San-Jose, R. E. F. Silva, Á. Jiménez-Galán",
        year=2025, status="preprint", journal=None, doi=None,
        verified="2026-10-13", source="arxiv.org/abs/2512.01712 metadata (v1, submitted 2025-12-01; no comments, no journal "
                                      "reference) and its HTML version (the site-distance dephasing gamma(|r - r'|)(rho - rho0) "
                                      "of the site-basis density matrix; the frozen optical-phonon jitter, the currents "
                                      "averaged over 20 realizations before the spectrum is formed)",
        used_by=("solids.dephasing", "benchmarks.records_engines_media:engines_dephasing")),
    "1905.06156": dict(
        title="RMT: R-matrix with time-dependence. Solving the semi-relativistic, time-dependent Schrödinger equation for "
              "general, multielectron atoms and molecules in intense, ultrashort, arbitrarily polarized laser pulses",
        authors="A. C. Brown, G. S. J. Armstrong, J. Benda, D. D. A. Clarke, J. Wragg, K. R. Hamilton, Z. Mašín, "
                "J. D. Gorfinkiel, H. W. van der Hart",
        year=2020, status="published", journal="Comput. Phys. Commun. 250, 107062 (2020)", doi="10.1016/j.cpc.2019.107062",
        verified="2026-10-13", source="arxiv.org/abs/1905.06156 (v2, 2019-08-15; the DOI as listed there) and the Crossref "
                                      "record of the DOI (volume, article number, authors); Sections 5 and 6.1 of the PDF",
        used_by=("benchmarks.independent.external_outputs", "benchmarks.independent_codes:rmt")),
    "2101.08171": dict(
        title="tRecX — An environment for solving time-dependent Schrödinger-like problems",
        authors="A. Scrinzi",
        year=2022, status="published", journal="Comput. Phys. Commun. 270, 108146 (2022)", doi="10.1016/j.cpc.2021.108146",
        verified="2026-10-13", source="arxiv.org/abs/2101.08171 (v2, 2021-11-05; the DOI as listed there) and the Crossref "
                                      "record of the DOI (volume 270, article 108146, 2022)",
        used_by=("benchmarks.independent.external_outputs", "benchmarks.independent_codes:trecx")),
    "2403.11918": dict(
        title="The hybrid anti-symmetrized coupled channels method (haCC) for the tRecX code",
        authors="H. Chundayil, V. P. Majety, A. Scrinzi",
        year=2024, status="published", journal="Comput. Phys. Commun. 303, 109279 (2024)", doi="10.1016/j.cpc.2024.109279",
        verified="2026-10-13", source="arxiv.org/abs/2403.11918 (v2, 2024-05-01) and the Crossref record found by its exact "
                                      "title (volume 303, article 109279); the run directory and input units in its text",
        used_by=("benchmarks.independent.external_outputs",)),
    "2411.02133": dict(
        title="eTraj.jl: Trajectory-based simulation for strong-field ionization",
        authors="M. Zhu, H. Ni, J. Wu",
        year=2025, status="published", journal="Comput. Phys. Commun. 311, 109549 (2025)", doi="10.1016/j.cpc.2025.109549",
        verified="2026-10-13", source="arxiv.org/abs/2411.02133 (v2, 2025-02-27; the DOI as listed there) and the Crossref "
                                      "record of the DOI (volume 311, article 109549, June 2025)",
        used_by=("benchmarks.independent.external_outputs", "benchmarks.independent_codes:etraj")),
    "2609.37838": dict(
        title='Attosecond correlation interferometry',
        authors='A. Shonfeld, K. Deutsch, N. Yaffe, M. Birk, M. Even Tzur, B. Dayan, O. Cohen, N. Dudovich, C. Mor',
        year=2026, status="preprint", journal=None, doi=None,
        verified="2026-10-12", source="arxiv.org/abs/2609.37838 metadata (v1, submitted 2026-09-29); no journal reference",
        used_by=("atto_interferometry.correlation_interferometry", "semiclassical.perturbed_hhg",
                 "benchmarks.records_quantum_xuv:shonfeld2026")),
    "2607.06395": dict(
        title='Attosecond metrology of bright quantum light',
        authors='P. Stammer, J. Rivera-Dean, E. Pisanty, M. Lewenstein',
        year=2026, status="preprint", journal=None, doi=None,
        verified="2026-09-10", source="arxiv.org/abs/2607.06395 metadata; journal version from the arXiv journal reference or an exact-title Crossref record",
        used_by=['quantum_streaking', 'benchmarks: stammer2026_streaking']),
    # the molecular and uncertainty engines
    "2402.04069": dict(
        title='Hermitian stochastic methodology for X-ray superfluorescence',
        authors='S. Chuchurka, V. Sukharnikov, N. Rohringer',
        year=2024, status="preprint", journal=None, doi=None,
        verified="2026-10-23", source="arxiv.org/abs/2402.04069 metadata (v5, 2024-06-13); no journal reference shown",
        used_by=("propagation.maxwell_bloch",)),
    "2110.00357": dict(
        title='Decoherence and revival in attosecond charge migration driven by non-adiabatic dynamics',
        authors='D. T. Matselyukh, V. Despré, N. V. Golubev, A. I. Kuleff, H. J. Wörner',
        year=2021, status="published", journal="Nat. Phys. 18, 1206 (2022)", doi="10.1038/s41567-022-01690-0",
        verified="2026-10-23", source="ar5iv.labs.arxiv.org/html/2110.00357 (neutral SiH4, the 5.2-fs 780-nm pump, the B-C beat of "
                                      "1.31-1.39 fs, decoherence within 15 fs, revival at 40-55 fs); the journal version from the "
                                      "publication record of the University of Arizona (volume 18, pages 1206-1213)",
        used_by=("manybody.nuclear_motion", "benchmarks.records_engines_molecules_uq:nuclear_motion_sih4")),
    "2309.13945": dict(
        title='Measuring the quantum state of photoelectrons',
        authors="H. Laurell, S. Luo, R. Weissenbilder, M. Ammitzböll, S. Ahmed, H. Söderberg, C. L. M. Petersson, V. Poulain, "
                "C. Guo, C. Dittel, D. Finkelstein-Shapiro, R. J. Squibb, R. Feifel, M. Gisselbrecht, C. L. Arnold, A. Buchleitner, "
                "E. Lindroth, A. F. Kockum, A. L'Huillier, D. Busto",
        year=2023, status="published", journal="Nat. Photon. 19, 352 (2025)", doi="10.1038/s41566-024-01607-8",
        verified="2026-10-23", source="arxiv.org/abs/2309.13945 (v1, 2023-09-25; the DOI as listed there) and the article page of "
                                      "the DOI (volume 19, issue 4, pages 352-357)",
        used_by=("benchmarks.records_engines_molecules_uq:argon_kraken",)),
}

_ARXIV_RE = re.compile(r"arXiv[: ]?(\d{4}\.\d{4,5})")


def status_of(arxiv_id: str) -> str:
    return PREPRINTS.get(arxiv_id, {}).get("status", "unregistered")


def stamp(*arxiv_ids: str) -> dict:
    """Provenance fields for a return dictionary whose criterion rests on the
    given identifiers: ``provisional`` is True unless every identifier is
    published."""
    entries = [(i, PREPRINTS.get(i)) for i in arxiv_ids]
    unreg = [i for i, e in entries if e is None]
    statuses = {i: (e["status"] if e else "unregistered") for i, e in entries}
    provisional = any(s != "published" for s in statuses.values())
    refs = "; ".join(
        (f"{i}: {e['journal']}" if e and e["status"] == "published" else f"arXiv:{i} ({statuses[i]})")
        for i, e in entries)
    return {"provenance": refs, "provisional": bool(provisional),
            "provenance_status": statuses,
            "provenance_note": ("criterion derived from unrefereed preprint(s); treat as a design "
                                "estimate until peer-reviewed" if provisional else
                                "criterion derived from peer-reviewed work"),
            "unregistered_ids": unreg}


def arxiv_ids_in_source() -> set:
    root = os.path.dirname(os.path.abspath(__file__))
    ids = set()
    for f in glob.glob(os.path.join(root, "**", "*.py"), recursive=True):
        if f.endswith("provenance.py"):
            continue
        ids |= set(_ARXIV_RE.findall(_Path(f).read_text(encoding="utf-8")))
    return ids


def provenance_report(fmt: str = "rows"):
    rows = [{"arxiv": k, "status": v["status"], "journal": v["journal"], "year": v["year"],
             "authors": v["authors"], "title": v["title"], "verified": v["verified"],
             "used_by": v["used_by"]} for k, v in sorted(PREPRINTS.items())]
    if fmt == "rows":
        return rows
    if fmt == "text":
        return "\n".join(f"{r['arxiv']}  {r['status']:9s} {r['journal'] or '-':32s} {r['title'][:60]}" for r in rows)
    if fmt == "latex":
        def esc(x):
            return str(x).replace("&", "\\&").replace("_", "\\_")

        def breakable(x, words=False):
            """Journal names, module paths and identifiers that are not arXiv numbers break after . : and _ (and a
            record key after its year: ``delapena2026`` + ``entanglement``)."""
            x = re.sub(r"([.:]|\\_)", r"\1\\allowbreak{}", esc(x))
            return re.sub(r"(?<=[a-z]\d{4})(?=[a-z])", r"\\allowbreak{}", x) if words else x

        def ident(k):                                       # a DOI-like or old-style identifier breaks too
            return re.sub(r"/", r"/\\allowbreak{}", breakable(k)) if re.search(r"[A-Za-z]", k) else k
        return "\n".join(f"{ident(r['arxiv'])} & {r['status']} & {breakable(r['journal'] or '---')} & "
                         f"{esc(r['authors'])} & {esc(r['title'])} & {breakable(', '.join(r['used_by']), words=True)} \\\\"
                         for r in rows)
    raise ValueError("fmt must be rows, text or latex")
