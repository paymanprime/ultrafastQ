# SPDX-License-Identifier: MIT
"""Reference map: the literature each core convention, channel bound, witness and estimator rests on.

``ANCHOR_REFERENCES`` maps a public function or concept to the references
that define it; :func:`anchor_map` renders it as Markdown (``docs/anchor_map.md``)
so the mapping is checkable rather than aspirational.  Entries are
verified journal references; preprints enter through
:mod:`ultrafastq.provenance` and stamp their consumers ``provisional``.
"""

from __future__ import annotations

from typing import Dict, Tuple

ANCHOR_REFERENCES: Dict[str, Tuple[str, ...]] = {
    # --- the anchors of the survey records: the function that implements a result names its source ---
    "bsv_source.g2_and_modenumber / magnus_correction / time_ordering_report": (
        "A. Christ, K. Laiho, A. Eckstein, K. N. Cassemiro and C. Silberhorn, New J. Phys. 13, 033027 (2011)",
        "N. Quesada and J. E. Sipe, Phys. Rev. Lett. 114, 093903 (2015)",
        "N. Quesada and J. E. Sipe, Phys. Rev. A 90, 063840 (2014)"),
    "bsv_source.schmidt_spectrum / angular Schmidt structure": (
        "P. R. Sharapova, A. M. Pérez, O. V. Tikhonova and M. V. Chekhova, Phys. Rev. A 91, 043816 (2015)",
        "L. Beltran, G. Frascella, A. M. Pérez, R. Fickler, P. R. Sharapova, M. Manceau, O. V. Tikhonova, R. W. Boyd, G. Leuchs and M. V. Chekhova, J. Opt. 19, 044005 (2017)"),
    "atom_optics.FourWaveMixingSource (Rb-vapour twin beams)": (
        "C. F. McCormick, V. Boyer, E. Arimondo and P. D. Lett, Opt. Lett. 32, 178 (2007)",
        "V. Boyer, A. M. Marino, R. C. Pooser and P. D. Lett, Science 321, 544 (2008)"),
    "atom_optics.MatterWaveTwinBeams / number_difference_variance": (
        "J.-C. Jaskula, M. Bonneau, G. B. Partridge, V. Krachmalnicoff, P. Deuar, K. V. Kheruntsyan, A. Aspect, D. Boiron and C. I. Westbrook, Phys. Rev. Lett. 105, 190402 (2010)",
        "A. Perrin, H. Chang, V. Krachmalnicoff, M. Schellekens, D. Boiron, A. Aspect and C. I. Westbrook, Phys. Rev. Lett. 99, 150405 (2007)",
        "R. Bücker, J. Grond, S. Manz, T. Berrada, T. Betz, C. Koller, U. Hohenester, T. Schumm, A. Perrin and J. Schmiedmayer, Nat. Phys. 7, 608 (2011)"),
    "atom_optics.noise_reduction_factor / expdata.nrf_efficiency (sub-shot-noise twin beams)": (
        "M. Bondani, A. Allevi, G. Zambra, M. G. A. Paris and A. Andreoni, Phys. Rev. A 76, 013833 (2007)",
        "G. Brida, M. Genovese and I. Ruo Berchera, Nat. Photon. 4, 227 (2010)",
        "A. Kumar, H. Nunley and A. M. Marino, Phys. Rev. A 95, 053849 (2017)"),
    "modes.mode_filter / measure.squeezing_measurement (local-oscillator mode mismatch)": (
        "T. S. Iskhakov, V. C. Usenko, R. Filip, M. V. Chekhova and G. Leuchs, Phys. Rev. A 93, 043849 (2016)",),
    "open_systems.channel_from_green_function (macroscopic QED)": (
        "B. Huttner and S. M. Barnett, Phys. Rev. A 46, 4306 (1992)", "T. Gruner and D.-G. Welsch, Phys. Rev. A 53, 1818 (1996)",
        "H. T. Dung, L. Knöll and D.-G. Welsch, Phys. Rev. A 57, 3931 (1998)", "S. Scheel and S. Y. Buhmann, Acta Phys. Slovaca 58, 675 (2008)"),
    "ensembles.fluctuating_channel / channels.StochasticChannel (fluctuating loss)": (
        "A. A. Semenov and W. Vogel, Phys. Rev. A 80, 021802 (2009)",),
    "ensembles.focal_volume / Ensemble.bias_report (focal-volume averaging as a confounder)": (
        "A. S. Maxwell, L. B. Madsen and M. Lewenstein, Nat. Commun. 13, 4706 (2022)",),
    "expdata.reconstruct_povm / POVM.adjoint (detector tomography)": (
        "J. S. Lundeen, A. Feito, H. Coldenstrodt-Ronge, K. L. Pregnell, C. Silberhorn, T. C. Ralph, J. Eisert, M. B. Plenio and I. A. Walmsley, Nat. Phys. 5, 27 (2009)",),
    "expdata.absolute_calibration (Klyshko, Polyakov-Migdall, squeezing route)": (
        "D. N. Klyshko, Sov. J. Quantum Electron. 10, 1112 (1980)", "S. V. Polyakov and A. L. Migdall, Opt. Express 15, 1390 (2007)",
        "H. Vahlbruch, M. Mehmet, K. Danzmann and R. Schnabel, Phys. Rev. Lett. 117, 110801 (2016)"),
    "measure.TESResponse / SNSPDResponse / SPADResponse (detector physics)": (
        "A. E. Lita, A. J. Miller and S. W. Nam, Opt. Express 16, 3032 (2008)", "T. Gerrits et al., Phys. Rev. A 84, 060301 (2011)",
        "D. V. Reddy, R. R. Nerem, S. W. Nam, R. P. Mirin and V. B. Verma, Optica 7, 1649 (2020)"),
    "measure.EMCCDModel / correlation_bias (image-sensor detection)": (
        "H. Defienne, M. Reichert and J. W. Fleischer, Phys. Rev. Lett. 120, 203604 (2018)",
        "E. Lantz, J.-L. Blanchet, L. Furfaro and F. Devaux, Mon. Not. R. Astron. Soc. 386, 2262 (2008)",
        "B. Ndagano, H. Defienne, A. Lyons, I. Starshynov, F. Villa, S. Tisa and D. Faccio, npj Quantum Inf. 6, 94 (2020)"),
    "expdata.pvalues / permutation and size-calibrated references (statistical methodology)": (
        "R. B. Davies, Biometrika 74, 33 (1987)", "S. G. Self and K.-Y. Liang, J. Am. Stat. Assoc. 82, 605 (1987)",
        "J. R. Klein and A. Roodman, Annu. Rev. Nucl. Part. Sci. 55, 141 (2005)"),
    "expdata.anytime (test martingales, optional stopping)": (
        "J. Ville, Étude critique de la notion de collectif (Gauthier-Villars, 1939)",
        "A. Ramdas, P. Grünwald, V. Vovk and G. Shafer, Stat. Sci. 38, 576 (2023)"),
    "expdata.compressed_sensing_reconstruct / sample_complexity": (
        "D. Gross, Y.-K. Liu, S. T. Flammia, S. Becker and J. Eisert, Phys. Rev. Lett. 105, 150401 (2010)",
        "C. Ferrie, Phys. Rev. Lett. 113, 190404 (2014)"),
    "measure.KRAKEN / quantum RABBITT / quantum streaking (attosecond quantum optics)": (
        "C. Bourassin-Bouchet and M.-E. Couprie, Nat. Commun. 6, 6465 (2015)",
        "H. Laurell et al., Nat. Photon. 19, 352 (2025)"),
    "qhhg (quantized-field SFA, depleted driver)": (
        "A. Gonoskov, N. Tsatrafyllis, I. Kominis and P. Tzallas, Sci. Rep. 6, 32821 (2016)",
        "N. Tsatrafyllis, I. K. Kominis, I. A. Gonoskov and P. Tzallas, Nat. Commun. 8, 15170 (2017)",
        "N. Tsatrafyllis et al., Phys. Rev. Lett. 122, 193602 (2019)"),
    "capability (Q-representation and positive-P validity regimes)": (
        "H. Mao and F. He, Phys. Rev. A (quantum-optical HHG: Q-representation limits)",
        "J. Gothelf, L. B. Madsen and E. Lange (positive-P and squeezing in strong-field emission)"),
    "hybrid.PINEMSource / xray_qo (free-electron quantum optics)": (
        "F. J. García de Abajo, A. Asenjo-Garcia and M. Kociak, Nano Lett. 10, 1859 (2010)",
        "A. Feist, G. Huang, G. Arend, Y. Yang, J.-W. Henke, A. S. Raja, F. J. Kappert, R. N. Wang, H. Lourenço-Martins, Z. Qiu, J. Liu, O. Kfir, T. J. Kippenberg and C. Ropers, Science 377, 777 (2022)",
        "R. Dahan et al., Nat. Phys. 16, 1123 (2020)", "O. Kfir, Phys. Rev. Lett. 123, 103602 (2019)"),
    "open_systems.few_mode_generator / xray_qo.collective_lamb_shift (nuclear thin-film cavities)": (
        "D. Lentrodt and J. Evers, Phys. Rev. X 10, 011008 (2020)",
        "D. Lentrodt, K. P. Heeg, C. H. Keitel and J. Evers, Phys. Rev. Research 2, 023396 (2020)",
        "K. P. Heeg and J. Evers, Phys. Rev. A 88, 043828 (2013)",
        "R. Röhlsberger, K. Schlage, B. Sahoo, S. Couet and R. Rüffer, Science 328, 1248 (2010)"),
    "xray_qo.ChaoticSource / hbt_contrast (SASE statistics)": (
        "E. L. Saldin, E. A. Schneidmiller and M. V. Yurkov, Opt. Commun. 148, 383 (1998)",
        "O. Yu. Gorobtsov et al., Nat. Commun. 9, 4498 (2018)"),
    "symmetry.symmetry_from_field (dynamical-symmetry selection rules)": (
        "O. Neufeld, D. Podolsky and O. Cohen, Nat. Commun. 10, 405 (2019)",
        "A. Fleischer, O. Kfir, T. Diskin, P. Sidorenko and O. Cohen, Nat. Photon. 8, 543 (2014)",
        "O. Kfir et al., Nat. Photon. 9, 99 (2015)"),
    "structured_light (OAM in HHG, spiral bandwidth)": (
        "C. Hernández-García, A. Picón, J. San Román and L. Plaja, Phys. Rev. Lett. 111, 083602 (2013)",
        "G. Gariepy, J. Leach, K. T. Kim, T. J. Hammond, E. Frumker, R. W. Boyd and P. B. Corkum, Phys. Rev. Lett. 113, 153901 (2014)",
        "L. Rego, J. San Román, A. Picón, L. Plaja and C. Hernández-García, Phys. Rev. Lett. 117, 163202 (2016)",
        "J. P. Torres, A. Alexandrescu and L. Torner, Phys. Rev. A 68, 050301 (2003)",
        "A. M. Yao, New J. Phys. 13, 053048 (2011)", "A. Mair, A. Vaziri, G. Weihs and A. Zeilinger, Nature 412, 313 (2001)"),
    "structured_light.chirality (optical chirality, synthetic chiral light)": (
        "Y. Tang and A. E. Cohen, Phys. Rev. Lett. 104, 163901 (2010)", "O. Neufeld and O. Cohen, Phys. Rev. Lett. 120, 133206 (2018)",
        "D. Ayuso, O. Neufeld, A. F. Ordonez, P. Decleva, G. Lerner, O. Cohen, M. Ivanov and O. Smirnova, Nat. Photon. 13, 866 (2019)"),
    "applications (quantum Fisher information under loss)": (
        "S. L. Braunstein and C. M. Caves, Phys. Rev. Lett. 72, 3439 (1994)",
        "B. M. Escher, R. L. de Matos Filho and L. Davidovich, Nat. Phys. 7, 406 (2011)",
        "R. Demkowicz-Dobrzański, J. Kołodyński and M. Guţă, Nat. Commun. 3, 1063 (2012)"),
    "applications.key_rate_with_ceiling / communication (CV-QKD security anchors)": (
        "F. Grosshans and P. Grangier, Phys. Rev. Lett. 88, 057902 (2002)",
        "A. Leverrier, Phys. Rev. Lett. 114, 070501 (2015)", "A. Leverrier, Phys. Rev. Lett. 118, 200501 (2017)",
        "S. Pirandola, R. Laurenza, C. Ottaviani and L. Banchi, Nat. Commun. 8, 15043 (2017)"),
    "applications.etpa_detectability (entangled two-photon absorption bounds)": (
        "K. M. Parzuchowski, A. Mikhaylov, M. D. Mazurek, R. N. Wilson, D. J. Lum, T. Gerrits, C. H. Camp, M. J. Stevens and R. Jimenez, Phys. Rev. Applied 15, 044012 (2021)",
        "T. Landes, B. J. Smith and M. G. Raymer, Phys. Rev. A 110, 033708 (2024)",
        "S. Corona-Aquino et al. / B. P. Hickam, M. He, N. Harper, S. Szoke and S. K. Cushing, J. Phys. Chem. Lett. 13, 4934 (2022)"),
    "applications (demonstrated squeezed-light sensing advantage records)": (
        "C. A. Casacio, L. S. Madsen, A. Terrasson, M. Waleed, K. Barnscheidt, B. Hage, M. A. Taylor and W. P. Bowen, Nature 594, 201 (2021)",
        "M. A. Taylor, J. Janousek, V. Daria, J. Knittel, B. Hage, H.-A. Bachor and W. P. Bowen, Nat. Photon. 7, 229 (2013)",
        "R. C. Pooser, N. Savino, E. Batson, J. L. Beckey, J. Garcia and B. J. Lawrie, Phys. Rev. Lett. 124, 230504 (2020)",
        "M. Dowran, A. Kumar, B. J. Lawrie, R. C. Pooser and A. M. Marino, Optica 5, 628 (2018)"),
    "applications.ghost_imaging (quantum and classical-mimic imaging)": (
        "T. B. Pittman, Y. H. Shih, D. V. Strekalov and A. V. Sergienko, Phys. Rev. A 52, R3429 (1995)",
        "R. S. Bennink, S. J. Bentley and R. W. Boyd, Phys. Rev. Lett. 89, 113601 (2002)",
        "G. B. Lemos, V. Borish, G. D. Cole, S. Ramelow, R. Lapkiewicz and A. Zeilinger, Nature 512, 409 (2014)",
        "M. Tsang, R. Nair and X.-M. Lu, Phys. Rev. X 6, 031033 (2016)"),
    # detection and counting
    "measure.ClickDetector / hhg_click_statistics.click_histogram": (
        "R. J. Glauber, Phys. Rev. 130, 2529 (1963)", "L. Mandel, Proc. Phys. Soc. 72, 1037 (1958)",
        "P. L. Kelley and W. H. Kleiner, Phys. Rev. 136, A316 (1964)",
        "J. Sperling, W. Vogel and G. S. Agarwal, Phys. Rev. A 85, 023820 (2012)",
        "J. Sperling, W. Vogel and G. S. Agarwal, Phys. Rev. Lett. 109, 093601 (2012)"),
    "povm.from_click_detector (sub-binomial statistics)": (
        "J. Sperling, W. Vogel and G. S. Agarwal, Phys. Rev. Lett. 109, 093601 (2012)",),
    "povm.from_pnr (photon-number-resolving detection)": (
        "M. Avenhaus et al., Phys. Rev. Lett. 104, 063602 (2010)",),
    # homodyne tomography and estimation
    "analysis.mlqst_homodyne": (
        "D. T. Smithey et al., Phys. Rev. Lett. 70, 1244 (1993)", "A. I. Lvovsky and M. G. Raymer, Rev. Mod. Phys. 81, 299 (2009)",
        "Z. Hradil, Phys. Rev. A 55, R1561 (1997)", "J. Řeháček, Z. Hradil and M. Ježek, Phys. Rev. A 63, 040303 (2001)"),
    "measure.homodyne_distribution / povm.from_homodyne": (
        "K. Banaszek and K. Wódkiewicz, Phys. Rev. A 55, 3117 (1997)", "A. I. Lvovsky and M. G. Raymer, Rev. Mod. Phys. 81, 299 (2009)"),
    "expdata.coverage_check / cross_validated_rank": (
        "C. Schwemmer et al., Phys. Rev. Lett. 114, 080403 (2015)", "R. Blume-Kohout, New J. Phys. 12, 043034 (2010)",
        "M. Christandl and R. Renner, Phys. Rev. Lett. 109, 120403 (2012)"),
    # Gaussian channels and their bounds
    "channels.GaussianChannel (X, Y form; physicality)": (
        "A. S. Holevo and R. F. Werner, Phys. Rev. A 63, 032312 (2001)",
        "C. Weedbrook et al., Rev. Mod. Phys. 84, 621 (2012)"),
    "channels.GaussianChannel.classify / is_entanglement_breaking": (
        "A. S. Holevo, Probl. Inf. Transm. 44, 171 (2008)", "F. Caruso, V. Giovannetti and A. S. Holevo, New J. Phys. 8, 310 (2006)",
        "F. Caruso, J. Eisert, V. Giovannetti and A. S. Holevo, New J. Phys. 10, 083030 (2008)"),
    "channels.GaussianChannel.bounds (added-noise floor)": ("C. M. Caves, Phys. Rev. D 26, 1817 (1982)",),
    "channels.GaussianChannel.bounds (repeaterless ceiling)": (
        "S. Pirandola, R. Laurenza, C. Ottaviani and L. Banchi, Nat. Commun. 8, 15043 (2017)",),
    "propagation.absorption_channel (macroscopic QED limit)": (
        "B. Huttner and S. M. Barnett, Phys. Rev. A 46, 4306 (1992)", "T. Gruner and D.-G. Welsch, Phys. Rev. A 53, 1818 (1996)",
        "H. T. Dung, L. Knöll and D.-G. Welsch, Phys. Rev. A 57, 3931 (1998)",
        "S. Scheel and S. Y. Buhmann, Acta Phys. Slovaca 58, 675 (2008)"),
    # metrology bounds
    "applications (quantum Fisher information, Cramér–Rao)": (
        "S. L. Braunstein and C. M. Caves, Phys. Rev. Lett. 72, 3439 (1994)", "C. W. Helstrom, Quantum Detection and Estimation Theory (1976)"),
    "su11_interferometer (bounds under loss)": (
        "B. M. Escher, R. L. de Matos Filho and L. Davidovich, Nat. Phys. 7, 406 (2011)",
        "R. Demkowicz-Dobrzański, J. Kołodyński and M. Guţă, Nat. Commun. 3, 1063 (2012)"),
    "applications (dose-limited metrology, squeezing in interferometry)": (
        "M. A. Taylor and W. P. Bowen, Phys. Rep. 615, 1 (2016)", "C. M. Caves, Phys. Rev. D 23, 1693 (1981)"),
    # CV-QKD
    "applications.communication (CV-QKD protocols and security)": (
        "F. Grosshans and P. Grangier, Phys. Rev. Lett. 88, 057902 (2002)", "C. Weedbrook et al., Rev. Mod. Phys. 84, 621 (2012)",
        "A. Leverrier, Phys. Rev. Lett. 114, 070501 (2015)", "A. Leverrier, Phys. Rev. Lett. 118, 200501 (2017)"),
    # high-gain PDC
    "bsv_source (Schmidt modes, g2 and mode number, time ordering)": (
        "A. Christ, K. Laiho, A. Eckstein, K. N. Cassemiro and C. Silberhorn, New J. Phys. 13, 033027 (2011)",
        "A. Christ, B. Brecht, W. Mauerer and C. Silberhorn, New J. Phys. 15, 053038 (2013)",
        "N. Quesada and J. E. Sipe, Phys. Rev. A 90, 063840 (2014)", "N. Quesada and J. E. Sipe, Phys. Rev. Lett. 114, 093903 (2015)",
        "W. Wasilewski, A. I. Lvovsky, K. Banaszek and C. Radzewicz, Phys. Rev. A 73, 063819 (2006)",
        "D. B. Horoshko, L. La Volpe, F. Arzani, N. Treps, C. Fabre and M. I. Kolobov, Phys. Rev. A 100, 013837 (2019)"),
    # witnesses and criteria
    "nongaussian (quantum non-Gaussianity, Filip–Mišta boundary)": (
        "R. Filip and L. Mišta, Phys. Rev. Lett. 106, 200401 (2011)", "M. Ježek et al., Phys. Rev. Lett. 107, 213602 (2011)"),
    "hhg_click_statistics.duan_simon / gaussian_multimode.log_negativity": (
        "L.-M. Duan, G. Giedke, J. I. Cirac and P. Zoller, Phys. Rev. Lett. 84, 2722 (2000)", "R. Simon, Phys. Rev. Lett. 84, 2726 (2000)",
        "G. Vidal and R. F. Werner, Phys. Rev. A 65, 032314 (2002)"),
    "expdesign.cauchy_schwarz_witness / gaussian_multimode.cross_g2": (
        "E. Shchukin and W. Vogel, Phys. Rev. Lett. 95, 230502 (2005)", "W. Vogel, Phys. Rev. Lett. 100, 013605 (2008)"),
    "measure (Hong–Ou–Mandel)": ("C. K. Hong, Z. Y. Ou and L. Mandel, Phys. Rev. Lett. 59, 2044 (1987)",),
    "structured_light (Bell/CHSH)": (
        "J. F. Clauser, M. A. Horne, A. Shimony and R. A. Holt, Phys. Rev. Lett. 23, 880 (1969)",),
    # temporal modes and SU(1,1)
    "modes (temporal modes, quantum pulse gate)": (
        "B. Brecht, D. V. Reddy, C. Silberhorn and M. G. Raymer, Phys. Rev. X 5, 041017 (2015)",
        "A. Eckstein, B. Brecht and C. Silberhorn, Opt. Express 19, 13770 (2011)",
        "V. Ansari, J. M. Donohue, B. Brecht and C. Silberhorn, Optica 5, 534 (2018)"),
    "su11_interferometer (SU(1,1) interferometry)": (
        "B. Yurke, S. L. McCall and J. R. Klauder, Phys. Rev. A 33, 4033 (1986)",
        "M. V. Chekhova and Z. Y. Ou, Adv. Opt. Photon. 8, 104 (2016)"),
    # calibration
    "applications.klyshko_efficiency": (
        "D. N. Klyshko, Sov. J. Quantum Electron. 10, 1112 (1980)",
        "S. V. Polyakov and A. L. Migdall, Opt. Express 15, 1390 (2007)"),
    "measure.squeezing_measurement (absolute calibration by squeezing)": (
        "H. Vahlbruch, M. Mehmet, K. Danzmann and R. Schnabel, Phys. Rev. Lett. 117, 110801 (2016)",),
}


def anchor_map(fmt: str = "markdown") -> str:
    """Render the function -> reference map."""
    lines = ["# Anchor map: which reference each convention, bound, witness and estimator rests on", ""]
    lines.append("| Function / concept | References |")
    lines.append("|---|---|")
    for key, refs in ANCHOR_REFERENCES.items():
        lines.append(f"| `{key}` | " + "; ".join(refs) + " |")
    lines.append("")
    lines.append(f"{sum(len(v) for v in ANCHOR_REFERENCES.values())} references over {len(ANCHOR_REFERENCES)} entries.")
    return "\n".join(lines) if fmt == "markdown" else "\n".join(f"{k}: {'; '.join(v)}" for k, v in ANCHOR_REFERENCES.items())


__all__ = ["ANCHOR_REFERENCES", "anchor_map"]
