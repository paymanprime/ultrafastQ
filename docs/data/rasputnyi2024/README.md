# rasputnyi2024 — published Source Data

Rasputnyi et al., "High-harmonic generation by a bright squeezed vacuum", Nat. Phys. 20, 1960–1965 (2024).
DOI: 10.1038/s41567-024-02659-x — https://www.nature.com/articles/s41567-024-02659-x

Data availability (article): "Source data are provided with this paper. All other data that support the plots within
this paper and other findings of this study are available from the corresponding author upon reasonable request."
Licence: the article page states the article is licensed under Creative Commons Attribution 4.0 International (CC BY 4.0);
the Source Data / Supplementary Data files are distributed with the article (no separate licence stated on the files).

## Source files (in `source/`, unmodified; unzipped copies in `source/unz/`)
| ESM file | article label (from article page) | contents |
|---|---|---|
| MOESM1_ESM.pdf | Supplementary Information | Supplementary Figs. 1–6 and discussion |
| MOESM2_ESM.zip | Supplementary Data 1 | pump power scan for 6th harmonic (damage threshold), `Figure_S1_*` |
| MOESM3_ESM.zip | Supplementary Data 2 | spectra of classical pump and BSV, harmonic spectra, enhancement (`Figure_S2_*` = Supplementary Fig. S2) |
| MOESM4_ESM.zip | Supplementary Data 3 | 6th-harmonic photon statistics, classical pump (`Figure_S3_*`) |
| MOESM5_ESM.zip | Source Data Fig. 2 | contains only panels **b, c** (joint photon-number distributions: `Figure_2_b_*`, `Figure_2_c_*`) |
| MOESM6_ESM.zip | Source Data Fig. 3 | power scaling of 4th–7th harmonics in LN, panels a–h (`_data`, `_fit_1`, `_fit_2`) |
| MOESM7_ESM.zip | Source Data Fig. 4 | power scaling of 5th, 7th harmonics in a-Si, panels a–d (`_data`, `_fit`) |
| MOESM8_ESM.zip | Source Data Extended Data Fig. 1 | BSV photon-number distribution + fit (file names `Figure_5_b_*`) |

The source text files have two whitespace-separated columns and no header, no units and no uncertainty column.

## CSVs written (header `x,y,sigma`; only the experimental `_data` curves, not the fits/simulations)
| CSV | figure / panel | x (units) | y (units) |
|---|---|---|---|
| fig3a–d_coherent_H{4,5,6,7}_yield_vs_intensity.csv | Fig. 3a–d (LN, coherent pump), `Figure_3_{a..d}_data.txt` | pump peak intensity N_ω, TW cm^-2 | harmonic photon number N_nω, arbitrary units |
| fig3e–h_bsv_H{4,5,6,7}_yield_vs_intensity.csv | Fig. 3e–h (LN, BSV pump), `Figure_3_{e..h}_data.txt` | mean pump peak intensity N_ω, TW cm^-2 | mean harmonic photon number, arbitrary units |
| fig4a,b_aSi_coherent_H{5,7}_yield_vs_intensity.csv | Fig. 4a,b (a-Si, coherent) | TW cm^-2 | arbitrary units |
| fig4c,d_aSi_bsv_H{5,7}_yield_vs_intensity.csv | Fig. 4c,d (a-Si, BSV) | TW cm^-2 | arbitrary units |
| suppfigS2b_{bsv,coherent}_harmonic_spectrum.csv | Supplementary Fig. S2b (4th–7th harmonic spectra from LN; BSV 0.69 TW cm^-2, classical 0.95 TW cm^-2, same pulse duration) | photon energy, eV (inferred from the value range 2.96–5.48 eV = 4ω–7ω at 0.77 eV; the axis label is not in the data file) | spectral intensity, arbitrary units |
| suppfigS2c_enhancement_bsv_over_coherent_vs_order.csv | Supplementary Fig. S2c: yield enhancement factor BSV vs classical at the same mean intensity 0.69 TW cm^-2 | harmonic order (4–7) | enhancement factor, dimensionless |

Units of x and y are taken from the published figure axis labels (Fig. 3/4: "N_ω (TW cm^-2)", "N_nω (a.u.)") and the
figure captions; the source files themselves carry no units. Note: the requested "yield vs pulse energy" is published
as yield vs pump peak intensity (TW cm^-2), not pulse energy.

## sigma
No uncertainties are included in the Source Data files (the Fig. 3/4 captions mention a shaded photon-number uncertainty
band, but the band is not in the deposited files). **sigma = 1 % of y** as a placeholder, per DATASETS.md; it is not a
published uncertainty. The SI states a ~10 % uncertainty of the BSV power measurement (not applied here).

## Not included / caveats
- **Fig. 2a (main-text harmonic spectra 2ω–7ω and enhancement bars, BSV vs coherent at ~2 TW cm^-2) is NOT in the
  Source Data**: the "Source Data Fig. 2" zip contains only panels b and c. The closest published data are
  Supplementary Fig. S2b/S2c (4ω–7ω, different conditions), converted above. The S2c values (2.45, 7.50, 3.10, 2.07)
  are not the Fig. 2a bars.
- Fits (`_fit_1` = dotted numerical simulation, `_fit_2`/`_fit` = dashed power-law fit, by comparison with the figure
  legend) are kept only in `source/`; the mapping fit_1/fit_2 -> simulation/power-law is my reading and is not labelled
  in the files.
- Fig. 2b/c joint distributions, Supp. Data 1/3 and Extended Data Fig. 1 were not converted (not the requested quantities).
