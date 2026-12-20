# Media, targets and engines

<!-- written by tools/build_gallery.py from the visual layer's registries; do not edit -->

The cards of the media and targets, with the layer-0 engines the tutorials run.

Each figure is drawn by the code under it, run after `import numpy as np` and `from ultrafastq import viz`; the text under a figure is its description, which is also its alt text. The [gallery's index](../gallery.md) gives the legend of the marks, badges and beams.

## Media, targets and engines

(gallery-card_tdse3d)=
### TDSE3D

*media*

```{image} ../_generated/gallery/card_TDSE3D.svg
:alt: The TDSE3D card: potential = Coulomb, Z = 1; l_max = 8; dr = 0.2 a.u.; r_max = 45 a.u. (r_abs + width); r_abs = 30 a.u.; width = 15 a.u.; imag_ampl = 100; gauge = length; m = 0; n_init = 1; l_init = 0; n_bound = 3; l_bound = 2; backend = auto; E₀ = -0.500151 a.u. (I_p = 13.61 eV). Inset: −Im V_abs (a.u.) against r (a.u.).
```

The TDSE3D card: potential = Coulomb, Z = 1; l\_max = 8; dr = 0.2 a.u.; r\_max = 45 a.u. (r\_abs + width); r\_abs = 30 a.u.; width = 15 a.u.; imag\_ampl = 100; gauge = length; m = 0; n\_init = 1; l\_init = 0; n\_bound = 3; l\_bound = 2; backend = auto; E₀ = -0.500151 a.u. (I\_p = 13.61 eV). Inset: −Im V\_abs (a.u.) against r (a.u.).

```python
from ultrafastq.tdse3d import TDSE3D

viz.draw(TDSE3D(l_max=8, dr=0.2, r_abs=30.0, width=15.0, n_bound=3, l_bound=2))
```

- **Class:** `ultrafastq.tdse3d.solver.TDSE3D`
- **In a setup:** takes driver, field2; gives same, harmonic, electron
- **Glyph:** `atom`
- **Drawn in:** [9.12](../_generated/notebooks/tutorials/09_structured_and_chiral_fields/12_noise_and_inversion_symmetry.ipynb), [10.3](../_generated/notebooks/tutorials/10_atoms_and_molecules/03_photoelectrons_in_3d.ipynb), [10.5](../_generated/notebooks/tutorials/10_atoms_and_molecules/05_gauges_absorbers_batches.ipynb)

(gallery-card_tdse3dfedvr)=
### TDSE3DFEDVR

*media*

```{image} ../_generated/gallery/card_TDSE3DFEDVR.svg
:alt: The TDSE3DFEDVR card: potential = Coulomb, Z = 1; l_max = 6; elements = 15 to 30 a.u.; order = 8; r_abs = 22 a.u.; width = 8 a.u.; imag_ampl = 100; m = 0; n_bound = 3; l_bound = 2; E₀ = -0.5 a.u. (I_p = 13.61 eV). Inset: −Im V_abs (a.u.) against r (a.u.).
```

The TDSE3DFEDVR card: potential = Coulomb, Z = 1; l\_max = 6; elements = 15 to 30 a.u.; order = 8; r\_abs = 22 a.u.; width = 8 a.u.; imag\_ampl = 100; m = 0; n\_bound = 3; l\_bound = 2; E₀ = -0.5 a.u. (I\_p = 13.61 eV). Inset: −Im V\_abs (a.u.) against r (a.u.).

```python
from ultrafastq.tdse3d import TDSE3DFEDVR

viz.draw(TDSE3DFEDVR(l_max=6, bounds=np.arange(0.0, 30.0 + 1e-9, 2.0), order=8, r_abs=22.0, width=8.0,
                     n_bound=3, l_bound=2))
```

- **Class:** `ultrafastq.tdse3d.fedvr.TDSE3DFEDVR`
- **In a setup:** takes driver, field2; gives same, harmonic, electron
- **Glyph:** `atom`
- **Drawn in:** no tutorial notebook

(gallery-card_polarizedatom)=
### PolarizedAtom

*media*

```{image} ../_generated/gallery/card_PolarizedAtom.svg
:alt: The PolarizedAtom card: potential = Coulomb, Z = 1; l_max = 4; elements = 15 to 30 a.u.; order = 8; r_abs = 22 a.u.; width = 8 a.u.; n_bound = 3; l_bound = 2; channels = 25; E₀ = -0.5 a.u. (I_p = 13.61 eV). Inset: −Im V_abs (a.u.) against r (a.u.).
```

The PolarizedAtom card: potential = Coulomb, Z = 1; l\_max = 4; elements = 15 to 30 a.u.; order = 8; r\_abs = 22 a.u.; width = 8 a.u.; n\_bound = 3; l\_bound = 2; channels = 25; E₀ = -0.5 a.u. (I\_p = 13.61 eV). Inset: −Im V\_abs (a.u.) against r (a.u.).

```python
from ultrafastq.tdse3d.polarized import PolarizedAtom

viz.draw(PolarizedAtom(l_max=4, bounds=np.arange(0.0, 30.0 + 1e-9, 2.0), order=8, r_abs=22.0, width=8.0,
                       n_bound=3, l_bound=2))
```

- **Class:** `ultrafastq.tdse3d.polarized.PolarizedAtom`
- **In a setup:** takes driver, field2; gives same, harmonic, electron
- **Glyph:** `atom`
- **Drawn in:** [9.2](../_generated/notebooks/tutorials/09_structured_and_chiral_fields/02_bicircular_fields.ipynb), [9.3](../_generated/notebooks/tutorials/09_structured_and_chiral_fields/03_two_colour_vector_tdse.ipynb), [9.11](../_generated/notebooks/tutorials/09_structured_and_chiral_fields/11_bicircular_quantum_leakage.ipynb)

(gallery-card_nondipoleatom)=
### NondipoleAtom

*media*

```{image} ../_generated/gallery/card_NondipoleAtom.svg
:alt: The NondipoleAtom card: potential = Coulomb, Z = 1; l_max = 4; m_max = 1; c = 137.036 a.u.; bound_set = all; elements = 15 to 30 a.u.; order = 8; r_abs = 22 a.u.; width = 8 a.u.; n_bound = 3; l_bound = 2; channels = 13; E₀ = -0.5 a.u. (I_p = 13.61 eV). Inset: −Im V_abs (a.u.) against r (a.u.).
```

The NondipoleAtom card: potential = Coulomb, Z = 1; l\_max = 4; m\_max = 1; c = 137.036 a.u.; bound\_set = all; elements = 15 to 30 a.u.; order = 8; r\_abs = 22 a.u.; width = 8 a.u.; n\_bound = 3; l\_bound = 2; channels = 13; E₀ = -0.5 a.u. (I\_p = 13.61 eV). Inset: −Im V\_abs (a.u.) against r (a.u.).

```python
from ultrafastq.tdse3d import NondipoleAtom

viz.draw(NondipoleAtom(l_max=4, bounds=np.arange(0.0, 30.0 + 1e-9, 2.0), order=8, r_abs=22.0, width=8.0,
                       n_bound=3, l_bound=2))
```

- **Class:** `ultrafastq.tdse3d.nondipole3d.NondipoleAtom`
- **In a setup:** takes driver, field2; gives same, harmonic, electron
- **Glyph:** `atom`
- **Drawn in:** [10.6](../_generated/notebooks/tutorials/10_atoms_and_molecules/06_nondipole_photon_momentum.ipynb)

(gallery-card_ecsvelocityatom)=
### ECSVelocityAtom

*media*

```{image} ../_generated/gallery/card_ECSVelocityAtom.svg
:alt: The ECSVelocityAtom card: potential = Coulomb, Z = 1; l_max = 1; m = 0; l_init = 0; n_bound = 2; elements = 10 to 20 a.u.; order = 8; R0 (scaling radius) = 20 a.u.; θ (scaling angle) = 0.4 rad; n_inf (outer points) = 20; α (outer decay) = 0.5; E₀ = -0.5 a.u. (I_p = 13.61 eV).
```

The ECSVelocityAtom card: potential = Coulomb, Z = 1; l\_max = 1; m = 0; l\_init = 0; n\_bound = 2; elements = 10 to 20 a.u.; order = 8; R0 (scaling radius) = 20 a.u.; θ (scaling angle) = 0.4 rad; n\_inf (outer points) = 20; α (outer decay) = 0.5; E₀ = -0.5 a.u. (I\_p = 13.61 eV).

```python
from ultrafastq.tdse3d.irecs import ECSRadialBasis, ECSVelocityAtom

viz.draw(ECSVelocityAtom(basis=ECSRadialBasis(np.arange(0.0, 20.0 + 1e-9, 2.0), order=8, R0=20.0, theta=0.4, n_inf=20),
                         l_max=1, n_bound=2))
```

- **Class:** `ultrafastq.tdse3d.irecs.ECSVelocityAtom`
- **In a setup:** takes driver; gives same, harmonic, electron
- **Glyph:** `atom`
- **Drawn in:** no tutorial notebook

(gallery-card_tdcis)=
### TDCIS

*media*

```{image} ../_generated/gallery/card_TDCIS.svg
:alt: The TDCIS card: reference = Coulomb, 1s² (CentralPotentialReference); holes = 1s1/2; l_max = 2; coupling = full; spin = spin_orbital; gauge = length; e_cut = 30 a.u.; basis size = 368; grid = 15 elements to 30 a.u., order 8.
```

The TDCIS card: reference = Coulomb, 1s² (CentralPotentialReference); holes = 1s1/2; l\_max = 2; coupling = full; spin = spin\_orbital; gauge = length; e\_cut = 30 a.u.; basis size = 368; grid = 15 elements to 30 a.u., order 8.

```python
from ultrafastq.manybody import CentralPotentialReference, TDCIS
from ultrafastq.tdse3d import Coulomb, FEDVRGrid

viz.draw(TDCIS(CentralPotentialReference(Coulomb(1.0), FEDVRGrid(np.arange(0.0, 30.0 + 1e-9, 2.0), 8)),
               hole_states=[(1, 0, 0.5, 0.5)], spin="spin_orbital", l_max=2, e_cut=30.0))
```

- **Class:** `ultrafastq.manybody.tdcis.TDCIS`
- **In a setup:** takes driver, field2; gives same, harmonic, electron
- **Glyph:** `atom`
- **Drawn in:** [10.10](../_generated/notebooks/tutorials/10_atoms_and_molecules/10_ionic_coherence_krypton.ipynb)

(gallery-card_vectortdcis)=
### VectorTDCIS

*media*

```{image} ../_generated/gallery/card_VectorTDCIS.svg
:alt: The VectorTDCIS card: reference = Coulomb, 1s² (CentralPotentialReference); holes = 1s1/2; l_max = 2; spin = spin_orbital; gauge = length (fixed by VectorTDCIS); e_cut = 30 a.u.; basis size = 1321; grid = 15 elements to 30 a.u., order 8.
```

The VectorTDCIS card: reference = Coulomb, 1s² (CentralPotentialReference); holes = 1s1/2; l\_max = 2; spin = spin\_orbital; gauge = length (fixed by VectorTDCIS); e\_cut = 30 a.u.; basis size = 1321; grid = 15 elements to 30 a.u., order 8.

```python
from ultrafastq.manybody import CentralPotentialReference, VectorTDCIS
from ultrafastq.tdse3d import Coulomb, FEDVRGrid

viz.draw(VectorTDCIS(CentralPotentialReference(Coulomb(1.0), FEDVRGrid(np.arange(0.0, 30.0 + 1e-9, 2.0), 8)),
                     hole_states=[(1, 0, 0.5, 0.5)], spin="spin_orbital", l_max=2, e_cut=30.0))
```

- **Class:** `ultrafastq.manybody.tdcis_vector.VectorTDCIS`
- **In a setup:** takes driver, field2; gives same, harmonic, electron
- **Glyph:** `atom`
- **Drawn in:** [10.9](../_generated/notebooks/tutorials/10_atoms_and_molecules/09_circular_fields_bell_test.ipynb)

(gallery-card_tdcasscf)=
### TDCASSCF

*media*

```{image} ../_generated/gallery/card_TDCASSCF.svg
:alt: The TDCASSCF card: active orbitals = 1, m = 0; reference = He, 1s² (HFAtom); partial waves l ≤ L = 1; frozen core = none.
```

The TDCASSCF card: active orbitals = 1, m = 0; reference = He, 1s² (HFAtom); partial waves l ≤ L = 1; frozen core = none.

```python
from ultrafastq.manybody import PartialWaveSpace, TDCASSCF, hartree_fock

viz.draw(TDCASSCF(PartialWaveSpace(hartree_fock("He", r_max=20.0), 1), (0,)))
```

- **Class:** `ultrafastq.manybody.tdcasscf.TDCASSCF`
- **In a setup:** takes driver; gives same, harmonic, electron
- **Glyph:** `atom`
- **Drawn in:** no tutorial notebook

(gallery-card_molecularchannels)=
### MolecularChannels

*media*

```{image} ../_generated/gallery/card_MolecularChannels.svg
:alt: The MolecularChannels card: holes (m, orbital) = (0, 0); coupling = full; e_cut = 3 a.u.; nuclei = 1 (charges 2).
```

The MolecularChannels card: holes (m, orbital) = (0, 0); coupling = full; e\_cut = 3 a.u.; nuclei = 1 (charges 2).

```python
from ultrafastq.manybody import MolecularChannels, SingleCentreBasis, SingleCentreHF, hartree_fock
from ultrafastq.manybody.molecular_channels import space_without_nucleus

he = hartree_fock("He", r_max=20.0)
basis = SingleCentreBasis(space_without_nucleus(he.grid, 2), [0], full_radial=True)
hf = SingleCentreHF(basis, [(0.0, 2.0)], {0: 1}).scf(tol=1e-10, comm_tol=1e-8)
viz.draw(MolecularChannels(hf, [(0, 0)], e_cut=3.0))
```

- **Class:** `ultrafastq.manybody.molecular_channels.MolecularChannels`
- **In a setup:** takes driver; gives same, harmonic, electron
- **Glyph:** `atom`
- **Drawn in:** no tutorial notebook

(gallery-card_singlecentrehf)=
### SingleCentreHF

*media*

```{image} ../_generated/gallery/card_SingleCentreHF.svg
:alt: The SingleCentreHF card: nuclei = 1 (charges 2); occupation = {0: 1}.
```

The SingleCentreHF card: nuclei = 1 (charges 2); occupation = {0: 1}.

```python
from ultrafastq.manybody import SingleCentreBasis, SingleCentreHF, hartree_fock
from ultrafastq.manybody.molecular_channels import space_without_nucleus

he = hartree_fock("He", r_max=20.0)
basis = SingleCentreBasis(space_without_nucleus(he.grid, 2), [0], full_radial=True)
hf = SingleCentreHF(basis, [(0.0, 2.0)], {0: 1}).scf(tol=1e-10, comm_tol=1e-8)
viz.draw(hf)
```

- **Class:** `ultrafastq.manybody.molecular_channels.SingleCentreHF`
- **In a setup:** a card only (it stands in no beam path)
- **Glyph:** `atom`
- **Drawn in:** no tutorial notebook

(gallery-card_vibronicmodel)=
### VibronicModel

*media*

```{image} ../_generated/gallery/card_VibronicModel.svg
:alt: The VibronicModel card: states = 2; modes = 1; state energies = (0, 2.721) eV; ħω = 0.2721 eV; largest tuning κ = 0.5442 eV, coupling λ = 0.1361 eV.
```

The VibronicModel card: states = 2; modes = 1; state energies = (0, 2.721) eV; ħω = 0.2721 eV; largest tuning κ = 0.5442 eV, coupling λ = 0.1361 eV.

```python
from ultrafastq.manybody import VibronicModel

viz.draw(VibronicModel(np.array([0.0, 0.1]), np.array([0.01]), np.array([[[-0.02, 0.005], [0.005, 0.02]]])))
```

- **Class:** `ultrafastq.manybody.vibronic.VibronicModel`
- **In a setup:** a card only (it stands in no beam path)
- **Glyph:** `molecule`
- **Drawn in:** no tutorial notebook

(gallery-card_hubbardhhg)=
### HubbardHHG

*media*

```{image} ../_generated/gallery/card_HubbardHHG.svg
:alt: The HubbardHHG card: L = 4; t0 = 0.026 a.u.; U = 0.26 a.u.; V = 0 a.u.; lattice_a = 7.6 a.u.
```

The HubbardHHG card: L = 4; t0 = 0.026 a.u.; U = 0.26 a.u.; V = 0 a.u.; lattice\_a = 7.6 a.u.

```python
from ultrafastq.theory.hubbard_hhg import HubbardHHG

viz.draw(HubbardHHG())
```

- **Class:** `ultrafastq.theory.hubbard_hhg.HubbardHHG`
- **In a setup:** takes driver; gives same, harmonic
- **Glyph:** `lattice_chain`
- **Drawn in:** no tutorial notebook

(gallery-card_gasjet)=
### GasJet

*media*

```{image} ../_generated/gallery/card_GasJet.svg
:alt: The GasJet card: Ip = 15.76 eV; rate_model = adk; depletion = True; excursion_max = not set. Inset: rate (a.u.) against field E (a.u.).
```

The GasJet card: Ip = 15.76 eV; rate\_model = adk; depletion = True; excursion\_max = not set. Inset: rate (a.u.) against field E (a.u.).

```python
from ultrafastq.media import GasJet

viz.draw(GasJet(Ip=0.579))
```

- **Class:** `ultrafastq.media.targets.GasJet`
- **In a setup:** takes driver; gives same, harmonic, electron; two outputs
- **Glyphs:** `gas_jet`, `atom`
- **Drawn in:** [0.1](../_generated/notebooks/tutorials/00_fundamentals/01_getting_started.ipynb), [0.8](../_generated/notebooks/tutorials/00_fundamentals/08_drivers_media_experiments.ipynb), [0.12](../_generated/notebooks/tutorials/00_fundamentals/12_numerics_uncertainty.ipynb), [0.13](../_generated/notebooks/tutorials/00_fundamentals/13_results_provenance.ipynb), [0.15](../_generated/notebooks/tutorials/00_fundamentals/15_visualization.ipynb), [2.1](../_generated/notebooks/tutorials/02_quantum_hhg/01_quantum_driven_spectra.ipynb), [2.2](../_generated/notebooks/tutorials/02_quantum_hhg/02_bsv_cutoff_and_force.ipynb), [2.3](../_generated/notebooks/tutorials/02_quantum_hhg/03_displacement_and_conditioning.ipynb), [2.13](../_generated/notebooks/tutorials/02_quantum_hhg/13_fluctuation_operator.ipynb), [3.1](../_generated/notebooks/tutorials/03_attosecond_quantum_optics/01_attosecond_trains.ipynb), [3.2](../_generated/notebooks/tutorials/03_attosecond_quantum_optics/02_quantized_rabbitt.ipynb), [3.3](../_generated/notebooks/tutorials/03_attosecond_quantum_optics/03_quantum_dressing_rabbitt.ipynb), [3.5](../_generated/notebooks/tutorials/03_attosecond_quantum_optics/05_two_colour_interferometers.ipynb), [5.1](../_generated/notebooks/tutorials/05_propagation_and_decoherence/01_phase_matching.ipynb), [5.5](../_generated/notebooks/tutorials/05_propagation_and_decoherence/05_collective_emission.ipynb), [5.6](../_generated/notebooks/tutorials/05_propagation_and_decoherence/06_quantized_propagation.ipynb), [6.2](../_generated/notebooks/tutorials/06_strong_field_quantum_optics/02_sfa_harmonics_and_depletion.ipynb), [6.3](../_generated/notebooks/tutorials/06_strong_field_quantum_optics/03_quantum_orbits_and_caustics.ipynb)

(gallery-card_tdseatom1d)=
### TDSEAtom1D

*media*

```{image} ../_generated/gallery/card_TDSEAtom1D.svg
:alt: The TDSEAtom1D card: soft_core_a = 1.414; Z = 1; x_max = 200; n_x = 2048; dt = 0.05; mask_fraction = 0.2; damage threshold = none; Ip = 13.61 eV. Inset: mask; V / |V(0)| dashed against x (a.u.).
```

The TDSEAtom1D card: soft\_core\_a = 1.414; Z = 1; x\_max = 200; n\_x = 2048; dt = 0.05; mask\_fraction = 0.2; damage threshold = none; Ip = 13.61 eV. Inset: mask; V / \|V(0)\| dashed against x (a.u.).

```python
from ultrafastq.media import TDSEAtom1D

viz.draw(TDSEAtom1D())
```

- **Class:** `ultrafastq.media.tdse1d.TDSEAtom1D`
- **In a setup:** takes driver; gives same, harmonic, electron
- **Glyph:** `atom`
- **Drawn in:** [2.8](../_generated/notebooks/tutorials/02_quantum_hhg/08_gaussian_comb.ipynb), [6.6](../_generated/notebooks/tutorials/06_strong_field_quantum_optics/06_tdse1d_atom.ipynb)

(gallery-card_tdseatom3d)=
### TDSEAtom3D

*media*

```{image} ../_generated/gallery/card_TDSEAtom3D.svg
:alt: The TDSEAtom3D card: potential = Coulomb; Ip = 13.61 eV; gauge = length; grid = auto; backend = auto; pts_per_cycle = auto; shell = m0; radial = numerov; fedvr options = 0; damage threshold = none.
```

The TDSEAtom3D card: potential = Coulomb; Ip = 13.61 eV; gauge = length; grid = auto; backend = auto; pts\_per\_cycle = auto; shell = m0; radial = numerov; fedvr options = 0; damage threshold = none.

```python
from ultrafastq.media import TDSEAtom3D

viz.draw(TDSEAtom3D())
```

- **Class:** `ultrafastq.media.tdse3d.TDSEAtom3D`
- **In a setup:** takes driver; gives same, harmonic, electron
- **Glyph:** `atom`
- **Drawn in:** [10.2](../_generated/notebooks/tutorials/10_atoms_and_molecules/02_hhg_in_3d.ipynb), [10.4](../_generated/notebooks/tutorials/10_atoms_and_molecules/04_noble_gases_sae.ipynb)

(gallery-card_sbemedium)=
### SBEMedium

*media*

```{image} ../_generated/gallery/card_SBEMedium.svg
:alt: The SBEMedium card: hamiltonian = Rice-Mele (m=0.0); T2 = 100; filling = 1; grid = lattice; dk_deriv = 0.0001; dt_max = 0.1; damage threshold = none; n_k = 200; direction = 1.
```

The SBEMedium card: hamiltonian = Rice-Mele (m=0.0); T2 = 100; filling = 1; grid = lattice; dk\_deriv = 0.0001; dt\_max = 0.1; damage threshold = none; n\_k = 200; direction = 1.

```python
from ultrafastq.media import SBEMedium
from ultrafastq.media.sbe_multiband import rice_mele_chain

viz.draw(SBEMedium(rice_mele_chain()))
```

- **Class:** `ultrafastq.media.sbe_multiband.SBEMedium`
- **In a setup:** takes driver; gives same, harmonic
- **Glyph:** `bulk_crystal`
- **Drawn in:** [4.10](../_generated/notebooks/tutorials/04_solids_and_quantum_materials/10_forbidden_harmonics.ipynb)

(gallery-card_externalmedium)=
### ExternalMedium

*media*

```{image} ../_generated/gallery/card_ExternalMedium.svg
:alt: The ExternalMedium card: name = external; E0 (a.u.) = 2 values, 0.004 to 0.008; time points = 400; damage threshold = none. Inset: J(t) at E0 = 0.008 against t (a.u.).
```

The ExternalMedium card: name = external; E0 (a.u.) = 2 values, 0.004 to 0.008; time points = 400; damage threshold = none. Inset: J(t) at E0 = 0.008 against t (a.u.).

```python
from ultrafastq.media import ExternalMedium

viz.draw(ExternalMedium([0.004, 0.008], np.linspace(0.0, 200.0, 400),
                        np.vstack([np.sin(0.057 * np.linspace(0.0, 200.0, 400)), 2.0 * np.sin(0.057 * np.linspace(0.0, 200.0, 400))])))
```

- **Class:** `ultrafastq.media.sbe_multiband.ExternalMedium`
- **In a setup:** takes driver; gives same, harmonic
- **Glyph:** `bulk_crystal`
- **Drawn in:** no tutorial notebook

(gallery-card_blochsolid)=
### BlochSolid

*media*

```{image} ../_generated/gallery/card_BlochSolid.svg
:alt: The BlochSolid card: lattice_a = 8; bandwidth = 0.15; damage threshold = none.
```

The BlochSolid card: lattice\_a = 8; bandwidth = 0.15; damage threshold = none.

```python
from ultrafastq.media import BlochSolid

viz.draw(BlochSolid())
```

- **Class:** `ultrafastq.media.targets.BlochSolid`
- **In a setup:** takes driver; gives same, harmonic
- **Glyph:** `bulk_crystal`
- **Drawn in:** [4.7](../_generated/notebooks/tutorials/04_solids_and_quantum_materials/07_quantum_light_drives_a_solid.ipynb)

(gallery-card_semiconductormedium)=
### SemiconductorMedium

*media*

```{image} ../_generated/gallery/card_SemiconductorMedium.svg
:alt: The SemiconductorMedium card: E_gap = 3.265 eV; lattice_a = 8; bandwidth = 0.15; interband_strength = 1; damage threshold = none.
```

The SemiconductorMedium card: E\_gap = 3.265 eV; lattice\_a = 8; bandwidth = 0.15; interband\_strength = 1; damage threshold = none.

```python
from ultrafastq.media import SemiconductorMedium

viz.draw(SemiconductorMedium())
```

- **Class:** `ultrafastq.media.targets.SemiconductorMedium`
- **In a setup:** takes driver; gives same, harmonic
- **Glyph:** `bulk_crystal`
- **Drawn in:** no tutorial notebook

(gallery-card_mottinsulator)=
### MottInsulator

*media*

```{image} ../_generated/gallery/card_MottInsulator.svg
:alt: The MottInsulator card: threshold intensity = 2.246e+14 W/cm²; damage threshold = none.
```

The MottInsulator card: threshold intensity = 2.246e+14 W/cm²; damage threshold = none.

```python
from ultrafastq.media import MottInsulator

viz.draw(MottInsulator())
```

- **Class:** `ultrafastq.media.targets.MottInsulator`
- **In a setup:** takes driver; gives same, harmonic
- **Glyph:** `lattice_chain`
- **Drawn in:** [4.11](../_generated/notebooks/tutorials/04_solids_and_quantum_materials/11_correlated_electrons.ipynb)

(gallery-card_sshchain)=
### SSHChain

*media*

```{image} ../_generated/gallery/card_SSHChain.svg
:alt: The SSHChain card: n_cells = 10; v = 0.06; w = 0.1; a = 5; onsite = 0; intracell_offset = 0.5; periodic = False; winding number = 1; Zak phase = 3.142; band gap = 0.08; edge states = 2; topological = True. Inset: energy (a.u.) against eigenstate index.
```

The SSHChain card: n\_cells = 10; v = 0.06; w = 0.1; a = 5; onsite = 0; intracell\_offset = 0.5; periodic = False; winding number = 1; Zak phase = 3.142; band gap = 0.08; edge states = 2; topological = True. Inset: energy (a.u.) against eigenstate index.

```python
from ultrafastq.media import SSHChain

viz.draw(SSHChain())
```

- **Class:** `ultrafastq.media.finite_chain.SSHChain`
- **In a setup:** takes driver; gives same, harmonic
- **Glyph:** `lattice_chain`
- **Drawn in:** [4.8](../_generated/notebooks/tutorials/04_solids_and_quantum_materials/08_topological_chains.ipynb)

(gallery-card_plasmamirror)=
### PlasmaMirror

*media*

```{image} ../_generated/gallery/card_PlasmaMirror.svg
:alt: The PlasmaMirror card: density_ratio = 400; mechanism = auto; a0_per_field = 1; alpha_t = 1; variable_exponent = False. Inset: cutoff order against a₀.
```

The PlasmaMirror card: density\_ratio = 400; mechanism = auto; a0\_per\_field = 1; alpha\_t = 1; variable\_exponent = False. Inset: cutoff order against a₀.

```python
from ultrafastq.media import PlasmaMirror

viz.draw(PlasmaMirror())
```

- **Class:** `ultrafastq.media.plasma.PlasmaMirror`
- **In a setup:** takes driver; gives driver, harmonic
- **Glyph:** `plasma_slab`
- **Drawn in:** [6.10](../_generated/notebooks/tutorials/06_strong_field_quantum_optics/10_relativistic_plasma_mirrors.ipynb)

(gallery-card_plasmafwm)=
### PlasmaFWM

*media*

```{image} ../_generated/gallery/card_PlasmaFWM.svg
:alt: The PlasmaFWM card: α₁ (pump 1) = 0.1; α₂ (pump 2) = 0.1; ω_p/ω₁ = 0.1; emission angle = 0.03283 rad; growth rate (orthogonal pumps) = 0.000125 ω₁; log negativity = 1.
```

The PlasmaFWM card: α₁ (pump 1) = 0.1; α₂ (pump 2) = 0.1; ω\_p/ω₁ = 0.1; emission angle = 0.03283 rad; growth rate (orthogonal pumps) = 0.000125 ω₁; log negativity = 1.

```python
from ultrafastq.media import PlasmaFWM

viz.draw(PlasmaFWM())
```

- **Class:** `ultrafastq.media.plasma.PlasmaFWM`
- **In a setup:** takes driver; gives quantum; two outputs
- **Glyph:** `plasma_slab`
- **Drawn in:** [6.10](../_generated/notebooks/tutorials/06_strong_field_quantum_optics/10_relativistic_plasma_mirrors.ipynb)

(gallery-card_plasmasrsqueezer)=
### PlasmaSRSqueezer

*media*

```{image} ../_generated/gallery/card_PlasmaSRSqueezer.svg
:alt: The PlasmaSRSqueezer card: α₁ (pump 1) = 0.0999; α₂ (pump 2) = 0.1; ω_p/ω₁ = 0.05; temperature = 1 eV; ħω_p = 0.1 eV; squeezing (dB) = -19.8; Bogoliubov r = 3.8; thermal phonons = 10; squeezes = True.
```

The PlasmaSRSqueezer card: α₁ (pump 1) = 0.0999; α₂ (pump 2) = 0.1; ω\_p/ω₁ = 0.05; temperature = 1 eV; ħω\_p = 0.1 eV; squeezing (dB) = -19.8; Bogoliubov r = 3.8; thermal phonons = 10; squeezes = True.

```python
from ultrafastq.media import PlasmaSRSqueezer

viz.draw(PlasmaSRSqueezer())
```

- **Class:** `ultrafastq.media.plasma.PlasmaSRSqueezer`
- **In a setup:** takes driver; gives quantum
- **Glyph:** `plasma_slab`
- **Drawn in:** [6.10](../_generated/notebooks/tutorials/06_strong_field_quantum_optics/10_relativistic_plasma_mirrors.ipynb)

(gallery-card_responsetable)=
### ResponseTable

*media*

```{image} ../_generated/gallery/card_ResponseTable.svg
:alt: The ResponseTable card: orders = 3 values, 11 to 15; intensities (W/cm²) = 4 values, 1e+14 to 4e+14; ceps = 0 (one value); λ (nm) = 800 (one value); shape = (3, 4, 1, 1); axes = intensity. Inset: an image of log₁₀ |ResponseTable.D[:, :, 0, 0]|² (colour), log₁₀ I (W/cm²) against harmonic order.
```

The ResponseTable card: orders = 3 values, 11 to 15; intensities (W/cm²) = 4 values, 1e+14 to 4e+14; ceps = 0 (one value); λ (nm) = 800 (one value); shape = (3, 4, 1, 1); axes = intensity. Inset: an image of log₁₀ \|ResponseTable.D\[:, :, 0, 0\]\|² (colour), log₁₀ I (W/cm²) against harmonic order.

```python
from ultrafastq.media import ResponseTable

viz.draw(ResponseTable([11.0, 13.0, 15.0], [1e14, 2e14, 3e14, 4e14],
                       np.outer([1.0, 0.5, 0.2], [1.0, 2.0, 3.0, 4.0]).reshape(3, 4, 1, 1)))
```

- **Class:** `ultrafastq.media.response_table.ResponseTable`
- **In a setup:** takes driver; gives same, harmonic
- **Glyph:** `atom`
- **Drawn in:** no tutorial notebook

(gallery-card_nanotipmedium)=
### NanotipMedium

*media*

```{image} ../_generated/gallery/card_NanotipMedium.svg
:alt: The NanotipMedium card: work_function_ev = 4.5; enhancement = 5; rescatter_fraction = 0.05; edge_width_up = 0.5; Ip = 4.5 eV.
```

The NanotipMedium card: work\_function\_ev = 4.5; enhancement = 5; rescatter\_fraction = 0.05; edge\_width\_up = 0.5; Ip = 4.5 eV.

```python
from ultrafastq.applications import NanotipMedium

viz.draw(NanotipMedium())
```

- **Class:** `ultrafastq.applications.nanotip.NanotipMedium`
- **In a setup:** takes driver; gives electron
- **Glyph:** `nanotip`
- **Drawn in:** [6.8](../_generated/notebooks/tutorials/06_strong_field_quantum_optics/08_metal_tips_and_quantum_light.ipynb)

(gallery-card_gas)=
### Gas

*media*

```{image} ../_generated/gallery/card_Gas.svg
:alt: The Gas card: n2 (m²/W) = 1e-23; k2 (s²/m) = 2e-29; ρ (m⁻³) = 2.5e+25; Ip = 15.76 eV; rate_model = adk; plasma = True; losses = True.
```

The Gas card: n2 (m²/W) = 1e-23; k2 (s²/m) = 2e-29; ρ (m⁻³) = 2.5e+25; Ip = 15.76 eV; rate\_model = adk; plasma = True; losses = True.

```python
from ultrafastq.propagation import Gas

viz.draw(Gas())
```

- **Class:** `ultrafastq.propagation.driver_rzt.Gas`
- **In a setup:** takes driver; gives same
- **Glyph:** `gas_cell`
- **Drawn in:** [5.4](../_generated/notebooks/tutorials/05_propagation_and_decoherence/04_uppe_thick_crystals.ipynb)

(gallery-card_capillary)=
### Capillary

*media*

```{image} ../_generated/gallery/card_Capillary.svg
:alt: The Capillary card: radius = 125 µm; wall = fused_silica. Inset: EH₁₁ profile against r (µm).
```

The Capillary card: radius = 125 µm; wall = fused\_silica. Inset: EH₁₁ profile against r (µm).

```python
from ultrafastq.propagation import Capillary

viz.draw(Capillary(125e-6))
```

- **Class:** `ultrafastq.propagation.xuv_optics.Capillary`
- **In a setup:** takes driver; gives same
- **Glyph:** `capillary`
- **Drawn in:** no tutorial notebook

(gallery-card_crystalmedium)=
### CrystalMedium

*media*

```{image} ../_generated/gallery/card_CrystalMedium.svg
:alt: The CrystalMedium card: material = ZnO:Gamma-M; n_k = 96; name = crystal; max field amplitude = none.
```

The CrystalMedium card: material = ZnO:Gamma-M; n\_k = 96; name = crystal; max field amplitude = none.

```python
from ultrafastq.solids import CrystalMedium, material

viz.draw(CrystalMedium(material('ZnO:Gamma-M')))
```

- **Class:** `ultrafastq.solids.medium.CrystalMedium`
- **In a setup:** takes driver; gives same, harmonic
- **Glyph:** `bulk_crystal`
- **Drawn in:** [4.4](../_generated/notebooks/tutorials/04_solids_and_quantum_materials/04_published_materials.ipynb)

(gallery-card_solidresponse)=
### SolidResponse

*media*

```{image} ../_generated/gallery/card_SolidResponse.svg
:alt: The SolidResponse card: material = ZnO:Gamma-M; λ = 3255 nm; n_cycles = 8; pts_per_cycle = 400; orders = (); coupling = 1; n_k = 128; capabilities = 1; free_decay = not set; decay time = 13.8 fs.
```

The SolidResponse card: material = ZnO:Gamma-M; λ = 3255 nm; n\_cycles = 8; pts\_per\_cycle = 400; orders = (); coupling = 1; n\_k = 128; capabilities = 1; free\_decay = not set; decay time = 13.8 fs.

```python
from ultrafastq.solids import SolidResponse, material

viz.draw(SolidResponse(material('ZnO:Gamma-M'), 0.014))
```

- **Class:** `ultrafastq.solids.response.SolidResponse`
- **In a setup:** takes driver; gives harmonic
- **Glyph:** `bulk_crystal`
- **Drawn in:** [4.3](../_generated/notebooks/tutorials/04_solids_and_quantum_materials/03_intraband_interband_zno.ipynb)

(gallery-card_batchedsbemedium)=
### BatchedSBEMedium

*media*

```{image} ../_generated/gallery/card_BatchedSBEMedium.svg
:alt: The BatchedSBEMedium card: model = Rice-Mele chain; cell density (bohr⁻³) = 0.0001; chunk_points = 200000.
```

The BatchedSBEMedium card: model = Rice-Mele chain; cell density (bohr⁻³) = 0.0001; chunk\_points = 200000.

```python
from ultrafastq.solids import BatchedSBEMedium
from ultrafastq.solids.tight_binding import rice_mele

viz.draw(BatchedSBEMedium(rice_mele(), cell_density=1e-4))
```

- **Class:** `ultrafastq.solids.maxwell_thick.BatchedSBEMedium`
- **In a setup:** takes driver; gives same, harmonic
- **Glyph:** `thin_film`
- **Drawn in:** no tutorial notebook

(gallery-card_compositemedium)=
### CompositeMedium

*media*

```{image} ../_generated/gallery/card_CompositeMedium.svg
:alt: The CompositeMedium card: ε∞ = 1; members = LorentzPoleMedium, BatchedSBEMedium. Its members: LorentzPoleMedium, BatchedSBEMedium.
```

The CompositeMedium card: ε∞ = 1; members = LorentzPoleMedium, BatchedSBEMedium. Its members: LorentzPoleMedium, BatchedSBEMedium.

```python
from ultrafastq.solids import BatchedSBEMedium, CompositeMedium, LorentzPoleMedium
from ultrafastq.solids.sellmeier import LINBO3_E_ZELMON
from ultrafastq.solids.tight_binding import rice_mele

viz.draw(CompositeMedium(LorentzPoleMedium(LINBO3_E_ZELMON.poles()),
                         BatchedSBEMedium(rice_mele(), cell_density=1e-4)))
```

- **Class:** `ultrafastq.solids.maxwell_thick.CompositeMedium`
- **In a setup:** set by the object (its roles depend on its values)
- **Glyph:** none (the card draws its values and its inset alone)
- **Drawn in:** no tutorial notebook

(gallery-card_lorentzpolemedium)=
### LorentzPoleMedium

*media*

```{image} ../_generated/gallery/card_LorentzPoleMedium.svg
:alt: The LorentzPoleMedium card: ε∞ = 1; pole 1 = ω₀ 0.318, ω_p² 0.302, g 0; pole 2 = ω₀ 0.177, ω_p² 0.0186, g 0; pole 3 = ω₀ 0.00223, ω_p² 4.47e-05, g 0. Inset: Re ε; Im ε dashed against ω (a.u.).
```

The LorentzPoleMedium card: ε∞ = 1; pole 1 = ω₀ 0.318, ω\_p² 0.302, g 0; pole 2 = ω₀ 0.177, ω\_p² 0.0186, g 0; pole 3 = ω₀ 0.00223, ω\_p² 4.47e-05, g 0. Inset: Re ε; Im ε dashed against ω (a.u.).

```python
from ultrafastq.solids import LorentzPoleMedium
from ultrafastq.solids.sellmeier import LINBO3_E_ZELMON

viz.draw(LorentzPoleMedium(LINBO3_E_ZELMON.poles()))
```

- **Class:** `ultrafastq.solids.maxwell_thick.LorentzPoleMedium`
- **In a setup:** takes driver; gives same
- **Glyph:** `thin_film`
- **Drawn in:** no tutorial notebook

(gallery-card_layeredstructure)=
### LayeredStructure

*media*

```{image} ../_generated/gallery/card_LayeredStructure.svg
:alt: The LayeredStructure card: thicknesses (nm) = (3, 8, 3, 8, 12); layers = 5; resonant_layers = 2; resonance_strength = 40; gamma0 = 1; angle_mrad = 3.5; wavelength_nm = 0.086. Inset: an image of LayeredStructure.thicknesses, LayeredStructure.indices.real (δ), δ (10⁻⁶, colour) against depth (nm).
```

The LayeredStructure card: thicknesses (nm) = (3, 8, 3, 8, 12); layers = 5; resonant\_layers = 2; resonance\_strength = 40; gamma0 = 1; angle\_mrad = 3.5; wavelength\_nm = 0.086. Inset: an image of LayeredStructure.thicknesses, LayeredStructure.indices.real (δ), δ (10⁻⁶, colour) against depth (nm).

```python
from ultrafastq.open_systems import LayeredStructure

viz.draw(LayeredStructure(np.array([3.0, 8.0, 3.0, 8.0, 12.0]),
                          np.array([32.0 + 3.2j, 2.0 + 0.01j, 2.0 + 0.01j, 2.0 + 0.01j, 32.0 + 3.2j]),
                          resonant_layers=(2,), resonance_strength=40.0, angle_mrad=3.5))
```

- **Class:** `ultrafastq.open_systems.io_modes.LayeredStructure`
- **In a setup:** takes harmonic; gives harmonic
- **Glyph:** `nuclear_film`
- **Drawn in:** no tutorial notebook

(gallery-card_modelatom)=
### ModelAtom

*media*

```{image} ../_generated/gallery/card_ModelAtom.svg
:alt: The ModelAtom card: potential = neon; coupling = 0.015; softening = 0.816; absorber_width = 20; quiver_absorber = not set; absorber_step = not set; grid = 80 a.u., spacing 0.4, 200 points. Inset: mask; V / |V|max dashed against x (a.u.).
```

The ModelAtom card: potential = neon; coupling = 0.015; softening = 0.816; absorber\_width = 20; quiver\_absorber = not set; absorber\_step = not set; grid = 80 a.u., spacing 0.4, 200 points. Inset: mask; V / \|V\|max dashed against x (a.u.).

```python
from ultrafastq.qedhhg import ElectronGrid, ModelAtom

viz.draw(ModelAtom(ElectronGrid(80.0, 0.4)))
```

- **Class:** `ultrafastq.qedhhg.atoms.ModelAtom`
- **In a setup:** takes driver; gives same, harmonic
- **Glyph:** `atom`
- **Drawn in:** no tutorial notebook

(gallery-card_jaynescummingshhg)=
### JaynesCummingsHHG

*media*

```{image} ../_generated/gallery/card_JaynesCummingsHHG.svg
:alt: The JaynesCummingsHHG card: omega_eg = 1; resonance_order = 5; rabi = 0.2; mode_orders = (3, 5); mode_couplings = (0.001, 0.001); fock_cutoff = 6; n_cycles = 20; dipole = 1; ω_L = 0.2; duration = 628.3. Inset: drive (a.u.) against t (a.u.).
```

The JaynesCummingsHHG card: omega\_eg = 1; resonance\_order = 5; rabi = 0.2; mode\_orders = (3, 5); mode\_couplings = (0.001, 0.001); fock\_cutoff = 6; n\_cycles = 20; dipole = 1; ω\_L = 0.2; duration = 628.3. Inset: drive (a.u.) against t (a.u.).

```python
from ultrafastq.qedhhg import JaynesCummingsHHG

viz.draw(JaynesCummingsHHG())
```

- **Class:** `ultrafastq.qedhhg.jaynes_cummings.JaynesCummingsHHG`
- **In a setup:** takes nothing; gives harmonic
- **Glyph:** `atom`
- **Drawn in:** no tutorial notebook

(gallery-card_harmonicmodeqed)=
### HarmonicModeQED

*media*

```{image} ../_generated/gallery/card_HarmonicModeQED.svg
:alt: The HarmonicModeQED card: λ = 799.4 nm; orders = (3, 5); I (W/cm²) = 1e+14; fock_cutoff = 2; dt = 0.05; cycles = auto; mode frequencies = (0.171, 0.285); mode couplings = (0.00439, 0.00566); coupling = 0.015; duration = 881.9. Inset: envelope against t (a.u.). Nested: HarmonicModeQED.atom: ModelAtom.
```

The HarmonicModeQED card: λ = 799.4 nm; orders = (3, 5); I (W/cm²) = 1e+14; fock\_cutoff = 2; dt = 0.05; cycles = auto; mode frequencies = (0.171, 0.285); mode couplings = (0.00439, 0.00566); coupling = 0.015; duration = 881.9. Inset: envelope against t (a.u.). Nested: HarmonicModeQED.atom: ModelAtom.

```python
from ultrafastq.qedhhg import ElectronGrid, HarmonicModeQED, ModelAtom

viz.draw(HarmonicModeQED(ModelAtom(ElectronGrid(80.0, 0.4))))
```

- **Class:** `ultrafastq.qedhhg.harmonic_modes.HarmonicModeQED`
- **In a setup:** takes nothing; gives harmonic
- **Glyph:** `atom`
- **Drawn in:** [2.6](../_generated/notebooks/tutorials/02_quantum_hhg/06_quantized_harmonic_modes.ipynb)

(gallery-card_singlemodeqed)=
### SingleModeQED

*media*

```{image} ../_generated/gallery/card_SingleModeQED.svg
:alt: The SingleModeQED card: λ = 799.4 nm; alpha0 = 10.46; squeezing = 0; photon_points = auto; photon_pad = 6; dt = 0.05; cycles = auto; coupling = 0.015; field amplitude = 0.05298; duration = 992.1. Nested: SingleModeQED.atom: ModelAtom.
```

The SingleModeQED card: λ = 799.4 nm; alpha0 = 10.46; squeezing = 0; photon\_points = auto; photon\_pad = 6; dt = 0.05; cycles = auto; coupling = 0.015; field amplitude = 0.05298; duration = 992.1. Nested: SingleModeQED.atom: ModelAtom.

```python
from ultrafastq.qedhhg import ElectronGrid, ModelAtom, SingleModeQED

viz.draw(SingleModeQED(ModelAtom(ElectronGrid(40.0, 0.4))))
```

- **Class:** `ultrafastq.qedhhg.single_mode.SingleModeQED`
- **In a setup:** takes nothing; gives harmonic
- **Glyph:** `atom`
- **Drawn in:** [2.5](../_generated/notebooks/tutorials/02_quantum_hhg/05_single_mode_qed.ipynb)

(gallery-card_bsvdriventls)=
### BSVDrivenTLS

*media*

```{image} ../_generated/gallery/card_BSVDrivenTLS.svg
:alt: The BSVDrivenTLS card: gap = 1; omega_L = 1; rabi = 2; phi = 0; cycles = 3; steps_per_cycle = 400; envelope = flat. Inset: coherent field (a.u.) against t (a.u.).
```

The BSVDrivenTLS card: gap = 1; omega\_L = 1; rabi = 2; phi = 0; cycles = 3; steps\_per\_cycle = 400; envelope = flat. Inset: coherent field (a.u.) against t (a.u.).

```python
from ultrafastq.qhhg import BSVDrivenTLS

viz.draw(BSVDrivenTLS(gap=1.0))
```

- **Class:** `ultrafastq.qhhg.bsv_driven_tls.BSVDrivenTLS`
- **In a setup:** takes nothing; gives harmonic
- **Glyph:** `atom`
- **Drawn in:** no tutorial notebook

(gallery-card_continuumbsv)=
### ContinuumBSV

*media*

```{image} ../_generated/gallery/card_ContinuumBSV.svg
:alt: The ContinuumBSV card: gap = 8; omega_L = 1; rabi = 2; phi = 0; orders = (3, 5, 7); coupling = 0.005; cutoff = 1; cycles = 3; steps = 400; n_branches = 16; envelope = flat; n_emitters = 1.
```

The ContinuumBSV card: gap = 8; omega\_L = 1; rabi = 2; phi = 0; orders = (3, 5, 7); coupling = 0.005; cutoff = 1; cycles = 3; steps = 400; n\_branches = 16; envelope = flat; n\_emitters = 1.

```python
from ultrafastq.qhhg import ContinuumBSV

viz.draw(ContinuumBSV())
```

- **Class:** `ultrafastq.qhhg.bsv_continuum.ContinuumBSV`
- **In a setup:** takes nothing; gives harmonic
- **Glyph:** `atom`
- **Drawn in:** no tutorial notebook

(gallery-card_ratetable)=
### RateTable

*media*

```{image} ../_generated/gallery/card_RateTable.svg
:alt: The RateTable card: λ = 799.4 nm; Ip = 13.61 eV; charge = 1; model = ppt; intensities = 360 values, 3.51e+11 to 1.05e+17 W/cm². Inset: rate (a.u.) against intensity (W/cm²).
```

The RateTable card: λ = 799.4 nm; Ip = 13.61 eV; charge = 1; model = ppt; intensities = 360 values, 3.51e+11 to 1.05e+17 W/cm². Inset: rate (a.u.) against intensity (W/cm²).

```python
from ultrafastq.strong_field import RateTable

viz.draw(RateTable())
```

- **Class:** `ultrafastq.strong_field.ionization_rates.RateTable`
- **In a setup:** a card only (it stands in no beam path)
- **Glyph:** `atom`
- **Drawn in:** [6.7](../_generated/notebooks/tutorials/06_strong_field_quantum_optics/07_ionization_by_quantum_light.ipynb)

(gallery-card_cylindricalatom)=
### CylindricalAtom

*media*

```{image} ../_generated/gallery/card_CylindricalAtom.svg
:alt: The CylindricalAtom card: Z = 1; core = fitted; ρ_max = 30; z_max = 40; spacing = 0.4; absorber width = 10; core parameter a = 0.145. Inset: an image of CylindricalAtom.grid.mask(), ρ (a.u.) against z (a.u.).
```

The CylindricalAtom card: Z = 1; core = fitted; ρ\_max = 30; z\_max = 40; spacing = 0.4; absorber width = 10; core parameter a = 0.145. Inset: an image of CylindricalAtom.grid.mask(), ρ (a.u.) against z (a.u.).

```python
from ultrafastq.qedhhg import CylindricalAtom, CylindricalGrid

viz.draw(CylindricalAtom(CylindricalGrid(rho_max=30.0, z_max=40.0, spacing=0.4, absorber_width=10.0)))
```

- **Class:** `ultrafastq.qedhhg.cylindrical.CylindricalAtom`
- **In a setup:** takes driver; gives same, harmonic, electron
- **Glyph:** `atom`
- **Drawn in:** [2.6](../_generated/notebooks/tutorials/02_quantum_hhg/06_quantized_harmonic_modes.ipynb)

(gallery-card_multimodeqedchain)=
### MultimodeQEDChain

*media*

```{image} ../_generated/gallery/card_MultimodeQEDChain.svg
:alt: The MultimodeQEDChain card: λ = 799.4 nm; orders = (3, 5); intensity = 1e+14 W/cm²; fock_cutoff = 2; n_electron_states = 30; cycles = 2; coupling_scale = 1; kinetic = spectral; mode frequencies = (0.171, 0.285); Fock cutoffs = (2, 2).
```

The MultimodeQEDChain card: λ = 799.4 nm; orders = (3, 5); intensity = 1e+14 W/cm²; fock\_cutoff = 2; n\_electron\_states = 30; cycles = 2; coupling\_scale = 1; kinetic = spectral; mode frequencies = (0.171, 0.285); Fock cutoffs = (2, 2).

```python
from ultrafastq.qedhhg import ElectronGrid, ModelAtom, MultimodeQEDChain

viz.draw(MultimodeQEDChain(ModelAtom(ElectronGrid(80.0, 0.4)), orders=(3, 5), fock_cutoff=2,
                           n_electron_states=30, cycles=2.0))
```

- **Class:** `ultrafastq.qedhhg.mode_chain.MultimodeQEDChain`
- **In a setup:** a card only (it stands in no beam path)
- **Glyph:** `atom`
- **Drawn in:** [2.7](../_generated/notebooks/tutorials/02_quantum_hhg/07_mode_chain_mps.ipynb)

(gallery-card_maxwellblochmedium)=
### MaxwellBlochMedium

*media*

```{image} ../_generated/gallery/card_MaxwellBlochMedium.svg
:alt: The MaxwellBlochMedium card: atoms per slice = 200; n_slices = 40; gamma = 0.001; gamma_u = 1; gamma_r = gamma_u; gamma_l = 5; gamma_phi = 0; rho_uu0 = 1; rho_ll0 = 0; Γ₂ (linewidth: the coherence decays at Γ₂/2) = 6; Γ_r (radiative) = 1.
```

The MaxwellBlochMedium card: atoms per slice = 200; n\_slices = 40; gamma = 0.001; gamma\_u = 1; gamma\_r = gamma\_u; gamma\_l = 5; gamma\_phi = 0; rho\_uu0 = 1; rho\_ll0 = 0; Γ₂ (linewidth: the coherence decays at Γ₂/2) = 6; Γ\_r (radiative) = 1.

```python
from ultrafastq.propagation import MaxwellBlochMedium

viz.draw(MaxwellBlochMedium(atoms=200.0, gamma=0.001, gamma_u=1.0, gamma_l=5.0, n_slices=40))
```

- **Class:** `ultrafastq.propagation.maxwell_bloch.MaxwellBlochMedium`
- **In a setup:** takes quantum; gives same, quantum
- **Glyph:** `emitter_ensemble`
- **Drawn in:** [5.10](../_generated/notebooks/tutorials/05_propagation_and_decoherence/10_maxwell_bloch.ipynb)
