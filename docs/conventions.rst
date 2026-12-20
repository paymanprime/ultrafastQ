Conventions
===========

Units and quadratures
---------------------
* Atomic units throughout (``ħ = m_e = e = 1``); intensities are converted with
  ``utils.intensity_wcm2_to_E0_au`` (1 a.u. of intensity = 3.509×10¹⁶ W/cm²) and
  wavelengths with ``utils.wavelength_nm_to_omega_au``.
* Quadratures ``x = (a + a†)/√2``, ``p = i(a† − a)/√2``, so ``[x, p] = i`` and the
  vacuum variance is ½ in every quadrature.  Squeezing in dB is ``−10 log₁₀(2V)``.
* Multimode vectors are ordered ``(x₁, p₁, x₂, p₂, …)`` (interleaved, "xpxp");
  ``interop.to_convention`` converts to the block ordering and ``ħ = 2`` of
  Strawberry Fields, The Walrus and MrMustard.
* Covariance matrices ``Σ_ij = ½⟨{Δz_i, Δz_j}⟩``; a state is physical iff
  ``Σ + iΩ/2 ≥ 0`` with ``Ω = ⊕ [[0, 1], [−1, 0]]``; symplectic eigenvalues ≥ ½.
* Wigner functions are normalized to one; ``W(0) = −1/π`` for a single photon;
  the LCoG stores components relative to a real origin (displaced frame).
* Orientation of a Wigner function on a grid.  Every ``wigner(x, p)`` of the state
  cores takes the keyword ``indexing`` of ``numpy.meshgrid``: ``"xy"`` returns rows
  p and columns x, shape ``(len(p), len(x))``, the orientation ``matplotlib`` draws;
  ``"ij"`` returns rows x and columns p, shape ``(len(x), len(p))``.  The defaults
  differ between the cores: the Gaussian core (``states.GaussianState.wigner``,
  ``states.cat_state_wigner``) and the coherent-state superpositions of
  ``qed.conditioning`` return ``"xy"``; the non-Gaussian core (the ``wigner`` of
  ``nongaussian.SumOfGaussians``, of the polynomial and Edgeworth states, and its
  closed-form references), the Fock route of ``states.convert`` and
  ``qhhg.HarmonicState.wigner`` return ``"ij"``.  On a square grid the two are
  transposes of each other, so pass the same ``indexing`` to compare states of
  different cores, and to ``states.wigner_negativity``, which reads ``"xy"`` by
  default and refuses an array whose shape does not fit the grids.

Fields and the SFA
------------------
* Driver field ``E(t) = E₀ f(t) cos ωt``, vector potential ``A = −∫E dt``,
  ``U_p = E₀²/(4ω²)``, classical cutoff ``I_p + 3.17 U_p``.
* Lewenstein dipole with hydrogenic 1s matrix elements; depletion multiplies the
  dipole by the ADK survival amplitude.  The quantum-orbit engine uses the
  emitted-field phase ``Ωt − S`` on the damped saddle branch.
* Ensemble picture: intensity nodes (stratified quantiles of the driver's
  intensity distribution), amplitude nodes (complex Wigner samples) or waveform
  trajectories (temporal-mode sampling); mixture states weight nodes by their
  quadrature weights.

Statistics
----------
* Streaking traces store per-delay sample variances; the exact likelihood is the
  gamma law ``(n−1)s²/V ~ χ²_{n−1}``.  Certification uses null-referred
  (calibrated) tests; the delta-method z-test is a design estimate only.
* Provenance: results derived from preprint-only sources carry
  ``provisional = True`` and the arXiv identifier (``ultrafastq.provenance``).
