"""Analytic-limit tests for ultrafastq.qed (conditioning framework).

Anchors: coherent-state overlap law, displacement composition, cat-state
Wigner negativity, and the vanishing of entanglement entropy for product
states.
"""

import numpy as np

from ultrafastq.qed import (
    CoherentSuperposition,
    coherent_overlap,
    conditioned_cat,
    displacement_from_dipole,
    entangled_coherent_entropy,
    hhg_displacement,
)
from ultrafastq.states import wigner_negativity


class TestCoherentOverlaps:
    def test_overlap_law(self):
        """|⟨α|β⟩|² = exp(−|α−β|²) — the coherent-state overlap identity."""
        a, b = 1.0 + 2.0j, -0.5 + 0.7j
        ov = coherent_overlap(a, b)
        assert np.isclose(abs(ov) ** 2, np.exp(-abs(a - b) ** 2), rtol=1e-12)

    def test_self_overlap_unity(self):
        assert np.isclose(coherent_overlap(1.3j, 1.3j), 1.0)


class TestDisplacementPicture:
    def test_hhg_displacement_photon_number(self):
        """|α⟩ → |α + δα⟩: mean photon number is |α + δα|²."""
        st = hhg_displacement(3.0 + 0.0j, 0.2j)
        assert np.isclose(st.mean_photon_number(), abs(3.0 + 0.2j) ** 2,
                          rtol=1e-10)

    def test_displacement_from_monochromatic_dipole(self):
        """A dipole oscillating at ω displaces the ω mode but not 5ω.

        For d(t) = cos(ω t) over N full periods,
        ∫ d(t) e^{iΩt} dt = T_total/2 for Ω = ω and ≈ 0 for Ω = 5ω.
        """
        omega = 0.057
        T = 2 * np.pi / omega
        t = np.linspace(0.0, 20 * T, 40000)
        d = np.cos(omega * t)
        da_res = displacement_from_dipole(d, t, omega_mode=omega)
        da_off = displacement_from_dipole(d, t, omega_mode=5 * omega)
        assert np.isclose(abs(da_res), t[-1] / 2.0, rtol=1e-3)
        assert abs(da_off) < 1e-2 * abs(da_res)


class TestConditionedCat:
    grid = np.linspace(-10, 10, 401)

    def test_small_shift_gives_nonclassical_kitten(self):
        """Conditioning with small δα yields Wigner negativity (a 'kitten')."""
        st = conditioned_cat(alpha=4.0 + 0.0j, delta_alpha=0.35 + 0.2j)
        W = st.wigner(self.grid, self.grid)
        dx = self.grid[1] - self.grid[0]
        assert np.isclose(W.sum() * dx * dx, 1.0, atol=5e-3)
        assert wigner_negativity(W, self.grid, self.grid) > 0.02

    def test_conditioned_state_orthogonal_to_reference(self):
        """⟨α|ψ_cond⟩ = 0: conditioning removes the no-interaction branch."""
        alpha, da = 2.0 + 1.0j, 0.5 - 0.3j
        st = conditioned_cat(alpha, da)
        # overlap of |ψ⟩ = c1|α+δα⟩ + c2|α⟩ with ⟨α|
        ov = (st.coeffs[0] * coherent_overlap(alpha, alpha + da)
              + st.coeffs[1] * coherent_overlap(alpha, alpha))
        assert abs(ov) < 1e-12

    def test_large_shift_approaches_displaced_state(self):
        """|δα| ≫ 1: ⟨α|α+δα⟩ → 0, so the conditioned state → |α + δα⟩."""
        alpha, da = 1.0 + 0.0j, 6.0 + 0.0j
        st = conditioned_cat(alpha, da)
        assert np.isclose(st.mean_photon_number(), abs(alpha + da) ** 2,
                          rtol=1e-6)


class TestWignerOfSuperpositions:
    grid = np.linspace(-9, 9, 401)

    def test_single_coherent_state_gaussian(self):
        """One-component superposition = ordinary coherent-state Wigner."""
        a = 1.5 + 0.5j
        st = CoherentSuperposition([a], [1.0])
        W = st.wigner(self.grid, self.grid)
        dx = self.grid[1] - self.grid[0]
        assert np.isclose(W.sum() * dx * dx, 1.0, atol=1e-4)
        assert W.min() >= -1e-12  # Gaussian: no negativity
        # peak at (√2 Re α, √2 Im α)
        j, i = np.unravel_index(np.argmax(W), W.shape)
        assert np.isclose(self.grid[i], np.sqrt(2) * a.real, atol=0.06)
        assert np.isclose(self.grid[j], np.sqrt(2) * a.imag, atol=0.06)

    def test_even_cat_matches_closed_form_negativity(self):
        """Superposition-built cat has negative Wigner regions."""
        a = 2.2
        st = CoherentSuperposition([a, -a], [1.0, 1.0])
        W = st.wigner(self.grid, self.grid)
        dx = self.grid[1] - self.grid[0]
        assert np.isclose(W.sum() * dx * dx, 1.0, atol=1e-3)
        assert W.min() < -1e-3


class TestEntanglementEntropy:
    def test_product_state_zero_entropy(self):
        """ANALYTIC LIMIT: identical branches in either mode → S = 0."""
        # same amplitudes in mode A → product state
        s = entangled_coherent_entropy(2.0, 2.0, 1.0, -1.0)
        assert np.isclose(s, 0.0, atol=1e-10)
        # same amplitudes in mode B → product state
        s2 = entangled_coherent_entropy(1.0, -1.0, 3.0j, 3.0j)
        assert np.isclose(s2, 0.0, atol=1e-10)

    def test_orthogonal_branches_maximal_entropy(self):
        """Well-separated branches with equal weights → S → 1 bit."""
        s = entangled_coherent_entropy(4.0, -4.0, 4.0j, -4.0j)
        assert s > 0.999

    def test_entropy_grows_with_branch_separation(self):
        """S increases monotonically as the harmonic branches separate —
        the fundamental–harmonic entanglement buildup of Stammer et al."""
        seps = [0.2, 0.6, 1.2, 2.4]
        ents = [entangled_coherent_entropy(1.0, 1.0 + d, 0.5, 0.5 + d)
                for d in seps]
        assert all(e2 > e1 for e1, e2 in zip(ents, ents[1:]))
        assert ents[0] < 0.3 and ents[-1] > 0.9

    def test_entropy_bounded(self):
        """0 ≤ S ≤ 1 bit for any two-branch entangled coherent state."""
        rng = np.random.default_rng(7)
        for _ in range(25):
            z = rng.normal(size=8)
            s = entangled_coherent_entropy(
                z[0] + 1j * z[1], z[2] + 1j * z[3],
                z[4] + 1j * z[5], z[6] + 1j * z[7],
            )
            assert -1e-10 <= s <= 1.0 + 1e-10
