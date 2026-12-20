"""Analytic anchors for gaussian_multimode.

Williamson: thermal → ν = n̄+½ with S ≈ rotation; squeezed vacuum →
ν = ½; random-state reconstruction σ = S D Sᵀ with symplectic S.
Bloch–Messiah: reconstruction, passive → r = 0, squeezer recovery.
Entanglement: TMSV E_N = 2r/ln2, reduced entropy from ν = cosh2r/2,
loss consistency with propagation.two_mode_entanglement_after_loss.
Harmonics: include_cross=False reduces mode-by-mode EXACTLY to the
per-mode function; joint state pure; pair negativity > 0 with
cross terms; Theidel covariance → Schmidt analysis; TMSV cross-g² law.
Number covariance: displaced thermal light on a beam splitter with a phase
in one arm (a P-representable state, so Cov(n₁,n₂) is the classical
covariance of two quadratic forms of a real Gaussian vector — an exact
closed form that fixes the ordering of conjugates in the ᾱᾱ*m cross term)
and the Fock-space oracle on states with non-collinear displacement phases.
"""

import numpy as np
import pytest

from ultrafastq.gaussian_multimode import (
    MultimodeGaussianState,
    beamsplitter_symplectic,
    bloch_messiah,
    cross_g2,
    intensity_covariance,
    is_symplectic,
    joint_harmonic_state,
    phase_symplectic,
    squeezer_symplectic,
    two_mode_squeezer_symplectic,
    williamson,
)
from ultrafastq.states import GaussianState


def random_state(n, seed=0):
    rng = np.random.default_rng(seed)
    S = np.eye(2 * n)
    for _ in range(4):
        i, j = rng.integers(0, n, 2)
        if i != j:
            S = beamsplitter_symplectic(n, i, j, rng.uniform(0, np.pi)) @ S
        S = squeezer_symplectic(rng.uniform(-0.8, 0.8, n),
                                rng.uniform(0, np.pi, n)) @ S
    nth = rng.uniform(0.0, 1.5, n)
    cov0 = np.diag(np.repeat(nth + 0.5, 2))
    return MultimodeGaussianState(np.zeros(2 * n), S @ cov0 @ S.T), S


class TestCore:
    def test_symplectic_builders(self):
        for S in (beamsplitter_symplectic(3, 0, 2, 0.7),
                  squeezer_symplectic([0.5, -0.3, 0.9]),
                  phase_symplectic([0.3, 1.1]),
                  two_mode_squeezer_symplectic(2, 0, 1, 0.8)):
            assert is_symplectic(S)

    def test_photon_numbers_and_purity(self):
        st = MultimodeGaussianState.from_single_modes(
            [GaussianState.squeezed_vacuum(0.6),
             GaussianState.vacuum().displaced(2.0 + 1.0j)])
        n = st.mean_photon_numbers()
        assert np.isclose(n[0], np.sinh(0.6) ** 2, rtol=1e-12)
        assert np.isclose(n[1], 5.0, rtol=1e-12)
        assert np.isclose(st.purity, 1.0, rtol=1e-10)

    def test_loss_matches_single_mode_channel(self):
        """Multimode per-mode loss equals propagation.absorption_channel."""
        from ultrafastq.propagation import absorption_channel

        st = MultimodeGaussianState.from_single_modes(
            [GaussianState.squeezed_vacuum(1.0)])
        lossy = st.loss([0.6]).reduced_single(0)
        ref = absorption_channel(GaussianState.squeezed_vacuum(1.0), 0.6)
        assert np.allclose(lossy.cov, ref.cov, atol=1e-12)


class TestWilliamson:
    def test_thermal_and_squeezed_eigenvalues(self):
        th = MultimodeGaussianState(
            np.zeros(4), np.diag([1.7, 1.7, 0.9, 0.9]))
        nus = th.symplectic_eigenvalues()
        assert np.allclose(sorted(nus), [0.9, 1.7])
        sq = MultimodeGaussianState.from_single_modes(
            [GaussianState.squeezed_vacuum(1.2)])
        assert np.isclose(sq.symplectic_eigenvalues()[0], 0.5, atol=1e-10)

    def test_reconstruction_random(self):
        st, _ = random_state(3, seed=5)
        S, D = williamson(st.cov)
        assert is_symplectic(S, tol=1e-7)
        assert np.allclose(S @ D @ S.T, st.cov, atol=1e-8)
        assert np.all(np.diag(D)[::2] >= 0.5 - 1e-9)
        assert st.is_physical()


class TestBlochMessiah:
    def test_reconstruction_and_factors(self):
        _, S = random_state(3, seed=7)
        O1, D, O2 = bloch_messiah(S)
        assert np.allclose(O1 @ D @ O2, S, atol=1e-7)
        for O in (O1, O2):
            assert is_symplectic(O, tol=1e-7)
            assert np.allclose(O @ O.T, np.eye(6), atol=1e-7)

    @staticmethod
    def _assert_decomposition(S, r_expected):
        """O1 and O2 orthogonal and symplectic, D = diag(e^r, e^-r, ...) with
        the expected squeezing parameters, and O1 D O2 = S."""
        n = S.shape[0] // 2
        O1, D, O2 = bloch_messiah(S)
        assert np.allclose(O1 @ D @ O2, S, atol=1e-10 * max(1.0, np.abs(S).max()))
        for O in (O1, O2):
            assert is_symplectic(O, tol=1e-9)
            assert np.allclose(O @ O.T, np.eye(2 * n), atol=1e-10)
            assert np.linalg.matrix_rank(O) == 2 * n
        assert np.allclose(D, np.diag(np.diag(D)))
        assert np.allclose(np.diag(D)[::2] * np.diag(D)[1::2], 1.0, atol=1e-12)
        rs = np.log(np.diag(D)[::2])
        assert np.allclose(rs, np.sort(np.abs(r_expected))[::-1], atol=1e-9)

    def test_passive_gives_zero_squeezing(self):
        S = beamsplitter_symplectic(2, 0, 1, 0.6) @ phase_symplectic(
            [0.4, 1.2])
        O1, D, O2 = bloch_messiah(S)
        assert np.allclose(np.diag(D), 1.0, atol=1e-9)

    def test_passive_matrices_are_reconstructed(self):
        """A passive transformation has no squeezed plane: every singular
        value is one, and the factors still reproduce it."""
        self._assert_decomposition(np.eye(4), [0, 0])
        self._assert_decomposition(np.eye(6), [0, 0, 0])
        self._assert_decomposition(phase_symplectic([0.3, 1.1]), [0, 0])
        self._assert_decomposition(beamsplitter_symplectic(2, 0, 1, 0.6) @ phase_symplectic([0.4, 1.2]), [0, 0])
        rng = np.random.default_rng(3)
        for n in (2, 3, 5):
            for _ in range(40):
                S = np.eye(2 * n)
                for _ in range(2 * n):
                    i, j = rng.choice(n, 2, replace=False)
                    S = beamsplitter_symplectic(n, i, j, rng.uniform(0, np.pi)) @ phase_symplectic(
                        rng.uniform(0, 2 * np.pi, n)) @ S
                self._assert_decomposition(S, np.zeros(n))

    def test_partly_idle_matrices_are_reconstructed(self):
        """Unsqueezed modes beside squeezed ones: the singular space of one
        holds several planes and their partners."""
        self._assert_decomposition(squeezer_symplectic([0.7, 0.0, 0.0]), [0.7, 0, 0])
        self._assert_decomposition(squeezer_symplectic([0.0, 0.0, 0.0, -0.4]), [0.4, 0, 0, 0])
        self._assert_decomposition(two_mode_squeezer_symplectic(4, 1, 2, 0.8), [0.8, 0.8, 0, 0])
        rng = np.random.default_rng(11)
        for _ in range(40):
            n = 5
            passive = []
            for _ in range(2):
                O = np.eye(2 * n)
                for _ in range(2 * n):
                    i, j = rng.choice(n, 2, replace=False)
                    O = beamsplitter_symplectic(n, i, j, rng.uniform(0, np.pi)) @ phase_symplectic(
                        rng.uniform(0, 2 * np.pi, n)) @ O
                passive.append(O)
            r = np.array([1.3, 0.4, 0.0, 0.0, 0.0])
            S = passive[0] @ squeezer_symplectic(r) @ passive[1]
            self._assert_decomposition(S, r)

    def test_twin_beams_and_large_squeezing_are_reconstructed(self):
        self._assert_decomposition(two_mode_squeezer_symplectic(2, 0, 1, 0.8), [0.8, 0.8])
        self._assert_decomposition(squeezer_symplectic([6.0, 1e-7, 0.0]), [6.0, 1e-7, 0.0])
        S = beamsplitter_symplectic(3, 0, 2, 0.9) @ squeezer_symplectic([10.0, 2.0, 0.0]) @ beamsplitter_symplectic(
            3, 1, 2, 0.4)
        O1, D, O2 = bloch_messiah(S)
        assert np.allclose(O1 @ D @ O2, S, rtol=1e-9, atol=1e-9 * np.abs(S).max())
        assert np.allclose(np.log(np.diag(D)[::2]), [10.0, 2.0, 0.0], atol=1e-7)

    def test_a_matrix_that_is_not_symplectic_is_refused(self):
        with pytest.raises(ValueError):
            bloch_messiah(np.diag([2.0, 2.0, 1.0, 1.0]))
        with pytest.raises(ValueError):
            bloch_messiah(np.array([[1.0, 0.3], [0.0, 1.2]]))

    def test_squeezer_recovery(self):
        S = squeezer_symplectic([0.8, 0.3])
        O1, D, O2 = bloch_messiah(S)
        rs = np.sort(np.log(np.diag(D)[::2]))
        # eigenvalue pairing returns |r|; recover the two magnitudes
        assert np.allclose(np.sort(np.abs(rs)), [0.3, 0.8], atol=1e-9)


class TestEntanglement:
    def test_tmsv_log_negativity_exact(self):
        r = 0.9
        st = MultimodeGaussianState.two_mode_squeezed(r)
        assert np.isclose(st.log_negativity([0]), 2 * r / np.log(2),
                          rtol=1e-10)
        vac = MultimodeGaussianState.vacuum(2)
        assert vac.log_negativity([0]) == 0.0

    def test_tmsv_entropy_and_reduced_thermal(self):
        r = 0.7
        st = MultimodeGaussianState.two_mode_squeezed(r)
        nu = st.reduced([0]).symplectic_eigenvalues()[0]
        assert np.isclose(nu, np.cosh(2 * r) / 2, rtol=1e-10)
        nbar = np.sinh(r) ** 2
        S_th = ((nbar + 1) * np.log2(nbar + 1) - nbar * np.log2(nbar))
        assert np.isclose(st.entanglement_entropy([0]), S_th, rtol=1e-9)
        assert st.entanglement_entropy([0, 1]) == pytest.approx(0.0,
                                                                abs=1e-9)

    def test_loss_consistency_with_propagation_formula(self):
        """Symmetric loss on TMSV: multimode E_N equals the closed-form
        propagation.two_mode_entanglement_after_loss."""
        from ultrafastq.propagation import two_mode_entanglement_after_loss

        r, eta = 0.8, 0.55
        st = MultimodeGaussianState.two_mode_squeezed(r).loss([eta, eta])
        ref = two_mode_entanglement_after_loss(r, eta)
        assert np.isclose(st.log_negativity([0]), ref["log_negativity"],
                          rtol=1e-9)


class TestJointHarmonics:
    omega = 0.057

    def _dipole(self):
        t = np.linspace(0, 15 * 2 * np.pi / self.omega, 30000)
        d = (np.sin(np.pi * t / t[-1]) ** 2
             * (np.cos(self.omega * t) + 0.08 * np.cos(3 * self.omega * t)
                + 0.03 * np.cos(5 * self.omega * t)))
        return d, t

    def test_no_cross_reduces_to_the_per_mode_function(self):
        """include_cross=False: each reduced mode equals the
        per-mode harmonic_mode_squeezing state exactly."""
        from ultrafastq.theory import harmonic_mode_squeezing

        d, t = self._dipole()
        ws = [self.omega, 3 * self.omega, 5 * self.omega]
        joint = joint_harmonic_state(d, t, ws, coupling=1e-4,
                                     include_cross=False)
        per_mode = harmonic_mode_squeezing(d, t, ws, coupling=1e-4)
        for k, st in enumerate(per_mode):
            red = joint.reduced_single(k)
            assert np.allclose(red.mean, st.mean, atol=1e-9)
            assert np.allclose(red.cov, st.cov, atol=1e-9)

    def test_joint_state_pure_and_pair_entangled(self):
        d, t = self._dipole()
        ws = [self.omega, 3 * self.omega, 5 * self.omega]
        joint = joint_harmonic_state(d, t, ws, coupling=1.2e-4)
        assert np.allclose(joint.symplectic_eigenvalues(), 0.5, atol=1e-8)
        EN_01 = joint.log_negativity([0])
        assert EN_01 > 0.0
        # cross correlations scale with g^2: quartering g -> ~1/16 in EN
        weak = joint_harmonic_state(d, t, ws, coupling=0.3e-4)
        assert weak.log_negativity([0]) < 0.2 * EN_01

    def test_theidel_covariance_to_schmidt(self):
        """The intensity covariance of the rank-one comb feeds the
        existing Schmidt analysis: a single squeezed supermode →
        Schmidt number near 1."""
        from ultrafastq.expdesign import schmidt_mode_decomposition

        d, t = self._dipole()
        ws = [self.omega, 3 * self.omega, 5 * self.omega]
        joint = joint_harmonic_state(d, t, ws, coupling=1.5e-4)
        C_raw = intensity_covariance(joint)
        assert np.allclose(C_raw, C_raw.T, atol=1e-12)
        # raw covariance: the Poissonian floor dominates the diagonal ->
        # channels look independent (K ~ N); the supermode structure
        # lives in the EXCESS covariance, as extracted experimentally
        out_raw = schmidt_mode_decomposition(C_raw + 1e-30 * np.eye(3))
        assert out_raw["schmidt_number"] > 2.5
        C_ex = intensity_covariance(joint, subtract_shot_noise=True)
        out = schmidt_mode_decomposition(C_ex + 1e-30 * np.eye(3))
        assert out["schmidt_number"] < 1.6

    def test_tmsv_cross_g2_law(self):
        """TMSV: g²_cross = 2 + 1/sinh²r, autos thermal (g² = 2),
        Cauchy–Schwarz violated."""
        r = 0.8
        st = MultimodeGaussianState.two_mode_squeezed(r)
        out = cross_g2(st, 0, 1)
        nbar = np.sinh(r) ** 2
        assert np.isclose(out["g2_cross"], 2.0 + 1.0 / nbar, rtol=1e-9)
        assert np.isclose(out["g2_auto_i"], 2.0, rtol=1e-9)
        assert out["cs_violated"]

    def test_variance_anchors_coherent_thermal(self):
        """Var n: coherent = n̄ (shot noise), thermal = n̄² + n̄."""
        coh = MultimodeGaussianState.vacuum(1).displace([2.0])
        C = intensity_covariance(coh)
        assert np.isclose(C[0, 0], 4.0, rtol=1e-10)
        th = MultimodeGaussianState(np.zeros(2), np.diag([1.5, 1.5]))
        nbar = 1.0
        Cth = intensity_covariance(th)
        assert np.isclose(Cth[0, 0], nbar**2 + nbar, rtol=1e-10)



class TestNumberCovariance:
    """Off-diagonal Cov(n_i, n_j) of displaced states: the ordering of the
    conjugates in ``2Re[ᾱᵢᾱⱼ*mᵢⱼ]`` is invisible on the diagonal and on any
    state whose displacement phases are collinear, so both anchors below
    use non-collinear phases and a complex ⟨δaᵢ†δaⱼ⟩."""

    @staticmethod
    def _mixture_cross_covariance(S, d, nbar):
        """Exact Cov(n₁, n₂) of the coherent-state mixture ∫P(c)|β(c)⟩⟨β(c)| d²c
        obtained by sending thermal light (P(c) = e^{−|c|²/n̄}/πn̄) through the
        symplectic S and the displacement d: β(c) = [(Sμ(c) + d)_x + i(·)_p]/√2
        with μ(c) = √2(Re c, Im c, 0, 0) is linear in g = (Re c, Im c) ~
        N(0, n̄/2·1), so |βᵢ|² = gᵀAᵢg + bᵢᵀg + kᵢ and, for i ≠ j (no
        commutator term), Cov = 2 tr(A₁ΣA₂Σ) + b₁ᵀΣb₂ (Isserlis)."""
        Sig = 0.5 * nbar * np.eye(2)
        # linear map g -> (x1, p1, x2, p2): columns are S applied to √2 ê_x, √2 ê_p of mode 0
        L = S[:, :2] * np.sqrt(2.0)
        A, b = [], []
        for i in range(2):
            rows = L[2 * i:2 * i + 2, :]                    # (x_i, p_i) as functions of g
            off = d[2 * i:2 * i + 2]
            A.append(0.5 * rows.T @ rows)                  # |β_i|² = ½(x_i² + p_i²)
            b.append(rows.T @ off)                        # cross term ½·2·(off·rows g)
        return 2.0 * np.trace(A[0] @ Sig @ A[1] @ Sig) + b[0] @ Sig @ b[1]

    @pytest.mark.parametrize("seed", [0, 1, 2, 3])
    def test_thermal_beamsplitter_phase_closed_form(self, seed):
        rng = np.random.default_rng(seed)
        nbar, th_bs, th = rng.uniform(0.5, 3.0), rng.uniform(0.3, 1.2), rng.uniform(0.2, 2.9)
        S = phase_symplectic([0.0, th]) @ beamsplitter_symplectic(2, 0, 1, th_bs)
        al = 0.9 * (rng.normal(size=2) + 1j * rng.normal(size=2))
        thermal = MultimodeGaussianState(np.zeros(4), np.diag([nbar + 0.5] * 2 + [0.5] * 2))
        st = thermal.apply_symplectic(S).displace(al)
        exact = self._mixture_cross_covariance(S, st.mean, nbar)
        C = intensity_covariance(st)
        assert np.isclose(C[0, 1], exact, rtol=1e-12, atol=1e-13)
        assert np.isclose(C[1, 0], exact, rtol=1e-12, atol=1e-13)
        # the anchor discriminates: with the conjugates of the m term interchanged
        # the cross term changes by −4 Im(ᾱ₁*ᾱ₂) Im(m₁₂), which is O(n̄|α|²) here
        from ultrafastq.gaussian_multimode.harmonics import _complex_moments
        alph, m, _ = _complex_moments(st)
        swapped = C[0, 1] + 2.0 * np.real(np.conj(alph[0]) * alph[1] * m[0, 1]) \
            - 2.0 * np.real(alph[0] * np.conj(alph[1]) * m[0, 1])
        assert abs(swapped - exact) > 1e-3
        # the diagonal is the classical variance plus shot noise n̄ᵢ (coherent mixture: Var = Var_cl + ⟨n⟩)
        L = S[:, :2] * np.sqrt(2.0)
        Sig = 0.5 * nbar * np.eye(2)
        for i in range(2):
            rows = L[2 * i:2 * i + 2, :]
            A = 0.5 * rows.T @ rows
            b = rows.T @ st.mean[2 * i:2 * i + 2]
            var_cl = 2.0 * np.trace(A @ Sig @ A @ Sig) + b @ Sig @ b
            assert np.isclose(C[i, i], var_cl + st.mean_photon_numbers()[i], rtol=1e-12)

    @pytest.mark.parametrize("seed", [0, 1, 2])
    def test_matches_quadrature_isserlis_route(self, seed):
        """⟨n_i n_j⟩ from the fourth quadrature moments (mixture._gaussian_nn,
        Isserlis on x, p directly) versus the normally ordered formula of
        intensity_covariance, on displaced squeezed states with non-collinear
        phases and complex ⟨δa_i†δa_j⟩: two routes that share only the state."""
        from ultrafastq.gaussian_multimode.mixture import _gaussian_nn
        rng = np.random.default_rng(seed)
        S = squeezer_symplectic(rng.uniform(0.1, 0.6, 2), rng.uniform(0, np.pi, 2))
        S = phase_symplectic([0.0, rng.uniform(0, 2 * np.pi)]) @ beamsplitter_symplectic(2, 0, 1, rng.uniform(0.3, 1.2)) @ S
        st = MultimodeGaussianState.vacuum(2).apply_symplectic(S).displace(
            0.9 * (rng.normal(size=2) + 1j * rng.normal(size=2)))
        nb = st.mean_photon_numbers()
        C = intensity_covariance(st)
        assert np.isclose(C[0, 1], _gaussian_nn(st, 0, 1) - nb[0] * nb[1], rtol=1e-11, atol=1e-13)
        assert np.isclose(C[0, 0], _gaussian_nn(st, 0, 0) - nb[0] ** 2, rtol=1e-11, atol=1e-13)

    def test_matches_fock_space_oracle(self):
        pytest.importorskip("qutip")
        from ultrafastq.benchmarks import number_covariance_fock_oracle
        from ultrafastq.gaussian_multimode.harmonics import _complex_moments
        for seed in (1, 2, 3):
            o = number_covariance_fock_oracle(seed=seed, n_max=18)
            st = MultimodeGaussianState(o["mean"], o["cov"])
            assert abs(o["truncation_mass"]) < 1e-3
            C = intensity_covariance(st)
            assert np.allclose(C, o["cov_n"], atol=2e-4), seed
            alph, m, _ = _complex_moments(st)
            assert abs(np.imag(np.conj(alph[0]) * alph[1] * m[0, 1])) > 1e-4   # the ordering is visible here
            swapped = C[0, 1] - 2.0 * np.real(alph[0] * np.conj(alph[1]) * m[0, 1]) \
                + 2.0 * np.real(np.conj(alph[0]) * alph[1] * m[0, 1])
            assert abs(swapped - o["cov_n"][0, 1]) > 1e-3, seed


def test_the_symplectic_guard_is_relative_to_the_size_of_the_matrix():
    """A two-mode squeezer at r = 10 (entries ~1e4; the round-off of SΩSᵀ ~2e-8) is accepted and propagates the state
    exactly, and a matrix off by 1e-6 is refused."""
    S = two_mode_squeezer_symplectic(2, 0, 1, -10.0)
    st = MultimodeGaussianState.vacuum(2).apply_symplectic(S)
    assert np.array_equal(st.cov, S @ MultimodeGaussianState.vacuum(2).cov @ S.T)
    bad = np.eye(4)
    bad[0, 0] = 1.0 + 1e-6
    with pytest.raises(ValueError, match="not symplectic"):
        MultimodeGaussianState.vacuum(2).apply_symplectic(bad)


class TestRankOneAnsatzDomain:
    """Before, a unit fundamental dipole over eight cycles returned 4.2e3 photons at g = 0.01 and 2.5e37 at g = 0.03
    without a warning."""
    omega = 0.057

    def _dipole(self, harmonics=(1,)):
        t = np.linspace(0, 8 * 2 * np.pi / self.omega, 4001)
        env = np.sin(np.pi * t / t[-1]) ** 2
        return env * sum(np.cos(q * self.omega * t) for q in harmonics), t

    def _I(self, d, t, q):
        return np.trapezoid(d * np.exp(1j * q * self.omega * t), t)

    def test_refuses_above_the_bound_and_names_the_kernel_route(self):
        d, t = self._dipole()
        ws = [self.omega, 3 * self.omega]
        I1 = abs(self._I(d, t, 1))
        assert np.all(np.isfinite(joint_harmonic_state(d, t, ws, coupling=1e-3).cov))      # r = 0.049
        for g in (1e-2, 3e-2):                                                             # r = 4.9 and 44
            with pytest.raises(ValueError, match="max_pair_amplitude") as exc:
                joint_harmonic_state(d, t, ws, coupling=g)
            assert "joint_harmonic_state_from_kernel" in str(exc.value)
        edge = joint_harmonic_state(d, t, ws, coupling=0.99 / I1)                          # r = 0.98: accepted
        assert np.all(np.isfinite(edge.cov)) and np.allclose(edge.symplectic_eigenvalues(), 0.5, atol=1e-9)
        with pytest.raises(ValueError, match="max_pair_amplitude"):
            joint_harmonic_state(d, t, ws, coupling=1.01 / I1)                             # r = 1.02: refused

    def test_a_raised_bound_gives_the_exact_squeezed_photon_number(self):
        """The bound is a domain statement, not a numerical limit: with max_pair_amplitude raised, the state is the
        exact squeezed displaced state of the ansatz, n = r + sinh^2 r on the fundamental (the 3w mode is not driven)."""
        d, t = self._dipole()
        st = joint_harmonic_state(d, t, [self.omega, 3 * self.omega], coupling=1e-2, max_pair_amplitude=10.0)
        r = (1e-2 * abs(self._I(d, t, 1))) ** 2
        assert 4.0 < r < 6.0
        assert np.isclose(st.mean_photon_numbers()[0], r + np.sinh(r) ** 2, rtol=1e-6)

    def test_without_cross_terms_the_bound_is_per_mode(self):
        """include_cross=False reduces to independent single-mode squeezers, so the pair amplitude is the largest
        |g I_q|^2, the bound of theory.harmonic_mode_squeezing, rather than the sum."""
        d, t = self._dipole(harmonics=(1, 3))
        ws = [self.omega, 3 * self.omega]
        g = np.sqrt(0.6) / abs(self._I(d, t, 1))                                             # |g I_q|^2 = 0.6 each
        with pytest.raises(ValueError, match="max_pair_amplitude"):
            joint_harmonic_state(d, t, ws, coupling=g)                                     # sum 1.2
        st = joint_harmonic_state(d, t, ws, coupling=g, include_cross=False)
        assert np.all(np.isfinite(st.cov))

    def test_refuses_non_finite_input_and_covariance(self):
        d, t = self._dipole()
        bad = d.copy()
        bad[100] = np.nan
        with pytest.raises(ValueError, match="not finite"):
            joint_harmonic_state(bad, t, [self.omega], coupling=1e-4)
        with np.errstate(over="ignore", invalid="ignore"), pytest.raises(ValueError, match="covariance is not finite"):
            joint_harmonic_state(d, t, [self.omega], coupling=0.1, max_pair_amplitude=np.inf)   # r = 486

    def test_the_per_mode_function_has_the_same_bound_and_no_cap(self):
        """theory.harmonic_mode_squeezing: r_q = |g I_q|^2 above max_pair_amplitude raises ValueError; before, r was
        silently capped at 3, so a mode at r = 4 got 100 squeezed photons instead of 745."""
        from ultrafastq.theory import harmonic_mode_squeezing

        d, t = self._dipole()
        I1 = abs(self._I(d, t, 1))
        with pytest.raises(ValueError, match="max_pair_amplitude"):
            harmonic_mode_squeezing(d, t, [self.omega], coupling=1e-2)
        st = harmonic_mode_squeezing(d, t, [self.omega], coupling=2.0 / I1, max_pair_amplitude=5.0)[0]   # r = 4
        assert np.isclose(st.mean_photon_number, 4.0 + np.sinh(4.0) ** 2, rtol=1e-9)
