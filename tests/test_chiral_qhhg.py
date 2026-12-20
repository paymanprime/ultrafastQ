"""Anchors for chiral_qhhg (Rivera-Dean PRL 135, 013801 peer-reviewed; Stammer/Granados arXiv:2603.24377 preprint).

Forbidden geometry: vacuum fluctuations alone activate the classically
forbidden circular yield (enhancement > 1 at r = 0); enhancement grows
monotonically with orthogonal squeezing and fades toward the classical
floor as the driver brightens (fluctuations are relative). Witness:
mean-free breaking with Husimi variance sinh^2 r + 1 (vacuum floor 1).
Bicircular: v = 0 reproduces structured_light selection rules EXACTLY;
forbidden 3n leakage linear in the asymmetry variance; helicity
alternation preserved. Stokes: Var S1 = 2 nbar shot noise; squeezing
skew (e^{-2r}+1)/(e^{2r}+1); chirality flip inverts S3.
"""

import numpy as np

from ultrafastq.chiral_qhhg import (
    asymmetry_variance,
    bicircular_quantum_lines,
    forbidden_geometry_yield,
    polarization_husimi_ensemble,
    stokes_statistics,
    symmetry_breaking_witness,
)


class TestForbiddenGeometry:
    def test_vacuum_activation_and_squeezing_growth(self):
        rng = np.random.default_rng
        outs = [forbidden_geometry_yield(25.0, r_orth=r, rng=rng(1))
                for r in (0.0, 0.8, 1.5)]
        # vacuum fluctuations already activate the forbidden channel
        assert outs[0]["enhancement"] > 10.0
        # monotone growth with orthogonal squeezing (PRL headline)
        assert (outs[0]["enhancement"] < outs[1]["enhancement"]
                < outs[2]["enhancement"])
        assert outs[2]["enhancement"] / outs[0]["enhancement"] > 100.0
        # fluctuations pull |e| below the circular value 1
        assert outs[2]["mean_abs_ellipticity"] < \
            outs[0]["mean_abs_ellipticity"] < 1.0

    def test_classical_limit_brightness_fade(self):
        """Relative fluctuations shrink with brightness: the
        enhancement decays toward the classical floor as nbar grows."""
        rng = np.random.default_rng
        lns = [forbidden_geometry_yield(n, r_orth=1.0, rng=rng(2))
               ["log_enhancement"] for n in (25.0, 100.0, 400.0)]
        assert lns[0] > lns[1] > lns[2] > 0.0
        assert lns[2] < 0.1 * lns[0]


class TestWitness:
    def test_fluctuation_induced_mean_free(self):
        ens = polarization_husimi_ensemble(5.0, 0.0, r_minus=1.0,
                                           rng=np.random.default_rng(3))
        w = symmetry_breaking_witness(ens)
        assert w["fluctuation_induced"]
        assert abs(w["mean_breaking"]) < 0.05
        assert np.isclose(w["var_breaking"], np.sinh(1.0) ** 2 + 1.0,
                          rtol=0.03)

    def test_vacuum_floor(self):
        ens = polarization_husimi_ensemble(5.0, 0.0,
                                           rng=np.random.default_rng(4))
        w = symmetry_breaking_witness(ens)
        assert np.isclose(w["var_breaking"], 1.0, rtol=0.03)
        assert np.isclose(w["vacuum_floor"], 1.0)


class TestBicircular:
    def test_classical_regression_exact(self):
        """v = 0 reproduces the structured_light selection rules."""
        from ultrafastq.structured_light import bicircular_allowed_harmonics

        cl = bicircular_quantum_lines(16, 2, asym_variance=0.0)
        ref = bicircular_allowed_harmonics(16, r=2)
        nz = cl["orders"][cl["intensity"] > 0]
        assert np.array_equal(np.sort(nz), np.sort(ref["allowed"]))
        assert np.all(cl["intensity"][cl["forbidden_line"]] == 0.0)
        # helicity alternation preserved on the allowed lines and
        # values are genuinely +-1 (guards the dict-iteration trap)
        for q, h, i in zip(cl["orders"], cl["helicity"],
                           cl["intensity"]):
            if i > 0:
                assert h == int(ref["helicity"][int(q)])
                assert h in (-1, 1)

    def test_leakage_linear_in_variance(self):
        q1 = bicircular_quantum_lines(16, 2, asym_variance=0.01)
        q2 = bicircular_quantum_lines(16, 2, asym_variance=0.02)
        f1 = q1["intensity"][q1["forbidden_line"]]
        f2 = q2["intensity"][q2["forbidden_line"]]
        assert np.all(f1 > 0)
        assert np.allclose(f2, 2.0 * f1, rtol=1e-12)
        # forbidden lines are the 3n family for the omega-2omega scheme
        assert np.array_equal(q1["orders"][q1["forbidden_line"]],
                              [3, 6, 9, 12, 15])

    def test_odd_harmonic_noise_opens_no_line_of_omega_3omega(self):
        """Regression: for ratio 3 the 4n lines leaked although noise at omega and 3 omega (odd harmonics) keeps the
        half-period inversion; the opened lines are q = +-3 mod (r + 1)."""
        from ultrafastq.symmetry import dynamical_symmetry_group
        from ultrafastq.symmetry.noisy_chirality import (
            first_order_channel_dimension,
        )

        q3 = bicircular_quantum_lines(16, 3, asym_variance=0.1)
        assert not np.any(q3["forbidden_line"])
        assert np.all(q3["intensity"][q3["orders"] % 2 == 0] == 0.0)
        assert np.array_equal(q3["orders"][q3["intensity"] > 0],
                              [1, 3, 5, 7, 9, 11, 13, 15])
        q4 = bicircular_quantum_lines(16, 4, asym_variance=0.1)
        lines = q4["orders"][q4["forbidden_line"]]
        assert np.array_equal(lines, [2, 3, 7, 8, 12, 13])
        assert all(h == (1 if q % 5 == 3 else -1) for q, h in
                   zip(lines, q4["helicity"][q4["forbidden_line"]]))
        # the first-order selection rule of symmetry.noisy_chirality
        # (three-dimensional group, polarization orthogonal to each colour
        # as the fluctuating mode) opens the same lines in an achiral medium
        x, y = np.eye(3, dtype=complex)[:2]
        sp, sm = (x + 1j * y) / np.sqrt(2), (x - 1j * y) / np.sqrt(2)
        for r, steps in ((2, 12), (3, 12), (4, 10)):
            grp = dynamical_symmetry_group([(1, sp), (r, sm)], max_order=6,
                                           time_steps=steps)
            lines = bicircular_quantum_lines(12, r, asym_variance=0.1)
            dark = set(lines["orders"][lines["intensity"] == 0].tolist())
            for q in range(1, 13):
                dim = max(first_order_channel_dimension(grp, m_f, e_f, q)
                          for m_f, e_f in ((1, sm), (r, sp)))
                is_line = bool(lines["forbidden_line"][q - 1])
                assert (dim > 0) == (is_line or q not in dark), (r, q)

    def test_asymmetry_variance_helper(self):
        assert np.isclose(asymmetry_variance(100.0, 1.0),
                          (np.sinh(1.0) ** 2 + 0.5) / 100.0, rtol=1e-12)
        assert np.isclose(asymmetry_variance(50.0, 0.0), 0.01,
                          rtol=1e-12)  # vacuum floor 1/(2 nbar)


class TestStokes:
    def test_bright_circular_and_shot_noise(self):
        st = stokes_statistics(np.sqrt(100.0),
                               rng=np.random.default_rng(5))
        assert st["degree_circular"] > 0.95
        assert np.isclose(st["var_S1"], 200.0, rtol=0.03)   # 2 nbar
        assert np.isclose(st["var_S2"], 200.0, rtol=0.03)

    def test_squeezing_skews_stokes_noise(self):
        sq = stokes_statistics(np.sqrt(100.0), r_minus=0.8,
                               rng=np.random.default_rng(6))
        exact = (np.exp(-1.6) + 1.0) / (np.exp(1.6) + 1.0)
        assert np.isclose(sq["var_S1"] / sq["var_S2"], exact, rtol=0.06)

    def test_chirality_flip_inverts_s3(self):
        rng = np.random.default_rng
        plus = stokes_statistics(np.sqrt(100.0), 0.0, rng=rng(5))
        minus = stokes_statistics(0.0, np.sqrt(100.0), rng=rng(5))
        assert np.isclose(plus["mean_S3"], -minus["mean_S3"], rtol=5e-3)
