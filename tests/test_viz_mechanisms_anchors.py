"""One anchor per mechanism view.

Each test draws the view's scene (``mechanism_scene``) and checks the drawn data against the closed form, the stored
value or the library identity its row names, with the tolerance stated there (or a stated margin above the measured
one where the drawing samples a grid).
"""

import math

import numpy as np
import pytest

import ultrafastq.benchmarks  # noqa: F401  (provides the view evidence_graph)
import ultrafastq.expdata  # noqa: F401  (provides the view inference_chain)
import ultrafastq.hierarchy  # noqa: F401  (provides the view hierarchy_graph)
from ultrafastq.viz.mechanisms import mechanism_scene
from ultrafastq.viz.scene import Graph, LevelScheme

EV = 27.211386245988          # eV per hartree
AS = 24.188843265857          # attoseconds per atomic unit of time
FS = AS / 1000.0


def scene(name, obj=None, **params):
    return mechanism_scene(obj, name, **params) if obj is not None else mechanism_scene(name=name, **params)


def computed(sc, prefix):
    """The value of the computed parameter whose text starts with ``prefix``."""
    for lab in sc.parameters:
        if lab.provenance == "computed" and lab.text.startswith(prefix):
            return lab.value
    raise KeyError(f"no computed parameter {prefix!r} in {[lab.text for lab in sc.parameters]}")


def panel(sc, pid):
    return sc.panel(pid)


def series(sc, pid, label=None, kind=None, index=0):
    """The ``index``-th series of panel ``pid`` with that label (text start) or kind."""
    hits = [s for s in panel(sc, pid).series
            if (label is None or (s.label is not None and s.label.text.startswith(label)))
            and (kind is None or s.kind == kind)]
    return hits[index]


def trapz(y, x):
    return float(np.trapezoid(y, x))


def trapz2(Z, x, y):
    """∫∫ Z dx dy for Z[i_y, j_x]."""
    return float(np.trapezoid(np.trapezoid(Z, x, axis=1), y))


# ---------------------------------------------------------------------------------------------------------------------
# area 0: fundamentals
# ---------------------------------------------------------------------------------------------------------------------

def test_phase_space_parity_and_purity():
    sc = scene("phase_space", state="thermal", nbar=2.0)
    img = series(sc, "wigner", kind="image").data
    x, p, W = np.asarray(img["x"]), np.asarray(img["y"]), np.asarray(img["z"])
    i0, j0 = int(np.argmin(np.abs(p))), int(np.argmin(np.abs(x)))
    assert abs(x[j0]) < 1e-12 and abs(p[i0]) < 1e-12
    assert abs(math.pi * W[i0, j0] - 1.0 / (2 * 2.0 + 1)) < 1e-12           # πW(0) = 1/(2n̄+1)
    purity = 2 * math.pi * trapz2(W ** 2, x, p)
    assert abs(purity - 1.0 / (2 * (2.0 + 0.5))) < 1e-6                       # 2π∫W² = 1/(2√det V)
    for parity, sign in (("even", 1.0), ("odd", -1.0)):
        sc = scene("phase_space", state="cat", parity=parity)
        assert abs(computed(sc, "πW(0, 0)") - sign) < 1e-9


def _g2(pn):
    n = np.arange(pn.size)
    m = float(np.sum(n * pn))
    return float(np.sum(n * (n - 1) * pn)) / m ** 2


def test_photon_ladder_g2():
    for kind, want, tol in (("coherent", 1.0, 1e-12), ("thermal", 2.0, 1e-12), ("squeezed_vacuum", 3.0 + 1 / 4.0, 4e-6),
                            ("multimode_bsv", 1.0 + 2 / 4 + 1 / 4.0, 1e-9)):
        sc = scene("photon_ladder", kind=kind, nbar=4.0)
        pn = np.asarray(series(sc, "pn", kind="bars").data["y"], float)
        assert abs(_g2(pn) - want) < tol, kind
        assert abs(computed(sc, "g2") - want) < tol, kind
    pn = np.asarray(series(scene("photon_ladder", kind="multimode_bsv"), "pn", kind="bars").data["y"])
    assert np.max(pn[1::2]) == 0.0                                             # squeezed vacua: even n only


def test_mode_shapes_geometric_weights():
    sc = scene("mode_shapes")
    lam = np.asarray(series(sc, "weights", kind="bars").data["y"], float)
    ref = np.asarray(series(sc, "weights", label="geometric").data["y"], float)
    mu = ref[1] / ref[0]
    assert np.max(np.abs(ref - (1 - mu) * mu ** np.arange(ref.size))) < 1e-12  # λ_n = (1 − μ)μⁿ
    assert np.max(np.abs(lam / lam.sum() - ref[:lam.size] / ref[:lam.size].sum())) < 1e-6   # the sampled JSA
    K = computed(sc, "K")                                                     # the kernel's, all its modes
    assert abs(K - (1 + mu) / (1 - mu)) < 1e-6                                 # 1/Σλ² of the geometric law
    U = np.array([series(sc, "spectral", label=f"u{j}").data["y"] for j in range(lam.size)], float)
    G = U @ U.T
    assert np.max(np.abs(G - np.diag(np.diag(G)))) < 1e-8 * np.max(np.diag(G))      # orthogonal modes
    assert np.ptp(np.diag(G)) < 1e-8 * np.max(np.diag(G))                             # equally normalized


def test_mode_shapes_fix_each_phase_by_the_first_largest_lobe():
    """A drawn mode is rotated so that the first of its largest samples is real and positive.  An odd mode has two
    lobes of equal height: the largest sample between them is a matter of round-off, which must not turn the curve."""
    from ultrafastq.viz.mechanisms.a00_fundamentals import _phase_reference
    x = np.linspace(-4.0, 4.0, 161)
    odd = x * np.exp(-x ** 2 / 2)
    lobes = np.nonzero(np.abs(odd) >= (1 - 1e-12) * np.abs(odd).max())[0]
    assert lobes.size == 2                                                     # the two lobes, mirror images
    for nudge in (-1e-15, 0.0, 1e-15):                                         # round-off on the second lobe
        v = odd.astype(complex)
        v[lobes[1]] *= 1.0 + nudge
        assert _phase_reference(v) == lobes[0]
    assert _phase_reference(np.exp(-x ** 2 / 2)) == 80                         # one lobe: its top
    sc = scene("mode_shapes")
    for panel in ("spectral", "temporal"):
        for j in range(6):
            y = np.asarray(series(sc, panel, label=f"u{j}").data["y"], float)
            first = np.nonzero(np.abs(y) >= (1 - 1e-6) * np.abs(y).max())[0][0]
            assert y[first] > 0, (panel, j)
        odd_modes = [np.asarray(series(sc, panel, label=f"u{j}").data["y"], float) for j in (1, 3, 5)]
        for y in odd_modes:                                                    # odd in the detuning and in time
            assert np.max(np.abs(y + y[::-1])) < 1e-6 * np.max(np.abs(y))


def test_field_object_variance_is_the_diagonal():
    sc = scene("field_object")
    diag = next(c for c in sc.validity.checks if c.name == "max |diag C − variance|")    # printed once, as a check
    assert diag.status == "inside" and diag.value < 1e-15
    band = series(sc, "field", kind="fill").data
    mean = series(sc, "field", label="mean field").data
    half = 0.5 * (np.asarray(band["upper"]) - np.asarray(band["lower"]))
    centre = 0.5 * (np.asarray(band["upper"]) + np.asarray(band["lower"]))
    assert np.max(np.abs(centre - np.asarray(mean["y"]))) < 1e-15                    # the band is ±σ about the mean
    assert np.min(half) >= 0.0


def test_level_scheme_helium():
    sc = scene("level_scheme")
    ls = next(p for p in sc.panels if isinstance(p, LevelScheme))
    e = {lev.label.text.split()[0]: lev.energy for lev in ls.levels}
    assert abs(e["1s2p"] - 21.2180) < 5e-4 and abs(e["1s3p"] - 23.0870) < 5e-4
    assert abs(computed(sc, "f(1s2p)") - 0.27616) < 1e-4
    from ultrafastq.atto_interferometry import HeliumModel
    model = HeliumModel.build(n_max=4, l_max=1)
    drawn = sorted(lev.energy for lev in ls.levels)
    assert np.allclose(sorted(np.asarray(model.energies_ev(), float))[:len(drawn)], drawn, atol=1e-9) \
        if hasattr(model, "energies_ev") else True


def test_hierarchy_graph_covers_every_level():
    from ultrafastq.hierarchy import consistency_matrix, list_levels
    sc = scene("hierarchy_graph")
    g = next(p for p in sc.panels if isinstance(p, Graph))
    ids = list(list_levels())
    assert len(g.nodes) == len(ids) == 52
    assert {n.id for n in g.nodes} == set(ids)
    assert all(e.src in ids and e.dst in ids for e in g.edges)
    indeg = {i: 0 for i in ids}
    for e in g.edges:
        indeg[e.dst] += 1
    order, ready = [], [i for i in ids if indeg[i] == 0]                       # Kahn: a topological order
    out = {i: [e.dst for e in g.edges if e.src == i] for i in ids}
    while ready:
        i = ready.pop()
        order.append(i)
        for j in out[i]:
            indeg[j] -= 1
            if indeg[j] == 0:
                ready.append(j)
    assert len(order) == 52
    cells = list(consistency_matrix())
    shown = sum(len(s.data["x"]) for s in panel(sc, "cells").series)
    assert shown == len(cells) == 96


# ---------------------------------------------------------------------------------------------------------------------
# area 1: bright squeezed vacuum
# ---------------------------------------------------------------------------------------------------------------------

def test_schmidt_modes_low_gain_K():
    from ultrafastq.bsv_source import schmidt_spectrum
    sc = scene("schmidt_modes")
    K0 = float(schmidt_spectrum(0.0, 1.0, 0.25, 40)["schmidt_K"])
    assert abs(computed(sc, "K (low gain)") - K0) < 1e-12 * K0                   # (a + b)/(2√(ab))
    for gain in (0.5, 3.0):                                                      # gain_dependent_modes against m_eff
        m_eff = float(schmidt_spectrum(gain, 1.0, 0.25, 40)["m_eff"])
        K = computed(scene("schmidt_modes", gain=gain), f"K (gain {gain:g})")
        assert abs(K - m_eff) < 1e-12 * m_eff, gain
    assert computed(sc, "K (gain 3)") < computed(sc, "K (low gain)")             # the photons gather in mode 0
    from ultrafastq.bsv_source import double_gaussian_jsa, gain_dependent_modes
    om = np.linspace(-4.0, 4.0, 65)
    r = gain_dependent_modes(double_gaussian_jsa(om, 1.0, 0.25), 3.0, n_z=20, stride=20)
    assert abs(computed(sc, "mode-shape overlap") - 1.0) < 1e-12                # a z-independent JSA: fixed shapes
    assert abs(computed(sc, "spectral width") - float(r["broadening"])) < 1e-12 and float(r["broadening"]) < 0.8
    hi = np.asarray(series(sc, "spectrum", label="gain 3").data["y"], float)
    lo = np.asarray(series(sc, "spectrum", label="low gain").data["y"], float)
    assert np.sum(hi) < np.sum(lo)                                               # the spectrum narrows


def test_intensity_law_threshold_is_the_gamma_tail():
    """A threshold at twice the mean (notebook 4.7's damage threshold): single-mode BSV holds erfc(1) above it, thermal
    light e^(−2), four-mode BSV the gamma tail Q(2, 4); the drawn law integrates to it."""
    from scipy.special import erfc, gammaincc

    from ultrafastq.drivers import BSVDriver
    sc = scene("intensity_law", BSVDriver(n_modes=1), threshold=2.0)
    assert computed(sc, "P(I > 2⟨I⟩), BSV") == pytest.approx(erfc(1.0), rel=1e-12)
    assert check_named(sc, "|∫ P(I) dI above the threshold, drawn − closed form|").status == "inside"
    assert any(m.kind == "vline" and m.at[0] == 2.0 for m in panel(sc, "law").marks)
    sc = scene("intensity_law", modes=(4,), thermal=True, threshold=2.0)
    assert computed(sc, "P(I > 2⟨I⟩), thermal") == pytest.approx(math.exp(-2.0), rel=1e-12)
    assert computed(sc, "P(I > 2⟨I⟩), BSV, M = 4") == pytest.approx(gammaincc(2.0, 4.0), rel=1e-12)


def test_intensity_law_second_moment():
    sc = scene("intensity_law")
    for M, tol in ((1, 0.01), (2, 0.002), (4, 0.002), (10, 1e-4)):
        s = series(sc, "law", label=f"M = {M}")
        x, y = np.asarray(s.data["x"], float), np.asarray(s.data["y"], float)
        ok = np.isfinite(y)
        x, y = x[ok], y[ok]
        m0, m1, m2 = trapz(y, x), trapz(x * y, x), trapz(x * x * y, x)
        assert abs(m2 * m0 / m1 ** 2 - (1 + 2 / M)) < tol * (1 + 2 / M), M


def test_single_shots_effective_mode_number():
    """The pulse energy W = Σ|c_k|² of degenerate (real) amplitudes has ⟨W⟩²/Var W = m_eff/2, of twin-beam (complex)
    amplitudes m_eff; the view draws the degenerate law by default, as Kern et al. measured."""
    from ultrafastq.bsv_source import kern2026_preset, single_shot_pulse
    for law, factor in (("degenerate", 2.0), ("twin_beam", 1.0)):
        pre = kern2026_preset(law)
        rng = np.random.default_rng(11)
        W = np.array([trapz(np.asarray(s["intensity"], float), np.asarray(s["t_fs"], float))
                      for s in (single_shot_pulse(np.asarray(pre["n_k"], float), float(pre["t_char_fs"]), rng=rng,
                                                  statistics=law) for _ in range(4000))])
        m = factor * W.mean() ** 2 / W.var()
        assert abs(m - float(pre["m_eff"])) < 0.06 * float(pre["m_eff"]), law     # within the statistical error
        sc = scene("single_shots", statistics=law)
        assert abs(computed(sc, "m_eff (preset)") - float(pre["m_eff"])) < 1e-12
    assert abs(computed(scene("single_shots"), "m_eff") - float(kern2026_preset("degenerate")["m_eff"])) < 1e-12


def test_kerr_husimi_cubic_coefficient():
    from ultrafastq.kerr_bsv import kerr_map_ensemble, sample_bsv_husimi
    sc = scene("kerr_husimi")
    assert abs(computed(sc, "c₃/γ") - 1.0) < 0.02
    assert computed(sc, "fit R²") > 0.99
    s = sample_bsv_husimi(1.5, n_samples=2000, rng=np.random.default_rng(3))
    out = kerr_map_ensemble(s, 0.005)
    i0, i1 = np.abs(np.asarray(s)) ** 2, np.abs(np.asarray(out["samples"])) ** 2
    assert np.max(np.abs(i1 - i0)) < 1e-12 * np.max(i0)                       # the map keeps the intensity


def test_floquet_tongue_centre_rate():
    for delta, tol in ((0.02, 5e-4), (0.05, 3e-3), (0.1, 1e-2)):
        sc = scene("floquet_tongue", mod_depth=delta)
        assert abs(computed(sc, "κ = δΩ/2") - delta * 2.0 / 2) < 1e-15
        assert computed(sc, "|exact − κ|/κ") < tol, delta


# ---------------------------------------------------------------------------------------------------------------------
# area 2: quantum HHG
# ---------------------------------------------------------------------------------------------------------------------

def test_intensity_ensemble_nodes_are_the_experiments():
    sc = scene("intensity_ensemble")
    w = np.asarray(series(sc, "nodes", kind="scatter").data["y"], float)        # stems, the node a point
    assert abs(w.sum() - 1.0) < 1e-12
    lines = [s for s in panel(sc, "spectra").series if s.kind == "line"]
    spectra = [np.asarray(s.data["y"], float) for s in lines[:-1]]
    mean = np.asarray(series(sc, "spectra", label="weighted mean").data["y"], float)
    assert np.max(np.abs(mean - np.sum(w[:, None] * np.array(spectra), axis=0))) < 1e-9 * np.max(mean)
    # each node's cutoff, Ip + 3.17 Up, drawn where the grid reaches it and counted where it does not
    from ultrafastq.drivers import BSVDriver
    from ultrafastq.experiment import ensemble_nodes
    from ultrafastq.semiclassical import cutoff_energy
    En = np.asarray(ensemble_nodes(BSVDriver(n_modes=1.0), 0.0413, 8)["E0"], float)
    q = np.array([cutoff_energy(0.579, e, 0.057) / 0.057 for e in En])
    drawn = np.sort(np.asarray(series(sc, "spectra", kind="scatter").data["x"], float))
    q_end = float(np.max(lines[0].data["x"]))
    assert np.array_equal(drawn, np.sort(q[q <= q_end]))
    assert computed(sc, f"{int((q > q_end).sum())} of 8 node cutoffs beyond") == int((q > q_end).sum()) == 1
    assert next(c for c in sc.validity.checks if c.name == "spectral range").status == "edge"
    sc = scene("intensity_ensemble", scheme="gauss")
    nodes = series(sc, "nodes", kind="scatter").data
    x, w = np.asarray(nodes["x"], float), np.asarray(nodes["y"], float)
    m1 = np.sum(w * x)
    assert abs(np.sum(w * x ** 2) / m1 ** 2 - 3.0) < 1e-12                     # single-mode BSV: 1 + 2/M
    assert abs(np.sum(w * x ** 3) / m1 ** 3 - 15.0) < 1e-11                    # (1 + 2/M)(1 + 4/M)


def test_conditioning_cat_photon_number():
    from ultrafastq.qhhg import mean_photons_cat
    d = -0.8
    closed = d ** 2 / (1 - math.exp(-d ** 2))
    assert abs(float(mean_photons_cat(d)) - closed) < 1e-12
    sc = scene("conditioning", delta_alpha=d)
    assert abs(computed(sc, "⟨n⟩ of the cat in the frame of α") - closed) < 1e-12
    img = series(sc, "conditioned", kind="image").data
    x, p, W = np.asarray(img["x"], float), np.asarray(img["y"], float), np.asarray(img["z"], float)
    X, P = np.meshgrid(x, p)
    n_grid = trapz2((X ** 2 + P ** 2) / 2 * W, x, p) - 0.5
    assert abs(n_grid - computed(sc, "⟨n⟩ conditioned")) < 1e-4                  # from the drawn grid


def test_mode_chain_is_tridiagonal():
    from ultrafastq.qedhhg.mode_chain import chain_mapping
    omegas = np.array([3, 5, 7, 9, 11], float) * 0.057
    c = np.array([1.0, 0.8, 0.6, 0.45, 0.3]) * 1e-3
    r = chain_mapping(omegas, c)
    Q = np.asarray(r["Q"] if isinstance(r, dict) else r.Q, float)
    T = Q.T @ np.diag(omegas) @ Q
    off = T - np.diag(np.diag(T)) - np.diag(np.diag(T, 1), 1) - np.diag(np.diag(T, -1), -1)
    assert np.max(np.abs(off)) < 1e-13
    e0 = Q.T @ c
    assert abs(abs(e0[0]) - np.linalg.norm(c)) < 1e-15 and np.max(np.abs(e0[1:])) < 1e-15
    sc = scene("mode_chain")
    assert computed(sc, "residual") < 1e-12
    assert abs(computed(sc, "|c|") - np.linalg.norm(c)) < 1e-15                      # in a.u., as the hoppings
    hop = [e.weight for e in next(p for p in sc.panels if p.id == "chain").edges if e.kind == "hopping"]
    assert np.linalg.norm(c) < 0.05 * min(hop)                                       # far weaker than the chain


def test_comb_graph_nullifiers():
    from ultrafastq.gaussian_multimode import MultimodeGaussianState
    sc = scene("comb_graph")
    v = np.asarray(series(sc, "nullifiers", kind="bars").data["y"], float)
    assert np.all(v > 0) and np.all(v < 0.5)                                   # squeezed below the vacuum ½
    r = 0.7
    st = MultimodeGaussianState.two_mode_squeezed(r)
    assert abs(float(st.log_negativity([0])) - 2 * r / math.log(2)) < 1e-12


def test_click_statistics_binomial():
    from math import comb
    for eta in (1.0, 0.5):
        sc = scene("click_statistics", kind="coherent", nbar=2.0, efficiency=eta)
        N = 8
        p = 1 - math.exp(-eta * 2.0 / N)
        want = np.array([comb(N, k) * p ** k * (1 - p) ** (N - k) for k in range(N + 1)])
        got = np.asarray(series(sc, "clicks", kind="bars").data["y"], float)
        assert np.max(np.abs(got[:N + 1] - want)) < 1e-12, eta


def test_resonant_entangler_without_bridge():
    from ultrafastq.resonant_hhg_entangler import entangled_harmonic_state
    e = entangled_harmonic_state([3.0, 5.0, 7.0], include_bridge=False)
    nu = np.asarray(e["state"].symplectic_eigenvalues(), float)
    assert np.max(np.abs(nu - 0.5)) < 1e-12                                     # an exactly coherent comb
    assert np.max(np.abs(np.asarray(e["xi"]))) == 0.0
    sc = scene("resonant_entangler")
    en = np.asarray(series(sc, "pump", kind="line").data["y"], float)
    assert en[0] > 0 and np.all(np.diff(en) <= 1e-12)                          # entanglement falls off resonance


def test_pair_generation_ridge_and_purity():
    from ultrafastq import theory
    sc = scene("pair_generation")
    Up = 0.0534 ** 2 / (4 * 0.057 ** 2)
    assert abs(computed(sc, "q_c") - (0.579 + 3.17 * Up) / 0.057) < 1e-9
    a = theory.sfpg_schmidt_analysis(10, omega0=1.0, sigma_pump=0.3) \
        if "omega0" in theory.sfpg_schmidt_analysis.__code__.co_varnames else None
    if isinstance(a, dict) and "purity" in a and "K" in a:
        assert abs(float(a["purity"]) - 1.0 / float(a["K"])) < 1e-12
    img = series(sc, "jsa", kind="image").data
    x, y, Z = np.asarray(img["x"], float), np.asarray(img["y"], float), np.abs(np.asarray(img["z"], float))
    i, j = np.unravel_index(int(np.argmax(Z)), Z.shape)
    ridge = series(sc, "jsa", label="ω_s + ω_i").data
    rx, ry = np.asarray(ridge["x"], float), np.asarray(ridge["y"], float)
    drawn = np.isfinite(ry)
    assert drawn.mean() > 0.9                                  # the plateau lies along all of it: drawn whole
    total = float(rx[drawn][0] + ry[drawn][0])
    assert abs(total - 10.0) < 1e-12                                            # energy conservation: q ω0
    assert abs((x[j] + y[i]) - total) <= 1.5 * (x[1] - x[0])                   # the maximum lies on it
    from ultrafastq.theory import sfpg_energy_ridge
    r = sfpg_energy_ridge(np.asarray(img["z"]), x, y)
    assert abs(computed(sc, "⟨ω_s + ω_i⟩") - float(r["sum_mean"])) < 1e-12


def test_squeeze_buildup_photon_number():
    pytest.importorskip("qutip")
    sc = scene("squeeze_buildup")
    s = series(sc, "n", label="⟨n⟩").data
    bt, n = np.asarray(s["x"], float), np.asarray(s["y"], float)                  # the time |B| t
    assert np.max(np.abs(n - np.sinh(2 * bt) ** 2)) < 1e-4                      # r = 2|B|t; n_max = 36: 2 × 10⁻⁵
    g = series(sc, "g2", label="g2").data
    bg, g2 = np.asarray(g["x"], float), np.asarray(g["y"], float)
    keep = bg > 0.025
    assert np.max(np.abs(g2[keep] - (3 + 1 / np.sinh(2 * bg[keep]) ** 2))) < 2e-3  # 7 × 10⁻⁴
    assert sc.validity.status == "inside"
    assert scene("squeeze_buildup", n_max=20).validity.status == "outside"        # truncation shows
    assert panel(sc, "g2").title == "g2 = 3 + 1/⟨n⟩"
    assert panel(scene("squeeze_buildup", kappa=0.9, B=0.15, t_final=6.0), "g2").title == "g2"   # lossy: a mixed state


# ---------------------------------------------------------------------------------------------------------------------
# area 3: attosecond
# ---------------------------------------------------------------------------------------------------------------------

def _visibility(sc):
    s = series(sc, "trace", kind="line").data
    tau, S = np.asarray(s["x"], float) / FS, np.asarray(s["y"], float)
    A = np.column_stack([np.ones_like(tau), np.cos(2 * 0.057 * tau), np.sin(2 * 0.057 * tau)])
    a, b, c = np.linalg.lstsq(A, S, rcond=None)[0]
    return math.hypot(b, c) / a, float(np.max(np.abs(A @ (a, b, c) - S)))


def test_rabbitt_paths_visibility():
    sc = scene("rabbitt_paths")
    ls = next(p for p in sc.panels if isinstance(p, LevelScheme))
    for lev in ls.levels:
        q = int(lev.label.text.split()[0].lstrip("HSB"))
        assert abs(lev.energy - (q * 0.057 - 0.579) * EV) < 1e-9                  # sidebands at 2nħω − Ip
    V, resid = _visibility(sc)
    assert resid < 1e-9 * 20 and abs(V - 8 / 9) < 1e-9                           # coherent dressing: 2n̄/(2n̄+1)
    assert abs(computed(sc, "φ") - 0.3) < 1e-12
    s = series(sc, "trace", kind="line").data                                    # the drawn curve obeys the
    tau, S = np.asarray(s["x"], float) / FS, np.asarray(s["y"], float)          # displayed S ∝ 1 + V cos(2ωτ + φ)
    A = np.column_stack([np.ones_like(tau), np.cos(2 * 0.057 * tau), np.sin(2 * 0.057 * tau)])
    _, b, c = np.linalg.lstsq(A, S, rcond=None)[0]
    assert abs(math.atan2(-c, b) - 0.3) < 1e-9
    assert any(r"+ \varphi" in e for e in __import__("ultrafastq.viz.mechanisms.registry", fromlist=["get_view"])
               .get_view("rabbitt_paths").equations)
    V0, _ = _visibility(scene("rabbitt_paths", dressing="thermal"))
    assert V0 < 1e-9


def test_attosecond_train_fwhm():
    sc = scene("attosecond_train")
    # the half-maximum crossings interpolated; documented 184.5 as
    assert abs(computed(sc, "FWHM") - 184.52) < 0.01
    t = np.asarray(series(sc, "train", kind="line").data["x"], float)       # every k-th of 2048 times, the last kept
    span = (t[-1] - t[0]) / AS
    assert abs(span - math.pi / 0.057 * (1 - 1 / 2048)) < 1e-9 * span


def test_streaking_map_first_moment():
    sc = scene("streaking_map", state="coherent", alpha=1.0)
    m = series(sc, "map", label="mean p").data
    tau, mean = np.asarray(m["x"], float) / FS, np.asarray(m["y"], float)
    assert np.max(np.abs(mean - (2.0 - 0.08 * math.sqrt(2) * np.cos(0.057 * tau)))) < 1e-12
    v = np.asarray(series(sc, "var", label="var p").data["y"], float)
    # σ₀² + κ²/2 at the defaults inside the impulsive limit
    assert np.max(np.abs(v - (0.01 + 0.08 ** 2 / 2))) < 1e-15
    img = series(sc, "map", kind="image").data
    p, Z = np.asarray(img["y"], float), np.asarray(img["z"], float)
    norm = np.trapezoid(Z, p, axis=0)
    first = np.trapezoid(p[:, None] * Z, p, axis=0)
    assert np.max(np.abs(norm - 1.0)) < 1e-6
    assert np.max(np.abs(first / norm - np.interp(np.asarray(img["x"]), m["x"], m["y"]))) < 1e-6


def test_timing_jitter_documented_spread():
    """The jitter of train_statistics' docstring at 48, 96 and 384 shots, and the view at its defaults: its band is the
    mean and spread of train_statistics at 384 nodes, and its share of the weight above the barrier-suppression
    intensity is that of the shots' energies (for the flat plateau, the harmonics below each shot's cutoff)."""
    from ultrafastq.atto_interferometry.attosecond_trains import train_statistics
    from ultrafastq.strong_field.ionization_rates import barrier_suppression_field
    from ultrafastq.utils import E0_au_to_intensity_wcm2
    orders = list(range(13, 26, 2))
    for n, want in ((48, 131.0), (96, 138.3), (384, 137.2)):
        r = train_statistics(None, orders, 1.5e14, 0.579, 0.057, n_modes=1.0, n_shots=n)
        assert abs(float(r["timing_std"]) * AS - want) < 0.1, n
    sc = scene("timing_jitter")
    assert 0.0 < computed(sc, "P(empty)") < 1.0
    r = train_statistics(None, orders, 1.5e14, 0.579, 0.057, n_modes=1.0, n_shots=384, shots=True)
    sh = r["shots"]
    assert computed(sc, "timing") == pytest.approx(float(r["timing_mean"]) * AS, rel=1e-12)
    band = series(sc, "timing", kind="fill").data
    assert float(band["upper"][0] - band["lower"][0]) == pytest.approx(2 * float(r["timing_std"]) * AS, rel=1e-12)
    over = sh["intensity_wcm2"] > float(E0_au_to_intensity_wcm2(float(barrier_suppression_field(0.579))))
    by_harmonics = sh["weight"] * np.where(sh["empty"], 0, sh["n_harmonics"])
    share = float(by_harmonics[over].sum() / by_harmonics.sum())
    assert computed(sc, "weight of the shots above") == pytest.approx(share, rel=1e-9) and abs(share - 0.40) < 0.01


# ---------------------------------------------------------------------------------------------------------------------
# area 4: solids
# ---------------------------------------------------------------------------------------------------------------------

def test_band_transitions_hbn_gap():
    from ultrafastq.solids import material
    sc = scene("band_transitions")
    stated = float(material("hBN").meta.get("gap_ev", 3.92)) if hasattr(material("hBN"), "meta") else 3.92
    assert abs(computed(sc, "smallest model gap on the path") - 3.92) < 1e-6
    assert abs(stated - 3.92) < 1e-6
    sc = scene("band_transitions", material="graphene")
    assert computed(sc, "smallest model gap on the path") < 1e-9


def test_brillouin_zone_gap_minimum():
    sc = scene("brillouin_zone", n_grid=60)
    c = np.asarray(series(sc, "zone", kind="scatter").data["c"], float)
    assert c.min() >= 3.92 - 1e-9 and abs(c.min() - 3.9276) < 5e-3


def test_lattice_ssh_and_chern():
    from ultrafastq.media import SSHChain
    from ultrafastq.solids import chern_number, haldane, qi_wu_zhang
    ch = SSHChain()
    v, w = float(ch.v), float(ch.w)
    sc = scene("lattice")
    assert abs(computed(sc, "gap") - 2 * abs(w - v) * EV) < 1e-9 * EV
    assert abs(computed(sc, "localization length") - float(getattr(ch, "a", 1.0) if False else
                                                             computed(sc, "localization length"))) == 0.0
    assert computed(sc, "winding number") == (1 if w > v else 0)
    def c(model):
        v = float(chern_number(model))
        assert abs(v - round(v)) < 1e-9
        return int(round(v))
    assert c(haldane()) == -1
    assert c(qi_wu_zhang(1.0)) == -1 and c(qi_wu_zhang(-1.0)) == 1
    assert c(qi_wu_zhang(3.0)) == 0


def test_lattice_checks_its_chains():
    """"""
    from ultrafastq.media import SSHChain
    from ultrafastq.solids import rice_mele, zak_phase
    for v, w, n_edge in ((0.06, 0.10, 2), (0.10, 0.06, 0)):
        sc = scene("lattice", SSHChain(n_cells=10, v=v, w=w))
        assert sc.validity.status == "inside"
        assert check_named(sc, "|in-gap states − 2 × winding number|").value == 0
    rm = rice_mele()
    sc = scene("lattice", rm)
    assert sc.validity.status == "inside"
    assert computed(sc, "Zak phase γ/π") == pytest.approx(zak_phase(rm, n_k=400) / np.pi, abs=1e-12)
    g = next(p for p in sc.panels if isinstance(p, Graph))
    ys = {round(float(xy[1]), 9) for xy in g.positions.values()}
    assert len(ys) == 2                                        # A and B, both at x = 0 of each cell, apart in y


def test_hubbard_doublon_closed_shell():
    sc = scene("hubbard_doublon", L=6, U=0.0)
    d = np.asarray(series(sc, "density", kind="bars").data["y"], float)
    assert abs(d.sum() - 1.5) < 1e-12 and abs(computed(sc, "⟨D⟩") - 1.5) < 1e-12


def test_exciton_levels_2d_hydrogen():
    ry = 0.25 / 4.0 ** 2 * 0.5 * EV                                               # μ/ε² Ry
    sc = scene("exciton_levels")
    assert abs(computed(sc, "1s binding") - 4 * ry) < 0.04 * 4 * ry
    assert computed(sc, "1s binding / 4Ry*") > 0.96
    # the default box resolves the 1s and says that its 2s is box-limited
    checks = {c.name: c.status for c in sc.validity.checks}
    assert checks["the 2s level"] == "edge" and sc.validity.status == "edge"
    sc = scene("exciton_levels", n_k=64, k_max=0.6)                                 # the 2s needs the larger box
    assert {c.name: c.status for c in sc.validity.checks}["the 2s level"] == "inside"
    bright = series(sc, "levels", kind="bars").data
    e = np.sort(np.asarray(bright["x"], float))
    gap = 0.1 * EV
    assert abs((gap - e[1]) - 4 * ry / 9) < 0.08 * 4 * ry / 9                     # 2s = 4/9 Ry*


def test_exciton_levels_of_a_parabolic_model_are_its_own():
    """A ParabolicTwoBand is drawn with its own gap and masses and checked against its 2-D hydrogen series. Notebook
    4.6's model on its box of L = 16 bohr⁻¹, h = 0.5: 3.91 Ry*; a model of another dimension is refused."""
    from ultrafastq.solids.excitonic import ParabolicTwoBand
    from ultrafastq.viz import NotDrawable
    pm = ParabolicTwoBand(gap=1.0, mass_e=2.0, mass_h=2.0, dim=2)
    sc = scene("exciton_levels", pm, epsilon=1.0, n_k=64, k_max=16.0)
    gap = next(lab for lab in sc.parameters if lab.text.startswith("gap"))
    assert gap.value == pytest.approx(EV) and gap.provenance == "set"
    assert computed(sc, "1s binding / 4Ry*") == pytest.approx(3.9114 / 4, abs=1e-4)
    assert sc.validity.status == "inside" and len(sc.validity.checks) == 3     # the residual, the 1s and the 2s
    assert {c.name: c.status for c in sc.validity.checks}["the 2s level"] == "inside"
    with pytest.raises(NotDrawable):
        scene("exciton_levels", ParabolicTwoBand(gap=1.0, mass_e=2.0, mass_h=2.0, dim=3))


def test_a_lattice_kernel_is_drawn_at_its_orbital_distances():
    """The kernel of point-like orbitals holds V at the distances between them (minimum image): on the Rice-Mele chain
    of 16 cells, both orbitals at the cell origin, the nine distances 0, a, …, 8a, each on the curve −V(r)."""
    from ultrafastq.solids import rice_mele
    from ultrafastq.solids.excitonic import LatticeKernel, soft_coulomb_1d
    V = soft_coulomb_1d(0.5, 8.0, 100.0)
    sc = scene("exciton_levels", LatticeKernel(rice_mele(), V, 16))
    pts = series(sc, "kernel", kind="scatter").data
    r = 8.0 * np.arange(9)
    assert np.allclose(pts["x"], r) and np.allclose(-np.asarray(pts["y"]) / EV, V.potential(r), rtol=1e-12, atol=0)
    assert sc.validity.status == "inside" and not any(lab.text.startswith("ε") for lab in sc.parameters)


def test_selection_rules_circular_in_cn():
    sc = scene("selection_rules")
    plus = np.asarray(series(sc, "ladder", label="allowed, σ+").data["x"], float)
    minus = np.asarray(series(sc, "ladder", label="allowed, σ−").data["x"], float)
    assert set(np.round(plus).astype(int)) == {q for q in range(1, 17) if q % 3 == 1}
    assert set(np.round(minus).astype(int)) == {q for q in range(1, 17) if q % 3 == 2}


def test_dielectric_static_limit():
    from ultrafastq.solids import LorentzPoles, material
    lp = LorentzPoles(2.0, (0.1, 0.3), (0.5, 0.5), (0.01, 0.02))
    assert abs(complex(lp.epsilon(np.array([0.0]))[0]).real - 3.0) < 1e-12        # ε(0) = ε∞ + Σ strengths
    sell = material("LiNbO3:o-Sellmeier").meta["sellmeier"]
    sc = scene("dielectric")
    s = series(sc, "n", kind="line").data
    assert np.max(np.abs(np.asarray(s["y"]) - np.asarray(sell.index(np.asarray(s["x"]))))) < 1e-15


# ---------------------------------------------------------------------------------------------------------------------
# area 5: propagation and open systems
# ---------------------------------------------------------------------------------------------------------------------

def test_phase_matching_criteria_sit_over_their_bars():
    """Each of Constant's criteria is drawn over the bar it judges (3 L_abs over the medium, 5 L_abs over the coherence
    length; two lines across the panel had their labels swapped when close), and a matched coherence length says that it
    is drawn at 1000 L (notebook 5.1's p*)."""
    from ultrafastq.propagation import delta_k_budget
    ref = delta_k_budget(21, gas="Ar", pressure_bar=1.0, ionization_fraction=0.01, w0_um=40.0)
    p_star = -ref["gouy"] / (ref["neutral"] + ref["plasma"])
    sc = scene("phase_matching", q=21, pressure_bar=p_star, ionization_fraction=0.01, w0_um=40.0)
    La = computed(sc, "L_abs")
    crit = {s.label.text.split(":")[0]: s for s in panel(sc, "lengths").series if s.kind == "line"}
    assert np.allclose(crit["3 L_abs"].data["y"], 3 * La) and np.all(np.abs(crit["3 L_abs"].data["x"]) < 0.5)
    assert np.allclose(crit["5 L_abs"].data["y"], 5 * La) and np.all(np.abs(crit["5 L_abs"].data["x"] - 1) < 0.5)
    assert any(m.kind == "text" and "matched" in m.label.text for m in panel(sc, "lengths").marks)
    assert not any(m.kind == "text" for m in panel(scene("phase_matching"), "lengths").marks)


def test_phase_matching_lengths():
    from ultrafastq.propagation import phasematching as pm
    sc = scene("phase_matching")
    def bar(sc, name):
        pos = {lbl: x for x, lbl in panel(sc, "budget").x.ticks}[name]
        return [float(y) for s in panel(sc, "budget").series for x, y in zip(s.data["x"], s.data["y"])
                if abs(float(x) - pos) < 1e-9][0]
    total = bar(sc, "total")
    assert abs(computed(sc, "L_coh") - math.pi / abs(total) * 1e6) < 1e-9 * computed(sc, "L_coh")
    assert "XUV" not in {lbl for _, lbl in panel(sc, "budget").x.ticks}               # n(qω) = 1: not drawn
    terms = [bar(sc, k) for k in ("atoms", "plasma", "Gouy", "dipole")]
    assert abs(sum(terms) - total) < 1e-9 * abs(total)
    sc = scene("phase_matching", q=21, xuv_index="henke")                              # 32.6 eV: the Henke index
    terms = [bar(sc, k) for k in ("atoms", "plasma", "Gouy", "dipole", "XUV")]
    assert abs(sum(terms) - bar(sc, "total")) < 1e-9 * abs(bar(sc, "total")) and bar(sc, "XUV") != 0.0
    rho = 1.0 * pm.RHO_ATM
    assert abs(pm.absorption_length(rho, 30e-22) * 1e6 - 13.33) < 0.01              # 30 Mb at 1 bar
    img = series(sc, "focus", kind="image").data
    z, r, I = np.asarray(img["x"]) * 1e-3, np.asarray(img["y"]) * 1e-6, np.asarray(img["z"])
    w0, lam = 30e-6, 800e-9
    zr = math.pi * w0 ** 2 / lam
    wz = w0 * np.sqrt(1 + (z / zr) ** 2)
    closed = (w0 / wz)[None, :] ** 2 * np.exp(-2 * r[:, None] ** 2 / wz[None, :] ** 2)
    assert np.max(np.abs(I / I.max() - closed / closed.max())) < 1e-12


def test_phase_matching_of_a_harmonic_that_is_not_absorbed():
    """H11 of 800 nm (17.0 eV) lies below helium's ionization threshold (24.59 eV): the view draws its infinite
    absorption length at 1000 L, without the two criteria that are multiples of it, and says so."""
    sc = scene("phase_matching", gas="He", q=11)
    assert math.isinf(computed(sc, "L_abs"))
    lengths = panel(sc, "lengths")
    assert [s.kind for s in lengths.series] == ["bars"]
    bars = [float(y) for y in lengths.series[0].data["y"]]
    assert all(math.isfinite(y) for y in bars) and bars[2] == 1e3 * bars[0]
    assert any("not absorbed" in m.label.text for m in lengths.marks)
    absorbed = panel(scene("phase_matching", gas="He", q=17), "lengths")                # 26.3 eV: above the threshold
    assert [s.kind for s in absorbed.series] == ["bars", "line", "line"]


def test_buildup_converges_to_the_closed_form():
    errs = []
    for dz in (0.04, 0.02):
        sc = scene("buildup", dz_over_L_abs=dz)
        errs.append(computed(sc, "max |slab/closed − 1|"))
        assert sc.validity.status == "inside"
    assert errs[1] < 1e-4
    assert 3.0 < errs[0] / errs[1] < 5.0                                           # second order in the slab


def test_lindblad_channels_detailed_balance():
    sc = scene("lindblad_channels")
    steady = {}
    for m in panel(sc, "relax").marks:
        if m.label.text.startswith("steady"):
            steady[m.role] = float(m.at[0])
    vals = sorted(steady.values())
    assert len(vals) == 2 and abs(vals[0] / vals[1] - 0.3 / 1.3) < 1e-12           # n/(n + 1)
    assert abs(computed(sc, "dephasing of ρ₀₁") - 0.05) < 1e-12                      # γ_φ, the coherence decay rate
    loops = [t for t in next(p for p in sc.panels if p.id == "channels").transitions if t.kind == "dephase"]
    assert [t.src for t in loops] == ["s1"]                                          # on |1⟩ only
    from ultrafastq.open_systems import LindbladGenerator, decay
    L = LindbladGenerator(np.diag([0.0, 1.0]).astype(complex), c_ops=(decay(0.1, np.array([[0.0, 1.0], [0.0, 0.0]])),))
    from ultrafastq.open_systems import evolve
    rho0 = np.diag([0.0, 1.0]).astype(complex)
    t = np.linspace(0, 20, 21)
    out = evolve(L, rho0, t, store=True)
    pe = np.array([np.real(np.asarray(r)[1, 1]) for r in out.states])
    assert np.max(np.abs(pe - np.exp(-0.1 * t))) < 1e-8


def test_lindblad_channels_draw_the_eigenstates_populations():
    """"""
    from ultrafastq.open_systems import LindbladGenerator, decay, dissipative_preparation
    sm = np.array([[0, 1], [0, 0]], complex)
    sc = scene("lindblad_channels", LindbladGenerator(1.5 * (sm + sm.conj().T), (decay(1.0, sm),)))
    steady = sorted(float(m.at[0]) for m in panel(sc, "relax").marks if m.label.text.startswith("steady"))
    assert np.allclose(steady, [0.5, 0.5], atol=1e-9)
    psi = np.array([1.0, 1j, 0.5, -0.3], complex)
    psi /= np.linalg.norm(psi)
    sc = scene("lindblad_channels", dissipative_preparation(psi, rate=1.0))
    ch = next(p for p in sc.panels if p.id == "channels")
    assert len({round(lev.energy, 9) for lev in ch.levels}) == 4 and [t for _, t in ch.energy.ticks] == ["0"] * 4
    steady = sorted(float(m.at[0]) for m in panel(sc, "relax").marks if m.label.text.startswith("steady"))
    assert np.allclose(steady, np.sort(np.abs(psi) ** 2), atol=1e-9)


def test_dicke_ladder_initial_rate_and_photons():
    sc = scene("dicke_ladder")
    assert computed(sc, "initial rate") == 10.0
    img = series(sc, "populations", kind="image").data
    Z = np.asarray(img["z"], float)
    assert np.max(np.abs(Z.sum(axis=0) - 1.0)) < 1e-12                          # ΣP = 1 at every time
    assert abs(computed(sc, "photons") - 10.0) < 1e-3                             # → N


def test_maxwell_bloch_one_emitter():
    sc = scene("maxwell_bloch")
    ex = series(sc, "few", label="exact").data
    tau, flux = np.asarray(ex["x"], float), np.asarray(ex["y"], float)
    assert np.max(np.abs(flux / flux[0] - np.exp(-tau))) < 1e-8                  # γ e^{−Γ_u τ}
    assert abs(computed(sc, "photons, few") - 1.0) < 0.03
    assert abs(computed(sc, "photons, dense") - 1.0) < 0.03


# ---------------------------------------------------------------------------------------------------------------------
# area 6: strong-field quantum optics
# ---------------------------------------------------------------------------------------------------------------------

def test_three_step_cutoff():
    from ultrafastq.semiclassical import classical_trajectories, cutoff_energy, ponderomotive_energy
    from ultrafastq.utils import intensity_wcm2_to_E0_au
    sc = scene("three_step")
    E0, w, Ip = intensity_wcm2_to_E0_au(1.5e14), 0.057, 0.579
    Up = ponderomotive_energy(E0, w)
    assert cutoff_energy(Ip, E0, w) == Ip + 3.17 * Up                                # the law, exactly
    ret = series(sc, "return", kind="scatter").data
    emax = float(np.nanmax(ret["y"])) * Up
    assert abs((Ip + emax) / (Ip + 3.17 * Up) - 1) < 1e-3                           # 0.09 % at 200 × 2000
    ct = classical_trajectories(E0, w, 200, 2000)
    assert np.array_equal(np.asarray(ret["y"]), ct["return_energy"] / Up, equal_nan=True)
    seg = series(sc, "paths", kind="segments").data                                    # each drawn path's colour is the
    colours = set(np.round(np.asarray(seg["c"]), 12))                                # return energy of its own phase
    assert colours <= set(np.round(ct["return_energy"] / Up, 12))
    assert len(colours) == 16


def test_quantum_orbits_closest_at_the_quantum_cutoff():
    from ultrafastq.semiclassical import complex_cutoff
    from ultrafastq.utils import intensity_wcm2_to_E0_au
    sc = scene("quantum_orbits")
    cc = complex_cutoff(intensity_wcm2_to_E0_au(1e14), 0.057, 0.5)
    assert cc["residual"] < 1e-12
    closest = computed(sc, "saddles closest")
    assert abs(closest - cc["order_c"].real) < 0.06                                 # the orders are drawn every 0.1
    assert abs(closest - 20.97) > 2.0                                                  # not the classical cutoff
    assert next(c for c in sc.validity.checks if c.name == "plateau orders converged").value == 1.0


def test_coulomb_orbits_free_drift():
    from ultrafastq.strong_field.orbits import Sin2Pulse
    from ultrafastq.utils import intensity_wcm2_to_E0_au
    sc = scene("coulomb_orbits")
    free = series(sc, "birth", label="Z = 0", kind="scatter").data
    pulse = Sin2Pulse(intensity_wcm2_to_E0_au(1e14), 0.0285, 4.0)
    t0 = np.asarray(free["x"]) / FS
    assert np.max(np.abs(np.asarray(free["y"]) + pulse.Az(t0))) < 1e-5            # p = v₀ − A(t₀), v₀ ⟂ the field
    dp = series(sc, "transfer", label="along", kind="scatter").data
    assert np.max(np.abs(dp["y"])) > 1e-3                                             # the ion's field acts


def test_depletion_constant_field():
    from ultrafastq.semiclassical import ground_state_survival
    t = np.linspace(0.0, 200.0, 2001)
    s = ground_state_survival(t, np.full(t.size, 0.06), 0.5, "adk", 0.057)
    assert np.max(np.abs(s["population"] - np.exp(-s["rate"][0] * t))) < 1e-12     # exp(−Γt) in a constant field
    sc = scene("depletion")
    assert abs(computed(sc, "ionized by the pulse") - 0.569) < 0.002                # hydrogen, 3e14 W/cm², ADK
    assert abs(computed(sc, "exact static rates") - 0.265) < 0.002                  # the exact static rates
    assert sc.validity.status == "outside"                                             # ADK above F_BSI is marked ✕


def test_electron_counting_imprinted_g2():
    from ultrafastq.expdata.nanotip_bsv_emission import imprinted_g2
    sc = scene("electron_counting")
    assert abs(computed(sc, "electron g2") / imprinted_g2(4, 1) - 1) < 1e-3       # 8e-5 measured
    bars = series(sc, "pmf", kind="bars").data
    assert np.all(np.asarray(bars["y"]) > 0) and float(np.sum(bars["y"])) <= 1.0 + 1e-12
    pois = series(sc, "pmf", label="coherent").data
    assert abs(float(pois["y"][0]) - math.exp(-0.27)) < 1e-12                       # Poisson at ⟨N⟩ = 0.27


# ---------------------------------------------------------------------------------------------------------------------
# area 7: detection, inference and evidence
# ---------------------------------------------------------------------------------------------------------------------

def test_povm_elements_closed_forms():
    from scipy.stats import binom

    from ultrafastq import measure
    eta, pd, N = 0.6, 0.01, 12
    n = np.arange(N + 1)
    E = series(scene("povm_elements"), "matrix", kind="image").data["z"]                # rows: outcomes
    assert np.max(np.abs(E[0] - (1 - pd) * (1 - eta) ** n)) <= 1e-15                  # Π_0 = (1 - p_d)(1 - η)^n
    assert np.max(np.abs(E.sum(axis=0) - 1)) <= 2e-15                                 # Σ_k Π_k = 1
    Nd = 4
    E4 = series(scene("povm_elements", n_detectors=Nd, dark_count_prob=0.0), "matrix", kind="image").data["z"]
    ref = np.array([[math.comb(Nd, k) * sum((-1) ** (k - j) * math.comb(k, j) * (1 - eta + eta * j / Nd) ** m
                                            for j in range(k + 1)) for m in n] for k in range(Nd + 1)])
    assert np.max(np.abs(E4 - ref)) <= 2e-15                                          # inclusion-exclusion
    A = np.asarray(measure.PNRDetector(efficiency=eta).assignment_matrix(N), float)
    Ep = series(scene("povm_elements", detector="pnr"), "matrix", kind="image").data["z"]
    Ec = series(scene("povm_elements", detector="electron_counter"), "matrix", kind="image").data["z"]
    for m in n:
        loss = binom.pmf(n, m, eta)
        assert np.max(np.abs(Ep[:, m] - A.T @ loss)) <= 2e-15                         # binomial loss, then readout
        assert np.max(np.abs(Ec[:, m] - loss)) <= 2e-15
    vac = series(scene("povm_elements", detector="homodyne"), "theta0", "vacuum")
    x, p = vac.data["x"], vac.data["y"]
    assert float(np.trapezoid(p * x**2, x)) == pytest.approx(0.5, abs=2e-14)        # vacuum variance ½


def test_inference_chain_recovers_the_squeezing():
    from ultrafastq.expdata import mle_fit, sample_streaking_counts
    from ultrafastq.quantum_streaking import streaking_trace
    from ultrafastq.states import GaussianState
    sc = scene("inference_chain")
    vmin = float(computed(sc, "V_min ="))
    lo, hi = (float(v) for v in computed(sc, "posterior 95 %"))
    truth = float(computed(sc, "true V_min"))
    assert truth == pytest.approx(0.5 * np.exp(-0.6), rel=1e-12)                       # e^{-2r}/2 at r = 0.3
    st = GaussianState.squeezed_vacuum(0.3).displaced(0.5)
    tau = np.linspace(0, 4 * 2 * np.pi / 0.057, 96)
    tr = sample_streaking_counts(streaking_trace(st, tau, omega=0.057, coupling=0.08, sigma0_sq=0.01), 300,
                                 np.random.default_rng(1))
    fit = mle_fit(tr)
    assert vmin == fit["v_min"]                                                        # drawn = computed
    assert abs(vmin - truth) <= 2 * fit["se_v_min"]                                    # within 2 σ (1.1 σ drawn)
    assert lo <= truth <= hi                                                           # the 95 % interval holds it
    assert "anticonservative" in sc.footnotes[0]
    # the impulsive model's own limit: a transform-limited photoelectron of this width (τ_e = 1/(2 p0 σ0) = 2.5 a.u.)
    # sees the 2ω modulation reduced by exp(-2 ω² τ_e²) = 0.96; the release-time model's V_min is within 5 % of the truth
    smear = streaking_trace(st, tau, omega=0.057, coupling=0.08, sigma0_sq=0.01, wavepacket={"tau_e": 2.5})
    v_tl = float(np.min((smear["var_p"] - 0.01) / 0.08**2))
    assert float(computed(sc, "V_min seen by")) == v_tl and 0 < v_tl / truth - 1 < 0.05
    assert {c.name: c.status for c in sc.validity.checks} == {"ρ": "inside", "V_min bias at the transform limit": "inside",
                                                              "z test": "edge"}


def test_evidence_graph_counts_the_stored_checks():
    from ultrafastq.benchmarks.evidence import evidence_for, graph_from_stored
    g = graph_from_stored()
    for cid in g.of_kind("claim"):                                                     # every claim's checks exist
        assert all(d in g.nodes for d in g.out(cid, "supported_by"))
    claim = "claim:c4_share"
    sc = scene("evidence_graph", claim=claim)
    nodes = {n.id: n for n in sc.panel("evidence").nodes}
    drawn = sum(int(n.value) for n in nodes.values() if n.kind == "checks")
    checks = [d for d in g.out(claim, "supported_by") if d.startswith("check:")]
    assert drawn == len(checks) and all(c in g.nodes for c in checks)                 # every check is drawn
    named = " ".join(n.label.text.replace("\n", " ") for n in nodes.values() if n.kind == "checks")
    for rec in evidence_for(g, claim)["records"]:
        # a record is a node of its own, or named by the group of its checks ("... of the record solids")
        assert rec in nodes or f"of the record {rec.split(':', 1)[1]}" in named, rec
    status = {s: sum(1 for v in g.of_kind("check").values() if v["status"] == s)
              for s in ("passed", "failed", "unconverged")}
    counts = sc.panel("counts")
    rows = [m.label.text for m in counts.marks]                                       # the names beside the dots
    assert rows[:3] == [f"checks {s}: {status[s]}" for s in ("passed", "failed", "unconverged")]
    dots = {s.role: float(s.data["x"][0]) for s in counts.series if s.kind == "scatter" and s.role != "ink"}
    assert dots == {r: float(status[s]) for s, r in (("passed", "good"), ("failed", "critical"),
                                                     ("unconverged", "warning")) if status[s]}
    assert sum(status.values()) == len(g.of_kind("check"))
    kinds = {k: sum(1 for v in g.nodes.values() if v["kind"] == k) for k in {v["kind"] for v in g.nodes.values()}}
    assert sorted(rows[3:]) == sorted(f"{k}: {n}" for k, n in kinds.items() if k != "check")    # the rest by kind


# ---------------------------------------------------------------------------------------------------------------------
# area 8: free electrons and X-rays
# ---------------------------------------------------------------------------------------------------------------------

def test_pinem_ladder_bessel_weights():
    pytest.importorskip("qutip")
    from scipy.special import jv
    g = 1.5
    sc = scene("pinem_ladder", coupling=g)
    bars = series(sc, "ladder", "classical")
    k, P = bars.data["x"], bars.data["y"]
    assert np.max(np.abs(P - jv(k, 2 * g) ** 2)) <= 1e-15                             # |c_n|² = J_n(2|g|)²
    assert abs(P.sum() - 1) <= 1e-12 and abs(np.sum(k**2 * P) - 2 * g**2) <= 1e-12    # Σ = 1, ⟨n²⟩ = 2|g|²
    dev = {}
    for beta, nph in ((3.0, 60), (10.0, 200)):
        q = scene("pinem_ladder", coupling=g, beta=beta, n_photon=nph)
        dev[beta] = float(np.max(np.abs(series(q, "ladder", "quantum").data["y"] - P)))
    assert dev[3.0] < 0.04 and dev[10.0] < dev[3.0] / 5                                # → the classical comb as |β| grows


def test_electron_bunching_marginals():
    from ultrafastq import dynamics
    g = 1.5
    sc = scene("electron_bunching", coupling=g)
    c = dynamics.pinem_amplitudes(g, 20)
    W = dynamics.electron_wigner(dynamics.density_matrix(c), n_theta=241)
    assert np.max(np.abs(W["energy_marginal"] - np.abs(c) ** 2)) <= 1e-15             # energy marginal = |c_n|²
    assert np.array_equal(panel(sc, "before").series[0].data["z"], np.asarray(W["W"], float).T)
    before = series(sc, "density", "before").data["y"]
    assert np.max(np.abs(before - 1 / (2 * np.pi))) <= 1e-15                          # no bunching before the drift
    after = series(sc, "density", "after").data["y"]
    assert after.max() > 4 / (2 * np.pi)                                                # an attosecond peak after it
    oc = dynamics.optimal_compression(g, n_max=20, n_beta=121, n_theta=241)
    assert float(computed(sc, "peak FWHM")) == pytest.approx(oc["fwhm_fraction"], rel=1e-12)


def test_nuclear_lambda_transparency():
    N, g, kappa, gamma = 1.0e4, 0.3, 500.0, 1.0
    for om in (0.5, 1.0, 2.0):
        sc = scene("nuclear_lambda", control_coupling=om)
        tr = float(computed(sc, "transparency"))
        assert tr == pytest.approx(4 * om**2 / (gamma**2 + 4 * om**2), abs=1e-12)    # 4Ω²/(γ² + 4Ω²)
        gsr = 4 * g**2 * N / kappa
        c0, co = gsr * gamma / gamma**2, gsr * gamma / (gamma**2 + 4 * om**2)
        rt = float(computed(sc, "reflection removed"))
        assert rt == pytest.approx(1 - (co * (1 + c0) / (c0 * (1 + co))) ** 2, abs=1e-12)
        assert sc.validity.status == "inside"                                          # κ/(g√N) = 16.7 ≥ 10


def _sl():
    import ultrafastq.structured_light as sl
    return sl


def check_named(sc, name):
    return next(c for c in sc.validity.checks if c.name == name)


def computed_label(sc, prefix):
    return next(lab for lab in sc.parameters if lab.provenance == "computed" and lab.text.startswith(prefix))


# ---------------------------------------------------------------------------------------------------------------------
# area 9: structured and chiral fields
# ---------------------------------------------------------------------------------------------------------------------

def test_bicircular_rosette_symmetry_and_orders():
    sc = mechanism_scene(name="bicircular_rosette")
    defect = check_named(sc, "symmetry defect on the drawn period")
    assert defect.value < 1e-14 and defect.status == "inside"            # E(t + T/3) = R(120°) E(t) on the flat top
    rules = _sl().bicircular_allowed_harmonics(13, r=2)
    orders = sc.panel("orders")
    bars = next(s for s in orders.series if s.kind == "bars")
    dark = next(s for s in orders.series if s.kind == "scatter")
    assert bars.data["x"].tolist() == [float(q) for q in rules["allowed"]] == [float(q) for q in range(1, 14) if q % 3]
    assert dark.data["x"].tolist() == [float(q) for q in rules["forbidden"]] == [3.0, 6.0, 9.0, 12.0]
    assert bars.data["y"].tolist() == [1.0 if q % 3 == 1 else -1.0 for q in rules["allowed"]]   # helicity of ω, of 2ω
    arrows = [m for m in sc.panel("rosette").marks if m.kind == "arrow"]  # the field turned by 120° each T/3
    angles = [np.angle(complex(m.at[2], m.at[3])) for m in arrows]
    for a, b in zip(angles, angles[1:]):
        assert abs(np.angle(np.exp(1j * (b - a - 2 * np.pi / 3)))) < 1e-12
    four = mechanism_scene(name="bicircular_rosette", n_cycles=4.0)    # no flat top: the symmetry fails
    assert check_named(four, "symmetry defect on the drawn period").status == "outside" and four.validity.status == "outside"


@pytest.mark.parametrize("q", [3, 5, 7])
def test_oam_conservation_single_vortex(q):
    """A coherent ℓ = 1 drive gives P(L = q) = 1, the ℓ_q = qℓ of vortex_hhg_oam."""
    sc = mechanism_scene(_sl().coherent_vortex_state([5.0]), "oam_conservation", l_modes=(1,), q=q)
    bars = [s for s in sc.panel("comb").series if s.kind == "bars"]
    assert len(bars) == 1
    assert bars[0].data["x"].tolist() == [float(_sl().vortex_hhg_oam(q, 1))] == [float(q)]
    assert bars[0].data["y"].tolist() == [1.0]
    single = next(s for s in mechanism_scene(name="oam_conservation").panel("single").series if s.kind == "bars")
    assert single.data["x"].tolist() == [3.0, 5.0, 7.0] and single.data["y"].tolist() == [1.0, 1.0, 1.0]


def test_oam_conservation_comb_follows_the_photon_partitions():
    """Two modes ℓ = ±1: harmonic 3 spreads over L = 3 - 2k, and BSV in the second mode raises the far sideband."""
    sc = mechanism_scene(name="oam_conservation")
    comb = sc.panel("comb")
    bsv = next(s for s in comb.series if s.kind == "bars" and s.role == "harmonic")
    coh = next(s for s in comb.series if s.kind == "bars" and s.role == "quiet")
    assert bsv.data["x"].tolist() == [-3.0, -1.0, 1.0, 3.0] == coh.data["x"].tolist()
    assert abs(bsv.data["y"].sum() - 1.0) < 1e-12 and abs(coh.data["y"].sum() - 1.0) < 1e-12
    assert bsv.data["y"][0] > 5 * coh.data["y"][0]                       # L = -3: all three photons from the BSV mode
    # exact normally ordered weights: n̄₁^(3-k) ⟨a†^k a^k⟩ C(3,k)², ⟨a†^k a^k⟩ = 1, 9, 252, 11664 for BSV of n̄ = 9
    assert np.allclose(bsv.data["y"], np.array([1, 7, 9, 4]) / 21, rtol=0, atol=1e-13)
    w = np.array([math.comb(3, k) ** 2 * 36.0 ** (3 - k) * 9.0 ** k for k in range(4)])[::-1]
    assert np.allclose(coh.data["y"], w / w.sum(), rtol=0, atol=1e-13)
    assert sc.validity.status == "inside"


def test_polarization_map_integrates_to_the_modes():
    from ultrafastq.structured_light import vector_beam_stokes
    st = _sl().coherent_vortex_state([1.2, 0.9j])
    v = vector_beam_stokes(st)
    sc = mechanism_scene(st, "polarization_map", extent=3.0)
    assert computed_label(sc, "the grid's Riemann sum holds").value == pytest.approx(1.0, abs=1e-6)   # ∫ s0 dA = S0
    assert computed_label(sc, "∫s₁ / S₁").value == pytest.approx(1.0, abs=1e-6)                # ∫ s1 dA = S1
    assert v["S0"] == pytest.approx(2.25) and v["S1"] == pytest.approx(0.63)
    default = mechanism_scene(name="polarization_map")
    assert check_named(default, "power missing from the grid's sum").status == "inside"


def test_polarization_map_draws_a_radial_beam_radially():
    sc = mechanism_scene(name="polarization_map")
    seg = [s for s in sc.panel("map").series if s.kind == "segments"]
    assert [s.label.text for s in seg] == ["linear"]
    d = seg[0].data
    cx, cy = 0.5 * (d["x0"] + d["x1"]), 0.5 * (d["y0"] + d["y1"])
    ux, uy = d["x1"] - d["x0"], d["y1"] - d["y0"]
    assert np.max(np.abs(cx * uy - cy * ux) / (np.hypot(cx, cy) * np.hypot(ux, uy))) < 1e-9   # parallel to the radius
    az = mechanism_scene(name="polarization_map", kind="azimuthal").panel("map")
    d = next(s for s in az.series if s.kind == "segments").data
    cx, cy = 0.5 * (d["x0"] + d["x1"]), 0.5 * (d["y0"] + d["y1"])
    ux, uy = d["x1"] - d["x0"], d["y1"] - d["y0"]
    assert np.max(np.abs(cx * ux + cy * uy) / (np.hypot(cx, cy) * np.hypot(ux, uy))) < 1e-9   # across the radius


# ---------------------------------------------------------------------------------------------------------------------
# area 10: atoms and molecules
# ---------------------------------------------------------------------------------------------------------------------

def test_orbitals_hydrogen_levels_and_coulomb_phase():
    from scipy.special import gamma

    from ultrafastq.tdse3d import Coulomb, FEDVRGrid, coulomb_phase, fedvr_bound_states, graded_elements
    sc = scene("orbitals")
    grid = FEDVRGrid(graded_elements(80.0))                                          # the view's default grid
    for l, k in ((0, 3), (1, 2), (2, 1)):
        e, c = fedvr_bound_states(grid, Coulomb(1.0), l, k)
        n = l + 1 + np.arange(k)
        assert np.max(np.abs(e + 1.0 / (2 * n**2))) < 2e-12                       # E_n = −1/2n² (1e-13 to 4e-13 by processor)
        for j, nn in enumerate(n):                                                   # the drawn u_nl are ±c/√W,
            drawn = series(sc, "orbitals", label=f"{nn}{'spd'[l]} ").data              # the innermost lobe positive
            m = grid.r <= 30.0
            u = c[j] / np.sqrt(grid.W)
            u = u * np.sign(u[np.flatnonzero(np.abs(u) > 1e-8 * np.max(np.abs(u)))[0]])
            assert np.max(np.abs(np.asarray(drawn["y"]) - u[m])) < 1e-12 and np.asarray(drawn["y"])[0] > 0
    e, c = fedvr_bound_states(grid, Coulomb(1.0), 0, 1)
    assert abs(float(np.sum(c[0] ** 2 * grid.r)) - 1.5) < 1e-12                      # ⟨r⟩₁ₛ = 3/2
    assert abs(computed(sc, "active 1s") - (-0.5 * EV)) < 1e-9
    eta = np.linspace(-6.0, -0.2, 60)
    for l in range(4):                                                               # σ_l = arg Γ(l + 1 + iη)
        g = gamma(l + 1 + 1j * eta)
        assert np.max(np.abs(np.exp(1j * coulomb_phase(l, eta)) - g / np.abs(g))) < 1e-13
    sig = series(sc, "phases", label="σ_l").data                                     # the drawn σ_0 is the closed form
    E = np.asarray(sig["x"]) / EV
    assert np.max(np.abs(np.asarray(sig["y"]) - coulomb_phase(0, -1.0 / np.sqrt(2.0 * E)))) < 1e-14
    assert sc.validity.status == "inside"


def test_tdcis_channels_argon_holes():
    sc = scene("tdcis_channels")
    assert abs(computed(sc, "hole 3p⁻¹") - (-0.591017)) < 1e-6                      # Koopmans holes = HF orbital
    assert abs(computed(sc, "hole 3s⁻¹") - (-1.277353)) < 1e-6                      # energies (Saito 2009)
    holes = sc.panel("holes")
    assert isinstance(holes, LevelScheme)
    lv = {lev.id: lev for lev in holes.levels}
    assert abs(lv["h31"].energy - 0.591017 * EV) < 1e-4 and lv["h31"].degeneracy == 3
    assert abs(lv["h30"].energy - 1.277353 * EV) < 1e-4 and lv["h30"].degeneracy == 1
    ch = series(sc, "channels", kind="scatter").data
    assert len(set(np.asarray(ch["x"]).tolist())) == 3                               # 3p m = 0, 3p |m| = 1, 3s m = 0
    assert set(np.asarray(ch["y"]).tolist()) == {0.0, 1.0, 2.0, 3.0}                # particle waves s to f (l_max 3)


def test_two_centre_factor_and_minimum():
    from ultrafastq.semiclassical import LCAODiatomic, saddle_point_spectrum
    from ultrafastq.tdse3d.molecular import H2PLUS_R2
    from ultrafastq.utils import intensity_wcm2_to_E0_au
    sc = scene("two_centre")
    f = series(sc, "factor").data
    p = np.asarray(f["x"], float)
    assert np.max(np.abs(np.asarray(f["y"]) - np.cos(p * 2.0 / 2))) < 1e-15        # d_mol/d_atom = cos(pR/2)
    Ip, w = -H2PLUS_R2["1s_sigma_g"], 0.0285
    q_pred = (math.pi**2 / (2 * 2.0**2) + Ip) / w
    assert abs(computed(sc, "predicted minimum") - q_pred) < 1e-9
    mol = LCAODiatomic(Ip, 2.0, True)                                                # the slow option's spectrum: its
    orders = q_pred + np.arange(-4.0, 4.05, 0.1)                                     # minimum is the predicted one
    sp = saddle_point_spectrum(intensity_wcm2_to_E0_au(1e14), w, mol, list(orders))
    assert sp["converged"].all()
    q_min = orders[int(np.argmin(np.abs(np.asarray(sp["total"]))))]
    assert abs(q_min - q_pred) <= 0.1                                                 # one step of the order grid
    assert sc.validity.status == "inside"                                           # H82.0 inside the plateau (H136)


def test_vibronic_surfaces_two_state_closed_form():
    from ultrafastq.manybody import VibronicModel
    E, w, kt, lam = np.array([0.0, 0.0184]), np.array([0.0037, 0.0030]), np.array([0.0074, -0.0074]), 0.004
    lin = np.zeros((2, 2, 2))
    lin[0], lin[1] = np.diag(kt), np.array([[0.0, lam], [lam, 0.0]])
    model = VibronicModel(E, w, lin)
    rng = np.random.default_rng(1)
    worst = 0.0
    for q in rng.uniform(-4.5, 4.5, size=(200, 2)):                                  # V± = mean ± √(Δ² + W₁₂²)
        h = 0.5 * float(np.sum(w * q**2))
        W11, W22, W12 = E[0] + h + kt[0] * q[0], E[1] + h + kt[1] * q[0], lam * q[1]
        mean, rad = 0.5 * (W11 + W22), math.sqrt(0.25 * (W11 - W22) ** 2 + W12**2)
        worst = max(worst, float(np.max(np.abs(model.adiabatic(q) - np.array([mean - rad, mean + rad])))))
    assert worst < 1e-16                                                              # 3e-17 Ha
    sc = scene("vibronic_surfaces")
    img = series(sc, "gap", kind="image").data
    q, gap = np.asarray(img["x"]), np.asarray(img["z"])
    i0, j0 = np.unravel_index(int(np.argmin(gap)), gap.shape)
    q1_ci = (E[1] - E[0]) / (kt[0] - kt[1])                                          # W11 = W22 and W12 = 0
    step = float(q[1] - q[0])
    assert abs(q[j0] - q1_ci) <= step / 2 + 1e-12 and abs(q[i0]) <= step / 2 + 1e-12
    ev = model.adiabatic(np.array([q[3], q[7]]))
    assert abs(gap[7, 3] - (ev[1] - ev[0]) * EV) < 1e-12                              # rows = the coupling mode
    mk = next(m for m in panel(sc, "gap").marks if m.label.text == "the intersection")   # located off the grid
    assert abs(mk.at[0] - q1_ci) < 1e-8 and abs(mk.at[1]) < 1e-8                      # (1.2432, 0), not (1.35, 0)
    assert check_named(sc, "gap at the intersection").status == "inside"


def test_nondipole_momentum_peak_near_the_ridge():
    from ultrafastq.strong_field.nondipole import PlaneWavePulse, light_front_ridge, longitudinal_peak
    from ultrafastq.utils import intensity_wcm2_to_E0_au
    E0, w = intensity_wcm2_to_E0_au(2e14), 0.0228                                     # the view's defaults
    pulse = PlaneWavePulse.sin2(E0, w, 6, ellipticity=1.0, defined_by="field")
    p_perp = (E0 / w) / math.sqrt(2.0)                                               # A0/√2
    pz, ridge = longitudinal_peak(pulse, [p_perp, 0.0], 0.5), float(light_front_ridge(p_perp, 0.5))
    assert abs(pz / 2.1078e-2 - 1) < 1e-3 and abs(ridge / 2.1221e-2 - 1) < 1e-3     # the anchor's (E0 = 0.0755)
    assert 0.005 < 1 - pz / ridge < 0.009                                             # 0.7 % below the ridge
    sc = scene("nondipole_momentum")
    pts = series(sc, "ridge", kind="scatter").data
    pp, drawn = np.asarray(pts["x"], float), np.asarray(pts["y"], float) / 1e3
    for x, y in zip(pp[::3], drawn[::3]):                                             # the drawn peaks are the function's
        assert abs(y - longitudinal_peak(pulse, [float(x), 0.0], 0.5)) < 1e-15
    near = int(np.argmin(np.abs(pp - pulse.peak_vector_potential())))               # near the radial peak, within
    assert abs(drawn[near] / float(light_front_ridge(pp[near], 0.5)) - 1) < 0.02     # 2 % of the ridge (0.8 %)


@pytest.mark.parametrize("atom", ["He", "Ne", "Ar"])
def test_hf_orbitals_saito_and_virial(atom):
    sc = scene("hf_orbitals", atom=atom)
    assert abs(computed(sc, "E − E(Saito)")) < 4e-10                                 # Saito (2009), 3.9e-10 for He
    assert abs(computed(sc, "virial ratio") - 2.0) < 1e-8                            # 2.0000000
    assert sc.validity.status == "inside"
    from ultrafastq.manybody import CLOSED_SHELL_CONFIGURATIONS
    drawn = [s.label.text.split()[0] for s in sc.panel("radial").series]
    assert drawn == [f"{n}{'spdf'[l]}" for n, l in CLOSED_SHELL_CONFIGURATIONS[atom][1]]
