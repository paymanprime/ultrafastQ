"""The 14 result plots restyled through the shared panels.

``tests/test_viz.py`` keeps its 23 tests unchanged; this file checks what the restyle adds: the library's objects
accepted, no rcParam changed by a call, rasterized meshes and SVG under 150 kB, each plot within its budget, and the
regressions of F14 (Wigner orientation per source), F15 (plot_buildup's layout), F16 (the JSA's ridge) and F17 (vector
meshes), with plot_experiment's joint normalization and badge and plot_sideband_comb's axis."""

import io
import time

import pytest

pytest.importorskip("matplotlib")

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from ultrafastq import viz  # noqa: E402
from ultrafastq.drivers import BSVDriver, CoherentDriver, ThermalDriver  # noqa: E402
from ultrafastq.utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au  # noqa: E402

E0, W = intensity_wcm2_to_E0_au(1.5e14), wavelength_nm_to_omega_au(800.0)

from ultrafastq.viz.testing import PLOT_NAMES as PLOT_EXAMPLES  # noqa: E402


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def _image(ax):
    return next(c for c in ax.collections if getattr(c, "get_array", None) is not None and c.get_array() is not None)


def _peak(ax):
    """(x, p) of the largest value of a Wigner image."""
    img = _image(ax)
    W = np.asarray(img.get_array()).reshape(img._coordinates.shape[0] - 1, img._coordinates.shape[1] - 1) \
        if hasattr(img, "_coordinates") else None
    coords = img._coordinates
    xc = 0.5 * (coords[0, 1:, 0] + coords[0, :-1, 0])
    yc = 0.5 * (coords[1:, 0, 1] + coords[:-1, 0, 1])
    i, j = np.unravel_index(np.argmax(W), W.shape)
    return float(xc[j]), float(yc[i])


def _run():
    from ultrafastq.experiment import run_experiment
    from ultrafastq.media import GasJet
    return run_experiment(BSVDriver(1), GasJet(0.579), E0, W, n_samples=8)


# ---------------------------------------------------------------------------------------------------------------------
# F14: every source is drawn with rows = p
# ---------------------------------------------------------------------------------------------------------------------

def test_wigner_orients_every_source():
    from ultrafastq.nongaussian import SumOfGaussians
    from ultrafastq.states import GaussianState
    x = np.linspace(-5, 5, 101)
    ax = viz.plot_wigner(SumOfGaussians.coherent(1.5), x=x, show_negativity=False)
    px, pp = _peak(ax)
    assert px == pytest.approx(np.sqrt(2) * 1.5, abs=0.11) and pp == pytest.approx(0.0, abs=0.11)   # not transposed
    ax = viz.plot_wigner(GaussianState.coherent(1.5), x=x, show_negativity=False)
    assert _peak(ax)[0] == pytest.approx(np.sqrt(2) * 1.5, abs=0.11)
    xs, ps = np.linspace(-5, 5, 81), np.linspace(-3, 3, 61)
    Wxy = GaussianState.coherent(1.5).wigner(xs, ps)                                   # rows = p
    assert Wxy.shape == (61, 81)
    a = viz.plot_wigner(Wxy, x=xs, p=ps, show_negativity=False)
    b = viz.plot_wigner(Wxy.T, x=xs, p=ps, show_negativity=False, indexing="ij")
    assert np.array_equal(np.asarray(_image(a).get_array()), np.asarray(_image(b).get_array()))
    with pytest.raises(ValueError, match="indexing"):
        viz.plot_wigner(Wxy.T, x=xs, p=ps)                                             # rows = x given as rows = p


def test_wigner_takes_multimode_phasespace_and_driver_states():
    from ultrafastq.gaussian_multimode import MultimodeGaussianState
    from ultrafastq.phasespace import squeezed_vacuum
    st = MultimodeGaussianState(np.array([0.0, 0.0, 2.0, 0.0]), 0.5 * np.eye(4))
    ax = viz.plot_wigner(st, mode=1, show_negativity=False)
    assert _peak(ax)[0] == pytest.approx(2.0, abs=0.06)                                 # mode 1's mean
    ax = viz.plot_wigner(squeezed_vacuum(0.5), show_negativity=False)
    assert ax.get_xlabel() == "x"
    ax = viz.plot_wigner(CoherentDriver(), show_negativity=False)
    assert ax.get_ylabel() == "p"


# ---------------------------------------------------------------------------------------------------------------------
# objects accepted (§5.2)
# ---------------------------------------------------------------------------------------------------------------------

def test_photon_statistics_takes_drivers_and_states():
    from ultrafastq.nongaussian import PolyGaussianState
    from ultrafastq.qhhg import HarmonicState
    ax = viz.plot_photon_statistics({"thermal": ThermalDriver()}, nbar=2.0, n_max=80)
    labels = [t.get_text() for t in ax.get_legend().get_texts()]
    assert any("thermal" in lb and "g²=2.00" in lb for lb in labels)
    ax = viz.plot_photon_statistics({"fock 1": PolyGaussianState.fock(1),
                                     "harmonic": HarmonicState.from_photon_state(np.array([0.6, 0.0, 0.8]), (3,))},
                                    n_max=6)
    lines = ax.get_lines()
    assert np.nanmax(lines[0].get_ydata()) == pytest.approx(1.0)                       # |1⟩: P(1) = 1
    x, y = lines[1].get_xdata(), lines[1].get_ydata()                                  # a step per photon number
    assert y[np.flatnonzero(np.isclose(x, 1.5))[-1]] == pytest.approx(0.64)             # 0.6|0⟩ + 0.8|2⟩: P(2), n ∈ [1.5, 2.5]
    assert {ln.get_color() for ln in lines[:2]} == {lines[0].get_color()}              # one colour, the quantum one
    with pytest.raises(TypeError, match="nbar"):
        viz.plot_photon_statistics(ThermalDriver())


def test_intensity_distribution_takes_drivers():
    ax = viz.plot_intensity_distribution([CoherentDriver(), ThermalDriver(), BSVDriver(1)])
    assert len(ax.get_lines()) == 3 and ax.get_yscale() == "log"
    tw = viz.plot_intensity_distribution([BSVDriver(1, statistics="twin_beam")])
    th = viz.plot_intensity_distribution([("thermal", 1, "thermal")])
    assert np.allclose(tw.get_lines()[0].get_ydata(), th.get_lines()[0].get_ydata(), equal_nan=True)  # F6


def test_spectra_take_typed_results_and_runs_and_normalize_jointly():
    run = _run()
    from ultrafastq.results import Spectrum
    typed = Spectrum.from_run(run)
    each = viz.plot_spectra({"run": run, "typed": typed, "pair": (run["harmonics"], run["classical_spectrum"])})
    assert len(each.get_lines()) == 3
    assert [max(ln.get_ydata()) for ln in each.get_lines()] == pytest.approx([1.0, 1.0, 1.0])
    joint = viz.plot_spectra({"q": run, "c": (run["harmonics"], run["classical_spectrum"])}, normalize="joint")
    a, b = (max(ln.get_ydata()) for ln in joint.get_lines())
    assert a / b == pytest.approx(run["spectrum"].max() / run["classical_spectrum"].max())


def test_experiment_plot_is_joint_with_its_badge():
    run = _run()
    ax = viz.plot_experiment(run)
    q, c = ax.get_lines()[:2]
    assert max(q.get_ydata()) / max(c.get_ydata()) == pytest.approx(run["spectrum"].max() / run["classical_spectrum"].max())
    assert "joint" in ax.get_ylabel()
    # the run's own badge, its nodes' limits included
    from ultrafastq.viz.mechanism_render import badge_reason, badge_text
    badge = [t for t in ax.texts if t.get_gid() == "badge"]
    v = viz.badge_of(run)
    why = badge_reason(v)          # the check that sets it, on a line of its own
    assert badge and badge[0].get_text() == badge_text(v) + (f"\n{why[2:]}" if why else "")
    assert "top node I/I_BSI" in {c.name for c in viz.badge_of(run).checks}
    from ultrafastq.results import Spectrum
    assert len(viz.plot_experiment(Spectrum.from_run(run)).get_lines()) == 4


def test_schmidt_weights_take_schmidt_results_and_low_rank_states():
    from ultrafastq.viz.testing import view_class_example
    sr = view_class_example("modes.SchmidtResult")
    ax = viz.plot_schmidt_weights(sr)
    assert f"K = {sr.K:.2f}" in ax.get_title() and len(ax.patches) == min(len(sr.weights), 12)
    lr = view_class_example("hybrid.LowRankHybridState")
    ax = viz.plot_schmidt_weights(lr)
    w = np.asarray(lr.schmidt_weights())
    assert f"K = {1 / np.sum(w ** 2):.2f}" in ax.get_title()


def test_sideband_comb_takes_interactions_and_amplitudes_and_tops_at_twice_the_peak():
    qt = pytest.importorskip("qutip")
    from ultrafastq.dynamics import QPinemInteraction, pinem_amplitudes
    pin = QPinemInteraction(g=0.05, n_electron=8, n_photon=40)
    st = qt.coherent(40, 4.0)
    P = pin.sideband_probabilities(st)
    ax = viz.plot_sideband_comb(pin, state=st)
    assert len(ax.patches) == len(P) and ax.get_ylim()[1] == pytest.approx(2.0 * P.max())
    c = pinem_amplitudes(0.8, n_max=8)
    ax = viz.plot_sideband_comb(c)
    assert [p.get_height() for p in ax.patches] == pytest.approx(list(np.abs(c) ** 2))


def test_homodyne_tomogram_takes_a_phasespace_state():
    from ultrafastq.phasespace import squeezed_vacuum
    from ultrafastq.states import GaussianState
    ph = np.linspace(0, np.pi, 11)
    ps = squeezed_vacuum(0.5)                                  # vacuum variance ¼: its covariance doubled is ½'s
    a = viz.plot_homodyne_tomogram(ps, phases=ph)
    b = viz.plot_homodyne_tomogram(GaussianState(np.zeros(2), 2.0 * ps.cov_real("W")), phases=ph)
    assert np.allclose(np.asarray(_image(a).get_array()), np.asarray(_image(b).get_array()))


# ---------------------------------------------------------------------------------------------------------------------
# F15, F16, F17
# ---------------------------------------------------------------------------------------------------------------------

def test_buildup_lays_out_its_own_figure_and_opens_none():
    pytest.importorskip("qutip")
    from ultrafastq.dynamics import harmonic_buildup
    out = harmonic_buildup(B=0.1, C=0.0, D=0.0, n_max=20, t_final=0.5, n_t=10)
    other, oax = plt.subplots(1, 2)
    before = [tuple(a.get_position().bounds) for a in oax]
    fig = matplotlib.figure.Figure()
    axes = [fig.add_subplot(1, 3, k) for k in (1, 2, 3)]
    n_figs = len(plt.get_fignums())
    plt.figure(other.number)                                   # another figure is pyplot's current one
    viz.plot_buildup(out, axes=axes)
    assert len(plt.get_fignums()) == n_figs                     # no pyplot figure opened
    assert [tuple(a.get_position().bounds) for a in oax] == before
    assert axes[2].get_ylabel().startswith("squeezing")


def test_jsa_draws_its_energy_ridge():
    from ultrafastq.theory import sfpg_jsa
    from ultrafastq.theory.sfpg import sfpg_energy_ridge
    ws = np.linspace(0.05, 1.4, 100)
    jsa = sfpg_jsa(ws, ws, q=1, omega0=1.0, pump_sigma=0.02)
    ax = viz.plot_jsa(jsa, ws, ws)
    r = sfpg_energy_ridge(jsa, ws, ws)
    halo, ridge = ax.get_lines()[:2]                          # dashed ink on a paper halo
    x, y = np.asarray(ridge.get_xdata(), float), np.asarray(ridge.get_ydata(), float)
    ok = np.isfinite(y)
    assert np.allclose(x[ok] + y[ok], r["sum_mean"]) and (~ok).any()     # broken across the JSA's support
    assert np.array_equal(np.isfinite(np.asarray(halo.get_ydata(), float)), ok)
    text = [t.get_text() for t in ax.texts if "|JSA|²-weighted" in t.get_text()]
    assert text and f"{r['sum_mean']:.4g}" in text[0] and f"{r['sum_std']:.2g}" in text[0]
    ax2 = viz.plot_jsa(lambda a, b: sfpg_jsa(a, b, q=1, omega0=1.0, pump_sigma=0.02), ws, ws)
    assert np.array_equal(np.asarray(_image(ax).get_array()), np.asarray(_image(ax2).get_array()))
    with pytest.raises(ValueError, match="rows = ω_i"):
        viz.plot_jsa(sfpg_jsa(ws, ws[:50], q=1, omega0=1.0, pump_sigma=0.02).T, ws, ws[:50])


def test_wigner_grid_follows_a_displaced_state():
    """The README's example: a cat conditioned at α = 5 lies at x ≈ 7-9, outside a fixed grid of ±6, which would draw
    its edge and annotate the negativity as 0. The grid follows the state, and the annotated
    negativity ∫|W| − 1 is that of the centred kitten (|δ⟩ − e^{-|δ|²/2}|0⟩, normalized) computed by QuTiP."""
    from ultrafastq.qed import conditioned_cat
    from ultrafastq.states.core import wigner_negativity
    d = 1.5 + 0.8j
    ax = viz.plot_wigner(conditioned_cat(alpha=5.0 + 0j, delta_alpha=d))
    x0, x1 = ax.get_xlim()
    assert x0 < np.sqrt(2) * 5.0 and x1 > np.sqrt(2) * 6.5                         # both components inside
    shown = float(next(t.get_text() for t in ax.texts if "negativity" in t.get_text()).split("=")[1])
    qt = pytest.importorskip("qutip")
    psi = (qt.coherent(40, d) - np.exp(-abs(d) ** 2 / 2) * qt.basis(40, 0)).unit()
    xs = np.linspace(-6.0, 6.0, 401)
    ref = wigner_negativity(np.asarray(qt.wigner(psi, xs, xs)), xs, xs)
    assert ref > 0.1 and shown == pytest.approx(ref, abs=2e-3)
    ax = viz.plot_wigner(qt.coherent(60, 5.0))                                     # a QuTiP state off the origin
    assert ax.get_xlim()[0] < np.sqrt(2) * 5.0 < ax.get_xlim()[1]


def test_image_meshes_are_rasterized_and_svgs_small():
    from ultrafastq.qed import CoherentSuperposition
    ax = viz.plot_wigner(CoherentSuperposition([2.0 + 0j, -2.0 + 0j], [1.0, 1.0]))
    assert _image(ax).get_rasterized()
    buf = io.StringIO()
    ax.figure.savefig(buf, format="svg")
    assert len(buf.getvalue()) < 150_000                                              # 10.8 MB as vector paths
    assert "<image" in buf.getvalue()


# ---------------------------------------------------------------------------------------------------------------------
# the rules of every plot: no rcParam changed, dpi pinned, within budget
# ---------------------------------------------------------------------------------------------------------------------

def _cases():
    from ultrafastq.expdesign import rabbitt_sidebands
    from ultrafastq.measure import gaussian_wavepacket, kraken_signal, photoelectron_density_matrix, spin_orbit_channels
    from ultrafastq.qed import CoherentSuperposition
    from ultrafastq.qhhg import photon_statistics_force
    from ultrafastq.semiclassical import classical_trajectories, ponderomotive_energy
    from ultrafastq.states import GaussianState, coherent_pn, thermal_pn
    from ultrafastq.theory import sfpg_jsa, sfpg_schmidt_analysis
    run = _run()
    E = np.linspace(0, 10, 201)
    rho = photoelectron_density_matrix(E, [gaussian_wavepacket(E, 5.0, 0.6)])
    d = np.linspace(0, 40, 80)
    ws = np.linspace(0.05, 1.4, 100)
    dl = np.linspace(0, 300, 400)
    return {
        "plot_wigner": lambda: viz.plot_wigner(CoherentSuperposition([2.0 + 0j, -2.0 + 0j], [1.0, 1.0])),
        "plot_photon_statistics": lambda: viz.plot_photon_statistics({"c": coherent_pn(2.0, 40),
                                                                      "t": thermal_pn(4.0, 300)}),
        "plot_intensity_distribution": lambda: viz.plot_intensity_distribution([CoherentDriver(), BSVDriver(1)]),
        "plot_spectra": lambda: viz.plot_spectra({"a": run}),
        "plot_experiment": lambda: viz.plot_experiment(run),
        "plot_trajectories": lambda: viz.plot_trajectories(classical_trajectories(E0, W, n_phases=300, n_t=1200),
                                                           up=ponderomotive_energy(E0, W)),
        "plot_trajectories (force)": lambda: viz.plot_trajectories(photon_statistics_force(E0, W, 0.3 * E0)),
        "plot_density_matrix": lambda: viz.plot_density_matrix(spin_orbit_channels(E, 5.0, 0.5, splitting=2.0), E),
        "plot_kraken_traces": lambda: viz.plot_kraken_traces(kraken_signal(rho, E, 8 * (E[1] - E[0]), d), E, d),
        "plot_homodyne_tomogram": lambda: viz.plot_homodyne_tomogram(GaussianState.squeezed_vacuum(0.9),
                                                                     phases=np.linspace(0, np.pi, 31)),
        "plot_schmidt_weights": lambda: viz.plot_schmidt_weights(sfpg_schmidt_analysis(sfpg_jsa(ws, ws, q=3,
                                                                                                omega0=0.4,
                                                                                                pump_sigma=0.01))),
        "plot_sideband_comb": lambda: viz.plot_sideband_comb(np.exp(-0.5 * np.arange(-8, 9) ** 2)),
        "plot_jsa": lambda: viz.plot_jsa(sfpg_jsa(ws, ws, q=1, omega0=1.0, pump_sigma=0.02), ws, ws),
        "plot_rabbitt": lambda: viz.plot_rabbitt(rabbitt_sidebands(dl, 0.057, atomic_phase=0.4), dl),
    }


def test_no_plot_changes_an_rcparam_and_each_pins_its_dpi():
    mpl.rcParams["figure.dpi"] = 200                            # the environment's matplotlibrc sets 200
    try:
        for name, fn in _cases().items():
            before = dict(mpl.rcParams)
            ax = fn()
            fig = ax.figure
            changed = [k for k, v in mpl.rcParams.items() if before.get(k) != v]
            assert changed == [], (name, changed)
            assert fig.dpi == 100, (name, fig.dpi)
            plt.close("all")
    finally:
        mpl.rcParams["figure.dpi"] = mpl.rcParamsDefault["figure.dpi"]


def test_every_plot_within_its_budget_and_svg_size():
    for name, fn in _cases().items():
        fn()
        plt.close("all")                                        # warm
        t0 = time.perf_counter()
        ax = fn()
        buf = io.BytesIO()
        ax.figure.savefig(buf, format="png", dpi=100)
        ms = 1e3 * (time.perf_counter() - t0)
        svg = io.StringIO()
        ax.figure.savefig(svg, format="svg")
        assert ms < 3 * 300, (name, ms)                          # a factor-3 margin on 300 ms
        assert len(svg.getvalue()) < 150_000, (name, len(svg.getvalue()))
        plt.close("all")


@pytest.mark.parametrize("name", PLOT_EXAMPLES)
def test_plots_draw_without_overlaps(name):
    """The 14 plots at their examples, in the three themes: no text over another, none outside the figure."""
    from ultrafastq.viz import testing as T
    for theme in ("notebook", "paper", "dark"):
        with viz.style(theme):
            fig = T._plot_example(name)
        try:
            ax = fig.axes[0]
            assert T.label_overlaps(ax, deep=True) == [], (name, theme, T.label_overlaps(ax, deep=True))
            assert T.text_outside(ax, deep=True) == [], (name, theme, T.text_outside(ax, deep=True))
        finally:
            plt.close(fig)
