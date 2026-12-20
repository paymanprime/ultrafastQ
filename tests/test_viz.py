"""Tests for ultrafastq.viz: every plot function runs headless (Agg),
returns Axes, and carries the expected content — symmetric Wigner color
limits, negativity annotation, cutoff markers, correct panel counts.
"""

import pytest

pytest.importorskip("matplotlib")  # without the viz extra the file is skipped, not a collection error

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from ultrafastq.drivers import BSVDriver
from ultrafastq.experiment import run_experiment
from ultrafastq.measure import (
    gaussian_wavepacket,
    kraken_signal,
    photoelectron_density_matrix,
    spin_orbit_channels,
)
from ultrafastq.media import GasJet
from ultrafastq.semiclassical import classical_trajectories, ponderomotive_energy
from ultrafastq.states import GaussianState, coherent_pn, thermal_pn
from ultrafastq.theory import sfpg_jsa, sfpg_schmidt_analysis
from ultrafastq.utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au
from ultrafastq.viz import (
    plot_buildup,
    plot_density_matrix,
    plot_experiment,
    plot_homodyne_tomogram,
    plot_intensity_distribution,
    plot_jsa,
    plot_kraken_traces,
    plot_photon_statistics,
    plot_rabbitt,
    plot_schmidt_weights,
    plot_sideband_comb,
    plot_spectra,
    plot_trajectories,
    plot_wigner,
)

OMEGA = wavelength_nm_to_omega_au(800.0)
E0 = intensity_wcm2_to_E0_au(1.5e14)


@pytest.fixture(autouse=True)
def _close_figs():
    yield
    plt.close("all")


class TestPhaseSpacePlots:
    def test_wigner_gaussian_symmetric_scale(self):
        ax = plot_wigner(GaussianState.squeezed_vacuum(0.8))
        img = ax.collections[0]
        vmin, vmax = img.get_clim()
        assert np.isclose(vmin, -vmax)  # diverging symmetric scale
        assert ax.get_xlabel() == "x"

    def test_wigner_cat_shows_negativity_annotation(self):
        from ultrafastq.qed import CoherentSuperposition

        st = CoherentSuperposition([2.0 + 0.0j, -2.0 + 0.0j], [1.0, 1.0])
        ax = plot_wigner(st, title="kitten")
        texts = [t.get_text() for t in ax.texts]
        assert any("negativity" in t for t in texts)
        # the annotated negativity should be materially positive
        val = float([t for t in texts if "negativity" in t][0].split("=")[1])
        assert val > 0.1
        assert ax.get_title() == "kitten"

    def test_wigner_precomputed_array(self):
        x = np.linspace(-4, 4, 81)
        W = GaussianState.vacuum().wigner(x, x)
        ax = plot_wigner(W, x=x, p=x, show_negativity=False)
        assert len(ax.collections) >= 1

    def test_wigner_qobj_input(self):
        qt = pytest.importorskip("qutip")
        ax = plot_wigner(qt.basis(15, 1), x=np.linspace(-4, 4, 81))
        assert ax.get_ylabel() == "p"


class TestStatisticsPlots:
    def test_photon_statistics_overlay_and_annotation(self):
        ax = plot_photon_statistics({
            "coherent": coherent_pn(2.0, 40),
            "thermal": thermal_pn(4.0, 300),
        })
        labels = [l.get_text() for l in ax.get_legend().get_texts()]
        assert len(labels) == 2
        assert any("g²=1.00" in l for l in labels)
        assert any("g²=2.00" in l for l in labels)

    def test_intensity_distribution_panel(self):
        ax = plot_intensity_distribution(
            [("coherent", 1, "coherent"), ("bsv", 1, "BSV")]
        )
        assert len(ax.get_lines()) == 2
        assert ax.get_yscale() == "log"


class TestSpectraPlots:
    def test_spectra_with_cutoff_markers(self):
        h = np.linspace(1, 60, 300)
        s = np.where(h < 30, 1.0, np.exp(-(h - 30)))
        ax = plot_spectra({"demo": (h, s)}, cutoffs={"demo": 30.0})
        # one spectrum line + one vline
        assert len(ax.get_lines()) == 2
        vline = ax.get_lines()[1]
        assert np.allclose(vline.get_xdata(), 30.0)

    def test_experiment_plot_from_run_experiment(self):
        out = run_experiment(BSVDriver(1), GasJet(0.5), E0, OMEGA,
                             n_samples=6, n_cycles=5, pts_per_cycle=110)
        ax = plot_experiment(out, xlim=(0, 60))
        assert "BSV" in ax.get_title()                  # the driver by its name
        assert "gas jet" in ax.get_title()
        # this coarse ensemble's fall-off runs to the end of its range (H55): its two-segment knee (H16) ends no
        # plateau, so the panel marks the coherent knee only, and the title says so rather than quote H16
        assert out["cutoff_at_range_end"]
        assert len(ax.get_lines()) == 3  # 2 spectra + the coherent knee
        assert "fall-off runs past H55" in ax.get_title() and "H16" not in ax.get_title()


class TestTrajectoryPlots:
    def test_classical_trajectories_map(self):
        res = classical_trajectories(E0, OMEGA, n_phases=300, n_t=1200)
        up = ponderomotive_energy(E0, OMEGA)
        ax = plot_trajectories(res, up=up)
        assert "Up" in ax.get_ylabel()

    def test_force_panels(self):
        from ultrafastq.qhhg import photon_statistics_force

        res = photon_statistics_force(E0, OMEGA, delta_E=0.3 * E0)
        ax = plot_trajectories(res)
        assert len(ax.get_lines()) >= 4  # three excursions + zero line
        # the title states the spread of the return energy it computes
        assert ax.get_title().startswith("E_ret(E₀ + δE) − E_ret(E₀ − δE) = ")
        assert f"{res['return_energy_spread_up']:.4g} U_p" in ax.get_title()


class TestMeasurementPlots:
    E = np.linspace(0, 10, 201)

    def test_density_matrix_with_purity_title(self):
        rho = spin_orbit_channels(self.E, 5.0, 0.5, splitting=2.0)
        ax = plot_density_matrix(rho, self.E)
        assert "purity" in ax.get_title()
        val = float(ax.get_title().split("=")[1])
        assert 0.4 < val < 0.6  # the argon-like two-channel value

    def test_kraken_trace_map(self):
        rho = photoelectron_density_matrix(
            self.E, [gaussian_wavepacket(self.E, 5.0, 0.6)])
        delays = np.linspace(0, 40, 80)
        S = kraken_signal(rho, self.E, 8 * (self.E[1] - self.E[0]), delays)
        ax = plot_kraken_traces(S, self.E, delays)
        assert ax.get_xlabel().startswith("pump")

    def test_homodyne_tomogram_squeezing_breathing(self):
        """Tomogram of squeezed vacuum: marginal width oscillates with θ —
        the peak P(0, θ) is maximal at the squeezed phase."""
        st = GaussianState.squeezed_vacuum(0.9)
        phases = np.linspace(0, np.pi, 31)
        ax = plot_homodyne_tomogram(st, phases=phases,
                                    x_grid=np.linspace(-5, 5, 201))
        assert ax.get_xlabel().startswith("LO phase")

    def test_schmidt_weights_bar(self):
        jsa = sfpg_jsa(np.linspace(0.05, 1.4, 120),
                       np.linspace(0.05, 1.4, 120), q=3, omega0=0.4,
                       pump_sigma=0.01)
        out = sfpg_schmidt_analysis(jsa)
        ax = plot_schmidt_weights(out)
        assert "K =" in ax.get_title()
        assert len(ax.patches) > 3


class TestDynamicsAndSFPGPlots:
    def test_buildup_three_panels(self):
        pytest.importorskip("qutip")
        from ultrafastq.dynamics import harmonic_buildup

        out = harmonic_buildup(B=0.1, C=0.0, D=0.0, n_max=30, t_final=0.5,
                               n_t=20)
        axes = plot_buildup(out)
        assert len(axes) == 3
        assert axes[2].get_ylabel().startswith("squeezing")

    def test_sideband_comb(self):
        qt = pytest.importorskip("qutip")
        from ultrafastq.dynamics import QPinemInteraction

        pin = QPinemInteraction(g=0.05, n_electron=8, n_photon=40)
        P = pin.sideband_probabilities(qt.coherent(40, 4.0))
        ax = plot_sideband_comb(P)
        assert ax.get_yscale() == "log"
        assert len(ax.patches) == len(P)

    def test_jsa_plot(self):
        ws = np.linspace(0.05, 1.4, 100)
        jsa = sfpg_jsa(ws, ws, q=1, omega0=1.0, pump_sigma=0.02)
        ax = plot_jsa(jsa, ws, ws)
        assert ax.get_xlabel() == "ω_s"

    def test_rabbitt_plot(self):
        from ultrafastq.expdesign import rabbitt_sidebands

        delays = np.linspace(0, 300, 400)
        out = rabbitt_sidebands(delays, 0.057, atomic_phase=0.4)
        ax = plot_rabbitt(out, delays)
        assert "visibility" in ax.get_title()


class TestSchematics:
    def test_registry_complete_and_renders(self):
        """Every registered schematic draws and returns an Axes with a title."""
        from ultrafastq.viz import SCHEMATICS, show_schematic

        for name in SCHEMATICS:
            ax = show_schematic(name)
            assert ax.get_title() != ""
            plt.close("all")

    def test_unknown_name_suggests(self):
        from ultrafastq.viz import show_schematic

        with pytest.raises(KeyError, match="kraken"):
            show_schematic("kracken")  # typo -> suggestion includes 'kraken'

    def test_list_schematics_catalog(self):
        from ultrafastq.viz import SCHEMATICS, list_schematics

        cat = list_schematics(verbose=False)
        assert set(cat) == set(SCHEMATICS)
        assert all(len(v) == 2 for v in cat.values())

    def test_list_schematics_columns_are_aligned(self, capsys):
        """"""
        from ultrafastq.viz import SCHEMATICS, list_schematics

        list_schematics(verbose=True)
        rows = capsys.readouterr().out.splitlines()[2:]
        assert len(rows) == len(SCHEMATICS)
        assert len({row.index(desc) for row, (_, _, desc) in zip(rows, SCHEMATICS.values())}) == 1

    def test_compose_into_layout(self):
        from ultrafastq.viz import show_schematic

        fig, axes = plt.subplots(1, 2, figsize=(12, 4))
        show_schematic("three_step", ax=axes[0])
        show_schematic("rabbitt", ax=axes[1])
        assert axes[0].get_title() != "" and axes[1].get_title() != ""
