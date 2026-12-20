"""Back-action slab by slab with exact photon bookkeeping, the density-length map of the fixed
driver, and the fidelity of the conditioned driver to the ideal kitten."""
import numpy as np

from ultrafastq.qed.conditioned_mixtures import conditioned_driver_wigner
from ultrafastq.qed.conditioning import conditioned_cat
from ultrafastq.qhhg.backaction_mixture import joint_driver_harmonic_mixture
from ultrafastq.qhhg.backaction_slabs import cat_fidelity, fixed_driver_map, slab_depletion, slab_shot

W, IP, Q = 0.057, 0.5792, 19


def eta(I):                                    # a convex ionization law per atom (saturating), W/cm^2
    I = np.asarray(I, float)
    return 1.0 - np.exp(-(I / 3e14) ** 6)


def amp(I):                                    # single-atom amplitude, |a|^2 photons per atom
    I = np.asarray(I, float)
    return 1e-9 * (I / 1.5e14) ** 2.5 * np.exp(0.3j * I / 1.5e14)


def test_bookkeeping_is_exact_per_slab_with_a_phase_mismatch():
    r = slab_shot(4e14, 2e12, ionization_fn=eta, amplitude_fn=amp, q=Q, Ip=IP, omega=W, n_atoms=3e11, n_slabs=50, length_mm=2.0,
                  phase_mismatch_per_mm=2.0)
    assert abs((r["n_in"] - r["n_out"]) - (r["lost_to_ionization"] + Q * r["harmonic_photons"])) < 1e-9 * r["n_in"]
    assert np.all(np.diff(r["intensity_in_slabs"]) <= 0)            # the driver only weakens


def test_phase_mismatch_gives_the_discrete_sinc():
    const = lambda I: 1e-9 + 0j                                       # noqa: E731
    none = lambda I: 0.0                                              # noqa: E731
    n, L, dk = 40, 1.0, np.pi
    r = slab_shot(1e14, 1e15, ionization_fn=none, amplitude_fn=const, q=Q, Ip=IP, omega=W, n_atoms=1e10, n_slabs=n, length_mm=L,
                  phase_mismatch_per_mm=dk)
    z = (np.arange(n) + 0.5) * L / n
    exact = abs((1e10 / n) * 1e-9 * np.exp(1j * dk * z).sum()) ** 2
    assert abs(r["harmonic_photons"] / exact - 1) < 1e-12


def test_one_slab_is_the_joint_mixture_and_slabs_lower_strong_depletion():
    kw = dict(mean_photons=2e12, ionization_fn=eta, amplitude_fn=amp, q=Q, Ip=IP, omega=W, n_modes=1.0, n_nodes=400, tail=1e-9)
    weak = slab_depletion(1.5e14, n_atoms=1e9, **kw)
    j = joint_driver_harmonic_mixture(lambda I: np.abs(1e9 * amp(I)) ** 2, eta, Q, mean_photons=2e12, mean_intensity_wcm2=1.5e14, Ip=IP,
                                      omega=W, n_atoms=1e9, n_modes=1.0, n_nodes=400, tail=1e-9)
    assert abs(weak["depletion_fraction_one_slab"] / j["depletion_fraction"] - 1) < 1e-9
    assert abs(weak["depletion_fraction"] / weak["depletion_fraction_one_slab"] - 1) < 0.05      # weak: the slabs change little
    strong = slab_depletion(1.5e14, n_atoms=1e12, **kw)
    # one slab pays for all atoms at the entrance intensity, more photons than the driver has; the slabs, with the feedback
    # of the depleted driver, deplete it without overshoot
    assert strong["depletion_fraction_one_slab"] > 1.0 and 0.1 < strong["depletion_fraction"] < 1.0
    assert np.all(strong["shot_depletion"] <= 1.0)


def test_density_length_map_scales_as_the_atom_number_where_depletion_is_weak():
    m = fixed_driver_map([10.0, 40.0], np.geomspace(0.01, 100.0, 25), mode_area=1e-6, mean_intensity_wcm2=1.5e14, mean_photons=2e12,
                         ionization_fn=eta, amplitude_fn=lambda I: 0.0, q=Q, Ip=IP, omega=W, coherent=True, n_slabs=16)
    lt = m["length_at_tolerance_mm"]
    assert np.all(np.isfinite(lt)) and abs(lt[0] / lt[1] / 4.0 - 1) < 0.02
    assert np.all(np.diff(m["depletion_fraction"], axis=1) > 0) and m["verdict"][0, 0] == "valid"


def test_cat_fidelity_closed_form_against_the_wigner_overlap():
    alphas, weights, deltas = [0.3, -0.2 + 0.1j, 0.5j], [0.5, 0.3, 0.2], [0.8, 0.9, 0.7 + 0.2j]
    ref = (0.1 + 0.1j, 0.8)
    f = cat_fidelity(alphas, weights, deltas, reference=ref)["fidelity"]
    x = np.linspace(-7, 7, 561)
    p = np.linspace(-7, 7, 561)
    Wr = conditioned_driver_wigner(alphas, weights, deltas, x, p)
    Wc = conditioned_cat(*ref).wigner(x, p)
    f_w = 2 * np.pi * np.sum(Wr * Wc) * (x[1] - x[0]) * (p[1] - p[0])
    assert abs(f - f_w) < 1e-8
    assert abs(cat_fidelity([0.4], [1.0], [0.8], reference=(0.4, 0.8))["fidelity"] - 1) < 1e-12


def test_a_bright_fluctuating_driver_keeps_the_kitten_only_in_its_own_frame():
    a = np.linspace(-250, 250, 201)                                  # amplitude spread 50 (a dim driver: ~1e6 for a bright one)
    w = np.exp(-0.5 * (a / 50.0) ** 2)
    fixed = cat_fidelity(a, w, 1.0, frame="fixed")["fidelity"]
    shot = cat_fidelity(a, w, 1.0 + 0.0004 * a, frame="shot")["fidelity"]
    assert fixed < 0.03 and shot > 0.95
