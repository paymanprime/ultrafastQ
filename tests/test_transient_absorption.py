"""Attosecond transient absorption of BSV-driven harmonics in IR-dressed helium (Research Square rs-9463610, PREPRINT):
the helium model, the dressed kernel against linear response, and the analysis chain of the preprint against the true
fields."""
import numpy as np
import pytest

from ultrafastq.atto_interferometry.transient_absorption import (
    AU_EV,
    HELIUM_SINGLET_EV,
    HeliumModel,
    alpha_components,
    ata_shots,
    ata_statistics,
    bsv_comb,
    covariance_quadratures,
    delay_analysis,
    dressed_kernel,
    generated_power,
    histogram_collapse,
    mean_decomposition,
    ratio_from_correlation,
    reconstruct_time_domain,
    retrieve_generated,
    squeezed_vacuum_amplitudes,
)

W_IR = 1239.84193 / 800 / AU_EV
QS = np.array([12.5, 13.0, 14.5, 15.0, 16.5])


@pytest.fixture(scope="module")
def helium():
    return HeliumModel.build(n_max=7, l_max=2)


@pytest.fixture(scope="module")
def run(helium):
    """Five periods of the 2 omega_IR oscillation, the BSV comb of xenon, 2000 shots."""
    P2 = np.pi / W_IR
    delays = np.linspace(-2.5 * P2, 2.5 * P2, 60, endpoint=False)
    omega = np.linspace(19.0, 26.5, 301) / AU_EV
    K = dressed_kernel(helium, QS * W_IR, delays, omega, omega_ir=W_IR, ir_intensity=2e12)
    comb = bsv_comb(teeth=QS)
    a = comb["amplitudes"](squeezed_vacuum_amplitudes(2000, rng=np.random.default_rng(4))[:, 0])
    a = a / np.sqrt((np.abs(a) ** 2).mean(axis=0).max())
    st = ata_statistics(K, a, density_length=0.2)
    return {"K": K, "a": a, "st": st, "comb": comb, "om": omega * AU_EV, "delays": delays}


def _window(run, q, half=0.06):
    return np.abs(run["om"] - q * W_IR * AU_EV) < half


def test_helium_model(helium):
    f = helium.oscillator_strengths()
    assert abs(f["1s2p"] - 0.2761647) < 1e-6
    assert f["1s2p"] > f["1s3p"] > f["1s4p"] > f["1s5p"]
    assert np.allclose(helium.energies * AU_EV, [HELIUM_SINGLET_EV[k] for k in helium.labels])
    sae = (helium.sae_energies - helium.sae_energies[0]) * AU_EV       # the model potential's own levels
    assert np.max(np.abs(sae - helium.energies * AU_EV)[1:]) < 0.45     # within 0.45 eV of the singlets (2s worst)
    assert np.allclose(helium.z, helium.z.T)


def test_kernel_without_ir_is_linear_response(helium):
    omega = np.linspace(19.0, 26.0, 281) / AU_EV
    K = dressed_kernel(helium, np.array([13.5, 14.5]) * W_IR, [0.0], omega, omega_ir=W_IR, ir_intensity=1e2)
    zg, E = helium.z[0, 1:], helium.energies[1:]
    lin = ((zg**2)[:, None, None] * K["E_in"][None] / (omega[None, None, :] - E[:, None, None] + 0.5j * helium.gamma)).sum(0)
    assert np.abs(K["d"][:, 0, :] - lin).max() / np.abs(lin).max() < 1e-3


def test_mean_decomposition_and_quadratures(run):
    st = run["st"]
    tot = st["input"] + st["generated"] + st["mean_mean"] + st["covariance"]
    assert np.max(np.abs(tot - st["mean_I"]) / np.maximum(st["mean_I"], 1e-300)) < 1e-10
    for q, cov_share in ((14.5, "fluct"), (15.0, "coherent")):
        w = _window(run, q)
        mm, cv = np.abs(st["mean_mean"][:, w]).mean(), np.abs(st["covariance"][:, w]).mean()
        share = cv / (mm + cv)
        assert share > 0.98 if cov_share == "fluct" else share < 0.01
    sh = ata_shots(run["K"], run["a"], density_length=0.2, delay_indices=[7])
    cq = covariance_quadratures(sh["E_in"], sh["E_gen"][:, 0, :])
    assert np.allclose(cq["re_cov"], cq["quadratures"], rtol=1e-10, atol=1e-30)
    dec = mean_decomposition(sh["E_in"], sh["E_gen"][:, 0, :])
    assert np.allclose(dec["sum"], dec["mean_I"], rtol=1e-10)


def test_deterministic_alpha_ratio_and_collapse(run):
    st = run["st"]
    w = _window(run, 14.5)
    assert st["alpha_residual"][:, w].max() < 5e-3            # E_gen = alpha E_in, shot by shot
    r = ratio_from_correlation(st["C"][:, w])
    assert np.max(np.abs(r / np.abs(st["alpha"][:, w]) - 1)) < 3e-3
    sh = ata_shots(run["K"], run["a"], density_length=0.2, delay_indices=range(0, 60, 6))
    k0 = int(np.argmin(np.abs(run["om"] - 14.5 * W_IR * AU_EV)))
    hc = histogram_collapse(sh["I"][:, :, k0])
    assert hc["ks_max"] < 0.01 and np.all(np.abs(hc["g2"] - 3.0) < 0.3)   # single-mode BSV statistics


def test_retrieval_measures_the_interfering_component(run):
    st = run["st"]
    w = _window(run, 14.5)
    da = delay_analysis(run["delays"], st["mean_I"][:, w], W_IR)
    ret = retrieve_generated(da["DC"], da["A"])
    comps = alpha_components(st["alpha"][:, w], run["delays"], W_IR)
    gp = generated_power(st["input"][0, w], comps)
    mid = slice(15, 45)
    ratio = ret["mean_gen_sq"][mid].mean(axis=0) / gp["effective"]
    assert np.all(np.abs(ratio - 1) < 0.06)
    assert np.any(np.abs(ret["mean_gen_sq"][mid].mean(axis=0) / gp["total"] - 1) > 0.2)   # not the total power


def test_shot_amplitudes_and_time_domain(run):
    st = run["st"]
    w = _window(run, 14.5, half=0.12)
    d0 = 30
    da = delay_analysis(run["delays"], st["mean_I"][:, w], W_IR)
    sh = ata_shots(run["K"], run["a"], density_length=0.2, delay_indices=[d0])
    ret = retrieve_generated(da["DC"][d0], da["A"][d0], da["Phi"][d0], sh["I"][:, 0, w])
    comps = alpha_components(st["alpha"][:, w], run["delays"], W_IR)
    a_eff = np.sqrt(generated_power(np.ones(w.sum()), comps)["effective"])
    truth = a_eff[None, :] * np.abs(sh["E_in"][:, w])
    dev = np.abs(ret["shot_amplitudes"] / truth - 1).max(axis=1)
    # the bright odd harmonics leak a small coherent field into the window through the dressed atom's broadband
    # response (the alpha residual); it dominates only the few shots whose half-integer field is nearly zero
    assert np.percentile(dev, 90) < 0.08
    weak = np.abs(sh["E_in"][:, w]).mean(axis=1) < 0.1 * np.sqrt((np.abs(sh["E_in"][:, w]) ** 2).mean())
    assert np.all(dev[~weak] < 0.25)
    phase = np.angle((sh["E_gen"][:, 0, w] * np.conj(sh["E_in"][:, w])).mean(axis=0))
    t = np.linspace(-400, 400, 81)
    rec = reconstruct_time_domain(run["om"][w] / AU_EV, ret["shot_amplitudes"], phase, t)
    true_t = reconstruct_time_domain(run["om"][w] / AU_EV, truth, phase, t)
    corr = np.abs(np.vdot(rec.ravel(), true_t.ravel())) / (np.linalg.norm(rec) * np.linalg.norm(true_t))
    assert corr > 0.99
