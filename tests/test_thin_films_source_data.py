"""Thin films, and the Rasputnyi Source Data with a model-based single-shot response."""
import numpy as np

from ultrafastq.expdata.rasputnyi import bsv_prediction, fit_coherent, joint_fit, load_fig3
from ultrafastq.solids.thin_film import coherence_length, film_yield, film_yield_reflected, fresnel_t


def test_thin_film_limits():
    L = np.linspace(0.01, 10, 40)
    m = np.abs(np.sin(0.65 * L)) > 0.1
    assert np.allclose(film_yield(L, 1.3, 0.0)[m], (np.sin(0.65 * L) ** 2 / 0.65**2)[m], rtol=1e-10)
    assert np.allclose(film_yield(L, 0.0, 2.0), (1 - np.exp(-L)) ** 2, rtol=1e-10)
    assert abs(film_yield(1e-12, 0.0, 0.0) - 1e-24) < 1e-30                            # the L -> 0 branch
    assert film_yield_reflected(10.0, 50.0, 0.0) < 4 / 50.0**2 + 1e-12 and abs(coherence_length(2.0) - np.pi / 2) < 1e-15
    assert abs(fresnel_t(1.0) - 1.0) < 1e-15 and fresnel_t(2.2) < 1


def test_rasputnyi_model_based_response():
    d = load_fig3()
    assert set(d) == {4, 5, 6, 7} and all(len(d[q]["bsv"][0]) > 5 for q in d)
    f7 = fit_coherent(*d[7]["coherent"])
    assert not f7["saturates_in_range"] and abs(f7["p"] - 2.0) < 0.1                  # H7: an unsaturated power law
    pl = {"log_a": 0.0, "p": 3.0, "I_s": 1e9}
    assert abs(bsv_prediction(np.array([1.0]), pl)[0] - np.log10(15.0)) < 1e-6         # <u^3> = 15 for single-mode BSV
    r = joint_fit()
    assert 5.0 < r["shared"]["kappa"] < 11.0
    assert all(r["shared"]["rms_per_harmonic"][q] < 0.2 for q in (4, 5, 6)) and r["shared"]["rms_per_harmonic"][7] > 0.2
