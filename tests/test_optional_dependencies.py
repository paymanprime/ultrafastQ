"""Optional-dependency paths, exercised when the packages are installed and
skipped otherwise: numba SFA kernel, JAX autodiff, HDF5 serialization, pint
units, The Walrus (through the interop tests), Strawberry Fields import."""

import os
import tempfile

import numpy as np
import pytest

from ultrafastq.gaussian_multimode import MultimodeGaussianState
from ultrafastq.recipes import provenance_record
from ultrafastq.results import DesignEstimate, load_result
from ultrafastq.semiclassical import sfa_dipole_response
from ultrafastq.serialization import load_state, read_provenance, save_state
from ultrafastq.utils import intensity_wcm2_to_E0_au, wavelength_nm_to_omega_au


def test_numba_kernel_matches_loop():
    pytest.importorskip("numba")
    W = wavelength_nm_to_omega_au(800.0)
    E0 = intensity_wcm2_to_E0_au(1.5e14)
    a = sfa_dipole_response(E0, W, 0.5, n_cycles=4, pts_per_cycle=80, kernel_backend="loop")
    b = sfa_dipole_response(E0, W, 0.5, n_cycles=4, pts_per_cycle=80, kernel_backend="numba")
    assert np.allclose(a["dipole"], b["dipole"], rtol=1e-10, atol=1e-13 * np.max(np.abs(a["dipole"])))


def test_jax_autodiff_matches_finite_differences():
    pytest.importorskip("jax")
    from ultrafastq.su11_interferometer import qfi_autodiff, su11_covariance_jax, su11_state
    a = qfi_autodiff(cov_fn=lambda p: su11_covariance_jax(0.8, p), phi=0.3, backend="jax")
    b = qfi_autodiff(lambda p: su11_state(0.8, p), 0.3, backend="fd")
    assert a["backend"].startswith("jax") and abs(a["qfi"] - b["qfi"]) / b["qfi"] < 1e-6


def test_hdf5_round_trip_with_strings():
    h5py = pytest.importorskip("h5py")
    st = MultimodeGaussianState.vacuum(2).displace([1.0, 0.5j])
    with tempfile.TemporaryDirectory() as td:
        p = save_state(st, os.path.join(td, "s.h5"), provenance_record())
        assert p.endswith(".h5") and h5py.is_hdf5(p)
        back = load_state(p)
        assert np.allclose(back.cov, st.cov) and read_provenance(p)["library"] == "ultrafastq"
        de = DesignEstimate.from_band("x", 1.0, (0.9, 1.1), "orders", "test")
        q = de.save(os.path.join(td, "d.h5"))
        assert q.endswith(".h5") and load_result(q).band == (0.9, 1.1)


def test_pint_units_backend():
    pytest.importorskip("pint")
    from ultrafastq.units import lab_to_au
    out = lab_to_au(intensity="1.5e14 W/cm^2", wavelength="800 nm", pressure="760 Torr", temperature_K=273.15)
    assert out["backend"] == "pint" and np.isclose(out["E0"], intensity_wcm2_to_E0_au(1.5e14))
    assert np.isclose(out["density"] / 5.29177210903e-11**3 / 1e6, 2.687e19, rtol=1e-3)     # Loschmidt number


def test_strawberryfields_import_status():
    """Strawberry Fields 0.23.0 installs but cannot be imported with SciPy >= 1.14
    (it uses the removed scipy.integrate.simps); the test records which case holds."""
    try:
        import strawberryfields as sf  # noqa: F401
    except ModuleNotFoundError:
        pytest.skip("strawberryfields not installed")
    except ImportError as e:
        pytest.skip(f"strawberryfields installed but not importable in this environment: {e}")
