"""Bouskila, Fleischer & Neufeld, Phys. Rev. Lett. (2026): photoelectron chiral dichroism without helicity."""
import numpy as np

from ultrafastq.structured_light import (
    ChiralWavePacketModel,
    delayed_handedness,
    instantaneous_optical_chirality,
    orientation_averaged_asymmetry,
    pecd,
    pulse_train,
    rotation_quadrature,
)
from ultrafastq.structured_light.nonhelical_pecd import angular_law, haar_rotations

W = 0.057
T = 2 * np.pi / W


def test_pulse_train_geometry_and_chirality():
    t = np.linspace(-5, 3 * T + 5, 20001)
    Ex, Ey = pulse_train(t, omega=W, n_pulses=2, theta=np.pi / 2, delays=[T / 2])
    assert np.max(np.abs(instantaneous_optical_chirality(t, Ex, Ey))) < 1e-12
    first = (t >= 0) & (t <= T)
    assert np.max(np.abs(Ey[first])) < 1e-12 and np.max(np.abs(Ex[first])) > 0.5
    h = delayed_handedness(t, Ex, Ey, 1.5 * T)
    h_rev = delayed_handedness(t, *pulse_train(t, omega=W, n_pulses=2, theta=-np.pi / 2, delays=[T / 2]), 1.5 * T)
    assert abs(h) > 1 and abs(h + h_rev) < 1e-9 * abs(h)


def test_rotations_and_quadrature():
    Rs, ws = rotation_quadrature()
    assert abs(ws.sum() - 1) < 1e-12
    assert np.allclose(np.einsum("nij,nkj->nik", Rs, Rs), np.eye(3), atol=1e-12)
    assert np.allclose(np.linalg.det(Rs), 1.0)
    # second moments of an isotropic average: <R_ij R_kl> = delta_ik delta_jl / 3
    M = np.einsum("n,nij,nkl->ijkl", ws, Rs, Rs)
    assert np.allclose(M, np.einsum("ik,jl->ijkl", np.eye(3), np.eye(3)) / 3, atol=1e-12)
    Rh, _ = haar_rotations(50, seed=1)
    assert np.allclose(np.linalg.det(Rh), 1.0)


def test_dichroism_symmetries():
    m = ChiralWavePacketModel.random(2, seed=4)
    q = rotation_quadrature()
    ref = orientation_averaged_asymmetry(m, np.pi / 4, 2.0, quadrature=q)
    assert abs(orientation_averaged_asymmetry(m, 0.0, 2.0, quadrature=q)["difference"]) < 1e-12 * abs(ref["difference"])
    assert abs(orientation_averaged_asymmetry(m, np.pi / 2, 2.0, quadrature=q)["difference"]) < 1e-12 * abs(ref["difference"])
    assert abs(orientation_averaged_asymmetry(m.mirror(), np.pi / 4, 2.0, quadrature=q)["difference"] + ref["difference"]) < 1e-12
    s = orientation_averaged_asymmetry(m.mirror(), np.pi / 4, 2.0, quadrature=q)
    assert abs(float(pecd(ref["forward"], s["forward"])) - 2 * ref["asymmetry"]) < 1e-12
    law = angular_law(m, np.linspace(0, np.pi, 9), 2.0)
    assert abs(law["sin_theta"]) < 1e-10 * abs(law["sin_2theta"])


def test_pecd_definition():
    assert np.allclose(pecd(np.array([2.0, 1.0]), np.array([1.0, 1.0])), [2 / 3, 0.0])
    assert np.allclose(pecd(np.array([1.0]), np.array([2.0])), -pecd(np.array([2.0]), np.array([1.0])))
