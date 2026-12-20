"""Analytic-limit tests for photoelectron quantum-state tomography (KRAKEN).

Anchors: single-channel purity 1; two resolved equal channels → purity 1/2
and one bit of ion–photoelectron entanglement entropy; monotonic purity
crossover as bandwidth crosses the spin–orbit splitting; machine-precision
KRAKEN reconstruction from noiseless traces; chirp invisible in populations
but present in the reconstructed coherence phase.
"""

import numpy as np
import pytest

from ultrafastq.measure import (
    coherence_length,
    gaussian_wavepacket,
    kraken_reconstruct,
    kraken_signal,
    photoelectron_density_matrix,
    purity,
    spin_orbit_channels,
    vn_entropy,
)

# Shared grid: photoelectron kinetic energies (eV-like units)
E = np.linspace(0.0, 10.0, 401)
DE = E[1] - E[0]


class TestDensityMatrixConstruction:
    def test_single_channel_is_pure(self):
        """ANALYTIC LIMIT: one ionization channel → purity 1, entropy 0."""
        a = gaussian_wavepacket(E, center=5.0, bandwidth=0.5)
        rho = photoelectron_density_matrix(E, [a])
        assert np.isclose(np.trapezoid(np.real(np.diag(rho)), E), 1.0,
                          atol=1e-10)
        assert np.isclose(purity(rho, E), 1.0, atol=1e-6)
        assert vn_entropy(rho, E) < 1e-6

    def test_two_resolved_channels_purity_half(self):
        """ANALYTIC LIMIT: equal-weight resolved channels → purity 1/2,
        entanglement entropy 1 bit (the argon spin–orbit scenario)."""
        rho = spin_orbit_channels(E, center=5.0, bandwidth=0.2,
                                  splitting=3.0)
        assert np.isclose(purity(rho, E), 0.5, atol=1e-3)
        assert np.isclose(vn_entropy(rho, E), 1.0, atol=1e-3)

    def test_unequal_branching_purity(self):
        """Resolved channels with branching p: purity → p² + (1−p)²."""
        p = 0.7
        rho = spin_orbit_channels(E, 5.0, bandwidth=0.2, splitting=3.0,
                                  branching=p)
        assert np.isclose(purity(rho, E), p**2 + (1 - p) ** 2, atol=1e-3)

    def test_purity_crossover_with_bandwidth(self):
        """Purity rises monotonically as bandwidth crosses the splitting:
        overlapping replicas cannot 'which-way' mark the ion state."""
        split = 1.0
        bws = [0.1, 0.3, 0.6, 1.2, 2.4]
        purities = [purity(spin_orbit_channels(E, 5.0, b, split), E)
                    for b in bws]
        assert all(p2 > p1 for p1, p2 in zip(purities, purities[1:]))
        assert purities[0] < 0.55 and purities[-1] > 0.9

    def test_hermiticity_and_positivity(self):
        rho = spin_orbit_channels(E, 5.0, 0.5, 1.0, branching=0.6,
                                  chirp=0.4)
        assert np.allclose(rho, rho.conj().T)
        evals = np.linalg.eigvalsh(rho * DE)
        assert evals.min() > -1e-10

    def test_entanglement_shortens_coherence_length(self):
        rho_pure = photoelectron_density_matrix(
            E, [gaussian_wavepacket(E, 5.0, 0.5)])
        rho_mixed = spin_orbit_channels(E, 5.0, 0.5, splitting=2.5)
        assert coherence_length(rho_mixed, E) < coherence_length(rho_pure, E)


class TestKrakenProtocol:
    delays = np.linspace(0.0, 40.0, 160)

    def _probe_set(self, n_sub=25):
        return [k * DE for k in range(1, n_sub + 1)]

    def test_reconstruction_machine_precision_pure_state(self):
        """ANALYTIC LIMIT: noiseless KRAKEN traces reproduce every probed
        subdiagonal of a pure (chirped) wavepacket exactly."""
        a = gaussian_wavepacket(E, 5.0, 0.6, chirp=0.5)
        rho = photoelectron_density_matrix(E, [a])
        dws = self._probe_set(30)
        sigs = [kraken_signal(rho, E, dw, self.delays) for dw in dws]
        rec = kraken_reconstruct(E, dws, sigs, self.delays,
                                 diagonal=np.real(np.diag(rho)))
        for dw in dws:
            shift = int(round(dw / DE))
            assert np.allclose(np.diagonal(rec, offset=shift),
                               np.diagonal(rho, offset=shift), atol=1e-10)

    def test_reconstructed_purity_distinguishes_pure_from_entangled(self):
        """The reconstructed matrices separate helium-like (pure) from
        argon-like (ion-entangled) photoelectrons — the headline result of
        Laurell et al. 2025."""
        # probe band must cover the coherence width (~3 sigma = 1.5 eV
        # -> 60 grid steps), as in the real protocol's delta-omega scan
        dws = self._probe_set(60)
        rho_he = photoelectron_density_matrix(
            E, [gaussian_wavepacket(E, 5.0, 0.5)])
        rho_ar = spin_orbit_channels(E, 5.0, 0.5, splitting=2.0)
        recs = {}
        for name, rho in [("he", rho_he), ("ar", rho_ar)]:
            sigs = [kraken_signal(rho, E, dw, self.delays) for dw in dws]
            recs[name] = kraken_reconstruct(
                E, dws, sigs, self.delays,
                diagonal=np.real(np.diag(rho)),
            )
        assert purity(recs["he"], E) > 0.9
        assert purity(recs["ar"], E) < 0.65
        assert purity(recs["ar"], E) < purity(recs["he"], E) - 0.25

    def test_chirp_invisible_in_populations_visible_in_phase(self):
        """Spectral chirp leaves |ρ| diagonals unchanged but appears in the
        phase of reconstructed coherences — tomography beats spectrometry."""
        a0 = gaussian_wavepacket(E, 5.0, 0.6, chirp=0.0)
        a1 = gaussian_wavepacket(E, 5.0, 0.6, chirp=0.8)
        r0 = photoelectron_density_matrix(E, [a0])
        r1 = photoelectron_density_matrix(E, [a1])
        assert np.allclose(np.diag(r0), np.diag(r1), atol=1e-10)
        dw = 10 * DE
        s0 = kraken_signal(r0, E, dw, self.delays)
        s1 = kraken_signal(r1, E, dw, self.delays)
        rec0 = kraken_reconstruct(E, [dw], [s0], self.delays,
                                  diagonal=np.real(np.diag(r0)))
        rec1 = kraken_reconstruct(E, [dw], [s1], self.delays,
                                  diagonal=np.real(np.diag(r1)))
        ph0 = np.angle(np.diagonal(rec0, offset=10))
        ph1 = np.angle(np.diagonal(rec1, offset=10))
        mask = np.abs(np.diagonal(rec1, offset=10)) > 1e-4
        assert np.max(np.abs(ph1[mask])) > 0.3
        assert np.max(np.abs(ph0[mask])) < 1e-8

    def test_noise_robustness_qualitative(self):
        """With realistic noise the pure/entangled purity gap survives."""
        rng = np.random.default_rng(3)
        dws = self._probe_set(30)
        rho_he = photoelectron_density_matrix(
            E, [gaussian_wavepacket(E, 5.0, 0.5)])
        rho_ar = spin_orbit_channels(E, 5.0, 0.5, splitting=2.0)
        recs = {}
        for name, rho in [("he", rho_he), ("ar", rho_ar)]:
            sigs = [kraken_signal(rho, E, dw, self.delays, noise=2e-4,
                                  rng=rng) for dw in dws]
            recs[name] = kraken_reconstruct(
                E, dws, sigs, self.delays,
                diagonal=np.real(np.diag(rho)))
        assert purity(recs["he"], E) > purity(recs["ar"], E) + 0.15

    def test_signal_oscillates_at_delta_omega(self):
        """The sideband trace oscillates at exactly the probe splitting."""
        rho = photoelectron_density_matrix(
            E, [gaussian_wavepacket(E, 5.0, 0.6)])
        dw = 8 * DE
        # window = 20 full oscillation periods -> clean FFT bins
        T = 2 * np.pi / dw
        delays = np.linspace(0, 20 * T, 4096, endpoint=False)
        S = kraken_signal(rho, E, dw, delays)
        i_peak = np.argmax(np.abs(np.diagonal(rho, offset=8)))
        trace = S[i_peak] - S[i_peak].mean()
        F = np.abs(np.fft.rfft(trace))
        freqs = np.fft.rfftfreq(len(delays), delays[1] - delays[0]) * 2 * np.pi
        assert np.isclose(freqs[np.argmax(F)], dw, rtol=0.02)

    def test_invalid_delta_omega_raises(self):
        rho = photoelectron_density_matrix(
            E, [gaussian_wavepacket(E, 5.0, 0.6)])
        with pytest.raises(ValueError):
            kraken_signal(rho, E, 0.4 * DE, self.delays)
