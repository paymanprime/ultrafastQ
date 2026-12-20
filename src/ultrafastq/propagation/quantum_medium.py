# SPDX-License-Identifier: MIT
"""Quantized propagation of a bright quantum driver through an ionizing
medium, with decoherence of the driver and of the harmonics it generates.

The driver is a bright Gaussian state sampled by intensity nodes (the
photon-statistics ensemble).  Each node k propagates through slices of the
medium as a Gaussian channel: the ionization it causes takes energy from
the pulse (transmission ``T_k(z)``, loss channel ``Σ → TΣ + (1−T)½𝟙``) and
imprints a plasma phase ``φ_k(z) = −½(4π n η_k/ω²)(ω/c)z`` (rotation).
Because the ionization fraction ``η_k`` differs from node to node, the
phases fan out along the medium and the state at the exit is a mixture
of components with different phases: its coherence factor
``C(z) = |Σ_k w_k α_k(z)|/Σ_k w_k|α_k(z)|`` and purity decay with length,
and any squeezing of the driver is converted into phase diffusion.  This
is the decoherence of Rivera-Dean *et al.*, Nat. Commun. (2026),
doi:10.1038/s41467-026-75173-8 (propagation of bright squeezed vacuum in
argon), at the Gaussian-channel level of description of this library.

The harmonics are generated along the medium: at z node k emits harmonic
q with the single-atom amplitude of its entrance field, scaled as the
p-th power of its local field (p the amplitude's logarithmic slope at the
entrance, kept between 1 and 10), and with the phase ``∫₀ᶻ Δk_q dz′`` of
the wavevector mismatch ``Δk_q = q k₁ − k_q`` of the Constant model.  The driver's plasma dispersion enters the mismatch
once, as ``q φ_k(z)``, q times the plasma phase of the node; the rest of
the mismatch is the neutral dispersion ``q k₁ Δn (1 − η_k)`` and the
harmonic's own plasma term ``+r_e λ n η_k / q``, so that the plasma part
is ``−(q − 1/q) r_e λ n η_k`` per unit length, that of
:func:`~ultrafastq.propagation.phasematching.delta_k_budget`.  The
harmonic is absorbed over the remaining length with the photoionization
cross-section of the gas, which vanishes below the first ionization
threshold (:func:`~ultrafastq.propagation.phasematching.xuv_cross_section`):
a harmonic below it is limited by the mismatch alone.  Phase and
absorption are integrated exactly within each slice, so a slice may span
many radians of the mismatch or many absorption lengths.  The
fluctuations of the driver are transferred with the linear map of the
minimal-noise transfer (one map per node, evaluated at the entrance field)
and add coherently over the slices because they stem from the same driver
fluctuation.  The exit harmonic state is the node mixture of these
Gaussian states; its minimum quadrature variance, Mandel Q and coherence
factor versus length give the nonclassicality witnesses, and the length
at which a witness crosses its classical boundary is the maximum useful
propagation length (:func:`harmonic_nonclassicality_vs_length`).
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from .phasematching import R_E, RHO_ATM, absorption_length, delta_k_budget, xuv_cross_section

C_AU = 137.036
_BOHR_M = 5.29177210903e-11              # the atomic unit of length [m]


def _rotation(phi: float) -> np.ndarray:
    return np.array([[np.cos(phi), -np.sin(phi)], [np.sin(phi), np.cos(phi)]])


def _mixture_moments(means: np.ndarray, covs: np.ndarray, weights: np.ndarray) -> dict:
    w = np.asarray(weights, float) / np.sum(weights)
    mu = np.einsum("k,ki->i", w, means)
    cov = np.einsum("k,kij->ij", w, covs) + np.einsum("k,ki,kj->ij", w, means - mu, means - mu)
    ev = np.linalg.eigvalsh(cov)
    alpha_k = (means[:, 0] + 1j * means[:, 1]) / np.sqrt(2)
    coh = float(abs(np.sum(w * alpha_k)) / max(np.sum(w * np.abs(alpha_k)), 1e-300))
    nbar = 0.5 * (mu @ mu) + 0.5 * np.trace(cov) - 0.5
    var_n = float(np.einsum("k,k->", w, np.abs(alpha_k) ** 4) - np.sum(w * np.abs(alpha_k) ** 2) ** 2)  # classical spread of intensities
    return {"mean": mu, "cov": cov, "min_variance": float(ev[0]), "max_variance": float(ev[1]),
            "purity": float(0.5 / np.sqrt(max(np.linalg.det(cov), 1e-300))), "coherence": coh, "nbar": float(nbar),
            "intensity_spread": var_n}


def _in_mean_field_units(covs: np.ndarray, n_photons: Optional[float]) -> np.ndarray:
    """The nodes' covariances (photon units) in units of the mean field: divided by the photon number; dropped (zero)
    for a macroscopic driver whose photon number is not given."""
    if n_photons is None or not n_photons > 0:
        return np.zeros_like(np.asarray(covs, float))
    return np.asarray(covs, float) / float(n_photons)


def _photon_unit_purity(mm: dict, n_photons: Optional[float]) -> float:
    """The Gaussian purity 1/(2 √det Σ) of mixture moments taken in mean-field units, in photon units
    (Σ_photon = n̄ Σ); nan without the photon number."""
    if n_photons is None or not n_photons > 0:
        return float("nan")
    det = float(np.linalg.det(np.asarray(mm["cov"], float)))
    return float(0.5 / (float(n_photons) * np.sqrt(det))) if det > 0 else float("nan")


def propagate_driver_state(driver, medium, E0: float, omega: float, density_au: float, length_au: float, n_slices: int = 20,
                           n_samples: int = 12, driver_cov: Optional[np.ndarray] = None, typed: bool = False,
                           n_photons: Optional[float] = None, **medium_kwargs) -> dict:
    """Node-resolved Gaussian-channel propagation of a bright driver.

    Returns per-slice arrays of the node amplitudes, transmissions and
    plasma phases, the node-mixture moments of the exit state and their
    evolution with length (coherence factor, purity, minimum variance).

    The node means are quadratures in units of the mean field (√2 E_k e^{iφ_k}/E0); each node's Gaussian noise
    (``driver_cov``, photon units, through the loss and phase channels of the slices) enters the mixture in the same
    units through the driver's photon number ``n_photons`` (the vacuum's 1/2 becomes 1/(2 n̄)). Without ``n_photons``
    the nodes' own noise is dropped, as for a macroscopic driver: the minimum variance is the spread of the node means
    alone and the purity is not defined (nan). The purity is the Gaussian purity 1/(2 √det) of the mixture's moments in
    photon units."""
    from ..experiment import _stratified_nodes
    nodes, weights, _, _ = _stratified_nodes(driver, E0, n_samples)
    nodes = np.asarray(nodes, float)
    weights = np.asarray(weights, float)
    cov0 = 0.5 * np.eye(2) if driver_cov is None else np.asarray(driver_cov, float)
    dz = length_au / n_slices
    z = np.linspace(dz, length_au, n_slices)
    k_au = omega / C_AU
    Ip = getattr(medium, "Ip", 0.5)
    T_pulse = medium_kwargs.get("n_cycles", 6.0) * 2 * np.pi / omega
    E_k = nodes.copy()
    phi_k = np.zeros(len(nodes))
    T_k = np.ones(len(nodes))
    ion_k = np.zeros(len(nodes))
    covs = np.array([cov0.copy() for _ in nodes])
    hist = {"z": z, "coherence": [], "purity": [], "min_variance": [], "mean_transmission": [], "phase_spread": [],
            "E_nodes": [], "phase_nodes": [], "ion_nodes": []}
    # the entrance (z = 0), before the first slice: the node means in phase, each node's own noise
    means0 = np.column_stack([np.sqrt(2) * E_k / E0, np.zeros(len(E_k))])
    mm0 = _mixture_moments(means0, _in_mean_field_units(covs, n_photons), weights)
    hist["entrance"] = {"coherence": float(mm0["coherence"]), "purity": float(_photon_unit_purity(mm0, n_photons)),
                        "min_variance": float(mm0["min_variance"])}
    for iz in range(n_slices):
        for k, E in enumerate(E_k):
            ion = float(medium.response(float(E), omega, **medium_kwargs).get("ionization_fraction", 0.0)) if E > 0 else 0.0
            ion_k[k] = ion
            dphi = -0.5 * (4 * np.pi * density_au * ion / omega**2) * k_au * dz
            Up = E**2 / (4 * omega**2)
            fluence = C_AU * E**2 * T_pulse / (8 * np.pi)
            frac = min(density_au * ion * (Ip + 2 * Up) * dz / max(fluence, 1e-300), 0.5) if E > 0 else 0.0
            T = 1.0 - frac
            E_k[k] = E * np.sqrt(T)
            T_k[k] *= T
            phi_k[k] += dphi
            R = _rotation(dphi)
            covs[k] = R @ (T * covs[k] + (1 - T) * 0.5 * np.eye(2)) @ R.T
        amp = E_k * np.exp(1j * phi_k)                                   # complex node amplitudes (field units)
        means = np.column_stack([np.sqrt(2) * np.real(amp) / E0, np.sqrt(2) * np.imag(amp) / E0])   # quadratures in units of the mean field
        mm = _mixture_moments(means, _in_mean_field_units(covs, n_photons), weights)
        hist["coherence"].append(mm["coherence"])
        hist["purity"].append(_photon_unit_purity(mm, n_photons))
        hist["min_variance"].append(mm["min_variance"])
        hist["mean_transmission"].append(float(np.sum(weights * T_k)))
        hist["phase_spread"].append(float(np.sqrt(np.sum(weights * (phi_k - np.sum(weights * phi_k)) ** 2))))
        hist["E_nodes"].append(E_k.copy())
        hist["phase_nodes"].append(phi_k.copy())
        hist["ion_nodes"].append(ion_k.copy())
    for key in ("coherence", "purity", "min_variance", "mean_transmission", "phase_spread"):
        hist[key] = np.array(hist[key])
    for key in ("E_nodes", "phase_nodes", "ion_nodes"):
        hist[key] = np.array(hist[key])
    exit_state = _mixture_moments(means, _in_mean_field_units(covs, n_photons), weights)
    exit_state["purity"] = _photon_unit_purity(exit_state, n_photons)
    out = {"nodes": nodes, "weights": weights, "history": hist, "exit": exit_state, "exit_node_amplitudes": E_k * np.exp(1j * phi_k),
            "exit_node_covariances": covs, "exit_node_transmissions": T_k, "n_slices": n_slices, "length_au": length_au,
            "scope": ("node-resolved Gaussian channels: ionization loss and plasma phase per node and slice; the exit state is the node "
                      "mixture; no transverse effects; the quadratures are in units of the mean field amplitude, the nodes' noise scaled "
                      "into them by the driver's photon number" + (f" ({n_photons:.3g})" if n_photons else " (not given: dropped, as "
                                                                    "for a macroscopic driver; no purity)")),
            "n_photons": None if n_photons is None else float(n_photons)}
    if typed:
        from ..results import PropagationRecord
        return PropagationRecord.from_propagation(out)
    return out


def _sinhc(u: np.ndarray) -> np.ndarray:
    """sinh(u)/u for complex u, one at u = 0."""
    u = np.asarray(u, complex)
    small = np.abs(u) < 1e-4
    us = np.where(small, 1.0, u)
    return np.where(small, 1.0 + u**2 / 6.0, np.sinh(us) / us)


def harmonic_nonclassicality_vs_length(driver, medium, E0: float, omega: float, density_au: float, length_au: float, orders: Sequence[int] = (3, 5, 7),
                                       n_slices: int = 20, n_samples: int = 8, driver_state=None, gas: str = "Ar", pressure_bar: Optional[float] = None,
                                       coupling: float = 1.0, witness: str = "squeezing", **medium_kwargs) -> dict:
    """Harmonic Gaussian mixture accumulated along the medium and its
    nonclassicality witnesses versus length.

    ``driver_state`` (a single-mode Gaussian state with mean along the real
    axis) sets the fluctuations transferred to the harmonics; ``None`` is a
    coherent driver.  The pressure is derived from ``density_au`` when not
    given (ideal gas at 293 K); it sets the neutral dispersion, the
    harmonic's own plasma term and the absorption (``gas``), while the
    driver's plasma phase is that of ``density_au``.

    The emission of node k in slice j has the phase ``q φ_k`` (the node's
    plasma phase of :func:`propagate_driver_state`, linear across the slice)
    plus the rest of the Constant mismatch accumulated to it,
    ``q k₁ Δn (1 − η_k) + r_e λ n η_k / q`` per unit length, the single-atom
    amplitude of the node's entrance field scaled as the p-th power of its
    field at the slice centre (p the amplitude's logarithmic slope at the
    entrance, kept between 1 and 10), and is absorbed to the exit with
    ``L_abs = 1/(n σ_q)`` (infinite for a harmonic below the ionization
    threshold of ``gas``; returned per order as ``absorption_length``, in
    atomic units).  With the phase linear and
    the absorption uniform in a slice, the slice integral is exact:
    ``e^{iΦ_c − Δz/4L_abs} Δz sinhc[(iκ + 1/2L_abs) Δz/2]`` at the slice's
    end, Φ_c the phase at its centre and κ its slope.  For one node of
    constant ionization and field the yield is the Constant formula at any
    number of slices."""
    from ..qhhg.fluctuation_operator import response_derivatives
    drv = propagate_driver_state(driver, medium, E0, omega, density_au, length_au, n_slices=n_slices, n_samples=n_samples,
                                 driver_cov=None if driver_state is None else np.asarray(driver_state.cov, float)[:2, :2], **medium_kwargs)
    nodes, weights, hist = drv["nodes"], drv["weights"], drv["history"]
    if pressure_bar is None:
        pressure_bar = density_au / _BOHR_M**3 * 1.380649e-23 * 293.15 / 1e5     # n k_B T
    orders = [int(q) for q in orders]
    kw = {k: v for k, v in medium_kwargs.items() if k in ("n_cycles", "pts_per_cycle")}
    # per-node linear maps and single-atom harmonic amplitudes at the entrance field
    node_maps = []
    for E in nodes:
        d = response_derivatives(medium, float(E), omega, orders, coupling=coupling, **kw)
        node_maps.append(d)
    nbar = float(0.5 * (driver_state.mean @ driver_state.mean)) if driver_state is not None else None
    Sd = None
    if driver_state is not None:
        Sd = np.asarray(driver_state.cov, float)[:2, :2]                        # driver covariance in vacuum units
    dz = length_au / n_slices
    z = hist["z"]
    lam_nm = 2 * np.pi * C_AU / omega * _BOHR_M * 1e9
    rho = pressure_bar * RHO_ATM                                                # m^-3, as delta_k_budget takes it
    n_nodes = len(nodes)
    phi = np.vstack([np.zeros(n_nodes), hist["phase_nodes"]])                   # the nodes' plasma phases at the slice boundaries
    E_edge = np.vstack([np.asarray(nodes, float), hist["E_nodes"]])             # and their fields
    E_centre = np.sqrt(E_edge[:-1] * E_edge[1:])
    results = {q: {"min_variance": [], "mandel_q": [], "coherence": [], "yield": [], "purity": []} for q in orders}
    for qi, q in enumerate(orders):
        sigma = xuv_cross_section(gas, q * 27.211386 * omega)
        l_abs = absorption_length(rho, sigma) / _BOHR_M                          # a.u.; infinite below the ionization threshold
        g = 0.5 / l_abs if np.isfinite(l_abs) else 0.0                          # amplitude absorption per unit length
        acc = np.zeros((n_slices, n_nodes), complex)                            # harmonic amplitude of each node at the end of each slice
        maps = np.zeros((n_slices, n_nodes, 2, 2))                              # and its map from the driver's fluctuation
        for k, d in enumerate(node_maps):
            a0 = d["alpha0"][qi]
            d1 = d["d1"][:, qi]
            p_amp = float(np.clip(np.real(np.conj(a0) * d1[0]) / max(abs(a0) ** 2, 1e-300), 1.0, 10.0))
            # the mismatch less the driver's plasma term, which q phi_k holds: neutral dispersion and the harmonic's own plasma term
            rest = np.array([delta_k_budget(q, gas=gas, pressure_bar=pressure_bar, wavelength_nm=lam_nm, ionization_fraction=float(ion))["neutral"]
                             + R_E * lam_nm * 1e-9 * float(ion) * rho / q for ion in hist["ion_nodes"][:, k]]) * _BOHR_M      # 1/a.u.
            rest_start = np.concatenate([[0.0], np.cumsum(rest[:-1])]) * dz
            phase_c = 0.5 * q * (phi[:-1, k] + phi[1:, k]) + rest_start + 0.5 * rest * dz           # at the slice centres
            slope = q * (phi[1:, k] - phi[:-1, k]) / dz + rest                                      # the mismatch in each slice
            factor = np.exp(1j * phase_c - 0.5 * g * dz) * _sinhc(0.5 * (1j * slope + g) * dz) * dz   # slice integral at the slice's end
            amp = a0 * (E_centre[:, k] / nodes[k]) ** p_amp
            Lz = None
            if Sd is not None:
                # map from the driver's vacuum-unit quadratures: δα_q = d1·(δq, δp), δq = δx/√(2n̄), x_h = √2 Re δα
                Lz = np.array([[np.real(d1[0]), np.real(d1[1])], [np.imag(d1[0]), np.imag(d1[1])]]) / np.sqrt(nbar)
            a_run, L_run = 0.0 + 0.0j, np.zeros((2, 2))
            for j in range(n_slices):
                decay = np.exp(-g * dz)                                          # absorption of what the earlier slices emitted
                a_run = a_run * decay + amp[j] * factor[j]
                acc[j, k] = a_run
                if Lz is not None:
                    L_run = L_run * decay + abs(factor[j]) * _rotation(float(np.angle(factor[j]))) @ Lz
                    maps[j, k] = L_run
        for iz in range(n_slices):
            means, covs = [], []
            for k in range(n_nodes):
                a = acc[iz, k] / length_au
                mean = np.array([np.sqrt(2) * np.real(a), np.sqrt(2) * np.imag(a)])
                if Sd is not None:
                    L = maps[iz, k] / length_au
                    cov = L @ Sd @ L.T + 0.5 * abs(1.0 - np.linalg.det(L)) * np.eye(2)     # minimal added noise (Caves)
                else:
                    cov = 0.5 * np.eye(2)
                means.append(mean)
                covs.append(cov)
            mm = _mixture_moments(np.array(means), np.array(covs), weights)
            # Mandel Q of the mixture from its Gaussian components plus the classical spread of intensities
            n_k = np.array([0.5 * (m @ m) + 0.5 * np.trace(c) - 0.5 for m, c in zip(means, covs)])
            var_k = np.array([_gaussian_photon_variance(m, c) for m, c in zip(means, covs)])
            n_mix = float(np.sum(weights * n_k))
            var_mix = float(np.sum(weights * (var_k + n_k**2)) - n_mix**2)
            Q = (var_mix - n_mix) / max(n_mix, 1e-300)
            results[q]["min_variance"].append(mm["min_variance"])
            results[q]["mandel_q"].append(Q)
            results[q]["coherence"].append(mm["coherence"])
            results[q]["yield"].append(n_mix)
            results[q]["purity"].append(mm["purity"])
    out = {"z": z, "orders": orders, "driver": drv, "pressure_bar": float(pressure_bar)}
    for q in orders:
        r = {k: np.array(v) for k, v in results[q].items()}
        vm = r["min_variance"]
        below = np.where(vm < 0.5 - 1e-9)[0]
        r["max_length_squeezing"] = float(z[below[-1]]) if len(below) else 0.0
        r["squeezed_at_exit"] = bool(vm[-1] < 0.5 - 1e-9)
        r["absorption_length"] = float(absorption_length(rho, xuv_cross_section(gas, q * 27.211386 * omega)) / _BOHR_M)
        out[q] = r
    out["scope"] = ("harmonic Gaussian mixture accumulated over slices: single-atom amplitudes at the local node field with q times the "
                    "node's plasma phase, the rest of the Constant phase mismatch (neutral dispersion and the harmonic's own plasma term) "
                    "and photoabsorption above the ionization threshold of the gas, integrated exactly within each slice; driver "
                    "fluctuations transferred with the entrance linear map per node (minimal added noise); witnesses on the node "
                    "mixture; no transverse effects")
    return out


def _gaussian_photon_variance(mean: np.ndarray, cov: np.ndarray) -> float:
    """Photon-number variance of a single-mode Gaussian state (vacuum ½):
    ``Var(n) = ½ Tr(V²) − ¼ + μᵀ V μ`` (vacuum 0, coherent |α|², thermal n̄² + n̄,
    squeezed vacuum ½ sinh² 2r)."""
    V = np.asarray(cov, float)
    mu = np.asarray(mean, float)
    return float(0.5 * np.trace(V @ V) - 0.25 + mu @ V @ mu)


def channel_composition_check(transmissions: Sequence[float], phases: Sequence[float], cov0: np.ndarray) -> dict:
    """Composition of slice channels equals a single channel with the product
    transmission and the summed phase (closed form) — the identity behind
    the per-slice integration."""
    cov = np.asarray(cov0, float).copy()
    for T, ph in zip(transmissions, phases):
        R = _rotation(ph)
        cov = R @ (T * cov + (1 - T) * 0.5 * np.eye(2)) @ R.T
    T_tot = float(np.prod(transmissions))
    R = _rotation(float(np.sum(phases)))
    single = R @ (T_tot * np.asarray(cov0, float) + (1 - T_tot) * 0.5 * np.eye(2)) @ R.T
    return {"composed": cov, "single": single, "max_abs_difference": float(np.max(np.abs(cov - single)))}
