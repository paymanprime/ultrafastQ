"""The plugin's validation record (plugin API 1.0): the sampled moments against closed forms."""

from __future__ import annotations

import numpy as np

from .sampler import positive_p_thermal, positive_p_tmsv, sampled_moments


class MomentsRecord:
    """``positivep_moments``: the sampled moments of a thermal state (⟨n⟩ = n̄ within four standard errors, g⁽²⁾ = 2)
    and of a two-mode squeezed vacuum (⟨n⟩ = sinh² r, ⟨a₁a₂⟩ = sinh r cosh r), within the sampling tolerances of the
    package's tests; the samplers are seeded, so the record is reproducible."""

    plugin_kind = "validator"
    key = "positivep_moments"

    def check(self) -> list:
        from ultrafastq.benchmarks.validation import ValidationResult
        th = sampled_moments(positive_p_thermal(2.0, 50000))
        n, err, g2 = float(th["mean_photon"][0]), float(th["mean_photon_err"][0]), float(th["g2"][0])
        r = 0.6
        s, c = np.sinh(r), np.cosh(r)
        tm = sampled_moments(positive_p_tmsv(r, 100000))
        n1, pair = float(tm["mean_photon"][0]), complex(tm["pair_amplitude"])
        return [
            ValidationResult(self.key, "thermal_mean_photon_number", passed=bool(abs(n - 2.0) < 4 * err), computed=n,
                             expected="2 within four standard errors", detail=f"standard error {err:.3g}; 50000 samples",
                             kind="analytic"),
            ValidationResult(self.key, "thermal_g2", passed=bool(abs(g2 - 2.0) < 0.1), computed=g2,
                             expected="2 within 0.1 (sampling)", kind="analytic"),
            ValidationResult(self.key, "tmsv_mean_photon_number", passed=bool(abs(n1 - s**2) < 0.05), computed=n1,
                             expected=f"sinh^2 r = {s**2:.4f} within 0.05 (r = 0.6, 100000 samples)", kind="analytic"),
            ValidationResult(self.key, "tmsv_pair_amplitude", passed=bool(abs(pair - s * c) < 0.05), computed=float(abs(pair)),
                             expected=f"sinh r cosh r = {s * c:.4f} within 0.05", kind="analytic"),
        ]
