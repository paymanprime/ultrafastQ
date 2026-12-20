# SPDX-License-Identifier: MIT
"""Attosecond trains shot by shot with depletion: the computations behind the checks of the record ``attosecond_trains``
(the question ``attosecond_timing_jitter`` keeps the classical model), stored in
docs/data/depleted_attosecond_trains.json (packaged copy: benchmarks/data/depleted_attosecond_trains.json).

    python docs/depleted_attosecond_trains.py [--flat-plateau]

The scenario of the attosecond-metrology prediction: argon (I_p = 15.76 eV, ADK depletion), single-mode BSV of mean
1.5 x 10^14 W/cm^2, omega = 0.057 a.u., 8-cycle sin^2 pulses, H13-H25. Every shot is the short branch of the
quantum orbits over its whole pulse (``atto_interferometry.depleted_trains``), with depletion and without; the
statistics are taken over the BSV law with 192 and 384 shots (the quadrature's convergence), and compared with the
classical flat-plateau half-cycle model of ``attosecond_trains.train_statistics`` (the model of the registered jitter,
the entries of the question ``attosecond_timing_jitter``). Per-shot rows at 16 intensities (0.05-8 times the mean) show
where depletion moves the train. With ``--flat-plateau`` the classical comparison alone is computed (seconds) and
written into the stored file, whose quantum-orbit statistics and rows (about twenty minutes) are kept."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from ultrafastq.atto_interferometry.attosecond_trains import train_statistics
from ultrafastq.atto_interferometry.depleted_trains import depleted_shot_train, depleted_train_statistics

OUT = Path(__file__).resolve().parent / "data" / "depleted_attosecond_trains.json"
PKG = Path(__file__).resolve().parents[1] / "src" / "ultrafastq" / "benchmarks" / "data" / "depleted_attosecond_trains.json"
W, IP, MEAN, ORDERS, AS = 0.057, 0.5792, 1.5e14, (13, 25), 24.188843
_AU_I = 3.50944758e16


def flat_plateau() -> dict:
    """The classical flat-plateau half-cycle model on the same scenario: its jitter, mean FWHM and empty shots."""
    flat = train_statistics(None, list(range(ORDERS[0], ORDERS[1] + 1, 2)), MEAN, IP, W, n_modes=1.0, n_shots=384)
    return {"timing_std_as": flat["timing_std"] * AS, "fwhm_mean_as": flat["fwhm_mean"] * AS,
            "probability_empty": flat["probability_empty"]}


def write(out: dict) -> None:
    text = json.dumps(out, indent=1)
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text)
    PKG.write_text(text)
    print("wrote", OUT, PKG)


def main(only_flat_plateau: bool = False) -> None:
    if only_flat_plateau:
        out = json.loads(OUT.read_text())
        out["flat_plateau"] = flat_plateau()
        print("flat plateau:", out["flat_plateau"])
        write(out)
        return
    out = {"setup": {"omega": W, "Ip": IP, "mean_wcm2": MEAN, "orders": list(ORDERS), "n_modes": 1, "n_cycles": 8, "rate_model": "adk",
                     "model": "quantum orbits, short branch (semiclassical.quantum_orbit_sfa), Gaussian bound state"}}
    stats = {}
    for dep, n in ((True, 192), (False, 192), (True, 384)):
        t0 = time.time()
        r = depleted_train_statistics(MEAN, W, IP, orders=ORDERS, n_modes=1.0, depletion=dep, n_shots=n)
        r["runtime_s"] = round(time.time() - t0, 1)
        stats[f"{'depleted' if dep else 'undepleted'}_{n}"] = r
        print(f"depletion={dep} n={n}: train delay {r['train_delay_mean'] * AS:.1f} +- {r['train_delay_std'] * AS:.1f} as, dominant "
              f"{r['dominant_delay_mean'] * AS:.1f} +- {r['dominant_delay_std'] * AS:.1f} as, centroid jitter {r['centroid_std'] * AS:.0f} as, "
              f"share above I_sat {r['energy_share_above_saturation']:.3f} (I_sat {r['I_sat_wcm2']:.3e}), {r['runtime_s']} s", flush=True)
    out["statistics"] = stats
    out["flat_plateau"] = flat_plateau()
    rows = []
    phi_ref = stats["depleted_192"]["phi_ref"]
    for x in np.geomspace(0.05, 8.0, 16):
        E0 = np.sqrt(x * MEAN / _AU_I)
        row = {"intensity_over_mean": float(x)}
        for dep in (True, False):
            s = depleted_shot_train(E0, W, IP, orders=ORDERS, depletion=dep, phi_ref=phi_ref)
            row["depleted" if dep else "undepleted"] = {k: s[k] for k in ("energy", "train_delay", "dominant_delay", "dominant_fwhm", "centroid",
                                                                          "rms_width", "n_bursts", "ionization_fraction")}
        rows.append(row)
        print("shot", round(x, 3), {k: round(v["centroid"] * W / (2 * np.pi), 3) for k, v in row.items() if isinstance(v, dict)}, flush=True)
    out["shots"] = rows
    write(out)


if __name__ == "__main__":
    main(only_flat_plateau="--flat-plateau" in sys.argv[1:])
