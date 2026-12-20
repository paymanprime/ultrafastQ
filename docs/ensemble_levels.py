"""The three ensemble levels at 2e14 W/cm2 (SFA with ADK depletion, hydrogen, 800 nm, eight cycles, 500 samples per
cycle): one mode at the intensity and trajectory levels; four modes at the intensity, amplitude and trajectory levels
(two seeds of 96 waveforms).  The waveforms span the medium's own 8-cycle window (run_experiment takes the medium's
pulse length).  -> docs/data/ensemble_levels.json"""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from ultrafastq.drivers import BSVDriver  # noqa: E402
from ultrafastq.experiment import run_experiment  # noqa: E402
from ultrafastq.media import GasJet  # noqa: E402
from ultrafastq.semiclassical.sfa import spectrum_cutoff  # noqa: E402
from ultrafastq.utils import intensity_wcm2_to_E0_au  # noqa: E402

I, W, IP = 2e14, 0.057, 0.5
NC = (IP + 3.17 * intensity_wcm2_to_E0_au(I) ** 2 / (4 * W**2)) / W


def run(M, mode, n, seed=0):
    r = run_experiment(BSVDriver(M), GasJet(Ip=IP, depletion=True, rate_model="adk"), intensity_wcm2_to_E0_au(I), W,
                       n_samples=n, mode=mode, pts_per_cycle=500, rng=np.random.default_rng(seed))
    return [float(spectrum_cutoff(np.asarray(r["harmonics"]), np.asarray(r["spectrum"]), plateau_band=(11.0, NC))),
            float(r["ionization_fraction"])]


def main():
    out = {"M1_int": run(1, "intensity", 24), "M1_traj": run(1, "trajectory", 24), "M4_int": run(4, "intensity", 24),
           "M4_amp": run(4, "amplitude", 24), "M4_traj_n96_seed0": run(4, "trajectory", 96, 0),
           "M4_traj_n96_seed1": run(4, "trajectory", 96, 1)}
    json.dump(out, open(HERE / "data" / "ensemble_levels.json", "w"), indent=1)
    for k, v in out.items():
        print(f"{k:20s} end {v[0]:.1f}  ionization {v[1]:.3f}")


if __name__ == "__main__":
    main()
