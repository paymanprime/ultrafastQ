"""The harmonics that a bicircular field's symmetry forbids, opened by the fluctuations of a squeezed-vacuum mode.

A bicircular driver, omega and 2 omega counter-rotating (0.012 a.u. in each colour, 800 nm, a flat top between two-cycle
ramps over 16 cycles), with a linearly polarized squeezed-vacuum mode at omega (Husimi rms fields 0.004 and 0.0005 a.u.
in its anti-squeezed and squeezed quadratures, an illustrative strength, a third of each classical colour), on gapped
graphene (m = 0.03 a.u.), a crystal of three-fold symmetry, in the semiconductor Bloch equations (T2 = 100 a.u.) on a
k grid that the crystal's rotations map onto itself: applications.forbidden_harmonic_spectrum. The classical field alone
is computed on k grids of 8 to 32 points a side and at half the time step on the finest, the squeezed-mode ensemble (48
shots, photon counting and the mean field of the same shots) on grids of 24 and 32 points: the yields of the forbidden
orders of the classical field fall as the grid is refined (they are a numerical floor), those of the ensemble settle.

    python docs/bicircular_fluctuations.py --part classical
    python docs/bicircular_fluctuations.py --part squeezed --nk 24
    python docs/bicircular_fluctuations.py --part squeezed --nk 32
    python docs/bicircular_fluctuations.py --merge

The parts write docs/data/bicircular_fluctuations_parts/; --merge writes the stored ensembles that the validation record
prabhu2026 and Fig. 10 of the paper read, src/ultrafastq/benchmarks/data/engines/bicircular_fluctuations.json, and
removes the parts.
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from ultrafastq import __version__  # noqa: E402
from ultrafastq.applications import forbidden_harmonic_spectrum  # noqa: E402
from ultrafastq.media import BicircularDriver, SBEMedium, gapped_graphene  # noqa: E402
from ultrafastq.utils.units import wavelength_nm_to_omega_au  # noqa: E402

PARTS = HERE / "data" / "bicircular_fluctuations_parts"
OUT = HERE.parent / "src" / "ultrafastq" / "benchmarks" / "data" / "engines" / "bicircular_fluctuations.json"
ORDERS = list(range(1, 8))
FIELD, SIGMA_MAX, SIGMA_MIN = 0.012, 0.004, 0.0005
CYCLES, PTS, SHOTS, T2, DT = 16.0, 32, 48, 100.0, 0.25
CLASSICAL_GRIDS = (8, 12, 16, 20, 24, 32)
OMEGA = wavelength_nm_to_omega_au(800.0)


def _run(nk: int, quantum: bool, dt: float = DT) -> dict:
    medium = SBEMedium(gapped_graphene(m=0.03), n_k=nk, T2=T2, dt_max=dt, grid="lattice")
    if quantum:
        driver = BicircularDriver(FIELD, FIELD, OMEGA, quantum_frequency=1, quantum_polarization="linear_x",
                                  sigma_max=SIGMA_MAX, sigma_min=SIGMA_MIN)
    else:
        driver = BicircularDriver(FIELD, FIELD, OMEGA)
    t0 = time.time()
    r = forbidden_harmonic_spectrum(driver, medium, orders=ORDERS, n_samples=SHOTS if quantum else 1, n_cycles=CYCLES,
                                    pts_per_cycle=PTS, rng=np.random.default_rng(0))
    out = {"n_k": nk, "dt_max": dt, "shots": SHOTS if quantum else 1, "seconds": round(time.time() - t0, 1),
           "yield_photon_counting": {str(int(k)): float(v) for k, v in r["yield_photon_counting"].items()}}
    if quantum:
        out["yield_mean_field"] = {str(int(k)): float(v) for k, v in r["yield_mean_field"].items()}
        out["g2_mixture"] = {str(int(k)): float(v) for k, v in r["g2_mixture"].items()}
    return out


def part_classical() -> dict:
    runs = [_run(nk, False) for nk in CLASSICAL_GRIDS]
    runs.append(_run(CLASSICAL_GRIDS[-1], False, dt=DT / 2))
    return {"classical": runs}


def part_squeezed(nk: int) -> dict:
    return {"squeezed": [_run(nk, True)]}


def merge() -> dict:
    classical, squeezed = [], []
    for p in sorted(PARTS.glob("*.json")):
        d = json.loads(p.read_text(encoding="utf-8"))
        classical += d.get("classical", [])
        squeezed += d.get("squeezed", [])
    squeezed.sort(key=lambda r: r["n_k"])
    return {"source": "docs/bicircular_fluctuations.py", "library_version": __version__,
            "driver": {"field_au": FIELD, "omega_au": OMEGA, "n_cycles": CYCLES, "pts_per_cycle": PTS,
                       "quantum_mode": {"frequency": 1, "polarization": "linear_x", "sigma_max_au": SIGMA_MAX,
                                        "sigma_min_au": SIGMA_MIN}},
            "medium": {"material": "gapped graphene, m = 0.03 a.u.", "T2_au": T2, "grid": "lattice"},
            "orders": ORDERS, "classical": classical, "squeezed": squeezed}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--part", choices=("classical", "squeezed"))
    ap.add_argument("--nk", type=int, default=32)
    ap.add_argument("--merge", action="store_true")
    a = ap.parse_args()
    PARTS.mkdir(parents=True, exist_ok=True)
    if a.merge:
        OUT.write_text(json.dumps(merge(), indent=1) + "\n", encoding="utf-8")
        import shutil
        shutil.rmtree(PARTS)                                  # the parts live in the merged file
        print("wrote", OUT)
    elif a.part == "classical":
        (PARTS / "classical.json").write_text(json.dumps(part_classical(), indent=1) + "\n", encoding="utf-8")
    else:
        (PARTS / f"squeezed_{a.nk}.json").write_text(json.dumps(part_squeezed(a.nk), indent=1) + "\n",
                                                     encoding="utf-8")
