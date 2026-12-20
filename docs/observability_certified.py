"""The observability tables at certified discretization (the follow-up of the certificate audit, docs/certificate_audit.md).

The thin-target model (``propagation.macroscopic_bsv.macroscopic_spectrum``) was tabulated with 24 focal shells and 24
midpoint shot nodes. The certificate audit found the shells converged from 192 (a doubling then moves the ends by
at most 0.5 order) and the shot nodes not converged (5.1 orders from 24 to 36 nodes, 1.6 per step n -> 1.5n up to 162).
This script recomputes the tables with 192 shells and importance-sampled shots, whose bootstrap is valid for independent
shots:

* the tilt kappa = 1 + p/a (a = 1/2 for single-mode BSV) with p from the pilot rule of
  ``casestudies._importance_kappa_pilot``: the log-slope of the single-atom spectrum, at the order of the single-atom
  end at I_sat, between I_sat and 3 I_sat (the shots that set the ensemble end), clipped to kappa in [2, 10];
* four independent replicas (seeds) of n shots, n quadrupled from 256 until the 25 dB ends of the replicas spread by at
  most 0.5 order or n = 16384; the replica spread is the certificate of the policy's driver-ensemble row (converged
  when at most one order) and the uncertainty quoted; with focal averaging the response of one shot is tabulated at
  200 intensities (``shot_table``), which moves the ends by at most one step of the harmonic grid;
* the pooled ends (the mean of the replica spectra), the coherent ends at 192 shells, and the ends with 24 midpoint
  nodes at 192 shells, for comparison.

Three rate models of argon: the closed 3p shell with the PPT factor (the table of the SM), the s-state ADK form and the
per-orbital PPT form (the rate-model comparison), each on its single-atom grid and with its saturation intensity; and
the closed-shell rate calibrated to the native 3D atom (the native 3D TDSE runs of 2026-10-09).

    python docs/observability_certified.py [closed|adk|orbital|calibrated ...]   # -> docs/data/observability_certified.json

The script is resumable (configurations already stored are skipped)."""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from ultrafastq import __version__  # noqa: E402
from ultrafastq.propagation.macroscopic_bsv import macroscopic_spectrum, plateau_ends  # noqa: E402

DATA = HERE / "data"
OUT = DATA / "observability_certified.json"
IP_AR, OMEGA = 0.5792, 0.057
MODELS = {"closed": ("closed shell (ppt_p)", "argon_grid_800nm.npz", "observability.json"),
          "adk": ("s-state ADK (adk)", "clamp_focusing_grid_ar800_adk.npz", "observability_adk_s.json"),
          "orbital": ("per orbital (ppt_p1)", "clamp_focusing_grid_ar800_ppt_p1.npz", "observability_pptp_per_orbital.json"),
          # the closed-shell rate calibrated to the native 3D atom (the native 3D TDSE runs of 2026-10-09)
          "calibrated": ("closed shell calibrated to 3D (calibrated:ar_800nm_8c_ppt_p_3d)", "clamp_focusing_grid_ar800_calibrated.npz", None)}
TARGETS = {"single atom": dict(focal=False, phase_matching=False),
           "focal average": dict(focal=True, phase_matching=False),
           "10 mbar, 1 mm, peak plasma": dict(pressure_bar=0.01, length_m=1e-3, plasma="peak"),
           "10 mbar, 1 mm, end plasma": dict(pressure_bar=0.01, length_m=1e-3, plasma="end"),
           "10 mbar, 3 mm, peak plasma": dict(pressure_bar=0.01, length_m=3e-3, plasma="peak"),
           "1 mbar, 1 mm, peak plasma": dict(pressure_bar=0.001, length_m=1e-3, plasma="peak")}
MEANS = (0.35, 0.5, 0.7)
SHELLS = 192
REPLICAS = 4
SCHEDULE = (256, 1024, 4096, 16384)
SHOT_TABLE = 200                   # points of the tabulated one-shot response (focal targets; the single atom is summed directly)
TOLERANCE = 0.5                    # stop doubling when the replicas' 25 dB ends spread by at most this (orders)


def _ends(h, s, mean):
    if not np.any(s > 0):
        return None
    return {str(k): round(float(v), 3) for k, v in plateau_ends(h, s, mean, Ip=IP_AR, omega=OMEGA).items()}


def pilot_kappa(grid, isat, n_modes=1):
    """kappa = 1 + p/a, clipped to [2, 10] (the pilot rule of casestudies._importance_kappa_pilot)."""
    inten, h = grid["intensities"], grid["harmonics"]
    k1 = int(np.argmin(np.abs(np.log(inten / isat))))
    k3 = int(np.argmin(np.abs(np.log(inten / (3.0 * isat)))))
    q = plateau_ends(h, grid["spectra"][k1], inten[k1], Ip=IP_AR, omega=OMEGA)[25.0]
    s1, s3 = np.interp(q, h, grid["spectra"][k1]), np.interp(q, h, grid["spectra"][k3])
    p = float(np.log(max(s3, 1e-300) / max(s1, 1e-300)) / np.log(inten[k3] / inten[k1]))
    return float(np.clip(1.0 + max(p, 0.0) / (0.5 * n_modes), 2.0, 10.0)), p, float(q)


def bsv_certified(grid, mean, kw, kappa):
    """Replicas of importance-sampled shots, doubled until the 25 dB ends agree within TOLERANCE."""
    sched = []
    for n in SCHEDULE:
        specs, ends = [], []
        for rep in range(REPLICAS):
            r = macroscopic_spectrum(grid, mean, n_modes=1, focal_nodes=SHELLS, n_nodes=n, rng=np.random.default_rng(1000 * rep + 7),
                                     estimator={"method": "importance", "kappa": kappa, "n_boot": 2},
                                     shot_table=SHOT_TABLE if kw.get("focal", True) else None, **kw)
            specs.append(r["spectrum"])
            ends.append(_ends(r["harmonics"], r["spectrum"], mean))
            beyond = r["estimate"]["beyond_grid_fraction"]
        e25 = [e["25.0"] for e in ends if e]
        spread = float(max(e25) - min(e25)) if len(e25) == REPLICAS else float("inf")
        pooled = _ends(r["harmonics"], np.mean(specs, axis=0), mean)
        sched.append({"n_shots": n, "replicas": ends, "spread_25": round(spread, 3), "pooled": pooled, "beyond_grid_fraction": beyond})
        if spread <= TOLERANCE:
            break
    last = sched[-1]
    return {"kappa": kappa, "shells": SHELLS, "n_replicas": REPLICAS, "schedule": sched, "n_shots": last["n_shots"],
            "pooled": last["pooled"], "spread_25": last["spread_25"], "converged": last["spread_25"] <= 1.0,
            "certificate": {"parameter": "replica", "schedule": list(range(1, REPLICAS + 1)),
                            "observable": [e["25.0"] if e else None for e in last["replicas"]], "tolerance": 1.0,
                            "converged": last["spread_25"] <= 1.0}}


def run(model_keys):
    out = json.loads(OUT.read_text()) if OUT.exists() else {}
    out.update({"library": __version__, "created": time.strftime("%Y-%m-%d"), "shells": SHELLS, "replicas": REPLICAS,
                "schedule": list(SCHEDULE), "tolerance": TOLERANCE,
                "shot_table": SHOT_TABLE,
                "rule": ("the thin-target model at 192 focal shells; BSV with importance-sampled shots (tilt from the pilot rule), "
                         "four independent replicas, n quadrupled from 256 until the replicas' 25 dB ends spread by at most 0.5 order "
                         "or n = 16384 (focal targets with the one-shot response tabulated at 200 intensities); the pooled ends are "
                         "those of the mean replica spectrum; the spread is the replica certificate (converged at most one order); "
                         "coherent ends at 192 shells; the 24-node ends at 192 shells for comparison")})
    models = out.setdefault("models", {})
    for key in model_keys:
        label, grid_file, stored_file = MODELS[key]
        z = np.load(DATA / grid_file)
        grid = {k: z[k] for k in z.files}
        stored = json.loads((DATA / stored_file).read_text()) if stored_file else {}
        from ultrafastq.strong_field.calibration import saturation_from_curve
        isat = saturation_from_curve(grid["intensities"], grid["eta_end"])    # the grid's own
        kappa, p, q = pilot_kappa(grid, isat)
        m = models.setdefault(key, {"label": label, "grid": grid_file, "I_sat": isat, "pilot": {"p": p, "order": q, "kappa": kappa},
                                    "configurations": {}})
        for x in MEANS:
            for name, kw in TARGETS.items():
                ck = f"{x}|{name}"
                if ck in m["configurations"]:
                    continue
                t0 = time.time()
                mean = x * isat
                fk = {k: v for k, v in kw.items()}
                nodes = macroscopic_spectrum(grid, mean, n_modes=1, focal_nodes=SHELLS, n_nodes=24, **fk)
                coh = macroscopic_spectrum(grid, mean, n_modes=0, focal_nodes=SHELLS, **fk)
                row = {"bsv": bsv_certified(grid, mean, fk, kappa), "bsv_nodes24": _ends(nodes["harmonics"], nodes["spectrum"], mean),
                       "coh": _ends(coh["harmonics"], coh["spectrum"], mean),
                       "stored": {"BSV": stored.get(f"{x}|{name}|BSV"), "coh": stored.get(f"{x}|{name}|coh")}, "seconds": round(time.time() - t0, 1)}
                m["configurations"][ck] = row
                OUT.write_text(json.dumps(out, indent=1) + "\n")
                b = row["bsv"]
                print(f"{key} {ck}: BSV {b['pooled']['25.0']} (spread {b['spread_25']}, n {b['n_shots']}), 24 nodes {row['bsv_nodes24']['25.0']}, "
                      f"coherent {row['coh']['25.0']}  [{row['seconds']:.0f} s]", flush=True)
    print(f"wrote {OUT.name}")


if __name__ == "__main__":
    run(sys.argv[1:] or list(MODELS))
