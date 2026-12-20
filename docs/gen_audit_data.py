"""Reruns for the certificate audit of the papers' expensive numbers, written to docs/data and read
by ``benchmarks.certificate_policy.audit``.

    python docs/gen_audit_data.py observability [thin|focused|focused1600]   # -> docs/data/audit_observability.json
    python docs/gen_audit_data.py certification_mc   # -> docs/data/audit_certification_mc.json   (about an hour; resumable)

* **observability:** the recorded ends of the macroscopic models against their discretization (the policy's
  "macroscopic model" row: radial shells and z slices doubled, the recorded -25 dB end within 0.5 order) and against
  the shot nodes of the driver ensemble (the "driver ensembles" row: n and 1.5n, within one order).  The thin-target
  model of the observability record (``macroscopic_spectrum``, the configurations of ``observability.json``) has its
  transverse shells in ``focal_nodes``; the focused model of the focusing table (``focused_spectrum``, the
  configurations of ``docs/clamp_focusing.py`` with the closed-shell rates) has ``n_r`` shells and ``n_z`` slices.
* **certification_mc:** the certification Monte Carlo of ``certification_mc.json`` (events needed for a 2 sigma
  certification of 30 % squeezing at 95 % power) rerun with four seeds at n and 2n trials (the Monte Carlo row:
  4 seeds; n and 2n)."""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from ultrafastq import __version__  # noqa: E402

DATA = HERE / "data"
IP_AR, OMEGA = 0.5792, 0.057
THIN = {"focal average": dict(focal=True, phase_matching=False),
        "10 mbar, 1 mm, peak plasma": dict(pressure_bar=0.01, length_m=1e-3, plasma="peak"),
        "10 mbar, 1 mm, end plasma": dict(pressure_bar=0.01, length_m=1e-3, plasma="end"),
        "10 mbar, 3 mm, peak plasma": dict(pressure_bar=0.01, length_m=3e-3, plasma="peak"),
        "1 mbar, 1 mm, peak plasma": dict(pressure_bar=0.001, length_m=1e-3, plasma="peak")}
FOCAL_NODES = (24, 48, 96, 192, 384)
SHOT_NODES = (24, 36, 48, 72, 108, 162)
FOCUSED_GRID = ((12, 16), (24, 32), (48, 64), (96, 128))
FOCUSED_GRID_1600 = ((12, 24), (24, 48), (48, 96))


def _ends(res, mean, omega=OMEGA):
    """The 20, 25, 30 and 40 dB ends of a recorded spectrum (None where it is empty)."""
    from ultrafastq.propagation.macroscopic_bsv import plateau_ends
    if not np.any(res["spectrum"] > 0):
        return None
    return {str(k): round(float(v), 3) for k, v in plateau_ends(res["harmonics"], res["spectrum"], mean, Ip=IP_AR, omega=omega).items()}


def _refine(run, levels, tol=0.5):
    """Run ``levels`` in order until the -25 dB end moves by at most ``tol`` between consecutive levels (the policy's
    doubling), or the levels run out.  Returns {level: ends}."""
    out, prev = {}, None
    for lev in levels:
        e = run(lev)
        out[f"{lev[0]}x{lev[1]}"] = e
        cur = None if e is None else e["25.0"]
        if prev is not None and cur is not None and abs(cur - prev) <= tol:
            break
        prev = cur
    return out


def observability(part="all"):
    from ultrafastq.propagation.macroscopic_bsv import focused_spectrum, macroscopic_spectrum
    t0 = time.time()
    path = DATA / "audit_observability.json"
    out = json.loads(path.read_text()) if path.exists() else {}
    out.update({"library": __version__, "created": time.strftime("%Y-%m-%d"),
                "rule": "the thin model at every listed number of shells; the focused model refined per configuration (shells and "
                        "slices doubled together) until its -25 dB end moves by at most 0.5 order, the policy's tolerance, or the "
                        "levels run out"})
    rec = json.loads((DATA / "observability.json").read_text())
    z = np.load(DATA / "argon_grid_800nm.npz")
    grid = {k: z[k] for k in z.files}
    from ultrafastq.strong_field.calibration import saturation_from_curve
    focused_isat = saturation_from_curve(grid["intensities"], grid["eta_end"])     # as in docs/clamp_focusing.py
    if part in ("all", "thin"):
        isat = focused_isat
        thin = {}
        for x in (0.35, 0.5, 0.7):
            for name, kw in THIN.items():
                for lab, m in (("BSV", 1), ("coh", 0)):
                    key = f"{x}|{name}|{lab}"
                    row = {"stored": rec.get(key, {}),
                           "focal_nodes": {str(n): _ends(macroscopic_spectrum(grid, x * isat, n_modes=m, focal_nodes=n, **kw), x * isat)
                                           for n in FOCAL_NODES}}
                    if m:
                        row["shot_nodes"] = {str(n): _ends(macroscopic_spectrum(grid, x * isat, n_modes=m, n_nodes=n, **kw), x * isat)
                                             for n in SHOT_NODES}
                    thin[key] = row
        out["thin"] = {"model": "propagation.macroscopic_bsv.macroscopic_spectrum (thin target), argon closed shell, argon_grid_800nm.npz",
                       "I_sat": isat, "defaults": {"focal_nodes": 24, "n_nodes": 24}, "configurations": thin}
        path.write_text(json.dumps(out, indent=1) + "\n")
        print(f"thin-target model: {len(thin)} configurations [{time.time() - t0:.0f} s]", flush=True)
    if part in ("all", "focused"):
        z_r = np.pi * (30e-6) ** 2 / 0.8e-6
        stored = json.loads((DATA / "clamp_focusing.json").read_text())["observability_800nm"]["closed shell (ppt_p)"]["ends"] \
            if (DATA / "clamp_focusing.json").exists() else {}
        focused = (out.get("focused") or {}).get("configurations", {})
        for p_mbar in (10.0, 1.0):
            for pos, zc in (("focus", 0.0), ("zR/2 after", z_r / 2)):
                for x in (0.35, 0.5, 0.7):
                    for lab, m in (("BSV", 1), ("coh", 0)):
                        key = f"{x}|{p_mbar:g} mbar, 1 mm, {pos}|{lab}"
                        if key in focused:
                            continue

                        def run(lev, x=x, m=m, p_mbar=p_mbar, zc=zc):
                            return _ends(focused_spectrum(grid, x * focused_isat, n_modes=m, pressure_bar=p_mbar * 1e-3, length_m=1e-3,
                                                          wavelength_nm=800.0, waist_um=30.0, z_center_m=zc, n_r=lev[0], n_z=lev[1]),
                                         x * focused_isat)
                        focused[key] = {"stored": stored.get(key) or {}, "shells_slices": _refine(run, FOCUSED_GRID)}
                        out["focused"] = {"model": "propagation.macroscopic_bsv.focused_spectrum, w0 = 30 um, 1 mm, argon closed shell, "
                                                   "argon_grid_800nm.npz", "I_sat": focused_isat, "defaults": {"n_r": 12, "n_z": 16, "n_nodes": 24},
                                          "configurations": focused}
                        path.write_text(json.dumps(out, indent=1) + "\n")
                        print(key, {k: (v or {}).get("25.0") for k, v in focused[key]["shells_slices"].items()}, flush=True)
    if part in ("all", "focused1600"):
        g = np.load(DATA / "argon_grid_1600nm.npz")
        grid16 = {k: g[k] for k in g.files}
        isat16 = saturation_from_curve(grid16["intensities"], grid16["eta_end"])
        z_r = np.pi * (4e-6) ** 2 / 1.6e-6
        stored = json.loads((DATA / "clamp_focusing.json").read_text())["experiment_facing_1600nm"]["ends"] \
            if (DATA / "clamp_focusing.json").exists() else {}
        f16 = (out.get("focused_1600") or {}).get("configurations", {})
        for pos, zc in (("focus", 0.0), ("zR/2 after", z_r / 2)):
            for x in (0.35, 0.5, 0.7):
                for lab, m in (("BSV", 1), ("coh", 0)):
                    key = f"{x}|{pos}|{lab}"
                    if key in f16:
                        continue

                    def run(lev, x=x, m=m, zc=zc):
                        return _ends(focused_spectrum(grid16, x * isat16, n_modes=m, pressure_bar=0.17, length_m=60e-6, wavelength_nm=1600.0,
                                                      waist_um=4.0, z_center_m=zc, n_r=lev[0], n_z=lev[1]), x * isat16, omega=0.0285)
                    f16[key] = {"stored": stored.get(key) or {}, "shells_slices": _refine(run, FOCUSED_GRID_1600)}
                    out["focused_1600"] = {"model": "propagation.macroscopic_bsv.focused_spectrum, 1600 nm, w0 = 4 um, 60 um at 170 mbar, "
                                                    "argon closed shell, argon_grid_1600nm.npz", "I_sat": isat16,
                                           "defaults": {"n_r": 12, "n_z": 24, "n_nodes": 24}, "configurations": f16}
                    path.write_text(json.dumps(out, indent=1) + "\n")
                    print("1600 nm", key, {k: (v or {}).get("25.0") for k, v in f16[key]["shells_slices"].items()}, flush=True)
    out["seconds"] = round(time.time() - t0, 1)
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote audit_observability.json [{time.time() - t0:.0f} s]")


def certification_mc():
    from ultrafastq.casestudies import certification_comparison
    path = DATA / "audit_certification_mc.json"
    base = json.loads((DATA / "certification_mc.json").read_text())
    n0 = int(base["setup"]["n_trials"])
    out = json.loads(path.read_text()) if path.exists() else {
        "library": __version__, "setup": {**base["setup"], "seeds": [0, 1, 2, 3], "n_trials": [n0, 2 * n0]}, "runs": []}
    done = {(r["rho"], r["signal"], r["noise"], r["seed"], r["n_trials"]) for r in out["runs"]}
    for n in (n0, 2 * n0):
        for seed in (0, 1, 2, 3):
            for c in base["cases"]:
                key = (c["rho"], c["signal"], c["noise"], seed, n)
                if key in done:
                    continue
                t = time.time()
                r = certification_comparison(c["rho"], signal=c["signal"], noise=c["noise"], n_trials=n, seed=seed)
                out["runs"].append({"rho": c["rho"], "signal": c["signal"], "noise": c["noise"], "seed": seed, "n_trials": n,
                                    "ratio": r["ratio"], "predicted_general": r["predicted_general"], "secs": round(time.time() - t, 1)})
                path.write_text(json.dumps(out, indent=1) + "\n")
                print(f"rho {c['rho']}, {c['signal']}/{c['noise']}, seed {seed}, {n} trials: ratio {r['ratio']:.4g} against "
                      f"{r['predicted_general']:.4g}  [{time.time() - t:.0f} s]", flush=True)
    print(f"wrote {path.name} ({len(out['runs'])} runs)")


if __name__ == "__main__":
    if sys.argv[1] == "observability":
        observability(sys.argv[2] if len(sys.argv) > 2 else "all")
    else:
        certification_mc()
