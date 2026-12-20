"""Focusing geometry and spatial modes of the recorded spectrum.

    python docs/clamp_focusing.py grids     # 800 nm argon single-atom grids: s-state ADK, per-orbital p and the 3D-calibrated rates
    python docs/clamp_focusing.py run       # -> docs/data/clamp_focusing.json

Model: propagation.macroscopic_bsv.focused_spectrum (longitudinal intensity, Gouy phase (q - 1)/z_R, short-trajectory
dipole phase, neutral and plasma dispersion, absorption; lines add in intensity, shots in intensity). 800 nm
observability: argon, 8 cycles, w0 = 30 um (z_R = 3.53 mm), 1 mm medium at 10 and 1 mbar, at the focus and z_R/2 after
it; three rate models, and the closed-shell rate calibrated to the native 3D atom (the native 3D TDSE runs of
2026-10-09, ``calibrated:ar_800nm_8c_ppt_p_3d``, I_sat 1.31 times the PPT value). 1600 nm experiment-facing: argon
closed shell, 13 cycles, w0 = 4 um (z_R = 31 um), a 60 um medium (about 2 z_R) at 170 mbar (the column density of 1 mm
at 10 mbar), at the focus and z_R/2 after it; spatial modes K_s = 1, 3, 10 at a fixed photon number (mean intensity per
coherence area / K_s)."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from ultrafastq.propagation.macroscopic_bsv import focused_spectrum, plateau_ends, single_atom_grid  # noqa: E402

DATA = HERE / "data"

# The discretization of the focused model, refined by the certificate audit (docs/certificate_audit.md):
# with the phase integrated within each slice, the 800 nm ends converge (a doubling of the shells and slices moves them
# by at most 0.5 order) from 24 shells and 32 slices in all but two configurations, whose -25 dB level crosses a shelf;
# at 1600 nm the finest audited level, 48 shells and 96 slices, is used.
FOCUSED_800 = {"n_r": 24, "n_z": 32}
FOCUSED_1600 = {"n_r": 48, "n_z": 96}


def grids():
    base = np.load(DATA / "argon_grid_800nm.npz")
    for rm in ("adk", "ppt_p1", "calibrated:ar_800nm_8c_ppt_p_3d"):
        out = DATA / f"clamp_focusing_grid_ar800_{'calibrated' if rm.startswith('calibrated:') else rm}.npz"
        if out.exists():
            continue
        g = single_atom_grid(base["intensities"], Ip=0.5792, omega=0.057, n_cycles=8.0, pts_per_cycle=500, rate_model=rm)
        np.savez_compressed(out, **{k: np.asarray(v) for k, v in g.items() if k in ("intensities", "harmonics", "spectra", "eta_end", "eta_peak")})
        print("wrote", out.name, flush=True)


def ends(res, mean, Ip, w):
    """-25 dB (and 20/30/40 dB) ends; None where the shots lie below the single-atom grid (no spectrum)."""
    if not np.any(res["spectrum"] > 0):
        return {str(k): None for k in (20.0, 25.0, 30.0, 40.0)}
    e = plateau_ends(res["harmonics"], res["spectrum"], mean, Ip=Ip, omega=w)
    return {str(k): float(v) for k, v in e.items()}


def certified_ends(grid, mean, Ip, w, disc, **kw):
    """The ends at the discretization ``disc`` with the certificate of the -25 dB end against half the shells and
    slices (the policy's doubling, tolerance 0.5 order)."""
    full = ends(focused_spectrum(grid, mean, **kw, **disc), mean / kw.get("spatial_modes", 1.0), Ip, w)
    half_disc = {k: v // 2 for k, v in disc.items()}
    half = ends(focused_spectrum(grid, mean, **kw, **half_disc), mean / kw.get("spatial_modes", 1.0), Ip, w)
    a, b = half["25.0"], full["25.0"]
    full["certificate"] = {"parameter": "radial_shells", "schedule": [half_disc["n_r"], disc["n_r"]], "observable": [a, b],
                           "tolerance": 0.5, "converged": bool(a is not None and b is not None and abs(b - a) <= 0.5),
                           "note": f"shells and slices doubled together: {half_disc} to {disc}"}
    return full


def run():
    out = {"observability_800nm": {}, "experiment_facing_1600nm": {}, "discretization": {"800nm": FOCUSED_800, "1600nm": FOCUSED_1600}}
    from ultrafastq.strong_field.calibration import saturation_from_curve
    # I_sat of each grid from its own depletion curve (strong_field.calibration.saturation_from_curve): the grids were
    # recomputed with the corrected p-shell rates (docs/long_runs/2026-10-09_native_tdse3d/argon_grids.py), and the
    # values typed in before came from older interpolations of earlier grids
    models = {"closed shell (ppt_p)": "argon_grid_800nm.npz", "s-state ADK": "clamp_focusing_grid_ar800_adk.npz",
              "per orbital (ppt_p1)": "clamp_focusing_grid_ar800_ppt_p1.npz", "closed shell calibrated to 3D": "clamp_focusing_grid_ar800_calibrated.npz"}
    z_r800 = np.pi * (30e-6) ** 2 / 0.8e-6
    for name, fn in models.items():
        g = np.load(DATA / fn)
        grid = {k: g[k] for k in g.files}
        isat = saturation_from_curve(grid["intensities"], grid["eta_end"])
        res = {}
        for p_mbar in (10.0, 1.0):
            for pos, zc in (("focus", 0.0), ("zR/2 after", z_r800 / 2)):
                for x in (0.35, 0.5, 0.7):
                    for kind, nm in (("BSV", 1), ("coh", 0)):
                        res[f"{x}|{p_mbar:g} mbar, 1 mm, {pos}|{kind}"] = certified_ends(
                            grid, x * isat, 0.5792, 0.057, FOCUSED_800, n_modes=nm, pressure_bar=p_mbar * 1e-3, length_m=1e-3,
                            wavelength_nm=800.0, waist_um=30.0, z_center_m=zc)
        out["observability_800nm"][name] = {"I_sat": isat, "ends": res}
        ext = {pos: [res[f"{x}|{p:g} mbar, 1 mm, {pos}|BSV"]["25.0"] - res[f"{x}|{p:g} mbar, 1 mm, {pos}|coh"]["25.0"] for p in (10.0, 1.0) for x in (0.35, 0.5, 0.7)]
               for pos in ("focus", "zR/2 after")}
        print(f"800 nm {name}: extension at focus {min(ext['focus']):.1f}-{max(ext['focus']):.1f}, zR/2 after {min(ext['zR/2 after']):.1f}-{max(ext['zR/2 after']):.1f}", flush=True)
    g = np.load(DATA / "argon_grid_1600nm.npz")
    grid = {k: g[k] for k in g.files}
    isat = saturation_from_curve(grid["intensities"], grid["eta_end"])
    z_r = np.pi * (4e-6) ** 2 / 1.6e-6
    res = {}
    for pos, zc in (("focus", 0.0), ("zR/2 after", z_r / 2)):
        for x in (0.35, 0.5, 0.7):
            for kind, nm, ks in (("BSV", 1, 1.0), ("coh", 0, 1.0), ("BSV Ks=3", 1, 3.0), ("BSV Ks=10", 1, 10.0), ("coh Ks=3", 0, 3.0), ("coh Ks=10", 0, 10.0)):
                res[f"{x}|{pos}|{kind}"] = certified_ends(grid, x * isat, 0.5792, 0.0285, FOCUSED_1600, n_modes=nm, pressure_bar=0.17,
                                                          length_m=60e-6, wavelength_nm=1600.0, waist_um=4.0, z_center_m=zc,
                                                          spatial_modes=ks)
    out["experiment_facing_1600nm"] = {"I_sat": isat, "waist_um": 4.0, "z_R_um": z_r * 1e6, "length_um": 60.0, "pressure_mbar": 170.0, "ends": res}
    json.dump(out, open(DATA / "clamp_focusing.json", "w"), indent=1)
    for pos in ("focus", "zR/2 after"):
        row = [(res[f"{x}|{pos}|BSV"]["25.0"], res[f"{x}|{pos}|coh"]["25.0"]) for x in (0.35, 0.5, 0.7)]
        sp = [(res[f"{x}|{pos}|BSV Ks=3"]["25.0"], res[f"{x}|{pos}|BSV Ks=10"]["25.0"]) for x in (0.35, 0.5, 0.7)]
        fmt = lambda v: "below grid" if v is None else round(v, 1)  # noqa: E731
        print(f"1600 nm, 60 um at 170 mbar, {pos}: BSV/coh {[(fmt(a), fmt(b)) for a, b in row]} | speckle Ks 3/10 {[(fmt(a), fmt(b)) for a, b in sp]}")


if __name__ == "__main__":
    {"grids": grids, "run": run}[sys.argv[1] if len(sys.argv) > 1 else "run"]()
