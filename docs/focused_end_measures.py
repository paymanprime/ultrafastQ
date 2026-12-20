"""The ends of the focusing tables against their discretization, with three end measures (an item of the certificate
audit: the falling-envelope end tested on the shelf jumps).

The focusing tables (docs/clamp_focusing.py) give the -25 dB end of the focused model (propagation.macroscopic_bsv.
focused_spectrum) and certify it against half the shells and slices; 16 of 96 ends at 800 nm and 20 of 34 at 1600 nm move
by more than 0.5 order (docs/certificate_audit.md), where the spectrum runs along a shelf near -25 dB and the crossing
jumps from one end of the shelf to the other. For every configuration of the tables, at the table's discretization and
at half of it, this script computes:

* ``crossing``: the -25 dB end of the tables (the last fall below -25 dB, semiclassical.sfa.spectrum_cutoff);
* ``falling_envelope``: the -25 dB end of the falling envelope max_{q' >= q} S(q') (strong_field.electron_clamp.
  falling_envelope, the measure of the photoelectron ends), its plateau level read from the envelope
  itself. With the spectrum's own level it would coincide with the crossing by construction (the envelope stays below
  a level exactly where the spectrum does); with its own level, which fills the valleys between the harmonics, it ends
  earlier;
* ``band``: the mean of the crossings over 20-30 dB in 0.5 dB steps, the end integrated over the threshold band. A shelf
  at the level moves it by the jump times the shelf's share of the band instead of the whole jump.

Result: at 800 nm the crossing and the band converge 80 of 96 ends each (the band's largest change 1.4 orders against
the crossing's 7.6; 90 converge by one or the other), the falling envelope 67, lying 0.2-16 orders below the crossing;
at 1600 nm the crossing converges 14 of 34, the falling envelope 18 and the band 8, the ends moving by up to 42, 27 and
123 orders. No end measure converges the tables: at 1600 nm the spectra themselves change between the two
discretizations near -25 dB, and the shelves remain.

Writes docs/data/focused_end_measures.json; about 50 minutes on one core (``--summary`` rewrites the summary of the
stored file without computing the spectra again).

    python docs/focused_end_measures.py [--summary]
"""
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from ultrafastq.propagation.macroscopic_bsv import focused_spectrum  # noqa: E402
from ultrafastq.semiclassical.sfa import spectrum_cutoff  # noqa: E402
from ultrafastq.strong_field.calibration import saturation_from_curve  # noqa: E402
from ultrafastq.strong_field.electron_clamp import falling_envelope  # noqa: E402

DATA = HERE / "data"
T0 = time.time()
BAND = np.arange(20.0, 30.01, 0.5)


def measures(res, mean, Ip, w):
    if not np.any(res["spectrum"] > 0):
        return None
    h, S = np.asarray(res["harmonics"]), np.asarray(res["spectrum"])
    nc = (Ip + 3.17 * (mean / 3.50944758e16) / (4 * w**2)) / w
    cross = float(spectrum_cutoff(h, S, drop_db=25.0, plateau_band=(11.0, nc)))
    env = falling_envelope(S)
    # the envelope's own plateau level: it fills the valleys between the harmonics, so it lies above the spectrum's
    fe = float(spectrum_cutoff(h, env, drop_db=25.0, plateau_band=(11.0, nc)))
    band = float(np.mean([spectrum_cutoff(h, S, drop_db=float(d), plateau_band=(11.0, nc)) for d in BAND]))
    return {"crossing": cross, "falling_envelope": fe, "band": band}


def pair(grid, mean, Ip, w, disc, **kw):
    half = {k: v // 2 for k, v in disc.items()}
    m = mean / kw.get("spatial_modes", 1.0)
    return {"half": measures(focused_spectrum(grid, mean, **kw, **half), m, Ip, w), "full": measures(focused_spectrum(grid, mean, **kw, **disc), m, Ip, w)}


def summarize(out):
    """The converged ends of each measure (at most 0.5 order between the two discretizations), the largest change and
    where it occurs, and how far the other measures lie from the crossing."""
    summary = {}
    for table in ("800nm", "1600nm"):
        rows = {k: v for k, v in out[table].items() if v["half"] is not None and v["full"] is not None}
        s = {}
        for m in ("crossing", "falling_envelope", "band"):
            ch = {k: abs(v["full"][m] - v["half"][m]) for k, v in rows.items()}
            s[m] = {"converged": sum(1 for c in ch.values() if c <= 0.5), "of": len(ch), "largest_change": max(ch.values()),
                    "worst": max(ch, key=ch.get)}
        conv = {m: {k for k, v in rows.items() if abs(v["full"][m] - v["half"][m]) <= 0.5} for m in ("crossing", "band")}
        s["crossing_or_band_converged"] = len(conv["crossing"] | conv["band"])
        for m in ("falling_envelope", "band"):
            d = [v[h][m] - v[h]["crossing"] for v in rows.values() for h in ("half", "full")]
            s[f"{m}_minus_crossing"] = [min(d), max(d)]
        summary[table] = s
    out["summary"] = summary
    return out


if __name__ == "__main__":
    path = DATA / "focused_end_measures.json"
    if "--summary" in sys.argv[1:]:
        out = json.loads(path.read_text())
    else:
        out = {"source": "docs/focused_end_measures.py", "band_db": [float(BAND[0]), float(BAND[-1]), 0.5], "800nm": {}, "1600nm": {}}
        models = {"closed shell (ppt_p)": "argon_grid_800nm.npz", "s-state ADK": "clamp_focusing_grid_ar800_adk.npz",
                  "per orbital (ppt_p1)": "clamp_focusing_grid_ar800_ppt_p1.npz", "closed shell calibrated to 3D": "clamp_focusing_grid_ar800_calibrated.npz"}
        z_r800 = np.pi * (30e-6) ** 2 / 0.8e-6
        for name, fn in models.items():
            g = np.load(DATA / fn)
            grid = {k: g[k] for k in g.files}
            isat = saturation_from_curve(grid["intensities"], grid["eta_end"])
            for p_mbar in (10.0, 1.0):
                for pos, zc in (("focus", 0.0), ("zR/2 after", z_r800 / 2)):
                    for x in (0.35, 0.5, 0.7):
                        for kind, nm in (("BSV", 1), ("coh", 0)):
                            out["800nm"][f"{name}|{x}|{p_mbar:g} mbar, 1 mm, {pos}|{kind}"] = pair(
                                grid, x * isat, 0.5792, 0.057, {"n_r": 24, "n_z": 32}, n_modes=nm, pressure_bar=p_mbar * 1e-3, length_m=1e-3,
                                wavelength_nm=800.0, waist_um=30.0, z_center_m=zc)
            print(f"800 nm {name}: {time.time() - T0:.0f} s", flush=True)
        g = np.load(DATA / "argon_grid_1600nm.npz")
        grid = {k: g[k] for k in g.files}
        isat = saturation_from_curve(grid["intensities"], grid["eta_end"])
        z_r = np.pi * (4e-6) ** 2 / 1.6e-6
        for pos, zc in (("focus", 0.0), ("zR/2 after", z_r / 2)):
            for x in (0.35, 0.5, 0.7):
                for kind, nm, ks in (("BSV", 1, 1.0), ("coh", 0, 1.0), ("BSV Ks=3", 1, 3.0), ("BSV Ks=10", 1, 10.0), ("coh Ks=3", 0, 3.0), ("coh Ks=10", 0, 10.0)):
                    out["1600nm"][f"{x}|{pos}|{kind}"] = pair(grid, x * isat, 0.5792, 0.0285, {"n_r": 48, "n_z": 96}, n_modes=nm, pressure_bar=0.17,
                                                              length_m=60e-6, wavelength_nm=1600.0, waist_um=4.0, z_center_m=zc, spatial_modes=ks)
            print(f"1600 nm {pos}: {time.time() - T0:.0f} s", flush=True)
        out["runtime_s"] = round(time.time() - T0, 1)
    out = summarize(out)
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps(out["summary"], indent=1))
