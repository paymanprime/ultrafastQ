"""Recompute and store the convergence of the two-mode electron-photon engine in its Fock cutoff and grid spacing: the
series behind the SM Table tab:convfock, which the certificate audit reads.

The problem is the reference of the SM (one-dimensional atom, third and fifth harmonic modes, 1e14 W/cm^2, coupling 0.05,
two cycles, box 60 a.u., absorber 12 a.u., dt 0.04, fourth-order propagator). Two series are run:

* the cutoff series, 2-7 quanta per mode at spacing 0.15 and 5-7 at spacing 0.10 (the policy's "cutoff + 1");
* the grid series, seven quanta per mode at spacings 0.15, 0.10, 0.075, 0.05, 0.025 and 0.0125 (the policy's "spacing
  halved" from 0.05 on).

Each run is written to ``docs/data/convergence.json`` (key ``qedhhg_fock``) as soon as it finishes, so an interrupted
run resumes where it stopped; rows from this script carry the library version and the run time. The second-order
(Richardson) limit of the grid series is stored with them (key ``qedhhg_fock_grid_limit``).

The engine starts from its own stationary ground state; a resumed run keeps only the rows computed from that start
(library 2.28.0 and later) and computes the others again. ``--variants`` also computes the
seven rows of SM Table tab:convqed (key ``qedhhg``: the reference and one parameter changed at a time), which the
paper's generator writes into ``paper/convqed_table.tex``.

Usage: python docs/gen_fock_convergence.py [--finest 0.0125] [--redo] [--variants]   (about two hours on one core)"""
import argparse
import json
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from ultrafastq import __version__  # noqa: E402
from ultrafastq.qedhhg.atoms import ElectronGrid, ModelAtom  # noqa: E402
from ultrafastq.qedhhg.harmonic_modes import HarmonicModeQED, photon_observables  # noqa: E402

CONV = HERE / "data" / "convergence.json"
PROBLEM = {"intensity_w_cm2": 1e14, "coupling": 0.05, "cycles": 2.0, "box": 60.0, "absorber": 12.0, "dt": 0.04, "order": 4}
CUTOFF_SERIES = [(m, 0.15) for m in range(2, 8)] + [(m, 0.10) for m in (5, 6, 7)]
GRID_CUTOFF = 7
GRID_SPACINGS = (0.15, 0.10, 0.075, 0.05, 0.025, 0.0125)


def run(cutoff: int, spacing: float) -> dict:
    t0 = time.time()
    p = PROBLEM
    atom = ModelAtom(ElectronGrid(length=p["box"], spacing=float(spacing)), coupling=p["coupling"], absorber_width=p["absorber"])
    qed = HarmonicModeQED(atom, intensity_w_cm2=p["intensity_w_cm2"], fock_cutoff=int(cutoff), dt=p["dt"], cycles=p["cycles"])
    o = photon_observables(qed.propagate(order=p["order"])["photon_state"])
    return {"fock": int(cutoff), "dx": float(spacing), "n3": o["n1"], "n5": o["n2"], "R": o["R"], "g2_12": o["g2_12"],
            "secs": round(time.time() - t0, 1), "library": __version__}


VARIANTS = [("reference (dx 0.15, dt 0.04, order 4)", {}), ("dx 0.1", {"spacing": 0.10}), ("dt 0.02", {"dt": 0.02}),
            ("order 2", {"order": 2}), ("Fock cutoff 3", {"cutoff": 3}), ("box 90", {"box": 90.0}), ("absorber 20", {"absorber": 20.0})]


def run_variant(change: dict) -> dict:
    t0 = time.time()
    p = {**PROBLEM, "spacing": 0.15, "cutoff": 2, **change}
    atom = ModelAtom(ElectronGrid(length=p["box"], spacing=float(p["spacing"])), coupling=p["coupling"], absorber_width=p["absorber"])
    qed = HarmonicModeQED(atom, intensity_w_cm2=p["intensity_w_cm2"], fock_cutoff=int(p["cutoff"]), dt=p["dt"], cycles=p["cycles"])
    o = photon_observables(qed.propagate(order=p["order"])["photon_state"])
    return {"n3": o["n1"], "n5": o["n2"], "R": o["R"], "secs": round(time.time() - t0, 1), "library": __version__}


def _new_enough(r: dict) -> bool:
    try:
        return tuple(int(x) for x in str(r.get("library", "0")).split(".")[:3]) >= (2, 28, 0)
    except ValueError:
        return False


def grid_limit(rows: list) -> dict:
    """Second-order Richardson limit of R from the two finest spacings of the grid series that differ by a factor two."""
    g = sorted(((r["dx"], r["R"]) for r in rows if r["fock"] == GRID_CUTOFF), reverse=True)
    pairs = [(a, b) for a in g for b in g if abs(a[0] / b[0] - 2.0) < 1e-9]
    if not pairs:
        return {}
    (h1, r1), (h2, r2) = min(pairs, key=lambda ab: ab[1][0])
    return {"R": (4.0 * r2 - r1) / 3.0, "spacings": [h1, h2], "method": "Richardson extrapolation, second order in the spacing"}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--finest", type=float, default=GRID_SPACINGS[-1], help="finest grid spacing to run (default 0.0125)")
    ap.add_argument("--redo", action="store_true", help="recompute rows already stored by this script")
    ap.add_argument("--variants", action="store_true", help="also the seven rows of SM Table tab:convqed")
    args = ap.parse_args(argv)
    data = json.loads(CONV.read_text())
    if args.variants:
        rows = []
        for name, change in VARIANTS:
            r = {"variant": name, **run_variant(change)}
            ref = rows[0] if rows else r
            r["dn3"], r["dR"] = r["n3"] / ref["n3"] - 1.0, r["R"] / ref["R"] - 1.0
            rows.append(r)
            print(f"{name}: n3 = {r['n3']:.6e}, n5 = {r['n5']:.6e}, R = {r['R']:.4f}  [{r['secs']} s]", flush=True)
        data["qedhhg"] = rows
        CONV.write_text(json.dumps(data, indent=1) + "\n")
    have = {} if args.redo else {(r["fock"], r["dx"]): r for r in data.get("qedhhg_fock", []) if _new_enough(r) and "dx" in r}
    plan = list(dict.fromkeys(CUTOFF_SERIES + [(GRID_CUTOFF, h) for h in GRID_SPACINGS if h >= args.finest - 1e-12]))
    for key in plan:
        if key in have:
            continue
        have[key] = run(*key)
        rows = sorted(have.values(), key=lambda r: (-r["dx"], r["fock"]))
        data["qedhhg_fock"] = rows
        data["qedhhg_fock_problem"] = dict(PROBLEM, modes="third and fifth harmonics", atom="one-dimensional soft-core atom")
        data["qedhhg_fock_grid_limit"] = grid_limit(rows)
        CONV.write_text(json.dumps(data, indent=1) + "\n")
        r = have[key]
        print(f"cutoff {r['fock']}, spacing {r['dx']}: R = {r['R']:.6f}, n3 = {r['n3']:.6e}  [{r['secs']} s]", flush=True)
    lim = data.get("qedhhg_fock_grid_limit") or {}
    if lim:
        print(f"grid limit (Richardson, spacings {lim['spacings']}): R = {lim['R']:.4f}")


if __name__ == "__main__":
    main()
