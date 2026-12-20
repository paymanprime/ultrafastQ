"""The headroom and replica runs (results returned 2026-10-15): the numbers the library and the papers take from it.

Inputs (docs/long_runs/2026-10-15_headroom_replicas/data/): the operator's merge ``summary_round9.json`` and report, the
raw extracts of ``raw/`` (docs/long_runs/2026-10-15_headroom_replicas/extract.py) and the calibration map of the
headroom and replica runs as merged; from the repository: the Qprop references
(``benchmarks/data/tdse3d_hydrogen.json``, ``benchmarks/data/external/qprop_1s_energies.json``), the native 3D TDSE
runs' single-atom points of argon and xenon (docs/long_runs/2026-10-09_native_tdse3d/data/derived.json), the SFA node
scans (docs/data/node_scan.json), the 1600 nm grid (docs/data/argon_grid_1600nm.npz), the experiment-facing clamp runs'
trajectory level and the experiment-facing case
(docs/long_runs/2026-09-27_experiment_facing_clamp/data/trajectory_round5.json, docs/data/experiment_facing_clamp.json),
and the outputs of the 400-sample bunching runs' stage B that continue R8-7
(docs/long_runs/2026-10-15_bunching_400_samples/data/raw/b3.npz).

Every end is measured again with the library's end measure (``semiclassical.sfa.measured_end``), which differs from the
workers' in two ways, both found on the spectra of these runs:
* the moving average of the log spectrum is shortened at the ends of the range (``numerics.spectra.moving_average``).
  A zero-padded average pulls the last samples toward 0 dB, the maximum, so that a floor at the top of the range reads
  as plateau: the workers flagged R9-1's 2e14 velocity row (Qprop H40.61) and 107 of R8-7's
  512 shots as capped at the top;
* ``measured_end`` takes the strongest member's cutoff (``n_c_max``) and tells a range that is too short (``capped``)
  from a spectrum that never falls 25 dB below its plateau although the range has the headroom 1.3 (N_c + 30)
  (``floor``: the fully depleted shots, whose plateau is gone).  Neither is a number to use.
Saturation intensities of sampled curves come from ``strong_field.calibration.saturation_from_curve``; clamp factors
invert the ensemble level through the monotone single-atom end curve of the ``ok`` shots (the merge's rule).

Outputs: docs/long_runs/2026-10-15_headroom_replicas/data/derived.json and its packaged copy
src/ultrafastq/benchmarks/data/long_runs/2026-10-15_headroom_replicas.json, which the checks of these runs
read (``benchmarks.long_runs``); the calibration map of the headroom and replica runs, refitted with the curve's own
saturation intensity, in src/ultrafastq/strong_field/data/rate_calibrations/ (written only when its fit changes).
"""
import datetime
import hashlib
import json
import os
import sys
from collections import defaultdict

import numpy as np

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..")
sys.path.insert(0, os.path.join(ROOT, "src"))
DATA = os.path.join(ROOT, "docs", "long_runs", "2026-10-15_headroom_replicas", "data")
RAW = os.path.join(DATA, "raw")
PACKAGED = os.path.join(ROOT, "src", "ultrafastq", "benchmarks", "data", "long_runs/2026-10-15_headroom_replicas.json")
AU_I = 3.50944758e16
W800, W1600 = 0.057, 0.0285
IP = {"H": 0.5, "Ar": 0.5792, "Xe": 0.4458}
SOURCE = "the headroom and replica runs (Princeton Della; ultrafastq 2.15.1; returned 2026-10-15)"


def _round(x, n=6):
    if isinstance(x, dict):
        return {k: _round(v, n) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_round(v, n) for v in x]
    if isinstance(x, (float, np.floating)):
        return float(f"{float(x):.{n}g}") if np.isfinite(x) else None
    if isinstance(x, np.integer):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


def _nc(intensity, ip, omega=W800):
    return (ip + 3.17 * (np.asarray(intensity, float) / AU_I) / (4 * omega * omega)) / omega


def _isat(intensity, depletion, level=0.9):
    from ultrafastq.strong_field.calibration import saturation_from_curve
    return float(saturation_from_curve(np.asarray(intensity, float), np.asarray(depletion, float), level))


def _end(h, s, band_top, top, n_c_max, measure="median"):
    """The -25 dB end with its status (``measured_end``: band H11 to ``band_top``, range top ``top``)."""
    from ultrafastq.semiclassical.sfa import measured_end
    e = measured_end(np.asarray(h, float), np.asarray(s, float), plateau_band=(11.0, float(band_top)), nyquist_order=float(top),
                     n_c_max=float(n_c_max), measure=measure)
    return float(e.value), e.status


def _npz(name):
    z = np.load(os.path.join(RAW, f"{name}.npz"), allow_pickle=False)
    return z, json.loads(str(z["__meta__"]))


def _spectrum(z, stem):
    h0, dh, n = (float(v) for v in z[f"{stem}__harmonics_axis"])
    return h0 + dh * np.arange(int(n)), 10.0 ** z[f"{stem}__log10_spectrum"].astype(float)


def _closed(z, key, omega):
    """The closed p shell's spectrum from the stored acceleration 2 a0 + 4 a1 (docs/long_runs/2026-10-15_headroom_replicas/extract.py), as the merge's."""
    from ultrafastq.numerics.spectra import spectrum_from_acceleration
    n, dt = int(z[f"{key}__n"]), float(z[f"{key}__dt"])
    sp = spectrum_from_acceleration(np.arange(n) * dt, z[f"{key}__acceleration"].astype(float), omega)
    return np.asarray(sp["harmonics"]), np.asarray(sp["spectrum"])


def _c_of(level, intensity, ends, status, isat):
    """c: the single-atom intensity, in units of I_sat, whose (monotone) end equals the level; only ``ok`` ends."""
    I, e = np.asarray(intensity, float), np.asarray(ends, float)
    ok = np.array([s == "ok" for s in status]) & np.isfinite(e)
    if ok.sum() < 2 or not np.isfinite(level) or not np.isfinite(isat):
        return float("nan")
    o = np.argsort(I[ok])
    Iv, mono = I[ok][o], np.maximum.accumulate(e[ok][o])
    if level > mono[-1] or level < mono[0]:
        return float("nan")
    return float(np.exp(np.interp(level, mono, np.log(Iv))) / isat)


def _n_c_max(h, Sk, w, nc_k, tops_k, end, share=0.01):
    """The cutoff that ``measured_end(n_c_max=)`` is given for an ensemble (as docs/long_runs/2026-10-09_native_tdse3d/analysis.py): the largest N_c
    of its members, unless the members whose plateau their own range cuts (N_c above their top) carry less than
    ``share`` of the ensemble spectrum over the five orders below the end, which they then cannot have moved: the
    largest N_c of the others."""
    nc_k, w, tops_k = np.asarray(nc_k, float), np.asarray(w, float), np.asarray(tops_k, float)
    beyond = (nc_k > tops_k - 1.0) & (w > 0)
    if not beyond.any() or not np.isfinite(end):
        return float(nc_k[w > 0].max())
    near = (h >= end - 5.0) & (h <= end)
    tot, part = w @ Sk, w[beyond] @ Sk[beyond]
    s = float(np.mean(part[near] / np.maximum(tot[near], 1e-300))) if near.any() else 1.0
    rest = (~beyond) & (w > 0)
    return float(nc_k[w > 0].max()) if s >= share or not rest.any() else float(nc_k[rest].max())


def _ensemble(spectra, weights, intensities, band_top, ip, omega=W800, n_boot=200, seed=0, top=None, nyquist=None):
    """The self-normalized weighted ensemble spectrum on the union of the shots' ranges (a shot contributes zero beyond
    its own top), its end with the B0 status (the strongest member's cutoff), and a bootstrap interval of the end.

    The shots' own statuses are measured as well (each at its band H11 to its N_c and its own top, ``nyquist``).  Where
    the shots whose own end is a ``floor`` (fully depleted: no plateau above their floor) carry more than half of the
    ensemble spectrum over the five orders below its end, the end is theirs, not the plateau's: its status becomes
    ``floor`` (the floor share is returned)."""
    from ultrafastq.numerics.spectra import moving_average
    hs = [h for h, _ in spectra]
    top = max(float(h.max()) for h in hs) if top is None else float(top)
    step = min(float(np.min(np.diff(h))) for h in hs)
    h0 = np.arange(0.0, top + 0.5 * step, step)
    Sk = np.array([np.interp(h0, h, s, left=0.0, right=0.0) for h, s in spectra])
    w = np.asarray(weights, float)
    Ik = np.asarray(intensities, float)
    tops = [float(h.max()) for h in hs] if nyquist is None else [float(v) for v in nyquist]
    shot_status = []
    for (h, s), I, tp in zip(spectra, Ik, tops):
        n = float(_nc(I, ip, omega))
        shot_status.append(_end(h, s, n, tp, n)[1] if n >= 13 else "undefined")
    S_ens = w @ Sk / w.sum()
    nc_k = _nc(Ik, ip, omega)
    from ultrafastq.semiclassical.sfa import measured_end
    e0 = measured_end(h0, S_ens, plateau_band=(11.0, float(band_top)), nyquist_order=top).value
    ncm = _n_c_max(h0, Sk, w, nc_k, np.asarray(tops, float), e0)
    e, st = _end(h0, S_ens, band_top, top, ncm)
    fl = np.array([s == "floor" for s in shot_status])
    share = None
    if fl.any() and np.isfinite(e):
        near = (h0 >= e - 5.0) & (h0 <= e)
        part = (w[fl] @ Sk[fl]) / w.sum()
        k = max(1, int(round(1.0 / step)))
        share = float(np.mean(moving_average(part, k)[near] / np.maximum(moving_average(S_ens, k)[near], 1e-300)))
        if st == "ok" and share > 0.5:
            st = "floor"
    rng = np.random.default_rng(seed)
    reps = []
    for _ in range(n_boot):
        i = rng.integers(0, len(w), len(w))
        if w[i].sum() > 0:
            v, s = _end(h0, w[i] @ Sk[i] / w[i].sum(), band_top, top, float(_nc(Ik[i][w[i] > 0].max(), ip, omega)))
            if s == "ok":
                reps.append(v)
    iv = [float(np.percentile(reps, 16)), float(np.percentile(reps, 84))] if len(reps) >= 20 else [float("nan")] * 2
    return {"shots": int(len(w)), "end": e, "status": st, "end_16_84": iv, "bootstrap_ok": len(reps), "ess": float(w.sum() ** 2 / np.sum(w ** 2)),
            "N_c_max": ncm, "top": top, "shots_by_status": {k: shot_status.count(k) for k in ("ok", "capped", "floor", "undefined")},
            "floor_shots_weight_share": float(w[fl].sum() / w.sum()), "floor_share_at_the_end": share}


# -------------------------------------------------------------------------------------------------------------
def r9_1(S):
    """Native 3D hydrogen with the output sampled by the headroom: the two ensembles the native 3D TDSE runs' capped
    (2.0 and 2.5e14, 16 nodes), the velocity-gauge rows against Qprop, and the strong nodes' grid pairs (l_max, dt)."""
    ref = json.load(open(os.path.join(ROOT, "src", "ultrafastq", "benchmarks", "data", "tdse3d_hydrogen.json")))
    z, meta = _npz("r9_1")
    nodes, rows, pairs = defaultdict(list), [], defaultdict(dict)
    for stem, m in meta.items():
        h, s = _spectrum(z, stem)
        I = float(m["intensity"])
        if m["kind"] == "node":
            nodes[float(m["mean"])].append((stem, m, h, s))
        else:
            e, st = _end(h, s, _nc(I, IP["H"]), m["nyquist_order"], _nc(I, IP["H"]))
            rec = {"I": I, "gauge": m.get("gauge"), "depletion": float(m["depletion"]), "end": e, "status": st,
                   "worker_end": m["end"], "worker_status": m["end_status"], "nyquist_order": float(m["nyquist_order"]),
                   "pts_per_cycle": int(m["pts_per_cycle"]), "grid": m.get("grid")}
            if m["kind"] == "row":
                rows.append(rec)
            else:
                pairs[round(I / 1e12)][m["vary"]] = rec
    stored = {round(e["mean_I"] / 1e12): e for e in ref["ensembles_bsv_single_mode"] if e["n_nodes"] == 16}
    ens = []
    for mean, rs in sorted(nodes.items()):
        res = _ensemble([(h, s) for _, _, h, s in rs], [m["weight"] for _, m, _, _ in rs], [m["intensity"] for _, m, _, _ in rs],
                        _nc(mean, IP["H"]), IP["H"])
        q = stored.get(round(mean / 1e12))
        node_rows = []
        for _, m, h, s in sorted(rs, key=lambda r: r[1]["node"]):
            I = float(m["intensity"])
            if _nc(I, IP["H"]) >= 13:
                e, st = _end(h, s, _nc(I, IP["H"]), m["nyquist_order"], _nc(I, IP["H"]))
            else:
                e, st = float("nan"), "undefined"
            node_rows.append({"node": int(m["node"]), "I": I, "weight": float(m["weight"]), "end": e, "status": st,
                              "worker_status": m["end_status"], "depletion": float(m["depletion"])})
        ens.append({"mean_I": mean, "nodes": len(rs), **res, "end_qprop": None if q is None else float(q["end"]),
                    "difference": None if q is None else res["end"] - float(q["end"]),
                    "nodes_by_status": {k: sum(r["status"] == k for r in node_rows) for k in ("ok", "capped", "floor", "undefined")},
                    "worker_nodes_capped": sum(r["worker_status"] == "capped" for r in node_rows), "node_rows": node_rows,
                    "merge_end": next((e["end_native"] for e in S["r9_1"]["ensembles"] if abs(e["mean_I"] / mean - 1) < 1e-9), None)})
    qrows = {round(q["I_wcm2"] / 1e12): q for q in ref["comparison"]}
    out_rows = []
    for r in sorted(rows, key=lambda r: r["I"]):
        q = qrows.get(round(r["I"] / 1e12))
        out_rows.append({**{k: r[k] for k in ("I", "gauge", "depletion", "end", "status", "worker_end", "worker_status", "nyquist_order")},
                         "qprop": None if q is None else {"end": q["end_3d"], "depletion": q["ground_depletion_3d"], "plateau_db": q["plateau_db"]},
                         "end_difference": None if q is None or r["status"] != "ok" else r["end"] - q["end_3d"],
                         "depletion_rel_difference": None if q is None else r["depletion"] / q["ground_depletion_3d"] - 1})
    out_pairs = []
    for k, d in sorted(pairs.items()):
        b = d.get("base")
        if b is None:
            continue
        row = {"I": b["I"], "N_c": float(_nc(b["I"], IP["H"])), "base": {kk: b[kk] for kk in ("end", "status", "depletion", "grid", "pts_per_cycle")}}
        for v in ("l_max", "dt"):
            if v in d:
                p = d[v]
                de = p["end"] - b["end"] if p["status"] == b["status"] == "ok" else None
                dd = abs(p["depletion"] - b["depletion"]) / max(abs(b["depletion"]), 1e-300)
                row[v] = {"end": p["end"], "status": p["status"], "end_change": de, "depletion_rel_change": dd, "grid": p["grid"],
                          "certified": bool(de is not None and abs(de) <= 0.1 and dd <= 0.01)}
        out_pairs.append(row)
    return {"ensembles": ens, "rows": out_rows, "pairs": out_pairs,
            "max_abs_ensemble_difference": max(abs(e["difference"]) for e in ens if e["status"] == "ok" and e["difference"] is not None),
            "ensembles_within_0p2": all(e["status"] == "ok" and e["difference"] is not None and abs(e["difference"]) <= 0.2 for e in ens),
            "rows_within_0p1": all(r["status"] == "ok" and r["end_difference"] is not None and abs(r["end_difference"]) <= 0.1 for r in out_rows),
            "max_abs_row_difference": max(abs(r["end_difference"]) for r in out_rows if r["end_difference"] is not None),
            "max_rel_row_depletion_difference": max(abs(r["depletion_rel_difference"]) for r in out_rows if r["depletion_rel_difference"] is not None)}


# -------------------------------------------------------------------------------------------------------------
def r8_7(S, b3=True):
    """The node certificate of the 3D clamp: four replicas of 64 importance-sampled shots at 0.35 and 0.5 I_sat (3D
    hydrogen, the native solver, output by the headroom), the level and c of each replica, with the 400-sample bunching
    runs' stage-B shots of replicas 5-8 as far as they returned (not complete replicas: reported, not used)."""
    isat = 4.786e14
    z, meta = _npz("r8_7")
    groups = defaultdict(list)
    singles = []
    for stem, m in meta.items():
        h, s = _spectrum(z, stem)
        I = float(m["intensity"])
        e, st = _end(h, s, _nc(I, IP["H"]), m["nyquist_order"], _nc(I, IP["H"])) if _nc(I, IP["H"]) >= 13 else (float("nan"), "undefined")
        singles.append({"I": I, "end": e, "status": st, "worker_status": m["end_status"], "depletion": float(m["depletion"])})
        groups[(int(m["replica"]), round(float(m["mean"]) / isat, 2))].append((m, h, s))
    I_c = [p["I"] for p in singles]
    e_c = [p["end"] for p in singles]
    s_c = [p["status"] for p in singles]
    reps = {}
    for (rep, x), rs in sorted(groups.items()):
        res = _ensemble([(h, s) for _, h, s in rs], [m["weight"] for m, _, _ in rs], [m["intensity"] for m, _, _ in rs],
                        _nc(float(rs[0][0]["mean"]), IP["H"]), IP["H"], seed=rep)
        res["complete"] = len(rs) == 64
        res["mean_I"] = float(rs[0][0]["mean"])
        reps.setdefault(str(rep), {})[str(x)] = res
    for d in reps.values():
        if d.get("0.35", {}).get("status") == "ok" and d.get("0.5", {}).get("status") == "ok":
            d["level"] = 0.5 * (d["0.35"]["end"] + d["0.5"]["end"])
            d["c"] = _c_of(d["level"], I_c, e_c, s_c, isat)
    lv = [d["level"] for d in reps.values() if "level" in d]
    cs = [d["c"] for d in reps.values() if np.isfinite(d.get("c", np.nan))]
    by_status = {k: sum(s == k for s in s_c) for k in ("ok", "capped", "floor", "undefined")}
    floor = [p for p in singles if p["status"] == "floor"]
    out = {"replicas": reps, "levels": lv, "level_spread": float(max(lv) - min(lv)) if len(lv) >= 2 else None,
           "level_mean": float(np.mean(lv)) if lv else None, "c_values": cs,
           "c_spread": float(max(cs) - min(cs)) if len(cs) >= 2 else None,
           "certified": bool(len(lv) >= 2 and max(lv) - min(lv) <= 1.0),
           "single_atom_points": len(singles), "single_atom_by_status": by_status,
           "single_atom_worker_capped": sum(p["worker_status"] == "capped" for p in singles),
           "floor_intensity_range": [min(p["I"] for p in floor), max(p["I"] for p in floor)] if floor else None,
           "floor_min_depletion": min(p["depletion"] for p in floor) if floor else None,
           "merge": {"level_spread": S["r8_7"]["level_spread"], "levels": {k: v.get("level") for k, v in S["r8_7"]["replicas"].items()}},
           "I_sat": isat}
    if b3 and os.path.exists(os.path.join(ROOT, "docs", "long_runs", "2026-10-15_bunching_400_samples", "data", "raw", "b3.npz")):
        zb = np.load(os.path.join(ROOT, "docs", "long_runs", "2026-10-15_bunching_400_samples", "data", "raw", "b3.npz"), allow_pickle=False)
        mb = json.loads(str(zb["__meta__"]))
        got = defaultdict(int)
        for stem, m in mb.items():
            got[(int(m["replica"]), round(float(m["mean"]) / isat, 2))] += 1
        out["stage_b"] = {"shots_returned": len(mb), "by_replica": {f"{r}|{x}": n for (r, x), n in sorted(got.items())},
                          "complete_replicas": sum(1 for n in got.values() if n == 64),
                          "note": "stage B of the 400-sample bunching runs (B3: replicas 5-8, 512 shots) was still running at the partial delivery"}
    return out


# -------------------------------------------------------------------------------------------------------------
def r9_2(S, round7=None):
    """Argon and xenon in 3D (closed p shells, the native FE-DVR solver): the native 3D TDSE runs' single-atom curve
    with stage 1's five bright points rerun at the headroom, I_sat, and replica 1 of the importance-sampled ensembles at
    0.35 and 0.5 I_sat (replica 2 was held back in the headroom and replica runs). The level and c where both
    ensemble ends are ``ok``."""
    d7 = round7 or json.load(open(os.path.join(ROOT, "docs", "long_runs", "2026-10-09_native_tdse3d", "data", "derived.json")))
    d7 = d7["r7_11"]
    z, meta = _npz("r9_2")
    out = {}
    for atom in ("Ar", "Xe"):
        ip = IP[atom]
        st1 = {}
        st2 = defaultdict(list)
        for stem, m in meta.items():
            if m["atom"] != atom or not stem.endswith("_m0"):
                continue
            key = stem[:-3]
            m1 = meta[key + "_m1"]
            D = 1.0 - float(m["P_ground"]) ** 2 * float(m1["P_ground"]) ** 4
            rec = {"key": key, "I": float(m["intensity"]), "depletion": D, "nyquist_order": float(m["nyquist_order"]),
                   "weight": float(m.get("weight", 0.0)), "replica": int(m.get("replica", 0)), "x": float(m.get("mean", 0.0)),
                   "ionization": float(m["ionization"])}
            (st2[(rec["replica"], rec["x"])].append(rec) if int(m["stage"]) == 2 else st1.__setitem__(rec["I"], rec))
        new = []
        for I, r in sorted(st1.items()):
            h, s = _closed(z, r["key"], W800)
            e, st = _end(h, s, _nc(I, ip), r["nyquist_order"], _nc(I, ip))
            new.append({"I": I, "depletion": r["depletion"], "end": e, "status": st, "nyquist_order": r["nyquist_order"], "N_c": float(_nc(I, ip)),
                        "stage": 1})
        replaced = {round(p["I"] / 1e11) for p in new}
        old = [{"I": p["I"], "depletion": p["depletion"], "end": p["end"], "status": p["status"], "N_c": p["N_c"], "stage": "the native 3D TDSE runs"}
               for p in d7[atom]["single_atom"] if round(p["I"] / 1e11) not in replaced]
        curve = sorted(old + new, key=lambda p: p["I"])
        isat = _isat([p["I"] for p in curve], [p["depletion"] for p in curve])
        ens = {}
        for (rep, x), rs in sorted(st2.items()):
            sp = [_closed(z, r["key"], W800) for r in rs]
            res = _ensemble(sp, [r["weight"] for r in rs], [r["I"] for r in rs], _nc(x * isat, ip), ip, seed=rep,
                            top=max(r["nyquist_order"] for r in rs), nyquist=[r["nyquist_order"] for r in rs])
            res.update({"complete": len(rs) == 48, "mean_I": x * isat, "x": x})
            ens.setdefault(str(rep), {})[str(x)] = res
        for d in ens.values():
            if d.get("0.35", {}).get("status") == "ok" and d.get("0.5", {}).get("status") == "ok":
                d["level"] = 0.5 * (d["0.35"]["end"] + d["0.5"]["end"])
                d["c"] = _c_of(d["level"], [p["I"] for p in curve], [p["end"] for p in curve], [p["status"] for p in curve], isat)
                lo = 0.5 * (d["0.35"]["end_16_84"][0] + d["0.5"]["end_16_84"][0])
                hi = 0.5 * (d["0.35"]["end_16_84"][1] + d["0.5"]["end_16_84"][1])
                d["c_interval"] = [_c_of(v, [p["I"] for p in curve], [p["end"] for p in curve], [p["status"] for p in curve], isat)
                                   for v in (lo, hi)]
        mrg = S["r9_2"][atom]
        out[atom] = {"I_sat_3d": isat, "I_sat_3d_merge": mrg["I_sat_3d"], "I_sat_3d_round7": d7[atom]["I_sat_3d"], "curve": curve,
                     "stage1": new, "curve_by_status": {k: sum(p["status"] == k for p in curve) for k in ("ok", "capped", "floor", "undefined")},
                     "ensembles": ens, "replicas": len(ens), "certified": False,
                     "certification_note": "one replica (the headroom and replica runs' held replica 2): no replica spread"}
    out["held"] = "replica 2 (384 tasks) held back on 2026-10-11; B1 and B2 of the 400-sample bunching runs held back as well"
    return out



# -------------------------------------------------------------------------------------------------------------
def r9_3(S, round7=None):
    """The (r, z, t) level: the BSV ensemble of 64 shots (0.5 I_sat, 10 mbar, +1 z_R) with the output by the headroom and
    the zero-yield shots below the jet's threshold, the coherent configurations, and the plasma/absorption decomposition.
    The shots' order lists differ (each sampled by its own headroom): the ensemble is taken on the union of the orders,
    a shot contributing zero above its own range (the operator's fix of the bundle merge, which stacked them)."""
    from ultrafastq.propagation.macroscopic_bsv import plateau_ends
    d7 = (round7 or json.load(open(os.path.join(ROOT, "docs", "long_runs", "2026-10-09_native_tdse3d", "data", "derived.json"))))["r7_12"]
    runs = json.load(open(os.path.join(RAW, "r9_3.json")))
    isat = 3.138e14

    def end(o, y, mean):
        o, y = np.asarray(o, float), np.asarray(y, float)
        return float(plateau_ends(o, y, mean, Ip=IP["Ar"], omega=W800)[25.0]) if np.any(y > 0) else float("nan")
    coh = [{k: r[k] for k in ("intensity", "pressure", "position", "pts_per_cycle")} | {"end": end(r["orders"], r["yield"], r["intensity"]),
                                                                                      "top_order": float(max(r["orders"]))}
           for r in sorted((r for r in runs.values() if r["kind"] == "coherent"), key=lambda r: (r["pressure"], r["position"], r["intensity"]))]
    dec = []
    for r in sorted((r for r in runs.values() if r["kind"] == "decomposition"), key=lambda r: (r["intensity"], r["plasma"], r["absorption"])):
        dec.append({k: r[k] for k in ("intensity", "plasma", "absorption", "pts_per_cycle", "below_threshold")}
                   | {"end": end(r["orders"], r["yield"], r["intensity"]), "yield_H11_H31": float(np.sum([y for o, y in zip(r["orders"], r["yield"])
                                                                                                      if 11 <= o <= 31]))})
    by_I = defaultdict(dict)
    for r in dec:
        by_I[r["intensity"]][(bool(r["plasma"]), bool(r["absorption"]))] = r
    effects = []
    for I, d in sorted(by_I.items()):
        if (True, True) in d and (False, False) in d:
            base, full = d[(False, False)], d[(True, True)]
            effects.append({"intensity": I, "x": I / isat, "end_without": base["end"], "end_with_plasma_and_absorption": full["end"],
                            "end_plasma_only": d.get((True, False), {}).get("end"), "end_absorption_only": d.get((False, True), {}).get("end"),
                            "yield_ratio_H11_H31": full["yield_H11_H31"] / base["yield_H11_H31"] if base["yield_H11_H31"] > 0 else None})
    shots = sorted((r for r in runs.values() if r["kind"] == "bsv"), key=lambda r: r["node"])
    grid = np.array(sorted({float(o) for r in shots for o in r["orders"]}))
    Y = np.array([np.interp(grid, np.asarray(r["orders"], float), np.asarray(r["yield"], float), left=0.0, right=0.0)
                  if len(r["orders"]) else np.zeros_like(grid) for r in shots])
    w = np.array([r["weight"] for r in shots], float)
    m = w @ Y / w.sum()
    rng = np.random.default_rng(1)
    reps = []
    for _ in range(200):
        i = rng.integers(0, len(w), len(w))
        v = end(grid, w[i] @ Y[i] / w[i].sum(), 0.5 * isat)
        if np.isfinite(v):
            reps.append(v)
    nc = _nc([r["intensity"] for r in shots], IP["Ar"])
    e_bsv = end(grid, m, 0.5 * isat)
    peak = float(d7["bsv"]["end_peak_model"])
    return {"bsv": {"shots": len(shots), "below_threshold": int(sum(bool(r["below_threshold"]) for r in shots)), "end": e_bsv,
                    "end_16_84": [float(np.percentile(reps, 16)), float(np.percentile(reps, 84))], "bright_weight_share": float(w[nc > 80].sum() / w.sum()),
                    "merge_end": S["r9_3"]["bsv"]["end"], "round7_end": float(d7["bsv"]["end_rzt"]), "peak_model_end": peak,
                    "difference_to_the_peak_model": e_bsv - peak, "difference_native_runs": float(d7["bsv"]["end_rzt"]) - peak,
                    "orders": grid.tolist(), "yield": m.tolist()},
            "coherent": coh, "coherent_end_range": [min(r["end"] for r in coh), max(r["end"] for r in coh)],
            "decomposition": dec, "decomposition_effects": effects,
            "merge_note": "the bundle's merge stacked the ragged per-shot order lists and failed; the operator's copy (ops_merge_round9_r93.py) "
                          "took the union of the orders as here"}


# -------------------------------------------------------------------------------------------------------------
def r9_4(S):
    """The unbiased clamp factors (importance sampling, tolerance 0.5 order, B0 headroom, capped ends excluded) of the 1D
    TDSE point and the 100-1000-cycle points (windowed SFA kernel, both end measures).  ``clamp_factor`` took the
    medium's ``ionization_fraction`` as the depletion: for the SFA the ground-state depletion, for the 1D TDSE the norm
    lost plus the population beyond |x| = 20 (I_sat 2.70e14 W/cm^2, the stored point's I_sat_r20 2.83e14), not its
    ground-state depletion (I_sat 2.18e14, the definition of c).  The 1D TDSE's c is therefore referred here to the
    ground-state I_sat of the stored point (the same model and pulse: its single-atom end at 2.23e14 is the same
    within 0.4 order), with the level at 0.35 and 0.5 of that I_sat interpolated between the four ensemble means."""
    runs = json.load(open(os.path.join(RAW, "r9_4.json")))
    stored1d = json.load(open(os.path.join(ROOT, "docs", "data", "clamp_universality", "TDSE1D_800_8c_M1.json")))
    # the stored c with the same level (the mean of the ends at 0.35 and 0.5 I_sat, the papers' definition): 1.41; the
    # file's c_ground (1.43) takes the level over 0.35-0.7 I_sat
    ru1d = next(p for p in json.load(open(os.path.join(ROOT, "docs", "data", "clamp_universality.json")))["points"] if p["key"] == "TDSE1D_800_8c_M1")
    pts = []
    for p in S["r9_4"]["points"]:
        pts.append({k: p.get(k) for k in ("key", "end_measure", "window", "c", "c_interval", "stored_c", "I_sat")})
    one = {}
    isat_g = float(stored1d["I_sat_ground"])
    for name, r in sorted(runs.items()):
        if r["kind"] != "tdse1d":
            continue
        sat = r["saturation"]
        I = np.array([p["I"] for p in sat])
        e = np.array([p["end"] for p in sat])
        st = [p["end_status"] for p in sat]
        ens = r["ensemble"]
        xg = np.array([q["mean_I"] for q in ens]) / isat_g
        ee = np.array([q["end"] for q in ens])
        lo = np.array([q["end_interval"][0] for q in ens])
        hi = np.array([q["end_interval"][1] for q in ens])
        lev = float(np.mean(np.interp([0.35, 0.5], xg, ee)))
        lev_lo, lev_hi = float(np.mean(np.interp([0.35, 0.5], xg, lo))), float(np.mean(np.interp([0.35, 0.5], xg, hi)))
        lev_r = float(r["clamp_level"])
        one[r["end_measure"]] = {"I_sat_ionization": float(r["I_sat"]), "c_ionization": float(r["c"]), "c_ionization_interval": r["c_interval"],
                                 "I_sat_ground": isat_g, "means_over_isat_ground": xg.tolist(), "ensemble_ends": ee.tolist(),
                                 "level_ground": lev, "c_ground": _c_of(lev, I, e, st, isat_g),
                                 "c_ground_interval": [_c_of(lev_lo, I, e, st, isat_g), _c_of(lev_hi, I, e, st, isat_g)],
                                 "level_at_the_worker_means": lev_r, "c_ground_at_the_worker_means": _c_of(lev_r, I, e, st, isat_g),
                                 "stored_c_ground": float(ru1d["c"]), "stored_c_ground_035_070": float(stored1d["c_ground"]),
                                 "stored_c_r20": float(stored1d["c_r20"]),
                                 "single_atom_end_at_2.23e14": float(np.interp(np.log(2.23e14), np.log(I), e)),
                                 "stored_single_atom_end_at_Isat": float(stored1d["single_atom_end_at_Isat"]),
                                 "shots": [int(q["n_shots"]) for q in ens]}
    long_pts = [p for p in pts if p["key"] != "TDSE1D_800_8c_M1"]
    med = [p for p in long_pts if p["end_measure"] == "median"]
    pe = [p for p in long_pts if p["end_measure"] == "peak-envelope"]
    return {"points": pts, "tdse1d": one,
            "long_pulse_changes_median": {p["key"]: p["c"] - p["stored_c"] for p in med},
            "long_pulse_changes_peak_envelope": {p["key"]: p["c"] - p["stored_c"] for p in pe},
            "depletion_note": "the workers took I_sat from the medium's ionization_fraction; casestudies.clamp_factor takes its "
                              "ground_state_depletion (the SFA's is the same number)"}


# -------------------------------------------------------------------------------------------------------------
def r9_5(S):
    """The expansion routes at 196 and 400 driver photons (alpha0 = 14 and 20) against the exact electron-photon
    solution; the driver's photon change against the photons the ionized fraction carries off."""
    runs = json.load(open(os.path.join(RAW, "r9_5.json")))
    drv = {}
    for name, r in sorted(runs.items()):
        d = r.get("driver")
        if d:
            ion = 1.0 - float(d["final_norm"])
            drv[f"{r['alpha0']:g}|{r['squeezing']:g}"] = {"n_initial": d["n_initial"], "delta_n": d["delta_n"], "relative_change": d["relative_change"],
                                                         "ionized": ion, "photons_per_ionized_electron": -float(d["delta_n"]) / ion if ion > 0 else None}
    states = []
    for s in S["r9_5"]["states"]:
        row = {"alpha0": s["alpha0"], "squeezing": s["squeezing"], "n_bar": s["n_bar"], "orders": s["orders"], "chunks": s["chunks"]}
        for rep in ("W", "Q"):
            dev = s[rep]["relative_deviation_by_order"]
            row[rep] = {"order0": dev[0], "last": dev[-1]}
        states.append(row)
    r7 = S["r9_5"]["round7"]
    return {"states": states, "driver": drv, "round7": r7,
            "photon_change_note": "the driver loses the photons that the ionized fraction absorbs (O(10) photons per ionized electron; "
                                  "Ip/omega = 8.8 for hydrogen at 800 nm): the check's limit 1e-5 assumed no ionization; at alpha0 = 20 "
                                  "2 % ionizes"}


# -------------------------------------------------------------------------------------------------------------
def r9_6(S, write_map=True):
    """3D argon at the experiment-facing pulse (1600 nm, 13 cycles, closed p shell): the ends of the 16 points with the
    2.22.0 measure, I_sat, the calibration map refitted with the curve's own I_sat, the transfer of the 800 nm map, and
    the l_max and dt pairs at 1e15 W/cm^2."""
    import ultrafastq
    from ultrafastq.media import GasJet
    from ultrafastq.strong_field.calibration import CALIBRATION_DIR, calibrate_rates
    z, meta = _npz("r9_6")
    ch = defaultdict(dict)
    for stem, m in meta.items():
        if stem.endswith("_m0"):
            ch[m.get("vary", "base")][float(m["intensity"])] = (stem[:-3], m, meta[stem[:-3] + "_m1"])
    pts = []
    for I, (key, m0, m1) in sorted(ch["base"].items()):
        h, s = _closed(z, key, W1600)
        n = float(_nc(I, IP["Ar"], W1600))
        e, st = _end(h, s, n, m0["nyquist_order"], n)
        pts.append({"I": I, "depletion": 1.0 - float(m0["P_ground"]) ** 2 * float(m1["P_ground"]) ** 4, "P_m0": float(m0["P_ground"]),
                    "P_m1": float(m1["P_ground"]), "end": e, "status": st, "N_c": n, "nyquist_order": float(m0["nyquist_order"])})
    I = np.array([p["I"] for p in pts])
    D = np.array([p["depletion"] for p in pts])
    isat = _isat(I, D)
    sha = hashlib.sha256(open(os.path.join(DATA, "summary_round9.json"), "rb").read()).hexdigest()
    name = "ar_1600nm_13c_ppt_p_3d"
    cal = calibrate_rates(I, D, name=name, ionization_potential=IP["Ar"], omega=W1600, n_cycles=13.0, base_model="ppt_p", I_sat_parent=isat,
                          provenance={"source": SOURCE, "parent": "native 3D argon (TDSEAtom3D, closed 3p shell, Tong-Lin), 1600 nm, "
                                      "13-cycle sin^2 pulses", "parent_data": "docs/long_runs/2026-10-15_headroom_replicas/data/raw/r9_6.npz", "sha256": sha,
                                      "fit": "strong_field.calibrate_rates (docs/long_runs/2026-10-15_headroom_replicas/analysis.py); I_sat of the parent curve from "
                                             "strong_field.calibration.saturation_from_curve",
                                      "library": ultrafastq.__version__, "date": datetime.date.today().isoformat()})
    merged = json.load(open(os.path.join(DATA, "ar_1600nm_13c_ppt_p_3d.json")))
    path = os.path.join(CALIBRATION_DIR, f"{name}.json")
    same = os.path.exists(path) and np.allclose(json.load(open(path))["log_k"], cal.log_k, rtol=0, atol=1e-12)
    if write_map and not same:
        cal.to_json(path)
    pred = {}
    sel = (I >= 0.5 * isat) & (I <= 2 * isat)
    for rm in ("ppt_p", "calibrated:ar_800nm_8c_ppt_p_3d"):
        Dm = np.array([GasJet(Ip=IP["Ar"], depletion=True, rate_model=rm).response(np.sqrt(i / AU_I), W1600, n_cycles=13.0, pts_per_cycle=200)
                       ["ionization_fraction"] for i in I])
        pred[rm] = {"I_sat": _isat(I, Dm), "I_sat_rel_error": _isat(I, Dm) / isat - 1,
                    "max_rel_depletion_error_0p5_2_Isat": float(np.max(np.abs(Dm[sel] / D[sel] - 1)))}
    pairs = {}
    for v in ("l_max", "dt"):
        for Iv, (key, m0, m1) in ch.get(v, {}).items():
            kb, b0, b1 = ch["base"][Iv]
            Db = 1.0 - float(b0["P_ground"]) ** 2 * float(b1["P_ground"]) ** 4
            Dp = 1.0 - float(m0["P_ground"]) ** 2 * float(m1["P_ground"]) ** 4
            n = float(_nc(Iv, IP["Ar"], W1600))
            eb, sb = _end(*_closed(z, kb, W1600), n, b0["nyquist_order"], n)
            ep, sp = _end(*_closed(z, key, W1600), n, m0["nyquist_order"], n)
            pairs[v] = {"I": Iv, "depletion_rel_change": abs(Dp - Db) / max(Db, 1e-300), "end_status": [sb, sp],
                        "end_change": ep - eb if sb == sp == "ok" else None, "grid": m0.get("grid")}
    ok = [p for p in pts if p["status"] == "ok"]
    return {"points": pts, "by_status": {k: sum(p["status"] == k for p in pts) for k in ("ok", "capped", "floor", "undefined")},
            "I_sat_3d": isat, "I_sat_3d_merge": S["r9_6"]["I_sat_3d"], "map": {"name": name, "metrics": cal.metrics, "written": bool(write_map and not same),
                                                                             "same_fit_as_the_merge": bool(np.allclose(cal.log_k, merged["log_k"], rtol=1e-6, atol=1e-8))},
            "transfer": pred, "map_800nm_transfers": bool(abs(pred["calibrated:ar_800nm_8c_ppt_p_3d"]["I_sat_rel_error"]) <= 0.02 and
                                                          pred["calibrated:ar_800nm_8c_ppt_p_3d"]["max_rel_depletion_error_0p5_2_Isat"] <= 0.05),
            "pairs": pairs, "ok_end_range": [min(p["end"] for p in ok), max(p["end"] for p in ok)] if ok else None,
            "ok_intensity_range": [min(p["I"] for p in ok), max(p["I"] for p in ok)] if ok else None}


# -------------------------------------------------------------------------------------------------------------
def r9_7(S):
    """The output sampling of R8-1's 3D amplitudes: H3-H25 from the 480-sample dipole
    against every fourth sample (120, the photoelectron and bunching runs'), the three intensities of R8-1's driver range; the SFA and 1D TDSE numbers as merged."""
    from ultrafastq.qo_core.adapters import _ft_amplitudes
    z, meta = _npz("r9_7")
    orders = list(range(3, 27, 2))
    rows = []
    for stem, m in sorted(meta.items(), key=lambda kv: kv[1]["intensity"]):
        n, dt = int(z[f"{stem}__n"]), float(z[f"{stem}__dt"])
        t, d = np.arange(n) * dt, z[f"{stem}__dipole"].astype(float)
        full = _ft_amplitudes(t, d, W800, orders, 1.0)
        sub = _ft_amplitudes(t[::4], d[::4], W800, orders, 1.0)
        rel = np.abs(sub - full) / np.maximum(np.abs(full), 1e-300)
        rows.append({"intensity": float(m["intensity"]), "pts_per_cycle": int(m["pts_per_cycle"]), "headroom_required": int(m["headroom_required"]),
                     "relative_amplitude_change": rel.tolist(), "max": float(rel.max()), "argmax_order": orders[int(np.argmax(rel))],
                     "H3_H5": rel[:2].tolist(), "max_H3_H13": float(rel[:6].max())})
    return {"orders": orders, "tdse3d": rows, "sfa": S["r9_7"]["sfa"], "tdse1d": S["r9_7"]["tdse1d"],
            "consequence": "R8-1's 120-sample 3D amplitudes hold at H3-H5 (1-6 %) and not at H15-H25; R10-1 of the 400-sample bunching runs reran the 3D part at "
                           ">= 400 samples per cycle and supersedes R8-1's 3D g2"}


# -------------------------------------------------------------------------------------------------------------
def r9_8(S):
    """The experiment-facing trajectory level at 1600 nm with the corrected p-shell rates (4 seeds per mean): the ends of
    the returned spectra with the 2.22.0 measure, the level, c on the 47-point single-atom grid (its ends with the same
    measure) and the flatness R."""
    from ultrafastq.semiclassical.sfa import spectrum_cutoff
    from ultrafastq.strong_field.calibration import saturation_from_curve
    z, meta = _npz("r9_8")
    g = np.load(os.path.join(ROOT, "docs", "data", "argon_grid_1600nm.npz"))
    I, h, Sg = g["intensities"], g["harmonics"], g["spectra"]
    nc = _nc(I, IP["Ar"], W1600)
    ends = np.array([spectrum_cutoff(h, Sg[i], plateau_band=(11.0, float(min(nc[i], h[-1])))) for i in range(I.size)])
    ok = (nc >= 15) & (nc < 0.97 * h[-1]) & (ends < 0.99 * h[-1])
    isat = float(saturation_from_curve(I, g["eta_end"]))
    by = defaultdict(list)
    seeds = []
    for stem, m in sorted(meta.items()):
        hh, s = _spectrum(z, stem)
        mean = float(m["mean_wcm2"])
        e, st = _end(hh, s, _nc(mean, IP["Ar"], W1600), float(hh.max()), _nc(mean, IP["Ar"], W1600))
        seeds.append({"x": float(m["x"]), "seed": int(m["seed"]), "end": e, "status": st, "worker_end": float(m["end"]), "ionization": float(m["ionization"])})
        if st == "ok":
            by[float(m["x"])].append(e)
    means = {f"{x:g}": {"seeds": len(v), "mean": float(np.mean(v)), "se": float(np.std(v, ddof=1) / np.sqrt(len(v))) if len(v) > 1 else None}
             for x, v in sorted(by.items())}
    out = {"I_sat": isat, "seeds": seeds, "ends": means}
    if all(k in means for k in ("0.35", "0.5", "0.7")):
        level = 0.5 * (means["0.35"]["mean"] + means["0.5"]["mean"])
        mono = np.maximum.accumulate(ends[ok])
        coh = {x: float(np.interp(np.log(x * isat), np.log(I[ok]), ends[ok])) for x in (0.35, 0.7)}
        out.update({"level": level, "c": float(np.exp(np.interp(level, mono, np.log(I[ok]))) / isat),
                    "R": (means["0.7"]["mean"] - means["0.35"]["mean"]) / (coh[0.7] - coh[0.35])})
    out["merge"] = {k: S["r9_8"][k] for k in ("c", "R", "level", "I_sat")}
    out["round5"] = S["r9_8"]["round5"]
    out["intensity_level_now"] = S["r9_8"]["intensity_level_now"]
    return out


# -------------------------------------------------------------------------------------------------------------
def r8_8(S):
    """Node certificates of the SFA clamp scans: the -25 dB ensemble end at 192 and 384 nodes (certified within one
    order), and the errors of the 12- and 48-node ends stored in docs/data/node_scan.json."""
    pts = []
    for p in S["r8_8"]["points"]:
        pts.append({k: p.get(k) for k in ("rate_model", "intensity", "change_192_384", "certified", "error_12", "error_48")}
                   | {"end_384": p["ends"]["384"]["25"] if "384" in p["ends"] else None})
    cert = defaultdict(list)
    for p in pts:
        if p["certified"]:
            cert[p["rate_model"]].append(p["intensity"])
    return {"points": pts, "certified": {k: sorted(v) for k, v in cert.items()},
            "certified_counts": {m: f"{len(cert[m])}/{sum(p['rate_model'] == m for p in pts)}" for m in ("adk", "ppt_exact")},
            "max_abs_error_12": max(abs(p["error_12"]) for p in pts if p["error_12"] is not None),
            "max_abs_error_48": max(abs(p["error_48"]) for p in pts if p["error_48"] is not None)}


# -------------------------------------------------------------------------------------------------------------
def r8_9(S):
    """The Qprop references from the recorded commands (rows, 1s energies, the ATI run)."""
    c = json.load(open(os.path.join(RAW, "commands.json")))
    ati = c.get("r8_9_ati/r8_9_ati_result.json", {})
    rows = S["r8_9"]["rows"]
    return {"rows": [{k: r[k] for k in ("I", "end", "depletion", "end_within_0p01", "depletion_rel")} | {"stored_end": r["stored"]["end"]} for r in rows],
            "energies": S["r8_9"]["energies"], "all_reproduce": all(r["end_within_0p01"] and r["depletion_rel"] <= 1e-6 for r in rows)
            and all(e["reproduces"] for e in S["r8_9"]["energies"]), "ati": {k: v for k, v in ati.items() if not isinstance(v, (list, dict))}}


# -------------------------------------------------------------------------------------------------------
def commands(S):
    """The command families: R8-10 (containers), R8-11 (level 2 of the reproduction), R8-12 (the workflows on Della),
    R8-13 (the batched kernels on many cores)."""
    from ultrafastq.reproduce import current_rule_name, current_rule_names
    c = json.load(open(os.path.join(RAW, "commands.json")))
    rep = c["r8_11/reproduction-report.json"]
    ran = {k[5:]: v for k, v in rep["steps"].items() if k.startswith("rule ")}      # the names the report ran with
    rules = {current_rule_name(k): v for k, v in ran.items()}
    status = defaultdict(list)
    for k, v in sorted(rules.items()):
        status[v["status"]].append(k)
    missing = sorted({current_rule_name(k) for k, v in ran.items()
                      if v["status"] == "failed" and any("No such file" in ln for ln in c.get(f"r8_11/rules/{k}.log", []))})
    order = [current_rule_names(p) for p in rep["problems"] if "does not run after it" in p]
    perf = {}
    for t in (1, 2, 4, 8, 16, 32):
        k = c[f"r8_13/perf_threads_{t}.json"]["measurement"]["kernels"]
        perf[str(t)] = {n: v["seconds"] for n, v in sorted(k.items())}
    built = {name: not any("FATAL" in ln for ln in c.get(f"r8_10/build_{name}.log", ["FATAL: no log"])) for name in ("ultrafastq", "qprop")}
    rows = []
    for ln in c.get("r8_12/ingest_clamp.md", "").splitlines():
        cells = [x.strip() for x in ln.strip().strip("|").split("|")]
        if len(cells) == 3 and cells[0].startswith("`") and cells[1] in ("differs", "identical", "within", "new"):
            rows.append({"file": cells[0].strip("`").rsplit("/", 1)[-1], "status": cells[1], "largest_relative_difference": cells[2]})
    return {"r8_10": {"built": built, "ultrafastq_sif": "failed: the build fetched ghcr.io/ultrafastq/ultrafastq:2.15.1 (not published: 403)",
                      "qprop_sif": "built; the 1s energy at dr 0.2 inside it reproduces (-0.5001510772)"},
            "r8_11": {"rules": len(rules), "by_status": {k: sorted(v) for k, v in status.items()}, "seconds": rep["seconds"], "jobs": rep["jobs"],
                      "failed_for_a_missing_input": missing, "dependency_order_problems": order,
                      "native_tdse3d_argon_grids": "the s-state ADK control compared the spectra over every harmonic, down to the floor, at a relative 1e-8: "
                                            "max 4.66 on Della (another CPU and BLAS); its failure removed the grids nine rules read"},
            "r8_12": {"profile": "the group 'nodes' was submitted as one job with the summed resources (snakemake 9.27, executor plugin 2.8): "
                                 "6 group jobs failed at once; with --group-components nodes=1 the workflow ran",
                      "config": "--config's nargs took 'accept_all' as a value: the target must come first",
                      "accept": "rejected: H_800_16c saturation end 287.5 against the stored 147.4 (relative 0.487); H_800_32c ensemble without "
                                "weight_sum; the trajectory point M4_adk_x0.35_n384_s0 end 65.47 against 68.97, ionization 0.17521 against 0.17273",
                      "ingest_rows": rows},
            "r8_13": {"kernel_seconds_by_threads": perf, "wall_seconds_by_threads": {"1": 56, "2": 46, "4": 43, "8": 41, "16": 41, "32": 41},
                      "note": "the threaded kernels scale: the SFA batch 22 times on 32 threads (1.73 to 0.079 s), the ensemble layer 12 "
                              "times; the wall time of perf run (56 to 41 s) is held by parallel.map on 192 processes (jobs = the CPU count), "
                              "23 s for 24 shots of 0.07 s that take 1 s serially: the process pool's start-up"}}


# --------------------------------------------------------------------------------------------------------------- main
def main():
    import ultrafastq
    S = json.load(open(os.path.join(DATA, "summary_round9.json")))
    sha = hashlib.sha256(open(os.path.join(DATA, "summary_round9.json"), "rb").read()).hexdigest()
    out = {"source": SOURCE, "library": ultrafastq.__version__, "summary_sha256": sha,
           "end_measure": "semiclassical.sfa.measured_end (moving average shortened at the ends; capped/floor by the "
                          "strongest member's cutoff and the headroom 1.3 (N_c + 30))",
           "r9_1": r9_1(S), "r9_2": r9_2(S), "r9_3": r9_3(S), "r9_4": r9_4(S), "r9_5": r9_5(S), "r9_6": r9_6(S), "r9_7": r9_7(S),
           "r9_8": r9_8(S), "r8_7": r8_7(S), "r8_8": r8_8(S), "r8_9": r8_9(S), "commands": commands(S),
           "core_hours": 2135.6, "tasks": {"planned": 1672, "run": 1198, "held": "R9-2 replica 2 (384)", "superseded": "R8-3b (90; 43 completed)"}}
    out = _round(out)
    json.dump(out, open(os.path.join(DATA, "derived.json"), "w"), indent=1)
    json.dump(out, open(PACKAGED, "w"), separators=(",", ":"))
    print("written", os.path.join(DATA, "derived.json"), "and", PACKAGED)


if __name__ == "__main__":
    main()
