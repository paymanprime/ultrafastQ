# SPDX-License-Identifier: MIT
"""Experimental-data interface: files → the library's standard dicts.

Loaders and writers that turn measured records into the exact
structures the retrieval functions consume, so that
:mod:`ultrafastq.quantum_streaking` fits and
:mod:`ultrafastq.hhg_click_statistics` witnesses run unchanged on lab
data. Formats: CSV (two layouts, auto-detected) and NumPy ``.npz``
(the zero-dependency binary path).

Streaking CSV layouts:

* SUMMARY — columns ``delay, mean, var[, n]``: one row per delay with
  precomputed per-delay sample mean/variance and (optionally) the
  electron count n (needed for uncertainty propagation).
* LONG — columns ``delay, p``: one row per detected electron;
  grouped by delay into unbiased per-delay statistics via
  :func:`empirical_trace`.

Click CSV layout: a single column ``clicks`` (one row per shot) or
``clicks, count`` (pre-tallied).
"""

from __future__ import annotations

import csv
from typing import Optional, Sequence

import numpy as np

# ---------------------------------------------------------------------------
# building the standard trace dict from raw electrons
# ---------------------------------------------------------------------------

def empirical_trace(
    delays: np.ndarray,
    momentum_samples: Sequence[np.ndarray],
    omega: float = 0.057,
    coupling: float = 0.08,
    sigma0_sq: float = 2e-4,
    envelope: Optional[np.ndarray] = None,
) -> dict:
    """Standard streaking-trace dict from raw per-delay electron
    momenta: per-delay sample mean and UNBIASED sample variance, plus
    ``n_per_delay`` for downstream uncertainty propagation."""
    delays = np.asarray(delays, dtype=float)
    means, varis, ns, mu4s = [], [], [], []
    for p in momentum_samples:
        p = np.asarray(p, dtype=float)
        if len(p) < 2:
            raise ValueError("need >= 2 electrons per delay")
        means.append(float(p.mean()))
        varis.append(float(p.var(ddof=1)))
        ns.append(len(p))
        mu4s.append(float(np.mean((p - p.mean()) ** 4)))
    f = (np.ones_like(delays) if envelope is None
         else np.asarray(envelope, dtype=float))
    return {
        "delays": delays,
        "mean_p": np.array(means),
        "var_p": np.array(varis),
        "n_per_delay": np.array(ns, dtype=int),
        "mu4_p": np.array(mu4s),
        "omega": float(omega),
        "coupling": float(coupling),
        "sigma0_sq": float(sigma0_sq),
        "envelope": f,
        "provenance": "empirical",
    }


# ---------------------------------------------------------------------------
# CSV
# ---------------------------------------------------------------------------

def load_streaking_csv(path: str, omega: float = 0.057,
                       coupling: float = 0.08,
                       sigma0_sq: float = 2e-4) -> dict:
    """Load a streaking trace from CSV (layout auto-detected from the
    header: ``delay,mean,var[,n]`` summary or ``delay,p`` long)."""
    with open(path, newline="") as fh:
        rows = list(csv.reader(fh))
    header = [h.strip().lower() for h in rows[0]]
    data = np.array([[float(x) for x in r] for r in rows[1:]])
    if header[:3] == ["delay", "mean", "var"]:
        out = {
            "delays": data[:, 0],
            "mean_p": data[:, 1],
            "var_p": data[:, 2],
            "omega": float(omega),
            "coupling": float(coupling),
            "sigma0_sq": float(sigma0_sq),
            "envelope": np.ones(len(data)),
            "provenance": f"csv:{path}",
        }
        if len(header) > 3 and header[3] == "n":
            out["n_per_delay"] = data[:, 3].astype(int)
        return out
    if header == ["delay", "p"]:
        uniq = np.unique(data[:, 0])
        groups = [data[data[:, 0] == d, 1] for d in uniq]
        tr = empirical_trace(uniq, groups, omega=omega,
                             coupling=coupling, sigma0_sq=sigma0_sq)
        tr["provenance"] = f"csv:{path}"
        return tr
    raise ValueError(f"unrecognized streaking CSV header: {header}")


def save_trace_csv(trace: dict, path: str) -> None:
    """Write a trace dict as summary CSV (``delay,mean,var[,n]``)."""
    has_n = "n_per_delay" in trace
    with open(path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["delay", "mean", "var"] + (["n"] if has_n else []))
        for i in range(len(trace["delays"])):
            row = [trace["delays"][i], trace["mean_p"][i],
                   trace["var_p"][i]]
            if has_n:
                row.append(int(trace["n_per_delay"][i]))
            w.writerow(row)


def load_click_records_csv(path: str, n_detectors: int) -> dict:
    """Click records → empirical click distribution.

    CSV: ``clicks`` (one row per shot) or ``clicks,count``
    (pre-tallied). Returns ``pk`` (frequencies over 0..N clicks),
    ``counts``, ``n_shots``, ``n_detectors``.
    """
    with open(path, newline="") as fh:
        rows = list(csv.reader(fh))
    header = [h.strip().lower() for h in rows[0]]
    data = np.array([[float(x) for x in r] for r in rows[1:]])
    counts = np.zeros(n_detectors + 1)
    if header == ["clicks"]:
        for k in data[:, 0].astype(int):
            counts[k] += 1
    elif header == ["clicks", "count"]:
        for k, c in data:
            counts[int(k)] += c
    else:
        raise ValueError(f"unrecognized click CSV header: {header}")
    n_shots = counts.sum()
    return {
        "pk": counts / n_shots,
        "counts": counts.astype(int),
        "n_shots": int(n_shots),
        "n_detectors": int(n_detectors),
        "provenance": f"csv:{path}",
    }


# ---------------------------------------------------------------------------
# npz (binary, zero extra dependencies)
# ---------------------------------------------------------------------------

_TRACE_KEYS = ("delays", "mean_p", "var_p", "envelope")
_TRACE_SCALARS = ("omega", "coupling", "sigma0_sq")


def save_trace_npz(trace: dict, path: str) -> None:
    """Binary round trip of a trace dict via ``numpy.savez``."""
    payload = {k: np.asarray(trace[k]) for k in _TRACE_KEYS}
    for k in _TRACE_SCALARS:
        payload[k] = np.array(trace[k])
    if "n_per_delay" in trace:
        payload["n_per_delay"] = np.asarray(trace["n_per_delay"])
    np.savez(path, **payload)


def load_trace_npz(path: str) -> dict:
    with np.load(path) as z:
        out = {k: z[k] for k in _TRACE_KEYS if k in z}
        for k in _TRACE_SCALARS:
            out[k] = float(z[k])
        if "n_per_delay" in z:
            out["n_per_delay"] = z["n_per_delay"].astype(int)
    out["provenance"] = f"npz:{path}"
    return out
