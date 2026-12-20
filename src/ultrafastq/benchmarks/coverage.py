# SPDX-License-Identifier: MIT
"""The coverage matrix of the domain engines (domain engines → the cores they consume) and the fingerprint of the
core with its comparison (:func:`escape_log`: the core files that changed between two fingerprints), generated from the
tree."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path as _Path
from typing import Optional

CORE_NAMESPACES = ("conventions", "modes", "numerics", "capability", "channels", "povm", "observables", "correlations",
                   "ensembles", "hybrid", "open_systems", "gaussian_multimode", "nongaussian", "states")
DOMAIN_ENGINES = ("qhhg.PairSource", "xray_qo.ChaoticSource", "atom_optics.MatterWaveTwinBeams", "symmetry.symmetry_from_field",
                  "structured_light.chirality_distribution", "applications.etpa_detectability", "applications.key_rate_with_ceiling")


def core_fingerprint(root: Optional[str] = None) -> dict:
    """SHA-256 of every source file of the core namespaces: the escape log compares two of these."""
    root = root or os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    out = {}
    for ns in CORE_NAMESPACES:
        path = os.path.join(root, ns)
        files = []
        if os.path.isdir(path):
            for base, _, names in os.walk(path):
                files += [os.path.join(base, f) for f in names if f.endswith(".py")]
        elif os.path.isfile(path + ".py"):
            files = [path + ".py"]
        for f in sorted(files):
            rel = os.path.relpath(f, root)
            out[rel] = hashlib.sha256(_Path(f).read_bytes()).hexdigest()
    return out


def escape_log(before: dict, after: dict, *, registrations: tuple = ("capability.py",)) -> dict:
    """Core files that changed between two fingerprints.  Registration files (the capability seeds an engine
    adds) are listed separately and are not escapes; every other changed core file is one."""
    changed = sorted(k for k in set(before) | set(after) if before.get(k) != after.get(k))
    regs = [k for k in changed if os.path.basename(k) in registrations]
    esc = [k for k in changed if k not in regs]
    return {"n_escapes": len(esc), "changed_files": esc, "registrations": regs}


def coverage_matrix(fmt: str = "markdown") -> str:
    from ..capability import CAPABILITIES
    rows = []
    for eng in DOMAIN_ENGINES:
        cap = CAPABILITIES.get(eng)
        if cap is None:
            continue
        cores = sorted(r.split(":", 1)[1] for r in cap.requires if r.startswith("core:"))
        carriers = sorted(r.split(":", 1)[1] for r in cap.requires if r.startswith("carrier:"))
        rows.append((eng, ", ".join(cores) or "—", ", ".join(carriers) or "—", ", ".join(sorted(cap.provides)), ", ".join(cap.flags)))
    if fmt == "markdown":
        lines = ["| Engine | Cores consumed | Carriers | Provides | Flags |", "|---|---|---|---|---|"]
        lines += [f"| `{r[0]}` | {r[1]} | {r[2]} | {r[3]} | {r[4]} |" for r in rows]
        return "\n".join(lines)
    return "\n".join(" | ".join(r) for r in rows)


__all__ = ["CORE_NAMESPACES", "DOMAIN_ENGINES", "core_fingerprint", "escape_log", "coverage_matrix"]
