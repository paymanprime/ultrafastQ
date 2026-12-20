# SPDX-License-Identifier: MIT
"""The external references as a workflow.

Every comparison with an independent code (``benchmarks.independent``: QuTiP, PIQS, The Walrus, the PNR, homodyne and
open-system QED engines, the stored CUED references) runs as its own job, and every stored output of an external
program (``benchmarks/data/external/references.json``: the Qprop runs, CUED's regression data) is verified against its
recorded hashes in another; ``report`` collects them, and the run is accepted when every comparison passes or is
skipped for a code that is not installed, and every reference verifies.  On a cluster the comparisons run in parallel
with the image that has every independent code installed (the ``validation`` extra).

* :func:`comparisons` / :func:`references`: the jobs;
* :func:`compare`, :func:`verify`: one job each;
* :func:`report`: the summary and the acceptance.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Optional, Sequence

__all__ = ["comparisons", "references", "compare", "verify", "report", "main"]


def comparisons() -> list:
    """The names of the independent-code comparisons (one job each)."""
    from ..benchmarks.independent import comparisons as _c
    return sorted(_c())


def references() -> list:
    """The keys of the stored external references (one verification job each)."""
    from ..benchmarks.independent_codes import external_references
    return sorted(external_references())


def _jsonable(x):
    import numpy as np
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return _jsonable(x.tolist())
    if isinstance(x, (np.floating, np.integer, np.bool_)):
        return x.item()
    if isinstance(x, (int, float, str, bool)) or x is None:
        return x
    return str(x)


def compare(check: str) -> dict:
    """One comparison: its result (``available``, ``passed``, the deviation and the tolerance, the wall time)."""
    from ..benchmarks.independent import comparisons as _c
    from ..benchmarks.independent import run
    spec = _c()[check]
    t0 = time.perf_counter()
    res = run(check)
    value = res.get(spec["value"]) if isinstance(spec.get("value"), str) else None
    return {"check": check, "code": spec["code"], "available": bool(res.get("available", True)), "passed": bool(res.get("passed", False)),
            "value": _jsonable(value), "tolerance": _jsonable(res.get("tolerance")), "seconds": time.perf_counter() - t0,
            "result": _jsonable({k: v for k, v in res.items() if k not in ("seconds",)})}


def verify(key: str) -> dict:
    """One stored reference against its recorded hashes."""
    from ..benchmarks.independent_codes import external_references, verify_reference
    rep = verify_reference(external_references()[key])
    return {"reference": key, **_jsonable(rep)}


def report(rows: Sequence[dict]) -> dict:
    """The run's summary: accepted when every available comparison passes and every reference verifies."""
    comps = [r for r in rows if "check" in r]
    refs = [r for r in rows if "reference" in r]
    failed = [r["check"] for r in comps if r["available"] and not r["passed"]]
    skipped = [r["check"] for r in comps if not r["available"]]
    bad_refs = [r["reference"] for r in refs if not r.get("ok", r.get("verified", False))]
    return {"accepted": not failed and not bad_refs, "comparisons": len(comps), "passed": len(comps) - len(failed) - len(skipped),
            "failed": failed, "skipped": skipped, "references": len(refs), "references_failed": bad_refs}


def _write(path, data) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(data, indent=1) + "\n")
    tmp.replace(p)


def main(argv: Optional[Sequence[str]] = None) -> int:
    """``python -m ultrafastq.workflows.external STEP ...``: one job of the external-references workflow."""
    from . import provenance
    ap = argparse.ArgumentParser(prog="python -m ultrafastq.workflows.external", description=main.__doc__)
    sub = ap.add_subparsers(dest="step", required=True)
    for step in ("compare", "verify", "report", "list"):
        a = sub.add_parser(step)
        if step == "compare":
            a.add_argument("--check", required=True)
        if step == "verify":
            a.add_argument("--reference", required=True)
        if step == "report":
            a.add_argument("--inputs", nargs="+", required=True)
        if step != "list":
            a.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.step == "list":
        print(json.dumps({"comparisons": comparisons(), "references": references()}, indent=1))
        return 0
    t0 = time.time()
    inputs: list = []
    if a.step == "compare":
        out = compare(a.check)
    elif a.step == "verify":
        out = verify(a.reference)
    else:
        inputs = list(a.inputs)
        out = report([json.loads(Path(p).read_text()) for p in a.inputs])
        print(("accepted" if out["accepted"] else "rejected") + f": {out['passed']} of {out['comparisons']} comparisons passed, "
              f"{len(out['skipped'])} skipped, {out['references'] - len(out['references_failed'])} of {out['references']} references verified")
    _write(a.out, out)
    provenance(a.out, command=[sys.executable, "-m", "ultrafastq.workflows.external", *(argv or sys.argv[1:])], inputs=inputs,
               seconds=time.time() - t0)
    return 0 if a.step != "report" or out["accepted"] else 1


if __name__ == "__main__":                                           # pragma: no cover
    sys.exit(main())
