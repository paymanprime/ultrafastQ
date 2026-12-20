"""The rules of level 2 that differed on the cluster, run again on the release machine:
docs/long_runs/2026-11-29_convergence_partners/data/level2_release_machine.json.

Level 2 of the reproduction on the cluster (ultrafastq 3.1.3) found 27 rules whose reruns differ from the stored
outputs.  Whether a rule differs because the machine does, or because its stored output was older than the code, is
decided by running the rule on the machine that stored it:

    ultrafastq reproduce paper --level 2 --no-paper --only <the rules> --outdir DIR

This script reduces the reports of such runs (``DIR/rules/<rule>.json``) to the differences they list against the
stored outputs, in the form of ``extract.py``'s level-2 block; ``analysis.py`` then compares, value by value, what the
cluster's rerun gave with what this machine's rerun gives.

Usage: ``python docs/long_runs/2026-11-29_convergence_partners/release_machine_reruns.py DIR [DIR ...]``.
"""
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "data", "level2_release_machine.json")


def main(directories):
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(HERE))), "src"))
    import ultrafastq
    rules = {}
    for d in directories:
        for path in sorted(glob.glob(os.path.join(d, "rules", "*.json"))):
            name = os.path.basename(path)[:-5]
            with open(path) as f:
                step = json.load(f)
            row = {"status": step["status"], "seconds": step.get("seconds"), "outputs": {}}
            for out, o in step.get("outputs", {}).items():
                row["outputs"][out] = {"status": o.get("status"), "values": o.get("values"), "max_rel": o.get("max_rel"),
                                       "differences": len(o.get("diffs", [])), "added": len(o.get("added", [])),
                                       "first": [[x[0]] + [v if not isinstance(v, str) else v[:80] for v in x[1:]]
                                                 for x in o.get("diffs", [])[:10]]}
            rules.setdefault(name, row)
    out = {"library": ultrafastq.__version__, "machine": "the release machine (two cores, one thread per rule)", "rules": rules}
    with open(OUT, "w") as f:
        f.write(json.dumps(out, indent=1, sort_keys=True) + "\n")
    print(f"wrote {OUT}: {len(rules)} rules, " + ", ".join(f"{sum(1 for r in rules.values() if r['status'] == s)} {s}"
                                                         for s in sorted({r['status'] for r in rules.values()})))


if __name__ == "__main__":
    main(sys.argv[1:])
