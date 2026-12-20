"""Summarize the harmonic-statistics runs (docs/data/harmonic_statistics/*.json) into summary.json and a markdown table."""
import json
from pathlib import Path

import numpy as np

D = Path(__file__).resolve().parent / "data" / "harmonic_statistics"
runs = {f.stem: json.load(open(f)) for f in sorted(D.glob("*.json")) if f.stem != "summary"}
orders = next(iter(runs.values()))["orders"]
rows = []
summary = {"orders": orders, "runs": {}, "depletion_ratio": {}}
for k, r in runs.items():
    summary["runs"][k] = {"g2": r["g2"], "g2_lo": r["g2_lo"], "g2_hi": r["g2_hi"], "squeezing_db_per_g2": r["squeezing_db_per_g2"],
                          "model": r["model"], "x": r["x"], "depletion": r["depletion"], "n_samples": r["n_samples"]}
for x in (0.35, 0.5, 0.7):
    a, b = runs.get(f"sfa_x{x:.2f}_dep"), runs.get(f"sfa_x{x:.2f}_nodep")
    if a and b:
        summary["depletion_ratio"][f"{x:.2f}"] = (np.array(a["g2"]) / np.array(b["g2"])).tolist()
(D / "summary.json").write_text(json.dumps(summary, indent=1))
lines = ["| order | " + " | ".join(runs) + " |", "|---|" + "---|" * len(runs)]
for i, q in enumerate(orders):
    cells = [f"{r['g2'][i]:.3g} [{r['g2_lo'][i]:.3g}, {r['g2_hi'][i]:.3g}]" for r in runs.values()]
    lines.append(f"| H{q} | " + " | ".join(cells) + " |")
lines += ["", "Squeezing coefficient (dB per g^2, negative is squeezing):", "",
          "| order | " + " | ".join(runs) + " |", "|---|" + "---|" * len(runs)]
for i, q in enumerate(orders):
    lines.append(f"| H{q} | " + " | ".join(f"{r['squeezing_db_per_g2'][i]:.3g}" for r in runs.values()) + " |")
(D / "table.md").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
for x, ratio in summary["depletion_ratio"].items():
    print(f"x = {x}: g2 with / without depletion: " + ", ".join(f"H{q} {v:.3g}" for q, v in zip(orders, ratio)))
