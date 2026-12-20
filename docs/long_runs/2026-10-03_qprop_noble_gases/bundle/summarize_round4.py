"""Collect the round-4 results into results/summary_round4.{json,md}.
    python summarize_round4.py --dir ~/cluster_bundle_v2_38/results_round4
Reads b1_importance.json (task B1), b2a_saturation.json and b2b_argon_ensembles.json (task B2), and
accept_argon.json (task_argon/), whichever exist; lists sha256 prefixes of every file read."""
import argparse
import hashlib
import json
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--dir", default=str(Path.home() / "cluster_bundle_v2_38" / "results_round4"))
p.add_argument("--accept", default=str(Path.home() / "cluster_bundle_v2_38" / "task_argon" / "accept_argon.json"))
a = p.parse_args()
d = Path(a.dir); out = {"files": {}}; md = ["# Round-4 summary", ""]


def load(path):
    path = Path(path)
    if not path.exists():
        return None
    out["files"][str(path)] = hashlib.sha256(path.read_bytes()).hexdigest()[:16]
    return json.load(open(path))


b1 = load(d / "b1_importance.json")
if b1:
    out["B1"] = b1.get("summary", {}); out["B1_means"] = b1.get("means", {})
    md += ["## B1: 3D hydrogen, importance-stratified ensembles", "", "| x | replica ends | spread | accepted | combined | coherent |", "|---|---|---|---|---|---|"]
    for x, v in b1.get("means", {}).items():
        md.append(f"| {x} | {', '.join(f'{e:.2f}' for e in v['replica_ends'])} | {v['replica_spread']:.2f} | {v['accepted']} | {v['end_combined']:.2f} | {v['coherent_end']:.2f} |")
    s = b1.get("summary")
    if s:
        md += ["", f"- R (0.35-0.7 I_sat) = {s['R']:.3f} (replicas {', '.join(f'{r:.3f}' for r in s['R_replicas'])}); coherent rise {s['rise_coherent']:.2f}",
               f"- level (0.35, 0.5 I_sat) = {s['level']:.2f}; c = {s['c']:.3f} (at the two means {s['c_at_means'][0]:.3f}, {s['c_at_means'][1]:.3f})",
               f"- all replicas within 1 order: {s['all_replicas_accepted']}"]
    md.append("")
acc = load(a.accept)
if acc:
    out["B2_acceptance"] = {"config": acc.get("config"), "checks": acc.get("checks"), "energies": acc.get("energies"), "cost_projection_core_h": acc.get("cost_projection_core_h")}
    md += ["## B2 acceptance (argon model)", "", "```", json.dumps(out["B2_acceptance"], indent=1), "```", ""]
b2a = load(d / "b2a_saturation.json")
if b2a:
    out["B2a"] = {k: b2a[k] for k in ("I_sat_closed_shell", "I_sat_orbital_m0", "E_3p", "potential") if k in b2a}
    out["B2a"]["library_models"] = {k: {"I_sat": v["I_sat"], "rms_log_depletion": v["log_depletion_rms_vs_3d_closed"]} for k, v in b2a.get("library_models", {}).items()}
    md += ["## B2a: 3D argon saturation", "", f"- I_sat closed shell {b2a['I_sat_closed_shell']:.4e}, per orbital (m = 0) {b2a['I_sat_orbital_m0']:.4e} W/cm^2"]
    md += [f"- library {k}: I_sat {v['I_sat']:.4e} (ratio {v['I_sat'] / b2a['I_sat_closed_shell']:.3f}), rms log-depletion difference {v['log_depletion_rms_vs_3d_closed']:.3f}"
           for k, v in b2a.get("library_models", {}).items()]
    md.append("")
b2b = load(d / "b2b_argon_ensembles.json")
if b2b:
    out["B2b"] = b2b.get("summary", {}); out["B2b_means"] = b2b.get("means", {})
    md += ["## B2b: 3D argon ensembles (m = 0, dipole route)", ""] + [f"- x = {x}: end {v['end']:.2f}, coherent {v['coherent_end']:.2f}" for x, v in b2b["means"].items()]
    s = b2b["summary"]; md += [f"- R = {s['R']:.3f}; level {s['level']:.2f}; c = {s['c']:.3f}", ""]
Path("results").mkdir(exist_ok=True)
json.dump(out, open("results/summary_round4.json", "w"), indent=1)
open("results/summary_round4.md", "w").write("\n".join(md) + "\n")
print("\n".join(md))
