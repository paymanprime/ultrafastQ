"""One argon run from a run list with lines "<intensity W/cm^2> <m>":
    python task_argon/run_one_argon.py --list task_argon/runlist_b2a.txt --index $SLURM_ARRAY_TASK_ID"""
import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from adapter_argon import run_argon  # noqa: E402

p = argparse.ArgumentParser()
p.add_argument("--list"); p.add_argument("--index", type=int)
p.add_argument("--intensity", type=float); p.add_argument("--m", type=int, default=0)
p.add_argument("--force", action="store_true")
a = p.parse_args()
if a.intensity is None:
    rows = [ln.split("#")[0].split() for ln in open(a.list)]
    rows = [r for r in rows if r]
    a.intensity, a.m = float(rows[a.index][0]), int(rows[a.index][1])
meta = run_argon(a.intensity, a.m, cfg={"force": a.force})
print(json.dumps({k: meta[k] for k in ("I_wcm2", "m", "E_3p", "P_ground", "P_r20", "wall_s")}))
