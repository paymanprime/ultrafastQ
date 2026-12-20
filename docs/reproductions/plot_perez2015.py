"""
Perez, Spasibko, Sharapova, Tikhonova, Leuchs, Chekhova, 'Giant narrowband twin-beam generation along the pump-energy propagation direction'; with Perez et al., Opt. Lett. 39, 2403 (2014) (2015)
==================================================================================================================================================================================================

Paper-reproduction gallery entry for the benchmark record ``perez2015``:
Perez, Spasibko, Sharapova, Tikhonova, Leuchs, Chekhova, 'Giant narrowband twin-beam generation along the pump-energy propagation direction'; with Perez et al., Opt. Lett. 39, 2403 (2014) (2015), Nat. Commun. 6, 7707, doi:10.1038/ncomms8707.

The library's validation checks for this record are run, their measured
values compared with the published quantities (with the record's
confidence labels), and, if a digitized curve is attached at
``digitized/perez2015.csv`` (columns x, y[, yerr]), it is overlaid on the model.
No digitized data ship with the library.
"""

import os
import numpy as np
import matplotlib.pyplot as plt
from ultrafastq.benchmarks import get_benchmark, run_validation_suite

record = get_benchmark("perez2015")
results = run_validation_suite(keys=["perez2015"])["results"]
for r in results:
    print(f"{r.check}: kind={r.kind} passed={r.passed} computed={r.computed} published={r.measured} pull={getattr(r, 'pull', None)}")

fig, ax = plt.subplots(figsize=(5, 3.2))
names = [q for q in record.quantities]
vals = [record.quantities[q].get("value", np.nan) for q in names]
ax.bar(range(len(names)), [v if isinstance(v, (int, float)) else np.nan for v in vals], color="C0", alpha=0.6, label="published")
comp = [r.computed for r in results if r.measured is not None]
if comp:
    ax.plot(range(len(comp)), comp, "ks", label="ultrafastq (computed)")
ax.set_xticks(range(len(names))); ax.set_xticklabels(names, rotation=30, ha="right", fontsize=7)
ax.set_title("perez2015: published quantities vs library", fontsize=9); ax.legend(frameon=False, fontsize=7)
from ultrafastq.benchmarks import load_digitized_csv
import glob
shipped = sorted(glob.glob(os.path.join(os.path.dirname(load_digitized_csv.__code__.co_filename), "data", "perez2015_*.csv")))
user = os.path.join(os.path.dirname(__file__), "digitized", "perez2015.csv")
for csv in shipped + ([user] if os.path.exists(user) else []):
    label = os.path.splitext(os.path.basename(csv))[0].replace("perez2015_", "")
    d = load_digitized_csv(csv, "perez2015", label=label).digitized[label]
    ax.errorbar(d["x"], d["y"], yerr=d.get("y_err"), fmt="D", ms=4, capsize=3, label=f"data: {label}")
    print("data attached:", label, "points", len(d["x"]))
if shipped or os.path.exists(user):
    ax.legend(frameon=False, fontsize=7)
plt.tight_layout()
