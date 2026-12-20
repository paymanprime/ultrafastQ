"""Node-quadrature spread of the clamp-scan ends (12, 24, 48 nodes) for the SFA with ADK and with exact rates + PPT."""
import sys, json, os, time
sys.path.insert(0, "src")
import numpy as np
from ultrafastq.drivers import BSVDriver
from ultrafastq.experiment import run_experiment
from ultrafastq.media import GasJet
from ultrafastq.semiclassical.sfa import spectrum_cutoff
from ultrafastq.utils import intensity_wcm2_to_E0_au
OUT = "docs/data/node_scan.json"
d = json.load(open(OUT)) if os.path.exists(OUT) else {}
w, Ip = 0.057, 0.5
nc = lambda i: (Ip + 3.17 * intensity_wcm2_to_E0_au(i) ** 2 / (4 * w**2)) / w
t0 = time.time(); budget = float(sys.argv[1])
for model in ("adk", "ppt_exact"):
    med = GasJet(Ip=Ip, depletion=True, rate_model=model)
    for I in (0.5e14, 0.75e14, 1.0e14, 1.5e14, 2.0e14, 2.5e14):
        for n in (12, 48):
            key = f"{model}|{I:.2e}|{n}"
            if key in d: continue
            if time.time() - t0 > budget: print("budget"); json.dump(d, open(OUT, "w"), indent=1); sys.exit(0)
            r = run_experiment(BSVDriver(1), med, intensity_wcm2_to_E0_au(I), w, n_samples=n, mode="intensity", pts_per_cycle=440)
            d[key] = float(spectrum_cutoff(np.asarray(r["harmonics"]), np.asarray(r["spectrum"]), plateau_band=(11.0, nc(I))))
            json.dump(d, open(OUT, "w"), indent=1)
            print(key, round(d[key], 1), f"{time.time()-t0:.0f}s", flush=True)
print("done", len(d))
