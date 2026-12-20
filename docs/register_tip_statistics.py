"""Register the predictions: the electron-number g2 of a tungsten tip under single-mode BSV at 1600 nm, at two local
fields, from the first-principles tip (strong_field.tip_statistics on the stored curves of docs/tip_curves.py). g2 =
<lambda^2>/<lambda>^2 does not depend on the mean electron number and is unchanged by any binomial detection efficiency
(the stated detector: binomial efficiency, no multi-hit loss, no dark counts). Idempotent."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from ultrafastq.benchmarks.predictions import project_registry, register_prediction  # noqa: E402
from ultrafastq.scenario import DriverSpec, Scenario, TargetSpec  # noqa: E402
from ultrafastq.strong_field import tip_statistics as T  # noqa: E402

dat = json.loads((HERE.parent / "src/ultrafastq/benchmarks/data/tip/tungsten_1600nm.json").read_text())


def curve(key):
    c = dat["curves"][key]
    return {"F": np.array(c["F"]), "J": np.array(c["J"]), "omega": dat["omega_au"], "W": 4.5 / 27.211386, "EF": c["EF_ev"] / 27.211386}


main, ef11, mono = curve("EF9_bw0.09"), curve("EF11_bw0.09"), curve("EF9_bw0")
for F_loc in (4.0, 8.0):
    sc = Scenario(DriverSpec("bsv", 1e11, omega_au=dat["omega_au"], n_cycles=4.7, params={"n_modes": 1}),
                  TargetSpec("tip", "tungsten", "metal_emission", {"work_function_ev": 4.5, "fermi_energy_ev": 9.0, "local_field_vnm": F_loc,
                                                                   "rel_bandwidth_fwhm": 0.09}),
                  None, None, {"photons_per_pulse": 1e11, "quantity": "electron-number g2 of the tip",
                               "detector": "binomial efficiency (any), no multi-hit loss, no dark counts"},
                  label=f"tungsten tip, 1600 nm, single-mode BSV, local field {F_loc:g} V/nm at the mean intensity: electron g2")
    if project_registry().find(question="tip_electron_g2", scenario_fingerprint=sc.fingerprint()):
        print(f"{F_loc:g} V/nm: already registered")
        continue
    F = F_loc * T._VNM
    v = T.electron_statistics(main, F, 1.0, 1.0)["g2"]
    v_hi = T.electron_statistics(main, F, 1.0, 1.0, n_u=8000)["g2"]
    v_ef = T.electron_statistics(ef11, F, 1.0, 1.0)["g2"]
    v_bw = T.electron_statistics(mono, F, 1.0, 1.0)["g2"]
    k = T.effective_order(main, F)
    budget = {"contributions": [
        {"name": "Fermi energy (9 against 11 eV)", "kind": "model", "low": max(v - v_ef, 0.0), "high": max(v_ef - v, 0.0), "correlated_with": [],
         "note": f"g2 = {v_ef:.2f} at E_F = 11 eV"},
        {"name": "bandwidth (9 % against a single frequency)", "kind": "model", "low": max(v - v_bw, 0.0), "high": max(v_bw - v, 0.0),
         "correlated_with": [], "note": f"g2 = {v_bw:.2f} at a single frequency"},
        {"name": "shot quadrature (4000 against 8000 nodes)", "kind": "numerical", "low": abs(v - v_hi), "high": abs(v - v_hi),
         "correlated_with": [], "note": f"{v_hi:.4f} at 8000 nodes"}]}
    e = register_prediction("tip_electron_g2", sc, value=float(v), units="", budget=budget, quantity="electron-number g2",
                            target_experiment=("electron-number-resolved emission from a tungsten needle tip driven by single-mode BSV at "
                                               "1600 nm (the platform of Heimerl et al., Nat. Phys. 21, 1899 (2025)), with the local field "
                                               "at the mean intensity known from the coherent-drive yield or the cutoff of the spectrum"),
                            notes=(f"first-principles yield (Yalunin-Gulde-Ropers with surface reflection), envelope-integrated, 9 % "
                                   f"bandwidth; effective order {k:.2f} at the mean field; a pure N = 4 power law would give 183.9. "
                                   f"Stated detector: g2 is unchanged by any binomial efficiency"))
    print(f"{F_loc:g} V/nm: registered {e['id']}: g2 = {v:.3f} (E_F 11 eV: {v_ef:.3f}; single frequency: {v_bw:.3f}; k_eff {k:.2f})")
