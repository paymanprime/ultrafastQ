"""Round-4 task B2a post-processing: 3D argon saturation (closed shell and per orbital), single-atom ends, and the
library's argon rate models on the same pulse.  Writes results_round4/b2a_saturation.json.
    python task_argon/post_b2a.py
Closed-shell survival (the library's convention: ADK summed over m and the two electrons of each orbital):
P_atom = P_(m=0)^2 * P_(m=1)^4; per-orbital survival: P_(m=0).  I_sat: 90 % depletion of each."""
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import adapter_argon as A  # noqa: E402
import uq_bridge as B  # noqa: E402

rows = {}
for d in sorted(A.runs_dir().glob("I_*_m*")):
    if not (d / "meta.json").exists():
        continue
    meta = json.load(open(d / "meta.json"))
    rows.setdefault(meta["I_wcm2"], {})[meta["m"]] = (d, meta)
I = np.array(sorted(k for k, v in rows.items() if 0 in v and 1 in v))
P0 = np.array([rows[i][0][1]["P_ground"] for i in I]); P1 = np.array([rows[i][1][1]["P_ground"] for i in I])
dep_closed = 1.0 - P0**2 * P1**4; dep_orb = 1.0 - P0


def i_at(dep, level=0.9):
    return float(np.exp(np.interp(level, np.maximum.accumulate(dep), np.log(I))))


ends = {}
for route in ("dipole", "acceleration"):
    ends[route] = [B.minus25_end(*A.spectrum(rows[i][0][0], route=route), i) for i in I]
# closed-shell coherent dipole 2 z_0 + 4 z_1 (the m = +-1 orbitals are equal by symmetry)
ends_closed = []
for i in I:
    z0 = np.load(rows[i][0][0] / "acc.npz"); z1 = np.load(rows[i][1][0] / "acc.npz")
    ends_closed.append(B.minus25_end(*B.spectrum_from_dipole(z0["t"], 2 * z0["d"] + 4 * z1["d"], ppc=800), i))
out = {"intensities": I.tolist(), "P_m0": P0.tolist(), "P_m1": P1.tolist(), "depletion_closed_shell": dep_closed.tolist(),
       "depletion_per_orbital_m0": dep_orb.tolist(), "I_sat_closed_shell": i_at(dep_closed), "I_sat_orbital_m0": i_at(dep_orb),
       "single_atom_ends": {"m0_dipole": ends["dipole"], "m0_acceleration": ends["acceleration"], "closed_shell_dipole": ends_closed},
       "E_3p": sorted({rows[i][m][1]["E_3p"] for i in I for m in (0, 1)}), "potential": A.config()["potential"]}
# the library's rate models on the same pulse
try:
    from ultrafastq.semiclassical.sfa import ground_state_survival
    from ultrafastq.utils import intensity_wcm2_to_E0_au
    tau = B.N_CYCLES * 2 * np.pi / B.OMEGA; t = np.linspace(0.0, tau, int(B.N_CYCLES * 600))
    models = {}
    for rm in ("adk", "ppt_p"):
        dep = []
        for i in I:
            E = intensity_wcm2_to_E0_au(i) * np.sin(np.pi * t / tau) ** 2 * np.cos(B.OMEGA * t)
            pop = np.asarray(ground_state_survival(t, E, A.IP_ARGON, rate_model=rm, omega=B.OMEGA)["population"])
            dep.append(1.0 - float(pop[-1]))
        dep = np.array(dep)
        models[rm] = {"depletion": dep.tolist(), "I_sat": i_at(dep),
                      "log_depletion_rms_vs_3d_closed": float(np.sqrt(np.mean((np.log10(np.clip(dep, 1e-12, 1)) - np.log10(np.clip(dep_closed, 1e-12, 1))) ** 2)))}
    out["library_models"] = models
except Exception as e:  # the comparison needs the library; the 3D numbers do not
    out["library_models_error"] = repr(e)
Path(HERE.parent / "results_round4").mkdir(exist_ok=True)
json.dump(out, open(HERE.parent / "results_round4" / "b2a_saturation.json", "w"), indent=1)
print(f"3D argon: I_sat closed shell {out['I_sat_closed_shell']:.3e}, per orbital (m=0) {out['I_sat_orbital_m0']:.3e} W/cm^2; E_3p {out['E_3p']}")
for rm, v in out.get("library_models", {}).items():
    print(f"  library {rm}: I_sat {v['I_sat']:.3e} (ratio {v['I_sat'] / out['I_sat_closed_shell']:.3f}), rms log-depletion difference {v['log_depletion_rms_vs_3d_closed']:.3f}")
