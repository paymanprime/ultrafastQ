"""Store the Fermi-sea current J(F) of a tungsten tip at 1600 nm (W = 4.5 eV; E_F = 9 and 11 eV, the second bracketing
the Fermi energy), at a single frequency and averaged over a 9 % (FWHM) spectrum, for the checks and predictions of the
electron statistics of a tip (strong_field.tip_statistics). About ten minutes. Writes benchmarks/data/tip/tungsten_1600nm.json."""
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from ultrafastq.strong_field import tip_statistics as T  # noqa: E402

ev, om = 1 / 27.211386, 45.5634 / 1600.0
out = {"source": "strong_field.metal_emission (Yalunin, Gulde & Ropers 2011) via tip_statistics; docs/tip_curves.py",
       "omega_au": om, "W_ev": 4.5, "curves": {}}
for EF in (9.0, 11.0):
    for bw in (0.0, 0.09):
        c = T.current_curve(om, 4.5 * ev, EF * ev) if bw == 0 else T.bandwidth_smoothed_curve(om, 4.5 * ev, EF * ev, bw, n_freq=7)
        out["curves"][f"EF{EF:g}_bw{bw:g}"] = {"EF_ev": EF, "rel_fwhm": bw, "F": list(map(float, c["F"])), "J": list(map(float, c["J"]))}
        print(f"EF {EF} eV, bandwidth {bw}: done", flush=True)
p = HERE.parent / "src/ultrafastq/benchmarks/data/tip/tungsten_1600nm.json"
p.write_text(json.dumps(out))
print("written", p)
