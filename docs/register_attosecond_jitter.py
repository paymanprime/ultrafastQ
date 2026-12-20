"""Register the attosecond-metrology predictions: the attosecond timing jitter under single-mode BSV and the RABBITT
sideband visibility with a squeezed-vacuum dressing. Idempotent.

    python docs/register_attosecond_jitter.py
"""
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from ultrafastq.atto_interferometry.attosecond_trains import train_statistics  # noqa: E402
from ultrafastq.benchmarks.predictions import project_registry, register_prediction  # noqa: E402
from ultrafastq.propagation.macroscopic_bsv import _interp_log, single_atom_grid  # noqa: E402
from ultrafastq.scenario import DriverSpec, MediumSpec, Scenario, TargetSpec  # noqa: E402

Ip, w = 0.5792, 0.057
orders = list(range(13, 27, 2))
sc1 = Scenario(DriverSpec("bsv", 1.5e14, omega_au=w, n_cycles=8.0, params={"n_modes": 1}), TargetSpec("atom", "Ar", params={"rate_model": "adk"}),
               MediumSpec("gas_jet", {"pressure_mbar": 10.0, "length_mm": 1.0, "position_zR": 0.0, "waist_um": 30.0}), None,
               {"photons_per_pulse": 1e12, "quantity": "std of the attosecond burst timing (short trajectories, H13-H25)"},
               label="Ar, 800 nm, single-mode BSV, <I> = 1.5e14 W/cm^2: attosecond timing jitter")
if project_registry().find(question="attosecond_timing_jitter", scenario_fingerprint=sc1.fingerprint()):
    print("timing jitter: already registered")
else:
    flat = train_statistics(None, orders, 1.5e14, Ip, w, n_modes=1)
    grid = single_atom_grid(np.geomspace(2e13, 6e15, 36), Ip=Ip, omega=w, n_cycles=8, pts_per_cycle=300, rate_model="adk")
    cols = [int(np.argmin(np.abs(grid["harmonics"] - q))) for q in orders]
    sfa = train_statistics(lambda I: _interp_log(grid, np.array([float(I)]))[0][0, cols], orders, 1.5e14, Ip, w, n_modes=1)
    v, vs = flat["timing_std"] * 24.189, sfa["timing_std"] * 24.189
    budget = {"contributions": [{"name": "harmonic amplitudes (flat plateau against the single-atom SFA spectrum)", "kind": "model",
                                 "low": max(v - vs, 0.0), "high": max(vs - v, 0.0), "correlated_with": [], "note": f"{vs:.0f} as with SFA amplitudes"}]}
    e = register_prediction("attosecond_timing_jitter", sc1, value=v, units="as", budget=budget, quantity="std of the burst timing",
                            target_experiment="shot-resolved attosecond streaking or RABBITT of argon harmonics H13-H25 driven by single-mode BSV",
                            notes=(f"classical short-trajectory emission times per shot; burst-energy weighted; four modes give "
                                   f"{train_statistics(None, orders, 1.5e14, Ip, w, n_modes=4)['timing_std'] * 24.189:.0f} as; "
                                   f"{100 * flat['probability_empty']:.0f} % of the shots do not reach H13"))
    print(f"timing jitter: registered {e['id']} = {v:.0f} as (SFA amplitudes {vs:.0f})")
# the scenario's driver stands for the harmonics' generating field; the dressing state is stated in the conditions
sc2 = Scenario(DriverSpec("bsv", 1e12, omega_au=w, n_cycles=8.0, params={"n_modes": 1}),
               TargetSpec("atom", "Ar", params={"rate_model": "adk"}), None, None,
               {"photons_per_pulse": 1.0, "quantity": "RABBITT sideband visibility", "dressing": "squeezed vacuum, mean photon number 1",
                "pathways": "equal absorption and emission amplitudes"},
               label="RABBITT sideband with a squeezed-vacuum dressing of one mean photon")
if project_registry().find(question="rabbitt_quantum_dressing_visibility", scenario_fingerprint=sc2.fingerprint()):
    print("dressing visibility: already registered")
else:
    n = 1.0
    v = 2 * np.sqrt(n * (n + 1)) / (2 * n + 1)
    unequal = v * 2 * 0.8 / (1 + 0.8**2)
    budget = {"contributions": [{"name": "unequal absorption and emission pathways (|M_e/M_a| = 0.8)", "kind": "model",
                                 "low": v - unequal, "high": 0.0, "correlated_with": [], "note": "visibility x 2|M_a M_e|/(|M_a|^2 + |M_e|^2)"}]}
    e = register_prediction("rabbitt_quantum_dressing_visibility", sc2, value=float(v), units="", budget=budget,
                            quantity="sideband visibility",
                            target_experiment=("RABBITT with the IR dressing replaced by a squeezed vacuum of one mean photon (phase-locked to "
                                               "the harmonics), against a thermal dressing of the same intensity"),
                            notes="V = 2 sqrt(n(n+1))/(2n+1) = 2 sqrt 2/3; thermal dressing gives 0; the phase follows the squeezing angle")
    print(f"dressing visibility: registered {e['id']} = {v:.4f}")

# The first correction. The timing jitter above was computed with a 48-shot quadrature, which is not converged (110.6 at 48 shots; 120.2, 119.1, 119.9, 119.4 at 192-1536): the converged value lies above
# the registered range (-40.5/+0 as). The registry is never edited: the correction is a new entry superseding it.
old = project_registry().find(question="attosecond_timing_jitter", scenario_fingerprint=sc1.fingerprint())
if old and not any(e["registration"].get("supersedes") for e in old):
    first = [e for e in old if not e["registration"].get("supersedes")][0]
    flat = train_statistics(None, orders, 1.5e14, Ip, w, n_modes=1, n_shots=768)
    hi = train_statistics(None, orders, 1.5e14, Ip, w, n_modes=1, n_shots=1536)
    grid = single_atom_grid(np.geomspace(2e13, 6e15, 36), Ip=Ip, omega=w, n_cycles=8, pts_per_cycle=300, rate_model="adk")
    cols = [int(np.argmin(np.abs(grid["harmonics"] - q))) for q in orders]
    sfa = train_statistics(lambda I: _interp_log(grid, np.array([float(I)]))[0][0, cols], orders, 1.5e14, Ip, w, n_modes=1, n_shots=768)
    v, vh, vs = (x["timing_std"] * 24.189 for x in (flat, hi, sfa))
    budget = {"contributions": [
        {"name": "harmonic amplitudes (flat plateau against the single-atom SFA spectrum)", "kind": "model",
         "low": max(v - vs, 0.0), "high": max(vs - v, 0.0), "correlated_with": [], "note": f"{vs:.0f} as with SFA amplitudes (768 shots)"},
        {"name": "shot quadrature (768 against 1536 shots)", "kind": "numerical", "low": max(v - vh, 0.0) + 1.0, "high": max(vh - v, 0.0) + 1.0,
         "correlated_with": [], "note": f"{vh:.1f} as at 1536 shots"}]}
    e = register_prediction("attosecond_timing_jitter", sc1, value=v, units="as", budget=budget, quantity="std of the burst timing",
                            target_experiment=first["registration"]["target_experiment"],
                            notes="converged shot quadrature (768 shots); classical short-trajectory emission times per shot; burst-energy weighted",
                            supersedes={"id": first["id"], "reason": "computed with a 48-shot quadrature that is not converged (110.6 as against "
                                        "119-120 as at 192-1536 shots), outside the registered range; the old default of "
                                        "atto_interferometry.attosecond_trains.train_statistics"})
    print(f"timing jitter: registered {e['id']} = {v:.1f} as (SFA amplitudes {vs:.0f}), superseding {first['id'][:8]}")

# The second correction. A fixed window of [-0.1, 1.1] pi/omega cut every burst of shot_train: the short-trajectory
# bursts of argon H13-H25 at 1.5e14 W/cm^2 are emitted 1193-1628 as after the crest, so the window ended inside the
# burst, and the timing (633 as), the width (1467 as, the window itself) and the jitter of the entry above were set by
# the window. shot_train's window is one period of the train centred on the burst's intensity-weighted mean emission time.
old = project_registry().find(question="attosecond_timing_jitter", scenario_fingerprint=sc1.fingerprint())
superseded = {e["registration"]["supersedes"]["id"] for e in old if e["registration"].get("supersedes")}
live = [e for e in old if e["id"] not in superseded]
if len(old) == 2 and len(live) == 1 and live[0]["registration"].get("supersedes") and "window" not in live[0]["registration"]["supersedes"]["reason"]:
    prev = live[0]
    flat = train_statistics(None, orders, 1.5e14, Ip, w, n_modes=1, n_shots=768)
    hi = train_statistics(None, orders, 1.5e14, Ip, w, n_modes=1, n_shots=1536)
    four = train_statistics(None, orders, 1.5e14, Ip, w, n_modes=4, n_shots=768)
    grid = single_atom_grid(np.geomspace(2e13, 6e15, 36), Ip=Ip, omega=w, n_cycles=8, pts_per_cycle=300, rate_model="adk")
    cols = [int(np.argmin(np.abs(grid["harmonics"] - q))) for q in orders]
    sfa = train_statistics(lambda I: _interp_log(grid, np.array([float(I)]))[0][0, cols], orders, 1.5e14, Ip, w, n_modes=1, n_shots=768)
    v, vh, vs, v4 = (x["timing_std"] * 24.189 for x in (flat, hi, sfa, four))
    budget = {"contributions": [
        {"name": "harmonic amplitudes (flat plateau against the single-atom SFA spectrum)", "kind": "model",
         "low": max(v - vs, 0.0), "high": max(vs - v, 0.0), "correlated_with": [], "note": f"{vs:.1f} as with SFA amplitudes (768 shots)"},
        {"name": "shot quadrature (768 against 1536 shots)", "kind": "numerical", "low": max(v - vh, 0.0) + 1.0, "high": max(vh - v, 0.0) + 1.0,
         "correlated_with": [], "note": f"{vh:.2f} as at 1536 shots"}]}
    cert = {"parameter": "n_shots", "schedule": [768, 1536], "observable": [v, vh], "tolerance": 2.0, "converged": bool(abs(v - vh) <= 2.0),
            "method": "driver_ensemble", "note": "the shot quadrature of the flat-plateau train statistics"}
    e = register_prediction("attosecond_timing_jitter", sc1, value=v, units="as", budget=budget, quantity="std of the burst timing",
                            certificates=[cert], target_experiment=prev["registration"]["target_experiment"],
                            notes=(f"converged shot quadrature (768 shots); classical short-trajectory emission times per shot; "
                                   f"burst-energy weighted; the burst window is one period of the train centred on the burst; four "
                                   f"modes give {v4:.0f} as; {100 * flat['probability_empty']:.0f} % of the shots do not reach H13"),
                            supersedes={"id": prev["id"], "reason": ("the burst window of atto_interferometry.attosecond_trains.shot_train, "
                                                                     "fixed at [-0.1, 1.1] pi/omega until release 2.29.0, cut the bursts in "
                                                                     "two: they are emitted 1193-1628 as after the crest, so the timing, the "
                                                                     "width and the jitter were set by the window's end")})
    print(f"timing jitter: registered {e['id']} = {v:.1f} as (SFA amplitudes {vs:.1f}; 1536 shots {vh:.2f}), superseding {prev['id'][:8]}")

# The third correction. train_statistics weighted each shot by the peak of its burst, max |E(t)|^2 on the window, which
# the phases of the harmonics set, and the notes of the entry above call that weight "burst-energy". A detector
# integrates the energy of a shot's train: per burst the period times the sum of the harmonic intensities below the
# shot's cutoff, for the flat plateau the number of those harmonics; train_statistics weights the shots by it. The notes
# of the entry above also say that the empty shots "do not reach H13": they are the shots with fewer than two harmonics
# below their cutoff, which do not reach H15.
old = project_registry().find(question="attosecond_timing_jitter", scenario_fingerprint=sc1.fingerprint())
superseded = {e["registration"]["supersedes"]["id"] for e in old if e["registration"].get("supersedes")}
live = [e for e in old if e["id"] not in superseded]
if len(old) == 3 and len(live) == 1 and "window" in live[0]["registration"]["supersedes"]["reason"]:
    from scipy.special import erf

    from ultrafastq.atto_interferometry.attosecond_trains import short_branch
    prev = live[0]
    AS = 24.188843265857
    flat = train_statistics(None, orders, 1.5e14, Ip, w, n_modes=1, n_shots=768)
    hi = train_statistics(None, orders, 1.5e14, Ip, w, n_modes=1, n_shots=1536)
    four = train_statistics(None, orders, 1.5e14, Ip, w, n_modes=4, n_shots=768)
    grid = single_atom_grid(np.geomspace(2e13, 6e15, 36), Ip=Ip, omega=w, n_cycles=8, pts_per_cycle=300, rate_model="adk")
    cols = [int(np.argmin(np.abs(grid["harmonics"] - q))) for q in orders]
    sfa = train_statistics(lambda I: _interp_log(grid, np.array([float(I)]))[0][0, cols], orders, 1.5e14, Ip, w, n_modes=1, n_shots=768)
    v, vh, vs, v4 = (x["timing_std"] * AS for x in (flat, hi, sfa, four))
    # the shots of the chi^2_1 law below the intensity at which the cutoff Ip + 2 g_max Up reaches H13
    i13 = (13 * w - Ip) / (2 * float(short_branch()[0].max())) * 4 * w**2 * 3.50944758e16
    below_h13 = float(erf(np.sqrt(i13 / (2 * 1.5e14))))
    budget = {"contributions": [
        {"name": "harmonic amplitudes (flat plateau against the single-atom SFA spectrum)", "kind": "model",
         "low": max(v - vs, 0.0), "high": max(vs - v, 0.0), "correlated_with": [], "note": f"{vs:.1f} as with SFA amplitudes (768 shots)"},
        {"name": "shot quadrature (768 against 1536 shots)", "kind": "numerical", "low": max(v - vh, 0.0) + 1.0, "high": max(vh - v, 0.0) + 1.0,
         "correlated_with": [], "note": f"{vh:.2f} as at 1536 shots"}]}
    cert = {"parameter": "n_shots", "schedule": [768, 1536], "observable": [v, vh], "tolerance": 2.0, "converged": bool(abs(v - vh) <= 2.0),
            "method": "driver_ensemble", "note": "the shot quadrature of the flat-plateau train statistics"}
    e = register_prediction("attosecond_timing_jitter", sc1, value=v, units="as", budget=budget, quantity="std of the burst timing",
                            certificates=[cert], target_experiment=prev["registration"]["target_experiment"],
                            notes=(f"converged shot quadrature (768 shots); classical short-trajectory emission times per shot; each "
                                   f"shot weighted by the energy of its train (flat plateau: the number of harmonics below its "
                                   f"cutoff); the burst window is one period of the train centred on the burst; four modes give "
                                   f"{v4:.0f} as; {100 * flat['probability_empty']:.0f} % of the shots leave fewer than two harmonics "
                                   f"below their cutoff and make no burst ({100 * below_h13:.0f} % do not reach H13)"),
                            supersedes={"id": prev["id"], "reason": ("atto_interferometry.attosecond_trains.train_statistics weighted "
                                                                     "each shot by the peak of its burst, max |E(t)|^2 on the window, "
                                                                     "where the entry's notes say burst energy; a detector integrates "
                                                                     "the energy of the shot's train, which for the flat plateau is "
                                                                     "the number of harmonics below the shot's cutoff, and with that "
                                                                     "weight the jitter lies above the registered numerical range")})
    print(f"timing jitter: registered {e['id']} = {v:.1f} as (SFA amplitudes {vs:.1f}; 1536 shots {vh:.2f}), superseding {prev['id'][:8]}")

# The correction of the dressing visibility's model range. The entry above takes the range of unequal pathways from the
# factor 2|M_a M_e|/(|M_a|^2 + |M_e|^2) of a strong coherent dressing. At one photon the emission pathway carries the
# vacuum term: V = 2|M_a M_e <a^2>|/(|M_a|^2 n + |M_e|^2 (n + 1)) is largest, 1 for squeezed vacuum, at
# |M_e/M_a|^2 = n/(n + 1), so a weaker emission pathway raises the visibility and a stronger one lowers it.
old = project_registry().find(question="rabbitt_quantum_dressing_visibility", scenario_fingerprint=sc2.fingerprint())
if len(old) == 1:
    from ultrafastq.atto_interferometry.quantum_dressing import dressing_moments, quantum_dressing_rabbitt
    prev = old[0]
    mom = dressing_moments("squeezed_vacuum", r=float(np.arcsinh(1.0)))
    vis = {x: float(quantum_dressing_rabbitt(mom, np.zeros(1), w, M_a=1.0, M_e=x)["visibility"]) for x in (0.8, 1.0, 1.25)}
    budget = {"contributions": [{"name": "unequal absorption and emission pathways (|M_e/M_a| from 0.8 to 1.25)", "kind": "model",
                                 "low": vis[1.0] - vis[1.25], "high": vis[0.8] - vis[1.0], "correlated_with": [],
                                 "note": (f"V = 2|M_a M_e <a^2>|/(|M_a|^2 n + |M_e|^2 (n + 1)) at n = 1: {vis[0.8]:.4f} at 0.8 and "
                                          f"{vis[1.25]:.4f} at 1.25; 1 at |M_e/M_a|^2 = 1/2")}]}
    e = register_prediction("rabbitt_quantum_dressing_visibility", sc2, value=vis[1.0], units="", budget=budget,
                            quantity="sideband visibility", target_experiment=prev["registration"]["target_experiment"],
                            notes=prev["registration"]["notes"],
                            supersedes={"id": prev["id"], "reason": ("the model range of unequal pathways applied the strong-field factor "
                                                                     "2|M_a M_e|/(|M_a|^2 + |M_e|^2) at one photon: at |M_e/M_a| = 0.8 "
                                                                     f"the visibility is {vis[0.8]:.3f}, above the registered range "
                                                                     "(-0.023/+0), because the emission pathway carries the vacuum term")})
    print(f"dressing visibility: registered {e['id']} = {vis[1.0]:.4f} (-{vis[1.0] - vis[1.25]:.4f}/+{vis[0.8] - vis[1.0]:.4f}), "
          f"superseding {prev['id'][:8]}")
