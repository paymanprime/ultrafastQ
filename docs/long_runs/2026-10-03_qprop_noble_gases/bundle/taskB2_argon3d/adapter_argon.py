"""Round-4 task B2: one 3D argon run (single active electron, 3p orbital with magnetic quantum number m) with Qprop.

Copy this folder to ~/cluster_bundle_v2_38/task_argon/ and uq_argon/ to ~/cluster_bundle_v2_38/tdse/qprop/uq_argon/.
The drivers are the hydrogen drivers of rounds 1-3 (tdse/qprop/uq) with the argon potential (potentials_argon.hh:
ARGON_POT 2 = Tong & Lin, 1 = Muller) and the orbital's m read from initial.param.  Imaginary-time propagation
finds 2p and then 3p (initial-nr 1: the second p state, orthogonalized to the first); real-time propagation over
[0, tau] in the velocity gauge with the library's pulse, as for hydrogen.  Outputs follow the round-1 contract
(acc.npz with t, a, d; meta.json with P_ground = |<3p_m|psi(tau)>|^2, P_r20, norm_final).

Grid: the hydrogen bands of tdse/adapter.py (l_max, r_abs, absorber, dt by intensity), with the radial step and the
largest time step fixed by the acceptance (argon_config.json: the argon core needs dr of about 0.025)."""
from __future__ import annotations

import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent                                       # ~/cluster_bundle_v2_38
sys.path.insert(0, str(ROOT / "common")); sys.path.insert(0, str(ROOT / "tdse"))
import uq_bridge as B  # noqa: E402
from adapter import qprop_grid, QPROP_FIELD_SIGN  # noqa: E402  (the round-1..3 grid rules, incl. the > 1.2e15 band)

QDIR = ROOT / "tdse" / "qprop" / "uq_argon"
IP_ARGON = 0.5792                                        # 15.76 eV
CONFIG = HERE / "argon_config.json"


def config() -> dict:
    return json.load(open(CONFIG)) if CONFIG.exists() else {"potential": "tonglin", "dr": 0.025, "dt_max": 0.02}


def runs_dir() -> Path:
    return Path(os.environ.get("UQ_RUNS_ARGON", ROOT / "runs_argon"))


def run_id(I_wcm2: float, m: int) -> str:
    return f"I_{float(I_wcm2):.6e}_m{int(m)}"


def _initial_param(dr: float, m: int, steps: int) -> str:
    return ("   init-type long 1\n   nuclear-charge double 18.0\n   pot-cutoff double 1000000.0\n"
            f"   delta-r double {float(dr):.17g}\n   radial-grid-size double 60.0\n   ell-grid-size long 2\n"
            "   qprop-dim long 34\n   initial-nr long 1\n   initial-ell long 1\n"
            f"   initial-m long {int(m)}\n   im-time-steps long {int(steps)}\n")


def imag_energy(dr: float, m: int, potential: str, work: Path, steps: int = 20000) -> float:
    """3p energy of Qprop's discretisation (second p state after 2p)."""
    (work / "dat").mkdir(parents=True, exist_ok=True)
    (work / "initial.param").write_text(_initial_param(dr, m, steps))
    env = dict(os.environ, OMP_NUM_THREADS="1")
    with open(work / "imag_prop.out", "w") as fh:
        subprocess.run([str(QDIR / f"imag_prop_{potential}")], cwd=work, stdout=fh, stderr=subprocess.STDOUT, check=True, env=env)
    obs = np.loadtxt(work / "dat" / f"imag_prop_{int(m)}_observ.dat")
    return float(obs[-1, 1])


def run_argon(I_wcm2: float, m: int, outdir: Path | None = None, cfg: dict | None = None) -> dict:
    cfg = dict(config(), **(cfg or {}))
    outdir = Path(outdir) if outdir is not None else runs_dir() / run_id(I_wcm2, m)
    if (outdir / "meta.json").exists() and not cfg.get("force"):
        return json.load(open(outdir / "meta.json"))
    from ultrafastq.utils import intensity_wcm2_to_E0_au
    t0 = time.time()
    E0 = intensity_wcm2_to_E0_au(I_wcm2)
    g = qprop_grid(I_wcm2)
    g["dr"] = float(cfg["dr"]); g["dt"] = min(float(g["dt"]), float(cfg["dt_max"]))
    g.update({k: cfg[k] for k in ("l_max", "r_abs", "width", "imag_ampl") if k in cfg})
    spc = int(cfg.get("samples_per_cycle", 800))
    pot = cfg["potential"]
    work = outdir / "qprop"
    (work / "dat").mkdir(parents=True, exist_ok=True)
    (work / "initial.param").write_text(_initial_param(g["dr"], m, int(cfg.get("im_time_steps", 20000))))
    (work / "uq.param").write_text(
        f"   E0 double {float(E0):.17g}\n   omega double {float(B.OMEGA):.17g}\n   n-cycles double {float(B.N_CYCLES):.17g}\n"
        f"   ell-grid-size long {int(g['l_max']) + 1}\n   r-abs double {float(g['r_abs']):.17g}\n"
        f"   imag-width double {float(g['width']):.17g}\n   imag-ampl double {float(g['imag_ampl']):.17g}\n"
        f"   delta-t double {float(g['dt']):.17g}\n   samples-per-cycle long {spc}\n"
        f"   init-wf-filename string ./dat/imag_prop_{int(m)}_wf_fin.dat\n")
    env = dict(os.environ, OMP_NUM_THREADS="1")
    with open(work / "imag_prop.out", "w") as fh:
        subprocess.run([str(QDIR / f"imag_prop_{pot}")], cwd=work, stdout=fh, stderr=subprocess.STDOUT, check=True, env=env)
    e3p = float(np.loadtxt(work / "dat" / f"imag_prop_{int(m)}_observ.dat")[-1, 1])
    if abs(e3p + IP_ARGON) > float(cfg.get("energy_tol", 0.004)):
        raise RuntimeError(f"3p energy {e3p:.5f} is not argon's -{IP_ARGON} within tolerance: check argon_config.json")
    with open(work / "real_prop.out", "w") as fh:
        subprocess.run([str(QDIR / f"real_prop_argon_{pot}")], cwd=work, stdout=fh, stderr=subprocess.STDOUT, check=True, env=env)
    logged_E0 = float(re.search(r"E0 (\S+)", (work / "dat" / "uq.log").read_text()).group(1))
    if abs(logged_E0 - E0) > 1e-10 * max(E0, 1e-30):
        raise RuntimeError(f"Qprop read E0 = {logged_E0}, expected {E0}")
    obs = np.loadtxt(work / "dat" / "uq_obser.dat")
    t, z, a_qprop, a_atom, E_lib = obs[:, 0], obs[:, 1], obs[:, 2], obs[:, 3], obs[:, 4]
    norm_f, p_ground, p_r20 = (float(x) for x in np.loadtxt(work / "dat" / "uq_final.dat"))
    a = a_atom - QPROP_FIELD_SIGN * E_lib
    for f in ("uq_psi_l.bin", f"imag_prop_{int(m)}_wf_ini.dat"):
        if not cfg.get("keep_wf") and (work / "dat" / f).exists():
            (work / "dat" / f).unlink()
    meta = {"I_wcm2": float(I_wcm2), "m": int(m), "E0": float(E0), "omega": B.OMEGA, "n_cycles": B.N_CYCLES,
            "backend": "qprop-argon", "potential": pot, "E_3p": e3p, "gauge": "velocity",
            "grid": {"l_max": int(g["l_max"]), "dr": float(g["dr"]), "r_abs": float(g["r_abs"]), "absorber_width": float(g["width"]),
                     "dt": float(g["dt"]), "samples_per_cycle": spc, "qprop_log": (work / "dat" / "uq.log").read_text()},
            "P_ground": p_ground, "P_r20": p_r20, "norm_final": norm_f, "n_samples": int(t.size),
            "wall_s": round(time.time() - t0, 2), "ultrafastq": B.UQ_VERSION}
    np.savez(outdir / "acc.npz", t=t, a=a, d=z, a_atom=a_atom, a_qprop=a_qprop, E=E_lib, P_ground_t=obs[:, 5], norm_t=obs[:, 6])
    json.dump(meta, open(outdir / "meta.json", "w"), indent=1)
    return meta


def spectrum(run_path: Path, route: str = "dipole", ppc: int = 800):
    """Spectrum of a finished argon run.  The dipole route (Omega^2 FT[<z>]) does not depend on how Qprop's accel_z
    treats a non-Coulomb potential; the acceptance compares it with the Ehrenfest route."""
    z = np.load(Path(run_path) / "acc.npz")
    if route == "dipole":
        return B.spectrum_from_dipole(z["t"], z["d"], ppc=ppc)
    return B.spectrum_from_acceleration(z["t"], z["a"], ppc=ppc)
