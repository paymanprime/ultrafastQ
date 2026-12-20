"""One single-intensity TDSE run for tasks 3 and 4, behind a common interface.

``run_single(backend, I_wcm2, outdir, cfg)`` must write into ``outdir``:

* ``acc.npz`` with arrays ``t`` (a.u., covering [0, tau]), ``a`` (dipole acceleration along z, a.u.; Ehrenfest form
  a(t) = -<dV/dz> - E(t)) and, if available, ``d`` (dipole <z>); at least ``cfg["samples_per_cycle"]`` samples per
  optical cycle;
* ``meta.json`` with at least ``I_wcm2``, ``E0``, ``omega``, ``n_cycles``, ``backend``, ``grid`` (dict of the numerical
  parameters), ``P_ground`` (= |<1s|psi(tau)>|^2), ``P_bound`` (population of field-free bound states with n <= 8,
  or ``null`` if unavailable), ``P_r20`` (norm inside r < 20 a.u. at tau), ``norm_final``, ``wall_s``.

Backends
--------
``tdse1d``  the library's one-dimensional soft-core atom (``media.tdse1d.TDSEAtom1D``). It runs in seconds and exists
            to validate the whole pipeline against numbers already known in the library (task 4 with this backend must
            reproduce the 1D clamp, H54.6 at 2e14 W/cm^2 with 16 nodes; see TDSE3D_SPEC.md, "pipeline test").
``qprop``   three-dimensional hydrogen with Qprop (to be implemented on the cluster; see TDSE3D_SPEC.md).
``trecx``   three-dimensional hydrogen with tRecX (alternative; same contract).
"""
from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "common"))
import uq_bridge as B  # noqa: E402


def _write(outdir: Path, t, a, d, meta: dict):
    outdir.mkdir(parents=True, exist_ok=True)
    arrays = {"t": np.asarray(t, float), "a": np.asarray(a, float)}
    if d is not None:
        arrays["d"] = np.asarray(d, float)
    np.savez(outdir / "acc.npz", **arrays)
    json.dump(meta, open(outdir / "meta.json", "w"), indent=1)


def run_tdse1d(I_wcm2: float, outdir: Path, cfg: dict) -> dict:
    """Reference backend: the library's 1D soft-core atom with the same pulse, 300 a.u. box above 1.5e14 W/cm^2."""
    from ultrafastq.media.tdse1d import TDSEAtom1D
    from ultrafastq.utils import intensity_wcm2_to_E0_au
    t0 = time.time()
    E0 = intensity_wcm2_to_E0_au(I_wcm2)
    big = I_wcm2 >= 1.5e14
    atom = TDSEAtom1D(x_max=300.0, n_x=3072) if big else TDSEAtom1D()
    r = atom.response(E0, B.OMEGA, n_cycles=B.N_CYCLES, pts_per_cycle=int(cfg.get("samples_per_cycle", B.PPC)))
    psi = np.asarray(r["psi"])
    p_ground = float(np.abs(np.sum(np.conj(atom.psi0) * psi) * atom.dx) ** 2)
    inside = np.abs(atom.x) < 20.0
    meta = {"I_wcm2": float(I_wcm2), "E0": float(E0), "omega": B.OMEGA, "n_cycles": B.N_CYCLES, "backend": "tdse1d",
            "grid": {"x_max": float(atom.x.max()), "n_x": int(atom.x.size), "dt": float(getattr(atom, "dt", 0.05))},
            "P_ground": p_ground, "P_bound": None, "P_r20": float(np.sum(np.abs(psi[inside]) ** 2) * atom.dx),
            "norm_final": float(np.sum(np.abs(psi) ** 2) * atom.dx), "ionization_fraction_library": float(r["ionization_fraction"]),
            "wall_s": round(time.time() - t0, 2), "ultrafastq": B.UQ_VERSION}
    _write(outdir, r["t"], r["acceleration"], r["dipole"], meta)
    return meta


QPROP_DIR = Path(__file__).resolve().parent / "qprop" / "uq"          # imag_prop, real_prop_uq (Qprop 3.2 driver)
QPROP_VERSION = "Qprop 3.2 (qprop_v3.2.tar.gz, sha256 441b3f0b8cf0c416...) + tdse/qprop/uq driver"
# Sign of the physical field in Qprop's velocity gauge relative to the library's E(t) when A(t) is passed as is
# (fixed once by tdse/qprop/check_sign.py; the spectra and populations do not depend on it, only the fundamental does).
QPROP_FIELD_SIGN = 1.0


def qprop_grid(I_wcm2: float) -> dict:
    """Starting grid of TDSE3D_SPEC.md section 3 for this intensity (r_abs = max(100, 3 alpha) and dr = 0.1 in every range)."""
    from ultrafastq.utils import intensity_wcm2_to_E0_au
    alpha = intensity_wcm2_to_E0_au(I_wcm2) / B.OMEGA**2
    # dr = 0.1 in every range: Qprop's imaginary-time 1s energy is -0.500151 at dr 0.2 and -0.500048 at 0.15, outside
    # the spec's 1e-4, and -0.5000094 at 0.1 (deviation from the spec's starting table, recorded in the report)
    if I_wcm2 <= 2.0e14 * (1 + 1e-9):
        g = dict(l_max=60, dr=0.1, width=100.0, dt=0.05)
    elif I_wcm2 <= 6.0e14 * (1 + 1e-9):
        g = dict(l_max=100, dr=0.1, width=150.0, dt=0.03)
    else:
        # dt 0.01 (spec start 0.02): at 7e14 halving 0.02 moved P_ground by 1.9 % (convergence_task3.csv)
        g = dict(l_max=150, dr=0.1, width=200.0, dt=0.01)
    g["r_abs"] = max(100.0, 3.0 * alpha)
    g["imag_ampl"] = 100.0
    return g


def _qprop_bound_population(psi_l, dr, n_max=8, Z=1.0):
    """Population of the field-free bound states n <= n_max (l <= 7, m = 0) of Qprop's own radial discretisation
    (Numerov: -1/2 M^-1 Delta_2 + V_l with Qprop's l = 0 corner correction), projected with Qprop's inner product."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import eigsh
    n = psi_l.shape[1]
    r = dr * np.arange(1, n + 1)
    total, per_l = 0.0, []
    for l in range(min(psi_l.shape[0], n_max)):
        k = n_max - l                                      # states n = l+1 .. n_max
        d2 = np.full(n, -2.0 / dr**2)
        m_diag = np.full(n, 10.0 / 12.0)
        if l == 0:
            d2[0] = -2.0 / dr**2 * (1.0 - Z * dr / (12.0 - 10.0 * Z * dr))
            m_diag[0] = 1.0 + dr**2 / 12.0 * d2[0]
        off = np.full(n - 1, 1.0 / dr**2)
        Delta = sp.diags([off, d2, off], [-1, 0, 1], format="csc")
        M = sp.diags([np.full(n - 1, 1 / 12.0), m_diag, np.full(n - 1, 1 / 12.0)], [-1, 0, 1], format="csc")
        V = sp.diags(-Z / r + l * (l + 1) / (2 * r**2), 0, format="csc")
        H = -0.5 * Delta + M @ V
        vals, vecs = eigsh(H, k=k, M=M, sigma=-0.6, which="LM")
        order = np.argsort(vals)
        vals, vecs = vals[order], vecs[:, order]
        pl = 0.0
        for j in range(k):
            phi = vecs[:, j] / np.sqrt(np.sum(np.abs(vecs[:, j]) ** 2) * dr)
            pl += float(np.abs(np.sum(phi * psi_l[l]) * dr) ** 2)
        per_l.append(pl)
        total += pl
    return total, per_l


def run_qprop(I_wcm2: float, outdir: Path, cfg: dict) -> dict:
    """Three-dimensional hydrogen with Qprop 3.2 (velocity gauge, linear polarization along z, m = 0), TDSE3D_SPEC.md.

    Imaginary-time propagation gives 1s on the run's radial step; real-time propagation over [0, tau] uses the closed
    form A(t) of uq_bridge.vector_potential (tdse/qprop/uq/potentials_uq.hh), pure Coulomb -1/r and Qprop's r^16
    absorber from r_abs to r_abs + width.  Recorded at >= cfg["samples_per_cycle"] points per cycle: <z>(t) and the
    Ehrenfest acceleration -<cos theta / r^2> - E(t) (Qprop's accel_z, atomic part kept separately).  At tau:
    |<1s|psi>|^2 (Qprop's projection on the imaginary-time 1s), the norm inside r < 20, the norm, and the population of
    the bound states n <= 8, l <= 7 of the same discretisation.  cfg may override l_max, dr, r_abs, width, dt, imag_ampl.
    Inputs and raw Qprop outputs stay in outdir/qprop/."""
    import re
    import subprocess
    from ultrafastq.utils import intensity_wcm2_to_E0_au
    t0 = time.time()
    E0 = intensity_wcm2_to_E0_au(I_wcm2)
    g = qprop_grid(I_wcm2)
    g.update({k: cfg[k] for k in ("l_max", "dr", "r_abs", "width", "dt", "imag_ampl") if k in cfg})
    spc = int(cfg.get("samples_per_cycle", B.PPC))
    work = Path(outdir) / "qprop"
    (work / "dat").mkdir(parents=True, exist_ok=True)
    (work / "wf").mkdir(exist_ok=True)
    (work / "initial.param").write_text(
        "   init-type long 1\n   nuclear-charge double 1.0\n   pot-cutoff double 1000000.0\n"
        f"   delta-r double {float(g['dr']):.17g}\n   radial-grid-size double 60.0\n   ell-grid-size long 1\n"
        "   qprop-dim long 34\n   initial-nr long 0\n   initial-ell long 0\n   initial-m long 0\n"
        f"   im-time-steps long {int(cfg.get('im_time_steps', 10000))}\n")
    (work / "uq.param").write_text(
        f"   E0 double {float(E0):.17g}\n   omega double {float(B.OMEGA):.17g}\n   n-cycles double {float(float(B.N_CYCLES)):.17g}\n"
        f"   ell-grid-size long {int(g['l_max']) + 1}\n   r-abs double {float(g['r_abs']):.17g}\n"
        f"   imag-width double {float(g['width']):.17g}\n   imag-ampl double {float(g['imag_ampl']):.17g}\n"
        f"   delta-t double {float(g['dt']):.17g}\n   samples-per-cycle long {spc}\n"
        "   init-wf-filename string ./dat/imag_prop_0_wf_fin.dat\n")
    env = dict(os.environ, OMP_NUM_THREADS="1")
    with open(work / "imag_prop.out", "w") as fh:
        subprocess.run([str(QPROP_DIR / "imag_prop")], cwd=work, stdout=fh, stderr=subprocess.STDOUT, check=True, env=env)
    e1s = float(np.loadtxt(work / "dat" / "imag_prop_0_observ.dat")[-1, 1])
    with open(work / "real_prop.out", "w") as fh:
        subprocess.run([str(QPROP_DIR / "real_prop_uq")], cwd=work, stdout=fh, stderr=subprocess.STDOUT, check=True, env=env)
    logged_E0 = float(re.search(r"E0 (\S+)", (work / "dat" / "uq.log").read_text()).group(1))
    if abs(logged_E0 - E0) > 1e-10 * max(E0, 1e-30):
        raise RuntimeError(f"Qprop read E0 = {logged_E0}, expected {E0}")
    obs = np.loadtxt(work / "dat" / "uq_obser.dat")
    t, z, a_qprop, a_atom, E_lib = obs[:, 0], obs[:, 1], obs[:, 2], obs[:, 3], obs[:, 4]
    norm_f, p_ground, p_r20 = (float(x) for x in np.loadtxt(work / "dat" / "uq_final.dat"))
    raw = np.fromfile(work / "dat" / "uq_psi_l.bin", dtype=np.float64)
    lkeep = min(8, int(g["l_max"]) + 1)
    psi_l = (raw[0::2] + 1j * raw[1::2]).reshape(lkeep, -1)
    p_bound, p_bound_l = _qprop_bound_population(psi_l, g["dr"])
    sign = QPROP_FIELD_SIGN if QPROP_FIELD_SIGN is not None else float(cfg.get("field_sign", 1.0))
    a = a_atom - sign * E_lib                         # Ehrenfest: -<dV/dz> - F(t), F = sign * E_lib the field in Qprop
    log = (work / "dat" / "uq.log").read_text()
    for f in ("uq_psi_l.bin", "imag_prop_0_wf_ini.dat", "imag_prop_0_wf_fin.dat"):
        if not cfg.get("keep_wf") and (work / "dat" / f).exists() and f != "imag_prop_0_wf_fin.dat":
            (work / "dat" / f).unlink()
    meta = {"I_wcm2": float(I_wcm2), "E0": float(E0), "omega": B.OMEGA, "n_cycles": B.N_CYCLES, "backend": "qprop",
            "code": QPROP_VERSION, "gauge": "velocity", "acceleration_route": "Ehrenfest (-<cos theta/r^2> - E)",
            "grid": {"l_max": int(g["l_max"]), "dr": float(g["dr"]), "r_abs": float(g["r_abs"]), "absorber_width": float(g["width"]),
                     "r_max": float(g["r_abs"] + g["width"]), "absorber": f"Qprop r^16, amplitude {g['imag_ampl']}",
                     "dt_requested": float(g["dt"]), "samples_per_cycle_requested": spc, "qprop_log": log},
            "E_1s": e1s, "P_ground": p_ground, "P_bound": p_bound, "P_bound_per_l": p_bound_l, "P_r20": p_r20,
            "norm_final": norm_f, "field_sign_qprop": sign, "n_samples": int(t.size),
            "wall_s": round(time.time() - t0, 2), "ultrafastq": B.UQ_VERSION}
    Path(outdir).mkdir(parents=True, exist_ok=True)
    np.savez(Path(outdir) / "acc.npz", t=t, a=a, d=z, a_atom=a_atom, a_qprop=a_qprop, E=E_lib, P_ground_t=obs[:, 5], norm_t=obs[:, 6])
    json.dump(meta, open(Path(outdir) / "meta.json", "w"), indent=1)
    return meta


def run_trecx(I_wcm2: float, outdir: Path, cfg: dict) -> dict:
    """Three-dimensional hydrogen with tRecX (alternative to Qprop); same contract as run_qprop."""
    raise NotImplementedError("implement run_trecx on the cluster (TDSE3D_SPEC.md, section 'tRecX')")


BACKENDS = {"tdse1d": run_tdse1d, "qprop": run_qprop, "trecx": run_trecx}


def run_single(backend: str, I_wcm2: float, outdir: Path | None = None, cfg: dict | None = None) -> dict:
    cfg = dict(cfg or {})
    outdir = Path(outdir) if outdir is not None else B.runs_dir() / B.run_id(I_wcm2)
    if (outdir / "meta.json").exists() and not cfg.get("force"):
        return json.load(open(outdir / "meta.json"))
    return BACKENDS[backend](float(I_wcm2), outdir, cfg)
