# SPDX-License-Identifier: MIT
"""Many quantized harmonic modes as a matrix product state: the computations behind the record ``qed_mode_chain``,
stored in docs/data/qed_mode_chain.json.

    python docs/qed_mode_chain.py [dense|harmonic_modes|weak|many|all]

The model is ``qedhhg.MultimodeQEDChain``: the electron of ``qedhhg.harmonic_modes`` (the neon soft-Coulomb well, 80 bohr,
dx = 0.4, the Fourier kinetic energy; its lowest ``n_electron_states`` eigenstates, no absorber) and N harmonic modes
mapped to a chain (Lanczos), propagated by two-site TDVP; the photon state is the one given the electron in its ground
state.  800 nm, 1e14 W/cm^2, two-cycle sin^2 pulses.

* ``dense``: three modes (H3, H5, H7), 60 electron states: the MPS without truncation against the same chain evolved
  densely (photon numbers, coherent photons, two-photon correlations) and the star in the original modes evolved densely
  (another Fock truncation), at Fock cutoffs 2-4; the time step (MPS at dt = 0.1, 0.05, 0.025 against the dense chain at
  0.0125); the photon numbers traced over the electron at cutoffs 2-4 (the dressing of the excited electron).
* ``harmonic_modes``: two modes (H3, H5): the chain (Fock cutoffs (3, 3), (6, 4), (10, 6), (10, 10) of its two sites)
  against ``HarmonicModeQED`` (the reference's grid propagator, fourth-order Trotter; cutoffs 3, 6, 10) without its
  absorbing mask (both unitary in the same periodic box); and the photons of ``HarmonicModeQED`` without a drive
  (1e8 W/cm^2) from the finite-difference ground state of one mode's self-energy and from the stationary one.
* ``weak``: three modes at coupling scales s = 0.2, 0.1, 0.05: the coherent amplitudes <a_n> (traced over the electron,
  the quantity of the classical current) against the classical current of the electron alone (first order in the
  coupling); the deviation falls as s^2.  (The amplitudes given the electron's ground state differ by the excited
  electron's share, a few 1e-3 at every s.)
* ``many``: sixteen modes (H3-H33), 40 electron states, s = 0.1 and 1: bond dimensions 8, 16 and 32 (no weight cutoff),
  the photon numbers, the coherent photons against the classical current."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np

from ultrafastq.qedhhg.atoms import ElectronGrid, ModelAtom
from ultrafastq.qedhhg.harmonic_modes import HarmonicModeQED
from ultrafastq.qedhhg.mode_chain import MultimodeQEDChain
from ultrafastq.tensornet.mps import exact_evolution, mps_from_dense

OUT = Path(__file__).resolve().parent / "data" / "qed_mode_chain.json"
PKG = Path(__file__).resolve().parents[1] / "src" / "ultrafastq" / "benchmarks" / "data" / "qed_mode_chain.json"


def _atom(**kw) -> ModelAtom:
    return ModelAtom(ElectronGrid(80.0, 0.4), **kw)


def _l(x) -> list:
    return [float(v) for v in np.ravel(x)]


def _save_part(name: str, value: dict) -> None:
    """Merge one part's entries into the stored file at once (a long run keeps what it computed if it is stopped; two
    runs of different cutoffs add to one another)."""
    fresh = json.loads(OUT.read_text()) if OUT.exists() else {}
    fresh[name] = {**fresh.get(name, {}), **value}
    OUT.write_text(json.dumps(fresh, indent=1))
    PKG.write_text(json.dumps(fresh, indent=1))


def part_dense(cuts=(2, 3, 4), time_step: bool = True) -> dict:
    atom = _atom(absorber_width=0.0)
    old = json.loads(OUT.read_text()).get("dense", {}) if OUT.exists() else {}
    out: dict = {**old, "orders": [3, 5, 7], "n_electron_states": 60, "cycles": 2.0}
    for cut in cuts:
        mc = MultimodeQEDChain(atom, orders=(3, 5, 7), fock_cutoff=cut, n_electron_states=60, cycles=2.0)
        n = int(round(mc.duration() / 0.05))
        t0 = time.perf_counter()
        r = mc.propagate(dt=0.05, max_bond=None, correlations=True)
        mpo = mc.mpo()
        psi = exact_evolution(mpo, mc.initial_state().to_dense(), np.array([0.0, mc.duration()]), substeps=n)[-1]
        dense = mps_from_dense(psi, mpo.dims)
        d_obs, d_cor = mc.mode_observables(dense), mc.photon_correlations(dense)
        st = mc.dense_star(n_steps=n)
        out[f"cut_{cut}"] = {
            "mps": {"n": _l(r["photon_numbers"]), "coherent": _l(r["coherent_photons"]), "G": _l(r["correlations"]["G"]),
                    "traced_n": _l(r["traced"]["photon_numbers"]), "ground_population": r["ground_population"], "max_bond": r["max_bond"]},
            "chain": {"n": _l(d_obs["photon_numbers"]), "coherent": _l(d_obs["coherent_photons"]), "G": _l(d_cor["G"])},
            "star": {"n": _l(st["photon_numbers"]), "coherent": _l(st["coherent_photons"]), "G": _l(st["G"]),
                     "traced_n": _l(st["traced"]["photon_numbers"])},
            "runtime_s": time.perf_counter() - t0}
        print("dense cut", cut, out[f"cut_{cut}"]["mps"]["n"], out[f"cut_{cut}"]["star"]["n"], flush=True)
        _save_part("dense", out)
    if not time_step:
        return out
    mc = MultimodeQEDChain(atom, orders=(3, 5, 7), fock_cutoff=2, n_electron_states=60, cycles=2.0)
    ref = mc.dense_chain(n_steps=int(round(mc.duration() / 0.0125)))
    steps = {}
    for dt in (0.1, 0.05, 0.025):
        r = mc.propagate(dt=dt, max_bond=None)
        steps[str(dt)] = {"n": _l(r["photon_numbers"]), "err": float(np.abs(r["photon_numbers"] / ref["photon_numbers"] - 1).max())}
    out["time_step"] = {"reference_dt": 0.0125, "reference_n": _l(ref["photon_numbers"]), "steps": steps}
    print("time step", {k: v["err"] for k, v in steps.items()}, flush=True)
    _save_part("dense", out)
    return out


class _FiniteDifferenceGroundAtom(ModelAtom):
    """The finite-difference ground state of one mode's self-energy, whatever is asked."""

    def ground_state(self, **kw):                          # noqa: D102
        return ModelAtom.ground_state(self)


def _two_mode_stats(ph: np.ndarray) -> tuple:
    P = np.abs(ph) ** 2
    nn = np.arange(ph.shape[0])
    n = np.array([np.sum(P * nn[:, None]), np.sum(P * nn[None, :])])
    G = np.array([[np.sum(P * (nn * (nn - 1))[:, None]), np.sum(P * nn[:, None] * nn[None, :])],
                  [np.sum(P * nn[:, None] * nn[None, :]), np.sum(P * (nn * (nn - 1))[None, :])]])
    return n, G


def part_harmonic_modes() -> dict:
    out: dict = {"orders": [3, 5], "cycles": 2.0}
    atom = _atom(absorber_width=0.0)
    hm_rows = {}
    for cut in (3, 6, 10):
        hm = HarmonicModeQED(atom, orders=(3, 5), fock_cutoff=cut, cycles=2.0, dt=0.05).propagate()
        n_h, G_h = _two_mode_stats(hm["photon_state"])
        hm_rows[str(cut)] = {"n": _l(n_h), "G": _l(G_h), "R": float(G_h[0, 1] ** 2 / (G_h[0, 0] * G_h[1, 1]))}
    out["harmonic_modes"] = hm_rows
    ch_rows = {}
    for cut in ((3, 3), (6, 4), (10, 6), (10, 10)):
        mc = MultimodeQEDChain(atom, orders=(3, 5), fock_cutoff=cut, n_electron_states=120, cycles=2.0)
        r = mc.propagate(dt=0.05, max_bond=None, correlations=True)
        ch_rows[f"{cut[0]},{cut[1]}"] = {"n": _l(r["photon_numbers"]), "G": _l(r["correlations"]["G"]),
                                         "R": float(r["correlations"]["cauchy_schwarz"][0, 1])}
        print("chain", cut, ch_rows[f"{cut[0]},{cut[1]}"], flush=True)
    out["chain"] = ch_rows
    dark = {}
    for label, at in (("finite_difference", _FiniteDifferenceGroundAtom(ElectronGrid(80.0, 0.4))), ("stationary", _atom())):
        row = {}
        for I in (1e14, 1e8):
            n, _ = _two_mode_stats(HarmonicModeQED(at, orders=(3, 5), fock_cutoff=2, cycles=2.0, dt=0.05,
                                                   intensity_w_cm2=I).propagate()["photon_state"])
            row[f"{I:.0e}"] = _l(n)
        dark[label] = row
    out["dark"] = dark
    print("dark", dark, flush=True)
    return out


def part_weak() -> dict:
    atom = _atom(absorber_width=0.0)
    out: dict = {"orders": [3, 5, 7], "n_electron_states": 60}
    for s in (0.2, 0.1, 0.05):
        mc = MultimodeQEDChain(atom, orders=(3, 5, 7), fock_cutoff=2, n_electron_states=60, cycles=2.0, coupling_scale=s)
        r = mc.propagate(dt=0.05, max_bond=None)
        cl = mc.classical_amplitudes(n_steps=8000)
        dev = r["traced"]["coherent_photons"] / cl["coherent_photons"] - 1        # <a>, the classical current's quantity
        devc = r["coherent_photons"] / cl["coherent_photons"] - 1
        out[str(s)] = {"coherent_traced": _l(r["traced"]["coherent_photons"]), "coherent_conditioned": _l(r["coherent_photons"]),
                       "classical": _l(cl["coherent_photons"]), "deviation": _l(dev), "deviation_conditioned": _l(devc)}
        print("weak", s, _l(dev), _l(devc), flush=True)
    return out


def part_many(N: int = 16) -> dict:
    atom = _atom(absorber_width=0.0)
    orders = tuple(range(3, 3 + 2 * N, 2))
    out: dict = {"orders": list(orders), "n_electron_states": 40}
    for s in (0.1, 1.0):
        mc = MultimodeQEDChain(atom, orders=orders, fock_cutoff=2, n_electron_states=40, cycles=2.0, coupling_scale=s)
        cl = mc.classical_amplitudes(n_steps=8000)
        row = {"classical": _l(cl["coherent_photons"])}
        for D in (8, 16, 32):
            t0 = time.perf_counter()
            r = mc.propagate(dt=0.1, max_bond=D)
            row[str(D)] = {"n": _l(r["photon_numbers"]), "coherent": _l(r["coherent_photons"]), "discarded": float(r["discarded"]),
                           "max_bond": int(r["max_bond"]), "runtime_s": time.perf_counter() - t0}
            print("many", s, D, row[str(D)]["n"][:4], r["discarded"], flush=True)
        out[str(s)] = row
    return out


def main(which: str = "all", cuts=(2, 3, 4)) -> None:
    data = {}
    if which in ("dense", "all"):
        data["dense"] = part_dense(cuts, time_step=True)
    if which == "dense-cuts":
        data["dense"] = part_dense(cuts, time_step=False)
    if which in ("harmonic_modes", "all"):
        data["harmonic_modes"] = part_harmonic_modes()
    if which in ("weak", "all"):
        data["weak"] = part_weak()
    if which in ("many", "all"):
        data["many"] = part_many()
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fresh = json.loads(OUT.read_text()) if OUT.exists() else {}
    for k, v in data.items():
        fresh[k] = {**fresh.get(k, {}), **v} if k == "dense" else v
    OUT.write_text(json.dumps(fresh, indent=1))
    PKG.write_text(json.dumps(fresh, indent=1))
    print("wrote", OUT, PKG)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "all", tuple(int(x) for x in sys.argv[2:]) or (2, 3, 4))
