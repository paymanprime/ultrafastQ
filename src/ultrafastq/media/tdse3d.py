# SPDX-License-Identifier: MIT
"""The native 3D TDSE as a medium: the interface of :class:`media.tdse1d.TDSEAtom1D`, so that the ensemble layer,
``clamp_factor`` and the macroscopic grids accept it unchanged. Length and velocity gauges; the run store and batched
responses follow."""
from __future__ import annotations

from typing import Callable, Optional

import numpy as np

from .targets import Medium

__all__ = ["OutputSamplingWarning", "TDSEAtom3D"]


class OutputSamplingWarning(UserWarning):
    """Output sampling below the headroom of a run's cutoff (the Nyquist order lies below the end)."""


class _FieldPulse:
    """A waveform given by its field (``field_fn``); the velocity gauge takes A(t) = -int_0^t E dt' by the trapezoidal
    rule on a fine grid (tabulated once)."""

    def __init__(self, field_fn: Callable, omega: float, n_cycles: float, n_tab: int = 200001):
        self.field_fn, self.omega, self.n_cycles = field_fn, float(omega), float(n_cycles)
        self.tau = 2 * np.pi * self.n_cycles / self.omega
        self.definition = "field_fn"
        self._t = np.linspace(0.0, self.tau, int(n_tab))
        E = self.field(self._t)
        self._A = -np.concatenate([[0.0], np.cumsum(0.5 * (E[1:] + E[:-1]) * np.diff(self._t))])

    def field(self, t):
        return np.asarray(self.field_fn(np.asarray(t, float)), float)

    def vector_potential(self, t):
        return np.interp(np.asarray(t, float), self._t, self._A)


class TDSEAtom3D(Medium):
    """One active electron in 3D (hydrogen by default) with the grid rules of the Qprop campaigns (``grid="auto"``) or a
    grid dict (l_max, dr, r_abs, width, dt, imag_ampl).

    The rules, with their uniform step of 0.1, are those of hydrogen. A model atom (``TongLin``) needs
    ``radial="fedvr"``, the graded finite-element grid that resolves its core, or a uniform step fine enough for its
    valence level: the solver raises ``ValueError`` when the level on its grid lies more than 2 mHa from -Ip. The
    ``verified`` flag of a response's grid is set for hydrogen on the uniform grid at 800 nm only."""

    def __init__(self, potential=None, *, gauge: str = "length", grid="auto", backend: str = "auto", pts_per_cycle="auto",
                 damage_threshold_wcm2: Optional[float] = None, store=None, shell: str = "m0", radial: str = "numerov",
                 fedvr: Optional[dict] = None):
        from ..tdse3d.potentials import Coulomb
        self.potential = potential if potential is not None else Coulomb(1.0)
        self.gauge, self.grid_spec, self.backend = gauge, grid, backend
        # output samples per cycle of the dipole acceleration: "auto" takes at least 400 and at least the headroom
        # of the run's own three-step cutoff, so that the spectrum's Nyquist order lies beyond the end (the native
        # 3D TDSE runs stored 220 per cycle, Nyquist H110, and capped the ends of every bright shot)
        self.pts_per_cycle = pts_per_cycle if pts_per_cycle == "auto" else int(pts_per_cycle)
        self.name = "tdse3d"
        self.damage_threshold_wcm2 = damage_threshold_wcm2
        self.Ip = float(getattr(self.potential, "ionization_potential", 0.5) or 0.5)
        if shell not in ("m0", "closed"):
            raise ValueError("shell must be 'm0' (the m = 0 orbital) or 'closed' (a closed p shell)")
        if shell == "closed" and getattr(self.potential, "valence", (1, 0))[1] != 1:
            raise ValueError("shell='closed' is for p valence shells (the noble gases Ne, Ar, Kr, Xe)")
        self.shell = shell
        if radial not in ("numerov", "fedvr"):
            raise ValueError("radial must be 'numerov' (Qprop's uniform grid) or 'fedvr'")
        if radial == "fedvr" and gauge != "length":
            raise NotImplementedError("the FE-DVR solver has the length gauge only")
        self.radial = radial
        self.fedvr = dict(fedvr or {})          # order, inner, h_inner, h_outer (graded elements up to r_abs + width)
        if isinstance(store, str):
            from ..tdse3d.store import RunStore
            store = RunStore(store)
        self.store = store

    def output_samples(self, E0: float, omega: float, pts_per_cycle=None) -> tuple:
        """The output samples per cycle of a response and its headroom: ``(ppc, {"pts_per_cycle", "required", "ok",
        "n_c"})``. ``pts_per_cycle`` (the call's, else the medium's) is an integer or ``"auto"``; "auto" gives max(400,
        2.6 (N_c + 30)), the headroom (Nyquist order 1.3 (N_c + 30)) of N_c, the three-step cutoff of the peak field
        ``E0``; the step is then at most the grid's dt (the solver divides each sample interval into whole steps). An
        explicit value below the headroom runs as asked, with ``ok`` False and an :class:`OutputSamplingWarning`: the
        spectrum then stops (or folds) below the end of a bright shot, whose end ``measured_end`` reports as capped."""
        from ..semiclassical.sfa import headroom_pts_per_cycle
        n_c = (self.Ip + 3.17 * float(E0) ** 2 / (4 * float(omega) ** 2)) / float(omega)
        required = int(headroom_pts_per_cycle(n_c, minimum=2))      # the rule itself, without the 200 floor of the SFA grids
        asked = pts_per_cycle if pts_per_cycle is not None else self.pts_per_cycle
        if asked == "auto":
            ppc = max(400, required)
        else:
            ppc = int(asked)
            if ppc < required:
                import warnings
                warnings.warn(f"{ppc} output samples per cycle put the Nyquist order at H{ppc // 2}, below the headroom "
                              f"{required} of N_c = {n_c:.0f}: the ends of this run may be capped", OutputSamplingWarning, stacklevel=3)
        return ppc, {"pts_per_cycle": ppc, "required": required, "ok": bool(ppc >= required), "n_c": float(n_c)}

    def _auto_grid(self, I_wcm2: float, omega: float) -> dict:
        """The grid rules for this atom. They were converged for hydrogen on the uniform grid (the checks behind
        ``verified``), so the flag is cleared for any other potential and for the finite-element grid."""
        from ..tdse3d.potentials import Coulomb
        from ..tdse3d.rules import auto_grid
        g = auto_grid(float(I_wcm2), omega, gauge=self.gauge)
        hydrogen = isinstance(self.potential, Coulomb) and float(self.potential.Z) == 1.0
        g["verified"] = bool(g["verified"] and hydrogen and self.radial == "numerov")
        return g

    def grid_for(self, E0: float, omega: float) -> dict:
        return self._auto_grid(float(E0) ** 2 * 3.50944758e16, omega) if self.grid_spec == "auto" else dict(self.grid_spec)

    def response_batch(self, E0s, omega: float, **kwargs) -> list:
        """Responses for a list of field amplitudes (the nodes of an ensemble level). With ``grid="auto"`` the
        amplitudes are grouped into the intensity bands of the grid rules, and every member of a band runs on the grid
        of its strongest member (plan Section 6.3); the run store, when given, is consulted for each.

        Batched: the members that share a grid and a time grid are propagated together in one state
        (``tdse3d.batch.run_batch``: the Numerov grid, the length gauge, no run store, surface record, time-resolved
        population or custom field), which reproduces their single runs to round-off; ``batch=False`` runs them one
        after the other."""
        batch = bool(kwargs.pop("batch", True))
        E0s = [float(e) for e in E0s]
        if self.grid_spec != "auto":
            if batch and self._batchable(kwargs):
                return self._batched(E0s, omega, None, kwargs)
            return [self.response(e, omega, **kwargs) for e in E0s]
        edges = (2.0e14, 6.0e14, 1.2e15)

        def band(e):
            I = e**2 * 3.50944758e16
            return int(sum(I > b * (1 + 1e-9) for b in edges))
        groups: dict = {}
        for i, e in enumerate(E0s):
            groups.setdefault(band(e), []).append(i)
        out = [None] * len(E0s)
        for b, idx in groups.items():
            e_top = max(E0s[i] for i in idx)
            g = self._auto_grid(e_top**2 * 3.50944758e16, omega)
            if batch and self._batchable(kwargs):
                for i, res in zip(idx, self._batched([E0s[i] for i in idx], omega, g, kwargs)):
                    out[i] = res
                continue
            for i in idx:
                out[i] = self.response(E0s[i], omega, grid=g, **kwargs)
        return out

    def _batchable(self, kwargs: dict) -> bool:
        return (self.radial == "numerov" and self.gauge == "length" and self.store is None and kwargs.get("field_fn") is None
                and kwargs.get("surface") is None and not kwargs.get("record_ground", False))

    def _batched(self, E0s: list, omega: float, g: Optional[dict], kwargs: dict) -> list:
        """The responses of members sharing the grid ``g`` (None: each member's own grid must then be the same fixed
        grid), propagated together per time grid (members with the same output samples) and per channel m."""
        from ..tdse3d.batch import run_batch
        from ..tdse3d.pulses import LibraryPulse
        from ..tdse3d.solver import TDSE3D
        n_cycles = float(kwargs.get("n_cycles", 8.0))
        cep = float(kwargs.get("cep", 0.0))
        grids = [dict(g) if g is not None else self.grid_for(e, omega) for e in E0s]
        ppcs = [self.output_samples(e, omega, kwargs.get("pts_per_cycle"))[0] for e in E0s]
        groups: dict = {}
        for i, (gg, ppc) in enumerate(zip(grids, ppcs)):
            groups.setdefault((tuple(sorted((k, float(v)) for k, v in gg.items() if isinstance(v, (int, float)))), ppc), []).append(i)
        out = [None] * len(E0s)
        rest = {k: v for k, v in kwargs.items() if k not in ("grid",)}
        for (_, ppc), idx in groups.items():
            gg = grids[idx[0]]
            pulses = [LibraryPulse(E0s[i], float(omega), n_cycles, cep) for i in idx]
            raws: dict = {}
            for m in ((0, 1) if self.shell == "closed" else (0,)):
                sol = TDSE3D(self.potential, dr=float(gg["dr"]), gauge="length", backend=self.backend, l_max=int(gg["l_max"]),
                             r_abs=float(gg["r_abs"]), width=float(gg["width"]), imag_ampl=float(gg.get("imag_ampl", 100.0)), m=m)
                raws[m] = run_batch(sol, pulses, dt=float(gg["dt"]), pts_per_cycle=ppc)
            for j, i in enumerate(idx):
                out[i] = self.response(E0s[i], omega, grid=gg, _raw={m: raws[m][j] for m in raws}, **rest)
        return out

    def response(self, E0: float, omega: float, n_cycles: float = 8.0, pts_per_cycle: Optional[int] = None,
                 field_fn: Optional[Callable] = None, cep: float = 0.0, grid: Optional[dict] = None, record_ground: bool = False,
                 surface: Optional[float] = None, post_time: float = 0.0, _raw: Optional[dict] = None, **kwargs) -> dict:
        """The response to one pulse (``_raw``: the solver results per channel m from a batch, used instead of running).
        ``partial_wave_tail``: the finite-element solver's diagnostic of the angular cutoff (``TDSE3DFEDVR.run``; None
        from the uniform grid and from a stored run that has none; the m = 0 orbital's for a closed shell)."""
        from ..numerics.spectra import spectrum_from_acceleration
        from ..tdse3d.pulses import LibraryPulse
        from ..tdse3d.solver import TDSE3D
        g = dict(grid) if grid is not None else self.grid_for(E0, omega)
        pulse = LibraryPulse(float(E0), float(omega), float(n_cycles), float(cep)) if field_fn is None else _FieldPulse(field_fn, omega, n_cycles)
        ppc, headroom = self.output_samples(E0, omega, pts_per_cycle)
        spec = None
        r = None
        if self.store is not None and field_fn is None and not record_ground:   # waveforms and time-resolved populations are not keyed
            from .. import __version__
            spec = {"potential": {"name": getattr(self.potential, "name", type(self.potential).__name__),
                                  "Z": getattr(self.potential, "Z", None), "meta": getattr(self.potential, "meta", None)},
                    "initial": {"valence": list(getattr(self.potential, "valence", (1, 0)))}, "pulse": {"definition": "field", "E0": float(E0), "omega": float(omega),
                                                                   "n_cycles": float(n_cycles), "cep": float(cep)},
                    "grid": {k: g[k] for k in ("l_max", "dr", "r_abs", "width", "dt") if k in g} | {"imag_ampl": float(g.get("imag_ampl", 100.0))},
                    "gauge": self.gauge, "pts_per_cycle": ppc, "library_version": __version__, "backend": self.backend,
                    "shell": self.shell, "radial": self.radial, "fedvr": self.fedvr}
            r = self.store.get(spec)

        def _solver(m=0):
            kw = dict(l_max=int(g["l_max"]), r_abs=float(g["r_abs"]), width=float(g["width"]), imag_ampl=float(g.get("imag_ampl", 100.0)), m=m)
            if self.radial == "fedvr":
                from ..tdse3d.fedvr import TDSE3DFEDVR, graded_elements
                fv = {"order": 10, "inner": 2.0, "h_inner": 0.2, "h_outer": 2.0, **self.fedvr}
                bounds = graded_elements(kw["r_abs"] + kw["width"], inner=fv["inner"], h_inner=fv["h_inner"], h_outer=fv["h_outer"])
                return TDSE3DFEDVR(self.potential, bounds=bounds, order=int(fv["order"]), **kw)
            return TDSE3D(self.potential, dr=float(g["dr"]), gauge=self.gauge, backend=self.backend, **kw)

        surf = {} if surface is None else {"surface": float(surface), "post_time": float(post_time)}
        if surf:
            spec = None                                         # surface records are not kept in the store
            r = None

        def _run(sol):
            if self.radial == "fedvr":
                return sol.run(pulse, dt=float(g["dt"]), pts_per_cycle=ppc, record_ground=record_ground, **surf)
            return sol.run(pulse, dt=float(g["dt"]), pts_per_cycle=ppc, omega=omega, record_ground=record_ground, **surf)
        if r is None and self.shell == "closed":
            # independent electrons, two per spatial orbital (the convention of strong_field.p_state_static_rate):
            # depletion 1 - P0^2 P1^4 and acceleration 2 a0 + 4 a1 (m = +1 and -1 are equivalent)
            runs = {}
            for m in (0, 1):
                runs[m] = _raw[m] if _raw is not None else _run(_solver(m))
            P0, P1 = runs[0]["ground_population"], runs[1]["ground_population"]
            r = {**runs[0], "acceleration": 2 * runs[0]["acceleration"] + 4 * runs[1]["acceleration"],
                 "dipole": 2 * runs[0]["dipole"] + 4 * runs[1]["dipole"],
                 "ground_state_depletion": 1.0 - P0**2 * P1**4,
                 "ionization_fraction": 1.0 - (1 - runs[0]["ionization_fraction"]) ** 2 * (1 - runs[1]["ionization_fraction"]) ** 4,
                 "ionization_r20": 1.0 - (1 - runs[0]["ionization_r20"]) ** 2 * (1 - runs[1]["ionization_r20"]) ** 4,
                 "ground_population": P0**2 * P1**4, "channels": {"m0": runs[0]["ground_population"], "m1": runs[1]["ground_population"]}}
            if record_ground:
                r["ground_population_t"] = runs[0]["ground_population_t"] ** 2 * runs[1]["ground_population_t"] ** 4
            if surf:
                r["surface_records"] = {0: runs[0]["surface_record"], 1: runs[1]["surface_record"]}
        if r is None:
            r = _raw[0] if _raw is not None else _run(_solver(0))
            if surf:
                r["surface_records"] = {0: r["surface_record"]}
            if spec is not None:
                obs = {k: r[k] for k in ("ground_population", "bound_population", "norm_final", "norm_inside_r20", "ground_state_depletion",
                                         "ionization_fraction", "ionization_r20", "dt")}
                obs["bound_population_per_l"] = {str(k): v for k, v in r.get("bound_population_per_l", {}).items()}
                self.store.put(spec, r, obs, {"solver": "ultrafastq.tdse3d (native)"})
        sp = spectrum_from_acceleration(r["t"], r["acceleration"], omega)
        return {"harmonics": sp["harmonics"], "spectrum": sp["spectrum"], "amplitude": sp["amplitude"], "convention": "dipole_acceleration",
                "ionization_fraction": r["ionization_fraction"], "ground_state_depletion": r["ground_state_depletion"],
                "ionization_r20": r["ionization_r20"], "dipole": r["dipole"], "acceleration": r["acceleration"], "t": r["t"],
                "field": pulse.field(r["t"]), "norm": r["norm"],
                "populations": {"ground": r["ground_population"], "bound": r["bound_population"], "per_l": r.get("bound_population_per_l")},
                "channels": r.get("channels"), "shell": self.shell, "ground_population_t": r.get("ground_population_t"),
                "surface_records": r.get("surface_records"), "partial_wave_tail": r.get("partial_wave_tail"),
                "grid": {**g, "dt_used": r["dt"]}, "certificates": list(r.get("certificates", [])),
                "nyquist_order": 0.5 * ppc, "headroom": headroom,
                "provenance": {"solver": "ultrafastq.tdse3d (native)", "radial": self.radial, "gauge": self.gauge, "pulse": getattr(pulse, "definition", "field"),
                               "backend": self.backend, "absorber": f"r^16 imaginary potential, amplitude {g.get('imag_ampl', 100.0)}"}}

    def photoelectrons(self, resp: dict, energies, angles) -> np.ndarray:
        """dP/dE dOmega on (energies, angles) by tSURFF from a response run with ``surface=R``. The Volkov waves follow
        the run's gauge. A closed p shell adds its orbitals incoherently, 2 (m = 0) + 4 (m = +-1), the electron count of
        ``response``. The cost grows linearly with the number of (energy, angle) pairs, per orbital record
        (:mod:`ultrafastq.tdse3d.tsurff`, cost of the length-gauge projection). For hydrogen's 400-nm ATI spectrum on
        200 energies x 31 angles it is about 36 s on one thread."""
        from ..tdse3d.tsurff import tsurff_spectrum
        recs = resp.get("surface_records")
        if not recs:
            raise ValueError("run the response with surface=R for photoelectron spectra")
        weights = {0: 2.0, 1: 4.0} if self.shell == "closed" else {0: 1.0}
        out = 0.0
        for mm, rec in recs.items():
            out = out + weights[int(mm)] * tsurff_spectrum(rec, energies, angles=angles)["dPdE_dOmega"]
        return np.asarray(out, float)

    def spectrum(self, E0: float, omega: float, **kwargs):
        r = self.response(E0, omega, **kwargs)
        return r["harmonics"], r["spectrum"]
