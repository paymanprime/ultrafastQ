# SPDX-License-Identifier: MIT
"""Area 10, atoms and molecules: radial orbitals and partial waves on the FE-DVR grid, the holes and ionization channels
of TDCIS, two-centre interference in a diatomic, vibronic surfaces and their conical intersection, the nondipole
photoelectron momentum, and Hartree-Fock orbitals."""

from __future__ import annotations

from typing import Any

import numpy as np

from ..scene import Axis, Check, EnergyLevel, LevelScheme, Plot, Series, Transition
from .panels import curve, lab, mark
from .registry import MechanismView, ViewParam, register_mechanism
from .resolve import Context, Drawn
from .validity import check, deviation_check, verdict_check

_MOD = "ultrafastq.viz.mechanisms.a10_atoms"
_HARTREE_EV = 27.211386245988
_L_NAMES = "spdfghik"
_L_STYLE = ("solid", "dashed", "dotted", "dashed")

#: Hartree-Fock references depend only on (atom, r_max, order); a view computes each once per process
_HF_CACHE: dict[tuple[str, float, int], Any] = {}


def _hf(ctx: Context, atom: str, r_max: float, order: int) -> Any:
    fn = ctx.fn("manybody.hartree_fock")
    key = (str(atom), float(r_max), int(order))
    if key not in _HF_CACHE:
        _HF_CACHE[key] = fn(str(atom), r_max=float(r_max), order=int(order))
    return _HF_CACHE[key]


def _nl(n: int, l: int) -> str:
    return f"{n}{_L_NAMES[l]}"


# ---------------------------------------------------------------------------------------------------------------------
# orbitals
# ---------------------------------------------------------------------------------------------------------------------

def _molecular_orbitals(ctx: Context) -> Drawn:
    """``orbitals`` for H2+: the two lowest states of the one-electron molecule at R from the coupled partial-wave
    equations (``tdse3d.molecular.molecular_bound_states``), their partial waves φ_l(r) and their densities |ψ(x, z)|²
    in a plane through the molecular axis, ψ = Σ_l φ_l(r)/r Y_l0(θ)."""
    from scipy.special import eval_legendre
    R = float(ctx["R"])
    lm, dr = int(ctx["l_mol"]), float(ctx["dr_mol"])
    centres = [(R / 2, 1.0), (-R / 2, 1.0)]
    src = "tdse3d.molecular.molecular_bound_states"
    states = []
    for parity, name, sigma, r_max in ((+1, "1sσg", -1.3, 25.0), (-1, "2pσu", -0.8, 40.0)):
        st = ctx.call(src, centres, l_max=lm, dr=dr, r_max=r_max, n_states=1, sigma=sigma, parity=parity)
        coarse = ctx.call(src, centres, l_max=lm, dr=2.0 * dr, r_max=r_max, n_states=1, sigma=sigma, parity=parity)
        ls, r = np.asarray(st["l_values"], int), np.asarray(st["r"], float)
        phi = np.asarray(st["states"], float)[:, 0].reshape(ls.size, r.size)
        k0 = int(np.argmax(np.max(np.abs(phi), axis=1)))
        phi = phi if phi[k0, int(np.argmax(np.abs(phi[k0])))] > 0 else -phi       # the largest wave's lobe positive
        states.append((name, float(st["energies"][0]), float(coarse["energies"][0]), ls, r, phi))
    exact = ctx.fn("tdse3d.molecular.H2PLUS_R2") if abs(R - 2.0) < 1e-12 else None
    checks = []
    for (name, E, Ec, *_), key in zip(states, ("1s_sigma_g", "2p_sigma_u")):
        ref = None if exact is None else float(exact[key])
        ctx.computed(f"E({name})", E, src, unit="Ha", fmt=".6g",
                     text=f"E({name}) = {E:.6f} Ha" + ("" if ref is None else f" (exact {ref:.7f} at R = 2, stored)"))
        checks.append(deviation_check(f"|E({name}) at dr − at 2 dr|", E, Ec, 1e-3, src, unit="Ha"))
        if ref is not None:
            checks.append(deviation_check(f"|E({name}) − exact|", E, ref, 1e-3, "tdse3d.molecular.H2PLUS_R2",
                                          unit="Ha"))
    xs = np.linspace(-4.0, 4.0, 121)                                   # an odd count: the line x = 0 itself
    X, Z = np.meshgrid(xs, xs)
    Rg = np.maximum(np.hypot(X, Z), 1e-6)
    cos_t = Z / Rg
    dens = []
    for name, E, _Ec, ls, r, phi in states:
        psi = sum(np.interp(Rg, r, phi[i], left=0.0) / Rg * np.sqrt((2 * l + 1) / (4 * np.pi)) * eval_legendre(int(l), cos_t)
                  for i, l in enumerate(ls))
        d = psi ** 2
        nuc = tuple(mark("point", (0.0, float(zc)), "" if k else "nuclei", "tdse3d.molecular.molecular_bound_states",
                         anchor=name, role="paper", style="solid") for k, (zc, _q) in enumerate(centres))
        dens.append(Plot(name, (Series("image", {"x": xs, "y": xs, "z": d / float(d.max())}, "ink", src,
                                       cmap="sequential"),),
                         Axis("x", "bohr"), Axis("z, the molecular axis", "bohr"), aspect="equal", marks=nuc,
                         title=f"{name}: E = {E:.5f} Ha", colorbar="density (normalized)", legend=False))
    waves = []
    for (name, _E, _Ec, ls, r, phi), role in zip(states, ("electron", "quantum")):
        big = np.argsort(np.max(np.abs(phi), axis=1))[::-1][:3]         # the three largest partial waves
        for rank, i in enumerate(sorted(big, key=lambda i: ls[i])):
            keep = r <= 8.0
            waves.append(curve(r[keep], phi[i][keep], src, role=role, style=_L_STYLE[rank % 4],
                               label=f"{name}, l = {int(ls[i])}", anchor="waves"))
    wv = Plot("waves", tuple(waves), Axis("r", "bohr"), Axis("φ_l(r)"),
              marks=(mark("vline", (R / 2,), f"R/2 = {R / 2:g}", src, anchor="waves", role="quiet", style="dotted"),),
              title="the largest partial waves of each state", span=2)
    desc = (f"H2+ at R = {R:g} bohr in the partial-wave basis of the 3D solver (l ≤ {lm}, dr = {dr:g} bohr): its two "
            f"lowest states, the bonding 1sσg (E = {states[0][1]:.5f} Ha), which piles charge between the nuclei, and "
            f"the antibonding 2pσu (E = {states[1][1]:.5f} Ha), with a node there, as densities in a plane through "
            f"the axis, and the partial waves φ_l(r) that make them, which couple through the two centres' multipoles.")
    return Drawn((dens[0], dens[1], wv), "one-electron linear molecule in the partial-wave basis (exact multipoles, "
                 "Numerov radial grid); the molecular axis is the quantization axis (m = 0)", desc, checks=tuple(checks),
                 title="the states of H2+", ncols=2)


def orbitals(ctx: Context) -> Drawn:
    if str(ctx["species"]) == "H2+":
        return _molecular_orbitals(ctx)
    pot = ctx["potential"]
    species = str(ctx["species"])
    if pot is None:
        pot = ctx.call("tdse3d.Coulomb", 1.0) if species == "H" else ctx.call("tdse3d.TongLin", species)
    name = str(getattr(pot, "name", type(pot).__name__))
    if type(pot).__name__ == "Coulomb":                                # a bare Coulomb potential: hydrogen-like
        zc = float(getattr(pot, "Z", 1.0))
        name = f"hydrogen (Coulomb, Z = {zc:g})" if zc == 1.0 else f"a hydrogen-like ion (Coulomb, Z = {zc:g})"
    nv, lv = (int(v) for v in getattr(pot, "valence", (1, 0)))       # the active electron's orbital
    r_max, n_max, l_max = float(ctx["r_max"]), int(ctx["n_max"]), int(ctx["l_max"])
    grid = ctx.call("tdse3d.FEDVRGrid", ctx.call("tdse3d.graded_elements", r_max))
    r = np.asarray(grid.r, float)
    W = np.asarray(grid.W, float)
    waves = []
    for l in range(0, l_max + 1):
        n0 = max(l + 1, nv)                     # the lowest state of each l: n by its radial nodes above the core
        k = n_max - n0 + 1
        if k < 1:
            continue
        e, c = ctx.call("tdse3d.fedvr_bound_states", grid, pot, l, k)
        for j in range(k):
            u = np.asarray(c[j], float) / np.sqrt(W)                            # c_a = u(r_a) √W_a (FE-DVR)
            first = u[np.flatnonzero(np.abs(u) > 1e-8 * float(np.max(np.abs(u))))[0]]
            u = u if first > 0 else -u                    # the textbook sign: the innermost lobe positive (u > 0 as r → 0)
            waves.append((n0 + j, l, float(e[j]), u))
    src_b = "tdse3d.fedvr_bound_states"
    keep = r <= float(ctx["r_show"])
    orb = Plot("orbitals",
               tuple(curve(r[keep], u[keep], src_b, role="electron" if (n, l) == (nv, lv) else "quiet",
                           label=f"{_nl(n, l)}  {e * _HARTREE_EV:.2f} eV", style=_L_STYLE[l % 4],
                           anchor="orbitals")
                     for n, l, e, u in sorted(waves, key=lambda t: (t[1], t[0]))),
               Axis("r", "bohr"), Axis("u_nl(r)"),
               marks=(mark("hline", (0.0,), "", src_b, anchor="orbitals", role="quiet", style="dotted"),),
               title=f"bound orbitals of {name}, the active one in colour", span=2)
    # continuum partial waves at one energy, on the same points and weights
    E = float(ctx["E_continuum"])
    l_cont = range(0, int(ctx["l_continuum"]) + 1)
    cw, resid = [], 0.0
    for l in l_cont:
        st = ctx.call("tdse3d.scattering_state", pot, E, l, grid=grid)
        u = np.asarray(ctx.method(st, "u")(), float)
        m = r <= float(ctx["r_continuum"])
        cw.append(curve(r[m], u[m], "tdse3d.scattering_state", role="electron", style=_L_STYLE[l % 4],
                        label=f"ε{_L_NAMES[l]}", anchor="continuum"))
        resid = max(resid, float(st.match_residual))
    cont = Plot("continuum", tuple(cw), Axis("r", "bohr"), Axis("u_E,l(r), energy-normalized"),
                title=f"εs (solid), εp (dashed) at {E * _HARTREE_EV:.3g} eV" if len(cw) == 2 else
                f"partial waves at E = {E * _HARTREE_EV:.3g} eV", legend=len(cw) > 2)
    # the Coulomb phase (closed form, fine) and the short-range phase shift (on the grid's energies)
    Z = float(ctx.call("tdse3d.continuum.asymptotic_charge", pot))          # the -Z/r tail the electron leaves
    Ef = np.linspace(float(ctx["E_min"]), float(ctx["E_max"]), 200)
    Es = np.linspace(float(ctx["E_min"]), float(ctx["E_max"]), int(ctx["n_energies"]))
    ph = []
    for l in l_cont:
        sigma = np.asarray(ctx.call("tdse3d.coulomb_phase", l, -Z / np.sqrt(2.0 * Ef)), float)
        delta = np.asarray(ctx.call("tdse3d.phase_shifts", pot, Es, l), float)
        ph.append(curve(Ef * _HARTREE_EV, sigma, "tdse3d.coulomb_phase", role="electron", style=_L_STYLE[l % 4],
                        label="σ_l (Coulomb)" if l == 0 else None, anchor="phases"))
        ph.append(curve(Es * _HARTREE_EV, delta, "tdse3d.phase_shifts", role="quiet", style=_L_STYLE[l % 4],
                        label="δ_l (short range)" if l == 0 else None, anchor="phases"))
    phases = Plot("phases", tuple(ph), Axis("photoelectron energy", "eV"), Axis("phase", "rad"),
                  title="the phases of εs (solid), εp (dashed)" if len(l_cont) == 2 else "Coulomb and short-range phases")
    active = next((w for w in waves if (w[0], w[1]) == (nv, lv)), min(waves, key=lambda t: t[2]))
    ctx.computed("active", active[2] * _HARTREE_EV, src_b, unit="eV", fmt=".5g",
                 text=f"active {_nl(active[0], active[1])}: {active[2] * _HARTREE_EV:.5g} eV")
    ctx.computed("grid points", int(grid.n), "tdse3d.FEDVRGrid")
    checks = (verdict_check("radial grid", "FE-DVR, graded elements", "model:FE-DVR grid (tdse3d.fedvr)",
                            {"fe-dvr, graded elements": "inside"}),
              check("continuum match residual", resid, (0.0, 1e-4), "function:tdse3d.scattering_state"))
    who = name if name.startswith(("hydrogen", "a hydrogen")) else f"the single-active-electron atom {name}"
    desc = (f"{who[0].upper() + who[1:]} on the graded FE-DVR grid ({grid.n} points to {r_max:g} bohr): "
            f"its bound radial orbitals up to n = {n_max} with their energies (the active "
            f"{_nl(active[0], active[1])} at {active[2] * _HARTREE_EV:.2f} eV), the energy-normalized continuum partial "
            f"waves at {E * _HARTREE_EV:.3g} eV on the same points, and the Coulomb phases σ_l with the short-range "
            f"phase shifts δ_l against energy.")
    return Drawn((orb, cont, phases), "radial Schrödinger equation of one active electron on the FE-DVR grid",
                 desc, checks=checks, title="radial orbitals and partial waves", ncols=2)


register_mechanism(MechanismView(
    name="orbitals", area=10, title="radial orbitals and partial waves",
    applies_to=("media.TDSEAtom3D", "scenario:target/atom/tdse3d", "scenario:target/molecule/tdse3d"),
    computes_with=("tdse3d.Coulomb", "tdse3d.TongLin", "tdse3d.FEDVRGrid", "tdse3d.graded_elements",
                   "tdse3d.fedvr_bound_states", "tdse3d.scattering_state", "tdse3d.continuum.ScatteringState.u",
                   "tdse3d.continuum.asymptotic_charge", "tdse3d.coulomb_phase", "tdse3d.phase_shifts",
                   "tdse3d.molecular.molecular_bound_states", "tdse3d.molecular.H2PLUS_R2"),
    builder=f"{_MOD}:orbitals",
    params=(ViewParam("potential", None, sources=("potential",), symbol="potential"),
            ViewParam("species", "H", choices=("H", "He", "Ne", "Ar", "Xe", "H2+"), symbol="atom",
                      sources=("scenario:target.species",),
                      doc="an atom, or H2+ (the molecular states at R)"),
            ViewParam("R", 2.0, unit="bohr", bounds=(1.4, 3.0), symbol="R", sources=("scenario:target.params.R_bohr",),
                      doc="H2+: the internuclear distance"),
            ViewParam("l_mol", 20, symbol="molecular partial waves up to"),
            ViewParam("dr_mol", 0.025, unit="bohr", symbol="molecular radial step"),
            ViewParam("r_max", 80.0, unit="bohr", symbol="r_max", doc="the box: n = 3 levels of hydrogen to 2e-15"),
            ViewParam("n_max", 3, bounds=(2, 4), symbol="n up to"),
            ViewParam("l_max", 2, bounds=(0, 3), symbol="l up to"),
            ViewParam("r_show", 30.0, unit="bohr", symbol="drawn to"),
            ViewParam("E_continuum", 0.5, unit="eV", factor=_HARTREE_EV, symbol="E"),
            ViewParam("l_continuum", 1, bounds=(0, 3), symbol="continuum l up to"),
            ViewParam("r_continuum", 30.0, unit="bohr", symbol="waves drawn to"),
            ViewParam("E_min", 0.1, unit="eV", factor=_HARTREE_EV, symbol="phases from"),
            ViewParam("E_max", 2.0, unit="eV", factor=_HARTREE_EV, symbol="phases to"),
            ViewParam("n_energies", 10, symbol="phase energies")),
    validity=("model:FE-DVR grid (graded elements); uniform-grid levels of heavy atoms are not converged",
              "function:tdse3d.scattering_state"),
    equations=(r"$\left[-\frac{1}{2}\frac{d^2}{dr^2} + \frac{l(l+1)}{2r^2} + V(r)\right]u_{nl} = E_{nl}\,u_{nl}$",
               r"$u_{E,l} \to \sqrt{2/\pi k}\,\sin(kr - \eta\ln 2kr - l\pi/2 + \sigma_l + \delta_l)$",
               r"$\sigma_l = \arg\Gamma(l + 1 + i\eta),\quad \eta = -Z/k$"),
    anchor="tests/test_viz_mechanisms_anchors.py::test_orbitals_hydrogen_levels_and_coulomb_phase", release="2.33.0",
    notebooks=('10.1', '10.3', '10.4'), cold_ms=84.0))


# ---------------------------------------------------------------------------------------------------------------------
# tdcis_channels
# ---------------------------------------------------------------------------------------------------------------------

#: measured thresholds of the valence holes (eV), drawn beside the Koopmans energies: the first ionization energies
#: of the NIST Atomic Spectra Database (lowest fine-structure level, j = l + 1/2), and the inner-valence s holes from
#: photoelectron spectroscopy (Ar 3s⁻¹ 29.24 eV, Ne 2s⁻¹ 48.48 eV); Kr and Xe their outer p holes
_MEASURED_EV = {"He": {(1, 0): 24.587}, "Ne": {(2, 1): 21.565, (2, 0): 48.48}, "Ar": {(3, 1): 15.760, (3, 0): 29.24},
                "Kr": {(4, 1): 14.000}, "Xe": {(5, 1): 12.130}}
#: the fine structure of the ions' outer p hole (eV), E(²P1/2) − E(²P3/2), NIST ASD: the j = l − 1/2 threshold of a
#: spin-orbital hole lies this much above the measured first ionization energy
_FINE_STRUCTURE_EV = {"Ne": {(2, 1): 0.0968}, "Ar": {(3, 1): 0.1775}, "Kr": {(4, 1): 0.6658}, "Xe": {(5, 1): 1.3064}}


def _atom_name(ref: Any) -> tuple[str, str]:
    """The name of a TDCIS reference or a Hartree–Fock atom, and its symbol for the measured thresholds (empty for an
    ion or a model potential): ``("Ar", "Ar")``, ``("Z = 36", "")``, ``("one electron, Coulomb, Z = 1", "")``."""
    sym = str(getattr(ref, "symbol", "") or "")
    if type(ref).__name__ == "CentralPotentialReference":
        from ..adapters.layer0 import potential_text
        return f"one electron, {potential_text(getattr(ref, 'potential', None))}", ""
    if sym:
        return sym, sym
    return f"Z = {float(getattr(ref, 'Z', 0.0)):g}", ""


def _measured(sym: str, n: int, l: int, j: Any) -> Any:
    """The measured threshold of a hole (eV), by its j for a spin-orbital hole (the j = l − 1/2 level above the first
    ionization energy by the ion's fine structure), else ``None``."""
    seen = _MEASURED_EV.get(sym, {}).get((n, l))
    if seen is None or j is None or l == 0 or abs(float(j) - (l + 0.5)) < 1e-9:
        return seen
    split = _FINE_STRUCTURE_EV.get(sym, {}).get((n, l))
    return None if split is None else seen + split


def _hole_name(n: int, l: int, j: Any) -> str:
    return _nl(n, l) + ("" if j is None else f"{int(round(2 * float(j)))}/2")


def tdcis_channels(ctx: Context) -> Drawn:
    obj = ctx.obj
    vector = obj is not None and type(obj).__name__ == "VectorTDCIS"
    if obj is not None and type(obj).__name__ in ("TDCIS", "VectorTDCIS"):
        td = obj
        hf = td.base.ref if vector else td.ref           # a VectorTDCIS holds its TDCIS (no coupling) as its base
        atom, sym = _atom_name(hf)
    else:
        if obj is not None and type(obj).__name__ == "HFAtom":
            hf = obj
            atom, sym = _atom_name(hf)
        else:
            atom = sym = str(ctx["atom"])
            hf = _hf(ctx, atom, float(ctx["r_max"]), int(ctx["order"]))
        holes = ctx["holes"]
        if holes is None:                                  # the outermost two subshells (one for helium)
            holes = tuple(sorted(hf.configuration, key=lambda nl: hf.energies[nl])[-2:][::-1])
        else:
            holes = tuple(tuple(int(v) for v in h) for h in holes)
        td = ctx.call("manybody.TDCIS", hf, list(holes), l_max=int(ctx["l_max"]))
    src = "manybody.TDCIS"
    spin_orbital = any(h.j is not None for h in td.holes)
    # the holes by subshell and, for spin orbitals, by j: the fine structure Δ splits a p hole about its barycentre
    groups: dict[tuple[int, int, Any], list[Any]] = {}
    for h in td.holes:
        groups.setdefault((int(h.n), int(h.l), None if h.j is None else float(h.j)), []).append(h)
    levels = [EnergyLevel("atom", 0.0, lab(f"{atom} (HF)" if sym else atom, "manybody.hartree_fock", anchor="holes"),
                    column=0)]
    trans = []
    for (n, l, j), hs in groups.items():
        e = -float(hs[0].energy) * _HARTREE_EV                                   # Koopmans: −ε of the hole
        deg = int(sum(int(h.multiplicity) for h in hs))
        seen = _measured(sym, n, l, j)
        text = f"{_hole_name(n, l, j)}⁻¹  {e:.2f} eV" + (f" (measured {seen:.2f})" if seen is not None else "")
        key = f"h{n}{l}" + ("" if j is None else f"j{int(round(2 * j))}")
        levels.append(EnergyLevel(key, e, lab(text, src, anchor="holes"), degeneracy=deg, column=1))
        trans.append(Transition("atom", key, "absorb", role="driver"))
    first = min(lv.energy for lv in levels[1:])
    sch = LevelScheme("holes", tuple(levels), tuple(trans), Axis("energy above the neutral atom", "eV"),
                      title="Koopmans holes: thresholds of the channels", continuum=first,
                      columns=(f"{atom}" if sym else "atom", f"{atom}⁺" if sym else "ion"))
    # the channels by hole and |m| (a spin-orbital channel's m is its particle's orbital m), with the waves kept; a
    # VectorTDCIS (a field of any polarization couples every m) keeps one channel per (l, m, σ, hole): by hole and l
    cols: dict[tuple[int, int, Any, Any], set[int]] = {}
    for ch in td.channels:
        if vector:
            lw, _m, _sigma, ih = ch
            h = td.holes[int(ih)]
            cols.setdefault((int(h.n), int(h.l), None if h.j is None else float(h.j), None), set()).add(int(lw))
            continue
        h = td.holes[int(ch.hole)]
        k = (int(h.n), int(h.l), None if h.j is None else float(h.j), abs(int(ch.m)))
        cols.setdefault(k, set()).update(int(lw) for lw in ch.waves)
    xs: list[float] = []
    ys: list[float] = []
    xo: list[float] = []
    yo: list[float] = []
    ticks = []
    for i, ((n, l, j, m), waves) in enumerate(cols.items()):
        ticks.append((float(i), f"{_hole_name(n, l, j)}⁻¹ " + ("all m" if m is None else f"|m|={m}")))
        for lw in sorted(waves):                     # one photon (linear, Δm = 0) reaches l_hole ± 1 from the hole,
            # with the hole's m: |m| ≤ l_hole
            one = abs(lw - l) == 1 and (m is None or m <= l)
            (xs if one else xo).append(float(i))
            (ys if one else yo).append(float(lw))
    lmax = int(max(ys + yo)) if ys + yo else int(ctx["l_max"])
    n_ch = len(td.channels)
    grid = Plot("channels",
                (Series("scatter", {"x": np.asarray(xo), "y": np.asarray(yo)}, "quiet", src,
                        label=lab("other waves kept (l ≥ |m|)", src, anchor="channels")),
                 Series("scatter", {"x": np.asarray(xs), "y": np.asarray(ys)}, "electron", src,
                        label=lab("reached by one photon (l_hole ± 1, |m| ≤ l_hole)", src, anchor="channels"))),
                Axis("channel (hole, all m)" if vector else "channel (hole, |m|)", ticks=tuple(ticks),
                     limits=(-0.6, len(ticks) - 0.4)),
                Axis("particle l", ticks=tuple((float(l), _L_NAMES[l]) for l in range(lmax + 1)),
                     limits=(-0.6, lmax + 0.6 + 0.9)),
                title=(f"{n_ch} channels: their particle waves" if len(ticks) == n_ch else
                       f"{n_ch} channels in {len(ticks)} columns, by hole{'' if vector else ' and |m|'}: their "
                       f"particle waves"),
                legend=True)
    for (n, l, j), hs in groups.items():
        ctx.computed(f"ε {_hole_name(n, l, j)}", float(hs[0].energy), src, unit="Ha", fmt=".7g",
                     text=f"hole {_hole_name(n, l, j)}⁻¹: ε = {float(hs[0].energy):.7g} Ha")
    splits = []
    if spin_orbital:
        by_nl: dict[tuple[int, int], dict[float, float]] = {}
        for (n, l, j), hs in groups.items():
            by_nl.setdefault((n, l), {})[float(j)] = float(hs[0].energy)
        for (n, l), es in by_nl.items():
            if len(es) == 2:
                # the thresholds −ε: IP(j = l − 1/2) − IP(j = l + 1/2) = ε(l + 1/2) − ε(l − 1/2) > 0
                d = (es[max(es)] - es[min(es)]) * _HARTREE_EV
                splits.append((n, l, d))
                ctx.computed(f"Δ {_nl(n, l)}", d, src, unit="eV", fmt=".4g",
                             text=f"fine structure of {_nl(n, l)}⁻¹: Δ = {d:.4g} eV (the engine's splitting)")
    ctx.computed("dimension", int(td.dim), src)
    info = getattr(hf, "info", {}) or {}
    checks = (verdict_check("Hartree–Fock SCF", "converged" if info.get("converged", True) else "not converged",
                            "function:manybody.hartree_fock", {"converged": "inside", "not converged": "outside"}),)
    names = ", ".join(_hole_name(n, l, j) + "⁻¹" for n, l, j in groups)
    engine = "TDCIS in a field of any polarization (VectorTDCIS)" if vector else "TDCIS"
    desc = (f"{engine} of {atom} on its "
            f"{'Hartree–Fock ground state' if sym or type(hf).__name__ == 'HFAtom' else 'reference'}"
            f": the active {'spin-orbital ' if spin_orbital else ''}holes {names} at their Koopmans energies "
            + ("split by the fine structure about their barycentre " if splits else "")
            + f"(the thresholds of the channels; measured values beside them), and the particle partial waves kept "
              f"in each of the {n_ch} channels up to l = {lmax}, those one photon reaches (l_hole ± 1) marked.")
    gaps = [(-float(hs[0].energy) * _HARTREE_EV - _measured(sym, n, l, j), n, l, j) for (n, l, j), hs in groups.items()
            if _measured(sym, n, l, j) is not None]
    worst = max(gaps, key=lambda t: abs(t[0]), default=None)
    note = (f"; the {_hole_name(worst[1], worst[2], worst[3])}⁻¹ threshold lies {worst[0]:+.1f} eV from the measured "
            f"one" if worst is not None and abs(worst[0]) > 0.5 else "")
    holes_model = ("spin-orbital holes, split by the engine's fine structure Δ about the Koopmans barycentre"
                   if splits else "spin-orbital holes without a fine-structure splitting" if spin_orbital else
                   "singlet holes without spin–orbit splitting")
    return Drawn((sch, grid), "TDCIS: one-particle-one-hole states of the Hartree–Fock ground state; Koopmans holes "
                 f"(no orbital relaxation or correlation; {holes_model}){note}", desc,
                 checks=checks,
                 title="holes and ionization channels", ncols=2)


register_mechanism(MechanismView(
    name="tdcis_channels", area=10, title="holes and ionization channels",
    applies_to=("manybody.TDCIS", "manybody.VectorTDCIS", "manybody.HFAtom", "scenario:target/atom/tdse3d"),
    computes_with=("manybody.hartree_fock", "manybody.TDCIS"),
    builder=f"{_MOD}:tdcis_channels",
    params=(ViewParam("atom", "Ar", choices=("He", "Ne", "Ar", "Kr", "Xe"), symbol="atom",
                      sources=("scenario:target.species",),
                      doc="drawn from an object's own reference (any symbol, an ion or a model potential) when given"),
            ViewParam("holes", None, symbol="holes", doc="active subshells (n, l); the outermost two by default"),
            ViewParam("l_max", 3, bounds=(1, 4), symbol="l_max"),
            ViewParam("r_max", 25.0, unit="bohr", symbol="r_max"),
            ViewParam("order", 8, symbol="FE-DVR order")),
    validity=("function:manybody.hartree_fock", "model:TDCIS with Koopmans holes"),
    equations=(r"$|\Psi\rangle = \alpha_0|\Phi_0\rangle + \sum_{i,a}\alpha_i^a\,\hat c_a^\dagger\hat c_i|\Phi_0\rangle$",
               r"${\rm IP}_i \approx -\varepsilon_i\ \ ({\rm Koopmans})$"),
    anchor="tests/test_viz_mechanisms_anchors.py::test_tdcis_channels_argon_holes", release="2.33.0",
    notebooks=('10.8', '10.9', '10.10'), slow_options={"atom='Ar' on a first call (Hartree–Fock, then cached)": 0.27},
    cold_ms=301.0))


# ---------------------------------------------------------------------------------------------------------------------
# two_centre
# ---------------------------------------------------------------------------------------------------------------------

def two_centre(ctx: Context) -> Drawn:
    R = float(ctx["R"])
    sym = bool(ctx["symmetric"])
    Ip = ctx["Ip"] if ctx.was_given("Ip") else None      # not printed as "Ip = none" before the value it gets
    if Ip is None:                                                     # H2+ at R: the stored value, else its solver
        if R == 2.0:
            Ip = -float(ctx.fn("tdse3d.molecular.H2PLUS_R2")["1s_sigma_g"])
            ctx.computed("Ip", Ip * _HARTREE_EV, "tdse3d.molecular.H2PLUS_R2", unit="eV", fmt=".5g",
                         text=f"Ip = {Ip * _HARTREE_EV:.5g} eV (H2+ 1sσg at R = 2, stored)")
        else:
            st = ctx.call("tdse3d.molecular.molecular_bound_states", [(R / 2, 1.0), (-R / 2, 1.0)], l_max=12,
                          dr=0.05, n_states=1, parity=1)
            Ip = -float(np.asarray(st["energies"], float)[0])
            ctx.computed("Ip", Ip * _HARTREE_EV, "tdse3d.molecular.molecular_bound_states", unit="eV", fmt=".4g",
                         text=f"Ip = {Ip * _HARTREE_EV:.4g} eV (H2+ 1sσg at R = {R:g})")
    Ip = float(Ip)
    omega = float(ctx["omega"])
    E0 = float(ctx.call("utils.intensity_wcm2_to_E0_au", float(ctx["intensity_wcm2"])))
    mol = ctx.call("semiclassical.LCAODiatomic", Ip, R, sym, model=str(ctx["model"]))
    atom = ctx.call("semiclassical.GaussianBound", Ip) if str(ctx["model"]) == "gaussian" else \
        ctx.call("semiclassical.Hydrogenic1s", Ip)
    e_cut = float(ctx.call("semiclassical.cutoff_energy", Ip, E0, omega))
    q_cut = e_cut / omega
    k_cut = float(np.sqrt(2.0 * (e_cut - Ip)))
    k = np.linspace(1e-3, max(1.25 * k_cut, 2.2 * np.pi / R), int(ctx["n_p"]))
    d_mol = np.asarray(ctx.method(mol, "dipole")(k))
    d_at = np.asarray(ctx.method(atom, "dipole")(k))
    ratio = d_mol / d_at
    factor = ratio.real if sym else ratio.imag
    src = "semiclassical.LCAODiatomic.dipole"
    q = (Ip + 0.5 * k**2) / omega
    marks_r = []
    # one cue per quantity, as viz.explain's observable draws them: the three-step cutoff in the driver's colour; the
    # SFA's minimum as a bracket, the zero k R = π read with the two energies the electron may return with, Ω = k²/2
    # (its lower edge, dotted) and Ω = Ip + k²/2 (its upper edge, dashed)
    marks_q = [mark("vline", (q_cut,), f"cutoff H{q_cut:.1f}", "semiclassical.cutoff_energy", anchor="dipole",
                    role="driver", style="solid", value=q_cut)]
    checks = []
    e_min = float(ctx.method(mol, "interference_minimum_energy")())     # σ_g: kR = π; σ_u: kR = 2π
    q_min = e_min / omega
    k_min = float(np.sqrt(2.0 * (e_min - Ip)))
    k_text = "π/R" if sym else "2π/R"
    q_lein = (e_min - Ip) / omega                                      # the same k with Ω = k²/2 (Lein et al. 2002)
    ctx.computed("q_min", q_min, "semiclassical.LCAODiatomic.interference_minimum_energy", fmt=".2f",
                 text=f"predicted minimum: the bracket H{q_lein:.2f} (Ω = k²/2, dotted) to H{q_min:.2f} "
                      f"(Ω = Ip + k²/2, dashed), k = {k_text} = {k_min:.3f} a.u.")
    marks_r.append(mark("point", (k_min, 0.0), f"k = {k_text} = {k_min:.3f}",
                        "semiclassical.LCAODiatomic.interference_minimum_energy", anchor="factor",
                        role="harmonic", style="solid"))
    # the panel is narrow: the edges carry their orders, the parameters say which reading each is, as the
    # explanation's observable labels them in full
    bracket = "k R = π" if sym else "k R = 2π"
    marks_q.append(mark("span", (q_lein, q_min), bracket, "semiclassical.LCAODiatomic.interference_minimum_energy",
                        anchor="dipole", role="quiet"))
    marks_q.append(mark("vline", (q_min,), f"H{q_min:.1f}", "semiclassical.LCAODiatomic.interference_minimum_energy",
                        anchor="dipole", role="harmonic", style="dashed", value=q_min))
    marks_q.append(mark("vline", (q_lein,), f"H{q_lein:.1f}", "semiclassical.LCAODiatomic.interference_minimum_energy",
                        anchor="dipole", role="harmonic", style="dotted", value=q_lein))
    checks.append(check("q_min / q_cutoff", q_min / q_cut, (0.0, 1.0), "function:semiclassical.cutoff_energy"))
    fac = Plot("factor", (curve(k, factor, src, role="harmonic", anchor="factor"),),
               Axis("recombination momentum k", "a.u."),
               Axis("d_mol / d_atom = " + ("cos(kR/2)" if sym else "i sin(kR/2)"), limits=(-1.15, 1.15)),
               marks=tuple(marks_r) + (mark("hline", (0.0,), "", src, anchor="factor", role="quiet",
                                            style="dotted"),),
               title=f"two centres {R:g} bohr apart ({'σ_g' if sym else 'σ_u'}), axis along the field (θ = 0)",
               legend=False)
    floor = 1e-6
    y_mol = np.maximum(np.abs(d_mol) ** 2, floor * float(np.max(np.abs(d_at) ** 2)))
    y_at = np.abs(d_at) ** 2
    dip = [curve(q, y_at, "semiclassical.GaussianBound.dipole" if str(ctx["model"]) == "gaussian" else
                 "semiclassical.Hydrogenic1s.dipole", role="quiet", style="dashed", label="one centre",
                 anchor="dipole"),
           curve(q, y_mol, src, role="harmonic", label="two centres (not normalized)", anchor="dipole")]
    if bool(ctx["spectrum"]):                                   # the slow option: the stationary-phase spectrum
        orders = np.arange(2 * int(np.ceil((Ip / omega + 2) / 2)) + 1, int(q_cut) + 2, 2, dtype=float)
        sp = ctx.call("semiclassical.saddle_point_spectrum", E0, omega, mol, list(orders))
        ok = np.asarray(sp["converged"], bool)
        tot = np.abs(np.asarray(sp["total"])) ** 2 * (orders * omega) ** 4
        top = float(np.max(tot[ok])) if ok.any() else 1.0
        scale = float(np.max(y_mol)) / top
        dip.append(curve(orders[ok], tot[ok] * scale, "semiclassical.saddle_point_spectrum", role="ink",
                         label="stationary-phase spectrum (scaled)", style="dotted", anchor="dipole"))
    # two decades of headroom above the curves for the marks' labels
    y_top = float(max(np.max(y_at), np.max(y_mol))) * 300.0
    y_bot = floor * float(np.max(y_at)) * 0.5
    dipole = Plot("dipole", tuple(dip), Axis("harmonic order q = (Ip + p²/2)/ω", limits=(0.0, 1.3 * q_cut)),
                  Axis("|d(p)|²", scale="log", limits=(y_bot, y_top)), marks=tuple(marks_q),
                  title="the dipole against harmonic order")
    desc = (f"Two-centre interference in an LCAO diatomic (Ip = {Ip * _HARTREE_EV:.2f} eV, R = {R:g} bohr, "
            f"{'σ_g' if sym else 'σ_u'}, its axis along the polarization): the recombination dipole over the one-centre "
            f"dipole against the momentum of the returning electron, and both against the harmonic order at "
            f"ω = {omega:g} a.u., with the predicted spectral minimum as a bracket, from H{q_lein:.1f} if the electron "
            f"returns with Ω = k²/2 to H{q_min:.1f} if with Ω = Ip + k²/2, and the cutoff H{q_cut:.1f} at "
            f"{float(ctx['intensity_wcm2']):.3g} W/cm².")
    return Drawn((fac, dipole), "two-centre LCAO recombination with plane waves in the velocity form at θ = 0, the "
                 "molecular axis along the field (at an angle θ the factor is cos(kR cos θ/2), and the zero moves to "
                 "k R cos θ = π; the view draws θ = 0 only); the dipole is not normalized (the LCAO norm "
                 "2/√(2(1 + S)) is left out), the length form moves the zero to larger k, and where the minimum "
                 "appears depends on the energy the electron returns with (Ω = k²/2 or Ip + k²/2: the bracket)", desc,
                 checks=tuple(checks), title="two-centre interference", ncols=2)


register_mechanism(MechanismView(
    name="two_centre", area=10, title="two-centre interference",
    applies_to=("semiclassical.LCAODiatomic", "scenario:target/molecule/*"),
    computes_with=("tdse3d.molecular.H2PLUS_R2", "tdse3d.molecular.molecular_bound_states",
                   "utils.intensity_wcm2_to_E0_au", "semiclassical.LCAODiatomic", "semiclassical.GaussianBound",
                   "semiclassical.Hydrogenic1s", "semiclassical.cutoff_energy", "semiclassical.LCAODiatomic.dipole",
                   "semiclassical.GaussianBound.dipole", "semiclassical.Hydrogenic1s.dipole",
                   "semiclassical.LCAODiatomic.interference_minimum_energy", "semiclassical.saddle_point_spectrum"),
    builder=f"{_MOD}:two_centre",
    params=(ViewParam("Ip", None, unit="eV", factor=_HARTREE_EV, symbol="Ip", sources=("Ip",),
                      doc="H2+'s 1sσg binding at R when not given (stored at R = 2, else the molecular solver)"),
            ViewParam("R", 2.0, unit="bohr", bounds=(1.4, 3.0), symbol="R", sources=("R", "scenario:target.params.R_bohr")),
            ViewParam("symmetric", True, symbol="σ_g", sources=("symmetric",)),
            ViewParam("model", "gaussian", choices=("gaussian", "hydrogenic"), symbol="bound state",
                      sources=("model",)),
            ViewParam("omega", 0.0285, unit="a.u.", bounds=(0.02, 0.06), symbol="ω",
                      sources=("scenario:driver.omega_au",)),
            ViewParam("intensity_wcm2", 1.0e14, unit="W/cm²", bounds=(0.5e14, 3e14), symbol="I",
                      sources=("scenario:driver.mean_intensity_wcm2",)),
            ViewParam("n_p", 400, symbol="momenta"),
            ViewParam("spectrum", False, symbol="stationary-phase spectrum")),
    validity=("function:semiclassical.cutoff_energy", "model:two-centre LCAO recombination with plane waves"),
    equations=(r"$d_{\rm mol}(k) = d_{1s}(k)\cos(kR/2)\ \ (\sigma_g,\ \theta = 0)$",
               r"$\pi^2/2R^2 \leq \Omega_{\min} \leq I_p + \pi^2/2R^2$"),
    anchor="tests/test_viz_mechanisms_anchors.py::test_two_centre_factor_and_minimum", release="2.33.0",
    notebooks=('10.12', '10.13', '10.15'), slow_options={"spectrum=True (semiclassical.saddle_point_spectrum)": 0.32},
    cold_ms=16.0))


# ---------------------------------------------------------------------------------------------------------------------
# vibronic_surfaces
# ---------------------------------------------------------------------------------------------------------------------

def vibronic_surfaces(ctx: Context) -> Drawn:
    obj = ctx.obj
    if obj is not None and type(obj).__name__ == "VibronicModel":
        model = obj
    else:
        E = np.asarray(ctx["energies"], float)
        w = np.asarray(ctx["omega"], float)
        kt = np.asarray(ctx["tuning"], float)
        lam = float(ctx["coupling"])
        linear = np.zeros((2, 2, 2))
        linear[0] = np.diag(kt)                                         # the tuning mode moves the two states apart
        linear[1] = np.array([[0.0, lam], [lam, 0.0]])                  # the coupling mode mixes them
        model = ctx.call("manybody.VibronicModel", E, w, linear)
    m1, m2 = (int(v) for v in ctx["modes"])
    s1, s2 = (int(v) for v in ctx["states"])
    K = len(model.omega)
    kappa = np.asarray(model.linear, float)

    def role(k: int) -> str:                    # a mode tunes the two states apart, or couples them (its kappa^k)
        tune, mix = abs(kappa[k, s1, s1] - kappa[k, s2, s2]), abs(kappa[k, s1, s2])
        return "" if tune == mix == 0.0 else (" (tuning)" if tune >= mix else " (coupling)")

    r1, r2 = role(m1), role(m2)
    n = int(ctx["n_q"])
    qmax = float(ctx["q_max"])
    q = np.linspace(-qmax, qmax, n)
    n_states = len(model.energies)
    potential = ctx.method(model, "potential")
    pair = n_states > 2
    if pair:
        # the two states' own surfaces, the eigenvalues of W's 2×2 block of the states drawn; the other states'
        # couplings to the pair are left out, and said so
        def adiabatic(qq: np.ndarray) -> np.ndarray:
            Wq = np.asarray(potential(qq), float)
            ev = np.linalg.eigvalsh(Wq[np.ix_([s1, s2], [s1, s2])])
            out = np.zeros(n_states)
            out[s1], out[s2] = ev[0], ev[1]
            return out
    else:
        adiabatic = ctx.method(model, "adiabatic")
    lower = np.empty((n, n))
    upper = np.empty((n, n))
    for i, y in enumerate(q):                                          # rows = the second mode drawn
        for j, x in enumerate(q):
            qq = np.zeros(K)
            qq[m1], qq[m2] = x, y
            ev = np.asarray(adiabatic(qq), float)
            lower[i, j], upper[i, j] = ev[s1], ev[s2]
    gap = (upper - lower) * _HARTREE_EV
    i0, j0 = np.unravel_index(int(np.argmin(gap)), gap.shape)

    def gap_at(v: np.ndarray) -> float:                   # the gap off the grid, from the model itself
        qq = np.zeros(K)
        qq[m1], qq[m2] = float(v[0]), float(v[1])
        ev = np.asarray(adiabatic(qq), float)
        return float(ev[s2] - ev[s1])

    # the cone's tip, started from the grid's smallest gap and kept in the drawn window
    from scipy.optimize import minimize
    step = float(q[1] - q[0])
    x0 = np.array([q[j0], q[i0]], float)
    simplex = np.array([x0, x0 + [step if x0[0] + step <= qmax else -step, 0.0],
                        x0 + [0.0, step if x0[1] + step <= qmax else -step]])
    res = minimize(gap_at, x0, method="Nelder-Mead", bounds=[(-qmax, qmax), (-qmax, qmax)],
                   options={"xatol": 1e-12, "fatol": 1e-16, "maxiter": 4000, "initial_simplex": simplex})
    q1c, q2c = (round(float(v), 9) + 0.0 for v in res.x)             # + 0.0: no "−0.000" for a round-off zero
    g_min = gap_at(res.x) * _HARTREE_EV
    meets = g_min < 1e-6
    at_edge = (not meets) and max(abs(q1c), abs(q2c)) > qmax - 1e-6    # the smallest gap on the window's edge
    # a model of more modes is drawn in a stated 2-D cut: the
    # two modes drawn, the other K − 2 at q = 0; an avoided crossing in the cut may be a seam that passes off it
    cut_note = ("" if K <= 2 else "the other mode at q = 0" if K == 3 else f"the other {K - 2} modes at q = 0")
    src = "manybody.VibronicModel.potential, its 2 × 2 block" if pair else "manybody.VibronicModel.adiabatic"
    ctx.computed("gap at the intersection", g_min, src, unit="eV", fmt=".2g",
                 text=(f"the surfaces meet at q = ({q1c:.3f}, {q2c:.3f}) (gap {g_min:.1g} eV)" if meets else
                       f"smallest gap {g_min:.3g} eV at q = ({q1c:.3f}, {q2c:.3f}), on the edge of the window "
                       f"|q| ≤ {qmax:g}: no crossing in it" if at_edge else
                       f"smallest gap {g_min:.3g} eV at q = ({q1c:.3f}, {q2c:.3f}): an avoided crossing"
                       + (" in this cut (the surfaces may meet off it)" if K > 2 else "")))
    if K > 2:
        ctx.computed("the cut", float(K - 2), "manybody.VibronicModel.adiabatic", fmt=".0f",
                     text=f"a 2-D cut over q{m1 + 1} and q{m2 + 1} of {K} modes: {cut_note}"
                          + (f"; states {s1 + 1} and {s2 + 1} of {n_states}, their 2 × 2 block" if pair else ""))
    gap_title = (f"the gap between the surfaces of states {s1 + 1} and {s2 + 1}" if pair else
                 "the gap between the two surfaces") + (f" ({cut_note})" if K > 2 else "")
    img = Plot("gap", (Series("image", {"x": q, "y": q, "z": gap}, "ink", src, cmap="sequential"),),
               Axis(f"q{m1 + 1}{r1}"), Axis(f"q{m2 + 1}{r2}"), aspect="equal",
               marks=(mark("point", (q1c, q2c), "the intersection" if meets else "smallest gap", src, anchor="gap",
                           role="paper", style="solid"),),
               title=gap_title, colorbar=f"E{s2 + 1} − E{s1 + 1} (eV)", legend=False)
    cut_lo, cut_hi, dia1, dia2 = [], [], [], []
    q = np.unique(np.append(q, q1c))                     # the cut runs through the intersection itself
    for x in q:
        qq = np.zeros(K)
        qq[m1], qq[m2] = x, q2c
        ev = np.asarray(adiabatic(qq), float)
        Wq = np.asarray(potential(qq), float)
        cut_lo.append(ev[s1])
        cut_hi.append(ev[s2])
        dia1.append(Wq[s1, s1])
        dia2.append(Wq[s2, s2])
    ev_ = _HARTREE_EV
    lo, hi, d1, d2 = (np.asarray(v) * ev_ for v in (cut_lo, cut_hi, dia1, dia2))
    surfaces = (curve(q, lo, src, role="ink", label="lower surface", anchor="cut"),
                curve(q, hi, src, role="ink", style="dashed", label="upper surface", anchor="cut"))
    # where no coupling acts along the cut (the coupling mode at 0) the diabatic potentials are the adiabatic
    # surfaces, and would be drawn hidden under them: they are drawn only where the coupling separates them
    apart = float(max(np.max(np.abs(lo - np.minimum(d1, d2))), np.max(np.abs(hi - np.maximum(d1, d2)))))
    mixed = apart > 5e-3 * max(float(np.ptp(np.concatenate([lo, hi]))), 1e-12)
    dia = (curve(q, d1, "manybody.VibronicModel.potential", role="quiet", style="dotted", label="diabatic",
                 anchor="cut"),
           curve(q, d2, "manybody.VibronicModel.potential", role="quiet", style="dotted", anchor="cut")) if mixed \
        else ()
    cut = Plot("cut", dia + surfaces,
               Axis(f"q{m1 + 1}{r1}, at q{m2 + 1} = {q2c:.2f}"), Axis("energy", "eV"),
               marks=(mark("vline", (q1c,), "intersection" if meets else "smallest gap", src, anchor="cut",
                           role="quiet"),),
               title="a cut through the intersection" if meets else "a cut through the smallest gap")
    where = (f"which closes at the conical intersection q = ({q1c:.3f}, {q2c:.3f})" if meets else
             f"which is smallest, {g_min:.3g} eV, on the window's edge at q = ({q1c:.3f}, {q2c:.3f}): no crossing within "
             f"|q| ≤ {qmax:g}" if at_edge else
             f"which narrows to {g_min:.3g} eV at q = ({q1c:.3f}, {q2c:.3f}), an avoided crossing")
    desc = (f"A vibronic-coupling model of {len(model.energies)} states and {K} modes: the gap between the adiabatic "
            + (f"surfaces of states {s1 + 1} and {s2 + 1} (the eigenvalues of their 2 × 2 block)" if pair else
               f"surfaces {s1 + 1} and {s2 + 1}") + f" over modes {m1 + 1}{r1} and {m2 + 1}{r2}"
            + (f" ({cut_note}: a 2-D cut)" if K > 2 else "") + f", {where}, located off the "
            f"grid from the model, and a cut through it"
            + (" with the diabatic potentials." if mixed else
               ", where no coupling acts and the surfaces follow the diabatic potentials."))
    if (K > 2 or at_edge) and not meets:       # the seam may pass off the cut, or outside the window: not decided here
        word = "not in this cut" if K > 2 else "not in the window"
        checks = (verdict_check("the intersection", word, "function:manybody.VibronicModel.adiabatic",
                                {word: "edge"}),)
    else:
        checks = (check("gap at the intersection", g_min, (0.0, 1e-6), "function:manybody.VibronicModel.adiabatic",
                        unit="eV"),)
    model_text = ("quadratic vibronic-coupling model: the adiabatic surfaces are the eigenvalues of W(q)" if not pair
                  else f"quadratic vibronic-coupling model: the surfaces are the eigenvalues of W(q)'s 2 × 2 block of "
                       f"states {s1 + 1} and {s2 + 1}; their coupling to the other {n_states - 2} states is left out") + (
        f"; a 2-D cut over q{m1 + 1} and q{m2 + 1}, {cut_note}" if K > 2 else "")
    return Drawn((img, cut), model_text, desc, checks=checks, title="vibronic surfaces and their intersection",
                 ncols=2)


register_mechanism(MechanismView(
    name="vibronic_surfaces", area=10, title="vibronic surfaces and their intersection",
    applies_to=("manybody.VibronicModel",),
    computes_with=("manybody.VibronicModel", "manybody.VibronicModel.adiabatic", "manybody.VibronicModel.potential"),
    builder=f"{_MOD}:vibronic_surfaces",
    params=(ViewParam("energies", (0.0, 0.0184), unit="eV", factor=_HARTREE_EV, symbol="E_I",
                      sources=("energies",)),
            ViewParam("omega", (0.0037, 0.0030), unit="eV", factor=_HARTREE_EV, symbol="ω_k", sources=("omega",)),
            ViewParam("tuning", (0.0074, -0.0074), unit="eV", factor=_HARTREE_EV, symbol="κ (tuning)"),
            ViewParam("coupling", 0.004, unit="eV", factor=_HARTREE_EV, symbol="λ (coupling)"),
            ViewParam("modes", (0, 1), symbol="modes drawn (0-based)"),
            ViewParam("states", (0, 1), symbol="surfaces (0-based)"),
            ViewParam("q_max", 4.5, symbol="q up to"), ViewParam("n_q", 41, symbol="grid points per mode")),
    validity=("model:quadratic vibronic-coupling model (Köppel, Domcke and Cederbaum 1984)",),
    equations=(r"$W(q) = \sum_k \frac{\omega_k q_k^2}{2} + E + \sum_k \kappa^k q_k + \sum_k \frac{\gamma^k q_k^2}{2}$",
               r"$V_\pm = \frac{W_{11} + W_{22}}{2} \pm \sqrt{\left(\frac{W_{11} - W_{22}}{2}\right)^2 + W_{12}^2}$"),
    anchor="tests/test_viz_mechanisms_anchors.py::test_vibronic_surfaces_two_state_closed_form", release="2.33.0",
    notebooks=("10.14",), cold_ms=89.0))


# ---------------------------------------------------------------------------------------------------------------------
# nondipole_momentum
# ---------------------------------------------------------------------------------------------------------------------

def _ellipticity_of(ctx: Context, pulse: Any) -> float:
    """The ellipticity of a plane-wave pulse from its vector potential: the square root of the ratio of the
    eigenvalues of the second moment of A over the pulse (0 linear, 1 circular)."""
    lo, hi = ctx.method(pulse, "window")()
    t = np.linspace(lo, hi, 2001)
    A = np.real(np.asarray(ctx.method(pulse, "vector_potential")(t)))
    ev = np.linalg.eigvalsh(A.T @ A)
    return float(np.sqrt(max(ev[0], 0.0) / ev[-1])) if ev[-1] > 0 else 0.0


def nondipole_momentum(ctx: Context) -> Drawn:
    obj = ctx.obj
    Ip = float(ctx["Ip"])
    c = float(ctx.fn("strong_field.nondipole.C_LIGHT"))
    if obj is not None and type(obj).__name__ == "PlaneWavePulse":
        pulse = obj
        omega = float(pulse.omega) if hasattr(pulse, "omega") else float(ctx["omega"])
        eps = _ellipticity_of(ctx, pulse)
        if 0.05 < eps < 0.95:
            raise ValueError(f"nondipole_momentum draws linear and circular pulses; this pulse's ellipticity is "
                             f"{eps:.2f}")
        eps = 0.0 if eps <= 0.05 else 1.0
        ctx.computed("ε", eps, "strong_field.nondipole.PlaneWavePulse.vector_potential", fmt=".0f",
                     text=f"ε = {eps:.0f} ({'linear' if eps == 0.0 else 'circular'}, from the pulse's A(t))")
    else:
        omega = float(ctx["omega"])
        eps = float(ctx["ellipticity"])
        E0 = float(ctx.call("utils.intensity_wcm2_to_E0_au", float(ctx["intensity_wcm2"])))
        pulse = ctx.call("strong_field.nondipole.PlaneWavePulse.sin2", E0, omega, float(ctx["n_cycles"]),
                         ellipticity=eps, defined_by="field")
    if eps == 0.0:
        return _nondipole_linear(ctx, pulse, Ip, c, omega)
    A_peak = float(ctx.method(pulse, "peak_vector_potential")())
    F_peak = float(ctx.method(pulse, "peak_field")())                  # |E|: the field's magnitude
    gamma = float(ctx.call("semiclassical.qadk.keldysh_parameter", F_peak, omega, Ip))
    pp = np.linspace(float(ctx["p_from"]) * A_peak, float(ctx["p_to"]) * A_peak, int(ctx["n_perp"]))
    pp = np.unique(np.append(pp, A_peak))                              # the radial peak itself among the samples
    peak = np.array([float(ctx.call("strong_field.nondipole.longitudinal_peak", pulse, [float(x), 0.0], Ip))
                     for x in pp])
    fine = np.linspace(pp[0], pp[-1], 200)
    ridge = np.asarray(ctx.call("strong_field.nondipole.light_front_ridge", fine, Ip), float)
    ridge_at = np.asarray(ctx.call("strong_field.nondipole.light_front_ridge", pp, Ip), float)
    off = Ip / (3.0 * c)
    k_mid = int(np.argmin(np.abs(pp - A_peak)))
    ctx.computed("p_z at |A|", float(peak[k_mid]), "strong_field.nondipole.longitudinal_peak", unit="a.u.",
                 fmt=".5g", text=f"peak p_z = {peak[k_mid]:.5g} a.u. at p⊥ = {pp[k_mid]:.3f} "
                                 f"(ridge {ridge_at[k_mid]:.5g})")
    ctx.computed("γ", gamma, "semiclassical.qadk.keldysh_parameter", fmt=".3f",
                 text=f"γ = {gamma:.3f} (at the peak of |E| = {F_peak:.4g} a.u.)")
    kappa = float(np.sqrt(2.0 * Ip))
    f_k3 = F_peak / kappa**3
    ctx.computed("F/κ³", f_k3, "strong_field.nondipole.PlaneWavePulse", fmt=".3g",
                 text=f"F/κ³ = {f_k3:.3g}: the prefactor puts the maximum about 2F/κ³ = {2 * f_k3:.3g} Ip/3c below the "
                      f"ridge, the nonadiabatic part γ²/30 = {gamma**2 / 30:.2g} Ip/3c")
    src = "strong_field.nondipole.longitudinal_peak"
    p1 = Plot("ridge",
              (curve(fine, ridge * 1e3, "strong_field.nondipole.light_front_ridge", role="quiet", style="dashed",
                     label="light-front ridge", anchor="ridge"),
               Series("scatter", {"x": pp, "y": peak * 1e3}, "electron", src,
                      label=lab("nondipole SFA maximum", src, anchor="ridge"))),
              Axis("transverse momentum p⊥", "a.u."), Axis("p_z along the light", "10⁻³ a.u."),
              marks=(mark("vline", (A_peak,), f"|A| = {A_peak:.3f}", "strong_field.nondipole.PlaneWavePulse",
                          anchor="ridge", role="driver"),),
              title="the photoelectron's push along the light")
    dev = (peak - ridge_at) / off
    p2 = Plot("offset",
              (Series("scatter", {"x": pp, "y": dev}, "electron", src,
                      label=lab("(peak − ridge) / (Ip/3c)", src, anchor="offset")),),
              Axis("transverse momentum p⊥", "a.u."), Axis("deviation in units of Ip/3c"),
              marks=(mark("hline", (0.0,), "the ridge", "strong_field.nondipole.light_front_ridge", anchor="offset",
                          role="quiet"),
                     # the prefactor's shift of the maximum below the ridge near the radial peak
                     mark("hline", (-2.0 * f_k3,), f"−2F/κ³ = {-2.0 * f_k3:.3g}", "strong_field.nondipole.PlaneWavePulse",
                          anchor="offset", role="electron", style="dotted"),
                     mark("vline", (A_peak,), "radial peak", "strong_field.nondipole.PlaneWavePulse", anchor="offset",
                          role="driver")),
              title="beyond the ridge: the prefactor and off-ridge terms", legend=False)
    if bool(ctx["map"]):                                               # the slow option: the distribution itself
        pz = np.linspace(0.0, 2.0 * float(np.max(peak)), 48)
        px = np.linspace(pp[0], pp[-1], 40)
        dist = ctx.call("strong_field.nondipole.momentum_distribution", pulse, px, np.array([0.0]), pz, Ip)
        d = np.asarray(dist["density"] if isinstance(dist, dict) else dist, float)[:, 0, :]
        p1 = Plot(p1.id, (Series("image", {"x": px, "y": pz * 1e3, "z": (d / d.max()).T}, "ink",
                                 "strong_field.nondipole.momentum_distribution", cmap="sequential"),) + p1.series,
                  p1.x, p1.y, marks=p1.marks, title=p1.title, colorbar="d³P/dp³ (normalized)")
    checks = (check("Keldysh γ", gamma, (0.0, 1.0), "function:semiclassical.qadk.keldysh_parameter"),
              check("F/κ³", f_k3, (0.0, 0.1), "model:the ridge holds near |A| while the prefactor's shift 2F/κ³ (Ip/3c) "
                                              "stays small"))
    desc = (f"The photoelectron's longitudinal momentum beyond the dipole approximation for Ip = {Ip * _HARTREE_EV:.2f} "
            f"eV in a circular sin² pulse (ω = {omega:g} a.u., |A| = {A_peak:.3f} a.u., γ = {gamma:.2f}): the maximum "
            f"of the nondipole SFA distribution at {len(pp)} transverse momenta, the radial peak |A| among them, against "
            f"the light-front ridge p⊥²/2c + Ip/3c, which it follows near the radial peak; its offset there comes "
            f"mostly from the prefactor (about −2F/κ³ Ip/3c), and beyond |A| it falls as −(p⊥ − |A|)²/Ip.")
    return Drawn((p1, p2), "nondipole strong-field approximation to first order in 1/c, direct electrons; the ridge is "
                 "the exponent's tunnelling limit: near the radial peak the maximum lies about −(1 + ν)F/(3κc) below it "
                 "(the prefactor), the nonadiabatic part is −γ²/30 Ip/3c, and beyond |A| the off-ridge term "
                 "−(p⊥ − |A|)²/Ip takes over", desc, checks=checks,
                 title="nondipole photoelectron momentum", ncols=2)


def _nondipole_linear(ctx: Context, pulse: Any, Ip: float, c: float, omega: float) -> Drawn:
    """``nondipole_momentum`` for linear light: the longitudinal maximum along the field's direction p_E, against the
    ridge p_E²/2c + Ip/3c, which it meets at p_E = 0 (Klaiber et al. 2013), and the closed forms there."""
    A0 = float(ctx.method(pulse, "peak_vector_potential")())
    F = float(ctx.method(pulse, "peak_field")())
    gamma = float(ctx.call("semiclassical.qadk.keldysh_parameter", F, omega, Ip))
    pe = np.linspace(0.0, float(ctx["pE_to"]) * A0, int(ctx["n_perp"]))
    src = "strong_field.nondipole.longitudinal_peak"
    peak = np.array([float(ctx.call(src, pulse, [float(x), 0.0], Ip)) for x in pe])
    fine = np.linspace(pe[0], pe[-1], 200)
    ridge = np.asarray(ctx.call("strong_field.nondipole.light_front_ridge", fine, Ip), float)
    ridge_at = np.asarray(ctx.call("strong_field.nondipole.light_front_ridge", pe, Ip), float)
    off = Ip / (3.0 * c)
    # the monochromatic closed forms at p_E = 0: the exponent's maximum (Ip/3c)(1 − 2γ²/15 + …) and the prefactor's
    # shift −2(1 + ν)F/κ³ Ip/3c, its leading term in the tunnelling limit
    expo = float(ctx.call("strong_field.nondipole.linear_offset_exponent", A0, Ip, c))
    pref = float(ctx.call("strong_field.nondipole.prefactor_shift", Ip, F, c))
    closed = (expo + pref - off) / off
    dev = (peak - ridge_at) / off
    ctx.computed("p_z at p_E = 0", float(peak[0]), src, unit="a.u.", fmt=".5g",
                 text=f"peak p_z = {peak[0]:.5g} a.u. at p_E = 0 (the ridge's Ip/3c = {off:.5g})")
    ctx.computed("γ", gamma, "semiclassical.qadk.keldysh_parameter", fmt=".3f",
                 text=f"γ = {gamma:.3f} (at the peak field {F:.4g} a.u.)")
    ctx.computed("closed forms at p_E = 0", closed, "strong_field.nondipole.linear_offset_exponent", fmt=".3f",
                 text=f"closed forms at p_E = 0: {closed:+.3f} Ip/3c (the exponent {(expo - off) / off:+.3f}, the "
                      f"prefactor {pref / off:+.3f}; monochromatic); the SFA maximum {dev[0]:+.3f}")
    kappa = float(np.sqrt(2.0 * Ip))
    f_k3 = F / kappa**3
    p1 = Plot("ridge",
              (curve(fine, ridge * 1e3, "strong_field.nondipole.light_front_ridge", role="quiet", style="dashed",
                     label="light-front ridge", anchor="ridge"),
               Series("scatter", {"x": pe, "y": peak * 1e3}, "electron", src,
                      label=lab("nondipole SFA maximum", src, anchor="ridge"))),
              Axis("momentum along the field p_E", "a.u."), Axis("p_z along the light", "10⁻³ a.u."),
              marks=(mark("point", (0.0, off * 1e3), "Ip/3c", "strong_field.nondipole.light_front_ridge",
                          anchor="ridge", role="quiet"),),
              title="the photoelectron's push along the light")
    p2 = Plot("offset",
              (Series("scatter", {"x": pe, "y": dev}, "electron", src,
                      label=lab("(peak − ridge) / (Ip/3c)", src, anchor="offset")),),
              Axis("momentum along the field p_E", "a.u."), Axis("deviation in units of Ip/3c"),
              marks=(mark("hline", (0.0,), "the ridge", "strong_field.nondipole.light_front_ridge", anchor="offset",
                          role="quiet"),
                     mark("point", (0.0, closed), "closed forms", "strong_field.nondipole.linear_offset_exponent",
                          anchor="offset", role="driver")),
              title="the offset from the ridge", legend=False)
    if bool(ctx["map"]):                                               # the slow option: the distribution itself
        pz = np.linspace(0.0, 2.0 * float(np.max(peak)), 48)
        px = np.linspace(pe[0], pe[-1], 40)
        dist = ctx.call("strong_field.nondipole.momentum_distribution", pulse, px, np.array([0.0]), pz, Ip)
        d = np.asarray(dist["density"] if isinstance(dist, dict) else dist, float)[:, 0, :]
        p1 = Plot(p1.id, (Series("image", {"x": px, "y": pz * 1e3, "z": (d / d.max()).T}, "ink",
                                 "strong_field.nondipole.momentum_distribution", cmap="sequential"),) + p1.series,
                  p1.x, p1.y, marks=p1.marks, title=p1.title, colorbar="d³P/dp³ (normalized)")
    checks = (check("Keldysh γ", gamma, (0.0, 1.0), "function:semiclassical.qadk.keldysh_parameter"),
              check("F/κ³", f_k3, (0.0, 0.1), "model:the ridge holds near p_E = 0 while the prefactor's shift 2F/κ³ "
                                              "(Ip/3c) stays small"))
    desc = (f"The photoelectron's longitudinal momentum beyond the dipole approximation for Ip = {Ip * _HARTREE_EV:.2f} "
            f"eV in a linear sin² pulse (ω = {omega:g} a.u., A0 = {A0:.3f} a.u., γ = {gamma:.2f}): the maximum of the "
            f"nondipole SFA distribution at {len(pe)} momenta along the field, against the light-front ridge "
            f"p_E²/2c + Ip/3c, which it meets at p_E = 0 {dev[0]:+.3f} Ip/3c off (the monochromatic closed forms give "
            f"{closed:+.3f}: the exponent's maximum {(expo - off) / off:+.3f}, whose leading term in γ² is −2γ²/15 = "
            f"{-2.0 * gamma ** 2 / 15.0:+.3f}, and the prefactor's {pref / off:+.3f}, its leading term −2(1 + ν)F/κ³); "
            f"electrons with p_E ≠ 0 are born off the field's crest, and their maximum falls further below the ridge.")
    return Drawn((p1, p2), "nondipole strong-field approximation to first order in 1/c, direct electrons, linear "
                 "light; the ridge is the exponent's tunnelling limit: at p_E = 0 the exponent's maximum is "
                 "(Ip/3c)(1 − 2γ²/15 + …) and the prefactor moves it by about −2(1 + ν)F/κ³ Ip/3c (monochromatic closed "
                 "forms); the distribution's mean, the photon-momentum share, is not drawn "
                 "(strong_field.nondipole.sfa_photon_momentum_share)", desc, checks=checks,
                 title="nondipole photoelectron momentum, linear light", ncols=2)


register_mechanism(MechanismView(
    name="nondipole_momentum", area=10, title="nondipole photoelectron momentum",
    applies_to=("strong_field.nondipole.PlaneWavePulse",),
    computes_with=("strong_field.nondipole.C_LIGHT", "utils.intensity_wcm2_to_E0_au",
                   "strong_field.nondipole.PlaneWavePulse.sin2", "strong_field.nondipole.PlaneWavePulse",
                   "strong_field.nondipole.PlaneWavePulse.peak_vector_potential",
                   "strong_field.nondipole.PlaneWavePulse.peak_field", "semiclassical.qadk.keldysh_parameter",
                   "strong_field.nondipole.longitudinal_peak",
                   "strong_field.nondipole.light_front_ridge", "strong_field.nondipole.momentum_distribution",
                   "strong_field.nondipole.linear_offset_exponent", "strong_field.nondipole.prefactor_shift",
                   "strong_field.nondipole.PlaneWavePulse.window", "strong_field.nondipole.PlaneWavePulse.vector_potential"),
    builder=f"{_MOD}:nondipole_momentum",
    params=(ViewParam("Ip", 0.5, unit="eV", factor=_HARTREE_EV, bounds=(0.4, 0.9), symbol="Ip"),
            ViewParam("omega", 0.0228, unit="a.u.", bounds=(0.015, 0.06), symbol="ω",
                      doc="2000 nm: hydrogen at 2×10¹⁴ W/cm² (circular, |E| = 0.053 a.u.) tunnels, γ = 0.43"),
            ViewParam("intensity_wcm2", 2.0e14, unit="W/cm²", bounds=(0.5e14, 3e14), symbol="I"),
            ViewParam("n_cycles", 6, bounds=(4, 10), symbol="cycles",
                      doc="an integer: the field-defined sin² pulse then ends with A = 0"),
            ViewParam("ellipticity", 1.0, choices=(1.0, 0.0), symbol="ε",
                      doc="1: circular light, 0: linear"),
            ViewParam("n_perp", 8, symbol="transverse momenta"),
            ViewParam("p_from", 0.6, symbol="p⊥ from (× |A|)"), ViewParam("p_to", 1.4, symbol="p⊥ to (× |A|)"),
            ViewParam("pE_to", 1.0, symbol="p_E to (× A0)", doc="linear light: the momenta along the field, 0 to this"),
            ViewParam("map", False, symbol="distribution map")),
    validity=("function:semiclassical.qadk.keldysh_parameter",
              "model:nondipole SFA to first order in 1/c; the ridge holds near the radial peak"),
    equations=(r"$p_z^{\rm ridge} = \frac{p_\perp^2}{2c} + \frac{I_p}{3c}$",
               r"$\gamma = \omega\sqrt{2I_p}/F$"),
    anchor="tests/test_viz_mechanisms_anchors.py::test_nondipole_momentum_peak_near_the_ridge", release="2.33.0",
    notebooks=("10.6",), slow_options={"map=True (strong_field.nondipole.momentum_distribution)": 0.45},
    cold_ms=60.0))


# ---------------------------------------------------------------------------------------------------------------------
# hf_orbitals
# ---------------------------------------------------------------------------------------------------------------------

def hf_orbitals(ctx: Context) -> Drawn:
    obj = ctx.obj
    if obj is not None and type(obj).__name__ == "HFAtom":
        hf = obj
        atom = _atom_name(hf)[0]                       # the object's symbol, or "Z = …" for an ion
    else:
        atom = str(ctx["atom"])
        hf = _hf(ctx, atom, float(ctx["r_max"]), int(ctx["order"]))
    summ = ctx.method(hf, "summary")()
    r = np.asarray(hf.r, float)
    radial = ctx.method(hf, "radial_function")
    keep = (r >= float(ctx["r_from"])) & (r <= float(ctx["r_to"]))
    src = "manybody.HFAtom.radial_function"
    curves = []
    names, binding = [], []
    conf = [tuple(nl) for nl in hf.configuration]
    valence = conf[-1]
    many = len(conf) > 5                      # Kr and Xe: the orbitals across the figure's width,
    by_l: dict[int, list[str]] = {}           # the core ones in the legend by l, their energies in the panel below
    for n, l in conf:
        if (n, l) != valence:
            by_l.setdefault(l, []).append(_nl(n, l))
    # the measured ionization energies beside Koopmans' −ε
    sym = atom if atom in _MEASURED_EV else ""
    seen_ev = {(n, l): _measured(sym, n, l, None) for n, l in conf} if sym else {}
    for n, l in conf:
        P = np.asarray(radial(n, l), float)
        eps = float(hf.energies[(n, l)])
        occ = 2 * (2 * l + 1)
        if not many or (n, l) == valence:
            text = f"{_nl(n, l)}  ε = {eps:.4g} Ha, {occ} e⁻" + (" (valence)" if many else "")
            if len(conf) == 1 and seen_ev.get((n, l)) is not None:
                text += f"; −ε = {-eps * _HARTREE_EV:.2f} eV, measured Ip {seen_ev[(n, l)]:.2f} eV"
        elif by_l[l][0] == _nl(n, l):
            text = f"{_L_NAMES[l]}: {' '.join(by_l[l])}"
        else:
            text = None
        curves.append(curve(r[keep], P[keep], src, role="electron" if (n, l) == valence else "quiet",
                            style=_L_STYLE[l % 4], label=text, anchor="radial"))
        names.append(_nl(n, l))
        binding.append(-eps)
    orb = Plot("radial", tuple(curves), Axis("r", "bohr", scale="log"), Axis("P_nl(r)"),
               marks=(mark("hline", (0.0,), "", src, anchor="radial", role="quiet", style="dotted"),),
               title=f"Hartree–Fock orbitals of {atom}", span=2 if many else 1)
    x = np.arange(len(names), dtype=float)
    meas = [(float(i), float(seen_ev[nl]) / _HARTREE_EV) for i, nl in enumerate(conf) if seen_ev.get(nl) is not None]
    meas_series = (Series("scatter", {"x": np.array([m[0] for m in meas]), "y": np.array([m[1] for m in meas])},
                          "quiet", "the measured ionization energies (NIST ASD)",
                          label=lab("measured Ip (NIST)", "the measured ionization energies (NIST ASD)",
                                    anchor="energies"), style="dashed"),) if meas else ()   # open markers
    for i, v in meas:
        ctx.computed(f"measured Ip of {names[int(i)]}", v * _HARTREE_EV, "the measured ionization energies (NIST ASD)",
                     unit="eV", fmt=".4g",
                     text=f"{names[int(i)]}: Koopmans −ε = {binding[int(i)] * _HARTREE_EV:.2f} eV, measured "
                          f"{v * _HARTREE_EV:.2f} eV")
    lev = Plot("energies",
               (Series("scatter", {"x": x, "y": np.asarray(binding)}, "electron", "manybody.HFAtom.summary",
                       label=lab("−ε (this grid)", "manybody.HFAtom.summary", anchor="energies")),) + meas_series,
               Axis("orbital", ticks=tuple((float(i), nm) for i, nm in enumerate(names)),
                    limits=(-0.6, len(names) - 0.4)),
               Axis("binding −ε", "Ha", scale="log"), title="orbital energies", legend=bool(meas),
               span=2 if many else 1)
    E = float(summ["E"])
    vir = float(summ["virial_ratio"])
    ctx.computed("E", E, "manybody.HFAtom.summary", unit="Ha", fmt=".10g")
    ctx.computed("virial ratio", vir, "manybody.HFAtom.summary", fmt=".8f")

    def residual(name: str, value: float, floor: float, bound: float, unit: str = "") -> Check:
        # a residual below ``floor`` is set by where the self-consistent iteration stops and by the round-off of the
        # machine (xenon: -6.5e-10 hartree on one processor, -2.2e-9 on another): the figure states its bound
        if abs(value) < floor:
            word = f"0 within {floor:.0e}".replace("e-0", "e-") + (f" {unit}" if unit else "")
            return verdict_check(name, word, "function:manybody.HFAtom.summary", {word: "inside"})
        return check(name, value, (-bound, bound), "function:manybody.HFAtom.summary")
    checks = [residual("virial ratio − 2", vir - 2.0, 1e-8, 1e-6),
              verdict_check("SCF", "converged" if summ.get("converged", True) else "not converged",
                            "function:manybody.hartree_fock", {"converged": "inside", "not converged": "outside"})]
    if summ.get("E_error") is not None:
        err = float(summ["E_error"])
        ctx.computed("E − E(Saito)", err, "manybody.HFAtom.summary", unit="Ha", fmt=".2g",
                     text="E − E(Saito): within 1e-8 Ha" if abs(err) < 1e-8 else None)
        checks.append(residual("E − E(Saito 2009)", err, 1e-8, 1e-8, "Ha"))
    what = ("the radial orbitals P_nl(r) with their energies and occupations, and the binding energies of the "
            "orbitals" if len(names) > 1 else
            f"its radial orbital P_{names[0]}(r) with its energy and occupation")
    desc = (f"The closed-shell Hartree–Fock ground state of {atom} on its FE-DVR grid ({len(r)} points): {what}; "
            f"total energy {E:.8f} Ha, virial ratio {vir:.7f}"
            + (" (Saito's reference energy is given to 10⁻⁹ Ha)" if summ.get("E_error") is not None else "") + ".")
    panels = (orb, lev) if len(names) > 1 else (orb,)                  # one orbital: its energy is in the legend
    return Drawn(panels, "closed-shell Hartree–Fock on the FE-DVR grid (self-consistent field, DIIS)", desc,
                 checks=tuple(checks), title="Hartree–Fock orbitals", ncols=2 if many else len(panels))


register_mechanism(MechanismView(
    name="hf_orbitals", area=10, title="Hartree–Fock orbitals",
    applies_to=("manybody.HFAtom", "scenario:target/atom/tdse3d"),
    computes_with=("manybody.hartree_fock", "manybody.HFAtom.summary", "manybody.HFAtom.radial_function"),
    builder=f"{_MOD}:hf_orbitals",
    params=(ViewParam("atom", "He", choices=("He", "Be", "Ne", "Mg", "Ar", "Ca", "Kr", "Sr", "Xe"), symbol="atom",
                      sources=("scenario:target.species",),
                      doc="a closed-shell atom; an HFAtom draws its own (any symbol, or an ion's Z)"),
            ViewParam("r_max", 25.0, unit="bohr", symbol="r_max"),
            ViewParam("order", 8, symbol="FE-DVR order"),
            ViewParam("r_from", 0.01, unit="bohr", symbol="drawn from"),
            ViewParam("r_to", 12.0, unit="bohr", symbol="drawn to")),
    validity=("function:manybody.HFAtom.summary", "function:manybody.hartree_fock"),
    equations=(r"$\hat F\,\phi_{nl} = \varepsilon_{nl}\,\phi_{nl},\quad \hat F = \hat h + \hat J - \hat K$",
               r"$-V/T = 2$"),
    anchor="tests/test_viz_mechanisms_anchors.py::test_hf_orbitals_saito_and_virial", release="2.33.0",
    notebooks=('10.4', '10.7', '10.11'), slow_options={"atom='Ne' (first call, then cached)": 0.19,
                                       "atom='Ar' (first call, then cached)": 0.27},
    cold_ms=67.0))
