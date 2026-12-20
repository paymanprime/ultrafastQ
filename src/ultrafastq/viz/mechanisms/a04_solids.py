# SPDX-License-Identifier: MIT
"""Area 4, solids and quantum materials: bands along the driven path, the Brillouin zone, lattices and their topology, a
Hubbard chain's doublons, exciton levels, harmonic selection rules and dielectric functions."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from ..scene import Axis, Check, Edge, Graph, Node, Plot, Series
from .panels import curve, lab, mark
from .registry import MechanismView, ViewParam, register_mechanism
from .resolve import Context, Drawn
from .validity import check, deviation_check, verdict_check

_MOD = "ultrafastq.viz.mechanisms.a04_solids"
_HARTREE_EV = 27.211386245988
_AU_FS = 2.4188843265857e-2
_ROLES = ("quantum", "driver", "electron", "harmonic", "field2", "optic")


def _material_model(ctx: Context) -> tuple[Any, str, Any]:
    """The tight-binding (or band) model drawn, its name and the material (or None)."""
    obj = ctx.obj
    if obj is None:
        mat = ctx.call("solids.material", str(ctx["material"]))
        return mat.model, mat.name, mat
    name = type(obj).__name__
    if name == "Material":
        if obj.model is None and getattr(obj, "band_model", None) is None:
            from ..adapters import NotDrawable
            raise NotDrawable(f"the material {obj.name!r} has no band model: its dielectric function is drawn by "
                              f"viz.mechanism(material, 'dielectric')")
        return (obj.model if obj.model is not None else obj.band_model), obj.name, obj
    return obj, getattr(obj, "name", name), None


# ---------------------------------------------------------------------------------------------------------------------
# band_transitions
# ---------------------------------------------------------------------------------------------------------------------

def _energy_text(e_ev: float) -> str:
    """An energy as printed on a drawing: in meV below 0.1 eV."""
    e = float(e_ev)
    return f"{1e3 * e:.3g} meV" if abs(e) < 0.1 else f"{e:.3g} eV"


def _computed_energy(ctx: Context, symbol: str, e_ev: float, source: str) -> None:
    """A computed energy, printed in meV below 0.1 eV and in eV otherwise."""
    small = abs(float(e_ev)) < 0.1
    ctx.computed(symbol, float(e_ev) * (1e3 if small else 1.0), source, unit="meV" if small else "eV")



def band_transitions(ctx: Context) -> Drawn:
    obj = ctx.obj
    E0, omega, ncyc = float(ctx["E0"]), float(ctx["omega"]), float(ctx["n_cycles"])
    field = ctx.call("strong_field.photoelectron_spectra.sin2_field", E0, omega, ncyc)
    t = np.linspace(0.0, ncyc * 2 * np.pi / omega, int(ctx["n_t"]))
    Et = np.asarray(field(t), float)
    if obj is not None and type(obj).__name__ == "BlochSolid":
        path = ctx.call("solids.driven_path", 0.0, Et, t)
        j = np.asarray(ctx.method(obj, "current")(t, Et), float)
        k = np.asarray(path["k"], float)[:, 0]
        p1 = Plot("k", (curve(t * _AU_FS, k * float(obj.lattice_a) / np.pi, "solids.driven_path", role="electron",
                              anchor="k"),), Axis("t (fs)"), Axis("k(t) a/π"), title="the driven crystal momentum")
        p2 = Plot("j", (curve(t * _AU_FS, j, "media.BlochSolid.current", role="harmonic", anchor="j"),),
                  Axis("t (fs)"), Axis("intraband current (a.u.)"), title="the Bloch current −v(k₀ + A)")
        return Drawn((p1, p2), "a cosine band, intraband current only (no interband transitions)",
                     f"A tight-binding solid (a = {float(obj.lattice_a):g} bohr) driven by a {ncyc:g}-cycle sin² pulse "
                     f"of E0 = {E0:g} a.u.: the crystal momentum k(t) = k₀ + A(t) and the intraband current.",
                     status="inside", title="a Bloch solid driven by a pulse")
    model, name, mat = _material_model(ctx)
    mname = type(model).__name__
    panels: list[Any] = []
    if mname == "Supercell":
        H0 = np.asarray(model.H0, float if np.isrealobj(model.H0) else complex)
        ctx.use("solids.Supercell.H0")
        idx = np.arange(H0.shape[0], dtype=float)
        panels.append(Plot("hamiltonian", (Series("image", {"x": idx, "y": idx, "z": np.real(H0) * _HARTREE_EV}, "ink",
                                                  "solids.Supercell.H0", cmap="diverging", norm="symmetric"),),
                           Axis("site"), Axis("site"), aspect="equal", colorbar="H (eV)",
                           title=f"the supercell Hamiltonian: {model.n_sites} sites, twist {np.round(model.twist, 3)}"))
        model, name, mat = model.model, getattr(model.model, "name", "the parent model"), None
        mname = type(model).__name__
    if mname in ("TightBinding", "BandShifted"):
        hp = ctx.call("solids.high_symmetry_path", model, n_points=int(ctx["n_path"]))
        E = np.asarray(ctx.method(model, "bands")(hp["k"])[0], float) * _HARTREE_EV
        d = np.asarray(hp["distance"], float)
        nb = E.shape[1]
        nocc = int(getattr(mat, "n_occupied", 0) or max(nb // 2, 1)) if mat is not None else max(nb // 2, 1)
        series = tuple(curve(d, E[:, b], "solids.TightBinding.bands", role="electron" if b >= nocc else "ink",
                             anchor="bands") for b in range(nb))
        ticks = tuple((float(p), str(lbl)) for p, lbl in zip(hp["ticks"], hp["labels"]))
        gaps = E[:, nocc] - E[:, nocc - 1] if nb > nocc else np.zeros_like(d)
        gi = int(np.argmin(gaps))
        _computed_energy(ctx, "smallest model gap on the path", float(gaps[gi]), "solids.TightBinding.bands")
        panels.append(Plot("bands", series, Axis("k along the path", ticks=ticks, limits=(float(d[0]), float(d[-1]))),
                           Axis("energy", "eV"),
                           marks=(mark("arrow", (float(d[gi]), float(E[gi, nocc - 1]), float(d[gi]),
                                                 float(E[gi, nocc])), f"model gap {_energy_text(gaps[gi])}",
                                       "solids.TightBinding.bands", anchor="bands", role="quiet"),),
                           title=f"bands of {name} ({hp['lattice']})"))
        pts = dict(hp["points"])
        start = "K" if "K" in pts else ("X" if "X" in pts else "Γ")
        k0 = np.asarray(pts[start], float)
        direction = np.asarray(getattr(mat, "direction", None) or np.eye(k0.size)[0], float)
        direction = direction / max(float(np.linalg.norm(direction)), 1e-300)
        path = ctx.call("solids.driven_path", k0, Et[:, None] * direction[None, :k0.size], t)
        kt = np.asarray(path["k"], float)
        Ek = np.asarray(ctx.method(model, "bands")(kt)[0], float) * _HARTREE_EV
        if k0.size == 2:
            bz = ctx.call("solids.brillouin_zone", model)
            v = np.asarray(bz["vertices"], float)
            vv = np.vstack([v, v[:1]])
            zone = Series("segments", {"x0": vv[:-1, 0], "y0": vv[:-1, 1], "x1": vv[1:, 0], "y1": vv[1:, 1]}, "quiet",
                          "solids.brillouin_zone")
            hk = np.asarray(hp["k"], float)
            panels.append(Plot("zone", (zone, curve(hk[:, 0], hk[:, 1], "solids.high_symmetry_path", role="quiet",
                                                    style="dashed", anchor="zone"),
                                        curve(kt[:, 0], kt[:, 1], "solids.driven_path", role="electron",
                                              label=f"k(t) from {start}", anchor="zone")),
                               Axis("k_x (1/bohr)"), Axis("k_y (1/bohr)"), aspect="equal",
                               marks=tuple(mark("point", (float(p[0]), float(p[1])), str(lbl),
                                                "solids.high_symmetry_path", anchor="zone", role="ink")
                                           for lbl, p in pts.items()),
                               title="the zone and the driven path"))
        tr = Ek[:, nocc] - Ek[:, nocc - 1] if Ek.shape[1] > nocc else Ek[:, 0]
        panels.append(Plot("transition", (curve(t * _AU_FS, tr, "solids.TightBinding.bands", role="harmonic",
                                                label="E_c − E_v along k(t)", anchor="transition"),),
                           Axis("t (fs)"), Axis("transition energy (eV)"),
                           marks=(mark("hline", (float(gaps[gi]),), f"model gap {_energy_text(gaps[gi])}",
                                       "solids.TightBinding.bands", anchor="transition", role="quiet"),),
                           title=f"the transition energy along the driven path (E0 = {E0:.3g} a.u.)", span=2))
        model_text = ("tight-binding bands (their gap is the model's, not the material's measured gap), field-free "
                      "drift k(t) = k₀ + A(t), A = −∫E dt (no recombination drawn)")
    elif mname == "BandModel":
        kq = np.asarray(model.k, float)
        e, _, _ = ctx.method(model, "at")(kq)
        e = np.asarray(e, float) * _HARTREE_EV
        nb = e.shape[1]
        nocc = int(getattr(model, "n_occupied", 0) or (getattr(mat, "n_occupied", 0) if mat is not None else 0)
                   or max(nb // 2, 1))
        gaps = e[:, nocc] - e[:, nocc - 1] if nb > nocc else np.zeros(kq.size)
        gi = int(np.argmin(gaps))
        _computed_energy(ctx, "smallest model gap", float(gaps[gi]), "solids.BandModel.at")
        panels.append(Plot("bands", tuple(curve(kq.ravel(), e[:, b], "solids.BandModel.at",
                                                role="electron" if b >= nocc else "ink", anchor="bands")
                                          for b in range(nb)),
                           Axis("k (1/bohr)"), Axis("energy", "eV"),
                           marks=(mark("arrow", (float(kq[gi]), float(e[gi, nocc - 1]), float(kq[gi]),
                                                 float(e[gi, nocc])), f"model gap {_energy_text(gaps[gi])}",
                                       "solids.BandModel.at", anchor="bands", role="quiet"),),
                           title=f"bands of {name}"))
        # the electron driven from the band edge, k(t) = k₀ + A(t), on the band model's periodic table
        path = ctx.call("solids.driven_path", np.array([float(kq[gi])]), Et, t)
        kt = np.asarray(path["k"], float)[:, 0]
        Ek = np.asarray(ctx.method(model, "at")(kt)[0], float) * _HARTREE_EV
        tr = Ek[:, nocc] - Ek[:, nocc - 1] if Ek.shape[1] > nocc else Ek[:, 0]
        panels.append(Plot("transition", (curve(t * _AU_FS, tr, "solids.BandModel.at", role="harmonic",
                                                label="E_c − E_v along k(t)", anchor="transition"),),
                           Axis("t (fs)"), Axis("transition energy (eV)"),
                           marks=(mark("hline", (float(gaps[gi]),), f"model gap {_energy_text(gaps[gi])}",
                                       "solids.BandModel.at", anchor="transition", role="quiet"),),
                           title=f"the transition energy along the driven path (E0 = {E0:.3g} a.u.)", span=2))
        model_text = ("the band model's tabulated bands (their gap is the model's), field-free drift k(t) = k₀ + A(t) "
                      "from the band edge, A = −∫E dt (no recombination drawn)")
    elif mname == "ParabolicTwoBand":
        kk = np.linspace(-float(ctx["k_max"]), float(ctx["k_max"]), 201)
        kv = np.zeros((kk.size, int(model.dim)))
        kv[:, 0] = kk
        E = np.asarray(ctx.method(model, "bands")(kv)[0], float) * _HARTREE_EV
        panels.append(Plot("bands", tuple(curve(kk, E[:, b], "solids.ParabolicTwoBand.bands",
                                                role="electron" if b else "ink", anchor="bands")
                                          for b in range(E.shape[1])),
                           Axis("k_x (1/bohr)"), Axis("energy", "eV"), title="a parabolic two-band semiconductor"))
        model_text = "parabolic bands"
    else:
        from ..adapters import NotDrawable
        raise NotDrawable(f"band_transitions draws tight-binding models, band models and parabolic two-band models, "
                          f"not a {mname}")
    # the zone is named only where it is drawn
    has_zone = any(getattr(pl, "id", "") == "zone" for pl in panels)
    pulse = f"a {ncyc:g}-cycle pulse (E0 = {E0:g} a.u., ω = {omega:g} a.u.)"
    if len(panels) <= 1:
        desc = f"The bands of {name}."
    elif has_zone:
        desc = (f"The bands of {name} along its high-symmetry path, the zone with the path of an electron driven "
                f"from a band edge by {pulse}, and the transition energy along that path.")
    else:
        desc = (f"The bands of {name} along its high-symmetry path, and the transition energy along the path of an "
                f"electron driven from a band edge by {pulse}.")
    return Drawn(tuple(panels), model_text, desc, status="inside", title=f"bands of {name} along the driven path")


register_mechanism(MechanismView(
    name="band_transitions", area=4, title="bands along the driven path",
    applies_to=("solids.Material", "solids.TightBinding", "solids.BandModel", "solids.ParabolicTwoBand",
                "solids.Supercell", "solids.BandShifted", "media.BlochSolid"),
    computes_with=("solids.material", "solids.high_symmetry_path", "solids.brillouin_zone", "solids.driven_path",
                   "solids.TightBinding.bands", "solids.BandModel.at", "solids.ParabolicTwoBand.bands",
                   "solids.Supercell.H0", "solids.BandShifted.bands", "media.BlochSolid.current",
                   "strong_field.photoelectron_spectra.sin2_field"),
    builder=f"{_MOD}:band_transitions",
    params=(ViewParam("material", "hBN", choices=("hBN", "graphene", "MoS2", "Si:sp3s*", "rice-mele")),
            ViewParam("E0", 0.005, unit="a.u.", bounds=(0.001, 0.01), symbol="E0"),
            ViewParam("omega", 0.014, unit="a.u.", bounds=(0.01, 0.03), symbol="ω"),
            ViewParam("n_cycles", 4.0, symbol="cycles"), ViewParam("n_t", 400, symbol="n_t"),
            ViewParam("n_path", 200, symbol="path points"), ViewParam("k_max", 0.5, symbol="k_max")),
    validity=("model:tight-binding bands, field-free drift", "function:solids.driven_path"),
    anchor="tests/test_viz_mechanisms_anchors.py::test_band_transitions_hbn_gap", notebooks=('0.8', '4.1', '4.2', '4.3', '4.4', '4.5', '4.7', '4.12'), cold_ms=14.0))


# ---------------------------------------------------------------------------------------------------------------------
# brillouin_zone
# ---------------------------------------------------------------------------------------------------------------------

def brillouin_zone(ctx: Context) -> Drawn:
    obj = ctx.obj
    grid_k = None
    if obj is not None and type(obj).__name__ == "WannierGrid":
        k = np.asarray(obj.k, float)
        R = np.asarray(obj.vectors, float)
        ctx.use("solids.WannierGrid.k")
        ctx.use("solids.WannierGrid.vectors")
        Rs = R.reshape(-1, R.shape[-1]) if R.ndim > 2 else R
        p1 = Plot("k", (Series("scatter", {"x": k[:, 0], "y": k[:, 1] if k.shape[1] > 1 else np.zeros(len(k))},
                               "electron", "solids.WannierGrid.k"),),
                  Axis("k_x (1/bohr)"), Axis("k_y (1/bohr)"), aspect="equal",
                  title=f"the Monkhorst–Pack grid: {k.shape[0]} points")
        p2 = Plot("R", (Series("scatter", {"x": Rs[:, 0], "y": Rs[:, 1] if Rs.shape[1] > 1 else np.zeros(len(Rs))},
                               "ink", "solids.WannierGrid.vectors"),),
                  Axis("x (bohr)"), Axis("y (bohr)"), aspect="equal",
                  title="its Born–von Karman supercell: minimum-image separations")
        return Drawn((p1, p2), "the grid as built (minimum-image convention)",
                     f"A Wannier grid of {k.shape[0]} k points and the minimum-image separations of its supercell.",
                     status="inside", title="a Wannier grid")
    else:
        model, name, _ = _material_model(ctx)
    bz = ctx.call("solids.brillouin_zone", model)
    if int(bz["dim"]) != 2:
        from ..adapters import NotDrawable
        raise NotDrawable(f"brillouin_zone draws two-dimensional zones; {name} is {bz['dim']}-dimensional "
                          f"(band_transitions draws its high-symmetry path)")
    hp = ctx.call("solids.high_symmetry_path", model)
    if grid_k is None:
        mp = ctx.call("solids.monkhorst_pack", model, int(ctx["n_grid"]))
        grid_k = np.asarray(mp[0], float)
    E = np.asarray(ctx.method(model, "bands")(grid_k)[0], float) * _HARTREE_EV
    nb = E.shape[1]
    nocc = max(nb // 2, 1)
    gap = E[:, nocc] - E[:, nocc - 1]
    v = np.asarray(bz["vertices"], float)
    vv = np.vstack([v, v[:1]])
    zone = Series("segments", {"x0": vv[:-1, 0], "y0": vv[:-1, 1], "x1": vv[1:, 0], "y1": vv[1:, 1]}, "ink",
                  "solids.brillouin_zone", weight="thin")
    b = np.asarray(bz["reciprocal"], float)
    # the grid folded into the zone drawn, each point to its nearest image
    shifts = np.array([i * b[0] + j * b[1] for i in (-1, 0, 1) for j in (-1, 0, 1)])[:, :2]
    cand = grid_k[:, None, :2] - shifts[None, :, :]
    folded = cand[np.arange(grid_k.shape[0]), np.argmin(np.sum(cand ** 2, axis=2), axis=1)]
    pts = Series("scatter", {"x": folded[:, 0], "y": folded[:, 1], "c": gap}, "ink", "solids.TightBinding.bands",
                 cmap="sequential")
    hk = np.asarray(hp["k"], float)
    path = curve(hk[:, 0], hk[:, 1], "solids.high_symmetry_path", role="driver", label="Γ–K–M–Γ", anchor="zone")
    marks = tuple(mark("point", (float(p[0]), float(p[1])), str(lbl), "solids.high_symmetry_path", anchor="zone")
                  for lbl, p in dict(hp["points"]).items())
    gi = int(np.argmin(gap))
    ctx.computed("smallest gap on the grid", float(gap[gi]), "solids.TightBinding.bands", unit="eV")
    for i, bi in enumerate(b[:2]):
        ctx.computed(f"b{'₁₂'[i]}", float(np.linalg.norm(bi)), "solids.brillouin_zone",
                     text=f"b{'₁₂'[i]} = ({bi[0]:.3g}, {bi[1]:.3g}) 1/bohr")
    # the check of the zone drawn: the Wigner–Seitz cell's area is the reciprocal cell's, |b₁ × b₂|
    area = 0.5 * abs(float(np.dot(v[:, 0], np.roll(v[:, 1], -1)) - np.dot(v[:, 1], np.roll(v[:, 0], -1))))
    cell = abs(float(b[0, 0] * b[1, 1] - b[0, 1] * b[1, 0]))
    checks = (deviation_check("|zone area / |b₁ × b₂| − 1|", area / cell, 1.0, 1e-9, "solids.brillouin_zone"),)
    p1 = Plot("zone", (pts, zone, path), Axis("k_x (1/bohr)"), Axis("k_y (1/bohr)"), aspect="equal",
              marks=marks, title=f"Brillouin zone of {name}: the gap over a {grid_k.shape[0]}-point grid",
              colorbar="gap (eV)", legend=False)
    desc = (f"The Brillouin zone of {name} ({hp['lattice']} lattice) with its high-symmetry points and path, and the "
            f"band gap over a Monkhorst–Pack grid folded into it: smallest {gap[gi]:.3g} eV.")
    return Drawn((p1,), "the Wigner–Seitz cell of the reciprocal lattice (its area against the reciprocal cell's); "
                 "tight-binding gap", desc, checks=checks, title="the Brillouin zone and its path", ncols=1)


register_mechanism(MechanismView(
    name="brillouin_zone", area=4, title="the Brillouin zone and its path",
    applies_to=("solids.WannierGrid", "solids.TightBinding", "solids.Material"),
    computes_with=("solids.material", "solids.brillouin_zone", "solids.high_symmetry_path", "solids.monkhorst_pack",
                   "solids.TightBinding.bands", "solids.WannierGrid.k", "solids.WannierGrid.vectors"),
    builder=f"{_MOD}:brillouin_zone",
    params=(ViewParam("material", "hBN", choices=("hBN", "graphene", "MoS2")), ViewParam("n_grid", 24, symbol="grid")),
    validity=("model:Wigner–Seitz cell of the reciprocal lattice",),
    anchor="tests/test_viz_mechanisms_anchors.py::test_brillouin_zone_gap_minimum", notebooks=('4.4', '4.9'), cold_ms=2.2))


# ---------------------------------------------------------------------------------------------------------------------
# lattice
# ---------------------------------------------------------------------------------------------------------------------

def lattice(ctx: Context) -> Drawn:
    obj = ctx.obj
    if obj is None and ctx["model"] == "ssh":
        obj = ctx.call("media.SSHChain")
    if obj is not None and type(obj).__name__ == "SSHChain":
        xs = np.asarray(ctx.method(obj, "positions")(), float)
        bonds = ctx.method(obj, "bonds")()
        es = ctx.method(obj, "edge_states")()
        sites = tuple(Node(f"s{i}", lab("A" if i % 2 == 0 else "B", "media.SSHChain.positions", anchor="chain"),
                           "site", role="electron" if i % 2 == 0 else "harmonic") for i in range(xs.size))
        links = tuple(Edge(f"s{i}", f"s{j}", "hopping", weight=float(h), role="ink",
                           label=lab("vw"[k], "media.SSHChain.bonds", anchor="chain") if k < 2 else None)
                      for k, (i, j, h, _) in enumerate(bonds) if abs(int(i) - int(j)) == 1)
        g = Graph("chain", sites, links, layout="given",
                  positions={f"s{i}": (float(xs[i]), 0.0) for i in range(xs.size)},
                  title=f"{xs.size // 2} cells: hoppings v (intra) and w (inter), drawn as wide as |t|")
        en = np.asarray(es["energies"], float)
        idx = np.arange(en.size, dtype=float)
        edge_e = np.asarray(es["edge_energies"], float)
        in_gap = np.isin(en, edge_e)
        p2 = Plot("spectrum", (Series("scatter", {"x": idx[~in_gap], "y": en[~in_gap] * _HARTREE_EV}, "ink",
                                      "media.SSHChain.edge_states"),
                               Series("scatter", {"x": idx[in_gap], "y": en[in_gap] * _HARTREE_EV}, "harmonic",
                                      "media.SSHChain.edge_states",
                                      label=lab(f"{int(es['n_edge'])} edge states", "media.SSHChain.edge_states",
                                                anchor="spectrum"))),
                  Axis("eigenstate"), Axis("energy", "eV"), title="spectrum of the open chain")
        ctx.computed("winding number", int(es["winding_number"]), "media.SSHChain.edge_states")
        ctx.computed("gap", float(es["gap"]) * _HARTREE_EV, "media.SSHChain.edge_states", unit="eV")
        if es.get("topological"):
            ctx.computed("localization length", float(es["localization_length"]), "media.SSHChain.edge_states",
                         unit="bohr")
            if edge_e.size:
                _computed_energy(ctx, "edge-state energy", float(np.max(np.abs(edge_e))) * _HARTREE_EV,
                                 "media.SSHChain.edge_states")
        # the bulk-boundary correspondence of the drawing: the open chain's in-gap states, two per unit of the bulk's
        # winding number
        checks: tuple[Check, ...] = (check("|in-gap states − 2 × winding number|", abs(int(es["n_edge"]) - 2 * int(es["winding_number"])),
                        (0.0, 0.5), "media.SSHChain.edge_states"),)
        desc = (f"An SSH chain of {xs.size} sites with intracell hopping {obj.v:g} and intercell {obj.w:g} a.u.: "
                f"{'topological, winding 1, with' if es.get('topological') else 'trivial, winding 0, with'} "
                f"{int(es['n_edge'])} in-gap edge states in the open chain's spectrum.")
        return Drawn((g, p2), "nearest-neighbour tight binding of the open chain (the bulk's winding number against "
                     "the open chain's in-gap states)", desc, checks=checks,
                     title="an SSH chain: sites, bonds and edge states")
    model = obj if obj is not None else ctx.call(f"solids.{ctx['model']}")
    name = getattr(model, "name", type(model).__name__)
    lat = np.asarray(model.lattice, float)
    taus = np.asarray(model.positions if model.positions is not None else np.zeros((1, lat.shape[1])), float)
    ctx.use("solids.TightBinding.hoppings")
    cells = [(i, j) for i in range(-1, 2) for j in range(-1, 2)] if lat.shape[0] == 2 else [(i,) for i in range(-2, 3)]
    # a chain's orbitals at one position (rice_mele() puts A and B at the cell origin) are drawn apart across the
    # chain, so that both and the bond between them show
    across = np.zeros(taus.shape[0])
    if lat.shape[0] == 1 and taus.shape[0] > 1:
        for a in range(taus.shape[0]):
            same = [b for b in range(taus.shape[0]) if abs(float(taus[b, 0]) - float(taus[a, 0])) < 1e-9]
            if len(same) > 1:
                across[a] = (same.index(a) - 0.5 * (len(same) - 1)) * 0.3 * abs(float(lat[0, 0]))
    pos: dict[str, tuple[float, float]] = {}
    nodes: list[Node] = []
    for c in cells:
        R = np.asarray(c, float) @ lat
        for a, tau in enumerate(taus):
            p = R + tau
            nid = f"{a}@{','.join(map(str, c))}"
            pos[nid] = (float(p[0]), float(p[1]) if p.size > 1 else float(across[a]))
            nodes.append(Node(nid, lab("AB"[a] if taus.shape[0] == 2 else str(a), "solids.TightBinding.positions",
                                       anchor="lattice"), "orbital", role="electron" if a == 0 else "harmonic"))
    edges: list[Edge] = []
    for R, mat in model.hoppings.items():
        m = np.asarray(mat)
        for c in cells:
            c2 = tuple(int(x) + int(r) for x, r in zip(c, R))
            if c2 not in cells:
                continue
            for a in range(m.shape[0]):
                for b in range(m.shape[1]):
                    if abs(m[a, b]) > 1e-12 and (R != (0,) * len(R) or a < b):
                        s = f"{a}@{','.join(map(str, c))}"
                        d = f"{b}@{','.join(map(str, c2))}"
                        if s != d:
                            edges.append(Edge(s, d, "hopping", weight=float(abs(m[a, b])),
                                              role="ink" if abs(m[a, b].imag) < 1e-12 else "driver",
                                              style="solid" if abs(m[a, b].imag) < 1e-12 else "dashed"))
    seen = set()
    uniq = []
    for e in edges:
        key = tuple(sorted((e.src, e.dst)))
        if key not in seen:
            seen.add(key)
            uniq.append(e)
    g = Graph("lattice", tuple(nodes), tuple(uniq), layout="given", positions=pos,
              title=f"{name}: orbitals and hoppings (complex ones dashed)")
    checks = ()
    notes: tuple[str, ...] = ()
    if lat.shape[0] == 2:
        C = float(ctx.call("solids.chern_number", model))
        ctx.computed("Chern number", round(C, 6), "solids.chern_number")
        checks = (check("|C − round(C)|", abs(C - round(C)), (0.0, 1e-3), "solids.chern_number"),)
        model_text = "tight binding (Fukui–Hatsugai–Suzuki Chern number on a 24 × 24 grid)"
        topo = f"; its Chern number is {round(C, 6):g}"
    elif lat.shape[0] == 1:
        # a chain's topology is its Zak phase,
        # from the Wilson loop, checked converged in the number of momenta
        g1 = float(ctx.call("solids.zak_phase", model, n_k=400))
        g2 = float(ctx.call("solids.zak_phase", model, n_k=800))
        ctx.computed("Zak phase γ/π", g1 / np.pi, "solids.zak_phase", fmt=".4f")
        ctx.computed("Wannier centre γa/2π", (g1 * abs(float(lat[0, 0])) / (2 * np.pi)) % abs(float(lat[0, 0])),
                     "solids.zak_phase", unit="bohr", fmt=".3f")
        dev = abs(float(np.angle(np.exp(1j * (g1 - g2)))))
        # the Wilson loop's error falls as the square of the k step: at 400 momenta it is of order 1e-5 rad, so the
        # four printed digits of γ/π (3e-4 rad) are what the check holds the phase to
        checks = (check("|γ(400 k) − γ(800 k)| (rad)", dev, (0.0, 1e-4), "solids.zak_phase"),)
        model_text = "tight binding (the Zak phase of the lower bands from the Wilson loop on 400 momenta)"
        topo = f"; its Zak phase is {g1 / np.pi:.4f}π"
        if np.any(across != 0.0):
            notes = ("Orbitals at one position are drawn apart across the chain.",)
    else:
        model_text, topo = "tight binding", ""
    desc = f"The orbitals and hoppings of {name} over {len(cells)} cells{topo}."
    return Drawn((g,), model_text, desc, checks=checks, title=f"a lattice: {name}", ncols=1, notes=notes)


register_mechanism(MechanismView(
    name="lattice", area=4, title="a lattice: sites, bonds and topology",
    applies_to=("media.SSHChain", "solids.TightBinding"),
    computes_with=("media.SSHChain", "media.SSHChain.positions", "media.SSHChain.bonds", "media.SSHChain.edge_states",
                   "solids.TightBinding.hoppings", "solids.chern_number", "solids.zak_phase", "solids.haldane",
                   "solids.qi_wu_zhang", "solids.kane_mele", "solids.rice_mele"),
    builder=f"{_MOD}:lattice",
    params=(ViewParam("model", "ssh", choices=("ssh", "haldane", "qi_wu_zhang", "kane_mele", "rice_mele")),),
    validity=("model:tight binding",),
    anchor="tests/test_viz_mechanisms_anchors.py::test_lattice_ssh_and_chern", notebooks=('4.1', '4.5', '4.8', '4.9'), cold_ms=0.6))


# ---------------------------------------------------------------------------------------------------------------------
# hubbard_doublon
# ---------------------------------------------------------------------------------------------------------------------

def hubbard_doublon(ctx: Context) -> Drawn:
    obj = ctx.obj
    model = obj if obj is not None else ctx.call("theory.hubbard_hhg.HubbardHHG", L=int(ctx["L"]), U=float(ctx["U"]))
    E, psi = ctx.method(model, "ground_state")()
    dd = np.asarray(ctx.call("theory.hubbard_hhg.doublon_density", model, psi), float)
    L = int(model.L)
    ctx.computed("⟨D⟩", float(dd.sum()), "theory.hubbard_hhg.doublon_density")
    ctx.computed("E₀", float(E) * _HARTREE_EV, "theory.hubbard_hhg.HubbardHHG.ground_state", unit="eV")
    nodes = tuple(Node(f"s{i}", lab(f"{dd[i]:.3f}", "theory.hubbard_hhg.doublon_density", anchor="chain"),
                       "site", value=float(dd[i]), role="electron") for i in range(L))
    t0 = f"t₀ = {model.t0 * _HARTREE_EV:.2f} eV"
    if L >= 3:                                     # the model is a periodic ring: bonds (i, i + 1 mod L)
        edges = tuple(Edge(f"s{i}", f"s{(i + 1) % L}", "hopping", weight=1.0, role="ink",
                           label=lab(t0, "theory.hubbard_hhg.HubbardHHG", anchor="chain", provenance="computed")
                           if i == 0 else None) for i in range(L))
        g = Graph("chain", nodes, edges, layout="circular",
                  title=f"a ring of {L} sites, U = {model.U * _HARTREE_EV:.2f} eV: ⟨n↑n↓⟩ on each site")
    else:                                          # a ring of two sites: the bond counted twice
        edges = (Edge("s0", "s1", "hopping", weight=2.0, role="ink",
                      label=lab(f"2 × {t0} (ring of two)", "theory.hubbard_hhg.HubbardHHG", anchor="chain",
                                provenance="computed")),)
        g = Graph("chain", nodes, edges, layout="given", positions={"s0": (0.0, 0.0), "s1": (1.0, 0.0)},
                  title=f"a ring of 2 sites, U = {model.U * _HARTREE_EV:.2f} eV: ⟨n↑n↓⟩ on each site")
    p2 = Plot("density", (Series("bars", {"x": np.arange(L, dtype=float), "y": dd}, "electron",
                                 "theory.hubbard_hhg.doublon_density"),),
              Axis("site"), Axis("⟨n↑ n↓⟩"),
              marks=(mark("hline", (0.25,), "uncorrelated: ¼", "theory.hubbard_hhg.doublon_density",
                          anchor="density", role="quiet"),), title="doublon density of the ground state")
    shell = (f" At U = 0 a ring of {L} sites is a closed shell, whose ⟨D⟩ is L/4 = {L / 4:g}." if L % 4 != 0 else
             f" At U = 0 a ring of {L} sites is an open shell (a degenerate ground state), so ⟨D⟩ does not tend to "
             f"L/4 = {L / 4:g} as U → 0.")
    desc = (f"A half-filled Hubbard ring of {L} sites with periodic boundaries (t₀ = {model.t0 * _HARTREE_EV:.2f} eV, "
            f"U = {model.U * _HARTREE_EV:.2f} eV) and the doublon density of its exact ground state, "
            f"⟨D⟩ = {dd.sum():.3f}; an uncorrelated state has ¼ per site." + shell)
    return Drawn((g, p2), "exact diagonalization of the periodic ring (half filling)", desc, status="inside",
                 title="a Hubbard ring and its doublons")


register_mechanism(MechanismView(
    name="hubbard_doublon", area=4, title="a Hubbard ring and its doublons",
    applies_to=("theory.hubbard_hhg.HubbardHHG",),
    computes_with=("theory.hubbard_hhg.HubbardHHG", "theory.hubbard_hhg.HubbardHHG.ground_state",
                   "theory.hubbard_hhg.doublon_density"),
    builder=f"{_MOD}:hubbard_doublon",
    params=(ViewParam("L", 4, bounds=(2, 6), symbol="L"), ViewParam("U", 0.26, unit="eV", factor=_HARTREE_EV,
                                                                    bounds=(0.0, 0.5), symbol="U")),
    validity=("model:exact diagonalization of the periodic ring",),
    anchor="tests/test_viz_mechanisms_anchors.py::test_hubbard_doublon_closed_shell", notebooks=("4.11",),
    slow_options={"the driven doublon number (HubbardHHG.doublon_number)": 0.9}, cold_ms=29.0))


# ---------------------------------------------------------------------------------------------------------------------
# exciton_levels
# ---------------------------------------------------------------------------------------------------------------------

def _interaction_name(name: str) -> str:
    """An interaction's name as a title prints it: ``Coulomb 2D (eps=4.0)`` → "2-D Coulomb, ε = 4"."""
    import re
    m = re.fullmatch(r"Coulomb 2D \(eps=([0-9.eE+-]+)\)", str(name))
    return f"2-D Coulomb, ε = {float(m.group(1)):g}" if m else str(name)


def exciton_levels(ctx: Context) -> Drawn:
    obj = ctx.obj
    name = type(obj).__name__ if obj is not None else ""
    if name == "LatticeKernel":
        # the kernel's values are the attraction at the distances |R + τ_b − τ_a| between its orbitals (minimum image on
        # the periodic grid), a real-space array
        inter = obj.interaction
        ctx.use("solids.LatticeKernel.values")
        d = np.asarray(obj.grid.distance, float).reshape(-1)
        v = np.real(np.asarray(obj.values)).reshape(-1)
        d_u, first = np.unique(np.round(d, 9), return_index=True)
        v_u = v[first]
        r = np.linspace(min(0.5, 0.05 * float(d_u.max())), 1.05 * float(d_u.max()), 300)
        V = np.asarray(ctx.method(inter, "potential")(r), float) * _HARTREE_EV
        p1 = Plot("kernel", (curve(r, -V, "solids.Interaction.potential", role="electron", anchor="kernel",
                                   label=f"−V(r): {inter.name}"),
                             Series("scatter", {"x": d_u, "y": -v_u * _HARTREE_EV}, "ink", "solids.LatticeKernel.values",
                                    label=lab(f"the kernel: {d_u.size} orbital distances", "solids.LatticeKernel.values",
                                              anchor="kernel"))),
                  Axis("orbital distance r (bohr)"), Axis("−V(r) (eV)"),
                  title=f"the electron–hole attraction where the kernel samples it ({obj.n_points} cells)")
        onsite = float(-v_u[0] * _HARTREE_EV) if d_u[0] == 0.0 else None
        if onsite is not None:
            ctx.computed("on-site −V(0)", onsite, "solids.LatticeKernel.values", unit="eV", fmt=".3g")
        # the check of what is drawn: the kernel holds its interaction at those distances (the points on the curve)
        off = d_u > 0
        Vd = np.asarray(ctx.method(inter, "potential")(d_u[off]), float)
        dev = float(np.max(np.abs(v_u[off] - Vd)) / max(float(np.max(np.abs(Vd))), 1e-300)) if off.any() else 0.0
        checks = (deviation_check("max |K(r) − V(r)| / max |V| at the orbital distances", dev, 0.0, 1e-9,
                                  "solids.LatticeKernel.values"),)
        return Drawn((p1,), "the lattice kernel as built", f"The exchange kernel of point-like orbitals on a periodic grid "
                     f"of {obj.n_points} cells: the electron–hole attraction −V(r) at the {d_u.size} distances between "
                     f"its orbitals (the nearest image of each), where the kernel holds it.", checks=checks,
                     title="a lattice exchange kernel")
    eps = float(ctx["epsilon"])
    if name == "ParabolicTwoBand" and int(getattr(obj, "dim", 2)) != 2:
        from ..adapters import NotDrawable
        raise NotDrawable(f"exciton_levels draws a two-dimensional two-band semiconductor; this ParabolicTwoBand is "
                          f"{int(obj.dim)}-dimensional")
    if name == "Interaction":
        inter = obj
    elif name == "BoxKernel":
        inter = obj.interaction
    else:
        inter = ctx.call("solids.coulomb_2d", eps)
    model = ctx.call("solids.ParabolicTwoBand", gap=float(ctx["gap"]), mass_e=float(ctx["mass_e"]),
                     mass_h=float(ctx["mass_h"]))
    if name == "BoxKernel":
        kern = obj
    else:
        n, kmax = int(ctx["n_k"]), float(ctx["k_max"])
        axes = [np.linspace(-kmax, kmax, n, endpoint=False) + kmax / n] * 2
        kern = ctx.call("solids.BoxKernel", inter, axes)
    res = ctx.call("solids.wannier_equation", model, kern, tda=True, n_states=int(ctx["n_states"]), method="sparse")
    gap = float(ctx["gap"]) * _HARTREE_EV                             # the reference of a cell-centred box grid
    edge = float(res["transition_min"]) * _HARTREE_EV                  # the grid's lowest transition, above the gap
    e_all = np.asarray(res["energies"], float) * _HARTREE_EV
    osc_all = np.asarray(res["oscillator"], float)
    bound = e_all < gap                                                 # levels below the gap: the bound excitons
    e, osc = e_all[bound], osc_all[bound]
    rel = osc / max(float(osc.max()), 1e-300) if osc.size else osc
    bright = rel > 1e-3
    span = gap - float(e.min()) + 0.05 if e.size else 0.5
    series = [Series("bars", {"x": e[bright], "y": rel[bright], "width": np.full(int(bright.sum()), 0.012 * span)},
                     "driver", "solids.wannier_equation",
                     label=lab("bright", "solids.wannier_equation", anchor="levels"))]
    if (~bright).any():
        series.append(Series("scatter", {"x": e[~bright], "y": np.zeros(int((~bright).sum()))}, "quiet",
                             "solids.wannier_equation", label=lab("dark", "solids.wannier_equation", anchor="levels")))
    marks = [mark("vline", (gap,), f"gap {gap:.3g} eV", "solids.ParabolicTwoBand", anchor="levels", role="quiet")]
    ry = None
    # the 2-D Coulomb exciton, E_n = E_g − Ry*/(n − ½)², wherever the view builds the Coulomb attraction itself: no
    # object, or a parabolic model
    if obj is None or name == "ParabolicTwoBand":
        mu = float(ctx["mass_e"]) * float(ctx["mass_h"]) / (float(ctx["mass_e"]) + float(ctx["mass_h"]))
        ry = mu / (2.0 * eps ** 2) * _HARTREE_EV
        marks += [mark("vline", (gap - ry / (nn - 0.5) ** 2,), f"{nn}s of 2-D hydrogen", "solids.wannier_equation",
                       anchor="levels", role="driver", style="dotted") for nn in (1, 2)]
    lo = min(float(e.min()) if e.size else gap, gap - 4.0 * ry if ry else gap)
    span = gap - lo + 0.05
    sch = Plot("levels", tuple(series), Axis("excitation energy (eV)", limits=(lo - 0.1 * span, gap + 0.15 * span)),
               Axis("relative oscillator strength", limits=(-0.05, 1.15)), marks=tuple(marks),
               title="exciton levels below the gap")
    r = np.linspace(0.5, 40.0, 300)
    V = np.asarray(ctx.method(inter, "potential")(r), float) * _HARTREE_EV
    p2 = Plot("potential", (curve(r, -V, "solids.Interaction.potential", role="electron", anchor="potential"),),
              Axis("r (bohr)"), Axis("−V(r) (eV)"),
              title=f"the electron–hole attraction: {_interaction_name(inter.name)}")
    b = gap - float(e_all[0])
    ctx.computed("1s binding (from the gap)", b, "solids.wannier_equation", unit="eV")
    ctx.computed("residual", float(res["max_residual"]), "solids.wannier_equation", fmt=".2g")
    checks_x: list[Check] = [check("solver residual", float(res["max_residual"]), (0.0, 1e-5),
                                   "solids.wannier_equation")]
    hydrogen, shells = "", ""
    if ry is not None:
        ctx.computed("1s binding / 4Ry*", b / (4.0 * ry), "solids.wannier_equation", fmt=".3g")
        checks_x.append(check("|1s binding / 4Ry* − 1|", abs(b / (4.0 * ry) - 1.0), (0.0, 0.04),
                              "solids.wannier_equation"))
        hydrogen = f" (2-D hydrogen: 4Ry* = {4.0 * ry:.3g} eV)"
        # how far the box puts the 1s and the next bright level (the 2s) from their closed forms
        lit = np.sort(e[bright])
        shells = (" The dotted lines are the 1s and 2s of 2-D hydrogen; the box puts its 1s "
                  f"{100 * abs(b / (4.0 * ry) - 1.0):.1f} %")
        if lit.size >= 2:
            b2 = gap - float(lit[1])
            dev2 = abs(b2 / (4.0 * ry / 9.0) - 1.0)
            shells += f" and its 2s {100 * dev2:.0f} % from them"
            # the levels above the 1s are drawn too: their own check
            word = "converged" if dev2 <= 0.1 else f"box-limited, {100 * dev2:.0f} % from 2-D hydrogen"
            checks_x.append(verdict_check("the 2s level", word, "solids.wannier_equation",
                                          statuses={"converged": "inside", word: "inside" if dev2 <= 0.1 else "edge"}))
        else:
            shells += " from its closed form, and finds no second bright level"
        shells += " (a larger state needs a finer momentum spacing)."
    nk = int(kern.axes[0].size) if hasattr(kern, "axes") else int(ctx["n_k"])
    desc = (f"The {e.size} lowest exciton levels of a two-dimensional two-band semiconductor below its gap "
            f"({gap:.3g} eV), bright ones absorbed from the ground state, and the electron–hole attraction −V(r); 1s "
            f"binding {b:.3g} eV from the gap{hydrogen}. The grid's own continuum starts {1e3 * (edge - gap):.0f} meV "
            f"above the gap (the kinetic energy of its points nearest k = 0)." + shells)
    return Drawn((sch, p2), f"Wannier equation on a {nk} × {nk} momentum box (box-limited: the levels above the 1s "
                 f"need a finer grid), Tamm–Dancoff; binding energies from the band gap", desc, checks=tuple(checks_x),
                 title="exciton levels below the gap")


register_mechanism(MechanismView(
    name="exciton_levels", area=4, title="exciton levels below the gap",
    applies_to=("solids.Interaction", "solids.LatticeKernel", "solids.BoxKernel", "solids.ParabolicTwoBand"),
    computes_with=("solids.coulomb_2d", "solids.ParabolicTwoBand", "solids.BoxKernel", "solids.wannier_equation",
                   "solids.Interaction.potential", "solids.LatticeKernel.values"),
    builder=f"{_MOD}:exciton_levels",
    params=(ViewParam("gap", 0.1, unit="eV", factor=_HARTREE_EV, sources=("gap",), symbol="gap"),
            ViewParam("mass_e", 0.5, sources=("mass_e",), symbol="m_e"),
            ViewParam("mass_h", 0.5, sources=("mass_h",), symbol="m_h"),
            ViewParam("epsilon", 4.0, bounds=(3.0, 6.0), symbol="ε"), ViewParam("n_k", 48, symbol="grid"),
            ViewParam("k_max", 1.2, unit="1/bohr", symbol="k_max"), ViewParam("n_states", 6, symbol="states")),
    validity=("model:box-limited Wannier equation",),
    anchor="tests/test_viz_mechanisms_anchors.py::test_exciton_levels_2d_hydrogen", notebooks=("4.6",), cold_ms=44.0))


# ---------------------------------------------------------------------------------------------------------------------
# selection_rules
# ---------------------------------------------------------------------------------------------------------------------

def selection_rules(ctx: Context) -> Drawn:
    obj = ctx.obj
    n_max = int(ctx["n_max"])
    co: Optional[int] = None if ctx["crystal_order"] is None else int(ctx["crystal_order"])
    if obj is not None and type(obj).__name__ == "FieldSymmetry":
        # with its order, which tells an ω-2ω bicircular field (C3) from an ω-3ω one (C4)
        cn = "C∞" if obj.order is None else f"C{int(obj.order)}"
        fs, what = obj, (f"a field of symmetry {obj.kind} ({cn})" if obj.kind != "none" else
                         "a field without dynamical symmetry")
    else:
        if obj is not None and type(obj).__name__ == "FieldComponent":
            comps = [obj]
        else:
            comps = [ctx.call("symmetry.FieldComponent", int(h), int(s)) for h, s in ctx["components"]]
        fs = ctx.call("symmetry.symmetry_from_field", comps, crystal_order=co)
        what = " + ".join(f"{c.harmonic}ω ({'+' if c.helicity > 0 else '−' if c.helicity < 0 else 'lin'})"
                          for c in comps)
    sr = ctx.call("symmetry.selection_rules", fs, n_max)
    allowed = [int(q) for q in sr["allowed"]]
    hel = dict(sr.get("helicity") or {})
    forb = [int(q) for q in sr["forbidden"]]
    # a linearly polarized order has no helicity (None)
    hel = {q: (0 if h is None else h) for q, h in hel.items()}
    plus = np.array([q for q in allowed if hel.get(q, 0) > 0], float)
    minus = np.array([q for q in allowed if hel.get(q, 0) < 0], float)
    lin = np.array([q for q in allowed if hel.get(q, 0) == 0], float)
    series = []
    for arr, role, name in ((plus, "driver", "σ+"), (minus, "field2", "σ−"), (lin, "harmonic", "linear")):
        if arr.size:
            series.append(Series("bars", {"x": arr, "y": np.ones(arr.size), "width": np.full(arr.size, 0.62)}, role,
                                 "symmetry.selection_rules",
                                 label=lab(f"allowed, {name}", "symmetry.selection_rules", anchor="ladder")))
    if forb:
        f = np.array(forb, float)
        series.append(Series("bars", {"x": f, "y": np.ones(f.size), "width": np.full(f.size, 0.62)}, "grid",
                             "symmetry.selection_rules", style="dashed"))
        series.append(Series("segments", {"x0": f - 0.31, "y0": np.zeros(f.size), "x1": f + 0.31,
                                          "y1": np.ones(f.size)}, "quiet", "symmetry.selection_rules",
                             label=lab("forbidden", "symmetry.selection_rules", anchor="ladder")))
    # one circular colour is symmetric under every rotation with its time shift: no finite order
    order = sr.get("order")
    order_words = "infinite order" if order is None else f"order {order}"
    ctx.computed("dynamical symmetry", str(sr.get("symmetry")), "symmetry.selection_rules",
                 text=f"symmetry = {sr.get('symmetry')} ({order_words})")
    p = Plot("ladder", tuple(series), Axis("harmonic order q", limits=(0.3, n_max + 0.7),
                                           ticks=tuple((float(q), str(q)) for q in range(1, n_max + 1))),
             # the bars carry no quantity: no numbers on their axis
             Axis("", limits=(0.0, 1.35), ticks=((0.0, ""),)), title=f"harmonic orders of {what}", span=2)
    forb_words = (f"forbidden {', '.join(map(str, forb[:8]))}{'…' if len(forb) > 8 else ''} struck through"
                  if len(forb) else "none forbidden")
    desc = (f"The harmonic orders 1–{n_max} of {what}"
            + (f" in a crystal of order {co}" if co else "") + f": allowed {', '.join(map(str, allowed[:10]))}"
            f"{'…' if len(allowed) > 10 else ''} with their helicity, {forb_words}.")
    return Drawn((p,), f"dynamical symmetry {sr.get('symmetry')} of {order_words} (exact selection rules)",
                 desc, checks=(verdict_check("selection rules", "exact", "symmetry.selection_rules"),),
                 title="harmonic selection rules of a dynamical symmetry", ncols=1)


register_mechanism(MechanismView(
    name="selection_rules", area=4, title="harmonic selection rules of a dynamical symmetry",
    applies_to=("symmetry.FieldComponent", "symmetry.FieldSymmetry"),
    computes_with=("symmetry.FieldComponent", "symmetry.symmetry_from_field", "symmetry.selection_rules"),
    builder=f"{_MOD}:selection_rules",
    params=(ViewParam("components", ((1, 1), (2, -1)), symbol="colours (harmonic, helicity)"),
            ViewParam("crystal_order", None, symbol="crystal order"), ViewParam("n_max", 16, symbol="q_max")),
    validity=("model:exact selection rules of the dynamical symmetry",),
    anchor="tests/test_viz_mechanisms_anchors.py::test_selection_rules_circular_in_cn", notebooks=('4.4', '4.10', '9.1', '9.2', '9.4', '9.10', '9.12', '9.13'), cold_ms=0.5))


# ---------------------------------------------------------------------------------------------------------------------
# dielectric
# ---------------------------------------------------------------------------------------------------------------------

def dielectric(ctx: Context) -> Drawn:
    obj = ctx.obj
    if obj is None:
        mat = ctx.call("solids.material", str(ctx["material"]))
        obj = mat.meta.get("sellmeier") or mat.meta.get("poles")
        ctx.use("solids.Material.meta")
    name = type(obj).__name__
    if name == "Material":
        obj = obj.meta.get("sellmeier") or obj.meta.get("poles")
        ctx.use("solids.Material.meta")
        name = type(obj).__name__
    if name == "Sellmeier":
        nm = str(obj.name)
        for tail, ray in ((" o", ", ordinary ray"), (" e", ", extraordinary ray")):
            if nm.endswith(tail):                 # a crystal axis given as one letter: named in words
                nm = nm[: -len(tail)] + ray
        lo, hi = obj.wavelength_range_um
        lo = max(lo, 0.2)
        hi = hi if np.isfinite(hi) else 5.0
        lam = np.linspace(lo, hi, 400)
        n = np.asarray(ctx.method(obj, "index")(lam), float)
        p = Plot("n", (curve(lam, n, "solids.Sellmeier.index", role="optic", anchor="n"),),
                 Axis("wavelength (µm)"), Axis("refractive index n"),
                 title=f"n(λ) over the fitted range {lo:g}–{hi:g} µm")
        desc = f"The refractive index of {nm} from its Sellmeier fit over {lo:g}–{hi:g} µm."
        return Drawn((p,), f"Sellmeier fit ({obj.reference.split(';')[0] if obj.reference else 'no reference'}); "
                     f"valid over its fitted range only", desc, status="inside", title=f"dispersion of {nm}",
                     ncols=1)
    if name in ("LorentzPoles", "LorentzPoleMedium"):
        poles = obj if name == "LorentzPoles" else getattr(obj, "poles", obj)
        w0 = np.asarray(poles.omega0, float)
        hi = 2.0 * float(w0.max()) if w0.size else 1.0
        om = np.linspace(1e-4 * hi, hi, 800)
        eps = np.asarray(ctx.method(poles, "epsilon")(om), complex)
        p = Plot("eps", (curve(om * _HARTREE_EV, eps.real, "solids.LorentzPoles.epsilon", role="electron",
                               label="Re ε", anchor="eps"),
                         curve(om * _HARTREE_EV, eps.imag, "solids.LorentzPoles.epsilon", role="driver",
                               label="Im ε", anchor="eps")),
                 Axis("ħω (eV)"), Axis("ε(ω)", limits=(float(np.clip(np.percentile(eps.real, 2), -50, 0)),
                                                       float(np.clip(np.percentile(eps.real, 98), 1, 60)))),
                 marks=tuple(mark("vline", (float(w) * _HARTREE_EV,), f"ω₀ = {w * _HARTREE_EV:.3g} eV",
                                  "solids.LorentzPoles.epsilon", anchor="eps", role="quiet") for w in w0[:4]),
                 title=f"Lorentz poles{': ' + poles.name if poles.name else ''}", span=2)
        return Drawn((p,), "a sum of Lorentz oscillators (causal)", f"Re and Im ε of {len(w0)} Lorentz poles with the "
                     f"pole frequencies marked.", status="inside", title="a Lorentz-pole dielectric function", ncols=1)
    if name == "TaucLorentz":
        E = np.linspace(0.05, 3.0 * float(obj.E0), 600)
        e1 = np.asarray(ctx.method(obj, "epsilon1")(E), float)
        e2 = np.asarray(ctx.method(obj, "epsilon2")(E), float)
        p = Plot("eps", (curve(E, e1, "solids.TaucLorentz.epsilon1", role="electron", label="ε₁", anchor="eps"),
                         curve(E, e2, "solids.TaucLorentz.epsilon2", role="driver", label="ε₂", anchor="eps")),
                 Axis("photon energy (eV)"), Axis("ε"),
                 marks=(mark("vline", (float(obj.Eg),), f"E_g = {obj.Eg:g} eV", "solids.TaucLorentz.epsilon2",
                             anchor="eps", role="quiet"),),
                 title=f"Tauc–Lorentz{': ' + obj.name if obj.name else ''}", span=2)
        return Drawn((p,), "Tauc–Lorentz model (ε₁ in closed form, Kramers–Kronig consistent)",
                     f"ε₁ and ε₂ of a Tauc–Lorentz model with gap {obj.Eg:g} eV.", status="inside",
                     title="a Tauc–Lorentz dielectric function", ncols=1)
    from ..adapters import NotDrawable
    raise NotDrawable(f"dielectric draws Sellmeier, Lorentz-pole and Tauc–Lorentz models, not a {name}")


register_mechanism(MechanismView(
    name="dielectric", area=4, title="a dielectric function",
    applies_to=("solids.LorentzPoles", "solids.Sellmeier", "solids.TaucLorentz", "solids.LorentzPoleMedium",
                "solids.Material"),
    computes_with=("solids.material", "solids.Material.meta", "solids.Sellmeier.index", "solids.LorentzPoles.epsilon",
                   "solids.TaucLorentz.epsilon1", "solids.TaucLorentz.epsilon2"),
    builder=f"{_MOD}:dielectric",
    params=(ViewParam("material", "LiNbO3:o-Sellmeier", choices=("LiNbO3:o-Sellmeier", "LiNbO3:e-Sellmeier",
                                                                "GaSe:o-Sellmeier", "GaSe:e-Sellmeier")),),
    validity=("model:the dielectric model as fitted",),
    anchor="tests/test_viz_mechanisms_anchors.py::test_dielectric_static_limit", cold_ms=0.2, notebooks=('5.4',)))
