# SPDX-License-Identifier: MIT
"""A registry of materials for the solid-state SBE.

Every entry records where its parameters come from. A material is a :class:`solids.medium.Material` with a band model
(``band_model``, for the band-basis SBE) or a tight-binding model.

* ``ZnO:Gamma-M``, ``ZnO:Gamma-K``, ``ZnO:Gamma-A``: wurtzite ZnO, two bands along one crystal direction (cosine series
  and the k.p dipole) from Rivera-Dean et al., Phys. Rev. B 109, 035203 (2024), Table I
  (``theory.bloch_quantum_optics.ZNO_COEFFS``), with the band gap of 3.3 eV and their dephasing time T2 = 1 fs.
  No damage threshold is stated there; it is left unset.
* ``rice-mele``: the Rice-Mele chain of ``solids.rice_mele``, a model system without a material behind it.
* ``hBN``: monolayer hexagonal boron nitride, the pi bands of the honeycomb with nearest-neighbour
  hopping t = 2.33 eV and on-site energies +-1.96 eV (boron, nitrogen; gap 3.92 eV at K), lattice constant 2.51 A, from
  Ribeiro and Peres, Phys. Rev. B 83, 235312 (2011) (fitted to the DFT valence band; arXiv:1101.3950), the model of
  Kim, Lee, Chacon and Kim (arXiv:2112.10117) for its harmonics.  Dephasing and damage threshold are not stated there
  and are left unset.
* ``Si:sp3s*``: bulk silicon in the sp3s* tight-binding model of Vogl, Hjalmarson and Dow, J. Phys.
  Chem. Solids 44, 365 (1983): two atoms per fcc cell, the s, p and excited s* orbitals, nearest-neighbour two-centre
  integrals E_s = -4.2000, E_p = 1.7150, E_s* = 6.6850, (ss sigma) = -2.0750, (sp sigma) = 2.4808, (pp sigma) = 2.7163,
  (pp pi) = -0.7150, (s*p sigma) = 2.3274 eV (as tabulated from that paper in arXiv:1107.0075, Table I; they give
  Vogl's V(s,s) = -8.300, V(x,x) = 1.715, V(x,y) = 4.575, V(sa,pc) = 5.7292, V(s*a,pc) = 5.3749 eV), a = 5.431 A.  The
  valence band maximum is at Gamma, E_p - V(x,x) (-7e-5 eV: the rounded two-centre values give V(x,x) = 1.71507 eV); the
  closed forms at Gamma (E_s -+ |V(s,s)|, E_p -+ V(x,x), E_s*) check the implementation, and the conduction band minimum
  lies on Gamma-X at 0.73 X, 1.171 eV (Vogl's fitted indirect gap).  Four filled bands.
* ``graphene``: the pi bands of the honeycomb with nearest-neighbour hopping t = 2.7 eV and the carbon
  distance 1.42 A, from Castro Neto, Guinea, Peres, Novoselov and Geim, Rev. Mod. Phys. 81, 109 (2009) (no gap; +-3t at
  Gamma).
* ``MoS2``: monolayer MoS2 in the three-band nearest-neighbour model (Mo d_z2, d_xy, d_x2-y2) of Liu,
  Shan, Yao, Yao and Xiao, Phys. Rev. B 88, 085433 (2013), Eqs. (4)-(11), with their GGA parameters of Table II
  (a = 3.190 A, eps1 = 1.046, eps2 = 2.104, t0 = -0.184, t1 = 0.401, t2 = 0.507, t11 = 0.218, t12 = 0.338,
  t22 = 0.057 eV; arXiv:1305.6089), the LDA set as ``mos2_model("LDA")``.  The hoppings of the six neighbours are the
  exact Fourier coefficients of their H(k); the closed forms at Gamma (eps1 + 6 t0, eps2 + 3 (t11 + t22) twice) and at
  K (eps1 - 3 t0, eps2 - 3 (t11 + t22)/2 -+ 3 sqrt3 t12: the gap at K is 1.663 eV with the GGA set; the valence band at
  Gamma lies 7 meV above the one at K in the nearest-neighbour model) check it.  One filled band, no spin-orbit coupling.

**Not in the registry.**  GaSe and LiNbO3 need a published Wannierization (a ``seedname_hr.dat``, which
``solids.wannier.read_wannier90_hr`` reads) or a published tight-binding parameter set; neither is available to the
library, so they are not entered with invented parameters.  Amorphous silicon has no Bloch bands: a crystal SBE does not
describe it (it would need a disordered supercell).

**Optical constants**: ``LiNbO3:e-Sellmeier`` and ``LiNbO3:o-Sellmeier`` (congruent LiNbO3, Zelmon, Small and Jundt, J.
Opt. Soc. Am. B 14, 3319 (1997); the extraordinary ray with d33 of Shoji, Kondo, Kitamoto, Shirane and Ito, J. Opt. Soc.
Am. B 14, 2268 (1997), Table 6), ``GaSe:o-Sellmeier`` and ``GaSe:e-Sellmeier`` (Kato, Tanno and Umemura, Appl. Opt. 52,
2325 (2013)): the Sellmeier sets of ``solids.sellmeier`` with their exact Lorentz poles, for the Maxwell solver of
``solids.maxwell_thick``. Their band models remain absent (above), and amorphous silicon has no entry: no published
Tauc-Lorentz set of it was verified.
"""
from __future__ import annotations

from typing import Callable

import numpy as np

__all__ = ["material", "list_materials", "register_material", "hbn_model", "silicon_sp3s_model", "graphene_model",
           "mos2_model", "MOS2_LIU2013"]

_REGISTRY: dict = {}
_AU_TIME_FS = 0.02418884326585747


def register_material(name: str, builder: Callable, *, reference: str, kind: str = "material") -> None:
    if name in _REGISTRY:
        raise ValueError(f"material {name!r} is already registered")
    _REGISTRY[name] = {"builder": builder, "reference": reference, "kind": kind}


def list_materials() -> dict:
    return {k: {"reference": v["reference"], "kind": v["kind"]} for k, v in _REGISTRY.items()}


def material(name: str):
    if name not in _REGISTRY:
        raise KeyError(f"unknown material {name!r}; registered: {sorted(_REGISTRY)}")
    return _REGISTRY[name]["builder"]()


def _zno(direction: str, label: str):
    def build():
        from ..theory.bloch_quantum_optics import zno_bands
        from .band_models import BandModel
        from .medium import Material
        bm = BandModel.from_kp_two_band(zno_bands(direction), name=f"ZnO {label}")
        others = [d for d in ("x", "y", "z") if d != direction]
        return Material(f"ZnO:{label}", None, 1, T2=1.0 / _AU_TIME_FS, T1=None, damage_threshold_wcm2=None,
                        references=("Rivera-Dean et al., Phys. Rev. B 109, 035203 (2024), Table I",
                                    "wurtzite ZnO lattice constants a = 3.250 A, c = 5.207 A (cell volume 47.62 A^3)"),
                        meta={"gap_eV": 3.3, "T2_fs": 1.0, "direction": label, "damage_threshold": "not stated",
                              "cell_volume_A3": 47.62, "electrons_per_cell_per_band": 2.0,
                              "kp_bands": (direction, tuple(others))}, band_model=bm)
    return build


def _rice_mele():
    from .medium import Material
    from .tight_binding import rice_mele
    return Material("rice-mele", rice_mele(), 1, references=("model system: solids.rice_mele",), meta={"kind": "model"})


_EV = 1.0 / 27.211386245988
_ANG = 1.0 / 0.529177210903


def hbn_model():
    """The pi-band honeycomb model of monolayer hBN (Ribeiro and Peres 2011; module docstring), in atomic units."""
    from .topological_models import haldane
    return haldane(t1=-2.33 * _EV, t2=0.0, M=1.96 * _EV, d=2.51 * _ANG / np.sqrt(3.0))


def _hbn():
    from .medium import Material
    return Material("hBN", hbn_model(), 1, direction=(1.0, 0.0),
                    references=("Ribeiro and Peres, Phys. Rev. B 83, 235312 (2011); arXiv:1101.3950",
                                "Kim, Lee, Chacon and Kim, arXiv:2112.10117 (the model for harmonics)"),
                    meta={"gap_eV": 3.92, "hopping_eV": 2.33, "lattice_constant_A": 2.51, "T2": "not stated", "damage_threshold": "not stated",
                          "orbitals": "B (+1.96 eV) and N (-1.96 eV) p_z", "field_direction": "armchair (x, along a1 + a2)"})


_VOGL_SI = {"Es": -4.2000, "Ep": 1.7150, "Ess": 6.6850, "ss": -2.0750, "sp": 2.4808, "pps": 2.7163, "ppp": -0.7150, "s*p": 2.3274}


def silicon_sp3s_model(a_angstrom: float = 5.431):
    """Bulk silicon in Vogl's sp3s* model (module docstring): a ``TightBinding`` of 10 orbitals (anion s, px, py, pz, s*,
    then the cation's), atomic units."""
    from .tight_binding import TightBinding
    P = {k: v * _EV for k, v in _VOGL_SI.items()}
    a = float(a_angstrom) * _ANG
    lattice = 0.5 * a * np.array([[0.0, 1.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 0.0]])
    tau = np.array([[0.0, 0.0, 0.0], [0.25 * a, 0.25 * a, 0.25 * a]])
    positions = np.vstack([np.repeat(tau[:1], 5, 0), np.repeat(tau[1:], 5, 0)])

    def sk(d):
        """The 5 x 5 block <orbital at 0 | H | orbital at d> (Slater-Koster, orbitals s, x, y, z, s*)."""
        n = d / np.linalg.norm(d)
        B = np.zeros((5, 5))
        B[0, 0] = P["ss"]
        for i in range(3):
            B[0, 1 + i] = n[i] * P["sp"]            # s at 0, p at d
            B[1 + i, 0] = -n[i] * P["sp"]           # p at 0, s at d
            B[4, 1 + i] = n[i] * P["s*p"]
            B[1 + i, 4] = -n[i] * P["s*p"]
            for j in range(3):
                B[1 + i, 1 + j] = n[i] * n[j] * (P["pps"] - P["ppp"]) + (P["ppp"] if i == j else 0.0)
        return B
    hop = {(0, 0, 0): np.diag([P["Es"], P["Ep"], P["Ep"], P["Ep"], P["Ess"]] * 2).astype(complex)}
    for n in ((0, 0, 0), (-1, 0, 0), (0, -1, 0), (0, 0, -1)):
        d = np.asarray(n, float) @ lattice + tau[1] - tau[0]
        B = sk(d)
        t = hop.setdefault(n, np.zeros((10, 10), complex))
        t[:5, 5:] += B                                    # anion (cell 0) to cation (cell n)
        m = tuple(-x for x in n)
        tm = hop.setdefault(m, np.zeros((10, 10), complex))
        tm[5:, :5] += B.T                                 # cation (cell 0) to anion (cell -n): the Hermitian partner
    return TightBinding(hop, lattice, positions=positions, name="Si sp3s* (Vogl, Hjalmarson and Dow 1983)",
                        meta={"parameters_eV": dict(_VOGL_SI), "lattice_constant_A": float(a_angstrom), "occupied_bands": 4})


def _silicon():
    from .medium import Material
    return Material("Si:sp3s*", silicon_sp3s_model(), 4, direction=(1.0, 0.0, 0.0),
                    references=("Vogl, Hjalmarson and Dow, J. Phys. Chem. Solids 44, 365 (1983)",
                                "two-centre form of the parameters: arXiv:1107.0075, Table I"),
                    meta={"model": "sp3s* nearest-neighbour tight binding", "lattice_constant_A": 5.431, "T2": "not stated",
                          "damage_threshold": "not stated", "field_direction": "[100]"})


def graphene_model():
    """The pi bands of graphene (Castro Neto et al. 2009; module docstring), atomic units."""
    from .topological_models import haldane
    return haldane(t1=-2.7 * _EV, t2=0.0, M=0.0, d=1.42 * _ANG)


def _graphene():
    from .medium import Material
    return Material("graphene", graphene_model(), 1, direction=(1.0, 0.0),
                    references=("Castro Neto, Guinea, Peres, Novoselov and Geim, Rev. Mod. Phys. 81, 109 (2009)",),
                    meta={"gap_eV": 0.0, "hopping_eV": 2.7, "carbon_distance_A": 1.42, "T2": "not stated", "damage_threshold": "not stated"})


#: Liu et al., Phys. Rev. B 88, 085433 (2013), Table II: the nearest-neighbour three-band parameters of MoS2 (eV, A).
MOS2_LIU2013 = {"GGA": {"a": 3.190, "e1": 1.046, "e2": 2.104, "t0": -0.184, "t1": 0.401, "t2": 0.507, "t11": 0.218, "t12": 0.338, "t22": 0.057},
                "LDA": {"a": 3.129, "e1": 1.238, "e2": 2.366, "t0": -0.218, "t1": 0.444, "t2": 0.533, "t11": 0.250, "t12": 0.360, "t22": 0.047}}


def _liu_hk(k: np.ndarray, p: dict) -> np.ndarray:
    """H(k) of Liu et al. (2013), Eqs. (4)-(11), in eV, for k in 1/A (rows (kx, ky))."""
    k = np.atleast_2d(k)
    al, be = 0.5 * k[:, 0] * p["a"], 0.5 * np.sqrt(3.0) * k[:, 1] * p["a"]
    s3 = np.sqrt(3.0)
    h0 = 2 * p["t0"] * (np.cos(2 * al) + 2 * np.cos(al) * np.cos(be)) + p["e1"]
    h1 = -2 * s3 * p["t2"] * np.sin(al) * np.sin(be) + 2j * p["t1"] * (np.sin(2 * al) + np.sin(al) * np.cos(be))
    h2 = 2 * p["t2"] * (np.cos(2 * al) - np.cos(al) * np.cos(be)) + 2j * s3 * p["t1"] * np.cos(al) * np.sin(be)
    h11 = 2 * p["t11"] * np.cos(2 * al) + (p["t11"] + 3 * p["t22"]) * np.cos(al) * np.cos(be) + p["e2"]
    h22 = 2 * p["t22"] * np.cos(2 * al) + (3 * p["t11"] + p["t22"]) * np.cos(al) * np.cos(be) + p["e2"]
    h12 = s3 * (p["t22"] - p["t11"]) * np.sin(al) * np.sin(be) + 4j * p["t12"] * np.sin(al) * (np.cos(al) - np.cos(be))
    H = np.empty((k.shape[0], 3, 3), complex)
    H[:, 0, 0], H[:, 0, 1], H[:, 0, 2] = h0, h1, h2
    H[:, 1, 0], H[:, 1, 1], H[:, 1, 2] = np.conj(h1), h11, h12
    H[:, 2, 0], H[:, 2, 1], H[:, 2, 2] = np.conj(h2), np.conj(h12), h22
    return H


def mos2_model(functional: str = "GGA"):
    """Monolayer MoS2 in the three-band model of Liu et al. (2013) (module docstring), atomic units: the hoppings of the
    six nearest neighbours of the Mo triangular lattice (a1 = a (1, 0), a2 = a (1/2, sqrt3/2)) are the Fourier
    coefficients of their H(k), computed exactly on a 6 x 6 grid (H(k) has no harmonics beyond the first neighbours)."""
    from .tight_binding import TightBinding
    p = MOS2_LIU2013[functional]
    a = p["a"]
    lat_A = a * np.array([[1.0, 0.0], [0.5, 0.5 * np.sqrt(3.0)]])
    G = 2 * np.pi * np.linalg.inv(lat_A).T                      # reciprocal vectors (rows), 1/A
    N = 6
    m = np.arange(N) / N
    kk = np.array([u * G[0] + v * G[1] for u in m for v in m])
    Hk = _liu_hk(kk, p)
    hop = {}
    for n in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1), (1, -1), (-1, 1)):
        R = np.asarray(n, float) @ lat_A
        tR = np.einsum("k,kab->ab", np.exp(-1j * kk @ R), Hk) / len(kk)
        hop[n] = tR * _EV
    return TightBinding(hop, lat_A * _ANG, name=f"MoS2 three-band NN model ({functional}; Liu et al. 2013)",
                        meta={"parameters_eV": dict(p), "functional": functional, "orbitals": ("d_z2", "d_xy", "d_x2-y2"), "occupied_bands": 1})


def _mos2():
    from .medium import Material
    return Material("MoS2", mos2_model("GGA"), 1, direction=(1.0, 0.0),
                    references=("Liu, Shan, Yao, Yao and Xiao, Phys. Rev. B 88, 085433 (2013), Table II (GGA); arXiv:1305.6089",),
                    meta={"gap_at_K_eV": 1.663, "model": "three-band nearest-neighbour (d_z2, d_xy, d_x2-y2)", "spin_orbit": "not included",
                          "T2": "not stated", "damage_threshold": "not stated", "field_direction": "x (zigzag, along a1)"})


for _d, _l in (("x", "Gamma-M"), ("y", "Gamma-K"), ("z", "Gamma-A")):
    register_material(f"ZnO:{_l}", _zno(_d, _l), reference="Rivera-Dean et al., Phys. Rev. B 109, 035203 (2024), Table I")
register_material("rice-mele", _rice_mele, reference="model system (solids.rice_mele)", kind="model")
register_material("hBN", _hbn, reference="Ribeiro and Peres, Phys. Rev. B 83, 235312 (2011)")
register_material("Si:sp3s*", _silicon, reference="Vogl, Hjalmarson and Dow, J. Phys. Chem. Solids 44, 365 (1983)")
register_material("graphene", _graphene, reference="Castro Neto et al., Rev. Mod. Phys. 81, 109 (2009)")
register_material("MoS2", _mos2, reference="Liu et al., Phys. Rev. B 88, 085433 (2013), Table II (GGA)")


# ------------------------------------------------------------------- optical constants
def _dielectric(name: str, key: str, references: tuple = (), **extra):
    """A Sellmeier set of solids.sellmeier as a registry entry (kind "dielectric"; module docstring)."""
    def build():
        from .medium import Material
        from .sellmeier import published_sellmeier
        s = published_sellmeier()[key]
        return Material(name, None, 0, references=(s.reference,) + tuple(references),
                        meta={"kind": "dielectric", "sellmeier": s, "poles": s.poles(), "wavelength_range_um": s.wavelength_range_um,
                              "temperature_K": s.temperature_K, **extra})
    return build


_ZELMON = "Zelmon, Small and Jundt, J. Opt. Soc. Am. B 14, 3319 (1997)"
_KATO = "Kato, Tanno and Umemura, Appl. Opt. 52, 2325 (2013)"
_SHOJI = "Shoji, Kondo, Kitamoto, Shirane and Ito, J. Opt. Soc. Am. B 14, 2268 (1997), Table 6"
register_material("LiNbO3:e-Sellmeier", _dielectric("LiNbO3:e-Sellmeier", "LiNbO3 (congruent) e", (_SHOJI,),
                                                    d33_pm_per_V={1.313: 19.5, 1.064: 25.2, 0.852: 25.7}),
                  reference=_ZELMON, kind="dielectric")
register_material("LiNbO3:o-Sellmeier", _dielectric("LiNbO3:o-Sellmeier", "LiNbO3 (congruent) o"), reference=_ZELMON, kind="dielectric")
register_material("GaSe:o-Sellmeier", _dielectric("GaSe:o-Sellmeier", "GaSe o"), reference=_KATO, kind="dielectric")
register_material("GaSe:e-Sellmeier", _dielectric("GaSe:e-Sellmeier", "GaSe e"), reference=_KATO, kind="dielectric")
