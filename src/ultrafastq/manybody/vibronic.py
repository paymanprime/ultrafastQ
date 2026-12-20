# SPDX-License-Identifier: MIT
"""Vibronic-coupling models: electronic states coupled linearly and quadratically to the normal modes of a reference
state, propagated as a matrix product state.

**Model** (the quadratic vibronic-coupling Hamiltonian; Köppel, Domcke and Cederbaum, Adv. Chem. Phys. 57, 59 (1984)).
In the dimensionless normal coordinates q_k of the reference (frequencies omega_k, hartree) and diabatic electronic
states |I>,

    H = sum_k omega_k (p_k^2 + q_k^2) / 2  +  sum_IJ |I><J| [E_I delta_IJ + sum_k kappa^k_IJ q_k + sum_k gamma^k_IJ q_k^2 / 2],

with kappa^k and gamma^k symmetric n x n matrices: on the diagonal the gradients and curvature changes of the states'
surfaces (every kappa^k and gamma^k diagonal is the harmonic-surface model of ``nuclear_motion``,
:meth:`VibronicModel.harmonic_surfaces`), off the diagonal the non-adiabatic couplings: between the components of a
degenerate state the Jahn-Teller couplings, between states the pseudo-Jahn-Teller couplings.  The diabatic potential
matrix W(q) is :meth:`VibronicModel.potential`, its eigenvalues the adiabatic surfaces.

**Propagation** (:meth:`VibronicModel.propagate`).  Each mode in the harmonic-oscillator basis of the reference
(``n_basis`` functions; q and q^2 exact in it), the electronic states on one site of a matrix product state placed in
the middle of the modes; H as an MPO (``tensornet.SumOfProductsMPO``: the electronic site coupled to every mode, bond
dimension 2 + twice the number of modes on one side), two-site TDVP (``tensornet.tdvp_evolve``) from a Franck-Condon
start (the reference's vibrational ground state times an electronic superposition), the electronic density matrix
rho_IJ(t) = Tr_modes |psi><psi| at every time.  ``method="dense"`` propagates the full vector instead (small models:
the reference of the MPS).  The tensor-train form of multimode vibronic dynamics: Borrelli and Gelin, J. Chem. Phys.
145, 224101 (2016); Xie et al., J. Chem. Phys. 151, 224101 (2019).

**Degenerate states of a tetrahedral molecule** (:func:`t2_coupling_matrices`).  A T2 state (real components x, y, z)
couples linearly to an e mode (components theta, epsilon) through A_theta = diag(1/2, 1/2, -1) and
A_epsilon = sqrt(3)/2 diag(-1, 1, 0) and to a t2 mode (xi, eta, zeta) through the symmetric pairs (y z), (x z), (x y),
each times the state's Jahn-Teller constant F of that mode; the a1 mode couples through the identity.  Along a unit
direction n of a degenerate mode's space the components split by the eigenvalues lambda of F sum_c n_c A_c, with
sum lambda^2 = 3 F^2 / 2 (e) and 2 F^2 (t2) whatever the direction (:func:`jahn_teller_constant`: F from the splittings
computed along one direction, such as the one eigenvector of a degenerate set of the Hessian a scan displaced along).
The B-C coherence of a tetrahedral molecule pumped by linearly polarized light, averaged over orientations, is the
trace over the components of the B-C block, normalized (:func:`manifold_coherence`; the components of the two states
paired by their common hole).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Optional, Sequence, cast

import numpy as np

__all__ = ["VibronicModel", "t2_coupling_matrices", "jahn_teller_constant", "manifold_coherence", "oscillator_operators",
           "tetrahedral_t2_model", "XY4_MODE_TYPES"]

# the vibrations of a tetrahedral XY4 molecule by symmetry and degeneracy (nuclear_motion.xy4_modes)
XY4_MODE_TYPES = (("a1_stretch", "a1", 1), ("e_bend", "e", 2), ("t2_bend", "t2", 3), ("t2_stretch", "t2", 3))


def oscillator_operators(n: int) -> dict[str, np.ndarray]:
    """The dimensionless q, q^2 and the number operator in the first ``n`` harmonic-oscillator states, q^2 exact (not
    the square of the truncated q)."""
    k = np.arange(n)
    q = np.zeros((n, n))
    q[k[:-1], k[1:]] = np.sqrt((k[:-1] + 1) / 2.0)
    q = q + q.T
    q2 = np.diag(k + 0.5)
    if n > 2:
        off = np.sqrt((k[:-2] + 1.0) * (k[:-2] + 2.0)) / 2.0
        q2[k[:-2], k[2:]] = off
        q2[k[2:], k[:-2]] = off
    return {"q": q, "q2": q2, "number": np.diag(k.astype(float))}


def t2_coupling_matrices(mode_symmetry: str) -> list[np.ndarray]:
    """The linear coupling matrices of a T2 state's components (x, y, z) to the components of a mode of symmetry
    ``"a1"`` (one), ``"e"`` (theta, epsilon) or ``"t2"`` (xi, eta, zeta) (module docstring)."""
    if mode_symmetry == "a1":
        return [np.eye(3)]
    if mode_symmetry == "e":
        return [np.diag([0.5, 0.5, -1.0]), math.sqrt(3.0) / 2.0 * np.diag([-1.0, 1.0, 0.0])]
    if mode_symmetry == "t2":
        out = []
        for a, b in ((1, 2), (0, 2), (0, 1)):
            M = np.zeros((3, 3))
            M[a, b] = M[b, a] = 1.0
            out.append(M)
        return out
    raise ValueError("mode_symmetry is a1, e or t2")


def jahn_teller_constant(splittings: Sequence[float], q: float, mode_symmetry: str) -> float:
    """|F| from the three components' energies relative to their centroid (``splittings``, any order) at the
    displacement ``q`` along a unit direction of an e or t2 mode (module docstring): sqrt(2 sum lambda^2 / 3) / |q| (e)
    or sqrt(sum lambda^2 / 2) / |q| (t2)."""
    lam = np.asarray(splittings, float)
    lam = lam - lam.mean()
    s2 = float(np.sum(lam**2))
    if mode_symmetry == "e":
        return math.sqrt(2.0 * s2 / 3.0) / abs(float(q))
    if mode_symmetry == "t2":
        return math.sqrt(s2 / 2.0) / abs(float(q))
    raise ValueError("mode_symmetry is e or t2")


def manifold_coherence(rho: np.ndarray, first: Sequence[int], second: Sequence[int]) -> np.ndarray:
    """C(t) = sum_c rho_{first_c, second_c} / sqrt(P_first P_second) for density matrices ``rho`` (..., n, n): the
    components of two degenerate states paired in order (module docstring), P the states' populations."""
    rho = np.asarray(rho)
    a, b = [int(i) for i in first], [int(i) for i in second]
    if len(a) != len(b):
        raise ValueError("pair the components of two states of one degeneracy")
    num = sum(rho[..., i, j] for i, j in zip(a, b))
    pa = np.real(sum(rho[..., i, i] for i in a))
    pb = np.real(sum(rho[..., j, j] for j in b))
    return np.asarray(num / np.sqrt(np.maximum(pa * pb, 1e-300)))


@dataclass
class VibronicModel:
    """The quadratic vibronic-coupling model (module docstring): ``energies`` (n,) the vertical energies E_I (hartree),
    ``omega`` (K,) the reference's frequencies, ``linear`` (K, n, n) the kappa^k and ``quadratic`` (K, n, n) the
    gamma^k (symmetric; None for none).  ``labels`` name the states, ``mode_labels`` the modes."""
    energies: np.ndarray
    omega: np.ndarray
    linear: np.ndarray
    quadratic: Optional[np.ndarray] = None
    labels: Sequence[str] = ()
    mode_labels: Sequence[str] = ()

    def __post_init__(self) -> None:
        self.energies = np.asarray(self.energies, float)
        self.omega = np.asarray(self.omega, float)
        self.linear = np.asarray(self.linear, float)
        n, K = self.energies.size, self.omega.size
        if self.linear.shape != (K, n, n):
            raise ValueError(f"linear must be (n_modes, n_states, n_states) = ({K}, {n}, {n})")
        self.quadratic = np.zeros((K, n, n)) if self.quadratic is None else np.asarray(self.quadratic, float)
        if self.quadratic.shape != (K, n, n):
            raise ValueError("quadratic must have the shape of linear")
        for M in (self.linear, self.quadratic):
            if not np.allclose(M, np.transpose(M, (0, 2, 1)), atol=1e-14):
                raise ValueError("the coupling matrices must be symmetric")
        if np.any(self.omega <= 0):
            raise ValueError("the frequencies must be positive")

    @property
    def gamma(self) -> np.ndarray:
        """The quadratic couplings (K, n, n) (zeros when none were given)."""
        return cast(np.ndarray, self.quadratic)

    @property
    def n_states(self) -> int:
        return int(self.energies.size)

    @property
    def n_modes(self) -> int:
        return int(self.omega.size)

    def potential(self, q: Sequence[float]) -> np.ndarray:
        """The diabatic potential matrix W(q) (hartree) at the dimensionless coordinates ``q`` (K,), the reference's
        harmonic potential included."""
        qa = np.asarray(q, float)
        W = np.diag(self.energies) + float(np.sum(self.omega * qa**2) / 2.0) * np.eye(self.n_states)
        W = W + np.tensordot(qa, self.linear, axes=(0, 0)) + np.tensordot(qa**2 / 2.0, self.gamma, axes=(0, 0))
        return np.asarray(W)

    def adiabatic(self, q: Sequence[float]) -> np.ndarray:
        """The adiabatic surfaces at ``q``: the eigenvalues of W(q), ascending."""
        return np.asarray(np.linalg.eigvalsh(self.potential(q)))

    def is_diagonal(self) -> bool:
        off = ~np.eye(self.n_states, dtype=bool)
        return bool(np.all(self.linear[:, off] == 0) and np.all(self.gamma[:, off] == 0))

    def harmonic_surfaces(self) -> Any:
        """The equivalent :class:`manybody.nuclear_motion.HarmonicSurfaces` of a diagonal model: per state and mode the
        frequency omega_Ik = sqrt(omega_k (omega_k + gamma_Ik)) and the displacement d_Ik = -kappa_Ik sqrt(omega_k) /
        omega_Ik^2 in mass-weighted bohr (q = sqrt(omega_k) Q)."""
        from .nuclear_motion import HarmonicSurfaces
        if not self.is_diagonal():
            raise ValueError("a model with off-diagonal couplings has no harmonic surfaces")
        k = np.einsum("kii->ik", self.linear)
        g = np.einsum("kii->ik", self.gamma)
        w = np.sqrt(self.omega[None, :] * (self.omega[None, :] + g))
        d = -k * np.sqrt(self.omega)[None, :] / w**2
        return HarmonicSurfaces(self.energies.copy(), self.omega.copy(), w, d, list(self.labels))

    # ---------------------------------------------------------------------------------------------- the MPO
    def layout(self, n_basis: Any, electronic_site: Optional[int] = None) -> dict[str, Any]:
        """The sites of the MPS: the modes in order with the electronic site at ``electronic_site`` (default: the
        middle), and each mode's basis size (``n_basis``: one number or one per mode)."""
        K = self.n_modes
        nb = [int(n_basis)] * K if isinstance(n_basis, (int, np.integer)) else [int(x) for x in n_basis]
        if len(nb) != K:
            raise ValueError("one basis size per mode")
        e = K // 2 if electronic_site is None else int(electronic_site)
        if not 0 <= e <= K:
            raise ValueError("the electronic site lies between 0 and the number of modes")
        mode_site = [k if k < e else k + 1 for k in range(K)]
        dims = [0] * (K + 1)
        dims[e] = self.n_states
        for k in range(K):
            dims[mode_site[k]] = nb[k]
        return {"dims": dims, "electronic": e, "mode_site": mode_site, "n_basis": nb}

    def mpo(self, n_basis: Any, electronic_site: Optional[int] = None) -> tuple[Any, dict[str, Any]]:
        """The MPO of H (``tensornet.SumOfProductsMPO``) and its layout (:meth:`layout`)."""
        from ..tensornet import SumOfProductsMPO
        lay = self.layout(n_basis, electronic_site)
        e = lay["electronic"]
        onsite: list[Any] = [None] * (self.n_modes + 1)
        onsite[e] = np.diag(self.energies).astype(complex)
        terms = []
        for k in range(self.n_modes):
            j = lay["mode_site"][k]
            ops = oscillator_operators(lay["n_basis"][k])
            onsite[j] = self.omega[k] * (ops["number"] + 0.5 * np.eye(lay["n_basis"][k]))
            for M, O in ((self.linear[k], ops["q"]), (0.5 * self.gamma[k], ops["q2"])):
                if np.any(M != 0):
                    if j < e:
                        terms.append((j, O, e, M, 1.0))
                    else:
                        terms.append((e, M, j, O, 1.0))
        return SumOfProductsMPO(lay["dims"], onsite, terms), lay

    def initial_state(self, electronic: Sequence[complex], n_basis: Any, electronic_site: Optional[int] = None) -> Any:
        """The Franck-Condon start: the electronic amplitudes ``electronic`` (n,) times the reference's vibrational
        ground state, as a product MPS."""
        from ..tensornet import product_mps
        lay = self.layout(n_basis, electronic_site)
        amp = np.asarray(electronic, complex)
        if amp.size != self.n_states:
            raise ValueError("one amplitude per electronic state")
        vecs = []
        for j, d in enumerate(lay["dims"]):
            if j == lay["electronic"]:
                vecs.append(amp)
            else:
                v = np.zeros(d, complex)
                v[0] = 1.0
                vecs.append(v)
        return product_mps(vecs)

    def propagate(self, electronic: Sequence[complex], t: Sequence[float], *, n_basis: Any = 12, method: str = "mps",
                  max_bond: Optional[int] = 32, n_steps: Any = 4, cutoff: float = 0.0, electronic_site: Optional[int] = None,
                  observe_modes: bool = False) -> dict[str, Any]:
        """rho_IJ(t) from the Franck-Condon start (:meth:`initial_state`) at the times ``t`` (atomic units): two-site
        TDVP with ``n_steps`` steps per interval and at most ``max_bond`` (``method="mps"``), or the dense vector
        (``"dense"``, exact up to Krylov's tolerance).  Returns ``rho`` (n_t, n, n), the norm, the largest bond
        dimension and the discarded weight; with ``observe_modes`` the mean coordinates <q_k> and the occupations of the
        highest basis state of every mode (the truncation's check)."""
        tt = np.asarray(t, float)
        W, lay = self.mpo(n_basis, electronic_site)
        e = lay["electronic"]
        psi0 = self.initial_state(electronic, n_basis, electronic_site)
        ops = [oscillator_operators(nb) for nb in lay["n_basis"]]

        def observe(st: Any, tt: float) -> dict[str, Any]:
            from ..tensornet import reduced_density_matrix
            out: dict[str, Any] = {"rho": reduced_density_matrix(st, e)}
            if observe_modes:
                qs, edge = [], []
                for k in range(self.n_modes):
                    r = reduced_density_matrix(st, lay["mode_site"][k])
                    qs.append(float(np.real(np.trace(r @ ops[k]["q"]))))
                    edge.append(float(np.real(r[-1, -1])))
                out["q"], out["edge"] = qs, edge
            return out
        if method == "mps":
            from ..tensornet import tdvp_evolve
            res = tdvp_evolve(psi0, W, t, n_steps=n_steps, max_bond=max_bond, cutoff=cutoff, observe=observe)
            obs = res["observed"]
            info = {"max_bond": res["max_bond"], "discarded": res["discarded"]}
        elif method == "dense":
            from scipy.sparse.linalg import expm_multiply
            H = W.dense()
            v = psi0.to_dense(budget=int(np.prod(lay["dims"])) + 1)
            dims = lay["dims"]
            obs = []
            for j in range(tt.size):
                if j:
                    v = expm_multiply(-1j * (tt[j] - tt[j - 1]) * H, v)
                X = np.moveaxis(v.reshape(dims), e, 0).reshape(dims[e], -1)
                o: dict[str, Any] = {"rho": X @ X.conj().T}
                if observe_modes:
                    qs, edge = [], []
                    for k in range(self.n_modes):
                        Y = np.moveaxis(v.reshape(dims), lay["mode_site"][k], 0).reshape(dims[lay["mode_site"][k]], -1)
                        r = Y @ Y.conj().T
                        qs.append(float(np.real(np.trace(r @ ops[k]["q"]))))
                        edge.append(float(np.real(r[-1, -1])))
                    o["q"], o["edge"] = qs, edge
                obs.append(o)
            info = {"max_bond": None, "discarded": 0.0}
        else:
            raise ValueError("method is mps or dense")
        rho = np.array([o["rho"] for o in obs])
        out = {"t": tt, "rho": rho, "norm": np.real(np.einsum("tii->t", rho)), "layout": lay, **info}
        if observe_modes:
            out["q"] = np.array([o["q"] for o in obs])
            out["edge"] = np.array([o["edge"] for o in obs])
        return out


def tetrahedral_t2_model(states: dict[str, Any], omega: dict[str, float], *, mode_types: Sequence[str] = ("a1_stretch", "e_bend", "t2_bend", "t2_stretch")) -> VibronicModel:
    """A vibronic model of T2 states of a tetrahedral XY4 molecule (module docstring): ``states`` maps a label to the
    state's vertical energy ``E`` and, per mode type of ``mode_types`` (``XY4_MODE_TYPES``), a pair (coupling, gamma):
    for the a1 stretch the gradient kappa, for the e and t2 modes the Jahn-Teller constant F (its sign relative to the
    other states' matters), and the isotropic curvature change gamma (hartree).  ``omega`` maps the mode types to the
    reference's frequencies.  The states' components are x, y, z in order (3 per state); the modes every component of
    every type, in the order of ``mode_types`` (a1; theta, epsilon; xi, eta, zeta)."""
    labels, energies = [], []
    for lab, st in states.items():
        for c in "xyz":
            labels.append(f"{lab}_{c}")
            energies.append(float(st["E"]))
    n = len(labels)
    sym = {name: (s_, deg) for name, s_, deg in XY4_MODE_TYPES}
    lin, quad, om, mlabels = [], [], [], []
    for name in mode_types:
        s_, deg = sym[name]
        mats = t2_coupling_matrices(s_)
        for ci in range(deg):
            L, Q = np.zeros((n, n)), np.zeros((n, n))
            for i, (lab, st) in enumerate(states.items()):
                cpl, gam = st.get(name, (0.0, 0.0))
                blk = slice(3 * i, 3 * i + 3)
                L[blk, blk] = float(cpl) * mats[ci]
                Q[blk, blk] = float(gam) * np.eye(3)
            lin.append(L)
            quad.append(Q)
            om.append(float(omega[name]))
            mlabels.append(f"{name}_{ci}")
    return VibronicModel(np.array(energies), np.array(om), np.array(lin), np.array(quad), labels, mlabels)
