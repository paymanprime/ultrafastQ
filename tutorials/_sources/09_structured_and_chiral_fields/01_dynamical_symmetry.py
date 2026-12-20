# %% [markdown]
# A driving field built from several colours $m\omega$ with polarization vectors $\boldsymbol\varepsilon_m$,
# $\mathbf E(t) = \sum_m \mathrm{Re}[\boldsymbol\varepsilon_m e^{-im\omega t}]$, often has a **dynamical symmetry**: an
# orthogonal operation $R$ (a rotation, a reflection or the inversion) combined with a time shift $\tau$ that leaves it
# unchanged, $R\,\mathbf E(t+\tau) = \mathbf E(t)$. Component by component this reads
#
# $$R\,\boldsymbol\varepsilon_m = e^{im\omega\tau}\,\boldsymbol\varepsilon_m \quad\text{for every } m .$$
#
# A medium that shares the operation (an isotropic gas shares every rotation and reflection) can only emit, at
# harmonic $q$, dipoles $\mathbf d_q$ with $R\,\mathbf d_q = e^{iq\omega\tau}\mathbf d_q$. The allowed orders and their
# polarizations follow from the symmetry alone, with no model of the medium. This notebook derives them with
# `ultrafastq.symmetry` for the fields of this chapter.
#
# **You will learn**
# - how to describe a field by its components and read off its symmetry, its selection rules and the polarization of
#   each allowed order;
# - why counter-rotating circular colours $\omega$ and $r\omega$ allow only $q = k(r+1) \pm 1$, with alternating helicity,
#   and what co-rotating colours, several linear colours and colours with a common factor allow;
# - how the three-dimensional group engine finds every operation, proper and improper, and where its finite search
#   stops seeing a symmetry;
# - how to measure how far a spectrum departs from the rules.
#
# Library modules used: `ultrafastq.symmetry`, `ultrafastq.structured_light`, `ultrafastq.viz`.

# %%
import numpy as np
import matplotlib.pyplot as plt
import ultrafastq as uq
from ultrafastq import viz

plt.rcParams.update({"figure.dpi": 90, "savefig.dpi": 90, "figure.figsize": (6.4, 3.6),
                     "axes.grid": True, "grid.alpha": 0.3})
viz.notebook()                          # viz figures display once, as PNG
print(f"ultrafastq {uq.__version__}")

# %% [markdown]
# ## 1. Field components and the photon-number lattice
#
# `FieldComponent(m, helicity)` is one colour $m\omega$ with helicity $+1$ (rotating counterclockwise seen from the
# propagation axis), $-1$ (clockwise) or $0$ (linear, which contains both). A rotation by $\theta$ about the propagation
# axis combined with a time shift $\tau$ multiplies the circular part $(\sigma, m)$ of a colour by
# $e^{-i(\sigma\theta + m\omega\tau)}$, and a harmonic of helicity $s$ at order $q$ by $e^{-i(s\theta + q\omega\tau)}$.
# The harmonic is therefore allowed exactly when $(s, q)$ is an integer combination of the colours' $(\sigma, m)$: when
# it can be made by absorbing and emitting photons of the colours with their spins added up. `symmetry_from_field`
# builds this **photon-number lattice** and reads off the rotational order $N$ of the symmetry, the time translation
# $T/g$ (the field repeats after $T/g$, with $g$ the greatest common divisor of the $m$), and `selection_rules` lists
# the allowed orders with their helicity. For counter-rotating colours $m_+\omega$ and $m_-\omega$ without a common
# factor, $N = m_+ + m_-$, and the allowed orders are $q \equiv +m_+$ (helicity $+1$) and $q \equiv -m_+$ (helicity $-1$)
# modulo $N$; for $(\omega, r\omega)$ this is $q = k(r+1) \pm 1$. `structured_light.bicircular_allowed_harmonics` obtains
# the orders of $(\omega, r\omega)$ from an explicit photon count instead (notebook 9.2), so the two routes can be
# compared.

# %%
from ultrafastq.symmetry import FieldComponent, selection_rules, symmetry_from_field
from ultrafastq.structured_light import bicircular_allowed_harmonics

pairs = {"w (+) and 2w (-)": (1, 2), "w (+) and 3w (-)": (1, 3), "2w (+) and 3w (-)": (2, 3)}
rules = {}
for name, (mp, mm) in pairs.items():
    sym = symmetry_from_field([FieldComponent(mp, +1), FieldComponent(mm, -1)])
    rules[name] = selection_rules(sym, 14)
    hel = "".join("+" if rules[name]["helicity"][q] > 0 else "-" for q in rules[name]["allowed"])
    print(f"{name:18s} C_{sym.order}: allowed {rules[name]['allowed']}")
    print(f"{'':18s}      helicities {hel}, forbidden {rules[name]['forbidden']}")
for r in (2, 3):
    photon = bicircular_allowed_harmonics(14, r=r)
    print(f"photon counting (w, {r}w): allowed {photon['allowed']}")

# %% [markdown]
# The selection rules of the first field, $\omega$ ($\sigma^+$) with $2\omega$ ($\sigma^-$), as the
# `selection_rules` view draws them from its symmetry: $C_3$, so the orders $3k + 1$ are allowed with the helicity
# of $\omega$, the orders $3k + 2$ with that of $2\omega$, and every third order is forbidden: the first line of the
# table above.

# %%
viz.mechanism(symmetry_from_field([FieldComponent(1, +1), FieldComponent(2, -1)]), "selection_rules", n_max=14)

# %% [markdown]
# The $2\omega$-$3\omega$ pair shows why the rule is $q \equiv \pm m_+$ and not $q = kN \pm 1$: its orders are
# $2, 3, 7, 8, 12, 13$, and $q = 1$ (one photon $3\omega$ out, one $2\omega$ back) would need a spin change of 2.
#
# The same lattice covers every planar combination. The helicity entry is $+1$ or $-1$ when one helicity alone is
# allowed (a circular harmonic), $0$ when both are and a mirror symmetry of the field makes the harmonic linear (every
# colour linear, along one axis or along two perpendicular axes with a matching time shift; a colour of helicity $0$
# lies along $x$, one along another axis is given as its two circular parts), and `None` when both helicities are
# allowed and no symmetry fixes their ratio (an elliptical harmonic in general). The lattice gives no direction of a
# linear harmonic: the group engine of section 3 does. The cases below:
# - a single **linear** colour keeps the half-cycle symmetry $t \to t + T/2$, $\mathbf E \to -\mathbf E$: odd orders,
#   linearly polarized; a single **circular** colour is unchanged by every rotation with a matching time shift ($C_\infty$)
#   and allows only the fundamental;
# - **co-rotating** $\omega + 2\omega$ has no rotational symmetry: every order, both helicities; co-rotating
#   $\omega + 3\omega$ keeps a two-fold one (odd orders);
# - **parallel linear** $\omega + 2\omega$ loses the half-cycle symmetry: every order, while $\omega + 3\omega$ keeps it;
# - **a common factor**: $2\omega$ and $4\omega$ counter-rotating is the $\omega$-$2\omega$ trefoil at twice the frequency;
#   its field repeats after $T/2$, so only even orders appear, $2(3k \pm 1)$;
# - a circular colour on a **crystal** of rotational order $N_c$ (an option of the same function) gives $q = kN_c \pm 1$;
#   the solids of [chapter 4](../04_solids_and_quantum_materials/README.md) use that rule.

# %%
SYMBOL = {+1: "+", -1: "-", 0: "l", None: "b"}       # circular +, circular -, linear, both helicities (ratio free)
cases = {"linear w": ([FieldComponent(1, 0)], {}),
         "circular w": ([FieldComponent(1, +1)], {}),
         "co-rotating w + 2w": ([FieldComponent(1, +1), FieldComponent(2, +1)], {}),
         "co-rotating w + 3w": ([FieldComponent(1, +1), FieldComponent(3, +1)], {}),
         "linear w + 2w": ([FieldComponent(1, 0), FieldComponent(2, 0)], {}),
         "linear w + 3w": ([FieldComponent(1, 0), FieldComponent(3, 0)], {}),
         "2w (+) and 4w (-)": ([FieldComponent(2, +1), FieldComponent(4, -1)], {}),
         "circular w, C6 crystal": ([FieldComponent(1, +1)], {"crystal_order": 6})}
case_rules = {}
for name, (comps, kw) in cases.items():
    sym = symmetry_from_field(comps, **kw)
    rr = case_rules[name] = selection_rules(sym, 14)
    row = "".join(SYMBOL[rr["helicity"][q]] if q in rr["helicity"] else "." for q in range(1, 15))
    order = "C_inf" if sym.order is None else f"C_{sym.order}"
    period = "T" if rr["period_divisor"] == 1 else f"T/{rr['period_divisor']}"
    print(f"{name:23s} {sym.kind:10s} {order:5s}  period {period:3s}  q = 1..14: {row}")

# %% [markdown]
# ## 2. Seeing the symmetry
#
# The counter-rotating pairs trace closed curves with $N$-fold rotational symmetry: the trefoil of $\omega$-$2\omega$,
# the square of $\omega$-$3\omega$ and the five-pointed star of $2\omega$-$3\omega$. The cell checks the dynamical symmetry
# directly: rotating the field vector by $2\pi/N$ and shifting time by the right fraction of the period $T = 2\pi/\omega$
# gives the field back.

# %%
from fractions import Fraction


def bicircular_xy(t, mp, mm, omega=1.0):
    """Equal-amplitude counter-rotating colours m+ omega (counterclockwise) and m- omega (clockwise), in the x-y plane."""
    ex = np.cos(mp * omega * t) + np.cos(mm * omega * t)
    ey = np.sin(mp * omega * t) - np.sin(mm * omega * t)
    return np.stack([ex, ey])


def rotation(angle):
    return np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])


t = np.linspace(0.0, 2 * np.pi, 2001)                  # one period of the fundamental (omega = 1)
fig, axes = plt.subplots(1, 3, figsize=(9.0, 3.2))
symmetry_error = {}
for ax, (name, (mp, mm)) in zip(axes, pairs.items()):
    N = rules[name]["order"]
    E = bicircular_xy(t, mp, mm)
    # look for the time shift that, with a rotation by 2 pi / N, maps the field onto itself
    errs = [np.abs(rotation(2 * np.pi / N) @ bicircular_xy(t + 2 * np.pi * k / (12 * N), mp, mm) - E).max()
            for k in range(12 * N)]
    k_best = int(np.argmin(errs))
    symmetry_error[name] = errs[k_best]
    ax.plot(E[0], E[1], lw=1.2)
    ax.set(aspect="equal", title=f"{name}: C$_{N}$", xlabel="$E_x$ (arb. u.)", ylabel="$E_y$ (arb. u.)")
    print(f"{name:18s} R(2pi/{N}) E(t + {Fraction(k_best, 12 * N)} T) = E(t) within {errs[k_best]:.1e}")
fig.tight_layout()

# %% [markdown]
# ## 3. The full group: rotations, reflections and time shifts in three dimensions
#
# The lattice of section 1 describes planar fields and the emission in their plane. For any three-dimensional
# polarization, and for the reflections that tell achiral from chiral media (notebook 9.4),
# `symmetry.dynamical_symmetry_group` takes the components as pairs $(m, \boldsymbol\varepsilon_m)$ with complex
# polarization vectors and searches rotations about the coordinate axes by $2\pi k/N$ ($N \le$ `max_order`), the
# inversion, the three coordinate mirrors and their products, with time shifts in multiples of $T/$`time_steps`. The
# search is finite: a symmetry $C_N$ with a time shift $T/N$ is found only when $N \le$ `max_order` and $N$ divides
# `time_steps`. The defaults (12 and 24, a few tens of milliseconds per call) find $N = 1, 2, 3, 4, 6, 8, 12$. For the
# $\omega$-$2\omega$ field the group has six operations: the identity, the rotations by $+120^\circ$ and $-120^\circ$
# with time shifts of $2T/3$ and $T/3$, and the same three combined with the mirror $z \to -z$ of the field's plane.

# %%
import time

from ultrafastq.symmetry import channel_dimension, dynamical_symmetry_group

KW = dict(max_order=12, time_steps=24)                # the defaults, written out
x, y, z = np.eye(3)
s_plus, s_minus = (x + 1j * y) / np.sqrt(2), (x - 1j * y) / np.sqrt(2)     # counterclockwise and clockwise
t0 = time.perf_counter()
group = dynamical_symmetry_group([(1, s_plus), (2, s_minus)], **KW)
print(f"{len(group)} operations of the counter-rotating w-2w field ({1e3 * (time.perf_counter() - t0):.0f} ms):")
for g in group:
    angle = np.degrees(np.arctan2(g["R"][1, 0], g["R"][0, 0]))
    kind = "rotation" if g["proper"] else "rotation x mirror z"
    print(f"  {kind:20s} angle {angle:+7.1f} deg, det {np.linalg.det(g['R']):+.0f}, time shift {g['tau']:.4f} T")

# %% [markdown]
# For each order $q$, the dipoles a medium may emit form the common eigenspace of all operations it shares with the
# field, $R\,\mathbf d_q = e^{2\pi i q\tau}\mathbf d_q$; `channel_dimension` returns its dimension, for an isotropic
# achiral medium (`medium="achiral"`, every operation) or a chiral one (`"chiral"`, proper rotations only). The small
# helper below also returns a basis of that eigenspace, so that the allowed polarization can be named: a dipole
# $\propto(1, i, 0)$ rotates counterclockwise ($\sigma_+$), $\propto(1, -i, 0)$ clockwise ($\sigma_-$).

# %%
def channel_basis(group, q, medium="achiral"):
    """Orthonormal basis (columns) of the dipoles allowed at order q by the operations the medium shares."""
    ops = [g for g in group if medium == "achiral" or g["proper"]]
    A = np.vstack([g["R"] - np.exp(2j * np.pi * q * g["tau"]) * np.eye(3) for g in ops])
    _, s, vh = np.linalg.svd(A)
    return vh[int(np.sum(s > 1e-8)):].conj().T


def label(basis):
    """A short name for an allowed polarization subspace."""
    if basis.shape[1] == 0:
        return ""
    if basis.shape[1] > 1:
        return {2: "2D", 3: "3D"}[basis.shape[1]]
    v = basis[:, 0] / np.linalg.norm(basis[:, 0])
    for name, ref in (("s+", s_plus), ("s-", s_minus), ("x", x), ("y", y), ("z", z)):
        if abs(abs(np.vdot(ref, v)) - 1) < 1e-9:
            return name
    return "1D"


for q in range(1, 10):
    b = channel_basis(group, q)
    assert b.shape[1] == channel_dimension(group, q, medium="achiral")
    print(f"q = {q}: dimension {b.shape[1]}  {label(b) or 'forbidden'}")

# %% [markdown]
# ## 4. The two engines side by side
#
# For planar fields both engines must agree, the group engine adding the direction of linear harmonics. The table runs
# the group engine on eight fields: the counter-rotating pairs, co-rotating $\omega + 2\omega$, one linear colour,
# parallel linear $\omega + 2\omega$ and $\omega + 3\omega$, and **orthogonal** $\omega$ along $x$ with $2\omega$ along
# $y$, where the operation $x \to -x$ with $t \to t + T/2$ remains, so odd orders are polarized along $x$ and even orders
# along $y$ (the field of notebook 9.3, solved there in the 3D time-dependent Schrödinger equation); the lattice takes
# the colour along $y$ as its two circular parts with opposite amplitudes and reports linear harmonics because this
# field keeps a mirror, but orthogonal $\omega$-$3\omega$ keeps none and emits elliptical odd harmonics (notebook 9.13). The $2\omega$-$3\omega$
# star needs time shifts in fifths of a period, so its row uses `time_steps=60`; with the defaults the search would find
# only the identity and the mirror of the plane, and allow every order.

# %%
fields = {
    "w(+) + 2w(-)": ([(1, s_plus), (2, s_minus)], [FieldComponent(1, +1), FieldComponent(2, -1)]),
    "w(+) + 3w(-)": ([(1, s_plus), (3, s_minus)], [FieldComponent(1, +1), FieldComponent(3, -1)]),
    "2w(+) + 3w(-)": ([(2, s_plus), (3, s_minus)], [FieldComponent(2, +1), FieldComponent(3, -1)]),
    "w(+) + 2w(+)": ([(1, s_plus), (2, s_plus)], [FieldComponent(1, +1), FieldComponent(2, +1)]),
    "w x": ([(1, x)], [FieldComponent(1, 0)]),
    "w x + 2w x": ([(1, x), (2, x)], [FieldComponent(1, 0), FieldComponent(2, 0)]),
    "w x + 3w x": ([(1, x), (3, x)], [FieldComponent(1, 0), FieldComponent(3, 0)]),
    "w x + 2w y": ([(1, x), (2, y)], [FieldComponent(1, 0), FieldComponent(2, +1), FieldComponent(2, -1, -1.0)]),
}
settings = {name: (dict(max_order=6, time_steps=60) if name == "2w(+) + 3w(-)" else KW) for name in fields}
q_max = 12
table = {name: [label(channel_basis(dynamical_symmetry_group(vecs, **settings[name]), q)) for q in range(1, q_max + 1)]
         for name, (vecs, _) in fields.items()}
exact = {name: selection_rules(symmetry_from_field(comps), q_max)["helicity"] for name, (_, comps) in fields.items()}
EXPECT = {"s+": +1, "s-": -1, "x": 0, "y": 0, "2D": None}
agree = {name: all((q in exact[name]) == bool(c) and (not c or EXPECT[c] == exact[name][q])
                   for q, c in zip(range(1, q_max + 1), table[name])) for name in fields}
print(f"{'field':14s} " + " ".join(f"{q:>3d}" for q in range(1, q_max + 1)) + "   lattice rules agree")
for name, row in table.items():
    print(f"{name:14s} " + " ".join(f"{(c or '.'):>3s}" for c in row) + f"   {agree[name]}")

# %%
from matplotlib.colors import ListedColormap

colours = {"": 0, "x": 1, "y": 2, "s+": 3, "s-": 4, "2D": 5}
grid = np.array([[colours.get(c, 6) for c in row] for row in table.values()])
fig, ax = plt.subplots(figsize=(7.4, 3.8))
cmap = ListedColormap(["white", "tab:blue", "tab:orange", "tab:green", "tab:red", "tab:purple", "grey"])
ax.imshow(grid, cmap=cmap, vmin=-0.5, vmax=6.5, aspect="auto")
for i, row in enumerate(table.values()):
    for j, c in enumerate(row):
        ax.text(j, i, c, ha="center", va="center", fontsize=7, color="white" if c else "black")
ax.set_xticks(range(q_max), [str(q) for q in range(1, q_max + 1)])
ax.set_yticks(range(len(table)), list(table))
ax.set(xlabel="harmonic order q", title="Allowed polarization of each order (blank: forbidden)")
ax.grid(False)
fig.tight_layout()

# %% [markdown]
# The finite search matters only where a symmetry falls outside it. A single circular colour is symmetric under every
# rotation; the defaults contain rotations up to 12-fold with shifts in 24ths of a period, which generate $C_{24}$, so the
# group engine leaves $q = 23$ and $25$ open, and `max_order=6, time_steps=12` (which generate $C_{12}$) already leave
# $q = 11$ open. The lattice of section 1 knows the continuous symmetry and allows only the fundamental.

# %%
finite = {}
for kw in (KW, dict(max_order=6, time_steps=12)):
    g_circ = dynamical_symmetry_group([(1, s_plus)], **kw)
    finite[kw["time_steps"]] = [q for q in range(1, 30) if channel_dimension(g_circ, q) > 0]
    print(f"circular w, max_order = {kw['max_order']:2d}, time_steps = {kw['time_steps']}: open orders below 30: "
          f"{finite[kw['time_steps']]}")
print(f"lattice of symmetry_from_field: {selection_rules(symmetry_from_field([FieldComponent(1, +1)]), 29)['allowed']}")

# %% [markdown]
# ## 5. How far a spectrum is from the rules
#
# `breaking_witness` returns the fraction of a spectrum's yield that sits in orders the symmetry forbids: zero for an
# exactly symmetric drive. Below, a model $\omega$-$2\omega$ spectrum with a weak contamination of the $3n$ lines, of the
# kind a finite pulse envelope or a fluctuating field produces (notebooks 9.2 and 9.11).

# %%
from ultrafastq.symmetry import breaking_witness

sym_w2w = symmetry_from_field([FieldComponent(1, +1), FieldComponent(2, -1)])
clean = {q: (1.0 if q % 3 else 0.0) * np.exp(-q / 6) for q in range(1, 15)}
leaky = {q: v if q % 3 else 2e-3 * np.exp(-q / 6) for q, v in clean.items()}
w_clean, w_leaky = breaking_witness(sym_w2w, clean), breaking_witness(sym_w2w, leaky)
planted = sum(leaky[q] for q in leaky if q % 3 == 0) / sum(leaky.values())
print(f"forbidden fraction, symmetric spectrum:   {w_clean['forbidden_fraction']:.2e}")
print(f"forbidden fraction, contaminated spectrum: {w_leaky['forbidden_fraction']:.3e} "
      f"(planted {planted:.3e}) in orders {w_leaky['forbidden_orders']}")

# %% [markdown]
# ## Checks
#
# The symmetry orders and helicities of the counter-rotating pairs against the closed form $q \equiv \pm m_+ \pmod N$
# and against the photon-counting rule of `structured_light`; the cases of section 1 (co-rotating, multi-colour linear,
# the common factor of $2\omega$-$4\omega$, the crystal); the numerical rotation-plus-shift test of section 2; the six
# operations of the $\omega$-$2\omega$ group and its helicity eigenvectors; the agreement of the two engines and the
# polarizations of section 4; the finite search on a circular colour; the witness.

# %%
for name, (mp, mm) in pairs.items():
    N = mp + mm                                           # coprime pairs
    assert rules[name]["order"] == N and rules[name]["period_divisor"] == 1
    assert rules[name]["allowed"] == [q for q in range(1, 15) if q % N in (mp % N, mm % N)]
    assert all(rules[name]["helicity"][q] == (+1 if q % N == mp % N else -1) for q in rules[name]["allowed"])
    assert symmetry_error[name] < 1e-12
assert rules["2w (+) and 3w (-)"]["allowed"] == [2, 3, 7, 8, 12, 13]
for name, r in (("w (+) and 2w (-)", 2), ("w (+) and 3w (-)", 3)):
    assert rules[name]["allowed"] == bicircular_allowed_harmonics(14, r=r)["allowed"]
assert case_rules["linear w"]["allowed"] == list(range(1, 15, 2)) and set(case_rules["linear w"]["helicity"].values()) == {0}
assert case_rules["circular w"]["allowed"] == [1]
assert case_rules["co-rotating w + 2w"]["allowed"] == list(range(1, 15))
assert all(h is None for h in case_rules["co-rotating w + 2w"]["helicity"].values())
assert case_rules["co-rotating w + 3w"]["allowed"] == list(range(1, 15, 2))
assert case_rules["linear w + 2w"]["allowed"] == list(range(1, 15)) and set(case_rules["linear w + 2w"]["helicity"].values()) == {0}
assert case_rules["linear w + 3w"]["allowed"] == list(range(1, 15, 2))
assert case_rules["2w (+) and 4w (-)"]["allowed"] == [2, 4, 8, 10, 14] and case_rules["2w (+) and 4w (-)"]["period_divisor"] == 2
assert [case_rules["2w (+) and 4w (-)"]["helicity"][q] for q in (2, 4, 8, 10, 14)] == [1, -1, 1, -1, 1]
assert case_rules["circular w, C6 crystal"]["allowed"] == [1, 5, 7, 11, 13]
assert len(group) == 6 and sum(not g["proper"] for g in group) == 3
assert all(agree.values())
assert table["w(+) + 2w(-)"][:9] == ["s+", "s-", "", "s+", "s-", "", "s+", "s-", ""]
assert table["2w(+) + 3w(-)"] == ["", "s+", "s-", "", "", "", "s+", "s-", "", "", "", "s+"]
assert all(c == "2D" for c in table["w(+) + 2w(+)"])
assert table["w x + 2w x"] == ["x"] * q_max
assert table["w x + 3w x"] == ["x" if q % 2 else "" for q in range(1, q_max + 1)]
assert table["w x + 2w y"] == ["x" if q % 2 else "y" for q in range(1, q_max + 1)]
assert table["w(+) + 3w(-)"] == [("s+" if q % 4 == 1 else "s-") if q % 2 else "" for q in range(1, q_max + 1)]
assert finite[24] == [1, 23, 25] and finite[12] == [1, 11, 13, 23, 25]       # C24 and C12, the subgroups searched
assert w_clean["forbidden_fraction"] == 0.0 and abs(w_leaky["forbidden_fraction"] - planted) < 1e-15
print("All checks passed")

# %% [markdown]
# ## Summary and where next
#
# - A dynamical symmetry $(R, \tau)$ of the field, $R\boldsymbol\varepsilon_m = e^{im\omega\tau}\boldsymbol\varepsilon_m$,
#   restricts the dipoles of every harmonic of a medium that shares it, $R\mathbf d_q = e^{iq\omega\tau}\mathbf d_q$.
# - `symmetry_from_field` turns the colours into a photon-number lattice and `selection_rules` lists the allowed orders
#   of any planar combination, with helicity $\pm1$, $0$ (linear) or `None` (both helicities, ratio free), and the time
#   translation $T/g$ of colours with a common factor.
# - Counter-rotating colours $m_+\omega$, $m_-\omega$ without a common factor have a $C_N$ symmetry with $N = m_+ + m_-$
#   and allow $q \equiv \pm m_+ \pmod N$ with alternating helicity, $q = k(r+1) \pm 1$ for $(\omega, r\omega)$.
# - `dynamical_symmetry_group` finds every operation, proper and improper, of any combination of colours within its
#   search ($C_N$ with $N \le$ `max_order` and $N$ dividing `time_steps`), and with `channel_dimension` it gives the
#   allowed polarization of each order.
# - Next: the bicircular field in detail, with the rules checked ab initio for hydrogen
#   ([9.2](02_bicircular_fields.ipynb)); orthogonal $\omega$-$2\omega$ fields in the 3D TDSE
#   ([9.3](03_two_colour_vector_tdse.ipynb)); the improper operations and chiral media ([9.4](04_chiral_media.ipynb)).
