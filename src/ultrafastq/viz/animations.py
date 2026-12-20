# SPDX-License-Identifier: MIT
"""Animations: three views where motion is the point.

* ``three_step``: 30 frames over one optical cycle of E(t) = E0 cos ωt. The electrons born so far, on the paths that
  ``semiclassical.classical_paths`` gives them, and the return energies of those back at the nucleus, against the
  curve of ``semiclassical.classical_trajectories`` (whose maximum is 3.17 U_p).
* ``wigner_loss``: 30 frames of an odd cat (β = 2) in a loss channel, its transmission η from 1 down to 0.5: the
  Wigner function of ``nongaussian.SumOfGaussians.coherent_superposition(...).loss(η)`` on one colour scale, and
  πW(0, 0) against η (−1 at η = 1; its negativity at the origin vanishes at η = 0.5).
* ``attosecond_train``: 7 frames adding one odd order at a time, H13 to H25: the bursts of
  ``atto_interferometry.attosecond_trains.train_profile`` over one optical cycle, twice per cycle, narrowing as orders
  are added (two orders beat into bursts of exactly T/4, the check of the second frame).

Each frame is a :class:`~ultrafastq.viz.MechanismScene` (plain data), and the frames make a
:class:`~ultrafastq.viz.FrameSet`, so that tests check the physics frame by frame without pixels. The HTML is a
rendering: matplotlib's JavaScript player with the frames embedded (``Animation.to_html``, cached), JPEG frames for
the first two and PNG for the train, at 100 dpi in 5 × 3.2 in. ``Animation.strip(n)`` is a static row of n frames,
for print. At most :data:`~ultrafastq.viz.scene.MAX_FRAMES` frames and 1 MB of HTML.
"""

from __future__ import annotations

import dataclasses
import math
import os
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Callable, Literal, Mapping, Optional, Sequence

import numpy as np

from .scene import MAX_FRAMES, Axis, FrameSet, Mark, MechanismScene, Plot, Series

if TYPE_CHECKING:
    from matplotlib.figure import Figure

__all__ = ["AnimationSpec", "Animation", "animate", "list_animations", "ANIMATIONS", "MAX_HTML_BYTES"]

#: the largest HTML an animation may be
MAX_HTML_BYTES = 1_000_000
_HARTREE_EV = 27.211386245988
_AU_AS = 24.188843265857


@dataclass(frozen=True)
class AnimationSpec:
    """A registered animation: its name, the library functions its frames compute with, the parameter that varies
    from frame to frame, its default number of frames, its frames' encoding, its size and dpi, and its anchor test;
    ``frame_label`` names a frame by its value in a strip (``t = 0.50 T``), or ``strip_titles`` by its first panel's
    title (the train's "H13–H15: N = 2 orders", which names the N of its axis), and ``strip_extra`` appends the last
    frame's other panels to the strip under these headings (the panel a frame's check reads)."""

    name: str
    computes_with: tuple[str, ...]
    frame_param: str
    frames: int
    encoding: Literal["jpeg", "png"]
    size_in: tuple[float, float] = (5.0, 3.2)
    dpi: int = 100
    anchor: str = ""
    title: str = ""
    builder: Optional[Callable[..., FrameSet]] = None
    frame_label: Optional[Callable[[float], str]] = None
    strip_extra: tuple[str, ...] = ()
    strip_titles: bool = False


def _lab(text: str, source: str, anchor: str, provenance: str = "computed", value: Any = None) -> Any:
    from .scene import Label
    return Label(text=text, value=value, unit=None, source=source, provenance=provenance,  # type: ignore[arg-type]
                 anchor=anchor, role="param")


def _param(name: str, value: Any, given: Mapping[str, Any], anim: str, text: str) -> Any:
    prov = "set" if name in given else "default"
    return _lab(text, f"{anim}.{name}", "params", prov, value if isinstance(value, (int, float, str)) else str(value))


def _frame(anim: str, title: str, description: str, panels: Sequence[Any], params: Sequence[Any], model: str,
           checks: Sequence[Any] = (), computes: str = "", ncols: int = 2) -> MechanismScene:
    """A frame: its validity the worst of its checks, ``unknown`` without one (✓ needs a check, as for every view and
    result of the visual layer)."""
    from .mechanisms.validity import validity
    v = validity(model, checks)
    return MechanismScene(title=title, description=description, panels=tuple(panels), ncols=ncols,
                          view=f"animation:{anim}", parameters=tuple(params), validity=v,
                          caption=f"computed with {computes}")


# ---------------------------------------------------------------------------------------------------------------------
# three_step
# ---------------------------------------------------------------------------------------------------------------------

def _three_step(obj: Any, n: int, given: Mapping[str, Any]) -> FrameSet:
    from ..semiclassical import classical_paths, classical_trajectories, ponderomotive_energy
    from ..utils import intensity_wcm2_to_E0_au
    from .mechanisms.panels import mark, phase_ticks
    from .mechanisms.validity import check
    I = float(given.get("intensity_wcm2", 1.5e14))
    omega = float(given.get("omega", 0.057))
    Ip = float(given.get("Ip", 0.579))                                    # argon, as the static view three_step
    n_el = int(given.get("n_electrons", 12))
    E0 = float(intensity_wcm2_to_E0_au(I))
    Up = float(ponderomotive_energy(E0, omega))
    from ..semiclassical.qadk import keldysh_parameter
    from ..strong_field import barrier_suppression_field
    regime = [check("Keldysh γ", float(keldysh_parameter(E0, omega, Ip)), (0.0, 1.0),
                    "function:semiclassical.qadk.keldysh_parameter"),
              check("E0 / F_BSI", E0 / float(barrier_suppression_field(Ip, 1.0)), (0.0, 1.0),
                    "function:strong_field.barrier_suppression_field")]
    T = 2.0 * np.pi / omega
    ct = classical_trajectories(E0, omega, 2000, 4000)
    phase_all = np.asarray(ct["phase"], float)
    eret_all = np.asarray(ct["return_energy"], float)
    k_max = int(np.nanargmax(eret_all))
    # the electrons: births spread over the first quarter cycle after the crest (they return within the cycle),
    # the phase of the largest return energy among them
    phases = np.sort(np.unique(np.concatenate([np.linspace(0.06, 1.45, n_el - 1), [phase_all[k_max]]])))
    tk = np.linspace(0.0, T, n, endpoint=False) + T / n             # the frames' times: (k + 1) T / n
    t_fine = np.linspace(0.0, T, 600)
    fine = classical_paths(E0, omega, phases, t_fine)
    x_fine = np.asarray(fine["x"], float)
    x_at = np.asarray(classical_paths(E0, omega, phases, tk)["x"], float)     # where each electron is at t_k
    ret_idx = np.asarray(fine["return_index"])
    t_born = phases / omega
    # the returns root-found: classical_paths on per-electron grids inside the bracket of the first sign change,
    # twice
    lo = np.array([t_fine[max(int(r) - 1, 0)] if int(r) >= 0 else np.nan for r in ret_idx])
    hi = np.array([t_fine[int(r)] if int(r) >= 0 else np.nan for r in ret_idx])
    has = np.isfinite(lo)
    for _ in range(2):
        if not has.any():
            break
        u = np.linspace(0.0, 1.0, 400)
        grid = lo[has, None] + (hi[has] - lo[has])[:, None] * u[None, :]
        sub = np.asarray(classical_paths(E0, omega, phases[has], grid)["return_index"])
        j = np.clip(sub, 1, u.size - 1)
        lo_n, hi_n = grid[np.arange(j.size), j - 1], grid[np.arange(j.size), j]
        lo[has] = np.where(sub > 0, lo_n, lo[has])
        hi[has] = np.where(sub > 0, hi_n, hi[has])
    t_ret = np.where(has, 0.5 * (lo + hi), np.inf)
    # return energies of the drawn electrons, from classical_trajectories (the curve they lie on)
    e_ret = np.interp(phases, phase_all[np.isfinite(eret_all)], eret_all[np.isfinite(eret_all)]) / Up
    drawn = np.concatenate([x_fine[i, (t_fine >= t_born[i]) & (t_fine <= t_ret[i])] for i in range(len(phases))])
    lo_x, hi_x = float(np.nanmin(drawn)), float(np.nanmax(drawn))
    pad_x = 0.08 * max(hi_x - lo_x, 1.0)
    y_lim = (lo_x - pad_x, hi_x + 2.5 * pad_x)
    exact = 3.17314                                                        # the exact maximum (Up), a root of the
    #                                                                        return condition
    dev = abs(float(eret_all[k_max] / Up) - exact) / exact
    src_p, src_t = "semiclassical.classical_paths", "semiclassical.classical_trajectories"
    frames = []
    ok = np.isfinite(eret_all)
    ref = Series("line", {"x": phase_all[ok], "y": eret_all[ok] / Up}, "quiet", src_t,
                 label=_lab("all births", src_t, "return"), style="dashed")
    for k, t in enumerate(tk):
        born = t_born <= t + 1e-12
        series = []
        for i in np.flatnonzero(born):
            m = (t_fine >= t_born[i]) & (t_fine <= min(t, t_ret[i]))
            if m.sum() >= 2:
                series.append(Series("line", {"x": t_fine[m] / T, "y": x_fine[i, m]}, "electron", src_p,
                                     weight="fine"))
        out = born & (t < t_ret)                                          # on their way
        back = born & (t >= t_ret)                                        # returned by t_k
        if out.any():
            series.append(Series("scatter", {"x": np.full(int(out.sum()), t / T), "y": x_at[out, k],
                                             "phase": phases[out]}, "electron", src_p,
                                 label=_lab("electrons on their way", src_p, "paths")))
        p1 = Plot("paths", tuple(series), Axis("t / T", limits=(0.0, 1.0)),
                  Axis("x along the field (a.u.)", limits=y_lim),
                  # the time line unlabelled: the frame's title (and the strip's heading) names it; the view
                  # three_step's words
                  marks=(mark("hline", (0.0,), "the nucleus", "closed form: x = 0", anchor="paths",
                              role="quiet", style="dotted"),
                         mark("vline", (t / T,), "", "semiclassical.classical_paths",
                              anchor="paths", role="ink", style="solid")),
                  title="electrons born after the crest", legend=False)
        s2 = [ref]
        if back.any():
            s2.append(Series("scatter", {"x": phases[back], "y": e_ret[back]}, "electron", src_t,
                             label=_lab("returned by now", src_t, "return")))
        p2 = Plot("return", tuple(s2), Axis("birth phase ωt₀ (rad)", limits=(0.0, 1.6),
                                            ticks=phase_ticks(np.array([0.0, 0.5 * np.pi]))),
                  Axis("E_ret / U_p", limits=(0.0, 3.6)),
                  marks=(mark("hline", (exact,), "maximum 3.173 (exact)", "closed form: the return condition",
                              anchor="return", role="quiet", style="dashed", value=exact),),
                  title="return energy at the nucleus", legend=False)
        params = [_param("intensity_wcm2", I, given, "three_step", f"I = {I:.3g} W/cm²"),
                  _param("omega", omega, given, "three_step", f"ω = {omega:g} a.u."),
                  _param("Ip", Ip, given, "three_step", f"Ip = {Ip * 27.211386:.2f} eV"),
                  _lab(f"{int(back.sum())} of {int(born.sum())} born electrons back at the nucleus", src_p, "params"),
                  _lab(f"max E_ret = {float(eret_all[k_max] / Up):.4f} U_p on the {ct['phase'].size}-birth grid", src_t,
                       "params", "computed", float(eret_all[k_max] / Up))]
        frames.append(_frame("three_step", f"three steps at t = {t / T:.2f} T",
                             f"At t = {t / T:.2f} T: {int(born.sum())} electrons born, {int(back.sum())} back at the "
                             f"nucleus (I = {I:.3g} W/cm², ω = {omega:g} a.u.; Ip = {Ip * 27.211386:.2f} eV for the "
                             f"Keldysh parameter).",
                             (p1, p2), params,
                             "classical electrons born at rest at the origin in E0 cos ωt, no Coulomb force",
                             regime + [check("|max E_ret / U_p − 3.17314| / 3.17314", dev, (0.0, 0.01), src_t)],
                             computes=f"{src_p} · {src_t}"))
    return FrameSet("three_step", "t / T", tuple(float(t / T) for t in tk), tuple(frames))


# ---------------------------------------------------------------------------------------------------------------------
# wigner_loss
# ---------------------------------------------------------------------------------------------------------------------

def _sog(obj: Any, given: Mapping[str, Any]) -> tuple[Any, str, float]:
    from ..nongaussian import SumOfGaussians
    if obj is None:
        beta = float(given.get("beta", 2.0))
        return SumOfGaussians.coherent_superposition([beta, -beta], [1.0, -1.0]), f"the odd cat, β = {beta:g}", beta
    if isinstance(obj, SumOfGaussians):
        return obj, getattr(obj, "label", "") or "the state", float("nan")
    amps, coeffs = getattr(obj, "amplitudes", None), getattr(obj, "coefficients", getattr(obj, "coeffs", None))
    if amps is not None and coeffs is not None:
        return (SumOfGaussians.coherent_superposition(list(amps), list(coeffs)),
                f"the {type(obj).__name__}", float(abs(np.asarray(amps, complex)).max()))
    from .adapters import NotDrawable
    raise NotDrawable(f"wigner_loss animates a state that converts exactly to a SumOfGaussians (a SumOfGaussians, a "
                      f"qed.CoherentSuperposition); not a {type(obj).__name__}")


def _wigner_loss(obj: Any, n: int, given: Mapping[str, Any]) -> FrameSet:
    from .mechanisms.panels import mark, wigner_panel
    from .mechanisms.validity import check
    state, what, beta = _sog(obj, given)
    eta_min = float(given.get("eta_min", 0.5))
    n_grid = int(given.get("n_grid", 121))
    etas = np.linspace(1.0, eta_min, n)
    reach = max(3.0, (abs(beta) if math.isfinite(beta) else 2.0) * math.sqrt(2.0) + 2.5)
    x = np.linspace(-reach, reach, n_grid)
    src = "nongaussian.SumOfGaussians.loss"
    origin = np.zeros(1)
    states = [state.loss(float(e)) for e in etas]
    Ws = [np.asarray(s.wigner(x, x), float).T for s in states]          # its meshgrid is indexing="ij": rows = p
    w0 = np.array([float(np.asarray(s.wigner(origin, origin), float).ravel()[0]) for s in states])
    vmax = float(max(np.max(np.abs(W)) for W in Ws))
    eta_curve = np.linspace(1.0, min(eta_min, 0.5), 60)
    w0_curve = np.array([float(np.asarray(state.loss(float(e)).wigner(origin, origin), float).ravel()[0])
                         for e in eta_curve])
    closed = None
    if obj is None:                                  # the odd cat: πW(0, 0) in closed form
        b2 = beta * beta
        closed = (np.exp(-2 * etas * b2) - np.exp(-2 * (1 - etas) * b2)) / (1 - np.exp(-2 * b2))
    dxdp = float((x[1] - x[0]) ** 2)
    frames = []
    for k, (eta, W) in enumerate(zip(etas, Ws)):
        if closed is not None:
            chk = check("|πW(0, 0) − its closed form|", float(abs(np.pi * w0[k] - closed[k])), (0.0, 1e-9),
                        "nongaussian.SumOfGaussians.wigner")
        else:
            chk = check("|1 − ∫W dx dp| on the grid", float(abs(1.0 - W.sum() * dxdp)), (0.0, 0.01),
                        "nongaussian.SumOfGaussians.wigner")
        p1 = wigner_panel("wigner", x, x, W, "nongaussian.SumOfGaussians.wigner", title=f"W(x, p) at η = {eta:.3f}",
                          colorbar="W(x, p) (one scale for every frame)")
        img = dataclasses.replace(p1.series[0], data={**p1.series[0].data, "vmax": np.array([vmax])})
        p1 = dataclasses.replace(p1, series=(img,) + p1.series[1:])
        p2 = Plot("origin", (Series("line", {"x": eta_curve, "y": np.pi * w0_curve}, "quantum", src,
                                    label=_lab("πW(0, 0)", src, "origin")),),
                  # the ends padded, so that the first and the last frame's points are whole
                  Axis("transmission η", limits=(float(eta_curve[-1]) - 0.03, 1.03)),
                  Axis("πW(0, 0)", limits=(-1.05, 0.35)),
                  marks=(mark("point", (float(eta), float(np.pi * w0[k])),
                              f"{0.0 if abs(np.pi * w0[k]) < 5e-5 else np.pi * w0[k]:.4f}", src,
                              anchor="origin", role="ink", style="solid", value=float(np.pi * w0[k])),
                         mark("hline", (0.0,), "no negativity", "closed form: W = 0", anchor="origin",
                              role="quiet", style="dotted")),
                  title="the Wigner function at the origin", legend=False)
        w00 = float(np.pi * w0[k]) + 0.0                               # + 0.0: a signed zero prints as 0
        w00 = 0.0 if abs(w00) < 5e-5 else w00
        params = [_lab(f"transmission η = {eta:.3f}", src, "params", "computed", float(eta)),
                  _lab(f"πW(0, 0) = {w00:.6f}", "nongaussian.SumOfGaussians.wigner", "params", "computed", w00)]
        frames.append(_frame("wigner_loss", f"{what} through a loss channel of transmission η = {eta:.3f}",
                             f"The Wigner function of {what}, after a loss channel of transmission {eta:.3f}: "
                             f"πW(0, 0) = {w00:.4f}.", (p1, p2), params,
                             "the exact Gaussian-sum Wigner function of the lossy state", [chk],
                             computes=f"nongaussian.SumOfGaussians.coherent_superposition · {src} · "
                                      f"nongaussian.SumOfGaussians.wigner"))
    return FrameSet("wigner_loss", "eta", tuple(float(e) for e in etas), tuple(frames))


# ---------------------------------------------------------------------------------------------------------------------
# attosecond_train
# ---------------------------------------------------------------------------------------------------------------------

def _attosecond_train(obj: Any, n: int, given: Mapping[str, Any]) -> FrameSet:
    from ..atto_interferometry.attosecond_trains import train_profile
    from ..semiclassical import cutoff_energy
    from ..utils import intensity_wcm2_to_E0_au
    from .mechanisms.panels import mark
    from .mechanisms.validity import check, deviation_check
    I = float(given.get("intensity_wcm2", 1.5e14))
    Ip = float(given.get("Ip", 0.579))
    omega = float(given.get("omega", 0.057))
    q_min = int(given.get("q_min", 13))
    q_max = int(given.get("q_max", q_min + 2 * (n - 1)))
    orders_all = list(range(q_min, q_max + 1, 2))[:n]
    T_as = 2.0 * np.pi / omega * _AU_AS
    src = "atto_interferometry.attosecond_trains.train_profile"
    # the checks: the short branch exists only below the cutoff, and two orders beat into bursts of T/4
    q_cut = float(cutoff_energy(Ip, float(intensity_wcm2_to_E0_au(I)), omega)) / omega
    frames, values = [], []
    for k in range(1, len(orders_all) + 1):
        orders = orders_all[:k]
        values.append(float(orders[-1]))
        if k == 1:                                                         # one harmonic: a constant intensity
            t = np.linspace(0.0, 1.0, 400) * T_as
            y = np.ones_like(t)
            series = (Series("line", {"x": t / T_as, "y": y}, "harmonic", "closed form: one harmonic, |a|² = 1",
                             label=_lab(f"H{orders[0]} alone", "closed form: one harmonic, |a|² = 1", "train")),)
            marks: tuple[Mark, ...] = ()
            fwhm = float("nan")
        else:
            prof = train_profile(None, orders, I, Ip, omega)
            t = np.asarray(prof["t"], float) * _AU_AS
            P = np.asarray(prof["intensity"], float) / len(orders) ** 2             # in units of the in-phase peak
            tt = np.concatenate([t - T_as, t - T_as / 2, t, t + T_as / 2, t + T_as])  # the window's period is T/2
            pp = np.concatenate([P, P, P, P, P])
            keep = (tt >= 0.0) & (tt <= T_as)
            fwhm = float(prof["fwhm"]) * _AU_AS
            timing = float(prof["timing"]) * _AU_AS
            series = (Series("line", {"x": tt[keep] / T_as, "y": pp[keep]}, "harmonic", src,
                             label=_lab(f"H{orders[0]}–H{orders[-1]}", src, "train")),)
            # the burst nearest the middle of the window, whole inside it
            bursts = [timing % (T_as / 2) + j * T_as / 2 for j in range(-1, 3)]
            inside = [c for c in bursts if c - fwhm / 2 >= 0.0 and c + fwhm / 2 <= T_as] or bursts
            centre = min(inside, key=lambda c: abs(c - T_as / 2))
            marks = (mark("span", ((centre - fwhm / 2) / T_as, (centre + fwhm / 2) / T_as), f"FWHM {fwhm:.0f} as",
                          src, anchor="train", role="harmonic", value=fwhm),)
        p = Plot("train", series, Axis("t / T after the field maximum", limits=(0.0, 1.0)),
                 Axis("intensity / N²", limits=(0.0, 1.15)), marks=marks,
                 # N named where it is counted
                 title=f"{'H' + str(orders[0]) if k == 1 else f'H{orders[0]}–H{orders[-1]}'}: "
                       f"N = {k} order{'s' if k > 1 else ''}", legend=False)
        params = [_param("intensity_wcm2", I, given, "attosecond_train", f"I = {I:.3g} W/cm²"),
                  _lab(f"FWHM = {fwhm:.0f} as" if k > 1 else "one harmonic: no burst", src, "params", "computed",
                       fwhm if k > 1 else None)]
        desc = (f"The odd harmonics H{orders[0]}–H{orders[-1]} over one optical cycle: two bursts, FWHM {fwhm:.0f} "
                f"as." if k > 1 else f"Harmonic {orders[0]} alone: a constant intensity, no burst.")
        # the highest order against the cutoff, printed as the ratio it is
        checks = [check(f"H{orders[-1]} / H{q_cut:.1f}, the cutoff (Ip + 3.17 U_p)/ω", float(orders[-1]) / q_cut,
                        (0.0, 1.0), "semiclassical.cutoff_energy")]
        if k == 2:
            # two orders beat at 2ω: |E|² ∝ 1 + cos(2ωt + Δφ) for any phases, so the burst's FWHM is T/4 exactly (an
            # independent check of the width; the shot train's FWHM is the same computation and checked nothing)
            checks.append(deviation_check("|FWHM − T/4| of two orders (as)", fwhm, T_as / 4.0, 1e-3 * T_as / 4.0,
                                          "atto_interferometry.attosecond_trains.train_profile"))
        frames.append(_frame("attosecond_train", "an attosecond pulse train, order by order", desc, (p,), params,
                             "harmonic phases from the classical three-step return times of the short branch, a flat "
                             "plateau", checks, computes=f"{src} · atto_interferometry.attosecond_trains.emission_time",
                             ncols=1))
    return FrameSet("attosecond_train", "q_max", tuple(values), tuple(frames))


ANIMATIONS: dict[str, AnimationSpec] = {
    "three_step": AnimationSpec("three_step", ("semiclassical.classical_paths", "semiclassical.classical_trajectories",
                                               "semiclassical.ponderomotive_energy",
                                               "semiclassical.qadk.keldysh_parameter",
                                               "strong_field.barrier_suppression_field"), "t / T", 30, "jpeg",
                                anchor="tests/test_viz_animations.py::test_three_step_frames_follow_the_paths",
                                title="the three-step model over one optical cycle", builder=_three_step,
                                frame_label=lambda v: f"t = {v:.2f} T", strip_extra=("return energies",)),
    "wigner_loss": AnimationSpec("wigner_loss", ("nongaussian.SumOfGaussians.coherent_superposition",
                                                 "nongaussian.SumOfGaussians.loss", "nongaussian.SumOfGaussians.wigner"),
                                 "eta", 30, "jpeg",
                                 anchor="tests/test_viz_animations.py::test_wigner_loss_origin_follows_the_closed_form",
                                 title="a cat state through a loss channel", builder=_wigner_loss,
                                 frame_label=lambda v: f"η = {v:.2f}", strip_extra=("πW(0, 0) against η",)),
    "attosecond_train": AnimationSpec("attosecond_train", ("atto_interferometry.attosecond_trains.train_profile",
                                                           "atto_interferometry.attosecond_trains.emission_time",
                                                           "semiclassical.cutoff_energy"),
                                      "q_max", 7, "png",
                                      anchor="tests/test_viz_animations.py::test_attosecond_train_ends_at_shot_train",
                                      title="an attosecond pulse train, order by order", builder=_attosecond_train,
                                      frame_label=lambda v: f"up to H{int(round(v))}", strip_titles=True),
}


def list_animations() -> list[AnimationSpec]:
    """The registered animations."""
    return list(ANIMATIONS.values())


# ---------------------------------------------------------------------------------------------------------------------
# the animation
# ---------------------------------------------------------------------------------------------------------------------

class Animation:
    """An animation: its frames (``frames``, a :class:`FrameSet` of plain scenes), its spec and theme. ``to_html`` is
    matplotlib's JavaScript player with the frames embedded (cached); ``save(path)`` writes it; ``strip(n)`` is a
    static row of n frames."""

    def __init__(self, spec: AnimationSpec, frames: FrameSet, theme: str = "notebook", physics_ms: float = 0.0) -> None:
        self.spec, self.frames, self.theme, self.physics_ms = spec, frames, theme, physics_ms
        self._html: Optional[str] = None
        self.encode_ms: Optional[float] = None

    def __repr__(self) -> str:
        return (f"Animation({self.spec.name!r}, {len(self.frames.frames)} frames of {self.frames.param} "
                f"{self.frames.values[0]:g} to {self.frames.values[-1]:g})")

    def _figure(self) -> "Figure":
        from .render import _new_figure
        from .style import get_theme
        return _new_figure(self.spec.size_in[0], self.spec.size_in[1], get_theme(self.theme))

    def to_html(self) -> str:
        """The animation as HTML (matplotlib's ``to_jshtml``, its frames embedded in the spec's encoding at its dpi),
        computed once."""
        if self._html is not None:
            return self._html
        import matplotlib
        from matplotlib.animation import FuncAnimation

        from .render import render
        from .style import style
        t0 = time.perf_counter()
        fig = self._figure()
        # the frames as the player shows them: the panels with their badge and the validity's sentence; the
        # parameters and the caption stay in the scenes (and in the strip's caption), out of every frame's pixels
        frames = [dataclasses.replace(f, parameters=(), caption="", equations=()) for f in self.frames.frames]

        def update(i: int) -> list[Any]:
            fig.clear()
            ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
            render(frames[i], ax, theme=self.theme)
            return []
        with style(self.theme), matplotlib.rc_context({"animation.frame_format": self.spec.encoding,
                                                       "savefig.dpi": self.spec.dpi, "figure.dpi": self.spec.dpi,
                                                       "savefig.bbox": "standard"}):
            anim = FuncAnimation(fig, update, frames=len(frames), interval=1000.0 / 8.0, blit=False, repeat=True)
            html = anim.to_jshtml(fps=8 if self.spec.encoding == "jpeg" else 2, embed_frames=True, default_mode="loop")
            anim.event_source = None
        self.encode_ms = (time.perf_counter() - t0) * 1e3
        self._html = html
        return html

    def _repr_html_(self) -> str:
        return self.to_html()

    def save(self, path: "str | os.PathLike[str]") -> None:
        """Write the animation's HTML to ``path`` (``.html``)."""
        p = os.fspath(path)
        if not p.endswith((".html", ".htm")):
            raise ValueError(f"an animation is saved as HTML (its player and frames), not {os.path.splitext(p)[1]!r}")
        with open(p, "w", encoding="utf-8") as fh:
            fh.write(self.to_html())

    def strip(self, n: int = 5, *, width_in: Optional[float] = None) -> "Figure":
        """``n`` frames (evenly spaced, the first and the last among them), each its first panel under the frame's
        label, and the last frame's other panels after them under the headings of ``AnimationSpec.strip_extra`` (the
        panel a frame's check reads), for print: in rows of at most three cells, with the badge of the frames' worst
        validity."""
        import textwrap

        from .mechanism_render import STATUS_TOKEN, badge_text, render_mechanism
        from .render import _new_figure
        from .scene import worst_status
        from .style import get_theme, style
        t0 = time.perf_counter()
        th = get_theme(self.theme)
        frames = self.frames.frames
        n = max(1, min(int(n), len(frames)))
        idx = sorted({int(round(i)) for i in np.linspace(0, len(frames) - 1, n)})
        label = self.spec.frame_label or (lambda v, _p=self.frames.param: f"{_p} = {v:.3g}")

        def lean(f: Any, pnl: Any) -> Any:                    # a panel alone: the heading above names it
            bar = getattr(pnl, "colorbar", None)
            kw = {"colorbar": bar.split(" (")[0]} if isinstance(bar, str) else {}
            return dataclasses.replace(f, panels=(dataclasses.replace(pnl, title=None, **kw),), parameters=(),
                                       equations=(), title=None, caption=" ", validity=None)
        def heading(i: int) -> str:                          # the frame's label, or its first panel's title
            title = getattr(frames[i].panels[0], "title", None)
            return str(title) if self.spec.strip_titles and title else label(float(self.frames.values[i]))
        cells: list[tuple[str, Any, str]] = [(heading(i), lean(frames[i], frames[i].panels[0]), f"frame:{i}")
                                             for i in idx]
        last = frames[idx[-1]]
        for k, (pnl, heading) in enumerate(zip(last.panels[1:], self.spec.strip_extra), start=1):
            cells.append((heading, lean(last, pnl), f"frame:{idx[-1]}:{k}"))
        col = 2.1                                   # three cells a row fit a page (6.4 in) in every theme
        ncols = min(3, len(cells))
        nrows = -(-len(cells) // ncols)
        width = width_in or (0.1 + ncols * col)
        colw = (width - 0.1) / ncols
        small = float(th.sizes["small"])
        head = float(th.sizes["label"]) / 72.0 * 1.7
        body = 1.9 if th.name != "paper" else 1.4
        row = head + body + 0.12
        # the frames' worst validity, as the view's badge reads it (each frame states its own)
        shown = [frames[i] for i in idx]
        vals = [f.validity for f in shown if getattr(f, "validity", None) is not None]
        badge = None
        if vals:
            ws = worst_status(v.status for v in vals)
            badge = next(v for v in vals if v.status == ws)
        caption = f"{self.spec.title}. {last.description}"
        per_line = max(40, int((width - 0.1) * 72.0 / (small * 0.6)))
        lines = textwrap.wrap(caption, per_line) or [""]
        foot = small / 72.0 * (1.3 * len(lines) + 0.6)
        top = (float(th.sizes["label"]) / 72.0 * 1.6) if badge is not None else 0.0
        height = 0.05 + top + nrows * row + foot + 0.05
        with style(th.name):
            fig = _new_figure(width, height, th)
            ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
            ax.set_axis_off()
            if badge is not None:
                # the badge with the check that sets it
                from .mechanism_render import badge_reason
                ax.text(1.0 - 0.05 / width, 1.0 - (0.05 + top * 0.6) / height, badge_text(badge) + badge_reason(badge),
                        ha="right",
                        va="baseline", fontsize=small, color=th.tokens[STATUS_TOKEN[badge.status]],
                        transform=ax.transAxes, gid="badge")
            for j, (head_text, cell, gid) in enumerate(cells):
                r, c = divmod(j, ncols)
                x0 = 0.05 + c * colw
                y_top = height - 0.05 - top - r * row
                ax.text(x0 / width, (y_top - head * 0.62) / height, head_text, ha="left", va="baseline",
                        fontsize=float(th.sizes["label"]), fontweight="bold", color=th.tokens["ink"],
                        transform=ax.transAxes, gid=f"strip_{gid}")
                cax = ax.inset_axes((x0 / width, (y_top - head - body) / height, colw / width, body / height),
                                    transform=ax.transAxes)
                cax.set_gid(gid)
                render_mechanism(cell, cax, th)
            ax.text(0.05 / width, (0.05 + foot) / height, "\n".join(lines), ha="left", va="top",
                    fontsize=small, color=th.tokens["quiet"], transform=ax.transAxes, gid="caption",
                    linespacing=1.25)
        first_v, last_v = float(self.frames.values[idx[0]]), float(self.frames.values[idx[-1]])
        from .mechanisms.resolve import _with_badge
        fig.viz_record = {"kind": "strip", "name": self.spec.name, "object": None,  # type: ignore[attr-defined]
                          "params": {}, "badge": None if badge is None else badge.status,
                          "animation": self.spec.name, "frames": idx,
                          "ms": int(round((time.perf_counter() - t0) * 1e3)),
                          # and the badge the strip carries, with its reason
                          "description": _with_badge(f"{len(idx)} frames of the animation {self.spec.name} "
                                                     f"({self.spec.title}), from {label(first_v)} to {label(last_v)}: "
                                                     f"{last.description}", badge)}
        return fig


def animate(obj: Any = None, name: Optional[str] = None, *, frames: Optional[int] = None,
            theme: Optional[str] = None, **params: Any) -> Animation:
    """An animation of ``name`` (:func:`list_animations`): ``three_step`` (``intensity_wcm2``, ``omega``,
    ``n_electrons``), ``wigner_loss`` (``obj``: a SumOfGaussians or a qed.CoherentSuperposition, default the odd cat
    of ``beta`` = 2; ``eta_min``, ``n_grid``) or ``attosecond_train`` (``intensity_wcm2``, ``Ip``, ``omega``,
    ``q_min``); ``frames`` (at most 60) changes the number of frames."""
    if name is None:
        from ..nongaussian import SumOfGaussians
        if obj is not None and (isinstance(obj, SumOfGaussians) or hasattr(obj, "amplitudes")):
            name = "wigner_loss"
        else:
            raise TypeError(f"name the animation: one of {', '.join(ANIMATIONS)}")
    if name not in ANIMATIONS:
        raise KeyError(f"no animation {name!r}; the animations: {', '.join(ANIMATIONS)}")
    spec = ANIMATIONS[name]
    n = int(frames) if frames is not None else spec.frames
    if not 1 <= n <= MAX_FRAMES:
        raise ValueError(f"an animation has 1 to {MAX_FRAMES} frames, not {n}")
    t0 = time.perf_counter()
    assert spec.builder is not None
    fs = spec.builder(obj, n, params)
    fs.validate()
    return Animation(spec, fs, theme or "notebook", (time.perf_counter() - t0) * 1e3)
