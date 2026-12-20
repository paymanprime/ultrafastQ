# SPDX-License-Identifier: MIT
"""The views of the dicts five library functions return; the sixth, ``run_experiment``'s, is drawn by the ``spectrum``
view's builder (:mod:`.schemas`). A dict is recognised by its keys (:mod:`.dispatch`); each view draws the dict's arrays
as they are."""

from __future__ import annotations

from typing import Any, Optional

import numpy as np

from ..mechanisms.panels import buildup_panel, curve, lab, mark, phase_ticks, schmidt_panel, sideband_trace_panel
from ..scene import Axis, Plot, Series
from .common import ResultParts, computed, fmt, param

__all__ = ["trajectories", "force_panels", "buildup_result", "rabbitt_trace", "schmidt_weights"]


#: returning phases above which the returns are drawn as curves (each family's phases in order), not as points
_RETURN_POINTS = 120


def trajectories(d: Any, *, up: Optional[float] = None, E0: Optional[float] = None,
                 omega: Optional[float] = None) -> ResultParts:
    """Return energies against birth phase and against travel time (``semiclassical.classical_trajectories``), the long
    orbits (born before the most energetic return) and the short ones (born after it) told apart: in units of U_p when
    ``up`` (a.u.) or the field ``E0`` and ``omega`` (a.u.) give it, with the classical 3.17 U_p; in atomic units
    otherwise, with the dict's own maximum marked. The travel time is in optical cycles when ``omega`` gives the period."""
    if up is None and E0 is not None and omega is not None:
        up = float(E0) ** 2 / (4.0 * float(omega) ** 2)
    src = "semiclassical.classical_trajectories"
    phase = np.asarray(d["phase"], float)
    e = np.asarray(d["return_energy"], float)
    tau = np.asarray(d["return_time"], float)
    emax = float(d["max_return_energy"])
    if up:
        scale, ylabel, unit = float(up), "return energy / U_p", "U_p"
        cutoff: Optional[tuple[float, str]] = (3.17, "closed form: the classical cutoff 3.17 U_p")
        params = [param(f"U_p = {fmt(float(up))} a.u.", float(up), "trajectories.up", unit="a.u.")
                  if E0 is None else computed(f"U_p = E₀²/(4ω²) = {fmt(float(up))} a.u.", float(up),
                                              "closed form: U_p = E0²/4ω² of the caller's E0 and omega", unit="a.u.")]
    else:
        scale, ylabel, unit = 1.0, "E_ret (a.u.)", "a.u."
        cutoff = None
        params = []
    top = emax / scale
    back = np.isfinite(e) & (e > 0) & np.isfinite(tau)      # returning (the crest's electron comes back at rest)
    k = int(np.argmax(np.where(back, e, -np.inf))) if back.any() else 0
    long_ = back & (phase <= phase[k])
    short = back & (phase >= phase[k])
    period = 2.0 * np.pi / float(omega) if omega else None
    t_axis = Axis("travel time / T") if period else Axis("travel time", "a.u.")
    t_scale = period or 1.0
    dense = int(np.count_nonzero(back)) > _RETURN_POINTS

    def family(sel: np.ndarray, x: np.ndarray, name: str, role: str, style: str, anchor: str) -> Series:
        order = np.argsort(x[sel])
        xs, ys = x[sel][order], (e[sel] / scale)[order]
        if dense:
            return curve(xs, ys, src, role=role, label=name, style=style, anchor=anchor)
        return Series("scatter", {"x": xs, "y": ys}, role, src, label=lab(name, src, anchor=anchor))

    marks = (() if cutoff is None else
             (mark("hline", (cutoff[0],), f"cutoff {cutoff[0]:.3g} U_p", cutoff[1], anchor="returns", role="quiet",
                   style="dashed"),))
    top_mark = mark("point", (float(phase[k]), top), f"maximum {fmt(top, 5)}",
                    "classical_trajectories['max_return_energy']", anchor="returns", role="electron", style="solid",
                    value=top)
    returns = Plot("returns", (family(long_, phase, "long orbits", "quiet", "dashed", "returns"),
                               family(short, phase, "short orbits", "electron", "solid", "returns")),
                   Axis("birth phase ωt₀ after the crest (rad)", ticks=phase_ticks(phase[back])), Axis(ylabel),
                   marks=marks + (top_mark,), title="return energy against birth phase", legend=True)
    times = tau / t_scale
    travel = Plot("travel", (family(long_, times, "long orbits", "quiet", "dashed", "travel"),
                             family(short, times, "short orbits", "electron", "solid", "travel")),
                  t_axis, Axis(ylabel),
                  marks=tuple(mark("hline", m.at, m.label.text, m.label.source, anchor="travel", role=m.role,
                                   style=m.style) for m in marks),
                  title="short and long orbits", legend=False)
    params.append(computed(f"maximum return energy = {fmt(emax, 6)} a.u.", emax,
                           "classical_trajectories['max_return_energy']", unit="a.u."))
    if back.any():
        t_txt = f"{fmt(tau[k] / t_scale, 4)} T" if period else f"{fmt(tau[k], 4)} a.u."
        params.append(computed(f"the most energetic return: birth ωt₀ = {fmt(phase[k], 4)} rad "
                               f"({fmt(np.degrees(phase[k]), 3)}° after the crest), travel time {t_txt}",
                               float(phase[k]), f"{src}: phase and return_time at the maximum", unit="rad"))
    returned = int(np.count_nonzero(back))
    desc = (f"Classical return energies of {phase.size} birth phases ({returned} returning) against the birth phase "
            f"and the travel time, the long orbits (born before the most energetic return) and the short ones told "
            f"apart, maximum {fmt(top, 5)} {unit}.")
    return ResultParts((returns, travel), desc, title="classical returns", parameters=tuple(params), ncols=2)


def force_panels(d: Any, *, delta_E_over_E0: Optional[float] = None, birth_phase: Optional[float] = None) -> ResultParts:
    """The excursions of an electron born at the same phase in the fields E₀ and E₀ ± δE
    (``qhhg.photon_statistics_force``), with the spread of the return energy it gives: the difference of the return
    energies at E₀ + δE and E₀ − δE, a ± one-δE span (the dict holds neither δE nor the birth phase: give
    ``delta_E_over_E0`` and ``birth_phase`` to print them)."""
    t = np.asarray(d["t"], float)
    t = t - t[0]
    src = "qhhg.photon_statistics_force"
    panel = buildup_panel("excursions", t, [(np.asarray(d["x_mean"], float), f"{src}['x_mean']", "E₀", "electron",
                                             "solid"),
                                            (np.asarray(d["x_plus"], float), f"{src}['x_plus']", "E₀ + δE", "electron",
                                             "dashed"),
                                            (np.asarray(d["x_minus"], float), f"{src}['x_minus']", "E₀ − δE",
                                             "electron", "dotted")],
                          title=f"E_ret(E₀ + δE) − E_ret(E₀ − δE) = {float(d['return_energy_spread_up']):.3f} U_p",
                          xlabel="time after birth (a.u.)", ylabel="excursion (a.u.)",
                          marks=[mark("hline", (0.0,), "the ion", "closed form: x = 0", anchor="excursions",
                                      role="quiet", style="dashed")])
    spread = float(d["return_energy_spread_up"])
    params = [computed(f"return-energy spread E_ret(E₀ + δE) − E_ret(E₀ − δE) = {fmt(spread, 4)} U_p", spread,
                       f"{src}['return_energy_spread_up']")]
    if delta_E_over_E0 is not None:
        params.append(param(f"δE/E₀ = {fmt(float(delta_E_over_E0), 3)}", float(delta_E_over_E0),
                            "force_panels.delta_E_over_E0"))
    if birth_phase is not None:
        params.append(param(f"birth phase = {fmt(float(birth_phase), 3)} rad", float(birth_phase),
                            "force_panels.birth_phase", unit="rad"))
    desc = (f"An electron's excursion in the fields E₀ and E₀ ± δE: the field's photon statistics spread its return "
            f"energy by {fmt(spread, 3)} U_p.")
    return ResultParts((panel,), desc, title="the photon-statistics force", parameters=tuple(params), ncols=1)


def buildup_result(d: Any) -> ResultParts:
    """A harmonic's ⟨n⟩, g²(0) and squeezing in time (``dynamics.harmonic_buildup``), one panel each."""
    t = np.asarray(d["times"], float)
    src = "dynamics.harmonic_buildup"
    n = np.asarray(d["mean_n"], float)
    g2 = np.asarray(d["g2"], float)
    sv = np.where(n > 0, 3.0 + 1.0 / np.maximum(n, 1e-300), np.nan)          # squeezed vacuum at the same ⟨n⟩
    panels = (buildup_panel("mean_n", t, [(n, f"{src}['mean_n']", None, "quantum", "solid")], title="⟨n⟩",
                            ylabel="⟨n⟩"),
              # the bright limit 3 named in the legend, a line of its own
              buildup_panel("g2", t, [(g2, f"{src}['g2']", "g²(0)", "quantum", "solid"),
                                      (sv, "closed form: squeezed vacuum, 3 + 1/⟨n⟩", "squeezed vacuum: 3\u00a0+\u00a01/⟨n⟩",
                                       "quiet", "dashed"),
                                      (np.full(t.size, 3.0), "closed form: squeezed vacuum's bright limit",
                                       "its bright limit: 3", "quiet", "dotted")],
                            title="g²(0) (log)", ylabel="g²(0)", log=True),
              buildup_panel("squeezing", t, [(np.asarray(d["squeezing_db"], float), f"{src}['squeezing_db']", None,
                                              "quantum", "solid")], title="squeezing",
                            ylabel="squeezing (dB; > 0: below the vacuum)"))
    n_end = float(np.asarray(d["mean_n"])[-1])
    params = [computed(f"⟨n⟩ at the end = {fmt(n_end, 4)}", n_end, f"{src}['mean_n']"),
              computed(f"g²(0) at the end = {fmt(float(np.asarray(d['g2'])[-1]), 4)}", float(np.asarray(d["g2"])[-1]),
                       f"{src}['g2']")]
    desc = (f"A harmonic mode building up over {t.size} times: ⟨n⟩ to {fmt(n_end, 3)}, its g²(0) and its "
            f"squeezing.")
    return ResultParts(panels, desc, title="a harmonic's buildup", parameters=tuple(params), ncols=3)


def rabbitt_trace(d: Any, *, delays: Any = None, input_phase: Optional[float] = None) -> ResultParts:
    """A RABBITT sideband against delay (``expdesign.rabbitt_sidebands``; the dict holds no delays: give ``delays``
    to draw against them, otherwise against the sample index), in the electrons' colour (a photoelectron yield), with
    its visibility and the coherent reference's; ``input_phase`` (the phase the trace was made with, the atomic phase
    plus the XUV's phase difference, which the extraction returns together) is printed beside the extracted one."""
    sig = np.asarray(d["signal"], float)
    if delays is not None:
        x, xlabel = np.asarray(delays, float), "XUV–IR delay (a.u.)"
    else:
        x, xlabel = np.arange(sig.size, dtype=float), "delay sample (the dict holds no delays: delays=)"
    vis, coh = float(d["visibility"]), float(d["visibility_coherent"])
    ref = None
    if d.get("signal_coherent") is not None:
        # the zero-noise trace the producer computes
        ref = (x, np.asarray(d["signal_coherent"], float), "expdesign.rabbitt_sidebands['signal_coherent']",
               f"coherent probe (visibility {coh:.2f})")
    panel = sideband_trace_panel("trace", x, sig, "expdesign.rabbitt_sidebands",
                                 title=f"visibility = {vis:.3f} (coherent reference {coh:.3f})", xlabel=xlabel,
                                 ylabel="photoelectron yield (sideband)", role="electron", reference=ref)
    params = [computed(f"visibility = {fmt(vis, 4)}", vis, "rabbitt_sidebands['visibility']"),
              computed(f"coherent visibility = {fmt(coh, 4)}", coh, "rabbitt_sidebands['visibility_coherent']")]
    if "extracted_phase" in d:
        params.append(computed(f"extracted phase = {fmt(float(d['extracted_phase']), 4)} rad",
                               float(d["extracted_phase"]), "rabbitt_sidebands['extracted_phase']", unit="rad"))
    if input_phase is not None:
        # the phase the fit recovers is the atomic one plus the XUV's
        params.append(param(f"input phase (atomic + XUV) = {fmt(float(input_phase), 4)} rad", float(input_phase),
                            "rabbitt_trace.input_phase", unit="rad"))
    desc = (f"A RABBITT sideband over {sig.size} delays: visibility {fmt(vis, 3)} against the coherent reference's "
            f"{fmt(coh, 3)}.")
    return ResultParts((panel,), desc, title="a RABBITT trace", parameters=tuple(params), ncols=1)


def schmidt_weights(d: Any, *, n_show: int = 12, window: Any = None) -> ResultParts:
    """Schmidt weights (the first ``n_show``) with the Schmidt number K (``theory.sfpg_schmidt_analysis``,
    ``expdesign.schmidt_mode_decomposition``); ``window`` (the frequency window the JSA was sampled on) is printed,
    since K depends on it when the JSA does not fit inside."""
    w = np.asarray(d["weights"], float)
    K = float(d["schmidt_number"])
    panel = schmidt_panel("weights", w[:int(n_show)], "the dict's weights", K=(K, "the dict's schmidt_number"))
    params = [computed(f"K = {fmt(K, 6)}", K, "schmidt_number"),
              param(f"modes = {w.size}", int(w.size), "weights.size", provenance="stated")]
    if window is not None:
        params.append(param(f"frequency window {fmt(float(window[0]), 3)} to {fmt(float(window[1]), 3)} a.u.",
                            (float(window[0]), float(window[1])), "schmidt_weights.window"))
    for key in ("entropy_bits", "heralded_purity"):
        if key in d:
            params.append(computed(f"{key.replace('_', ' ')} = {fmt(float(d[key]), 4)}", float(d[key]), key))
    desc = f"Schmidt weights of {w.size} modes, {min(w.size, int(n_show))} drawn, Schmidt number K = {fmt(K, 4)}."
    return ResultParts((panel,), desc, title="Schmidt weights", parameters=tuple(params), ncols=1)
