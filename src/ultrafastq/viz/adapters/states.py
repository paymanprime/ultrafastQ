# SPDX-License-Identifier: MIT
"""States: the card of a single-mode ``states.GaussianState``.

The other state classes of the library are drawn by the phase-space views (``viz.coverage()``). A state is not an
element of a beam path: it is drawn as a card only.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from ..cards import FieldSpec, card_scene, computed
from ..scene import Inset, Scene
from . import Roles, register_adapter

__all__ = ["gaussian_state_card"]


@register_adapter("ultrafastq.states.core.GaussianState", example="states.GaussianState.squeezed_vacuum(0.5)",
                  roles=Roles(placeable=False, name="Gaussian state"), family="states")
def gaussian_state_card(obj: Any, wigner: bool = False) -> Scene:
    """A single-mode Gaussian state: its mean, mean photon number, purity, covariance eigenvalues and squeezing in dB
    against the vacuum variance ½, and its 1σ ellipse with the vacuum circle (or, with ``wigner=True``, its Wigner
    function on a 121 × 121 grid)."""
    cls = type(obj).__name__
    mean = np.asarray(obj.mean, float)
    cov = np.asarray(obj.cov, float)
    lam, vec = np.linalg.eigh(cov)
    lo, hi = float(lam[0]), float(lam[1])
    angle = math.degrees(math.atan2(vec[1, 1], vec[0, 1]))
    src_eig = f"numpy.linalg.eigh({cls}.cov)"
    nbar = float(obj.mean_photon_number)
    purity = float(obj.purity)
    labels = [computed(f"⟨n⟩ = {nbar:.4g}", nbar, f"{cls}.mean_photon_number", ""),
              computed(f"purity = {purity:.4g}", purity, f"{cls}.purity", ""),
              computed(f"λ₋, λ₊ = {lo:.4g}, {hi:.4g}", None, src_eig, ""),
              computed(f"squeezing = {-10 * math.log10(lo / 0.5):.3g} dB", -10 * math.log10(lo / 0.5), src_eig, "",
                       "dB"),
              computed(f"antisqueezing = {10 * math.log10(hi / 0.5):.3g} dB", 10 * math.log10(hi / 0.5), src_eig, "",
                       "dB")]
    notes = []
    det = float(np.linalg.det(cov))
    if det < 0.25 * (1 - 1e-12):
        notes.append(f"det cov = {det:.4g} < 1/4: this covariance violates the uncertainty principle")
    t = np.linspace(0.0, 2 * math.pi, 121)
    r0 = 1.0 / math.sqrt(2.0)
    vacuum = np.vstack([r0 * np.cos(t), r0 * np.sin(t)])
    if wigner:
        half = 4.0 * max(math.sqrt(hi), r0)
        x = np.linspace(mean[0] - half, mean[0] + half, 121)
        p = np.linspace(mean[1] - half, mean[1] + half, 121)
        z = np.asarray(obj.wigner(x, p), float)
        a, b = math.sqrt(hi), math.sqrt(lo)
        c, s = math.cos(math.radians(angle)), math.sin(math.radians(angle))
        contour = np.vstack([mean[0] + a * np.cos(t) * c - b * np.sin(t) * s,
                             mean[1] + a * np.cos(t) * s + b * np.sin(t) * c])
        inset = Inset(kind="image", data={"x": x, "y": p, "z": z}, xlabel="x", ylabel="p",
                      source=f"{cls}.wigner(x, p)", references={"1σ": contour}, role="quantum")
    else:
        inset = Inset(kind="ellipse", data={"center": mean.reshape(1, 2), "width": np.array([2 * math.sqrt(hi)]),
                                            "height": np.array([2 * math.sqrt(lo)]), "angle": np.array([angle])},
                      xlabel="x", ylabel="p", source=src_eig, references={"vacuum": vacuum}, role="quantum")
    ratio = math.sqrt(lo / hi) if hi > 0 else 1.0
    return card_scene(obj, glyph="phase_space_ellipse", fields=[FieldSpec("mean", label="mean (⟨x⟩, ⟨p⟩)", fmt=".3g")],
                labels=labels, inset=inset, notes=notes, params={"ratio": max(ratio, 0.05), "orientation": angle})
