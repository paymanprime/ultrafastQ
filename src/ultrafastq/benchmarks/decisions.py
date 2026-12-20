# SPDX-License-Identifier: MIT
"""The authors' decisions on the readings that the cluster results left open, as switches.

Four readings of returned cluster results depend on a choice that no computation makes, because the choice defines what
is measured or what is required, not how well it is computed. The specifications of the runs name them
(``docs/long_runs/2026-10-22_tdcis_uppe_orbits/specification.md``,
``docs/long_runs/2026-10-22_converged_plateau/specification.md``): the end measure of a fully depleted shot (the
converged-plateau runs of 2026-10-22), whether a mean's standard error may certify an ensemble level (the 400-sample
bunching runs), the norm tolerance of long propagations and the depletion criterion of a response table's grid. Each
decision here has

* a **default**, the authors' reading, which the validation suite, the consistency matrix, the certificates and the
  papers use, and
* **alternatives**, which the same records, cells and certificates compute beside the default and report in their
  details; selecting one changes the verdicts that depend on it, and nothing else.

The reading stated before the runs is the default of ``depleted_shot_end`` and an alternative of the other three, where
the option says so: a mean's standard error certifies an ensemble level (``ensemble_level``), the norm tolerance of a
long propagation follows its number of steps (``norm_tolerance``), and a response table is validated on the nodes
that meet its depletion criterion (``table_depletion``).

Selection: :func:`use` (a context manager, ``with use(ensemble_level="spread"): ...``) or the environment
variable ``ULTRAFASTQ_DECISIONS`` (``"ensemble_level=spread,table_depletion=stated"``), read at each call of
:func:`current`.  An unknown name or option raises ``KeyError`` or ``ValueError``.  The stored suite is always run with
the defaults (``ultrafastq.benchmarks.runner`` refuses to store a suite run under alternatives).
"""
from __future__ import annotations

import contextlib
import os
from dataclasses import dataclass
from typing import Iterator, Mapping

__all__ = ["Decision", "DECISIONS", "AFFECTED_RECORDS", "current", "choices", "use", "is_default", "describe", "readings",
           "markdown"]

ENV = "ULTRAFASTQ_DECISIONS"


@dataclass(frozen=True)
class Decision:
    """One open choice: its name, the question, the options (the first is the default) with what each means, and the
    records, cells and certificates whose verdicts follow it."""
    name: str
    question: str
    options: Mapping[str, str]
    affects: tuple[str, ...]
    source: str

    @property
    def default(self) -> str:
        return next(iter(self.options))

    @property
    def alternatives(self) -> tuple[str, ...]:
        return tuple(self.options)[1:]


DECISIONS: dict[str, Decision] = {
    "depleted_shot_end": Decision(
        "depleted_shot_end",
        "the end of a photoelectron spectrum whose shot leaves the ground state fully depleted",
        {"drop": "the energy above 8 Up where the axis spectrum, smoothed over one photon energy, first lies 2.5 decades "
                 "below its 5-8 Up median (the 400-sample bunching runs' measure, stated before the runs); a shot whose spectrum never drops "
                 "that far has no end (a floor)",
         "midpoint": "the last energy above 8 Up where the smoothed axis spectrum lies above the midpoint (in decades) "
                     "between its 5-8 Up median and its floor, the median over the top quarter of the grid or its top 20 Up, "
                     "whichever is narrower: an end that exists whenever the spectrum falls at all"},
        ("photoelectron_plateau_3d/end_at_2p8_isat_on_the_grid", "photoelectron_plateau_3d/end_at_2p8_isat_against_the_surface",
         "photoelectron_plateau_3d/end_at_1p4_isat_against_the_surface"),
        "the converged-plateau runs (docs/long_runs/2026-10-22_converged_plateau/specification.md); the xenon, RMT and absorber runs (docs/long_runs/2026-10-31_xenon_rmt_absorbers/specification.md)"),
    "ensemble_level": Decision(
        "ensemble_level",
        "whether a mean's standard error may certify an ensemble level",
        {"standard_error": "the mean of the replicas' levels, certified when its standard error (sample standard "
                           "deviation over the square root of the number of replicas) is within the tolerance of the "
                           "end (one order)",
         "spread": "every replica's level within that tolerance (stated before the runs)"},
        ("tdse3d_clamp_factor/hydrogen_level_certified_by_eight_replicas", "certificate 3d_clamp_replicas",
         "tdse3d_clamp_factor/xenon_level_certified_by_four_replicas", "certificate 3d_noble_gas_clamp"),
        "the 400-sample bunching runs (docs/long_runs/2026-10-22_converged_plateau/specification.md); the xenon, RMT and absorber runs (docs/long_runs/2026-10-31_xenon_rmt_absorbers/specification.md)"),
    "norm_tolerance": Decision(
        "norm_tolerance",
        "the norm tolerance of a long propagation's stop check",
        {"steps": "the norm never exceeds 1 by more than max(1e-12, 10 N eps): ten roundings of the double-precision "
                  "eps per step of the N steps of the run, the round-off that a long propagation accumulates",
         "fixed": "the norm never exceeds 1 by more than 1e-12 (stated before the runs)"},
        ("attoclock_3d/norm_at_most_one",),
        "the TDCIS, UPPE and orbit runs (docs/long_runs/2026-10-22_tdcis_uppe_orbits/specification.md)"),
    "table_depletion": Decision(
        "table_depletion",
        "the depletion criterion of a response table's grid",
        {"trimmed": "the table rebuilt without the nodes whose depletion reaches 0.7, its held-out test repeated on the "
                    "trimmed grid: the table is validated on the nodes that meet the criterion",
         "stated": "every node of the grid as it ran with a ground-state depletion below 0.7 (stated before the runs)",
         "below_isat": "every node's intensity below the saturation intensity of the pulse (4.8e14 W/cm^2 for the tables' pulse), "
                       "the condition the depletion criterion stood for"},
        ("response_tables_3d/norm_and_depletion", "cell response-table-3d"),
        "the TDCIS, UPPE and orbit runs (docs/long_runs/2026-10-22_tdcis_uppe_orbits/specification.md)"),
}

#: the validation records whose verdicts follow the decisions (recomputed by run_suite under alternatives)
AFFECTED_RECORDS = tuple(sorted({a.partition("/")[0] for d in DECISIONS.values() for a in d.affects
                                 if "/" in a and " " not in a}))

_override: dict[str, str] = {}


def _parse_env() -> dict[str, str]:
    out: dict[str, str] = {}
    raw = os.environ.get(ENV, "").strip()
    if not raw:
        return out
    for item in raw.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"{ENV}: '{item}' is not name=option")
        k, v = (s.strip() for s in item.split("=", 1))
        _check(k, v)
        out[k] = v
    return out


def _check(name: str, option: str) -> None:
    if name not in DECISIONS:
        raise KeyError(f"no decision {name!r}; the decisions are {sorted(DECISIONS)}")
    if option not in DECISIONS[name].options:
        raise ValueError(f"decision {name!r} has the options {list(DECISIONS[name].options)}, not {option!r}")


def current(name: str) -> str:
    """The option in force for decision ``name``: a :func:`use` override, else ``ULTRAFASTQ_DECISIONS``, else the
    default."""
    if name not in DECISIONS:
        raise KeyError(f"no decision {name!r}; the decisions are {sorted(DECISIONS)}")
    if name in _override:
        return _override[name]
    return _parse_env().get(name, DECISIONS[name].default)


def choices() -> dict[str, str]:
    """Every decision's option in force."""
    return {k: current(k) for k in DECISIONS}


def is_default() -> bool:
    """True when every decision is at its default (the stored suite and the papers)."""
    return all(current(k) == d.default for k, d in DECISIONS.items())


@contextlib.contextmanager
def use(**selected: str) -> Iterator[dict[str, str]]:
    """Select options for the duration of a ``with`` block: ``with use(table_depletion="stated"): ...``."""
    for k, v in selected.items():
        _check(k, v)
    saved = dict(_override)
    _override.update(selected)
    try:
        yield choices()
    finally:
        _override.clear()
        _override.update(saved)


def describe(name: str, option: str | None = None, *, full: bool = False) -> str:
    """The decision, the option in force (or ``option``) and whether it is the default (``full``: with its meaning)."""
    d = DECISIONS[name]
    o = current(name) if option is None else option
    _check(name, o)
    tag = "default" if o == d.default else "alternative"
    return f"decision {name} = {o} ({tag})" + (f": {d.options[o]}" if full else "")


def readings() -> dict[str, dict[str, dict[str, dict[str, object]]]]:
    """Every decision under each of its options: the verdict and value of each check it decides, and the status of the
    cells and certificates that follow it, computed by the records under that option (the other decisions at their
    defaults).  Keys: decision, option, then the entries of ``affects``."""
    from ..hierarchy.consistency import consistency_matrix
    from .certificate_policy import audit
    from .long_runs import TOPIC_VALIDATORS as validators
    out: dict[str, dict[str, dict[str, dict[str, object]]]] = {}
    saved = dict(_override)
    try:
        _override.clear()
        for name, d in DECISIONS.items():
            out[name] = {}
            for opt in d.options:
                with use(**{n: (opt if n == name else DECISIONS[n].default) for n in DECISIONS}):
                    recs = sorted({a.partition("/")[0] for a in d.affects if "/" in a and " " not in a})
                    rs = {f"{r.benchmark}/{r.check}": r for k in recs for r in validators[k]()}
                    row: dict[str, dict[str, object]] = {}
                    for a in d.affects:
                        if a.startswith("cell "):
                            c = next(c for c in consistency_matrix() if c.id == a[len("cell "):])
                            row[a] = {"status": c.status, "value": c.difference}
                        elif a.startswith("certificate "):
                            it = next(i for i in audit() if i["id"] == a[len("certificate "):])
                            row[a] = {"converged": bool(it["certificate"]["converged"])}
                        else:
                            r = rs[a]
                            row[a] = {"passed": bool(r.passed), "value": float(r.computed),
                                      "detail": r.detail.rsplit(" [decision ", 1)[0]}
                    out[name][opt] = row
    finally:
        _override.clear()
        _override.update(saved)
    return out


def _fmt(v: object) -> str:
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v:.4g}"
    return str(v)


def markdown() -> str:
    """``docs/decisions.md``: the decisions, their options and what each option makes of the checks, cells and
    certificates that follow it (:func:`readings`)."""
    R = readings()
    lines = ["# The authors' decisions", "",
             "Generated by `ultrafastq.benchmarks.decisions.markdown` from the records; do not edit.  Four readings of the "
             "returned cluster results depend on a choice that no computation makes: what is measured or what is "
             "required, not how well it is computed.  Each decision has a **default**, the authors' reading, "
             "which the validation suite, the consistency matrix, the certificates and the papers use, and "
             "**alternatives**, which the same records compute beside it and report in their details; an option that "
             "was stated before the runs says so.  Selecting an alternative changes the verdicts that depend on it and "
             "nothing else; the stored suite always holds the defaults.", "",
             "Select an option for a block of code with `ultrafastq.benchmarks.decisions.use`, or for a process with the "
             f"environment variable `{ENV}`:", "",
             "```python", "from ultrafastq.benchmarks import decisions", "from ultrafastq.benchmarks.runner import run_suite", "",
             "with decisions.use(ensemble_level=\"spread\", table_depletion=\"stated\"):",
             "    suite = run_suite()     # the records that follow the decisions are recomputed, nothing is cached", "```", "",
             "```bash", f"{ENV}=\"norm_tolerance=fixed\" ultrafastq suite run --keys {' '.join(AFFECTED_RECORDS)}", "```", ""]
    for name, d in DECISIONS.items():
        lines += [f"## `{name}`: {d.question}", "", f"Source: {d.source}.", "", "| Option | Meaning |", "|---|---|"]
        for opt, meaning in d.options.items():
            lines.append(f"| `{opt}`{' (default)' if opt == d.default else ''} | {meaning} |")
        lines += ["", "| Option | " + " | ".join(f"`{a}`" for a in d.affects) + " |", "|---" * (len(d.affects) + 1) + "|"]
        for opt in d.options:
            cells = []
            for a in d.affects:
                v = R[name][opt][a]
                if "passed" in v:
                    cells.append(f"{'passes' if v['passed'] else 'fails'} ({_fmt(v['value'])})")
                elif "status" in v:
                    cells.append(f"{v['status']} ({_fmt(v['value'])})")
                else:
                    cells.append("certified" if v["converged"] else "not certified")
            lines.append(f"| `{opt}` | " + " | ".join(cells) + " |")
        lines.append("")
        for a in d.affects:                      # the details name every option's reading; each is printed once
            texts = {str(R[name][opt][a].get("detail", "")) for opt in d.options} - {""}
            for t in sorted(texts):
                lines.append(f"- `{a}`: {t}")
        lines.append("")
    return "\n".join(lines).rstrip("\n") + "\n"
