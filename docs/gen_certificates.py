"""Store the certified answers flagship questions.

Runs each question with the preset and inputs of its flagship notebook (the showcases of the tutorials), with
certify=True, and writes benchmarks/data/certificates/<question>.json: the answer, the interval of its own
uncertainty budget, its certificates (parameter, schedule, observable values, tolerance, verdict), the scenario
fingerprint and the library version. The stored value (``value``) is the answer at the finest setting its
certificate's schedule reached (``value_at``: the parameter and that setting), the value ``uq.converge`` returns; the
answer at the inputs is kept beside it (``value_at_inputs``), and the interval is the answer's budget about the stored
value. The claims of the
evidence graph (benchmarks.claims) read these files; the certificate policy judges them. About half an hour, twenty
minutes of it for the ensemble cutoff (its seed certificate: 4 seeds at n and 2n shots). Usage: python
docs/gen_certificates.py [--out DIR] [names] (--out: write elsewhere, to compare with the stored files)
"""
import json
import numbers
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from ultrafastq import __version__  # noqa: E402
from ultrafastq.questions import ask  # noqa: E402
from ultrafastq.scenario import DriverSpec, Scenario, TargetSpec  # noqa: E402

OUT = HERE.parent / "src" / "ultrafastq" / "benchmarks" / "data" / "certificates"


def _zno():
    return Scenario.preset("lemieux2025").with_(driver=DriverSpec("bsv", 1e12, omega_au=45.5634 / 3250, n_cycles=8.0, params={"n_modes": 1}),
                                                target=TargetSpec("material", "ZnO:Gamma-M", "sbe"), label="lemieux2025 completed")


# the flagship notebooks' certified questions: (question, scenario, inputs)
FLAGSHIPS = {
    "harmonic_statistics": (lambda: Scenario.preset("argon-bsv"), dict(order=19, coupling=1e-6, n_samples=128, pts_per_cycle=120)),
    "conditional_driver": (lambda: Scenario.preset("argon-bsv"), {}),
    "electron_clamp": (lambda: Scenario.preset("argon-bsv"), dict(x=0.35)),
    "solid_clamp_share": (_zno, dict(x=0.2, n_nodes=24, n_k=48, pts_per_cycle=200, max_order=20, breakdown_field_vpa=0.311)),
    "two_centre_minimum": (lambda: Scenario.preset("h2plus-bsv"), {}),
    "macroscopic_harmonic_g2": (lambda: Scenario.preset("argon-bsv"), dict(harmonic=19, pressure_bar=0.1)),
    "attosecond_timing_jitter": (lambda: Scenario.preset("argon-bsv"), {}),
    # the clamp question (the ensemble end), on the same argon scenario, with its default inputs
    "ensemble_cutoff": (lambda: Scenario.preset("argon-bsv"), {}),
}


def finest(value, certificates):
    """The value at the finest setting reached by the certificate that refines ``value``, and that certificate.

    ``ask`` computes the answer at the inputs; its certifier repeats the computation along a schedule of one numerical
    parameter, from coarse to fine, that holds the answer's own setting (n and 2n; n/2, n and 2n; n/2 and n). Such a
    certificate refines the answer: one of its observables is the answer, and its last observable is the same quantity
    at the finest setting the schedule reached, the value ``uq.converge`` returns. A certificate that compares two
    methods (its schedule names them) or holds another observable (the mean over independent seeds) does not refine
    the answer; with none that does, the result is ``(value, None)``. Of several certificates that refine the answer,
    each in its own parameter, the first decides."""
    v = float(value)
    for c in certificates:
        settings = all(isinstance(s, numbers.Real) and not isinstance(s, bool) for s in c.schedule)
        if settings and any(abs(float(x) - v) <= 1e-9 * max(1.0, abs(v)) for x in c.observable):
            return float(c.observable[-1]), c
    return v, None


def run(names, out=None):
    out = OUT if out is None else Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for name in names:
        make, inputs = FLAGSHIPS[name]
        sc = make()
        t0 = time.time()
        a = ask(name, sc, certify=True, **inputs)
        value, cert = finest(a.value, a.certificates)
        rec = {"question": name, "scenario_label": sc.label, "scenario_fingerprint": sc.fingerprint(), "inputs": inputs,
               "value": value, "value_at": {} if cert is None else {cert.parameter: cert.schedule[-1]}, "value_at_inputs": float(a.value),
               "interval": [value + (float(x) - float(a.value)) for x in a.interval],     # the answer's own uncertainty budget, about the value
               "units": a.units, "route": a.route, "model": a.model, "verdict": a.validity.verdict,
               "certificates": [{"parameter": c.parameter, "schedule": list(c.schedule), "observable": [float(x) for x in c.observable],
                                 "tolerance": float(c.tolerance), "converged": bool(c.converged), "note": getattr(c, "note", "")}
                                for c in a.certificates],
               "library_version": __version__, "created_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
               "runtime_s": round(time.time() - t0, 1)}
        (out / f"{name}.json").write_text(json.dumps(rec, indent=1) + "\n")
        at = ", ".join(f"{k} = {v}" for k, v in rec["value_at"].items())
        print(f"{name}: {value:.6g} {a.units}{' at ' + at if at else ''} (at the inputs: {a.value:.6g}), "
              f"converged {[c.converged for c in a.certificates]}  [{rec['runtime_s']} s]", flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    dest = None
    if "--out" in args:
        i = args.index("--out")
        dest = args[i + 1]
        del args[i:i + 2]
    run(args or list(FLAGSHIPS), dest)
