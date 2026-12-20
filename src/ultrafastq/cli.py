# SPDX-License-Identifier: MIT
"""The ``ultrafastq`` command.

``ultrafastq version`` prints the library's version and its environment; ``ultrafastq release`` holds the release
tooling of a checkout (:mod:`ultrafastq.release`):

* ``ultrafastq release check [--tag vX.Y.Z]``: the version sites, the changelog entry, the release date and the
  repeated metadata agree (and the tag names the version); the release workflow runs it on the tag;
* ``ultrafastq release bump X.Y.Z [--date YYYY-MM-DD] [--dry-run]``: writes the version into every site;
* ``ultrafastq release notes [--version X.Y.Z]``: the changelog entry of a version, for the release page;
* ``ultrafastq release dist-check [--install] [--lock requirements/validation.txt]``: builds and checks the sdist and
  the wheel, optionally in a locked environment;
* ``ultrafastq release locks``: the locked environments of ``requirements/``.

``ultrafastq determinism scan`` checks the determinism rules of the source, and ``ultrafastq determinism repeat
--reference SUITE.pkl`` reruns validation records and compares every value with a stored run, bit for bit
(:mod:`ultrafastq.determinism`).

``ultrafastq reproduce`` runs the reproduction levels (:mod:`ultrafastq.reproduce`):

* ``ultrafastq reproduce paper --level N [--jobs J] [--only RULE ...] [--outdir D]``: level 0 (the installation and the
  tests), 1 (every number, table and figure from the stored results), 2 (the workstation-scale results recomputed);
  level 3 lists the cluster rules; ``--dry-run`` lists the steps;
* ``ultrafastq reproduce check [--write]``: the manifest ``reproduce.toml`` against the checkout and the trace;
  ``--write`` regenerates ``docs/reproduction.md``;
* ``ultrafastq reproduce suite [--jobs J] [--trace] [--all | --keys K ...]``: stores the validation suite in
  ``paper/data/validation_suite.json``, record by record with what each computed from: the stored records that are
  current kept, the others computed (``--all``: every record; ``--keys``: these records too).

``ultrafastq suite`` runs the validation suite (:mod:`ultrafastq.benchmarks.runner`):

* ``ultrafastq suite run [--tier quick|full|heavy] [--keys K ...] [--jobs J] [--recompute] [--compare-stored]``: the
  suite, its current records reused, the others computed in ``J`` processes;
* ``ultrafastq suite status``: whether the stored suite is current, and which records are not and why;
* ``ultrafastq suite tiers`` and ``ultrafastq suite impact TARGET``: the tiers, and the records that a change of a
  module, a definition, a data file or a package makes stale.

``ultrafastq perf`` tracks the performance of the main kernels (:mod:`ultrafastq.benchmarks.performance`):
``ultrafastq perf run [--quick] [--compare BASELINES]`` times them (best of repeats) and fails when one is more
than 20 % slower than its baseline on the same machine; ``ultrafastq perf update`` stores the baselines
(``docs/data/performance_baselines.json``) and the measured section of ``docs/performance.md``.

``ultrafastq plugin`` is plugin API 1.0 (:mod:`ultrafastq.plugins`):

* ``ultrafastq plugin list [--builtin] [--json F]``: the protocols of the API and the registered plugins (installed
  through the entry-point group ``ultrafastq.plugins``) with their manifests; ``--builtin`` adds the library's own
  implementations of each kind;
* ``ultrafastq plugin check MODULE:OBJECT [--kind K] [--manifest pyproject.toml] [--no-evidence] [--json F]``: the
  contract harness on a plugin (an object; a class is made with no arguments; the module's ``register()`` runs first);
* ``ultrafastq plugin new NAME [--outdir D] [--package P]``: a new plugin from the template (a medium, its validation
  record, its tests, its manifest, CI and packaging).

``ultrafastq cite [--records K ...] [--datasets D ...] [--format text|markdown|bibtex]`` lists what to cite: the article
on the library, the release, and the source papers of the records and datasets (:func:`ultrafastq.cite`).

``ultrafastq workflow`` runs the workflows of the repository (:mod:`ultrafastq.workflows`):

* ``ultrafastq workflow list``: the workflows and the site profiles;
* ``ultrafastq workflow command NAME [--profile P] [--directory D] [--config KEY=VALUE ...] [targets]``: the Snakemake
  command that runs it; ``ultrafastq workflow run`` runs it (the ``workflows`` extra installs Snakemake);
* ``ultrafastq workflow ingest NAME --run D [--rules R ...] [--apply] [--report F]``: the results of a finished run
  against the stored ones, written into the checkout with ``--apply``, and the report for the pull request.

``ultrafastq paper`` builds the manuscript, the supplement and the companion from the checkout
(:mod:`ultrafastq.paper`):

* ``ultrafastq paper build [--outdir D] [--figures] [--update]``: the numbers, tables and PDFs with the checks; with
  ``--update`` the regenerated files are written back into ``paper/``;
* ``ultrafastq paper check``: the same in a temporary directory; returns 1 on a problem or on generated files that
  differ from the committed ones.

The same command runs as ``python -m ultrafastq``.  Each subcommand returns 0 on success and 1 when it finds a
problem, so that scripts and workflows can stop on it.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Optional, Sequence

__all__ = ["main"]


def _version(args) -> int:
    from .release import environment
    env = environment()
    if args.json:
        print(json.dumps(env, indent=1))
        return 0
    print(f"ultrafastq {env['ultrafastq']}")
    print(f"Python {env['python']} ({env['implementation']}), NumPy {env['numpy']}, SciPy {env['scipy']}")
    have = [f"{k} {v}" for k, v in env["optional"].items() if v]
    missing = [k for k, v in env["optional"].items() if not v]
    print("optional: " + (", ".join(have) or "none"))
    if missing:
        print("not installed: " + ", ".join(missing))
    print(f"{env['platform']}, {env['cpus']} CPUs")
    return 0


def _release(args) -> int:
    from . import release as R
    if args.action == "check":
        rep = R.check_versions(args.root, tag=args.tag)
        meta = R.check_metadata(args.root)
        for s in rep["sites"]:
            print(f"  {s['path']}: {', '.join(s['values']) or 'none'}  ({s['what']})")
        print(f"  CHANGELOG.md: {rep['changelog_date'] or 'no entry'}; CITATION.cff date-released: {rep['citation_date']}")
        print(f"  repository {meta['url']}; licence {meta['licence']}; Python {', '.join(meta['python'])}")
        problems = rep["problems"] + meta["problems"]
        for p in problems:
            print(f"problem: {p}")
        print(f"version {rep['version']}: " + ("consistent" if not problems else f"{len(problems)} problems"))
        return 1 if problems else 0
    if args.action == "bump":
        rep = R.bump_version(args.version, args.root, date=args.date, dry_run=args.dry_run)
        verb = "would change" if args.dry_run else "changed"
        print(f"{rep['from']} -> {rep['to']} ({rep['date']}); {verb}: {', '.join(rep['changed'])}")
        if not args.dry_run and rep["check"]["problems"]:
            for p in rep["check"]["problems"]:
                print(f"to do: {p}")
        return 0
    if args.action == "notes":
        print(R.release_notes(args.version, args.root), end="")
        return 0
    if args.action == "locks":
        rep = R.lock_report(args.root)
        for name, v in rep["locks"].items():
            print(f"  requirements/{name}.txt: {v['pins']} pins ({v['what']})")
        for p in rep["problems"]:
            print(f"problem: {p}")
        print(f"locks (Python {rep['python']}, {rep['platform']}): " + ("consistent" if not rep["problems"] else
                                                                       f"{len(rep['problems'])} problems"))
        return 1 if rep["problems"] else 0
    if args.action == "dist-check":
        rep = R.dist_check(args.root, args.outdir, install=args.install or bool(args.lock), lock=args.lock,
                           venv_python=args.venv_python)
        if args.json:
            with open(args.json, "w", encoding="utf-8") as f:
                json.dump(rep, f, indent=1)
        for k in ("wheel", "sdist"):
            if k in rep:
                print(f"  {k}: {rep[k]} ({rep[k + '_bytes']} bytes)")
        if "smoke" in rep:
            sm = rep["smoke"]
            print(f"  installed: {sm['location']}; {sm['checks']} checks in {sm['seconds']} s")
        for p in rep["problems"]:
            print(f"problem: {p}")
        print("distributions: " + ("passed" if not rep["problems"] else f"{len(rep['problems'])} problems"))
        return 1 if rep["problems"] else 0
    raise AssertionError(args.action)


def _paper(args) -> int:
    from . import paper as P
    rep = P.build(args.root, args.outdir, figures=args.figures, update=getattr(args, "update", False),
                  latex=not getattr(args, "no_latex", False), suite=getattr(args, "suite", None),
                  trace=getattr(args, "trace", False))
    if getattr(args, "json", None):
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=1, default=str)
    pages = rep.get("pages") or {}
    print(f"  built in {rep['outdir']}; suite: {rep.get('suite')}")
    if pages:
        print("  pages: " + ", ".join(f"{d} {n}" for d, n in pages.items()) + f"; main-text figures {rep.get('main_figures')}")
    print("  seconds: " + ", ".join(f"{k} {v}" for k, v in rep["seconds"].items()))
    for c in (rep.get("figures") or {}).items():
        if c[1]["status"] not in ("identical", "stored"):
            print(f"  figure {c[0]}: {c[1]['status']}")
    drift = rep.get("drift", [])
    if drift:
        print(("  written back: " if rep.get("updated") else "  differ from the committed files: ") + ", ".join(drift))
    for p in rep["problems"]:
        print(f"problem: {p}")
    failed = bool(rep["problems"]) or (args.action == "check" and bool(drift))
    print("paper: " + ("passed" if not failed else "failed"))
    return 1 if failed else 0


def _determinism(args) -> int:
    from . import determinism as D
    if args.action == "scan":
        rep = D.scan()
        print(f"  global random state: {len(rep['global_state'])}; fastmath: {len(rep['fastmath'])}; ARPACK calls "
              f"without a start vector: {len(rep['arpack'])}; registered unseeded samplers: {len(rep['unseeded'])}")
        for p in rep["problems"]:
            print(f"problem: {p}")
        print("determinism rules: " + ("kept" if not rep["problems"] else f"{len(rep['problems'])} problems"))
        return 1 if rep["problems"] else 0
    rep = D.repeat_check(args.reference, args.records or None, reference_version=args.reference_version, save=args.save)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=1)
    print(f"  {len(rep['identical'])} records identical, {len(rep['differ'])} differ, {len(rep['errors'])} failed")
    for k in rep["differ"]:
        d = rep["records"][k]["diffs"]
        print(f"  {k}: " + "; ".join(f"{c} ({why}{'' if rel is None else f', {rel:.1e}'})" for c, why, rel in d[:3]))
    return 1 if rep["differ"] or rep["errors"] else 0


def _reproduce(args) -> int:
    from . import reproduce as RP
    if args.action == "check":
        rep = RP.check_manifest(args.root)
        print(f"  rules: {rep['rules'][2]} of level 2, {rep['rules'][3]} of level 3; stored entries: "
              + ", ".join(f"{n} {k}" for k, n in rep["stored"].items() if n))
        print("  traced reads: " + (", ".join(f"{n} {k}" for k, n in rep["coverage"].items()) or "none"))
        if args.write:
            RP.write_map(args.root)
            print(f"  wrote {RP.MAP}")
        for p in rep["problems"]:
            print(f"problem: {p}")
        print("manifest: " + ("consistent" if not rep["problems"] else f"{len(rep['problems'])} problems"))
        return 1 if rep["problems"] else 0
    if args.action == "suite":
        if args.all:
            suite = RP.compute_suite(jobs=args.jobs, trace=args.trace, root=args.root)
        else:
            suite = RP.compute_suite(args.keys or None, jobs=args.jobs, trace=args.trace, root=args.root, incremental=True)
        trace = suite.pop("trace", None)
        path = RP.write_stored_suite(suite, args.root, path=args.out)
        if trace is not None:
            RP.update_trace(trace, args.root)
            print(f"  traced {len(trace)} validators into {RP.TRACE}")
        rt = suite["runtime"]
        print(f"  {rt['records']} records: {len(rt['reused'])} current and kept, {len(rt['computed'])} computed "
              f"({rt['computed_seconds'] / 60:.1f} min of records, {rt['seconds'] / 60:.1f} min on {args.jobs} processes)")
        print(f"  {suite['n_total']} checks, {suite['n_passed']} passed; stored in {path}")
        return 0
    if args.dry_run:
        for s in RP.plan(args.level, args.root, args.only):
            est = f" (about {s['estimate_min']:g} min)" if s.get("estimate_min") else ""
            print(f"  {s['step']}{est}" + (f" [{s['cluster']}]" if s.get("cluster") else ""))
        return 0
    rep = RP.reproduce(args.level, args.root, args.outdir, jobs=args.jobs, only=args.only, update=args.update,
                       record=args.record, paper=not args.no_paper, prepare=args.prepare)
    if args.json:
        with open(args.json, "w", encoding="utf-8") as f:
            json.dump(rep, f, indent=1, default=str)
    print(f"  level {rep['level']}: {rep['what']}")
    for name, st in rep["steps"].items():
        extra = f" [{st['status']}]" if isinstance(st, dict) and st.get("status") else ""
        sec = st.get("seconds") if isinstance(st, dict) else None
        print(f"  {name}: " + (f"{sec} s" if sec is not None else "") + extra)
    for p in rep["problems"]:
        print(f"problem: {p}")
    print(f"level {rep['level']}: " + ("reproduced" if not rep["problems"] else f"{len(rep['problems'])} problems")
          + f" in {rep['seconds']} s ({rep['outdir']})")
    return 1 if rep["problems"] else 0


def _suite(args) -> int:
    from .benchmarks import runner as R
    if args.action == "tiers":
        t = R.tiers(root=args.root)
        cost = {k: e["seconds"] for k, e in R.load_stored(root=args.root).items()}
        for name in R.TIERS:
            keys = t[name]
            print(f"  {name}: {len(keys)} records, {sum(cost.get(k, 0.0) for k in keys) / 60:.1f} min on one core")
        print(f"  quick: at most {R.QUICK_SECONDS:g} s each, closed forms, arithmetic and illustrative models; "
              f"heavy: above {R.HEAVY_SECONDS:g} s each ({', '.join(t['heavy']) or 'none'})")
        return 0
    if args.action == "impact":
        entries = R.load_stored(root=args.root)
        for target in args.targets:
            keys = R.impact(target, entries)
            print(f"  {target}: {len(keys)} records" + (f" ({', '.join(keys[:12])}{' ...' if len(keys) > 12 else ''})" if keys else ""))
        return 0
    if args.action == "status":
        from . import reproduce as RP
        s = RP.load_stored_suite(args.root)
        st = s["stored"]
        print(f"  {RP.STORED_SUITE}: {st['records']} records, computed with {', '.join(st['versions'])}; "
              f"{s['n_total']} checks, {s['n_passed']} passed")
        for k, why in list(st["stale"].items())[:args.show]:
            print(f"  stale: {k}: " + "; ".join(" ".join(map(str, w)) for w in why[:3]) + (" ..." if len(why) > 3 else ""))
        for k in st["missing"]:
            print(f"  no record: {k}")
        for k in st["extra"]:
            print(f"  no validator: {k}")
        if st["environment_differs"]:
            first = next(iter(st["environment_differs"].values()))
            print(f"  computed in another environment: {len(st['environment_differs'])} records (first: "
                  + ", ".join(f"{w[0]} {w[1]} here {w[2]}" for w in first[:3]) + "); `suite run` recomputes them here")
        if args.json:
            Path(args.json).write_text(json.dumps({k: v for k, v in st.items()}, indent=1, default=str) + "\n")
        print("stored suite: " + ("current" if st["current"] else f"not current ({len(st['stale'])} records stale, "
                                  f"{len(st['missing'])} missing, {len(st['extra'])} without a validator)"))
        return 0 if st["current"] or not args.require_current else 1
    # run
    def progress(r):
        if args.verbose:
            print(f"  computed {r['key']} ({r['seconds']:.1f} s)", flush=True)
    s = R.run_suite(args.keys or None, tier=args.tier, jobs=args.jobs, cache=args.cache, stored=not args.no_stored,
                    recompute=args.recompute, root=args.root, progress=progress)
    rt = s["runtime"]
    print(f"  {rt['records']} records{f' ({args.tier} tier)' if args.tier else ''}: {len(rt['reused'])} reused, "
          f"{len(rt['computed'])} computed ({rt['computed_seconds']:.0f} s of records) in {rt['seconds']:.0f} s on "
          f"{args.jobs} processes")
    print(f"  {s['n_total']} checks, {s['n_passed']} passed" + (f"; known failures: {', '.join(s['known_failures'])}"
                                                               if s["known_failures"] else ""))
    out = {"runtime": rt, "n_total": s["n_total"], "n_passed": s["n_passed"], "known_failures": s["known_failures"]}
    ok = bool(s["all_passed_except_known"])
    if args.compare_stored:
        from . import reproduce as RP
        stored = RP.load_stored_suite(args.root, check=False)
        keys = [k for k in rt["computed"] if k in stored["entries"]]
        c = RP.compare_suites(R.assemble(stored["entries"], keys), R.assemble(s["entries"], keys), rtol=args.rtol,
                              atol=args.atol)
        c["records_not_stored"] = [k for k in rt["computed"] if k not in stored["entries"]]
        out["compare_stored"] = c
        print(f"  against the stored suite: {c['identical']} of {c['checks']} checks identical, {c['within']} within "
              f"{args.rtol:g} relative, {len(c['differ'])} differ, {len(c['verdict_changed'])} verdicts changed, "
              f"{len(c['missing'])} missing, {len(c['added'])} new")
        for d in c["differ"][:10]:
            print(f"  differs: {d[0]}: {d[1]} -> {d[2]}")
        ok = ok and not (c["differ"] or c["verdict_changed"] or c["missing"])
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1, default=str) + "\n")
    return 0 if ok else 1


def _perf(args) -> int:
    from .benchmarks import performance as PF
    from .release import default_root
    root = Path(args.root).resolve() if args.root else default_root()
    m = PF.measure_kernels(quick=args.quick, repeats=args.repeats)
    for name, v in m["kernels"].items():
        print(f"  {name:24s} {v['seconds']:10.4f} s  {v['what']}")
    if args.action == "update":
        p = root / PF.BASELINES
        p.write_text(json.dumps(m, indent=1) + "\n", encoding="utf-8")
        doc = root / "docs" / "performance.md"
        text = doc.read_text(encoding="utf-8")
        begin, end = "<!-- measured: generated by ultrafastq perf update -->\n", "<!-- end of the measured section -->\n"
        section = begin + PF.performance_section(m) + end
        if begin in text:
            text = text[:text.index(begin)] + section + text[text.index(end) + len(end):]
        else:
            text = text.rstrip() + "\n\n## Measured\n\n" + section
        doc.write_text(text, encoding="utf-8")
        print(f"  wrote {PF.BASELINES} and the measured section of docs/performance.md")
        return 0
    out = {"measurement": m}
    rc = 0
    if args.compare:
        c = PF.compare_to_baseline(m, json.loads(Path(args.compare).read_text()), slowdown=args.slowdown)
        out["comparison"] = c
        for name, r in c["kernels"].items():
            print(f"  {name:24s} {r['ratio']:6.2f} x the baseline")
        if not c["comparable"]:
            print("  another machine or size than the baselines: the times are not compared")
        elif c["regressions"]:
            print(f"regressions (slower than {c['slowdown']:g} x): {', '.join(c['regressions'])}")
            rc = 1
        else:
            print("performance: no regression")
    if args.json:
        Path(args.json).write_text(json.dumps(out, indent=1) + "\n")
    return rc


def _plugin(args) -> int:
    from . import plugins as PL
    if args.action == "new":
        try:
            files = PL.new_plugin(args.name, args.outdir, package=args.package)
        except (FileExistsError, ValueError) as exc:
            print(f"plugin new: {exc}")
            return 1
        root = Path(args.outdir) / args.name
        print(f"  wrote {len(files)} files into {root}:")
        for f in files:
            print(f"    {f.relative_to(root).as_posix()}")
        print(f"  next: cd {root} && python -m pip install -e '.[test]' && python -m pytest")
        return 0
    if args.action == "list":
        found = PL.discover_entry_points()
        rows = PL.plugin_catalogue()
        print(f"plugin API {PL.PLUGIN_API}: {len(PL.PROTOCOLS)} kinds")
        for kind in PL.PROTOCOLS:
            print(f"  {kind:22s} {', '.join(PL.protocol_members(kind))}")
        failed = {n: str(k).partition(": ")[2] for n, k in found.items() if str(k).startswith("failed: ")}
        print(f"{len(rows)} registered plugins ({len(found)} entry points, {len(failed)} of them not loaded):")
        for r in rows:
            m = r["manifest"]
            print(f"  {r['kind']:22s} {r['name']:40s} {(m['level'] or '—') if m else 'no manifest'}")
        for n, why in failed.items():
            print(f"  entry point {n} was not loaded: {why}")
        out = {"api": PL.PLUGIN_API, "kinds": {k: list(PL.protocol_members(k)) for k in PL.PROTOCOLS}, "plugins": rows,
               "failed_entry_points": failed}
        if args.builtin:
            b = PL.builtin_catalogue()
            out["builtin"] = b
            print("the library's own implementations:")
            for kind, names in b.items():
                print(f"  {kind:22s} {len(names):4d}  {', '.join(names[:6])}{', ...' if len(names) > 6 else ''}")
        if args.json:
            Path(args.json).write_text(json.dumps(out, indent=1, default=str) + "\n")
        return 0
    import importlib
    mod = args.target.partition(":")[0]
    try:
        module = importlib.import_module(mod)
        if callable(getattr(module, "register", None)):
            module.register()
        obj = PL.load_object(args.target, args.kind)
    except Exception as exc:  # noqa: BLE001  (reported)
        print(f"plugin check: cannot load {args.target}: {type(exc).__name__}: {exc}")
        return 1
    manifest = args.manifest
    if manifest is None and hasattr(module, "PLUGIN_MANIFEST"):
        manifest = module
    rep = PL.contract_check(obj, args.kind, manifest=manifest, evidence=not args.no_evidence)
    print(PL.contract_text(rep))
    # how the visual layer draws it: drawing is library API, not plugin API, so this is reported,
    # never part of the verdict
    from .viz.adapters import drawing_of
    draws = drawing_of(obj)
    rep["draws"] = draws
    print("draws: " + PL.draws_text(draws))
    if args.json:
        Path(args.json).write_text(json.dumps(rep, indent=1, default=str) + "\n")
    return 0 if rep["passed"] else 1


def _cite(args) -> int:
    from .citation import cite
    print(cite(args.format, records=args.records or [], datasets=args.datasets or []), end="")
    return 0


def _config_pairs(values) -> tuple:
    """The arguments that follow ``--config``: the leading ``KEY=VALUE`` settings as a dict, and the arguments after
    them, which are targets (``--config`` takes every argument up to the next option, so targets written after the
    settings arrive with them). ``--config`` without a setting is an error."""
    import re
    if values is None:
        return {}, []
    pair = re.compile(r"[A-Za-z_][A-Za-z0-9_.-]*=")
    n = 0
    while n < len(values) and pair.match(values[n]):
        n += 1
    if n == 0:
        raise ValueError("--config needs settings of the form KEY=VALUE" + (f", not {values[0]!r}" if values else ""))
    return dict(kv.split("=", 1) for kv in values[:n]), list(values[n:])


def _workflow(args) -> int:
    from . import workflows as WF
    if args.action == "list":
        for name, w in WF.WORKFLOWS.items():
            print(f"  {name}: {w['what']} (replaces {w['replaces']}; acceptance: {w['accept']})")
        print("  profiles: " + ", ".join(WF.PROFILES))
        return 0
    if args.action == "ingest":
        rep = WF.ingest(args.name, args.run, args.root, rules=args.rules or (), apply=args.apply)
        if args.report:
            with open(args.report, "w", encoding="utf-8") as f:
                f.write(rep["report"])
        for r in rep["files"]:
            print(f"  {r['file']}: {r['status']}")
        print(f"ingest {args.name}: {len(rep['files'])} files" + (", applied" if args.apply else " (dry: --apply writes them)"))
        return 0
    try:
        config, after = _config_pairs(args.config)
    except ValueError as exc:
        print(f"ultrafastq workflow {args.action}: {exc}", file=sys.stderr)
        return 2
    cmd = WF.snakemake_command(args.name, profile=args.profile, root=args.root, targets=list(args.targets) + after, config=config,
                               directory=args.directory, dry_run=args.dry_run, cores=args.cores)
    if args.action == "command":
        import shlex
        print(" ".join(shlex.quote(c) for c in cmd))
        return 0
    import importlib.util
    import subprocess
    if importlib.util.find_spec("snakemake") is None:
        print("Snakemake is not installed: pip install -e \".[workflows]\"", file=sys.stderr)
        return 1
    return subprocess.run(cmd).returncode


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Run the ``ultrafastq`` command with ``argv`` (default: the process arguments); returns the exit status."""
    p = argparse.ArgumentParser(prog="ultrafastq", description="ultrafastQ: the library's command line.")
    sub = p.add_subparsers(dest="command", metavar="command")
    v = sub.add_parser("version", help="the version of the library and of its environment")
    v.add_argument("--json", action="store_true", help="print the environment as JSON")
    r = sub.add_parser("release", help="release tooling of a checkout")
    rs = r.add_subparsers(dest="action", metavar="action")
    c = rs.add_parser("check", help="the version sites, the changelog entry and the release date agree")
    c.add_argument("--root", help="the checkout (default: the one holding this package)")
    c.add_argument("--tag", help="a tag that must name the version, e.g. v3.0.0")
    b = rs.add_parser("bump", help="write a new version into every version site")
    b.add_argument("version")
    b.add_argument("--root")
    b.add_argument("--date", help="the release date, YYYY-MM-DD (default: today, UTC)")
    b.add_argument("--dry-run", action="store_true")
    n = rs.add_parser("notes", help="the changelog entry of a version")
    n.add_argument("--version")
    n.add_argument("--root")
    d = rs.add_parser("dist-check", help="build the sdist and the wheel and check them")
    d.add_argument("--root")
    d.add_argument("--outdir", help="where to build (default: a new temporary directory)")
    d.add_argument("--install", action="store_true", help="install the wheel into a new environment and run the smoke test")
    d.add_argument("--lock", help="install this locked environment (with its hashes) instead of the extras")
    d.add_argument("--venv-python", help="the interpreter of the clean environment (e.g. python3.12 for the locks)")
    d.add_argument("--json", help="also write the report to this file")
    lk = rs.add_parser("locks", help="the locked environments of requirements/ are complete and consistent")
    lk.add_argument("--root")
    pp = sub.add_parser("paper", help="build the manuscript, the supplement and the companion from the checkout")
    ps = pp.add_subparsers(dest="action", metavar="action")
    for name, text in (("build", "the numbers, tables and PDFs, with the checks"),
                       ("check", "build in a temporary directory; fail on a problem or on generated files that changed")):
        a = ps.add_parser(name, help=text)
        a.add_argument("--root", help="the checkout (default: the one holding this package)")
        a.add_argument("--outdir", help="the build directory (default: a new temporary directory)")
        a.add_argument("--figures", action="store_true", help="also redraw the figures and compare them")
        a.add_argument("--suite", help="a pickled validation suite to use (default: the test session's cache)")
        a.add_argument("--json", help="also write the report to this file")
        if name == "build":
            a.add_argument("--update", action="store_true", help="write the regenerated files back into paper/")
            a.add_argument("--no-latex", action="store_true", help="regenerate the files only")
            a.add_argument("--trace", action="store_true", help="record the files every generator and producer reads")
    dt = sub.add_parser("determinism", help="the determinism rules and the repeat check")
    ds = dt.add_subparsers(dest="action", metavar="action")
    ds.add_parser("scan", help="no global random state, no fastmath, every unseeded generator registered")
    rp = ds.add_parser("repeat", help="rerun validation records and compare every value with a stored run")
    rp.add_argument("--reference", required=True, help="a pickled validation suite of the same library version")
    rp.add_argument("--records", nargs="*", help="the records (default: all)")
    rp.add_argument("--reference-version", help="the library version that computed the reference")
    rp.add_argument("--save", help="pickle the fresh results here (the reference of a second run)")
    rp.add_argument("--json", help="also write the report to this file")
    rr = sub.add_parser("reproduce", help="the reproduction levels: the papers from stored or recomputed results")
    rrs = rr.add_subparsers(dest="action", metavar="action")
    a = rrs.add_parser("paper", help="run a level: 0 installation and tests, 1 stored results, 2 recomputed, 3 cluster")
    a.add_argument("--level", type=int, required=True, choices=(0, 1, 2, 3))
    a.add_argument("--root", help="the checkout (default: the one holding this package)")
    a.add_argument("--outdir", help="the working directory (default: a new temporary one; a previous one resumes)")
    a.add_argument("--jobs", type=int, default=1, help="processes for the tests (L0) and the rules (L2)")
    a.add_argument("--only", nargs="*", help="these rules only (L2, L3)")
    a.add_argument("--update", action="store_true", help="write the trace back into the checkout (L1)")
    a.add_argument("--record", action="store_true", help="record the measured run in docs/data/reproduce_runs.json")
    a.add_argument("--no-paper", action="store_true", help="L2: do not rebuild the papers on the recomputed results")
    a.add_argument("--prepare", action="store_true", help="L2: only copy the checkout (the first job of a workflow)")
    a.add_argument("--dry-run", action="store_true", help="list the steps of the level")
    a.add_argument("--json", help="also write the report to this file")
    a = rrs.add_parser("check", help="the manifest reproduce.toml against the checkout and the trace")
    a.add_argument("--root")
    a.add_argument("--write", action="store_true", help="regenerate docs/reproduction.md")
    a = rrs.add_parser("suite", help="compute the validation suite and store it (paper/data/validation_suite.json)")
    a.add_argument("--root")
    a.add_argument("--jobs", type=int, default=1, help="worker processes")
    a.add_argument("--all", action="store_true", help="compute every record (default: only those that are not current)")
    a.add_argument("--keys", nargs="*", help="compute these records too")
    a.add_argument("--trace", action="store_true", help="record the files each validator reads (in the trace)")
    a.add_argument("--out", help="write here instead of paper/data/validation_suite.json")
    su = sub.add_parser("suite", help="the validation suite, record by record: run, status, tiers, impact")
    sus = su.add_subparsers(dest="action", metavar="action")
    a = sus.add_parser("run", help="the suite with its current records reused and the others computed")
    a.add_argument("--root")
    a.add_argument("--tier", choices=("quick", "full", "heavy"))
    a.add_argument("--keys", nargs="*", help="these records only")
    a.add_argument("--jobs", type=int, default=1, help="worker processes")
    a.add_argument("--cache", help="a directory of computed records, reused when current")
    a.add_argument("--no-stored", action="store_true", help="do not reuse the records of the stored suite")
    a.add_argument("--recompute", action="store_true", help="compute every record")
    a.add_argument("--compare-stored", action="store_true", help="compare the computed records with the stored ones "
                   "(bit for bit, or within --rtol and --atol)")
    a.add_argument("--rtol", type=float, default=0.0, help="relative tolerance of --compare-stored (another machine)")
    a.add_argument("--atol", type=float, default=0.0, help="absolute tolerance of --compare-stored")
    a.add_argument("--json", help="write the run's report here")
    a.add_argument("--verbose", action="store_true", help="print every record as it is computed")
    a = sus.add_parser("status", help="whether the stored suite is current, and which records are not and why")
    a.add_argument("--root")
    a.add_argument("--show", type=int, default=20, help="stale records to list")
    a.add_argument("--json", help="write the status here")
    a.add_argument("--require-current", action="store_true", help="fail unless the stored suite is current")
    a = sus.add_parser("tiers", help="the tiers of the suite and their run times")
    a.add_argument("--root")
    a = sus.add_parser("impact", help="the records that a change of a module, definition, data file or package makes stale")
    a.add_argument("targets", nargs="+", help="e.g. ultrafastq.experiment, ultrafastq.experiment:run_experiment, numpy")
    a.add_argument("--root")
    pf = sub.add_parser("perf", help="the tracked kernels: their times, baselines and regressions")
    pfs = pf.add_subparsers(dest="action", metavar="action")
    for name, text in (("run", "time the tracked kernels (and compare them with their baselines)"),
                       ("update", "time them and store the baselines and the measured section of docs/performance.md")):
        a = pfs.add_parser(name, help=text)
        a.add_argument("--root")
        a.add_argument("--quick", action="store_true", help="smaller sizes")
        a.add_argument("--repeats", type=int, default=3, help="the best of this many timings")
        if name == "run":
            a.add_argument("--compare", help="baselines to compare with (docs/data/performance_baselines.json)")
            a.add_argument("--slowdown", type=float, default=1.2, help="the factor above which a kernel has regressed")
            a.add_argument("--json", help="write the measurement (and the comparison) here")
    pg = sub.add_parser("plugin", help="plugin API 1.0: the registered plugins, the contract harness, the template")
    pgs = pg.add_subparsers(dest="action", metavar="action")
    a = pgs.add_parser("list", help="the protocols and the registered plugins with their manifests")
    a.add_argument("--builtin", action="store_true", help="also the library's own implementations of each kind")
    a.add_argument("--json", help="write the catalogue here")
    a = pgs.add_parser("check", help="the contract harness on a plugin: manifest, protocol, behaviour, evidence")
    a.add_argument("target", help="MODULE:OBJECT (a class is made with no arguments)")
    a.add_argument("--kind", help="the kind to check it as (default: its manifest's)")
    a.add_argument("--manifest", help="the plugin's pyproject.toml (default: the module's PLUGIN_MANIFEST)")
    a.add_argument("--no-evidence", action="store_true", help="do not run the records and identities it names")
    a.add_argument("--json", help="write the report here")
    a = pgs.add_parser("new", help="a new plugin from the template")
    a.add_argument("name", help="the distribution's name, e.g. ultrafastq-mymedium")
    a.add_argument("--outdir", default=".", help="where to write it (default: here)")
    a.add_argument("--package", help="the module's name (default: the name in lower case, - as _)")
    ct = sub.add_parser("cite", help="what to cite: the article, the release, the papers of records and datasets")
    ct.add_argument("--records", nargs="*", help="validation records whose source papers to cite")
    ct.add_argument("--datasets", nargs="*", help="measured datasets (uqdata) whose papers to cite")
    ct.add_argument("--format", default="text", choices=("text", "markdown", "bibtex"))
    wf = sub.add_parser("workflow", help="the workflows of the repository (Snakemake) and their results")
    wfs = wf.add_subparsers(dest="action", metavar="action")
    wfs.add_parser("list", help="the workflows and the site profiles")
    for name, text in (("command", "print the Snakemake command of a workflow"), ("run", "run a workflow with Snakemake")):
        a = wfs.add_parser(name, help=text)
        a.add_argument("name")
        a.add_argument("targets", nargs="*", help="rules or files to make (default: the workflow's first rule)")
        a.add_argument("--profile", default="local", help="the site profile of profiles/ (default: local)")
        a.add_argument("--root", help="the checkout (default: the one holding this package)")
        a.add_argument("--directory", help="the working directory of the run")
        a.add_argument("--config", nargs="*", metavar="KEY=VALUE",
                       help="settings of the workflow's configuration; arguments after the last KEY=VALUE are targets")
        a.add_argument("--cores", type=int)
        a.add_argument("--dry-run", action="store_true")
    a = wfs.add_parser("ingest", help="bring a finished run's results into the checkout, with the report of the changes")
    a.add_argument("name")
    a.add_argument("--run", required=True, help="the working directory of the finished run")
    a.add_argument("--root")
    a.add_argument("--rules", nargs="*", help="reproduce: the rules whose recomputed outputs to bring in")
    a.add_argument("--apply", action="store_true", help="write the files (otherwise only compare them)")
    a.add_argument("--report", help="write the report (Markdown, for the pull request) here")
    args = p.parse_args(argv)
    if args.command == "version":
        return _version(args)
    if args.command == "release" and args.action:
        return _release(args)
    if args.command == "paper" and args.action:
        return _paper(args)
    if args.command == "determinism" and args.action:
        return _determinism(args)
    if args.command == "reproduce" and args.action:
        return _reproduce(args)
    if args.command == "workflow" and args.action:
        return _workflow(args)
    if args.command == "suite" and args.action:
        return _suite(args)
    if args.command == "perf" and args.action:
        return _perf(args)
    if args.command == "plugin" and args.action:
        return _plugin(args)
    if args.command == "cite":
        return _cite(args)
    {"release": r, "paper": pp, "determinism": dt, "reproduce": rr, "workflow": wf, "suite": su,
     "perf": pf, "plugin": pg}.get(args.command, p).print_help()
    return 1


if __name__ == "__main__":                                  # pragma: no cover
    sys.exit(main())
