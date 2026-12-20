"""The links of the documentation.

Every relative link of the Markdown files of the repository (the README and the governance files, ``docs/``, the
READMEs of ``paper/``, ``docker/``, ``requirements/``, ``tutorials/`` and the extension packages) must point to a file or
directory that exists.  With ``--external``, every web link of those files and the DOI of every benchmark record must
answer (the CI's weekly job ``links.yml``; a server that refuses robots, 401/403/429, is reported, not failed).
Usage: python tools/check_links.py [--external] [--json FILE]; returns 1 when a link is broken."""
import json
import re
import sys
from pathlib import Path
from urllib.parse import unquote

ROOT = Path(__file__).resolve().parents[1]
LINK = re.compile(r"(?<!!)\[(?:[^\]\[]|\[[^\]]*\])*\]\(\s*<?([^)\s>]+)>?(?:\s+\"[^\"]*\")?\s*\)")
IMAGE = re.compile(r"!\[[^\]]*\]\(\s*<?([^)\s>]+)>?\s*\)")
FENCE = re.compile(r"^(```|~~~)")
SKIP_DIRS = {".git", "_build", "_generated", "node_modules", ".pytest_cache", "__pycache__"}
REFUSES_ROBOTS = (401, 403, 405, 429)
#: The directories of the pages that docs/gen_site.py generates for the site (docs/_generated/, not committed).
GENERATED = ("records", "api", "notebooks", "repository", "gallery")


def markdown_files(root: Path = ROOT) -> list:
    """The Markdown files whose links are checked."""
    files = sorted(root.glob("*.md"))
    for d in ("docs", "paper", "docker", "requirements", "tutorials", "packages", "apptainer", "workflows", "profiles", ".github",
              "Use Guides"):
        if (root / d).is_dir():
            files += sorted(p for p in (root / d).rglob("*.md") if not SKIP_DIRS & set(p.relative_to(root).parts))
    return files


def links(path: Path) -> list:
    """The links of a Markdown file outside code blocks and inline code, as (line, target)."""
    out, fenced = [], False
    for i, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if FENCE.match(line.strip()):
            fenced = not fenced
            continue
        if fenced:
            continue
        text = re.sub(r"`[^`]*`", "", line)
        out += [(i, m.group(1)) for m in LINK.finditer(text)] + [(i, m.group(1)) for m in IMAGE.finditer(text)]
    return out


def check_relative(root: Path = ROOT) -> dict:
    """Every relative link resolves: ``broken`` lists (file, line, target)."""
    broken, n = [], 0
    for f in markdown_files(root):
        for line, target in links(f):
            if re.match(r"^[a-z][a-z0-9+.-]*:", target, re.I) or target.startswith("#") or "{" in target:
                continue                                     # a web or mail link, an anchor, a template placeholder
            n += 1
            path = unquote(target.split("#", 1)[0].split("?", 1)[0])     # a space in a path is written %20
            if not path:
                continue
            dest = (root / path.lstrip("/")) if path.startswith("/") else (f.parent / path)
            parts = dest.resolve().relative_to(root).parts if dest.resolve().is_relative_to(root) else ()
            if parts[:2] == ("docs", "_generated") and len(parts) > 2 and parts[2] in GENERATED:
                continue                                     # a page that docs/gen_site.py writes for the site
            if not dest.exists():
                broken.append((f.relative_to(root).as_posix(), line, target))
    return {"files": len(markdown_files(root)), "links": n, "broken": broken}


def external_targets(root: Path = ROOT) -> dict:
    """The web links of the Markdown files and the DOIs of the benchmark records, each with where it appears."""
    found: dict = {}
    for f in markdown_files(root):
        for line, target in links(f):
            if target.startswith(("http://", "https://")):
                found.setdefault(target, []).append(f"{f.relative_to(root).as_posix()}:{line}")
    sys.path.insert(0, str(root / "src"))
    from ultrafastq.benchmarks import get_benchmark, list_benchmarks
    for k in list_benchmarks():
        doi = (get_benchmark(k).doi or "").strip()
        if doi:
            found.setdefault(f"https://doi.org/{doi}", []).append(f"record {k}")
    return found


def check_external(root: Path = ROOT, timeout: float = 20.0) -> dict:
    """Request every web link and DOI: ``broken`` (no answer, or 404 and the like) and ``refused`` (401/403/405/429)."""
    import urllib.error
    import urllib.request
    broken, refused = [], []
    targets = external_targets(root)
    for url, where in sorted(targets.items()):
        req = urllib.request.Request(url, method="GET", headers={"User-Agent": "ultrafastq-link-check"})
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                code = r.status
        except urllib.error.HTTPError as e:
            code = e.code
        except Exception as e:  # noqa: BLE001  (no answer)
            broken.append((url, where, f"{type(e).__name__}: {e}"))
            continue
        if code in REFUSES_ROBOTS:
            refused.append((url, where, code))
        elif code >= 400:
            broken.append((url, where, code))
    return {"links": len(targets), "broken": broken, "refused": refused}


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    rel = check_relative()
    out = {"relative": rel}
    print(f"relative links: {rel['links']} in {rel['files']} files, {len(rel['broken'])} broken")
    for f, line, t in rel["broken"]:
        print(f"  {f}:{line}: {t}")
    bad = bool(rel["broken"])
    if "--external" in argv:
        ext = check_external()
        out["external"] = ext
        print(f"web links and DOIs: {ext['links']}, {len(ext['broken'])} broken, {len(ext['refused'])} refused to a robot")
        for url, where, why in ext["broken"]:
            print(f"  {url} ({why}): {', '.join(where[:3])}")
        bad = bad or bool(ext["broken"])
    if "--json" in argv:
        Path(argv[argv.index("--json") + 1]).write_text(json.dumps(out, indent=1, default=str) + "\n")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
