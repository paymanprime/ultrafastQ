"""Install and test the locked environments again.

    python docs/lock_tests.py [names ...]          # -> docs/data/lock_tests.json (about 30 minutes)

Every CPU lock of ``requirements/`` (``release.LOCKS``) is installed with ``--require-hashes`` into a new Python 3.12
environment, and the wheel of the checkout without dependencies on top of it (``release.dist_check(install=True,
lock=...)``).  There every namespace must import, ``ultrafastq version`` must run and the smoke validators must pass:
the validators that read the package's data (``release.SMOKE_RECORDS``) where the lock holds the validation extras, and
the two uqdata validators (spasibko2017, heimerl2024) elsewhere.  Each environment is removed after its test.

The CUDA lock is not installed here: its CUDA wheels take several gigabytes and need a GPU to run.  Instead every pin
is looked up on the index (PyPI's JSON API): the release must exist, every hash of the lock must be the digest of one
of its files, and one locked file must install on Python 3.12 for x86-64 Linux (manylinux_2_28 or older, or pure
Python, or an sdist).
"""
import json
import os
import re
import shutil
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT / "src"))
from ultrafastq import release  # noqa: E402

PY312 = shutil.which("python3.12") or "/usr/bin/python3.12"
UQDATA_RECORDS = ("spasibko2017", "heimerl2024")


def _locked_files(text: str) -> dict:
    """name -> (version, [sha256, ...]) of a lock written by uv with hashes."""
    pins, cur = {}, None
    for line in text.splitlines():
        m = re.match(r"^([A-Za-z0-9][A-Za-z0-9._-]*)(?:\[[^\]]*\])?==([^\s;\\]+)", line)
        if m:
            cur = re.sub(r"[-_.]+", "-", m.group(1)).lower()
            pins[cur] = (m.group(2), [])
        elif cur and "--hash=sha256:" in line:
            pins[cur][1].extend(re.findall(r"--hash=sha256:([0-9a-f]{64})", line))
    return pins


def _installable(filename: str) -> bool:
    """A file of a release that installs on CPython 3.12 for x86-64 Linux with glibc 2.28."""
    from packaging.tags import compatible_tags, cpython_tags
    from packaging.utils import parse_wheel_filename
    if not filename.endswith(".whl"):
        return filename.endswith((".tar.gz", ".zip"))
    platforms = [f"manylinux_2_{m}_x86_64" for m in range(28, 4, -1)] + ["manylinux2014_x86_64", "manylinux2010_x86_64",
                                                                            "manylinux1_x86_64", "linux_x86_64"]
    supported = set(cpython_tags((3, 12), platforms=platforms)) | set(compatible_tags((3, 12), "cp312", platforms))
    return bool(set(parse_wheel_filename(filename)[3]) & supported)


def index_check(name: str) -> dict:
    """Every pin of ``requirements/<name>.txt`` against the index, without downloading the distributions."""
    pins = _locked_files((ROOT / "requirements" / f"{name}.txt").read_text())
    problems, files = [], 0
    for pkg, (version, hashes) in sorted(pins.items()):
        try:
            with urllib.request.urlopen(f"https://pypi.org/pypi/{pkg}/{version}/json", timeout=60) as r:
                rel = json.load(r)
        except Exception as e:                                         # noqa: BLE001
            problems.append(f"{pkg}=={version}: not on the index ({e})")
            continue
        digests = {u["digests"]["sha256"]: u["filename"] for u in rel.get("urls", [])}
        unknown = [h for h in hashes if h not in digests]
        if unknown:
            problems.append(f"{pkg}=={version}: {len(unknown)} of {len(hashes)} hashes are no file of the release")
        ok = [digests[h] for h in hashes if h in digests and _installable(digests[h])]
        if not ok:
            problems.append(f"{pkg}=={version}: no locked file installs on CPython 3.12, x86-64 Linux")
        files += len(hashes)
    return {"lock": f"requirements/{name}.txt", "mode": "index", "packages": len(pins), "hashes": files,
            "problems": problems, "passed": not problems}


def install_check(name: str) -> dict:
    extras = release.LOCKS[name][0]
    records = release.SMOKE_RECORDS if "validation" in extras else UQDATA_RECORDS
    out = Path(tempfile.mkdtemp(prefix=f"lock-{name}-"))
    t0 = time.time()
    try:
        rep = release.dist_check(ROOT, out, install=True, lock=f"requirements/{name}.txt", records=records,
                                 venv_python=PY312)
        venv = out / "venv"
        size = sum(p.stat().st_size for p in venv.rglob("*") if p.is_file()) if venv.is_dir() else 0
    finally:
        shutil.rmtree(out, ignore_errors=True)
    smoke = rep.get("smoke") or {}
    return {"lock": f"requirements/{name}.txt", "mode": "install", "python": "3.12", "records": list(records),
            "seconds": round(time.time() - t0, 1), "environment_mb": round(size / 2**20),
            "command": rep.get("command"), "imports_failed": smoke.get("imports_failed"),
            "checks": smoke.get("checks"), "failed_checks": smoke.get("failed_checks"),
            "problems": rep["problems"], "passed": not rep["problems"]}


def main(names):
    path = HERE / "data" / "lock_tests.json"
    res = json.loads(path.read_text()) if path.is_file() else {}
    res.setdefault("locks", {})
    res["source"] = "docs/lock_tests.py"
    res["version"] = release.check_versions(ROOT)["version"]
    for name in names:
        t0 = time.time()
        r = index_check(name) if name == "cuda" else install_check(name)
        res["locks"][name] = r
        print(f"{name}: {'passed' if r['passed'] else 'FAILED'} in {time.time() - t0:.0f} s"
              + ("" if r["passed"] else f": {r['problems'][:3]}"), flush=True)
        path.write_text(json.dumps(res, indent=1) + "\n")
    rows = res["locks"]
    res["summary"] = {"tested": len(rows), "passed": sum(1 for r in rows.values() if r["passed"]),
                      "installed": sorted(k for k, r in rows.items() if r["mode"] == "install"),
                      "index_only": sorted(k for k, r in rows.items() if r["mode"] == "index")}
    path.write_text(json.dumps(res, indent=1) + "\n")
    print(json.dumps(res["summary"]))


if __name__ == "__main__":
    os.environ.setdefault("PIP_DISABLE_PIP_VERSION_CHECK", "1")
    main(sys.argv[1:] or list(release.LOCKS))
