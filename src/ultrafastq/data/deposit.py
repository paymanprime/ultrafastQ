# SPDX-License-Identifier: MIT
"""Data deposits: the large run stores kept outside the repository, fetched on demand and verified by their checksums.

The repository keeps the small reference data (``docs/data``, ``benchmarks/data``).  The large run stores, the compact
returns of the long runs, are *deposits*: each has a name, its files with their sizes and SHA-256 digests, a
licence, the data the repository derives from it and the script that derives them, and, once it is deposited, a DOI and
the URLs of its files.  The manifest is ``deposits.json`` beside this module; :func:`register_deposit` adds deposits
(a plugin's, or a test's).

:func:`fetch` returns a directory that holds a deposit's files, each verified:

1. the cache, ``$ULTRAFASTQ_DATA_DIR/<name>`` (default ``~/.cache/ultrafastq/data/<name>``), whose files are verified
   on every use (a file that no longer matches is fetched again);
2. mirrors: the ``mirrors`` argument and ``$ULTRAFASTQ_DATA_MIRRORS``, each a base URL (``https://``, ``http://``,
   ``file://``) or a directory, holding ``<name>/<file>`` or ``<file>``.  The entries of the variable are separated
   by ``;`` or white space; directories may also be separated by the path separator (``:`` on Linux and macOS), which
   never splits a URL;
3. the deposit's own URLs (its Zenodo record), once it is published.

A file reaches the cache only after its size and digest match: it is streamed to a temporary file in the cache, which
is renamed when it verifies and deleted when it does not, so the cache never holds a partial or corrupt file, and a
download that grows beyond the stated size is cut off.  ``offline=True`` (or ``$ULTRAFASTQ_OFFLINE=1``) uses the cache
alone.  :func:`stage` copies a deposit's files from a local copy into a directory with the deposit's metadata, ready to
upload; the authors mint the DOI and add the URLs to the manifest at publication.

    python -m ultrafastq.data list | fetch NAME [--mirror M] | verify NAME | stage NAME --source DIR --out DIR
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

__all__ = ["DepositFile", "Deposit", "DepositError", "DepositNotAvailable", "DepositIntegrityError", "deposits",
           "register_deposit", "cache_root", "sha256_file", "fetch", "verify", "stage", "main"]

_MANIFEST = Path(__file__).resolve().parent / "deposits.json"
_NAME = re.compile(r"^[a-z0-9][a-z0-9._-]*$")
_FILE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._+-]*$")
_CHUNK = 1 << 20


class DepositError(Exception):
    """A deposit could not be provided."""


class DepositNotAvailable(DepositError):
    """No source holds the deposit (not in the cache, no mirror, not yet published, or offline)."""


class DepositIntegrityError(DepositError):
    """A source delivered a file whose size or digest differs from the manifest's."""


@dataclass(frozen=True)
class DepositFile:
    name: str
    size: int
    sha256: str

    def __post_init__(self):
        if not _FILE.match(self.name) or ".." in self.name:
            raise ValueError(f"a deposit file name must be a plain file name, not {self.name!r}")
        if not re.fullmatch(r"[0-9a-f]{64}", self.sha256):
            raise ValueError(f"{self.name}: the sha256 must be 64 lowercase hex digits")
        if int(self.size) < 0:
            raise ValueError(f"{self.name}: negative size")


@dataclass(frozen=True)
class Deposit:
    name: str
    title: str
    files: Tuple[DepositFile, ...]
    description: str = ""
    licence: str = ""
    status: str = "staged"                     # "staged" (not yet deposited) or "published"
    doi: Optional[str] = None
    urls: Dict[str, str] = field(default_factory=dict)
    derived: Tuple[str, ...] = ()
    derived_by: str = ""
    notes: str = ""

    def __post_init__(self):
        if not _NAME.match(self.name):
            raise ValueError(f"a deposit name is lower case letters, digits, '.', '_' and '-', not {self.name!r}")
        if self.status not in ("staged", "published"):
            raise ValueError(f"{self.name}: status must be 'staged' or 'published'")
        unknown = set(self.urls) - {f.name for f in self.files}
        if unknown:
            raise ValueError(f"{self.name}: URLs for files not in the deposit: {sorted(unknown)}")

    @property
    def size(self) -> int:
        return sum(int(f.size) for f in self.files)

    def to_dict(self) -> dict:
        return {"title": self.title, "description": self.description, "files": [vars(f) for f in self.files],
                "licence": self.licence, "status": self.status, "doi": self.doi, "urls": dict(self.urls),
                "derived": list(self.derived), "derived_by": self.derived_by, "notes": self.notes}


_REGISTERED: Dict[str, Deposit] = {}


def _from_dict(name: str, d: dict) -> Deposit:
    return Deposit(name=name, title=d["title"], files=tuple(DepositFile(f["name"], int(f["size"]), f["sha256"]) for f in d["files"]),
                   description=d.get("description", ""), licence=d.get("licence", ""), status=d.get("status", "staged"),
                   doi=d.get("doi"), urls=dict(d.get("urls") or {}), derived=tuple(d.get("derived", ())),
                   derived_by=d.get("derived_by", ""), notes=d.get("notes", ""))


def deposits() -> Dict[str, Deposit]:
    """Every deposit: the packaged manifest and the registered ones (a registered deposit replaces one of its name)."""
    raw = json.loads(_MANIFEST.read_text(encoding="utf-8"))
    out = {name: _from_dict(name, d) for name, d in raw["deposits"].items()}
    out.update(_REGISTERED)
    return out


def register_deposit(dep: Deposit) -> Deposit:
    """Add a deposit (a plugin's data, or a test's); returns it."""
    if not isinstance(dep, Deposit):
        raise TypeError("register_deposit takes a Deposit")
    _REGISTERED[dep.name] = dep
    return dep


def _get(name: str) -> Deposit:
    deps = deposits()
    if name not in deps:
        raise KeyError(f"no deposit {name!r} (known: {', '.join(sorted(deps))})")
    return deps[name]


def cache_root(cache: Optional[os.PathLike] = None) -> Path:
    """The cache directory: the argument, ``$ULTRAFASTQ_DATA_DIR`` or ``~/.cache/ultrafastq/data``."""
    if cache is not None:
        return Path(cache)
    env = os.environ.get("ULTRAFASTQ_DATA_DIR")
    if env:
        return Path(env)
    base = os.environ.get("XDG_CACHE_HOME") or str(Path.home() / ".cache")
    return Path(base) / "ultrafastq" / "data"


def sha256_file(path: os.PathLike) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(_CHUNK), b""):
            h.update(block)
    return h.hexdigest()


def _matches(path: Path, f: DepositFile) -> bool:
    return path.is_file() and path.stat().st_size == int(f.size) and sha256_file(path) == f.sha256


def _candidates(dep: Deposit, f: DepositFile, mirrors: Sequence[str]) -> List[str]:
    """The sources of one file in order: each mirror (a directory or a base URL: <name>/<file>, then <file>), then the
    deposit's own URL."""
    out: List[str] = []
    for m in mirrors:
        m = str(m)
        if "://" in m:
            base = m.rstrip("/") + "/"
            out += [base + urllib.parse.quote(dep.name) + "/" + urllib.parse.quote(f.name), base + urllib.parse.quote(f.name)]
        else:
            d = Path(m)
            out += [(d / dep.name / f.name).resolve().as_uri(), (d / f.name).resolve().as_uri()]
    if f.name in dep.urls:
        out.append(dep.urls[f.name])
    return out


#: Why a source did not deliver a file: it does not hold it or cannot be reached, or it delivered a wrong file.
_ABSENT, _WRONG = "absent", "wrong"


def _env_mirrors() -> List[str]:
    """The mirrors of ``$ULTRAFASTQ_DATA_MIRRORS``: its entries separated by ``;`` or white space; an entry without
    ``://`` is a directory or several joined by the path separator, and a URL is never split."""
    out: List[str] = []
    for entry in re.split(r"[;\s]+", os.environ.get("ULTRAFASTQ_DATA_MIRRORS", "")):
        out += [entry] if "://" in entry else [m for m in entry.split(os.pathsep) if m]
    return [m for m in out if m]


def _check_mirrors(mirrors: Sequence[str]) -> None:
    for m in mirrors:
        scheme = urllib.parse.urlparse(str(m)).scheme
        if "://" in str(m) and scheme not in ("http", "https", "file"):
            raise ValueError(f"unsupported mirror scheme {scheme!r} in {str(m)!r} (http, https, file or a directory)")


def _download(url: str, f: DepositFile, dest: Path, timeout: float) -> Tuple[bool, str, str]:
    """Stream ``url`` into a temporary file beside ``dest``; rename it to ``dest`` when its size and digest match.
    Returns (ok, kind, reason): ``kind`` is "ok", :data:`_ABSENT` (the source does not hold the file or cannot be
    reached) or :data:`_WRONG` (it delivered a file of another size or digest)."""
    if url.startswith("file://"):
        local = Path(urllib.request.url2pathname(urllib.parse.urlparse(url).path))
        if not local.is_file():
            return False, _ABSENT, "missing"
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{f.name}.", suffix=".part", dir=str(dest.parent))
    tmp = Path(tmp_name)
    try:
        h, n = hashlib.sha256(), 0
        with os.fdopen(fd, "wb") as out, urllib.request.urlopen(url, timeout=timeout) as resp:   # noqa: S310 (checked schemes)
            while True:
                block = resp.read(_CHUNK)
                if not block:
                    break
                n += len(block)
                if n > int(f.size):
                    return False, _WRONG, f"larger than the stated {f.size} bytes"
                h.update(block)
                out.write(block)
        if n != int(f.size):
            return False, _WRONG, f"{n} bytes, not {f.size}"
        if h.hexdigest() != f.sha256:
            return False, _WRONG, "sha256 differs"
        os.replace(tmp, dest)
        return True, "ok", "ok"
    except OSError as exc:                       # urllib's URLError and HTTPError are OSErrors
        return False, _ABSENT, f"unreachable ({exc.__class__.__name__})"
    finally:
        if tmp.exists():
            tmp.unlink()


def fetch(name: str, *, mirrors: Optional[Iterable[str]] = None, cache: Optional[os.PathLike] = None,
          offline: Optional[bool] = None, force: bool = False, timeout: float = 60.0) -> Path:
    """The directory of deposit ``name`` with every file verified (module docstring for the order of the sources).
    ``force`` fetches again even if the cache verifies."""
    dep = _get(name)
    mlist = [str(m) for m in (mirrors or [])] + _env_mirrors()
    _check_mirrors(mlist)
    for u in dep.urls.values():
        if urllib.parse.urlparse(u).scheme not in ("http", "https", "file"):
            raise ValueError(f"{name}: unsupported URL scheme in {u!r}")
    off = (os.environ.get("ULTRAFASTQ_OFFLINE", "") not in ("", "0")) if offline is None else bool(offline)
    root = cache_root(cache) / dep.name
    missing, bad = [], []
    for f in dep.files:
        dest = root / f.name
        if not force and _matches(dest, f):
            continue
        if off:
            missing.append(f"{f.name}: not in the cache (offline)")
            continue
        reasons, wrong = [], False
        for url in _candidates(dep, f, mlist):
            ok, kind, why = _download(url, f, dest, timeout)
            if ok:
                break
            wrong = wrong or kind == _WRONG
            reasons.append(f"{url}: {why}")
        else:
            (bad if wrong else missing).append(f"{f.name}: " + ("; ".join(reasons) if reasons else "no source"))
    if bad:
        raise DepositIntegrityError(f"deposit {name!r}: a source delivered a wrong file, which was discarded: " + " | ".join(bad))
    if missing:
        hint = ("" if dep.status == "published" else
                f" The deposit is staged, not yet published: its files are deposited (with a DOI) at publication; until then "
                f"give a mirror (mirrors=..., or ULTRAFASTQ_DATA_MIRRORS) that holds {', '.join(x.name for x in dep.files)}.")
        raise DepositNotAvailable(f"deposit {name!r} is not available: " + " | ".join(missing) + "." + hint)
    return root


def verify(name: str, *, cache: Optional[os.PathLike] = None) -> dict:
    """The cache's copy of a deposit, file by file: ``ok``, ``missing`` or ``differs``."""
    dep = _get(name)
    root = cache_root(cache) / dep.name
    files = {}
    for f in dep.files:
        p = root / f.name
        files[f.name] = "missing" if not p.is_file() else ("ok" if _matches(p, f) else "differs")
    return {"deposit": name, "directory": str(root), "files": files, "ok": all(v == "ok" for v in files.values())}


def stage(name: str, source: os.PathLike, out: os.PathLike) -> Path:
    """Copy a deposit's files from a local copy (``source``: a directory holding them, possibly in subdirectories) into
    ``out/<name>/``, each verified, with ``deposit.json`` (the manifest entry) and ``.zenodo.json`` (the record's
    metadata, with the authors of the library, ``citation.ARTICLE``) beside them; the directory to upload."""
    from ..citation import ARTICLE
    dep = _get(name)
    src = Path(source)
    dest = Path(out) / dep.name
    dest.mkdir(parents=True, exist_ok=True)
    for f in dep.files:
        found = [p for p in ([src / f.name] + sorted(src.rglob(f.name))) if p.is_file()]
        good = next((p for p in found if _matches(p, f)), None)
        if good is None:
            raise (DepositIntegrityError if found else DepositNotAvailable)(
                f"{name}: {f.name} " + ("differs from the manifest" if found else f"is not under {src}"))
        shutil.copyfile(good, dest / f.name)
    (dest / "deposit.json").write_text(json.dumps({dep.name: dep.to_dict()}, indent=1) + "\n", encoding="utf-8")
    zen = {"title": dep.title, "upload_type": "dataset", "description": dep.description, "license": dep.licence,
           "creators": [{"name": f"{family}, {given}"} for family, given in ARTICLE["authors"]],
           "related_identifiers": [{"relation": "isSupplementTo", "identifier": "https://github.com/paymanprime/ultrafastQ"}],
           "notes": dep.notes}
    (dest / ".zenodo.json").write_text(json.dumps(zen, indent=1) + "\n", encoding="utf-8")
    return dest


def main(argv: Optional[Sequence[str]] = None) -> int:
    """``python -m ultrafastq.data``: list, fetch, verify or stage deposits."""
    ap = argparse.ArgumentParser(prog="python -m ultrafastq.data", description=main.__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    a = sub.add_parser("fetch")
    a.add_argument("name")
    a.add_argument("--mirror", action="append", default=[])
    a.add_argument("--cache", default=None)
    a.add_argument("--offline", action="store_true")
    a.add_argument("--force", action="store_true")
    a = sub.add_parser("verify")
    a.add_argument("name")
    a.add_argument("--cache", default=None)
    a = sub.add_parser("stage")
    a.add_argument("name")
    a.add_argument("--source", required=True)
    a.add_argument("--out", required=True)
    args = ap.parse_args(argv)
    if args.cmd == "list":
        for n, d in sorted(deposits().items()):
            print(f"{n}: {d.title} ({d.status}{', doi ' + d.doi if d.doi else ''}; {len(d.files)} file(s), {d.size / 1e6:.1f} MB)")
        return 0
    try:
        if args.cmd == "fetch":
            print(fetch(args.name, mirrors=args.mirror, cache=args.cache, offline=args.offline or None, force=args.force))
        elif args.cmd == "verify":
            rep = verify(args.name, cache=args.cache)
            print(json.dumps(rep, indent=1))
            return 0 if rep["ok"] else 1
        else:
            print(stage(args.name, args.source, args.out))
    except DepositError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":                                           # pragma: no cover
    sys.exit(main())
