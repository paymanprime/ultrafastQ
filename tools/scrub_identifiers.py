#!/usr/bin/env python3
# SPDX-License-Identifier: MIT
"""Take the identifiers of a computing account out of text files: its directories, the scheduler's account, host names.

The files a cluster returns carry the directories of the account that ran them, the account the scheduler charged
and the names of the nodes.  None of these is a result, and a public repository or data deposit does not print them.
This tool replaces them, in every file the same way:

=============================================  ==========================================================
the account's scratch and home directories     ``/scratch/user``, ``/home/user``
the scheduler's account (``--account=``, ...)  ``ACCOUNT``
a login host (``<prefix>7.example.edu``)       ``the login node``
a compute node (``<prefix>-a12b3``)            ``node-1``, ``node-2``, ... in the order in which the file names them
a pattern of nodes (``<prefix>-a12b*``)        ``node-*``
a name given as ``--name OLD=NEW``             ``NEW``
=============================================  ==========================================================

The directory and scheduler forms are recognised by their shape.  Host names need the prefix the cluster gives its
hosts (``--host-prefix``), and a name that stands in prose (an account named in a report) is given with ``--name``.
A node keeps one number within a file, so that a file still says which of its runs shared a node; the numbers of two
files are unrelated.  E-mail addresses are listed and never changed: each one is a decision.

Usage::

    python tools/scrub_identifiers.py PATH... [--host-prefix PREFIX]... [--name OLD=NEW]... [--apply] [--report FILE]

Without ``--apply`` nothing is written and the exit status is 1 when a file would change or holds an address that
``--keep-address`` does not allow, so the same command is the check before a release or a deposit.  Only text files
(UTF-8 without a NUL byte) are read; archives are unpacked before and packed again after.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, Iterable, List, Sequence, Tuple

__all__ = ["scrub_text", "addresses", "text_files", "scrub_paths", "main"]

SKIPPED_DIRECTORIES = frozenset({".git", "build", "dist", "__pycache__", ".pytest_cache", ".ruff_cache", ".mypy_cache", ".hypothesis",
                                 "_generated", "_build", ".suite_cache", ".ipynb_checkpoints", "node_modules"})
_NAME = r"[A-Za-z0-9_.-]+"
_NOT_USER = r"(?!user(?![A-Za-z0-9_.-]))"
#: the directories of an account, by the layouts the returned files use
ACCOUNT_DIRECTORIES: Tuple[Tuple[re.Pattern, str], ...] = (
    (re.compile(rf"/scratch/gpfs/{_NAME}/{_NAME}"), "/scratch/user"),
    (re.compile(rf"(?<![A-Za-z0-9_.-])/home/{_NOT_USER}{_NAME}(?=/)"), "/home/user"),
    (re.compile(rf"(?<![A-Za-z0-9_./-])home/{_NOT_USER}{_NAME}(?=/)"), "home/user"),
    (re.compile(rf"(?<![A-Za-z0-9_.-])/Users/{_NOT_USER}{_NAME}(?=/)"), "/Users/user"),
)
_NOT_ACCOUNT = r"(?!ACCOUNT(?![A-Za-z0-9_]))"
#: the scheduler's account in a command line or a configuration
SCHEDULER_ACCOUNT: Tuple[Tuple[re.Pattern, str], ...] = (
    (re.compile(rf"(--account[= ]|(?<![A-Za-z0-9])account=|_account=){_NOT_ACCOUNT}[A-Za-z0-9_]+"), r"\1ACCOUNT"),
    (re.compile(rf"(\b(?:srun|sbatch|salloc)\b[^\n]*?\s-A\s+){_NOT_ACCOUNT}[A-Za-z0-9_]+"), r"\1ACCOUNT"),
)
#: a text without any of these (or a host prefix, or a given name) holds nothing the rules replace
_TRIGGERS = ("/scratch/gpfs/", "home/", "/Users/", "account=", "--account", "-A")
_ADDRESS = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}")
_SHORT = r"[a-z]+\d+[a-z0-9]*"                       # what follows the prefix in a node's name


def _expand(stem: str, spec: str) -> List[str]:
    """The nodes of a scheduler's list, ``stem[3,7-9]``."""
    out: List[str] = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-", 1)
            out += [f"{stem}{i}" for i in range(int(a), int(b) + 1)]
        elif part:
            out.append(stem + part)
    return out


def _hosts(text: str, prefix: str, counts: Dict[str, int]) -> str:
    """Replace the hosts whose names begin with ``prefix``: login hosts, node lists, node patterns and nodes."""
    p = re.escape(prefix)
    edge = r"(?<![A-Za-z0-9_-])"
    login = re.compile(rf"{edge}{p}\d+(?:\.[A-Za-z0-9-]+)*(?![A-Za-z0-9_-])")
    pattern = re.compile(rf"{edge}{p}-[a-z0-9]+\\?\*")
    listed = re.compile(rf"{edge}{p}-([a-z0-9]+)\[([0-9,\-]+)\]")
    node = re.compile(rf"{edge}{p}-({_SHORT})((?:(?:, ?|/)[a-z]\d+[a-z]\d+[a-z0-9]*)*)")
    # one number per node, in the order in which the file names them
    numbers: Dict[str, str] = {}

    def number(name: str) -> str:
        return numbers.setdefault(name, f"node-{len(numbers) + 1}")

    anything = re.compile(rf"{listed.pattern}|{node.pattern}")
    for m in anything.finditer(text):
        if pattern.match(text, m.start()):
            continue
        if m.group(1) is not None:
            for name in _expand(m.group(1), m.group(2)):
                number(name)
        else:
            number(m.group(3))
            for name in re.findall(r"[a-z]\d+[a-z]\d+[a-z0-9]*", m.group(4)):
                number(name)

    def count(key: str, n: int) -> None:
        if n:
            counts[key] = counts.get(key, 0) + n

    text, n = login.subn("the login node", text)
    count("login host", n)
    text = re.sub(r"\blogin (the login node)", r"\1", text)
    text, n = pattern.subn("node-*", text)
    count("node pattern", n)
    text = re.sub(r"node-\*(?:(?:, ?|–|-)node-\*)+", "node-*", text)          # a list of patterns says no more than one
    text, n = listed.subn(lambda m: ",".join(number(x) for x in _expand(m.group(1), m.group(2))), text)
    count("node list", n)

    def one(m: "re.Match") -> str:
        rest = re.sub(r"[a-z]\d+[a-z]\d+[a-z0-9]*", lambda s: number(s.group(0)), m.group(2))
        counts["node name"] = counts.get("node name", 0) + 1 + len(re.findall(r"node-\d+", rest))
        return number(m.group(1)) + rest

    return node.sub(one, text)


def scrub_text(text: str, host_prefixes: Sequence[str] = (), names: Sequence[Tuple[str, str]] = ()) -> Tuple[str, Dict[str, int]]:
    """``text`` without the identifiers, and how many of each kind were replaced.

    ``host_prefixes`` are the prefixes of the cluster's host names; ``names`` are pairs (name, replacement) for names
    that only a person can tell from prose.  A name directly before ``@`` belongs to an address and stays.  The
    function changes nothing in its own output."""
    counts: Dict[str, int] = {}

    def sub(key: str, pattern: "re.Pattern", repl, s: str) -> str:
        s, n = pattern.subn(repl, s)
        if n:
            counts[key] = counts.get(key, 0) + n
        return s

    for pattern, repl in ACCOUNT_DIRECTORIES:
        text = sub("account directory", pattern, repl, text)
    for old, new in names:
        text = sub("given name", re.compile(rf"(?<![A-Za-z0-9_]){re.escape(old)}(?![A-Za-z0-9_@])"), new, text)
    for pattern, repl in SCHEDULER_ACCOUNT:
        text = sub("scheduler account", pattern, repl, text)
    # "ACCOUNT -> <the account>" of a report on a filled-in profile
    text = re.sub(r"(ACCOUNT`?) -> `?ACCOUNT`?", r"\1 filled in", text)
    for prefix in host_prefixes:
        text = _hosts(text, prefix, counts)
    return text, counts


def addresses(text: str) -> List[str]:
    """The e-mail addresses of ``text``."""
    return sorted(set(_ADDRESS.findall(text)))


def text_files(paths: Iterable[Path]) -> Iterable[Tuple[Path, str]]:
    """The text files under ``paths`` (UTF-8, no NUL byte), outside build and cache directories, with their text."""
    for root in paths:
        root = Path(root)
        candidates = [root] if root.is_file() else sorted(p for p in root.rglob("*") if p.is_file())
        for p in candidates:
            if any(part in SKIPPED_DIRECTORIES or part.endswith(".egg-info") for part in p.parts):
                continue
            raw = p.read_bytes()
            if b"\x00" in raw:
                continue
            try:
                yield p, raw.decode("utf-8")
            except UnicodeDecodeError:
                continue


def scrub_paths(paths: Sequence[Path], host_prefixes: Sequence[str] = (), names: Sequence[Tuple[str, str]] = (), apply: bool = False,
                keep_addresses: Sequence[str] = ()) -> dict:
    """Scrub the text files under ``paths``; write them when ``apply``.  Returns what changed and the addresses found."""
    report: dict = {"applied": bool(apply), "files": {}, "addresses": {}}
    keep = set(keep_addresses)
    words = _TRIGGERS + tuple(host_prefixes) + tuple(old for old, _ in names)
    for path, text in text_files(paths):
        if not any(w in text for w in words):       # nothing a rule could match: most files
            new, counts = text, {}
        else:
            new, counts = scrub_text(text, host_prefixes, names)
        if new != text:
            report["files"][str(path)] = counts
            if apply:
                path.write_bytes(new.encode("utf-8"))
        found = [a for a in addresses(new) if a not in keep] if "@" in new else []
        if found:
            report["addresses"][str(path)] = found
    return report


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0], formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+", type=Path, help="files or directories")
    ap.add_argument("--host-prefix", action="append", default=[], metavar="PREFIX", help="the prefix of the cluster's host names")
    ap.add_argument("--name", action="append", default=[], metavar="OLD=NEW", help="a name to replace wherever it stands as a word")
    ap.add_argument("--keep-address", action="append", default=[], metavar="ADDRESS", help="an e-mail address that may stay")
    ap.add_argument("--apply", action="store_true", help="write the files (default: report only)")
    ap.add_argument("--report", type=Path, help="write the report as JSON")
    a = ap.parse_args(argv)
    names = []
    for item in a.name:
        old, sep, new = item.partition("=")
        if not sep or not old:
            ap.error(f"--name takes OLD=NEW, not {item!r}")
        names.append((old, new))
    report = scrub_paths(a.paths, a.host_prefix, names, a.apply, a.keep_address)
    if a.report:
        a.report.write_text(json.dumps(report, indent=1) + "\n", encoding="utf-8")
    total: Dict[str, int] = {}
    for counts in report["files"].values():
        for k, v in counts.items():
            total[k] = total.get(k, 0) + v
    verb = "changed" if a.apply else "would change"
    print(f"{len(report['files'])} files {verb}: " + (", ".join(f"{v} {k}" for k, v in sorted(total.items())) or "nothing to replace"))
    for path, found in sorted(report["addresses"].items()):
        print(f"address in {path}: {', '.join(found)}")
    return 0 if a.apply and not report["addresses"] else int(bool(report["files"] or report["addresses"]))


if __name__ == "__main__":
    sys.exit(main())
