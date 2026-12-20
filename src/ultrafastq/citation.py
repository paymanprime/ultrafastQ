# SPDX-License-Identifier: MIT
"""How to cite the library and the papers behind a session's results.

The library notes what a session uses: the validation records it runs (:func:`ultrafastq.benchmarks.run_validation_suite`
and :func:`ultrafastq.benchmarks.runner.run_suite`), the questions it asks (:func:`ultrafastq.questions.ask`, with the
records of their evidence), the measured datasets it loads (:func:`ultrafastq.expdata.uqdata.load_dataset`) and the
plugins it registers (:func:`ultrafastq.plugins.register_plugin`).  :func:`cite` then lists what to cite: the article on
the library with its authors, the release used (its version, and its DOI once the release is archived), and the source paper of every
record and dataset used, with its DOI and whether it is peer-reviewed or a preprint; a record that validates the library
itself (a closed form, an independent code, the library's own runs) has no source paper.  ``ultrafastq cite`` prints the
same for given records, and ``docs/citing.md`` is the page.

>>> from ultrafastq import citation
>>> citation.reset()
>>> citation.note("record", "heimerl2024")
>>> citation.used()["record"]
['heimerl2024']
>>> print(citation.cite().splitlines()[0])
Please cite:
"""
from __future__ import annotations

import threading
from typing import Any, Dict, Iterable, List, Optional

__all__ = ["ARTICLE", "SOFTWARE_TITLE", "REPOSITORY", "note", "used", "reset", "references", "cite"]

#: The authors of the article and of the software, in the order and spelling of the manuscript (``paper/main.tex``),
#: as (family names, given names).
_AUTHORS = (("Kazemikhah", "Payman"), ("Zhang", "Ruolun"), ("Kim", "Byunghoon"), ("Luo", "Xiangyu"),
            ("Ducorsky", "Zachary"), ("Zhu", "Yu-Peng"), ("Hossain", "Md. Shafayat"), ("Hasan", "M. Zahid"))
#: The article on the library (the manuscript built from ``paper/main.tex``): its title, its ``authors`` as (family
#: names, given names) and as a BibTeX ``author`` field, and where it stands.
ARTICLE: Dict[str, Any] = {"key": "ultrafastq_article",
           "title": "ultrafastQ: an open-source library for strong-field and attosecond quantum optics",
           "authors": _AUTHORS, "author": " and ".join(f"{family}, {given}" for family, given in _AUTHORS),
           "note": "manuscript, Physical Review A"}
#: The title of the software, as ``CITATION.cff`` and ``.zenodo.json`` give it (checked by ``ultrafastq release check``);
#: its authors are those of the article.
SOFTWARE_TITLE = "ultrafastQ: an open-source Python library for strong-field and attosecond quantum optics"
#: The repository (the URL that the package metadata, ``CITATION.cff`` and the README repeat).
REPOSITORY = "https://github.com/paymanprime/ultrafastQ"
#: The kinds of use a session notes.
KINDS = ("record", "question", "dataset", "plugin")

_LOCK = threading.Lock()
_USED: Dict[str, Dict[str, None]] = {k: {} for k in KINDS}


def note(kind: str, name: str, *, records: Iterable[str] = ()) -> None:
    """Note that the session used ``name``.

    Parameters
    ----------
    kind : str
        One of :data:`KINDS`: ``"record"``, ``"question"``, ``"dataset"`` or ``"plugin"``.
    name : str
        The record's, question's or dataset's key, or the plugin's ``kind/name``.
    records : iterable of str, optional
        The validation records behind it (the evidence of a question), noted too.
    """
    if kind not in KINDS:
        raise ValueError(f"kind must be one of {KINDS}, not {kind!r}")
    with _LOCK:
        _USED[kind][str(name)] = None
        for r in records:
            _USED["record"][str(r)] = None


def used() -> Dict[str, List[str]]:
    """What the session used so far.

    Returns
    -------
    dict
        ``{kind: [names]}`` for every kind of :data:`KINDS`, in the order of first use.
    """
    with _LOCK:
        return {k: list(v) for k, v in _USED.items()}


def reset() -> None:
    """Forget what the session used (every kind)."""
    with _LOCK:
        for v in _USED.values():
            v.clear()


def references(records: Optional[Iterable[str]] = None, datasets: Optional[Iterable[str]] = None) -> List[Dict[str, Any]]:
    """The source papers of records and datasets, one per paper.

    Parameters
    ----------
    records : iterable of str, optional
        The validation records (default: those the session used).  Records that validate the library itself, and
        unknown names, have no source paper.
    datasets : iterable of str, optional
        The measured datasets of ``expdata.uqdata`` (default: those the session loaded).

    Returns
    -------
    list of dict
        One per paper, sorted by key: ``key``, ``citation``, ``doi``, ``provenance`` (peer-reviewed or preprint) and
        ``used_by`` (the records and datasets that rest on it).
    """
    from .benchmarks.datasets import _REGISTRY
    u = used()
    records = list(u["record"] if records is None else records)
    datasets = list(u["dataset"] if datasets is None else datasets)
    out: Dict[str, Dict[str, Any]] = {}

    def add(key: str, citation: str, doi: str, provenance: str, by: str) -> None:
        k = (doi or citation).lower()
        if k not in out:
            out[k] = {"key": key, "citation": citation, "doi": doi or "", "provenance": provenance, "used_by": []}
        if by not in out[k]["used_by"]:
            out[k]["used_by"].append(by)

    for r in records:
        ds = _REGISTRY.get(r)
        if ds is None or ds.library_record or not (ds.doi or ds.reference):
            continue
        add(ds.key, f"{ds.paper} ({ds.year}), {ds.reference}", ds.doi, ds.provenance or "peer-reviewed", r)
    if datasets:
        from .expdata.uqdata import load_dataset
        for d in datasets:
            try:
                ref = load_dataset(d).experiment.get("reference", {})
            except (OSError, KeyError, ValueError, ImportError):     # unknown, or its reader (h5py) is not installed
                continue
            if ref.get("citation") or ref.get("doi"):
                prov = "preprint" if str(ref.get("doi", "")).lower().startswith("10.48550/arxiv") else "peer-reviewed"
                add(ref.get("key", d), ref.get("citation", d), ref.get("doi", ""), prov, f"dataset {d}")
    return sorted(out.values(), key=lambda x: x["key"])


def _names() -> str:
    """The authors as a sentence reads them: given names first, a comma between them and "and" before the last."""
    full = [f"{given} {family}" for family, given in _AUTHORS]
    return ", ".join(full[:-1]) + " and " + full[-1]


def _bibtex_title(title: str) -> str:
    """A title for a BibTeX field: the library's name braced, so that no style changes its capitals."""
    return title.replace("ultrafastQ", "{ultrafastQ}")


def _bibtex(refs: List[Dict[str, Any]], version: str) -> str:
    entries = [f"@article{{{ARTICLE['key']},\n  title  = {{{_bibtex_title(ARTICLE['title'])}}},\n"
               f"  author = {{{ARTICLE['author']}}},\n  note   = {{{ARTICLE['note']}}}\n}}",
               f"@software{{ultrafastq,\n  title   = {{{_bibtex_title(SOFTWARE_TITLE)}}},\n"
               f"  author  = {{{ARTICLE['author']}}},\n  version = {{{version}}},\n  url     = {{{REPOSITORY}}}\n}}"]
    for r in refs:
        doi = f",\n  doi    = {{{r['doi']}}}" if r["doi"] else ""
        note = r["citation"].replace("&", "\\&")
        entries.append(f"@misc{{{r['key']},\n  note   = {{{note}}}{doi}\n}}")
    return "\n\n".join(entries) + "\n"


def cite(fmt: str = "text", *, records: Optional[Iterable[str]] = None, datasets: Optional[Iterable[str]] = None) -> str:
    """What to cite for the work of this session.

    The article on the library with its authors, the release (its version; the DOI of the archived release once the
    repository is public), and the source papers of the records and datasets used.

    Parameters
    ----------
    fmt : str, optional
        ``"text"`` (the default), ``"markdown"`` or ``"bibtex"``.
    records : iterable of str, optional
        Cite these validation records instead of those the session used.
    datasets : iterable of str, optional
        Cite these measured datasets instead of those the session loaded.

    Returns
    -------
    str
        The references, as text, a Markdown list or BibTeX entries.

    Examples
    --------
    >>> from ultrafastq import cite
    >>> print(cite("bibtex", records=[], datasets=[]).splitlines()[6])
    @software{ultrafastq,
    """
    from . import __version__
    refs = references(records, datasets)
    if fmt == "bibtex":
        return _bibtex(refs, __version__)
    if fmt not in ("text", "markdown"):
        raise ValueError(f"fmt must be text, markdown or bibtex, not {fmt!r}")
    b = "- " if fmt == "markdown" else "  "
    lines = ["Please cite:", f"{b}the article: {_names()}, {ARTICLE['title']} ({ARTICLE['note']});",
             f"{b}the software: the same authors, {SOFTWARE_TITLE}, version {__version__}, {REPOSITORY} (the DOI of "
             "the archived release, once archived; CITATION.cff);"]
    if refs:
        lines.append("and the papers behind the records and data you used:")
        for r in refs:
            doi = f", doi:{r['doi']}" if r["doi"] else ""
            pre = " [preprint]" if r["provenance"] == "preprint" else ""
            lines.append(f"{b}{r['citation']}{doi}{pre} (for {', '.join(r['used_by'])})")
    else:
        lines.append("No record or dataset with a source paper was used in this session (ultrafastq.citation.used()).")
    return "\n".join(lines) + "\n"
