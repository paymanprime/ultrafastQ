# SPDX-License-Identifier: MIT
"""Data deposits fetched on demand with checksums."""
import functools
import hashlib
import http.server
import json
import threading

import pytest

from ultrafastq.data import (
    Deposit,
    DepositFile,
    DepositIntegrityError,
    DepositNotAvailable,
    deposits,
    fetch,
    register_deposit,
    stage,
    verify,
)
from ultrafastq.data.deposit import main


def _deposit(tmp_path, name="test-deposit", payload=b"ultrafastq " * 1000):
    src = tmp_path / "mirror" / name
    src.mkdir(parents=True)
    (src / "store.bin").write_bytes(payload)
    (src / "notes.txt").write_bytes(b"second file\n")
    files = tuple(DepositFile(p.name, p.stat().st_size, hashlib.sha256(p.read_bytes()).hexdigest()) for p in sorted(src.iterdir()))
    return register_deposit(Deposit(name=name, title="a test deposit", files=files, licence="CC0-1.0")), src


def test_manifest_lists_the_cluster_stores_with_digests():
    deps = deposits()
    for name in ("long-runs-2026-10-09-native-tdse3d", "long-runs-2026-10-10-bunching-photoelectrons"):
        d = deps[name]
        assert d.status == "staged" and d.doi is None and d.derived_by.startswith("docs/") and d.size > 1e7
        for f in d.files:
            assert len(f.sha256) == 64 and f.size > 0


def test_fetch_from_a_directory_and_a_file_url_mirror_then_from_the_cache(tmp_path, monkeypatch):
    dep, src = _deposit(tmp_path)
    cache = tmp_path / "cache"
    d = fetch(dep.name, mirrors=[str(tmp_path / "mirror")], cache=cache)
    assert (d / "store.bin").read_bytes() == (src / "store.bin").read_bytes() and verify(dep.name, cache=cache)["ok"]
    # the cache is used without any source
    import ultrafastq.data.deposit as F

    def no_network(*a, **k):
        raise AssertionError("the cache should be used")
    monkeypatch.setattr(F, "_download", no_network)
    assert fetch(dep.name, cache=cache) == d
    monkeypatch.undo()
    # a file:// base URL with the files directly under it
    d2 = fetch(dep.name, mirrors=[(src).as_uri()], cache=tmp_path / "cache2")
    assert verify(dep.name, cache=tmp_path / "cache2")["ok"] and d2.name == dep.name


def test_a_corrupt_mirror_is_refused_and_leaves_no_file(tmp_path):
    dep, src = _deposit(tmp_path, name="corrupt-deposit")
    (src / "store.bin").write_bytes(b"tampered" + (src / "store.bin").read_bytes()[8:])
    cache = tmp_path / "cache"
    with pytest.raises(DepositIntegrityError):
        fetch(dep.name, mirrors=[str(tmp_path / "mirror")], cache=cache)
    assert not (cache / dep.name / "store.bin").exists()
    assert not list((cache / dep.name).glob("*.part"))
    rep = verify(dep.name, cache=cache)
    assert rep["files"]["store.bin"] == "missing" and not rep["ok"]


def test_a_longer_file_is_cut_off_and_a_good_second_mirror_wins(tmp_path):
    dep, src = _deposit(tmp_path, name="two-mirrors")
    bad = tmp_path / "bad"
    (bad / dep.name).mkdir(parents=True)
    for f in src.iterdir():
        (bad / dep.name / f.name).write_bytes(f.read_bytes() + b"extra")
    d = fetch(dep.name, mirrors=[str(bad), str(tmp_path / "mirror")], cache=tmp_path / "cache")
    assert verify(dep.name, cache=tmp_path / "cache")["ok"] and (d / "notes.txt").read_bytes() == b"second file\n"


def test_offline_staged_and_unknown(tmp_path, monkeypatch):
    dep, _ = _deposit(tmp_path, name="offline-deposit")
    with pytest.raises(DepositNotAvailable, match="offline"):
        fetch(dep.name, mirrors=[str(tmp_path / "mirror")], cache=tmp_path / "c", offline=True)
    monkeypatch.setenv("ULTRAFASTQ_OFFLINE", "1")
    with pytest.raises(DepositNotAvailable):
        fetch(dep.name, mirrors=[str(tmp_path / "mirror")], cache=tmp_path / "c")
    monkeypatch.delenv("ULTRAFASTQ_OFFLINE")
    monkeypatch.delenv("ULTRAFASTQ_DATA_MIRRORS", raising=False)
    with pytest.raises(DepositNotAvailable, match="staged, not yet published"):
        fetch("long-runs-2026-10-10-bunching-photoelectrons", cache=tmp_path / "empty")
    with pytest.raises(KeyError):
        fetch("no-such-deposit", cache=tmp_path / "c")
    with pytest.raises(ValueError):
        fetch(dep.name, mirrors=["ftp://example.org/x"], cache=tmp_path / "c")


def test_environment_mirror_and_cache(tmp_path, monkeypatch):
    dep, _ = _deposit(tmp_path, name="env-deposit")
    monkeypatch.setenv("ULTRAFASTQ_DATA_MIRRORS", str(tmp_path / "mirror"))
    monkeypatch.setenv("ULTRAFASTQ_DATA_DIR", str(tmp_path / "envcache"))
    d = fetch(dep.name)
    assert d == tmp_path / "envcache" / dep.name and verify(dep.name)["ok"]


def test_the_mirror_variable_holds_urls_and_directories(tmp_path, monkeypatch):
    """A URL in the variable is one mirror on every platform; entries are separated by ';' or white space, and
    directories may be joined by the path separator."""
    import os
    import urllib.request
    dep, src = _deposit(tmp_path, name="env-url-deposit")
    tried = []

    def no_network(url, timeout=None):
        tried.append(url)
        raise OSError("no network in this test")

    monkeypatch.setattr(urllib.request, "urlopen", no_network)
    monkeypatch.setenv("ULTRAFASTQ_DATA_MIRRORS", "https://mirror.example.org/ultrafastq")
    with pytest.raises(DepositNotAvailable) as exc:
        fetch(dep.name, cache=tmp_path / "c0")
    assert tried[:2] == [f"https://mirror.example.org/ultrafastq/{dep.name}/notes.txt",
                         "https://mirror.example.org/ultrafastq/notes.txt"]
    assert "file://" not in str(exc.value)                                   # the URL was not read as two directories
    monkeypatch.undo()
    # a file:// URL after an http:// one that does not answer, separated by ';' and by white space
    for sep in (";", " ", "\n"):
        monkeypatch.setattr(urllib.request, "urlopen",
                            functools.partial(_local_only, urllib.request.urlopen, tried))
        monkeypatch.setenv("ULTRAFASTQ_DATA_MIRRORS", f"http://mirror.invalid/base{sep}{(tmp_path / 'mirror').as_uri()}")
        cache = tmp_path / f"c{ord(sep)}"
        assert fetch(dep.name, cache=cache) == cache / dep.name and verify(dep.name, cache=cache)["ok"]
        monkeypatch.undo()
    # two directories joined by the path separator: the second holds the files
    monkeypatch.setenv("ULTRAFASTQ_DATA_MIRRORS", os.pathsep.join([str(tmp_path / "empty"), str(tmp_path / "mirror")]))
    assert verify(dep.name, cache=fetch(dep.name, cache=tmp_path / "c2").parent)["ok"]
    monkeypatch.setenv("ULTRAFASTQ_DATA_MIRRORS", "ftp://mirror.example.org/base")
    with pytest.raises(ValueError, match="unsupported mirror scheme 'ftp'"):
        fetch(dep.name, cache=tmp_path / "c3")


def _local_only(real, tried, url, timeout=None):
    """urlopen for the tests: file URLs as they are, anything else unreachable."""
    tried.append(url)
    if not str(url).startswith("file://"):
        raise OSError("no network in this test")
    return real(url, timeout=timeout)


def test_a_missing_file_is_not_a_wrong_file_whatever_the_mirror_is_called(tmp_path):
    """A mirror directory whose path contains 'bytes' or 'differs' and holds nothing is a source without the file."""
    dep, _ = _deposit(tmp_path, name="named-deposit")
    for name in ("megabytes_store", "what_differs"):
        (tmp_path / name).mkdir()
        with pytest.raises(DepositNotAvailable):
            fetch(dep.name, mirrors=[str(tmp_path / name)], cache=tmp_path / f"cache_{name}")


def test_fetch_over_http(tmp_path):
    dep, _ = _deposit(tmp_path, name="http-deposit")

    class Quiet(http.server.SimpleHTTPRequestHandler):
        def log_message(self, *a):
            pass
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), functools.partial(Quiet, directory=str(tmp_path / "mirror")))
    th = threading.Thread(target=server.serve_forever, daemon=True)
    th.start()
    try:
        url = f"http://127.0.0.1:{server.server_address[1]}"
        d = fetch(dep.name, mirrors=[url], cache=tmp_path / "httpcache", timeout=10)
        assert verify(dep.name, cache=tmp_path / "httpcache")["ok"] and (d / "notes.txt").read_bytes() == b"second file\n"
    finally:
        server.shutdown()
        server.server_close()


def test_published_deposit_uses_its_own_urls(tmp_path):
    dep, src = _deposit(tmp_path, name="published-deposit")
    pub = register_deposit(Deposit(name="published-deposit", title=dep.title, files=dep.files, status="published", doi="10.5281/zenodo.0",
                                   urls={f.name: (src / f.name).as_uri() for f in dep.files}))
    d = fetch(pub.name, cache=tmp_path / "pubcache")
    assert verify(pub.name, cache=tmp_path / "pubcache")["ok"] and d.name == pub.name
    with pytest.raises(ValueError):
        Deposit(name="x", title="t", files=dep.files, urls={"other.bin": "file:///x"})


def test_stage_writes_the_upload_directory(tmp_path):
    dep, src = _deposit(tmp_path, name="stage-deposit")
    out = stage(dep.name, tmp_path / "mirror", tmp_path / "upload")
    assert sorted(p.name for p in out.iterdir()) == [".zenodo.json", "deposit.json", "notes.txt", "store.bin"]
    meta = json.loads((out / ".zenodo.json").read_text())
    assert meta["upload_type"] == "dataset" and meta["license"] == "CC0-1.0"
    assert json.loads((out / "deposit.json").read_text())[dep.name]["files"][0]["sha256"] == dep.files[0].sha256
    (src / "store.bin").write_bytes(b"changed")
    with pytest.raises(DepositIntegrityError):
        stage(dep.name, tmp_path / "mirror", tmp_path / "upload2")


def test_names_are_checked():
    with pytest.raises(ValueError):
        DepositFile("../escape", 1, "0" * 64)
    with pytest.raises(ValueError):
        DepositFile("ok.bin", 1, "XYZ")
    with pytest.raises(ValueError):
        Deposit(name="Bad Name", title="t", files=())


def test_command_line(tmp_path, capsys):
    dep, _ = _deposit(tmp_path, name="cli-deposit")
    assert main(["list"]) == 0 and "long-runs-2026-10-09-native-tdse3d" in capsys.readouterr().out
    assert main(["fetch", dep.name, "--mirror", str(tmp_path / "mirror"), "--cache", str(tmp_path / "clicache")]) == 0
    assert main(["verify", dep.name, "--cache", str(tmp_path / "clicache")]) == 0
    assert main(["verify", dep.name, "--cache", str(tmp_path / "nothing")]) == 1
    assert main(["fetch", "long-runs-2026-10-09-native-tdse3d", "--cache", str(tmp_path / "nothing"), "--offline"]) == 2
