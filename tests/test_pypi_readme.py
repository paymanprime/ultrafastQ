# SPDX-License-Identifier: MIT
"""The package's description on a package index: README.pypi.md is the README with every relative link made an address
in the repository at the version's tag; it is current, pyproject.toml names it, and the distribution check refuses a
description with a relative link."""
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import gen_pypi_readme as G  # noqa: E402

try:
    import tomllib
except ModuleNotFoundError:                                  # Python 3.10
    import tomli as tomllib


def test_relative_targets_become_addresses_at_the_tag(tmp_path):
    (tmp_path / "docs" / "img").mkdir(parents=True)
    (tmp_path / "docs" / "a.md").write_text("x", encoding="utf-8")
    (tmp_path / "docs" / "img" / "f.png").write_bytes(b"x")
    text = ("[![a figure (with [brackets] and (parentheses))](docs/img/f.png)](docs/img/f.png)\n"
            "See [the page](docs/a.md#part), [the folder](docs/), [a site](https://example.org/x), [here](#installation),\n"
            "[a file](ftp://example.org/f) and `[code](docs/a.md)`.\n"
            "```bash\necho '[not a link](docs/a.md)'\n```\n"
            "After the block: [again](docs/a.md).\n")
    repo = "https://example.org/o/r"
    out = G.absolute(text, repo, "v1.2.3", tmp_path)
    assert out == (f"[![a figure (with [brackets] and (parentheses))]({repo}/raw/v1.2.3/docs/img/f.png)]({repo}/blob/v1.2.3/docs/img/f.png)\n"
                   f"See [the page]({repo}/blob/v1.2.3/docs/a.md#part), [the folder]({repo}/tree/v1.2.3/docs), "
                   "[a site](https://example.org/x), [here](#installation),\n"
                   "[a file](ftp://example.org/f) and `[code](docs/a.md)`.\n"
                   "```bash\necho '[not a link](docs/a.md)'\n```\n"
                   f"After the block: [again]({repo}/blob/v1.2.3/docs/a.md).\n")
    assert G.relative_targets(text) == ["docs/img/f.png", "docs/img/f.png", "docs/a.md#part", "docs/", "docs/a.md"]
    assert G.relative_targets(out) == []
    assert G.absolute(out, repo, "v1.2.3", tmp_path) == out                       # nothing left to change
    with pytest.raises(SystemExit):
        G.absolute("[gone](docs/none.md)", repo, "v1.2.3", tmp_path)              # a link to a file that is not there


def test_the_description_is_the_readme_with_addresses_at_this_version():
    repository, version = G.project()
    text = (ROOT / G.OUTPUT).read_text(encoding="utf-8")
    assert text == G.description(), "README.pypi.md is not current: python tools/gen_pypi_readme.py"
    assert G.relative_targets(text) == []
    readme = (ROOT / G.SOURCE).read_text(encoding="utf-8")
    relative = G.relative_targets(readme)
    addresses = re.findall(re.escape(repository) + r"/(blob|tree|raw)/v" + re.escape(version) + r"/([^)\s#]+)", text)
    assert relative and len(addresses) == len(relative)
    assert {kind for kind, _ in addresses} <= {"blob", "tree", "raw"} and any(kind == "raw" for kind, _ in addresses)
    for _, path in addresses:
        assert (ROOT / path.replace("%20", " ")).exists(), path               # a space in a path is written %20
    # nothing but the targets differs: with the addresses put back, the text is the README
    back = re.sub(re.escape(repository) + r"/(?:blob|tree|raw)/v" + re.escape(version) + "/", "", text)
    assert back == readme


def test_pyproject_names_it_and_it_installs_from_the_index():
    meta = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert meta["readme"] == G.OUTPUT
    text = (ROOT / G.OUTPUT).read_text(encoding="utf-8")
    assert "pip install ultrafastq " in text and 'pip install "ultrafastq[viz]"' in text
    assert f"git clone {meta['urls']['Homepage']}.git" in text
    assert "private" not in text.lower()


def test_the_distribution_check_reads_the_description_for_relative_links():
    from ultrafastq import release as R
    assert R._relative_links("a [x](docs/a.md), [y](https://example.org), [z](#h)\n```\n[c](d.md)\n```\n![i](img/p.png)") == \
        ["docs/a.md", "img/p.png"]
    assert R._relative_links((ROOT / G.OUTPUT).read_text(encoding="utf-8")) == []
    assert len(R._relative_links((ROOT / G.SOURCE).read_text(encoding="utf-8"))) == len(G.relative_targets(
        (ROOT / G.SOURCE).read_text(encoding="utf-8")))
