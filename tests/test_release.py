"""Release engineering. The version sites and the repeated metadata agree, the bump writes them all, the distributions
hold every data file, the library names every path it reads outside the package, the command line works, the workflows
pin their actions, and the governance files and templates are in place."""
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

import ultrafastq
from ultrafastq import release as R
from ultrafastq.cli import main

ROOT = Path(__file__).resolve().parents[1]
CI = ROOT / ".github" / "workflows" / "ci.yml"          # the CI workflows, where the checkout holds them


def test_the_version_sites_and_the_metadata_agree():
    rep = R.check_versions(ROOT)
    assert rep["version"] == ultrafastq.__version__ and rep["problems"] == [], rep["problems"]
    assert all(len(s["values"]) == s["expected_count"] for s in rep["sites"])
    assert rep["citation_date"] == rep["changelog_date"]
    assert R.check_versions(ROOT, tag=f"v{ultrafastq.__version__}")["problems"] == []
    assert R.check_versions(ROOT, tag="v0.0.1")["problems"]                 # a tag must name the version
    if not CI.is_file():
        pytest.skip("the CI workflows, which the metadata check reads, are not in this checkout")
    meta = R.check_metadata(ROOT)
    assert meta["problems"] == [], meta["problems"]
    assert meta["licence"] == "MIT" and meta["url"].startswith("https://github.com/") and "3.13" in meta["python"]


def _copy_version_files(dst: Path) -> Path:
    for rel in {s.path for s in R.VERSION_SITES} | {"CHANGELOG.md"}:
        (dst / rel).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / rel, dst / rel)
    (dst / "src/ultrafastq").mkdir(parents=True, exist_ok=True)
    return dst


def test_the_bump_writes_every_site_and_refuses_a_lower_version(tmp_path):
    root = _copy_version_files(tmp_path)
    cur = R.parse_version(ultrafastq.__version__)
    new = f"{cur[0]}.{cur[1]}.{cur[2] + 1}"
    dry = R.bump_version(new, root, date="2030-01-02", dry_run=True)
    assert dry["dry_run"] and dry["changed"] and R.check_versions(root)["version"] == ultrafastq.__version__   # nothing written
    with pytest.raises(ValueError):
        R.bump_version(new, root, date="2030-01-02", changelog_entry="## [9.9.9] — 2030-01-02\n")        # wrong heading
    rep = R.bump_version(new, root, date="2030-01-02", changelog_entry=f"## [{new}] — 2030-01-02\n\n- A test entry.\n")
    assert rep["check"]["problems"] == [] and rep["check"]["version"] == new
    assert {s.path for s in R.VERSION_SITES} <= set(rep["changed"]) and "CITATION.cff" in rep["changed"]
    assert all(v == new for s in R.read_versions(root) for v in s["values"])
    assert R.release_notes(new, root).startswith(f"## [{new}] — 2030-01-02") and "A test entry." in R.release_notes(new, root)
    with pytest.raises(ValueError):
        R.bump_version(ultrafastq.__version__, root)                        # not higher
    with pytest.raises(ValueError):
        R.parse_version("2.14")
    assert R.parse_version("2.14.0rc1") < R.parse_version("2.14.0") < R.parse_version("2.14.1")


def test_the_release_notes_are_the_changelog_entry():
    notes = R.release_notes(root=ROOT)
    assert notes.startswith(f"## [{ultrafastq.__version__}] — ") and notes.count("\n## [") == 0


def test_the_wheel_holds_every_data_file_of_the_package():
    rep = R.package_data_report(ROOT)
    assert rep["files"] and rep["uncovered"] == [], rep["uncovered"]
    assert rep["py_typed"]
    assert any(f.endswith("h2plus/h2plus_r2_gated.npz") for f in rep["files"])     # package data
    assert not (ROOT / "benchmarks").exists()


def test_every_path_outside_the_package_is_registered():
    sites = R.repository_path_sites()
    assert sites
    assert [s for s in sites if s[3] is None] == [], "register these in release.REPOSITORY_PATHS"
    for (module, marker), (role, reason) in R.REPOSITORY_PATHS.items():
        assert role in ("document", "fallback", "checkout") and reason
        assert any(s[0] == module and marker in s[2] for s in sites), f"stale entry {module}: {marker}"
    pkg = Path(ultrafastq.__file__).resolve().parent
    assert (pkg / "benchmarks/data/long_runs/2026-10-03_qprop_noble_gases.json").is_file()            # the package's copy behind the fallback


def test_the_command_line(capsys):
    assert main(["version"]) == 0
    out = capsys.readouterr().out
    assert out.startswith(f"ultrafastq {ultrafastq.__version__}\n") and "NumPy" in out
    if not CI.is_file():
        pytest.skip("the CI workflows, which the metadata check reads, are not in this checkout")
    assert main(["release", "check", "--root", str(ROOT)]) == 0
    assert "consistent" in capsys.readouterr().out
    assert main(["release", "check", "--root", str(ROOT), "--tag", "v0.0.1"]) == 1
    capsys.readouterr()
    assert main(["release", "notes", "--root", str(ROOT)]) == 0
    assert capsys.readouterr().out.startswith(f"## [{ultrafastq.__version__}]")
    assert main([]) == 1                                                       # no command: the help
    r = subprocess.run([sys.executable, "-m", "ultrafastq", "version", "--json"], capture_output=True, text=True, cwd=ROOT)
    assert r.returncode == 0 and f'"ultrafastq": "{ultrafastq.__version__}"' in r.stdout
    env = R.environment()
    assert set(env["optional"]) == set(R.OPTIONAL_DISTRIBUTIONS) and env["numpy"] and env["python"]
    assert 'ultrafastq = "ultrafastq.cli:main"' in (ROOT / "pyproject.toml").read_text()


def test_the_distribution_check_reports_a_failed_build(monkeypatch, tmp_path):
    class Done:
        returncode, stdout, stderr = 1, "", "error: invalid pyproject.toml"
    monkeypatch.setattr(R, "_run", lambda cmd, **kw: Done())
    rep = R.dist_check(ROOT, tmp_path)
    assert rep["problems"] and "the build failed" in rep["problems"][0]


def test_the_workflows_pin_every_action_to_a_commit():
    wf = ROOT / ".github" / "workflows"
    if not CI.is_file():
        pytest.skip("the CI workflows are not in this checkout")
    uses = []
    for f in sorted(wf.glob("*.yml")):
        for line in f.read_text().splitlines():
            m = re.search(r"uses:\s*(\S+)@(\S+)(.*)$", line)
            if m:
                uses.append((f.name, m.group(1), m.group(2), m.group(3)))
    assert uses
    bad = [u for u in uses if not re.fullmatch(r"[0-9a-f]{40}", u[2]) or not re.search(r"#\s*v\d", u[3])]
    assert bad == [], f"pin these to a commit with the version in a comment: {bad}"
    rel = (wf / "release.yml").read_text()
    for needed in ('ultrafastq release check --tag "$GITHUB_REF_NAME"', "ultrafastq release dist-check --install",
                   "cyclonedx-py environment", "sigstore/gh-action-sigstore-python", "pypa/gh-action-pypi-publish",
                   "id-token: write", "docs/validation_report.html docs/evidence_changelog.md", "ultrafastq release notes"):
        assert needed in rel, needed
    assert "ultrafastq release dist-check --install" in (wf / "ci.yml").read_text()


def test_the_governance_files_and_templates():
    for f in ("LICENSE", "CONTRIBUTING.md", "CODE_OF_CONDUCT.md", "GOVERNANCE.md", "SECURITY.md", "RELEASE.md",
              "DEPRECATION_POLICY.md", ".github/CODEOWNERS", ".github/PULL_REQUEST_TEMPLATE.md"):
        assert (ROOT / f).is_file(), f
    assert (ROOT / ".github/dependabot.yml").is_file() or not CI.is_file()  # it ships with the CI workflows
    readme = (ROOT / "README.md").read_text()
    for f in ("CONTRIBUTING.md", "CODE_OF_CONDUCT.md", "GOVERNANCE.md", "SECURITY.md", "RELEASE.md"):
        assert f"({f})" in readme, f
    owners = (ROOT / ".github/CODEOWNERS").read_text()
    cores = re.findall(r"^/src/ultrafastq/(\w+)(?:/|\.py)\s+@ultrafastq/cores$", owners, re.M)
    gov = (ROOT / "GOVERNANCE.md").read_text()
    assert cores and all(f"`{c}`" in gov for c in cores), "GOVERNANCE.md lists the cores of CODEOWNERS"
    assert set(re.findall(r"@ultrafastq/([\w-]+)", owners)) == {"maintainers", "cores", "solvers", "validation", "docs", "release"}
    assert all(area in gov for area in ("the cores", "the solvers", "validation and data", "documentation", "release engineering"))
    yaml = pytest.importorskip("yaml")
    forms = sorted((ROOT / ".github/ISSUE_TEMPLATE").glob("*.yml"))
    assert len(forms) >= 6
    for f in forms:
        d = yaml.safe_load(f.read_text())
        if f.name == "config.yml":
            assert d["blank_issues_enabled"] is False
            continue
        assert d["name"] and d["description"] and any(b.get("validations", {}).get("required") for b in d["body"]), f.name
    if CI.is_file():                                                       # Dependabot ships with the CI workflows
        dep = yaml.safe_load((ROOT / ".github/dependabot.yml").read_text())
        assert {u["package-ecosystem"] for u in dep["updates"]} >= {"pip", "github-actions"}  # and docker
