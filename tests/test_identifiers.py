# SPDX-License-Identifier: MIT
"""The identifiers of a computing account stay out of the checkout: the rules of tools/scrub_identifiers.py one by one,
its command line, and the check of every text file of the checkout.

The names below are made up.  This file and the tool are the two files the checkout's check leaves out, since they
spell the forms it looks for."""
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tools"))
import scrub_identifiers as S  # noqa: E402

USER, GROUP, ACCOUNT, HOST = "ab1234", "LABX", "labx", "hpc"
OWN = {"tests/test_identifiers.py", "tools/scrub_identifiers.py"}
#: what the host names of the cluster of the long runs begin with (docs/long_runs.md names the cluster)
CLUSTER_PREFIXES = ("della",)


def scrub(text, **kw):
    kw.setdefault("host_prefixes", (HOST,))
    return S.scrub_text(text, **kw)


def test_the_directories_of_an_account():
    out, counts = scrub(f'cd /scratch/gpfs/{GROUP}/{USER}/run_a && python "/home/{USER}/x/y.py"; the zip holds `home/{USER}/bundle/`; '
                        f"/Users/{USER}/Documents/a.txt")
    assert out == ('cd /scratch/user/run_a && python "/home/user/x/y.py"; the zip holds `home/user/bundle/`; '
                   "/Users/user/Documents/a.txt")
    assert counts == {"account directory": 4}
    # what is no account's directory stays
    for text in ("https://example.org/home/page/x", "/home/user/work/a.pkl", "store=/scratch/store", "at home/ or away",
                 "docs/home/index/", "'nodev' mount option set on /scratch/gpfs, it"):
        assert scrub(text) == (text, {}), text


def test_the_account_of_the_scheduler():
    out, counts = scrub(f"sbatch --account={ACCOUNT} -p cpu job.sh\nsrun -A {ACCOUNT} -n1 x\nsbatch --account {ACCOUNT} j\n"
                        f"slurm_account={ACCOUNT}, runtime=3\naccount={ACCOUNT}\n")
    assert out == ("sbatch --account=ACCOUNT -p cpu job.sh\nsrun -A ACCOUNT -n1 x\nsbatch --account ACCOUNT j\n"
                   "slurm_account=ACCOUNT, runtime=3\naccount=ACCOUNT\n")
    assert counts == {"scheduler account": 5}
    for text in ("slurm_account=ACCOUNT", "takes the driver into account for it", "an account of the tiers", "grep -A 3 pattern file",
                 "sellmeier -A *"):
        assert scrub(text) == (text, {}), text


def test_a_given_name_but_not_an_address():
    names = ((ACCOUNT, "ACCOUNT"),)
    out, counts = scrub(f"Account `{ACCOUNT}`, partition `cpu`; account {ACCOUNT}, one core; write to {ACCOUNT}@example.edu; "
                        f"{ACCOUNT}_runs and x{ACCOUNT} stay", names=names)
    assert out == (f"Account `ACCOUNT`, partition `cpu`; account ACCOUNT, one core; write to {ACCOUNT}@example.edu; "
                   f"{ACCOUNT}_runs and x{ACCOUNT} stay")
    assert counts == {"given name": 2}
    assert S.addresses(out) == [f"{ACCOUNT}@example.edu"]
    # a report on a filled-in profile does not end as "ACCOUNT -> ACCOUNT"
    out, _ = scrub(f"profile: slurm_account=ACCOUNT -> {ACCOUNT} (.orig kept); `account=ACCOUNT` -> `{ACCOUNT}`", names=names)
    assert out == "profile: slurm_account=ACCOUNT filled in (.orig kept); `account=ACCOUNT` filled in"


def test_the_hosts_of_a_cluster():
    text = (f"built on {HOST}9.example.edu (login {HOST}9.example.edu); ran on {HOST}-h17n[15,17-18]; "
            f"excluded {HOST}-h12n11,{HOST}-h16n10 and later ({HOST}-h12n11, h16n10, h17n21); "
            f'{{"host": "{HOST}-h17n15"}}; a GPU slice ({HOST}-l01g7); Cascade Lake ({HOST}-r3c3/r3c4, 32 cores)')
    out, counts = scrub(text)
    assert out == ("built on the login node (the login node); ran on node-1,node-2,node-3; "
                   "excluded node-4,node-5 and later (node-4, node-5, node-6); "
                   '{"host": "node-1"}; a GPU slice (node-7); Cascade Lake (node-8/node-9, 32 cores)')
    assert counts == {"login host": 2, "node list": 1, "node name": 9}
    # patterns of nodes: one pattern says as much as a list of them
    out, counts = scrub(f"Sapphire Rapids ({HOST}-i13n\\*, {HOST}-h12n18: 112 cores); types {HOST}-h12n*, {HOST}-h14n*, {HOST}-r3c1n*–{HOST}-r3c4n*")
    assert out == "Sapphire Rapids (node-*, node-1: 112 cores); types node-*"
    assert counts == {"node pattern": 5, "node name": 1}
    # without the prefix a host is not recognised, and other words that begin like the prefix stay
    assert S.scrub_text(text) == (text, {})
    for other in (f"{HOST}-wide tests", f"the {HOST}x9 queue", f"x{HOST}-h12n1"):
        assert scrub(other) == (other, {}), other


def test_the_output_is_left_alone():
    text = (f"/scratch/gpfs/{GROUP}/{USER}/a on {HOST}-h1n2 and {HOST}-h1n3 --account={ACCOUNT}; /home/{USER}/b; {HOST}-a1b*, {HOST}-c1d*; "
            f"account `{ACCOUNT}`; ACCOUNT -> {ACCOUNT}")
    kw = dict(host_prefixes=(HOST,), names=((ACCOUNT, "ACCOUNT"),))
    once, counts = S.scrub_text(text, **kw)
    assert sum(counts.values()) >= 8 and USER not in once and GROUP not in once and ACCOUNT not in once and HOST + "-" not in once
    assert S.scrub_text(once, **kw) == (once, {})


def test_the_command_line(tmp_path, capsys):
    d = tmp_path / "returned"
    (d / "raw").mkdir(parents=True)
    (d / "raw" / "runs.json").write_text(f'{{"cwd": "/scratch/gpfs/{GROUP}/{USER}/r1", "host": "{HOST}-h1n2"}}', encoding="utf-8")
    (d / "report.md").write_text(f"Account `{ACCOUNT}`; ask someone@example.org.\n", encoding="utf-8")
    (d / "clean.txt").write_text("nothing here\n", encoding="utf-8")
    binary = bytes(range(256)) + f"/home/{USER}/x".encode()
    (d / "raw" / "data.bin").write_bytes(binary)
    args = [str(d), "--host-prefix", HOST, "--name", f"{ACCOUNT}=ACCOUNT"]
    report = tmp_path / "report.json"
    assert S.main(args + ["--report", str(report)]) == 1                         # the check: files would change
    out = capsys.readouterr().out
    assert "2 files would change" in out and "someone@example.org" in out
    assert USER in (d / "raw" / "runs.json").read_text(encoding="utf-8")           # nothing written without --apply
    import json
    assert sorted(Path(k).name for k in json.loads(report.read_text(encoding="utf-8"))["files"]) == ["report.md", "runs.json"]
    assert S.main(args + ["--apply"]) == 1                                         # written, but an address is left to decide
    assert (d / "raw" / "runs.json").read_text(encoding="utf-8") == '{"cwd": "/scratch/user/r1", "host": "node-1"}'
    assert (d / "report.md").read_text(encoding="utf-8") == "Account `ACCOUNT`; ask someone@example.org.\n"
    assert (d / "raw" / "data.bin").read_bytes() == binary                         # only text files are read
    capsys.readouterr()
    assert S.main(args + ["--keep-address", "someone@example.org"]) == 0           # the check passes
    assert "0 files would change" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        S.main([str(d), "--name", "no-equals-sign"])


def test_the_checkout_holds_no_identifier_of_a_computing_account():
    """No text file of the checkout holds a directory of a computing account, a scheduler's account or a host name of
    the cluster in a form the tool recognises, and the only e-mail addresses are those the paper prints."""
    main_tex = ROOT / "paper" / "main.tex"              # a public checkout holds no paper, and so allows no address
    paper = main_tex.read_text(encoding="utf-8") if main_tex.is_file() else ""
    printed = sorted(set(re.findall(r"\\email\{([^}]+)\}", paper)))
    assert printed or not main_tex.is_file(), "the paper prints its authors' addresses"
    report = S.scrub_paths([ROOT], host_prefixes=CLUSTER_PREFIXES, keep_addresses=printed)
    rel = lambda p: Path(p).relative_to(ROOT).as_posix()  # noqa: E731
    would_change = {rel(p): c for p, c in report["files"].items() if rel(p) not in OWN}
    assert not would_change, would_change
    other_addresses = {rel(p): a for p, a in report["addresses"].items() if rel(p) not in OWN}
    assert not other_addresses, other_addresses
