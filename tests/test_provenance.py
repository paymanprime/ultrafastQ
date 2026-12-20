"""Preprint provenance: every arXiv identifier used in the source is registered with authors, title and
verified status; a diagnostic whose criterion rests on a preprint labels its own output provisional; validation results
carry the record's provenance."""

from pathlib import Path

import pytest

from ultrafastq.benchmarks import get_benchmark, validation_dashboard
from ultrafastq.nongaussian import conditioned_cat_state, gaussian_breakdown_report, response_linearity
from ultrafastq.provenance import PREPRINTS, arxiv_ids_in_source, provenance_report, stamp, status_of


class TestRegistry:
    def test_every_source_identifier_is_registered_with_metadata(self):
        ids = arxiv_ids_in_source()
        assert ids and ids <= set(PREPRINTS)
        import re
        for k, v in PREPRINTS.items():
            assert v["title"] and v["authors"] and v["status"] in ("preprint", "published")
            assert v["used_by"] and v["verified"]
            # verified metadata, not placeholders: a check date, real author names, a real title
            assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", v["verified"]), (k, v["verified"])
            assert v.get("source"), k
            assert "see arXiv" not in v["authors"] and not v["authors"].startswith("("), (k, v["authors"])
            assert not v["title"].lower().startswith(("cited ", "companion ", "macroscopic hhg optimization")), (k, v["title"])
            assert re.match(r"[A-Z]", v["authors"]) and "." in v["authors"], (k, v["authors"])   # initials + surnames
            if v["status"] == "published":
                assert v["journal"] and v.get("doi"), k
            if v["status"] == "published":
                assert v["journal"]

    def test_verified_entries(self):
        assert PREPRINTS["2606.22714"]["authors"].startswith("J. Rivera-Dean")
        assert PREPRINTS["2411.02311"]["status"] == "published" and "033223" in PREPRINTS["2411.02311"]["journal"]
        assert PREPRINTS["2311.01371"]["authors"].startswith("P. Stammer")
        assert status_of("2512.17797") == "published" and "Optica" in PREPRINTS["2512.17797"]["journal"]
        assert status_of("2602.10882") == "preprint"
        assert status_of("0000.00000") == "unregistered"

    def test_report_formats(self):
        rows = provenance_report()
        assert len(rows) == len(PREPRINTS)
        assert provenance_report("latex").count("\\\\") == len(PREPRINTS)
        assert "Optica" in provenance_report("text")

    def test_the_companion_lists_the_registry(self):
        tex = Path(__file__).resolve().parents[1] / "paper" / "companion.tex"
        if not tex.is_file():
            pytest.skip("needs the source tree")
        lines = tex.read_text(encoding="utf-8").split("\n")
        sec = lines.index("\\section{Preprint provenance registry}")
        start = next(i for i in range(sec, len(lines)) if lines[i].strip() == "\\endlastfoot") + 1
        end = next(i for i in range(start, len(lines)) if lines[i].strip() == "\\end{longtable}")
        assert lines[start:end] == provenance_report("latex").split("\n"), "run paper/gen_numbers.py"


class TestStamps:
    def test_stamp_semantics(self):
        s = stamp("2512.17797")
        assert not s["provisional"] and "Optica" in s["provenance"]
        s2 = stamp("2606.22714", "2512.17797")
        assert s2["provisional"] and s2["provenance_status"]["2606.22714"] == "preprint"
        assert stamp("0000.00000")["unregistered_ids"] == ["0000.00000"]

    def test_breakdown_report_is_provisional_in_its_output(self):
        rep = gaussian_breakdown_report(conditioned_cat_state(1.0, 1.4)["state"])
        assert rep["provisional"] is True and "2606.22714" in rep["provenance"]
        assert "unrefereed" in rep["provenance_note"]
        rl = response_linearity(lambda x: x + 0.1 * x**2)
        assert rl["provisional"] is True

    def test_validation_results_carry_provenance(self, validation_suite):
        out = validation_suite
        prov = {r.benchmark: r.provenance for r in out["results"]}
        assert prov["theidel2026"] == "preprint" and prov["stammer2026_streaking"] == "preprint"
        assert prov["rasputnyi2026"] == "peer-reviewed"          # Optica 13, 1232 (2026)
        assert prov["manceau2017"] == "peer-reviewed"
        assert out["n_preprint_derived"] == 193 and out["preprint_records"] == ['bicircular_leakage2026', 'blumekohout2012', 'cutoff_fluctuations2026', 'delapena2026', 'delapena2026entanglement', 'fang2026cvtomography', 'gaharwar2026', 'gonoskov2025', 'gonzalezmonge2025', 'jeng2025', 'lange2026ssh', 'liu2026_ionization', 'lyu2026', 'mao2026', 'mor2026', 'oberender2026', 'riveradean2026_erasure', 'shonfeld2026', 'singh2026', 'sloan2023', 'sloan2025', 'stammer2025', 'stammer2026_antibunching', 'stammer2026_streaking', 'stammer2026_symmetry', 'suman2026jc', 'terrasson2026', 'theidel2026', 'topology_statistics2026', 'topology_statistics2026_cavity', 'zhang2026']
        rows = validation_dashboard(out["results"])
        assert any(r["benchmark"].endswith("(P)") for r in rows)
        assert "Optica" in get_benchmark("rasputnyi2026").reference
