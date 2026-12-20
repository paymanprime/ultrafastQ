"""Convert the measured datasets of the library to uqdata 1.0 and ship them as package data
(benchmarks/data/uqdata/<key>/). The DOI of each dataset is the DOI of its library record. The provenance of each
dataset records the date of the library's conversions (CONVERTED), not the day of the run: its content hash covers the
provenance, so that a reconversion reproduces the files and their hashes bit for bit (level 2 of the reproduction);
a change of a converter or of its source moves the date. Usage: python docs/convert_uqdata.py"""
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
from ultrafastq.benchmarks import get_benchmark  # noqa: E402
from ultrafastq.expdata import uqdata as U  # noqa: E402

CONVERTERS = {"heimerl2024": U.from_heimerl_moments, "spasibko2017": U.from_spasibko_table, "rasputnyi2024": U.from_rasputnyi_source_data}
CONVERTED = "2026-10-11"                                   # the date of the library's conversions

for key, conv in CONVERTERS.items():
    ds = conv(doi=get_benchmark(key).doi)
    ds.provenance["date"] = CONVERTED
    errs = U.validate(ds)
    if errs:
        raise SystemExit(f"{key}: {errs}")
    out = U.DATASETS_DIR / key
    if out.exists():
        shutil.rmtree(out)
    U.write_dataset(ds, out)
    back = U.read_dataset(out)
    print(f"{key}: {back.summary()}; content hash {back.content_hash()[:12]}")
