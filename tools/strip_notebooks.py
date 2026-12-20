"""The pre-commit hook of the notebooks: removes what changes at every run (the execution timestamps of the cells, the
widget state, the kernel's language version) and keeps the outputs, which the documentation shows (the CI executes the
notebooks, docs.yml). Usage: python tools/strip_notebooks.py FILES (1 when a file was changed, so that pre-commit stops
the commit)."""
import json
import sys
from pathlib import Path


def strip(nb: dict) -> dict:
    for cell in nb.get("cells", []):
        md = cell.get("metadata", {})
        for key in ("execution", "ExecuteTime", "collapsed", "scrolled"):
            md.pop(key, None)
    meta = nb.get("metadata", {})
    meta.pop("widgets", None)
    lang = meta.get("language_info", {})
    lang.pop("version", None)
    return nb


def main(argv=None) -> int:
    changed = 0
    for f in (sys.argv[1:] if argv is None else argv):
        p = Path(f)
        if p.suffix != ".ipynb":
            continue
        text = p.read_text(encoding="utf-8")
        nb = strip(json.loads(text))
        new = json.dumps(nb, indent=1, ensure_ascii=False) + "\n"
        if json.loads(new) != json.loads(text):
            p.write_text(new, encoding="utf-8")
            changed += 1
            print(f"stripped {p}")
    return 1 if changed else 0


if __name__ == "__main__":
    sys.exit(main())
