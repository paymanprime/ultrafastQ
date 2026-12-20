"""Sphinx configuration of the documentation site.

The site is built with warnings as errors (``sphinx-build -W --keep-going -b html docs docs/_build/html``), by the CI
job ``docs`` on every change and by Read the Docs (``.readthedocs.yaml``) for every release and for the main branch.
``docs/gen_site.py`` writes the generated pages into ``docs/_generated/`` first: the reproduced-papers gallery from the
stored validation suite and the evidence graph, the API reference of every namespace of the snapshot, the tutorials
by chapter with their stored outputs, and the repository's own pages.
"""
import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "src"))
sys.path.insert(0, str(HERE))

from ultrafastq import __version__  # noqa: E402

project = "ultrafastQ"
author = "ultrafastq developers"
copyright = "2026, ultrafastq developers"
release = __version__
version = __version__

extensions = ["sphinx.ext.autodoc", "sphinx.ext.mathjax", "sphinx.ext.viewcode", "numpydoc", "nbsphinx", "myst_parser",
              # SVG to PNG for the PDF: the gallery's figures and the notebooks' outputs are SVG, which LaTeX cannot
              # include; ImageMagick converts them (Read the Docs installs it, .readthedocs.yaml)
              "sphinx.ext.imgconverter"]
source_suffix = {".rst": "restructuredtext", ".md": "markdown"}
root_doc = "index"
# the long runs' folders (their specifications, returned data and analyses) are linked from long_runs.md, not pages;
# the map of the reproduction of the documents stays with their sources
exclude_patterns = ["_build", "**.ipynb_checkpoints", "reproductions", "long_runs", "offers", "evidence", "data",
                    "digitized", "reproduction.md"]
templates_path = []
html_theme = "furo"
html_title = f"ultrafastQ {__version__}"
html_extra_path = ["validation_report.html"]          # the validation report, served as it is
myst_heading_anchors = 3
myst_enable_extensions = ["dollarmath"]
nbsphinx_execute = "never"                            # the outputs of the release, which executes the notebooks (nbmake)
nbsphinx_allow_errors = False
numpydoc_show_class_members = False
numpydoc_class_members_toctree = False
autodoc_default_options = {"members": True, "show-inheritance": False}
autodoc_typehints = "none"
# MyST resolves links to files of the repository outside the site (the code, the data) as missing references; the link
# check of the documentation (tools/check_links.py, a test) checks them instead.
suppress_warnings = ["myst.xref_missing", "myst.header"]
linkcheck_ignore = [r"https://github\.com/paymanprime/ultrafastQ.*", r"https://github\.com/ultrafastq/.*",
                    r"https://ultrafastq\.readthedocs\.io/.*"]   # the project's own addresses: checked at a release, not at every build
linkcheck_timeout = 20

_LITERAL = re.compile(r"(``.*?``|:\w+:`[^`]*`|`[^`]*`)")


def _plain_text(app, what, name, obj, options, lines):
    """Docstrings are plain text with a little reStructuredText: they write absolute values, norms and kets as |x|,
    |psi|^2 and |0>, and subscripts as N_c or N_-25.  Escape the bars and the underscores that would end a word
    outside literals and roles, so that Sphinx shows them as written instead of reading substitutions and references."""
    for i, line in enumerate(lines):
        stripped = line.lstrip()
        if stripped.startswith(("| ", "+-", "+=")) or stripped == "|":   # a table or a line block
            continue
        parts = _LITERAL.split(line)
        lines[i] = "".join(x if j % 2 else re.sub(r"(?<=\w)_(?=\W|$)", r"\\_", re.sub(r"(?<!\\)\|", r"\\|", x))
                           for j, x in enumerate(parts))


def setup(app):
    import gen_site
    if not os.environ.get("ULTRAFASTQ_SITE_PAGES_READY"):
        gen_site.main()
    app.connect("autodoc-process-docstring", _plain_text, priority=400)
