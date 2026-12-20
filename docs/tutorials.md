# Tutorials

The tutorial notebooks of `tutorials/`, in eleven chapters from the fundamentals to atoms and molecules, shown with the
outputs of the release: the release builds every notebook from its source and executes it
(`python tools/build_tutorials.py`), and the CI executes them with `nbmake`, five minutes a cell at most. Each notebook
ends with checks of its results.

```{toctree}
:maxdepth: 2

_generated/notebooks/tutorials/README
```
