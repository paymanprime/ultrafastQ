# SPDX-License-Identifier: MIT
"""``ufq``: the short import name of ultrafastQ.

``import ufq`` gives the package :mod:`ultrafastq` itself, and ``ufq.<module>`` any of its modules::

    import ufq
    from ufq.viz import explain                # the same function as ultrafastq.viz.explain
    from ufq.scenario import Scenario
    import ufq.viz.mechanisms.registry         # the same module as ultrafastq.viz.mechanisms.registry

The modules are not copies. A module imported under either name is one module, with one set of registries, classes
and caches, so ``ufq.viz is ultrafastq.viz`` and an object made through one name is an instance of the classes of the
other. A module keeps its own name, ``ultrafastq.<module>``, which pickles, plugin entry points, error messages and
worker processes use. Static type checkers and editors read the name ``ultrafastq``; ``ufq`` is resolved when the
program runs.
"""
import importlib
import importlib.abc
import importlib.machinery
import importlib.util
import sys

import ultrafastq

_ALIAS = __name__                       # "ufq"
_TARGET = ultrafastq.__name__           # "ultrafastq"


class _AliasFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
    """Finds ``ufq.<name>`` and loads it as the module ``ultrafastq.<name>``, imported if it was not.

    It stands first on :data:`sys.meta_path`, before the path finder, which would otherwise load a second copy of the
    module from ``ultrafastq``'s directory (the parent ``ufq`` is the package ``ultrafastq``, whose ``__path__`` it
    reads). ``ufq.__main__`` is left to the path finder, so that ``python -m ufq`` runs ``ultrafastq.__main__``."""

    def __init__(self) -> None:
        self._specs: dict = {}

    def find_spec(self, fullname, path=None, target=None):
        if not fullname.startswith(_ALIAS + ".") or fullname == _ALIAS + ".__main__":
            return None
        real = _TARGET + fullname[len(_ALIAS):]
        if real not in sys.modules and importlib.util.find_spec(real) is None:
            return None
        return importlib.machinery.ModuleSpec(fullname, self)

    def create_module(self, spec):
        module = importlib.import_module(_TARGET + spec.name[len(_ALIAS):])
        self._specs[spec.name] = module.__spec__    # the import system sets __spec__ to the alias's: restored below
        return module

    def exec_module(self, module):
        spec = module.__spec__
        original = self._specs.pop(spec.name, None) if spec is not None else None
        if original is not None:
            module.__spec__ = original


def _install() -> None:
    if not any(isinstance(f, _AliasFinder) for f in sys.meta_path):
        sys.meta_path.insert(0, _AliasFinder())


_install()
sys.modules[_ALIAS] = ultrafastq        # ``import ufq`` returns the package ultrafastq itself
