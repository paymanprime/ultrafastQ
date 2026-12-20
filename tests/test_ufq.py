"""``ufq``, the short import name of ultrafastQ: the package and every module under it are the modules of ``ultrafastq``
themselves, never copies, whichever name imports them first."""
import importlib
import json
import os
import pickle
import subprocess
import sys
from pathlib import Path

import pytest

import ultrafastq

ROOT = Path(__file__).resolve().parents[1]


def _run(code: str) -> subprocess.CompletedProcess:
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT / "src"), os.environ.get("PYTHONPATH", "")]),
               MPLBACKEND="Agg")
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, env=env, timeout=600)


def test_ufq_is_the_package():
    import ufq
    assert ufq is ultrafastq and ufq.__version__ == ultrafastq.__version__ and ufq.__name__ == "ultrafastq"


def test_its_modules_are_the_modules_of_ultrafastq():
    import ufq.viz.mechanisms.registry as reg
    from ufq.scenario import Scenario
    from ufq.viz import explain

    import ultrafastq.viz.mechanisms.registry
    from ultrafastq import scenario, viz
    assert reg is ultrafastq.viz.mechanisms.registry and explain is viz.explain and Scenario is scenario.Scenario
    assert reg.__name__ == reg.__spec__.name == "ultrafastq.viz.mechanisms.registry", "a module keeps its own name"
    assert sys.modules["ufq.viz"] is viz and sys.modules["ufq.viz.mechanisms.registry"] is reg
    import ufq
    assert ufq.viz.list_mechanisms() == viz.list_mechanisms(), "one registry under both names"


def test_an_object_made_through_ufq_is_an_ultrafastq_object():
    from ufq.drivers import BSVDriver

    from ultrafastq import drivers
    d = BSVDriver(n_modes=2)
    assert isinstance(d, drivers.BSVDriver) and type(d).__module__.startswith("ultrafastq.")
    again = pickle.loads(pickle.dumps(d))
    assert type(again) is drivers.BSVDriver and again.n_modes == 2


def test_a_missing_module_is_missing_under_ufq_too():
    with pytest.raises(ModuleNotFoundError) as e:
        importlib.import_module("ufq.no_such_module")
    assert e.value.name == "ufq.no_such_module"
    with pytest.raises(ModuleNotFoundError):
        importlib.import_module("ufq.citation.no_such_module")     # citation is a module, not a package


def test_ufq_first_in_a_fresh_interpreter_loads_no_copy():
    """Imported first under the short name (a module ultrafastq does not import at start-up, and a deep one), each
    module exists once: every ``ufq.<name>`` in ``sys.modules`` is the module ``ultrafastq.<name>``."""
    r = _run("import json, sys\n"
             "import ufq.viz.mechanisms.registry, ufq.benchmarks.claims\n"
             "from ufq.viz import explain\n"
             "short = {k: v for k, v in sys.modules.items() if k == 'ufq' or k.startswith('ufq.')}\n"
             "same = all(v is sys.modules['ultrafastq' + k[3:]] for k, v in short.items())\n"
             "print(json.dumps({'n': len(short), 'same': same,\n"
             "                  'spec': ufq.viz.mechanisms.registry.__spec__.name}))\n")
    assert r.returncode == 0, r.stderr
    out = json.loads(r.stdout.strip().splitlines()[-1])
    assert out["same"] and out["n"] >= 4 and out["spec"] == "ultrafastq.viz.mechanisms.registry"


def test_python_dash_m_ufq_runs_the_command():
    env = dict(os.environ, PYTHONPATH=os.pathsep.join([str(ROOT / "src"), os.environ.get("PYTHONPATH", "")]))
    r = subprocess.run([sys.executable, "-m", "ufq", "version"], capture_output=True, text=True, env=env, timeout=600)
    assert r.returncode == 0, r.stderr
    assert ultrafastq.__version__ in r.stdout
