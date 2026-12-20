"""Regenerate the locked environments of requirements/ with uv, from the root of the checkout:

    python tools/update_locks.py            # every lock of ultrafastq.release.LOCKS
    python tools/update_locks.py validation # one of them

Each lock is written by the command of ``ultrafastq.release.lock_command``, which uv records in the file's header, so
that it can be regenerated exactly; ``ultrafastq release locks`` checks them, and Dependabot proposes new pins."""
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from ultrafastq.release import LOCKS, lock_command, lock_report  # noqa: E402

for name in sys.argv[1:] or list(LOCKS):
    subprocess.run(lock_command(name), cwd=ROOT, check=True)
    print(f"wrote requirements/{name}.txt")
rep = lock_report(ROOT)
for p in rep["problems"]:
    print("problem:", p)
sys.exit(1 if rep["problems"] else 0)
