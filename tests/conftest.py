import sys
from pathlib import Path

import csv

import pytest

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


@pytest.fixture(scope="session")
def analysed(tmp_path_factory):
    """analysed(step, bom) -> summary; each file is analysed once per test run."""
    from core.pipeline import run_pipeline
    cache = {}

    def get(step, bom=None):
        if (step, bom) not in cache:
            out = tmp_path_factory.mktemp("run")
            cache[step, bom] = (run_pipeline(ROOT / step, out, ROOT / bom if bom else None), out)
        return cache[step, bom]
    return get


@pytest.fixture(scope="session")
def live(tmp_path_factory):
    """Version A with a real hazard: its plug is not the battery's, so the battery stays connected while the board comes off."""
    from core.pipeline import run_pipeline
    out = tmp_path_factory.mktemp("live")
    with open(ROOT / "assemblies/output/bom_revA.csv", encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    with open(out / "bom.csv", "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, [*rows[0], "connects"])
        w.writeheader()
        w.writerows({**r, "connects": "PCB" if r["instance"] == "BATTERY_PLUG" else ""} for r in rows)
    return run_pipeline(ROOT / "assemblies/output/appliance_revA.step", out / "r", out / "bom.csv"), out / "r"
