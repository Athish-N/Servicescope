import sys
from pathlib import Path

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
