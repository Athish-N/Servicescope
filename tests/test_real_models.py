"""Real assemblies made by other people. The files are too large for the repository: a test is skipped when its file is
missing. The numbers only show that a change of the program did not change a result; nobody has checked them on the real products."""
import json

import pytest

from conftest import ROOT
from core.pipeline import run_pipeline

MODELS = {                      # file: (parts list, parts after bought-in units are joined, components, components with a score, product score, confidence)
    "BrainCraft.step": (None, 109, 7, 7, 75.8, "Low"),
    "Dump/fan_unit.step": ("Dump/fan_unit_bom.csv", 28, None, None, 90.2, None),
    "Dump/air_purifier.step": ("Dump/air_purifier_bom.csv", 33, 9, 7, 49, None),        # 61.2 until sealed batteries were found, see test_files.py
    "Dump/complex/fw13.stp": (None, 107, 82, 82, 85.3, "Low"),
    "Dump/complex/so101.step": (None, 103, 7, 3, None, "Low"),
    "Dump/complex/biped.step": (None, 333, 112, 33, None, "Low"),        # 124 and 43 while 12 belt tensioner rollers counted as cables
    "Dump/complex/trident_assembly.step": (None, 1391, 95, 92, 46.7, "Low"),
}


@pytest.mark.parametrize("file", MODELS)
def test_real_model(file, tmp_path):
    if not (ROOT / file).is_file():
        pytest.skip("example model is not on this computer")
    bom, parts, components, scored, score, level = MODELS[file]
    s = run_pipeline(ROOT / file, tmp_path, ROOT / bom if bom else None)
    p = s["product"]
    assert s["status"] == "done" and s["parts"] == parts and p["final_score"] == score
    for want, got in ((components, p["components"]), (scored, p["scored"]), (level, s["confidence"]["level"])):
        assert want is None or want == got
    assert p["final_score"] is not None or s["confidence"]["level"] == "Low"              # no score always has a reason
    for c in s["components"]:
        assert c["status"] == "scored" or c["reason"]
    report = json.loads((tmp_path / s["files"]["score"]).read_text(encoding="utf-8"))
    assert len(report["meta"]["step_sha256"]) == 64 and (tmp_path / s["files"]["viewer"]).stat().st_size > 1e5
