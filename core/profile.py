"""
Time and memory per file:   python -m core.profile FILE.step [FILE2.step ...]

Every file runs in a new process. The memory is the highest use of that process together with the helpers it starts,
looked at ten times a second. Times differ by a factor of two or more between mains and battery operation.
"""
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import psutil

RUN = ("import sys,io,contextlib\nfrom core.pipeline import run_pipeline\nif __name__=='__main__':\n"
       " with contextlib.redirect_stdout(io.StringIO()): run_pipeline(sys.argv[1], sys.argv[2])")


def measure(step):
    with tempfile.TemporaryDirectory() as folder:
        script = Path(folder) / "one.py"
        script.write_text(RUN, encoding="utf-8")
        t0, peak = time.perf_counter(), 0
        root = Path(__file__).resolve().parents[1]
        p = subprocess.Popen([sys.executable, str(script), str(Path(step).resolve()), str(Path(folder) / "out")], cwd=root,
                             env={**__import__("os").environ, "PYTHONPATH": str(root)}, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        me = psutil.Process(p.pid)
        while p.poll() is None:
            try:
                peak = max(peak, sum(q.memory_info().rss for q in [me, *me.children(recursive=True)]))
            except psutil.Error:
                pass
            time.sleep(0.1)
        f = Path(folder) / "out" / "summary.json"
        s = json.loads(f.read_text(encoding="utf-8")) if f.is_file() else {}
        return {"file": Path(step).name, "parts": s.get("parts"), "total_s": round(time.perf_counter() - t0, 1), "peak_mb": round(peak / 2**20),
                "stages_s": s.get("timing_s", {}), "status": s.get("status", "failed")}


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit(__doc__)
    b = psutil.sensors_battery()
    print(f"{psutil.cpu_count()} processors, {psutil.virtual_memory().total / 2**30:.0f} GB memory, on {'battery' if b and not b.power_plugged else 'mains'}")
    print(f"{'file':<28}{'parts':>7}{'seconds':>9}{'MB':>7}  slowest stages (s)")
    for f in sys.argv[1:]:
        r = measure(f)
        top = sorted(r["stages_s"].items(), key=lambda x: -x[1])[:3]
        print(f"{r['file']:<28}{r['parts'] or '-':>7}{r['total_s']:>9}{r['peak_mb']:>7}  {', '.join(f'{k} {v}' for k, v in top)}", flush=True)
