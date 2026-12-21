"""Bridge validation: the rebuilt evaluator must reproduce the archived measurements at stock twist."""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pavana_ml import bridge

out = Path(sys.argv[1])
ctx = bridge.context()
print("base twist", ctx["base_twist"])
ref = bridge.reference_points()
jobs = {"val-reference-stock": bridge.reference_airfoil(), "val-best-stock": bridge.best_airfoil()}
start = time.monotonic()
with ThreadPoolExecutor(2) as pool:
    results = dict(zip(jobs, pool.map(lambda kv: bridge.evaluate(out, kv[0], kv[1], ctx["base_twist"]), jobs.items())))
for name, record in results.items():
    print(name, record["status"], record.get("error"), "processes", record.get("solver_processes"))
    for p, r in zip(record["points"], ref):
        print("   CL", p["target_cl"], "cdiw", p.get("cdiw"), "archived reference", r["cdiw"], "cm", p.get("cmy"))
    print("   score", json.dumps(bridge.score(record["points"])))
print("seconds", round(time.monotonic() - start, 1))
