"""Does a coarse-mesh twist gain survive on a finer mesh? usage: mesh_probe.py OUT U W d_root d_kink d_tip"""
import json
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from pavana_ml import bridge

out, mesh = Path(sys.argv[1]), (int(sys.argv[2]), int(sys.argv[3]))
delta = np.array([float(v) for v in sys.argv[4:7]])
ctx = bridge.context()
stock = np.array(ctx["base_twist"])
tag = f"m{mesh[0]}x{mesh[1]}"
jobs = {f"{tag}-published-stock": (bridge.reference_airfoil(), stock),
        f"{tag}-best-stock": (bridge.best_airfoil(), stock),
        f"{tag}-best-twisted": (bridge.best_airfoil(), stock + delta)}
start = time.monotonic()
with ThreadPoolExecutor(3) as pool:
    results = dict(zip(jobs, pool.map(
        lambda kv: bridge.evaluate(out, kv[0], kv[1][0], kv[1][1].round(6).tolist(), mesh=mesh, timeout=3600), jobs.items())))
reference = results[f"{tag}-published-stock"]
for name, record in results.items():
    print(name, record["status"], record.get("error"), [p.get("cdiw") for p in record["points"]])
    if reference["status"] == "matched":
        print("   vs published on this mesh:", json.dumps(bridge.score(record["points"], reference["points"])))
print("seconds", round(time.monotonic() - start, 1))
