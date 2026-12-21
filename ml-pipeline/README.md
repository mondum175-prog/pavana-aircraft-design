# PAVANA ML-core rebuild

A clean rebuild of the working core of the PAVANA optimisation stack. The original
`Pristine_Skies_Research` tree is imported read-only and never modified.

| Module | What it does |
| --- | --- |
| `pavana_ml/safeio.py` | Atomic JSON writes with retry. Fixes the `WinError 5` status-file crash that killed the structural trainer. |
| `pavana_ml/bridge.py` | Runs the existing A-71 VSPAERO matched-lift contract (same model, mesh, wake, flight conditions as the published-reference measurement) and adds root / kink / tip twist. Reproduces the archived reference numbers exactly at stock twist. |
| `pavana_ml/trials.py` | Loads the 218k measured airfoil trials per cohort (cohorts are never pooled). |
| `pavana_ml/train_airfoil.py` | Quadratic baseline and a GPU deep-ensemble drag model with uncertainty; random and frontier hold-outs; plateau test. |
| `pavana_ml/search.py` | Quadratic surrogate picks, Latin hypercube, plateau detector. |
| `pavana_ml/run_twist.py` | Continuous, resumable twist search (CMA-ES plus surrogate picks, parallel solvers, RAM and disk guards). |
| `pavana_ml/benchmark.py` | Relaxed eight-gate benchmark. Unmeasured gates are `not_assessed`, never passed. |
| `pavana_ml/verify_final.py` | Re-measures the winner and the published reference on finer meshes and scores the benchmark. |

## Run

```powershell
$py = "C:\Users\Monish\Documents\Codex\2026-11-07\hi\work\airfoil_tandem\env\Scripts\python.exe"
& $py -B -m unittest discover -s tests -p "test_*.py"
& $py -B -m pavana_ml.train_airfoil --out D:\PAVANA-Archive\Research\PAVANA-ML-Rebuild-20261209\airfoil-surrogate
& $py -B -m pavana_ml.run_twist --airfoil best --workers 14 `
    --work C:\Users\Monish\Documents\Codex\2026-11-07\hi\work\pavana_ml_rebuild\twist-best-airfoil `
    --out  D:\PAVANA-Archive\Research\PAVANA-ML-Rebuild-20261209\twist-best-airfoil
```

The search resumes from its trial database. A file named `STOP` in the work folder pauses it.
Solver scratch stays on the internal NVMe; each generation is zipped to the archive drive.

## Scope and honesty rules

- The drag metric is VSPAERO isolated-wing induced drag at matched lift (CL 0.30, 0.35, 0.40, Mach 0.78).
  It is not total drag and not a whole-aircraft result.
- Every comparison with the published SuperFoil VT/DD 26246 section is measured under identical solver settings.
- Twist-stage results are also compared against the published airfoil given its own best twist, because
  comparing a re-twisted wing with an untwisted reference would not be like for like.
- Not rebuilt here yet: PointNet forward / tandem inverse networks, GS-ED, and the structural Qwen LoRA trainer.
