"""Relaxed PAVANA benchmark: eight gates instead of thirty.

A gate is ``pass`` or ``fail`` only when there is a measurement behind it. Anything
without evidence is ``not_assessed`` and never counts as a pass. The original
30-gate benchmark file is untouched; this is a separate, smaller acceptance test:
fly safely, and beat the published reference on drag under identical conditions.
"""
GATES = (
    ("drag_vs_published", "Lower induced drag than the published reference at every lift point, same solver settings"),
    ("mesh_independence", "The drag advantage changes by under one percentage point between the two finer meshes"),
    ("viscous_check", "An independent viscous (SU2) check does not lose to the published reference"),
    ("thickness_and_fuel", "Section thickness and tank volume are no worse than the stock A-71 wing"),
    ("aircraft_trim", "Whole-aircraft trim: residual pitching moment below 0.001 within control limits"),
    ("static_margin", "Positive static margin"),
    ("span_limit", "Wingspan no more than 42 m"),
    ("solver_convergence", "Every solver history used as evidence is converged"),
)
SPAN_LIMIT_M = 42.0


def gate(status, evidence):
    if status not in ("pass", "fail", "not_assessed"):
        raise ValueError(status)
    return {"status": status, "evidence": evidence}


def assess(*, comparison=None, mesh=None, viscous=None, thickness=None, trim=None, static_margin=None,
           span_m=None, converged=None):
    """Each argument is None (no evidence) or the measured evidence for that gate."""
    results = {}
    if comparison is None:
        results["drag_vs_published"] = gate("not_assessed", "no matched-lift comparison")
    else:
        results["drag_vs_published"] = gate(
            "pass" if comparison["improves_at_all_lift_points"] else "fail",
            {"ratios": comparison["ratios"], "mean_improvement_percent": comparison["mean_improvement_percent"]})
    if mesh is None:
        results["mesh_independence"] = gate("not_assessed", "finer meshes not run")
    else:
        ok = (all(m["improves_at_all_lift_points"] for m in mesh.values())
              and abs(mesh["fine"]["mean_improvement_percent"] - mesh["finer"]["mean_improvement_percent"]) < 1.0)
        results["mesh_independence"] = gate("pass" if ok else "fail", {
            k: {"mean_improvement_percent": v["mean_improvement_percent"], "ratios": v["ratios"]} for k, v in mesh.items()})
    if viscous is None:
        results["viscous_check"] = gate("not_assessed", "no SU2 run of this exact twisted wing")
    else:
        results["viscous_check"] = gate("pass" if viscous["candidate_cd"] <= viscous["reference_cd"] else "fail", viscous)
    if thickness is None:
        results["thickness_and_fuel"] = gate("not_assessed", "no geometry readback")
    else:
        ok = thickness["max_thickness_ratio"] >= thickness["stock_max_thickness_ratio"] - 1e-6 and thickness["planform_unchanged"]
        results["thickness_and_fuel"] = gate("pass" if ok else "fail", thickness)
    if trim is None:
        results["aircraft_trim"] = gate("not_assessed", "whole-aircraft trim of this wing has not been run")
    else:
        results["aircraft_trim"] = gate("pass" if abs(trim["cm_residual"]) < 1e-3 and trim["within_control_limits"] else "fail", trim)
    if static_margin is None:
        results["static_margin"] = gate("not_assessed", "needs the whole-aircraft neutral point")
    else:
        results["static_margin"] = gate("pass" if static_margin > 0 else "fail", {"static_margin": static_margin})
    if span_m is None:
        results["span_limit"] = gate("not_assessed", "no span readback")
    else:
        results["span_limit"] = gate("pass" if span_m <= SPAN_LIMIT_M else "fail", {"span_m": span_m})
    if converged is None:
        results["solver_convergence"] = gate("not_assessed", "no solver histories")
    else:
        results["solver_convergence"] = gate("pass" if converged else "fail", {"all_histories_accepted": converged})
    counts = {s: sum(r["status"] == s for r in results.values()) for s in ("pass", "fail", "not_assessed")}
    verdict = ("fail" if counts["fail"] else "pass" if counts["pass"] == len(GATES) else "incomplete")
    return {"schema": "pavana-relaxed-benchmark-v1", "gates": [
        {"id": key, "requirement": text, **results[key]} for key, text in GATES], "counts": counts, "verdict": verdict}
