"""Wing plus horizontal-tail trim and static margin in VSPAERO.

Scope, stated plainly: lifting surfaces only (main wing and horizontal tail as thin
surfaces from the archived A-71 model). Fuselage, nacelles, pylons, vertical tail and
thrust moments are not in this model, so this is a tail-on trim screen, not the full
30-gate whole-aircraft acceptance. Limits come from the original benchmark:
|CL residual| < 0.001, |Cm| < 0.001 about the CG, alpha in [-4, 10] deg, tail
incidence in [-6, 6] deg, static margin 5% to 20% of the reference chord.
"""
import math
import os
import subprocess
import time
from pathlib import Path

import numpy as np

from . import bridge
from .safeio import save_json

TAIL = "Pristine_Skies_Mk_II_A_Initial_v01_HorizontalTail"
TARGETS = (0.30, 0.35, 0.40)
CL_TOLERANCE = 1e-3
CM_TOLERANCE = 1e-3
ALPHA_BOUNDS = (-4.0, 10.0)
INCIDENCE_BOUNDS = (-6.0, 6.0)
STATIC_MARGIN_RANGE = (0.05, 0.20)


def tail_incidence_stock():
    _, study, _, _ = bridge.codex()
    import xml.etree.ElementTree as ET
    root = ET.parse(study.MODEL).getroot()
    tail, = [g for g in root.findall("./Vehicle/Geom") if g.findtext("ParmContainer/Name") == TAIL]
    values = {round(float(e.attrib["Value"]), 9) for e in tail.iter() if e.tag == "Twist" and "Value" in e.attrib}
    if len(values) != 1:
        raise ValueError("Expected one uniform stabiliser setting in the archived tail")
    return values.pop()


def script(wing_twist, tail_incidence, angles, mesh):
    _, study, _, _ = bridge.codex()
    code = bridge.script(wing_twist, angles, mesh=mesh)
    edits = (
        ('for(uint i=0;i<gs.length();i++){if(gs[i]!=wing)DeleteGeom(gs[i]);}Update();',
         f'string tail="";int tails=0;for(uint i=0;i<gs.length();i++){{if(GetGeomName(gs[i])=="{TAIL}"){{tail=gs[i];tails++;}}}}\n'
         'if(tails!=1){Print("ERR: horizontal tail not unique");return;}\n'
         'for(uint i=0;i<gs.length();i++){if(gs[i]!=wing&&gs[i]!=tail)DeleteGeom(gs[i]);}Update();'),
        ('if(remaining.length()!=1){Print("ERR: extra geometry");return;}',
         'if(remaining.length()!=2){Print("ERR: extra geometry");return;}'),
        ('SetSetFlag(wing,9,true);',
         "".join(f'SetParmVal(tail,"Twist","XSec_{i}",{tail_incidence:.10f});' for i in range(3))
         + 'SetSetFlag(tail,9,true);SetSetFlag(wing,9,true);'),
    )
    for old, new in edits:
        if code.count(old) != 1:
            raise ValueError("The original script layout changed; refusing to build the wing-tail case")
        code = code.replace(old, new)
    return code


def run_case(folder, section, wing_twist, tail_incidence, angles, *, mesh, timeout=14400):
    core, study, native, _ = bridge.codex()
    folder = Path(folder)
    code = script(wing_twist, tail_incidence, angles, mesh)
    key = core.identity({"model": bridge.context()["model_sha256"], "section": np.asarray(section).tolist(), "script": code})
    receipt = folder / "result.json"
    if receipt.is_file():
        previous = core.read(receipt)
        if previous.get("id") == key and previous.get("status") == "accepted":
            return previous
    folder.mkdir(parents=True, exist_ok=True)
    section = np.asarray(section, dtype=float)
    coordinates = np.column_stack((np.r_[study.X[::-1], study.X[1:]], np.r_[section[0, ::-1], section[1, 1:]]))
    np.savetxt(folder / "section.dat", coordinates, fmt="%.10f", header="A-71 interior airfoil", comments="")
    (folder / "acquire.vspscript").write_text(code, encoding="utf-8")
    result = {"id": key, "path": str(folder), "status": "failed", "rows": [], "requested_angles_deg": list(angles),
              "wing_twist_deg": list(wing_twist), "tail_incidence_deg": tail_incidence}
    start = time.monotonic()
    try:
        with (folder / "console.log").open("wb") as log:
            process = subprocess.Popen(
                [str(core.VSP / "vspscript.exe"), "-script", "acquire.vspscript"], cwd=folder, stdout=log,
                stderr=subprocess.STDOUT, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
                env={**os.environ, "OMP_NUM_THREADS": "1"})
            try:
                result["exit_code"] = process.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                subprocess.run(["taskkill", "/PID", str(process.pid), "/T", "/F"], capture_output=True)
                process.wait(timeout=20)
                raise
        console = (folder / "console.log").read_text(errors="replace")
        if result["exit_code"] or "ERR:" in console or "API_ERROR:" in console or "OpenVSP 3.51.1" not in console:
            raise ValueError("VSPAERO did not complete cleanly")
        import xml.etree.ElementTree as ET
        geoms = ET.parse(folder / "wing.vsp3").getroot().findall("./Vehicle/Geom")
        twists = {g.findtext("ParmContainer/Name"): [float(e.attrib["Value"]) for e in g.iter()
                                                     if e.tag == "Twist" and "Value" in e.attrib] for g in geoms}
        if (len(geoms) != 2 or not np.allclose(twists[study.WING], wing_twist, atol=1e-8)
                or not np.allclose(twists[TAIL], [tail_incidence] * 3, atol=1e-8)):
            raise ValueError("Installed wing twist or tail incidence differs from the request")
        installed = native.verify_inputs(folder / "point.vspaero", bridge.context()["ref"], angles, study.THIN)
        rows = study.labels(folder, bridge.context()["ref"], angles=installed)
        result["rows"] = rows
        result["status"] = "accepted" if all(r["accepted"] for r in rows) else "failed"
        if result["status"] != "accepted":
            result["error"] = "History stability or polar agreement check failed"
    except (OSError, ValueError, KeyError, StopIteration, subprocess.TimeoutExpired) as error:
        result["error"] = f"{type(error).__name__}: {error}"
    result["runtime_s"] = time.monotonic() - start
    for item in folder.iterdir():
        if item.is_file() and item.name not in bridge.KEEP:
            try:
                item.unlink()
            except OSError:
                pass
    save_json(receipt, result)
    return result


def trim(directory, name, section, wing_twist, *, mesh=(19, 49), targets=TARGETS, pool=None, max_steps=7, cg_shift=0.0):
    """Trim wing plus tail to each lift target with zero pitching moment about the CG."""
    folder = Path(directory) / name
    stock = tail_incidence_stock()
    shift = float(np.mean(np.subtract(wing_twist, bridge.context()["base_twist"])))
    shift -= max(0.0, -3.9 - (-1.5 - shift))
    angles = tuple(round(a - shift, 10) for a in (-1.5, 0.5, 2.5))
    settings = (stock, stock - 2.0)
    run = lambda tag, incidence, sweep: run_case(folder / tag, section, wing_twist, incidence, sweep, mesh=mesh)
    mapper = pool.map if pool else map
    sweeps = list(mapper(lambda item: run(f"sweep-i{item[0]}", item[1], angles), enumerate(settings)))
    if any(s["status"] != "accepted" for s in sweeps):  # finest meshes reject the top angle; retry a narrower sweep
        angles = tuple(round(a - 0.5 * (a - angles[0]) + 0.0, 10) for a in angles)
        angles = (angles[0], round(angles[0] + 1.5, 10), round(angles[0] + 3.0, 10))
        sweeps = list(mapper(lambda item: run(f"sweep-narrow-i{item[0]}", item[1], angles), enumerate(settings)))
    record = {"id": name, "status": "native_failed", "wing_twist_deg": list(wing_twist), "points": [],
              "stock_tail_incidence_deg": stock, "errors": [s.get("error") for s in sweeps if s.get("error")]}
    if any(s["status"] != "accepted" for s in sweeps):
        return record
    # cg_shift moves the centre of gravity aft by that fraction of the reference chord. The solver's moment
    # reference stays fixed; the moment is transferred with Cm' = Cm + CL * cg_shift (drag-arm term neglected).
    samples = [(row["conditions"][1], incidence, row["outputs"][0], row["outputs"][1],
                row["outputs"][2] + cg_shift * row["outputs"][0]) for incidence, sweep in zip(settings, sweeps)
               for row in sweep["rows"]]
    a = np.array([[1.0, alpha, incidence] for alpha, incidence, *_ in samples])
    lift = np.linalg.lstsq(a, np.array([s[2] for s in samples]), rcond=None)[0]
    moment = np.linalg.lstsq(a, np.array([s[4] for s in samples]), rcond=None)[0]
    jacobian = np.array([lift[1:], moment[1:]])
    # dCm/dCL at fixed tail setting; positive static margin means nose-down moment as lift rises.
    record["static_margin_fraction_of_reference_chord"] = float(-moment[1] / lift[1])
    record["cg_shift_fraction_of_reference_chord"] = cg_shift
    record["lift_curve_slope_per_deg"] = float(lift[1])
    record["tail_power_dcm_per_deg"] = float(moment[2])

    def solve_target(target):
        state = np.linalg.solve(jacobian, [target - lift[0], -moment[0]])
        point = {"target_cl": target, "status": "not_trimmed", "steps": 0}
        local, previous = jacobian.copy(), None
        for step in range(1, max_steps + 1):
            alpha, incidence = round(float(state[0]), 8), round(float(state[1]), 8)
            case = run(f"cl{int(round(target * 100))}-step{step}", incidence, (alpha,))
            point["steps"] = step
            if case["status"] != "accepted":
                point["error"] = case.get("error")
                return point
            cl, cdi, cm = case["rows"][0]["outputs"]
            cm = cm + cg_shift * cl
            point.update(alpha_deg=alpha, tail_incidence_deg=incidence, actual_cl=cl, cdiw=cdi, cm_residual=cm,
                         cl_residual=cl - target, receipt_path=case["path"])
            if abs(cl - target) < CL_TOLERANCE / 10 and abs(cm) < CM_TOLERANCE / 10:
                break
            residual = np.array([cl - target, cm])
            if previous is not None:  # Broyden update: learn the local slopes from the last step
                dx, dr = state - previous[0], residual - previous[1]
                if np.dot(dx, dx) > 1e-14:
                    local = local + np.outer(dr - local @ dx, dx) / np.dot(dx, dx)
            previous = (state.copy(), residual)
            state = state - np.linalg.solve(local, residual)
        ok = abs(point["cl_residual"]) < CL_TOLERANCE and abs(point["cm_residual"]) < CM_TOLERANCE
        point["within_control_limits"] = bool(ALPHA_BOUNDS[0] <= point["alpha_deg"] <= ALPHA_BOUNDS[1]
                                              and INCIDENCE_BOUNDS[0] <= point["tail_incidence_deg"] <= INCIDENCE_BOUNDS[1])
        point["status"] = "trimmed" if ok else "not_trimmed"
        return point

    record["points"] = list(mapper(solve_target, targets))
    record["status"] = "trimmed" if all(p["status"] == "trimmed" for p in record["points"]) else "not_trimmed"
    if record["status"] == "trimmed":
        record["mean_trimmed_cdiw"] = math.fsum(p["cdiw"] for p in record["points"]) / len(record["points"])
    return record
