"""Read-only bridge to the existing A-71 VSPAERO contract, extended with wing twist.

Nothing in the original Pristine_Skies_Research tree is modified. The script text
comes from the original ``vspaero_airfoil_study.script`` (same model, mesh, wake
and flight conditions as the published-reference measurement); this module only
inserts explicit ``Twist`` values for the root, kink and tip sections and does its
own readback because the original readback forbids any twist change.
"""
import math
import os
import re
import subprocess
import sys
import time
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path

import numpy as np

from .safeio import save_json

RESEARCH = Path(os.environ.get(
    "PAVANA_RESEARCH", r"C:\Users\Monish\Documents\Codex\2026-11-07\hi\outputs\Pristine_Skies_Research"))
PITCHING = Path(os.environ.get("PAVANA_PITCHING", r"D:\PAVANA-Archive\Research\PAVANA-Pitching-20261208"))
TARGETS = (0.30, 0.35, 0.40)
LIFT_TOLERANCE = 2e-5
STATIONS = ("root", "kink", "tip")
BEST_AIRFOIL_CONTROLS = (0.0075, 0.01125, 0.002, 0.002)  # measured four-control optimum (upper corner)
KEEP = ("acquire.vspscript", "section.dat", "console.log", "point.polar", "point.history", "point.vspaero",
        "point.vkey", "result.json")


@lru_cache(maxsize=1)
def codex():
    """Import the original modules without writing anything into their tree."""
    sys.dont_write_bytecode = True
    if str(RESEARCH) not in sys.path:
        sys.path.insert(0, str(RESEARCH))
    from ps import core
    core.legacy()
    from integrations import airfoil_shape_geometry as geometry
    from integrations import vspaero_airfoil_optimize_native as native
    from integrations import vspaero_airfoil_study as study
    return core, study, native, geometry


@lru_cache(maxsize=1)
def context():
    core, study, native, geometry = codex()
    wing, _ = study.wing_node(study.MODEL)
    base = study.section(study.curves(wing)[study.STATION], study.X)
    twists = tuple(float(el.attrib["Value"]) for el in wing.iter() if el.tag == "Twist" and "Value" in el.attrib)
    if len(twists) != 3:
        raise ValueError("Expected root, kink and tip twist values in the archived wing")
    return {"ref": study.references(), "base": base, "base_twist": twists,
            "model_sha256": core.digest(study.MODEL)}


def best_airfoil():
    _, _, _, geometry = codex()
    return geometry.proposal(context()["base"], BEST_AIRFOIL_CONTROLS)


DATA = Path(__file__).resolve().parents[1] / "data"


def reference_airfoil():
    """Published SuperFoil VT/DD 26246 section on the native chord grid.

    Read from the copy in ``data/`` (the exact section file the solver was given for the
    archived reference measurement), so the search does not depend on the archive drive.
    """
    _, study, _, _ = codex()
    contour = np.loadtxt(DATA / "superfoil-vt-dd-26246-native-grid.dat", skiprows=1)
    count = len(study.X)
    if contour.shape != (2 * count - 1, 2) or not np.allclose(contour[:count, 0], study.X[::-1], atol=1e-9):
        raise ValueError("Unexpected reference section layout")
    return np.stack([contour[count - 1::-1, 1], contour[count - 1:, 1]])


def section_from_dat(path):
    """Upper and lower surfaces of a coordinate file (upper trailing edge to lower trailing edge) on the native chord grid."""
    _, study, _, _ = codex()
    points = []
    for line in Path(path).read_text().splitlines():
        try:
            x, y = map(float, line.split()[:2])
        except ValueError:
            continue
        points.append((x, y))
    xy = np.array(points)
    nose = int(np.argmin(xy[:, 0]))
    upper, lower = xy[:nose + 1][::-1].copy(), xy[nose:].copy()
    if upper[len(upper) // 2, 1] < lower[len(lower) // 2, 1]:
        upper, lower = lower, upper
    x0, y0 = xy[nose]
    out = []
    for side in (upper, lower):
        s = np.sqrt(np.clip((side[:, 0] - x0) / (xy[:, 0].max() - x0), 0, 1))  # square root spacing keeps the nose round
        order = np.argsort(s, kind="stable")
        keep = np.r_[True, np.diff(s[order]) > 1e-9]
        out.append(np.interp(np.sqrt(np.asarray(study.X)), s[order][keep], (side[order, 1][keep] - y0) / (xy[:, 0].max() - x0)))
    return np.array(out)


def reference_points():
    import json
    return json.loads((DATA / "published-reference-contract-mesh.json").read_text(encoding="utf-8"))

def script(twist, angles, *, mesh=None, wake_nodes=None):
    _, study, _, _ = codex()
    code = study.script(context()["ref"], study.THIN, angles=angles, solver_threads=1,
                        mesh=mesh or study.GRID, wake_nodes=wake_nodes or study.WAKE_NODES)
    marker = f'ReadFileAirfoil(GetXSec(surf,{study.STATION}),"section.dat");Update();'
    if code.count(marker) != 1:
        raise ValueError("The original script layout changed; refusing to inject twist")
    lines = "".join(f'SetParmVal(wing,"Twist","XSec_{i}",{value:.10f});' for i, value in enumerate(twist))
    return code.replace(marker, marker + "\n" + lines + "Update();")


def _readback(folder, section, twist):
    _, study, _, _ = codex()
    wing, count = study.wing_node(folder / "wing.vsp3")
    installed = tuple(float(el.attrib["Value"]) for el in wing.iter() if el.tag == "Twist" and "Value" in el.attrib)
    if count != 1 or len(installed) != 3 or not np.allclose(installed, twist, rtol=0, atol=1e-8):
        raise ValueError(f"Installed twist {installed} differs from the request")
    original, _ = study.wing_node(study.MODEL)
    fixed = study.PLANFORM_PARAMETERS - {"Twist"}
    now = [(e.tag, float(e.attrib["Value"])) for e in wing.iter() if e.tag in fixed and "Value" in e.attrib]
    was = [(e.tag, float(e.attrib["Value"])) for e in original.iter() if e.tag in fixed and "Value" in e.attrib]
    if [k for k, _ in now] != [k for k, _ in was] or not np.allclose(
            [v for _, v in now], [v for _, v in was], rtol=0, atol=1e-9):
        raise ValueError("Planform changed besides twist")
    actual = study.section(study.curves(wing)[study.STATION], study.X)
    error = float(np.max(np.abs(actual - section)))
    if error > 2e-6:
        raise ValueError(f"Installed section differs by {error:.3g} chords")
    return {"twist_deg": list(installed), "section_error_over_chord": error,
            "max_thickness_ratio": float(np.max(actual[0] - actual[1]))}


def run_case(folder, section, twist, angles, *, mesh=None, wake_nodes=None, timeout=240, prune=True):
    """One vspscript process: fixed-angle solve(s). Reuses a matching accepted receipt."""
    core, study, native, _ = codex()
    folder = Path(folder)
    code = script(twist, angles, mesh=mesh, wake_nodes=wake_nodes)
    key = core.identity({"model": context()["model_sha256"], "section": np.asarray(section).tolist(), "script": code})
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
    result = {"id": key, "path": str(folder), "status": "failed", "rows": [],
              "requested_angles_deg": list(angles), "twist_deg": list(twist)}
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
        result["geometry_readback"] = _readback(folder, section, twist)
        installed = native.verify_inputs(folder / "point.vspaero", context()["ref"], angles, study.THIN,
                                         wake_nodes=wake_nodes or study.WAKE_NODES)
        rows = study.labels(folder, context()["ref"], angles=installed)
        for row in rows:
            row["actual_alpha_deg"] = row["conditions"][1]
        result["rows"] = rows
        if all(row["accepted"] for row in rows):
            result["status"] = "accepted"
        else:
            result["error"] = "History stability or polar agreement check failed"
    except (OSError, ValueError, KeyError, StopIteration, subprocess.TimeoutExpired) as error:
        result["error"] = f"{type(error).__name__}: {error}"
    result["runtime_s"] = time.monotonic() - start
    if prune:
        for item in folder.iterdir():
            if item.is_file() and item.name not in KEEP:
                try:
                    item.unlink()
                except OSError:
                    pass
    save_json(receipt, result)
    return result


def evaluate(directory, name, section, twist, *, mesh=None, wake_nodes=None, timeout=240, targets=TARGETS,
             bracket=(-1.0, 0.0, 1.0, 2.0, 3.0, 4.0)):
    """Matched-lift induced drag at the three contract lift points (same method as the reference)."""
    _, study, native, _ = codex()
    if not re.fullmatch(r"[a-z][a-z0-9-]{2,60}", name):
        raise ValueError("Use a lowercase case name")
    folder = Path(directory) / name
    counter = [0]

    def solve(angles):
        counter[0] += 1
        tag = "sweep" if len(angles) > 1 else "a" + f"{angles[0]:+.10f}".replace(".", "p").replace("+", "").replace("-", "m")
        return run_case(folder / tag, section, twist, tuple(angles), mesh=mesh, wake_nodes=wake_nodes, timeout=timeout)

    # A uniform twist change acts like an angle-of-attack shift, so centre the bracket on it.
    shift = round(float(np.mean(np.subtract(twist, context()["base_twist"]))), 1)
    shift -= max(0.0, -3.9 - (min(bracket) - shift))  # the solver screen rejects alpha below -4; keep even spacing
    angles = tuple(round(a - shift, 10) for a in bracket)
    sweep = solve(angles)
    record = {"id": name, "status": "native_failed", "twist_deg": list(twist), "points": [],
              "sweep": sweep["path"], "error": sweep.get("error")}
    if sweep["status"] != "accepted":
        return record
    fields = ("target_cl", "status", "actual_cl", "cl_error", "alpha_deg", "cdiw", "cmy", "receipt_path", "error")
    for target in targets:
        point = native.matched_point(target, sweep["rows"], solve)
        record["points"].append({k: point[k] for k in fields if k in point})
    matched = all(p["status"] == "matched" for p in record["points"])
    record["status"] = "matched" if matched else "not_matched"
    record["solver_processes"] = counter[0]
    return record


def score(points, reference=None):
    """Mean of per-lift-point induced-drag ratios against the published reference (lower is better)."""
    reference = reference or reference_points()
    if len(points) != len(reference) or any(p.get("status") != "matched" for p in points):
        return None
    ratios = []
    for point, ref in zip(points, reference):
        if point["target_cl"] != ref["target_cl"] or abs(point["actual_cl"] - ref["target_cl"]) > LIFT_TOLERANCE:
            return None
        ratios.append(point["cdiw"] / ref["cdiw"])
    return {"ratios": ratios, "mean_ratio": math.fsum(ratios) / len(ratios),
            "mean_improvement_percent": 100 * (1 - math.fsum(ratios) / len(ratios)),
            "improves_at_all_lift_points": all(r < 1 for r in ratios)}
