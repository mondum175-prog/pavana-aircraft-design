"""Transfer a receipt-proven isolated-wing camber change into pinned A-71 CAD."""

from contextlib import closing
from dataclasses import dataclass
from hashlib import sha256
import json
import math
from pathlib import Path
import re
import sqlite3
import subprocess
import xml.etree.ElementTree as ET

import numpy as np

from ps.core import VSP, digest, identity, read
from . import airfoil_shape_search as shape
from . import seagate_offload as storage
from .a71_dispatch import valid_campaign_intake
from .native_case_storage import DRIVE, accepted_roots


SCHEMA = "a71-installed-section-handoff-v1"
SOURCE_IDS = re.compile(r"shape-[0-9a-f]{18}")
CAMPAIGN_WORK = DRIVE / "PAVANA-Archive/Research/PAVANA-Pitching-20261208"
STATION_PARAMETERS = {"Span", "Sweep", "Dihedral", "Root_Chord", "Tip_Chord"}
PROFILE_TOLERANCE = 2e-6
THICKNESS_TOLERANCE = 4e-7
OPENVSP_SHA256 = "4387aaa1e012e0239809e29648f2b863009208b91dcebe9f49f6d107bef99639"
VSP_VERSION = "OpenVSP 3.51.1"
study = shape.study


@dataclass(frozen=True)
class Screen:
    camber: np.ndarray
    evidence: dict


def section_file(path):
    points = np.loadtxt(path, skiprows=1)
    x = study.X
    if (points.shape != (2 * len(x) - 1, 2) or not np.isfinite(points).all()
            or not np.allclose(points[:, 0], np.r_[x[::-1], x[1:]], rtol=0, atol=1e-9)):
        raise ValueError("Archived section coordinates differ from the fixed chord grid")
    upper = points[:len(x), 1][::-1]
    return np.vstack((upper, np.r_[upper[0], points[len(x):, 1]]))


def accept_screen(candidate_id, *, rehearsal=False):
    """Read and re-check native receipts without touching the running shape lane."""
    if SOURCE_IDS.fullmatch(candidate_id) is None:
        raise ValueError("Expected an expanded-search shape ID")
    pin, base, flight, drag_baseline, pitch_baseline = shape.setup(shape.original.STATE)
    db_path = (shape.STATE / "search.sqlite3").resolve()
    with closing(sqlite3.connect(db_path.as_uri() + "?mode=ro", uri=True, timeout=10)) as db:
        record = db.execute("SELECT value FROM metadata WHERE name='contract'").fetchone()
        row = db.execute(f"SELECT {shape.COORDINATE_COLUMNS}, state, result FROM trials WHERE id=?",
                         (candidate_id,)).fetchone()
    if not record or json.loads(record[0]) != pin:
        raise ValueError("Expanded-search database does not match the verified native contract")
    if not row or row[4] != "matched":
        raise ValueError(f"{candidate_id} has no completed matched-lift native evidence")
    coords = row[:4]
    result = json.loads(row[5])
    offsets = [value / shape.RESOLUTION for value in coords]
    expected_id = "shape-" + identity([shape.geometry.BASIS_VERSION, *coords])[:18]
    if (candidate_id != expected_id or result["id"] != expected_id or result["status"] != "matched"
            or result["offsets"] != offsets):
        raise ValueError("Expanded-search identity or camber controls differ from the recorded case")
    _, moment = shape.original.measured(result, pitch_baseline)
    drag = shape.training_drag_comparison(result["points"], drag_baseline)
    if moment is None or not math.isfinite(moment) or drag is None:
        raise ValueError("Expanded section is missing a comparable native result")
    eligible = bool(drag["improves_at_all_lift_points"] and moment <= shape.original.PITCH_PREFERENCE)
    if not eligible and not rehearsal:
        raise ValueError(f"{candidate_id} failed the Section-11 drag or pitching-moment screen")

    source_roots = {root / candidate_id for root in accepted_roots("shape_search")}
    camber, section_sha, receipts = verified_section(result, pin, base, flight, source_roots)
    return Screen(camber, {
        "candidate_id": candidate_id, "candidate_controls": offsets, "eligible": eligible,
        "scope": "Three-point isolated-wing screen and original-wing pitching-moment preference",
        "rehearsal_only": rehearsal, "native_receipts": receipts, "source_section_sha256": section_sha,
        "isolated_stock_cad_sha256": pin["legacy_contract"]["lineage"]["model_sha256"],
        "screen_contract_sha256": identity(pin), "matched_drag_comparison": drag,
        "pitch_reference_id": pitch_baseline["id"], "max_extra_abs_cmy": moment,
        "pitch_preference_limit": shape.original.PITCH_PREFERENCE,
    })


def accept_campaign_intake(candidate_id, intake):
    """Recheck a matched section nominated for aircraft trim under the approved v2 policy."""
    if not valid_campaign_intake(intake) or intake["candidate_id"] != candidate_id:
        raise ValueError("Aircraft intake must name the exact nominated campaign candidate")
    if storage.WindowsFiles().volume(DRIVE).casefold() != storage.SEAGATE_VOLUME.casefold():
        raise ValueError("The registered Seagate is required to check the campaign receipt")
    receipts_dir = storage.ensure_tree(DRIVE, CAMPAIGN_WORK / "case-results")
    path = Path(intake["receipt_path"])
    if path.parent != receipts_dir or not re.fullmatch(fr"{candidate_id}(?:-attempt-\d+)?\.json", path.name):
        raise ValueError("Aircraft intake receipt is outside the exact campaign case record")
    storage.ordinary(path)
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != intake["receipt_sha256"]:
        raise ValueError("Aircraft intake receipt differs from its registered hash")
    recorded = json.loads(raw)
    evidence = recorded["metadata"]
    result = recorded["result"]["measured"]
    if (recorded["id"] != candidate_id or evidence["scope"] != "native_isolated_wing"
            or evidence["candidate_sha256"] != intake["section_sha256"]
            or result["id"] != candidate_id or result["status"] != "matched"):
        raise ValueError("Aircraft intake receipt does not bind one matched source section")

    pin, base, flight, drag_baseline, pitch_baseline = shape.setup(shape.original.STATE)
    points = result["points"]
    if reference_sha := intake.get("drag_reference_sha256"):
        from .published_airfoil_reference import load_reference

        drag_baseline = load_reference(CAMPAIGN_WORK, pin)
        if drag_baseline["reference_sha256"] != reference_sha:
            raise ValueError("Aircraft intake names a different published drag reference")
    if not all(math.isfinite(point[key]) for point in points for key in ("actual_cl", "cdiw", "cmy", "alpha_deg")):
        raise ValueError("Aircraft intake requires finite native aerodynamic results")
    _, moment = shape.original.measured(result, pitch_baseline)
    drag = shape.training_drag_comparison(points, drag_baseline)
    if moment is None or not math.isfinite(moment) or drag is None:
        raise ValueError("Aircraft intake requires all comparable matched-lift points")
    root = storage.ensure_tree(DRIVE, CAMPAIGN_WORK / "native" / candidate_id).resolve()
    camber, section_sha, receipts = verified_section(result, pin, base, flight, {root})
    if section_sha != intake["section_sha256"]:
        raise ValueError("Nominated section differs from the verified native geometry")
    return Screen(camber, {
        "candidate_id": candidate_id, "candidate_controls": result["offsets"],
        "scope": "Matched isolated-wing evidence for a full-CAD trim diagnostic",
        "rehearsal_only": False, "native_receipts": receipts, "source_section_sha256": section_sha,
        "isolated_stock_cad_sha256": pin["legacy_contract"]["lineage"]["model_sha256"],
        "screen_contract_sha256": identity(pin), "matched_drag_comparison": drag,
        "pitch_reference_id": pitch_baseline["id"], "max_extra_abs_cmy": moment,
        "pitch_preference_limit": None, "aircraft_intake_receipt_sha256": intake["receipt_sha256"],
        "aircraft_benchmark_verified": False,
    })


def verified_section(result, pin, base, flight, source_roots):
    offsets = result["offsets"]
    proposal = shape.geometry.proposal(base, offsets)
    receipts = []
    for point in result["points"]:
        folder = Path(point["receipt_path"]).resolve()
        if folder.parent.parent not in source_roots or not folder.name.startswith("attempt-"):
            raise ValueError("A native receipt points outside the exact expanded candidate")
        shape.original.verify_receipt(point)
        receipt_path = folder / "result.json"
        receipt = read(receipt_path)
        angles = [point["alpha_deg"]]
        script = study.script(flight, study.THIN, angles=angles, solver_threads=receipt["solver_threads"])
        expected_case = identity({**pin["legacy_contract"]["lineage"], "section": proposal.tolist(), "script": script})
        native_row, = receipt["rows"]
        conditions = [flight["MachStart"], angles[0], flight["ReCref"]]
        if (receipt["id"] != expected_case or folder.parent.name != expected_case[:20]
                or Path(receipt["path"]).resolve() != folder or receipt["requested_angles_deg"] != angles
                or len(native_row["conditions"]) != len(conditions)
                or not np.allclose(native_row["conditions"], conditions, rtol=1e-13, atol=1e-12)
                or native_row["accepted"] is not True or native_row["history_polar_agree"] is not True
                or (folder / "acquire.vspscript").read_text(encoding="utf-8") != script):
            raise ValueError("Native solver receipt does not bind the expected shape, script and flight condition")
        shape.native.verify_inputs(folder / "point.vspaero", flight, angles, study.THIN)
        study.geometry_readback(folder, proposal, study.THIN)
        receipts.append({"case_id": expected_case, "target_cl": point["target_cl"], "path": str(folder),
                         "result_sha256": digest(receipt_path), "files": receipt["files"]})
    if len({item["case_id"] for item in receipts}) != len(shape.native.TARGETS):
        raise ValueError("Distinct matched-lift solver receipts are required")
    hashes = {item["files"]["section.dat"] for item in receipts}
    if len(hashes) != 1:
        raise ValueError("The accepted three-point screen did not test a single CAD section")
    source = Path(receipts[0]["path"]) / "section.dat"
    actual = section_file(source)
    if (digest(source) not in hashes or not np.allclose(actual, proposal, rtol=0, atol=1e-9)
            or not np.allclose(actual[0] - actual[1], base[0] - base[1], rtol=0, atol=THICKNESS_TOLERANCE)):
        raise ValueError("The native section file does not preserve the expected camber-only change")
    return np.mean(actual - base, axis=0), hashes.pop(), receipts


def numbered(wing, index):
    sections = wing.findall("./WingGeom/XSecSurf/XSec")
    curves = study.curves(wing)
    if len(sections) != len(curves) or len(curves) != 3 or index != 1:
        raise ValueError("The explicit main-wing file-airfoil station is missing")
    return curves[index]


def parameters(node, *, except_nodes=(), names=None):
    excluded = set(except_nodes)
    return [(child.tag, float(child.attrib["Value"])) for child in node.iter()
            if "Value" in child.attrib and child not in excluded and (names is None or child.tag in names)]


def same_parameters(before, after, *, tolerance=1e-10):
    return len(before) == len(after) and all(
        a == b and math.isclose(x, y, abs_tol=tolerance, rel_tol=1e-12)
        for (a, x), (b, y) in zip(before, after, strict=True)
    )


def assembly(path):
    geoms = ET.parse(path).getroot().findall("./Vehicle/Geom")
    by_name = {geom.findtext("ParmContainer/Name"): geom for geom in geoms}
    if len(geoms) != len(by_name) or len(geoms) < 2 or study.WING not in by_name or None in by_name:
        raise ValueError("Expected all unique full-aircraft components in the native CAD")
    return by_name


def wing_inputs(wing):
    # These measurements are recalculated after a camber edit, including the
    # sections' trailing-edge surface angles and the overall wing envelope.
    outputs = list(wing.find("ParmContainer/BBox"))
    outputs.extend(wing.find(f"ParmContainer/WingGeom/{name}") for name in ("CurvedArea", "MAC"))
    for section in wing.findall("./WingGeom/XSecSurf/XSec"):
        outputs.extend(section.find(f"ParmContainer/XSec/{name}") for name in
                       ("InTEDihedral", "InTESweep", "OutTEDihedral", "OutTESweep"))
    # OpenVSP also recomputes the normalized source thickness convention; its
    # effective installed gap is compared directly at every chord sample.
    curve = numbered(wing, study.STATION)
    accounted = {"Area", "BaseThickChord", "HWRatio", "ThickChord"}
    outputs.extend(field for field in curve.iter() if field.tag in accounted)
    return parameters(wing, except_nodes=outputs)


def readback(path, parent, expected, thickness):
    actual = assembly(path)
    if actual.keys() != parent.keys():
        raise ValueError("Native reopen changed the complete component inventory")
    memberships = {}
    for name, node in actual.items():
        baseline = parent[name]
        memberships[name] = node.findtext("Geom/Set_List").split()
        if memberships[name] != baseline.findtext("Geom/Set_List").split():
            raise ValueError(f"Native reopen changed the geometry sets for {name}")
        if name != study.WING:
            if ET.tostring(baseline) != ET.tostring(node):
                raise ValueError(f"Native reopen changed the complete geometry of {name}")
            continue
        if not same_parameters(wing_inputs(baseline), wing_inputs(node)):
            raise ValueError("Native reopen changed inputs outside the allowed installed airfoil profile")
        for index, (left, right) in enumerate(zip(study.curves(baseline), study.curves(node), strict=True)):
            if index != study.STATION and not np.allclose(study.section(left, study.X), study.section(right, study.X),
                                                          rtol=0, atol=1e-10):
                raise ValueError("Native reopen changed an untouched wing section")
    target_curve = numbered(actual[study.WING], study.STATION)
    section = study.section(target_curve, study.X)
    profile_error = float(np.max(np.abs(section - expected)))
    gap_error = float(np.max(np.abs(section[0] - section[1] - thickness)))
    if profile_error > PROFILE_TOLERANCE or gap_error > THICKNESS_TOLERANCE:
        raise ValueError(f"Native section readback missed its profile ({profile_error:.3g}) or thickness ({gap_error:.3g})")
    return {"components": sorted(actual), "geometry_set_memberships": memberships,
            "interior_station": study.STATION,
            "max_profile_error_over_chord": profile_error, "max_thickness_error_over_chord": gap_error,
            "openvsp_normalized_thick_chord": float(target_curve.find("ParmContainer/XSecCurve/ThickChord").attrib["Value"]),
            "max_thickness_ratio": float(np.max(section[0] - section[1]))}


def native_geometry(directory, script, code, token, component_count):
    exe = VSP / "vspscript.exe"
    if digest(exe) != OPENVSP_SHA256:
        raise ValueError("The installed OpenVSP geometry executable differs from the frozen CAD build")
    driver = directory / script
    driver.write_text(code, encoding="utf-8", newline="\n")
    process = subprocess.run([str(exe), "-script", driver.name], cwd=directory, timeout=120,
                             capture_output=True, text=True, encoding="utf-8", errors="replace",
                             creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    log = directory / driver.with_suffix(".log").name
    output = process.stdout + process.stderr
    log.write_text(output, encoding="utf-8", newline="\n")
    lines = {line.strip() for line in output.splitlines()}
    if (process.returncode not in (0, 1) or f"COMPONENTS {component_count}" not in lines
            or f"VERSION {VSP_VERSION}" not in lines or token not in lines or "HANDOFF_ERROR" in output):
        raise ValueError(f"Native OpenVSP geometry step failed. See {log}")
    return {driver.name: digest(driver), log.name: digest(log)}


def vsp_path(path):
    return json.dumps(path.as_posix(), ensure_ascii=False)


def build(parent_path, directory, screen):
    """Run two geometry-only OpenVSP processes and verify each written model."""
    parent = assembly(parent_path)
    wing = parent[study.WING]
    isolated, _ = study.wing_node(study.MODEL)
    if not same_parameters(parameters(isolated, names=STATION_PARAMETERS),
                           parameters(wing, names=STATION_PARAMETERS)):
        raise ValueError("The archived wing and installed main wing do not share the same explicit station map")
    curve = numbered(wing, study.STATION)
    installed = study.section(curve, study.X)
    expected = installed + screen.camber[None, :]
    thickness = installed[0] - installed[1]
    directory.mkdir(parents=True, exist_ok=True)
    cad = directory / "aircraft.vsp3"
    reopened = directory / "reopened.vsp3"
    section = directory / "installed_section.dat"
    np.savetxt(section, np.column_stack((np.r_[study.X[::-1], study.X[1:]],
                                        np.r_[expected[0, ::-1], expected[1, 1:]])),
               fmt="%.10f", header="A-71 installed interior airfoil", comments="")
    setup = """void report() {
    Print("VERSION " + GetVSPVersion());
    array<string>@ all = FindGeoms();
    Print("COMPONENTS " + all.length());
    while (GetNumTotalErrors() > 0) {
        ErrorObj err = PopLastError(); Print("HANDOFF_ERROR " + err.GetErrorString());
    }
}
"""
    install = setup + f'''void main() {{
    ReadVSPFile({vsp_path(parent_path)}); Update();
    string wing = FindGeom("{study.WING}", 0);
    string surf = GetXSecSurf(wing, 0);
    if (GetNumXSec(surf) != 3) {{ Print("HANDOFF_ERROR missing installed station"); return; }}
    ReadFileAirfoil(GetXSec(surf, {study.STATION}), {vsp_path(section)}); Update();
    double installed_tc = GetParmVal(wing, "BaseThickChord", "XSecCurve_{study.STATION}");
    SetParmVal(wing, "ThickChord", "XSecCurve_{study.STATION}", installed_tc); Update();
    WriteVSPFile({vsp_path(cad)}, SET_ALL);
    report(); Print("HANDOFF_BUILD_OK");
}}
'''
    reopen = setup + f'''void main() {{
    ReadVSPFile({vsp_path(cad)}); Update();
    WriteVSPFile({vsp_path(reopened)}, SET_ALL);
    report(); Print("HANDOFF_REOPEN_OK");
}}
'''
    files = native_geometry(directory, "build.vspscript", install, "HANDOFF_BUILD_OK", len(parent))
    readback(cad, parent, expected, thickness)
    files.update(native_geometry(directory, "reopen.vspscript", reopen, "HANDOFF_REOPEN_OK", len(parent)))
    observations = readback(reopened, parent, expected, thickness)
    observations["parent_max_thickness_ratio"] = float(np.max(thickness))
    files.update({path.name: digest(path) for path in (cad, reopened, section)})
    return cad, {"schema": SCHEMA, "parent_aircraft_cad_sha256": digest(parent_path), "screen": screen.evidence,
                 "derived_cad": str(cad), "derived_cad_sha256": files[cad.name], "files": files,
                 "native_readback": observations, "parent_aircraft_claims_transferred": False,
                 "native_openvsp_sha256": OPENVSP_SHA256,
                 "scope": "One installed camber profile and complete native CAD reopen. Aerodynamics, mission and installed engine evidence require separate re-evaluation."}
