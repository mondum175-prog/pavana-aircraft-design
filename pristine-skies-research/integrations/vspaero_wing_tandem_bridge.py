"""Replay isolated A-71 wing labels and sample the paired native OpenVSP surface."""

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time

import numpy as np

from ps.core import VSP, digest, identity, legacy, read, save
from . import vspaero_airfoil_optimize_native as direct
from . import vspaero_airfoil_study as study


OUTPUT = study.WORK / "airfoil_tandem/wing_tandem_bridge"
STATIONS = np.linspace(.25, .75, 9)
CHORD_PARAMETERS = (1 - np.cos(np.linspace(0, np.pi, 33))) / 2
POINT_SHAPE = (len(STATIONS), 2, len(CHORD_PARAMETERS), 3)
NATIVE_VERSION = "OpenVSP 3.51.1"
TARGET_NAMES = ("cl", "cdiw", "cmy")
CONDITION_NAMES = ("mach", "alpha_deg", "reynolds")
COEFFICIENTS = dict(zip(TARGET_NAMES, study.OUTPUT_KEYS, strict=True))
SPANWISE_TRIALS = {
    "baseline": ((0., 0.), (0., 0.), (0., 0.)),
    "root-forward": ((.0015, 0.), (0., 0.), (0., 0.)),
    "tip-aft": ((0., 0.), (0., 0.), (0., -.0015)),
    "root-and-tip": ((.0015, 0.), (0., 0.), (0., -.0015)),
}
SPANWISE_STATIONS = ("root", "kink", "tip")
SPANWISE_BASIS = ("fore", "aft")
SPANWISE_OFFSET_LIMIT = .0015
INTERACTION_OFFSETS = (
    (.00075, .00040, -.00075, .00040, 0., 0.),
    (-.00075, -.00040, 0., 0., .00075, -.00040),
    (0., 0., .00075, -.00040, -.00075, .00040),
    (.00050, -.00050, -.00050, -.00050, .00050, .00050),
)


def verified_case(folder, receipt, reference, angles, proposal):
    """Verify replay checksums, native settings, installed shapes and force values."""
    files = receipt["files"]
    for name in direct.REPLAY_ARTIFACTS:
        if digest(folder / name) != files[name]:
            raise ValueError(f"Native replay file changed at {folder / name}")
    console = (folder / "console.log").read_text(errors="replace")
    if receipt["exit_code"] != 0 or NATIVE_VERSION not in console or any(
        error in console for error in ("ERR:", "API_ERROR:")
    ):
        raise ValueError(f"Native run did not complete cleanly at {folder}")
    _, readback = study.geometry_readback(folder, proposal, study.THIN)
    inputs = direct.verify_inputs(folder / "point.vspaero", reference, angles, study.THIN)
    rows = study.labels(folder, reference, angles=inputs)
    if not all(row["accepted"] for row in rows):
        raise ValueError(f"Native numerical screen rejected {folder}")
    model = folder / "wing.vsp3"
    wing, _ = study.wing_node(model)
    shapes = np.stack([study.section(curve, study.X) for curve in study.curves(wing)])
    if shapes.shape != (3, 2, len(study.X)) or not np.isfinite(shapes).all():
        raise ValueError(f"Native sections changed unexpectedly at {model}")
    return {
        "path": model,
        "model_sha256": files["wing.vsp3"],
        "section_fingerprint": shape_id(shapes, study.planform(wing)),
        "geometric_readback": readback,
        "rows": rows,
        "evidence": {name: files[name] for name in direct.REPLAY_ARTIFACTS},
    }


def shape_id(shapes, planform):
    return identity({
        "sections": np.round(shapes, 8).tolist(),
        "planform": [(key, round(value, 8)) for key, value in planform],
    })


def geometry_group(lineage, offsets):
    """Group a physical section proposal across repeats, sweeps and lift targets."""
    return identity({
        "parent": lineage,
        "offsets_over_chord": [round(float(value), 12) or 0. for value in offsets],
        "cohort": "a71-isolated-thin-wing-camber",
    })


def verified_toolchain(receipt):
    for executable, key in (("vspscript.exe", "vspscript_sha256"), ("vspaero.exe", "vspaero_sha256")):
        if digest(VSP / executable) != receipt[key]:
            raise ValueError(f"Archived solver toolchain differs from current {executable}")


def fixed_alpha_cases(manifest_path, reference, base, lineage):
    manifest = read(manifest_path)
    verified_toolchain(manifest)
    if (
        manifest["model_sha256"] != lineage
        or manifest["reference"] != reference
        or manifest["mesh"] != list(study.GRID)
        or manifest["alpha_deg"] != list(study.ANGLES)
    ):
        raise ValueError("Fixed-angle manifest changes the archived geometry or conditions")
    for attempt in manifest["attempts"]:
        if attempt["status"] != "accepted":
            continue
        folder = manifest_path.parent / f"s{attempt['ordinal']:02d}"
        if digest(folder / "result.json") != attempt["files"]["result.json"]:
            raise ValueError(f"Acquisition receipt changed at {folder}")
        offsets = tuple(attempt[key] for key in direct.PARAMETERS)
        installed = verified_case(
            folder, attempt, reference, study.ANGLES, study.perturb(base, *offsets, study.THIN)
        )
        yield geometry_group(lineage, offsets), attempt["id"], offsets, installed, None


def direct_cases(summary_path, reference, base, lineage):
    summary = read(summary_path)
    verified_toolchain(summary["lineage"])
    if (
        summary["lineage"]["model_sha256"] != lineage
        or summary["reference"] != reference
        or summary["mesh"] != list(study.GRID)
        or summary["targets_cl"] != list(direct.TARGETS)
        or summary["lift_tolerance"] != direct.LIFT_TOLERANCE
    ):
        raise ValueError("Direct-case summary changes the archived geometry, conditions or target lift")
    for candidate in (summary["baseline"], *summary["candidates"]):
        if candidate["status"] != "matched":
            continue
        offsets = tuple(candidate[key] for key in direct.PARAMETERS)
        group = geometry_group(lineage, offsets)
        proposal = study.perturb(base, *offsets, study.THIN)
        points = candidate["matched_points"]
        if [point["target_cl"] for point in points] != list(direct.TARGETS):
            raise ValueError(f"Incorrect targets for {candidate['id']}")
        for point in points:
            target = point["target_cl"]
            attempt = point["attempts"][-1]
            folder = (summary_path.parent / candidate["id"] / attempt["id"][:20]
                      / Path(attempt["path"]).name).resolve()
            if not folder.is_relative_to(summary_path.parent.resolve()):
                raise ValueError("Native attempt escaped the archived cases")
            if read(folder / "result.json") != attempt or point["status"] != "matched":
                raise ValueError(f"Direct-case receipt disagrees with its summary at {folder}")
            installed = verified_case(folder, attempt, reference, [point["alpha_deg"]], proposal)
            row, = installed["rows"]
            if abs(row["outputs"][0] - target) > direct.LIFT_TOLERANCE or not np.allclose(
                row["outputs"], [point["actual_cl"], point["cdiw"], point["cmy"]], rtol=0, atol=1e-12
            ):
                raise ValueError(f"Native force history disagrees with the archived matched point at {folder}")
            yield group, attempt["id"], offsets, installed, target


def surface_script(models):
    """Use the native loft between the root, kink and tip of the starboard wing."""
    stations = ",".join(format(value, ".17g") for value in STATIONS)
    chord = ",".join(format(value, ".17g") for value in CHORD_PARAMETERS)
    lines = [
        'void wing_surface(string model, int index){ClearVSPModel();ReadVSPFile(model);Update();',
        'array<string>@ geoms=FindGeoms();string wing="";int found=0;',
        f'for(uint i=0;i<geoms.length();i++){{if(GetGeomName(geoms[i])=="{study.WING}")'
        '{wing=geoms[i];found++;}}',
        'if(found!=1){Print("ERR: main wing does not resolve uniquely");return;}',
        f'array<double> span={{{stations}}};array<double> chord={{{chord}}};',
        'Print("MODEL "+index);',
        'for(uint i=0;i<span.length();i++){for(int side=0;side<2;side++){',
        'for(uint j=0;j<chord.length();j++){',
        'double w=.5+(side==0?.5:-.5)*chord[j];',
        'vec3d p=CompPnt01(wing,0,span[i],w);',
        'Print("XYZ "+formatFloat(p.x(),"",0,14)+" "+'
        'formatFloat(p.y(),"",0,14)+" "+formatFloat(p.z(),"",0,14));',
        '}}}}',
        'void main(){Print("VERSION "+GetVSPVersion());',
    ]
    lines.extend(
        f'wing_surface({json.dumps(path.resolve().as_posix())},{index});'
        for index, path in enumerate(models)
    )
    return "\n".join([*lines, study.FOOTER])


def sample_native(models):
    """Sample full-thickness CAD using one geometry-only OpenVSP process."""
    code = surface_script(models)
    with TemporaryDirectory(prefix="pavana-wing-surface-") as directory:
        driver = Path(directory) / "wing_surface.vspscript"
        driver.write_text(code, encoding="utf-8")
        result = subprocess.run(
            [str(VSP / "vspscript.exe"), "-script", driver.name],
            cwd=directory, text=True, capture_output=True, timeout=75, check=True,
            env={**os.environ, "OMP_NUM_THREADS": "1"}, creationflags=subprocess.CREATE_NO_WINDOW,
        )
    if NATIVE_VERSION not in result.stdout or any(
        error in result.stdout for error in ("ERR:", "API_ERROR:")
    ):
        raise ValueError(f"Native wing sampling failed: {result.stdout[:1000]} {result.stderr[:1000]}")
    shapes = []
    points = []
    for line in result.stdout.splitlines():
        fields = line.split()
        if fields and fields[0] == "MODEL":
            if points:
                shapes.append(np.asarray(points, dtype=np.float64).reshape(POINT_SHAPE))
            if int(fields[1]) != len(shapes):
                raise ValueError("Native CAD sampling skipped or reordered a wing")
            points = []
        elif fields and fields[0] == "XYZ":
            points.append(tuple(map(float, fields[1:])))
    if points:
        shapes.append(np.asarray(points, dtype=np.float64).reshape(POINT_SHAPE))
    xyz = np.array(shapes)
    if xyz.shape != (len(models), *POINT_SHAPE) or not np.isfinite(xyz).all():
        raise ValueError("Incomplete or nonfinite native surface sample")
    if (
        not np.all(np.diff(xyz[:, :, :, 0, 1], axis=1) > 0)
        or not np.allclose(xyz[:, :, 0, 0], xyz[:, :, 1, 0], rtol=0, atol=1e-10)
        or not np.all(xyz[:, :, 0, 16, 2] > xyz[:, :, 1, 16, 2])
    ):
        raise ValueError("Surface indices fail root-to-tip, common leading-edge or upper-side checks")
    return xyz


def save_dataset(path, cases, reference, source, sha, *, fresh_solves=0):
    unique = {}
    case_geometry, conditions, targets, ids, evidence = [], [], [], [], []
    for group, case, offsets, installed, target in cases:
        index = len(unique)
        previous = unique.setdefault(group, (index, installed, offsets))
        if previous[1]["section_fingerprint"] != installed["section_fingerprint"]:
            raise ValueError("Native CAD changed across repeated evaluations of one geometry")
        for row in installed["rows"]:
            case_geometry.append(previous[0])
            conditions.append(row["conditions"] + ([] if target is None else [target]))
            targets.append(row["outputs"])
            ids.append(f"{case}#{row['conditions'][1]:.10f}")
            evidence.append({
                "native_case_id": case,
                "source_directory": str(installed["path"].parent),
                "source_hashes": installed["evidence"],
            })
    if not unique:
        raise ValueError("No accepted native cases can be exported")
    geometry = list(unique.values())
    xyz = sample_native([model["path"] for _, model, _ in geometry])
    layout_identity = [model["section_fingerprint"] for _, model, _ in geometry]
    shape_index = {}
    groups = [shape_index.setdefault(fingerprint, group)
              for group, fingerprint in zip(unique, layout_identity, strict=True)]
    is_matched = len(conditions[0]) == 4
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="polar-archive-", dir=path.parent) as directory:
        staging = Path(directory) / path.name
        np.savez_compressed(
            staging, geometry=xyz, case_geometry=np.asarray(case_geometry),
            conditions=np.asarray(conditions), targets=np.asarray(targets),
            condition_names=(*CONDITION_NAMES, "target_cl") if is_matched else CONDITION_NAMES,
            target_names=TARGET_NAMES, groups=np.asarray(groups), case_ids=np.asarray(ids),
            geometry_ids=np.asarray(layout_identity),
            geometry_sha256=[model["model_sha256"] for _, model, _ in geometry],
            offsets_over_chord=[offsets for _, _, offsets in geometry],
        )
        os.replace(staging, path)
    metadata = {
        "schema": "pavana-vspaero-wing-tandem-v1",
        "archive": str(path),
        "archive_sha256": digest(path),
        "archive_source": str(source),
        "archive_source_sha256": sha,
        "geometry_shapes": len(xyz),
        "unique_geometry_groups": len(set(groups)),
        "solver_rows": len(targets),
        "geometry_dimensions": list(xyz.shape),
        "case_grouping": "Grouping is local to each archive. Compare geometry_ids across archives.",
        "geometry_scope": (
            "A-71 main wing with fixed planform and independently configurable root, kink and tip camber"
            if len(geometry[0][2]) == 6 else
            "A-71 main wing with fixed planform, varied interior camber, fixed root and tip profiles"
        ),
        "geometry_axes_units": "Global OpenVSP X aft, Y starboard, Z up, metres",
        "geometry_sampling": (
            "Native CompPnt01 starboard semispan, root to tip, upper then lower, LE to TE. "
            "Equal surface parameters generally give different upper/lower X and Y."
        ),
        "geometry_model_vs_solver_surface": "Full-thickness native CAD input. The native thin solver uses its camber surface.",
        "span_native_u": STATIONS.tolist(),
        "chord_parameter": CHORD_PARAMETERS.tolist(),
        "fit_scope": "Induced-drag screening for a fixed-geometry family at the archived single Mach and Reynolds number",
        "drag_quantity": "CDiw is induced drag. Viscous total drag and aircraft trim or fuel are unavailable.",
        "native_coefficient_names": COEFFICIENTS,
        "reference_si": reference,
        "solver": NATIVE_VERSION,
        "vspscript_sha256": digest(VSP / "vspscript.exe"),
        "vspaero_sha256": digest(VSP / "vspaero.exe"),
        "mesh_span_chord": list(study.GRID),
        "mesh_convergence_verified": False,
        "wake_nodes": study.WAKE_NODES,
        "wake_iterations": study.THIN.wake_iterations,
        "wake_relaxation": study.THIN.wake_relaxation,
        "lift_target_tolerance": direct.LIFT_TOLERANCE if is_matched else None,
        "native_geometry_only_processes": 1,
        "new_vspaero_solves": fresh_solves,
        "geometry": [{
            "source_model": str(model["path"]),
            "source_model_sha256": model["model_sha256"],
            "geometry_id": model["section_fingerprint"],
            "native_geometry_readback": model["geometric_readback"],
        } for _, model, _ in geometry],
        "cases": evidence,
    }
    save(path.with_suffix(".json"), metadata)
    return {key: metadata[key] for key in (
        "archive", "archive_sha256", "geometry_shapes", "unique_geometry_groups", "solver_rows"
    )}


def build(output):
    legacy()
    reference = study.references()
    lineage = digest(study.MODEL)
    wing, _ = study.wing_node(study.MODEL)
    base = study.section(study.curves(wing)[study.STATION], study.X)
    original = study.THIN.directory / "manifest.json"
    matched = direct.OUTPUT / "summary.json"
    records = []
    for name, source, reader in (
        ("a71_fixed_alpha", original, fixed_alpha_cases),
        ("a71_matched_lift", matched, direct_cases),
    ):
        scope = list(reader(source, reference, base, lineage))
        records.append(save_dataset(output / f"{name}.npz", scope, reference, source, digest(source)))
    return records


def verified_spanwise_model(folder, proposal):
    """Read back all installed sections, planform and the solver's thin-surface keys."""
    model = folder / "wing.vsp3"
    original, _ = study.wing_node(study.MODEL)
    wing, count = study.wing_node(model)
    planform = study.planform(wing)
    baseline = study.planform(original)
    if (count != 1 or [key for key, _ in planform] != [key for key, _ in baseline]
            or not np.allclose([value for _, value in planform], [value for _, value in baseline],
                               rtol=0, atol=1e-9)):
        raise ValueError("Fresh prototype changed the fixed planform or component count")
    actual = np.stack([study.section(curve, study.X) for curve in study.curves(wing)])
    base = np.stack([study.section(curve, study.X) for curve in study.curves(original)])
    if actual.shape != proposal.shape or not np.isfinite(actual).all():
        raise ValueError("Fresh prototype must contain exactly three valid sections")
    error = np.max(np.abs(actual - proposal), axis=(1, 2))
    thickness_error = np.max(np.abs(np.diff(actual - base, axis=1)), axis=(1, 2))
    if np.max(error) > 2e-6 or np.max(thickness_error) > 4e-7:
        raise ValueError(f"Fresh prototype CAD readback failed with max section errors {error}")
    lines = (folder / "point.vkey").read_text(encoding="utf-8").splitlines()
    start, = [i for i, line in enumerate(lines) if line.startswith("# part#,geom#,surf#,gname,gid,thick,plate,")]
    halves = [line.split(",") for line in lines[start + 1:start + 3]]
    if (lines[start + 3].strip() or {part[2] for part in halves} != {"0", "1"}
            or len({part[4] for part in halves}) != 1
            or any(part[3] != study.WING + "_C" or part[5:7] != ["0", "3"] for part in halves)):
        raise ValueError("Fresh prototype requires matching thin-surface keys for both wing halves")
    return shape_id(actual, planform), {
        "changed_camber_over_chord_by_station": np.max(np.abs((actual - base).mean(axis=1)), axis=1).tolist(),
        "thickness_error_over_chord_by_station": thickness_error.tolist(),
        "readback_error_over_chord_by_station": error.tolist(),
    }


def spanwise_proposal(base, offsets):
    return np.stack([
        study.perturb(profile, *offset, study.THIN) for profile, offset in zip(base, offsets, strict=True)
    ])


def solve_spanwise(folder, offsets, base, angles, reference, *, mesh=study.GRID,
                   wake_nodes=study.WAKE_NODES, timeout_s=180):
    """Run one one-thread native process in its own new folder."""
    from runner import stop_tree

    folder.mkdir()
    proposal = spanwise_proposal(base, offsets)
    code = study.script(reference, study.THIN, angles=angles, solver_threads=1,
                        mesh=mesh, wake_nodes=wake_nodes)
    insert_at = 'array<string>@ ids=GetGeomParmIDs(wing);'
    if code.count(insert_at) != 1:
        raise ValueError("Expected one section-install hook in the native driver")
    additional = []
    section_files = []
    for station, (profile, offset) in enumerate(zip(proposal, offsets, strict=True)):
        if station != study.STATION and offset == (0., 0.):
            continue
        filename = "section.dat" if station == study.STATION else f"section-{station}.dat"
        points = np.column_stack((np.r_[study.X[::-1], study.X[1:]], np.r_[profile[0, ::-1], profile[1, 1:]]))
        np.savetxt(folder / filename, points, fmt="%.10f", header=f"A-71 station {station}", comments="")
        section_files.append(filename)
        if station != study.STATION:
            additional.extend([
                f'ReadFileAirfoil(GetXSec(surf,{station}),"{filename}");Update();',
                f'SetParmVal(wing,"ThickChord","XSecCurve_{station}",'
                f'GetParmVal(wing,"BaseThickChord","XSecCurve_{station}"));Update();',
            ])
    code = code.replace(insert_at, "\n".join([*additional, insert_at]))
    driver = folder / "acquire.vspscript"
    driver.write_text(code, encoding="utf-8")
    receipt = {"status": "failed", "rows": [], "path": str(folder),
               "id": identity({"driver": digest(driver),
                               "sections": {name: digest(folder / name) for name in section_files}})}
    started = time.monotonic()
    try:
        with (folder / "console.log").open("wb") as log:
            process = subprocess.Popen(
                [str(VSP / "vspscript.exe"), "-script", driver.name], cwd=folder,
                stdout=log, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW,
                env={**os.environ, "OMP_NUM_THREADS": "1"},
            )
            try:
                receipt["exit_code"] = process.wait(timeout=timeout_s)
            except (subprocess.TimeoutExpired, KeyboardInterrupt):
                stop_tree(process)
                raise
        console = (folder / "console.log").read_text(errors="replace")
        if receipt["exit_code"] != 0 or NATIVE_VERSION not in console or any(
            error in console for error in ("ERR:", "API_ERROR:")
        ):
            raise ValueError("OpenVSP/VSPAERO did not complete cleanly")
        fingerprint, readback = verified_spanwise_model(folder, proposal)
        inputs = direct.verify_inputs(folder / "point.vspaero", reference, angles, study.THIN,
                                     wake_nodes=wake_nodes)
        rows = study.labels(folder, reference, angles=inputs)
        if not all(row["accepted"] for row in rows):
            raise ValueError("Fresh VSPAERO run failed its numerical history or polar agreement check")
        for row, native in zip(rows, study.polar_rows(folder / "point.polar"), strict=True):
            row["actual_alpha_deg"] = native["AoA"]
        receipt.update(status="accepted", rows=rows, section_fingerprint=fingerprint, geometry_readback=readback)
    except (OSError, ValueError, KeyError, StopIteration, subprocess.TimeoutExpired) as error:
        receipt["error"] = str(error)
    receipt["runtime_s"] = time.monotonic() - started
    all_files = set(direct.REPLAY_ARTIFACTS) | set(section_files)
    receipt["files"] = {name: digest(folder / name) for name in sorted(all_files) if (folder / name).is_file()}
    save(folder / "result.json", receipt)
    return receipt


def fresh_spanwise(output, selected):
    """Evaluate explicit section proposals at the same fixed lift in one sequential lane."""
    legacy()
    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    wing, _ = study.wing_node(study.MODEL)
    base = np.stack([study.section(curve, study.X) for curve in study.curves(wing)])
    reference = study.references()
    lineage = digest(study.MODEL)
    candidates, archive = {}, []
    for name in ("baseline", *selected):
        folder = output / name
        folder.mkdir()
        offsets = SPANWISE_TRIALS[name]
        calls = 0

        def solve(angles):
            nonlocal calls
            calls += 1
            return solve_spanwise(folder / f"case-{calls:02d}", offsets, base, angles, reference)

        sweep = solve(study.ANGLES)
        targets = [direct.matched_point(target, sweep["rows"], solve) for target in direct.TARGETS
                   if sweep["status"] == "accepted"]
        matched = len(targets) == len(direct.TARGETS) and all(point["status"] == "matched" for point in targets)
        candidates[name] = {"offsets_over_chord_by_station": offsets, "sweep": sweep, "matched_points": targets,
                            "solver_invocations": calls, "all_targets_matched": matched}
        if matched:
            flat_offset = tuple(value for pair in offsets for value in pair)
            for point in targets:
                attempt = point["attempts"][-1]
                archive.append((
                    geometry_group(lineage, flat_offset), attempt["id"], flat_offset,
                    {"path": Path(attempt["path"]) / "wing.vsp3", "model_sha256": attempt["files"]["wing.vsp3"],
                     "section_fingerprint": attempt["section_fingerprint"], "geometric_readback": attempt["geometry_readback"],
                     "rows": attempt["rows"], "evidence": attempt["files"]},
                    point["target_cl"],
                ))
        save(output / "progress.json", candidates)
    baseline = candidates["baseline"]
    results = {}
    if baseline["all_targets_matched"]:
        for name, candidate in candidates.items():
            if name != "baseline" and candidate["all_targets_matched"]:
                results[name] = [
                    {"target_cl": point["target_cl"], "baseline_cdiw": other["cdiw"],
                     "candidate_cdiw": point["cdiw"], "change_drag_counts": (point["cdiw"] - other["cdiw"]) * 1e4,
                     "change_cmy": point["cmy"] - other["cmy"]}
                    for point, other in zip(candidate["matched_points"], baseline["matched_points"], strict=True)
                ]
    report = {"scope": "Isolated thin-surface A-71 wing, induced drag only, one solver process at a time",
              "solver": NATIVE_VERSION, "reference": reference, "model_sha256": lineage,
              "candidate_results": candidates, "comparisons": results,
              "vspaero_invocations": sum(item["solver_invocations"] for item in candidates.values())}
    source = output / "fresh_spanwise_report.json"
    save(source, report)
    if archive:
        save_dataset(output / "a71_fresh_spanwise.npz", archive, reference, source, digest(source),
                     fresh_solves=report["vspaero_invocations"])
    return {"report": str(source), "comparisons": results, "matched_candidates": [
        name for name, candidate in candidates.items() if candidate["all_targets_matched"]
    ]}


def spanwise_sweep_design(excluded):
    """Choose both signed axes and four mixed cases inside the camber trust region."""
    designs = {}
    coordinates = [(station, basis) for station in SPANWISE_STATIONS for basis in SPANWISE_BASIS]
    for index, (station, basis) in enumerate(coordinates):
        for sign, label in ((-1, "minus"), (1, "plus")):
            flat = [0.] * len(coordinates)
            flat[index] = sign * SPANWISE_OFFSET_LIMIT
            offsets = tuple(zip(flat[::2], flat[1::2], strict=True))
            if offsets in excluded:
                flat[index] = sign * .00125
                offsets = tuple(zip(flat[::2], flat[1::2], strict=True))
            designs[f"{station}-{basis}-{label}"] = offsets
    for index, flat in enumerate(INTERACTION_OFFSETS, 1):
        designs[f"interaction-{index:02d}"] = tuple(zip(flat[::2], flat[1::2], strict=True))
    if excluded.intersection(designs.values()) or len(set(designs.values())) != len(designs):
        raise ValueError("Training designs duplicate a held-out or another training geometry")
    return designs


def replay_spanwise_sweep(folder, receipt, reference, base, offsets, lineage):
    """Read native four-angle evidence again before admitting its geometry and labels."""
    if receipt["status"] != "accepted" or receipt["exit_code"] != 0 or read(folder / "result.json") != receipt:
        raise ValueError(f"Unaccepted or inconsistent spanwise receipt at {folder}")
    files = receipt["files"]
    expected = set(direct.REPLAY_ARTIFACTS)
    expected.update(f"section-{station}.dat" for station, offset in enumerate(offsets)
                    if station != study.STATION and offset != (0., 0.))
    if set(files) != expected or any(digest(folder / name) != sha for name, sha in files.items()):
        raise ValueError(f"Spanwise replay checksum mismatch at {folder}")
    console = (folder / "console.log").read_text(errors="replace")
    if NATIVE_VERSION not in console or "Initializing OPENMP for 1 threads" not in console or any(
        error in console for error in ("ERR:", "API_ERROR:")
    ):
        raise ValueError(f"Spanwise solver execution protocol differs at {folder}")
    fingerprint, readback = verified_spanwise_model(folder, spanwise_proposal(base, offsets))
    if fingerprint != receipt["section_fingerprint"] or readback != receipt["geometry_readback"]:
        raise ValueError(f"Spanwise geometry readback differs at {folder}")
    inputs = direct.verify_inputs(folder / "point.vspaero", reference, study.ANGLES, study.THIN)
    rows = study.labels(folder, reference, angles=inputs)
    for row, polar in zip(rows, study.polar_rows(folder / "point.polar"), strict=True):
        row["actual_alpha_deg"] = polar["AoA"]
    if rows != receipt["rows"] or not all(row["accepted"] for row in rows):
        raise ValueError(f"Spanwise native replay dropped or changed solver labels at {folder}")
    flat = tuple(value for pair in offsets for value in pair)
    return (
        geometry_group(lineage, flat), receipt["id"], flat,
        {"path": folder / "wing.vsp3", "model_sha256": files["wing.vsp3"],
         "section_fingerprint": fingerprint, "geometric_readback": readback,
         "rows": rows, "evidence": files},
        None,
    )


def acquire_spanwise_sweeps(output, pilot_report):
    """Reuse the separate pilot as a holdout and acquire sixteen new fixed-angle shapes."""
    legacy()
    output = output.resolve()
    pilot_report = pilot_report.resolve()
    pilot = read(pilot_report)
    reference = study.references()
    lineage = digest(study.MODEL)
    if pilot["reference"] != reference or pilot["model_sha256"] != lineage or pilot["solver"] != NATIVE_VERSION:
        raise ValueError("Held-out pilot does not match this geometry and solver reference")
    verified_toolchain(read(study.THIN.directory / "manifest.json"))
    wing, _ = study.wing_node(study.MODEL)
    base = np.stack([study.section(curve, study.X) for curve in study.curves(wing)])
    holdout = []
    excluded = set()
    for name, offsets in SPANWISE_TRIALS.items():
        candidate = pilot["candidate_results"][name]
        if tuple(tuple(pair) for pair in candidate["offsets_over_chord_by_station"]) != offsets:
            raise ValueError(f"Held-out pilot shape changed at {name}")
        holdout.append(replay_spanwise_sweep(
            pilot_report.parent / name / "case-01", candidate["sweep"], reference, base, offsets, lineage
        ))
        excluded.add(offsets)
    designs = spanwise_sweep_design(excluded)
    output.mkdir(parents=True, exist_ok=False)
    holdout_output = save_dataset(
        output / "a71_spanwise_heldout_fixed_alpha.npz", holdout, reference, pilot_report, digest(pilot_report)
    )
    holdout_ids = {item[3]["section_fingerprint"] for item in holdout}
    report = {
        "scope": "Isolated A-71 thin-surface wing fixed-angle induced-drag acquisition",
        "solver": NATIVE_VERSION,
        "solver_threads": 1,
        "reference_si": reference,
        "model_sha256": lineage,
        "alpha_deg": study.ANGLES,
        "mesh_span_chord": study.GRID,
        "wake_iterations": study.THIN.wake_iterations,
        "wake_nodes": study.WAKE_NODES,
        "wake_relaxation": study.THIN.wake_relaxation,
        "design_method": ("Twelve signed single-coordinate perturbations and four fixed interactions. "
                          "Two signed perturbations use smaller magnitudes to keep pilot shapes held out."),
        "maximum_offset_over_chord": SPANWISE_OFFSET_LIMIT,
        "offset_axes": SPANWISE_STATIONS,
        "offset_basis_order": SPANWISE_BASIS,
        "planned_shapes": designs,
        "heldout_geometry_ids": sorted(holdout_ids),
        "heldout_fixed_alpha_archive": holdout_output,
        "heldout_matched_lift_archive": str(pilot_report.parent / "a71_fresh_spanwise.npz"),
        "candidates": {},
    }
    source = output / "spanwise_training_sweep.json"
    save(source, report)
    train = []
    for name, offsets in designs.items():
        folder = output / name
        folder.mkdir()
        attempts = []
        for attempt in (1, 2):
            receipt = solve_spanwise(folder / f"case-{attempt:02d}", offsets, base, study.ANGLES, reference)
            attempts.append(receipt)
            if receipt["status"] == "accepted":
                verified = replay_spanwise_sweep(Path(receipt["path"]), receipt, reference, base, offsets, lineage)
                if verified[3]["section_fingerprint"] in holdout_ids:
                    raise ValueError(f"Native training geometry for {name} duplicates the holdout")
                train.append(verified)
                break
        report["candidates"][name] = attempts
        save(source, report)
    report["verified_training_shapes"] = len({row[3]["section_fingerprint"] for row in train})
    report["solver_invocations"] = sum(len(attempts) for attempts in report["candidates"].values())
    save(source, report)
    train_output = save_dataset(
        output / "a71_spanwise_train_fixed_alpha.npz", train, reference, source, digest(source),
        fresh_solves=report["solver_invocations"]
    )
    if report["verified_training_shapes"] != len(designs):
        raise ValueError(f"Some of the fixed-angle geometries lacked accepted independent labels. See {source}")
    return {"report": str(source), "training": train_output, "heldout": holdout_output}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=OUTPUT)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--fresh", nargs="+", choices=tuple(SPANWISE_TRIALS)[1:],
                      help="Run explicitly selected root/tip trials in a new separate output folder")
    mode.add_argument("--spanwise-sweep", type=Path, metavar="PILOT_REPORT",
                      help="Run independent spanwise training sweeps using the named pilot as a fixed holdout")
    args = parser.parse_args()
    if args.fresh and (len(set(args.fresh)) != len(args.fresh) or args.output == OUTPUT):
        parser.error("Use a unique, new --output folder and list each fresh trial once")
    if args.spanwise_sweep:
        result = acquire_spanwise_sweeps(args.output, args.spanwise_sweep)
    elif args.fresh:
        result = fresh_spanwise(args.output, args.fresh)
    else:
        result = build(args.output)
    print(json.dumps(result, indent=2))
