"""Run paired viscous section experiments alongside PAVANA's native wing search."""
from __future__ import annotations

import argparse
from contextlib import closing
import csv
from datetime import datetime, timezone
import json
import math
import os
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import time

import numpy as np

from ps.core import ROOT, digest, identity, utc
from .a71_dispatch import lease, read_state
from .a71_pitch_search import BENCHMARK, verified_goal
from .airfoil_separation import METHOD, SOURCE, mesh_sections, su2_section
from .auxiliary_drag_policy import AUXILIARY_SOURCE, drag_stage_active
from .seagate_offload import SEAGATE_VOLUME, WindowsFiles, ensure_tree, write_json_durable
from .native_case_storage import external_case_root
from .su2_lift_bracket import next_angle


DRIVE = Path("D:/")
STORE = DRIVE / "PAVANA-Archive/Research/PAVANA-Separation-20261207"
INSTALL = DRIVE / "PAVANA-Archive/tools/SU2-8.6.0-win64-omp/SU2_CFD.exe"
MESHER = DRIVE / "PAVANA-Archive/tools/gmsh-4.15.2/gmsh.exe"
TEMPLATE = ROOT / "configs/a71_section_su2.cfg"
WORK = ROOT.parents[1] / "work/airfoil_tandem"
WALL = "AIRFOIL"
REVISION = "pavana-a71-section-multipoint-v1"
CLOSED_TAIL_MESH_REVISION = "su2-closed-tail-fan-v1"
LIFT_CONTROLLER = "su2-fixed-angle-bracket-v1"
LIFT_TOLERANCE = 1e-4
MAX_CRUISE_ANGLES = 7
PROBE_FILES = ("case.cfg", "airfoil.su2", "history.csv", "restart_flow.csv")
SECTION11_SHA = "3c65af79607ee51640c0c6e783d126a947bf06a61f0a598e47f89fcc6da389eb"
SECTION11_MESH_SHA = "945629f5eb610c2315a97d921a19578e61f4791a621a81b7e8d42c932f90b6da"
SECTION11_EXPERIMENT = "section-11-fixed-angle-20261207"
PRIOR_DRAG_COMPARISON = "SU2-A71-20261207"
COMPUTATIONAL_POINTS = {
    "cruise": {"mach": .72, "reynolds": 5.4e6, "target_cl": .50, "first_alpha_deg": 2.},
    "high-lift": {"mach": .35, "reynolds": 6.1e6, "target_cl": 1.15, "first_alpha_deg": 8.},
}


def read_section(path):
    contour = np.loadtxt(path, skiprows=1)
    if contour.ndim != 2 or contour.shape[1] != 2 or len(contour) < 13 or not np.isfinite(contour).all():
        raise ValueError("Expected a finite two-surface Selig section")
    nose = int(np.argmin(contour[:, 0]))
    upper, lower = contour[nose::-1], contour[nose:]
    if any(len(p) < 6 or abs(p[0, 0]) > 1e-6 or abs(p[-1, 0] - 1) > 1e-6
           or np.any(np.diff(p[:, 0]) <= 0) for p in (upper, lower)):
        raise ValueError("Expected normalized LE-to-TE surface coordinates")
    x = np.linspace(.001, .999, 999)
    thickness = np.interp(x, upper[:, 0], upper[:, 1]) - np.interp(x, lower[:, 0], lower[:, 1])
    if float(thickness.min()) <= 0:
        raise ValueError("Section surfaces cross")
    return upper, lower


def section_mesh(section, output, *, scale=1., mesh_revision=None):
    """Generate a recorded viscous mesh with an anisotropic near-wall layer."""
    if type(scale) not in (int, float) or not math.isfinite(scale) or not .5 <= scale <= 1.:
        raise ValueError("Research mesh scale must be finite and between 0.5 and 1")
    if mesh_revision not in (None, CLOSED_TAIL_MESH_REVISION):
        raise ValueError("Unknown viscous mesh revision")
    upper, lower = read_section(section)
    x = .5 - .5 * np.cos(np.linspace(0., np.pi, math.ceil(64 / scale) + 1))
    u = np.column_stack((x, np.interp(x, upper[:, 0], upper[:, 1])))
    l = np.column_stack((x, np.interp(x, lower[:, 0], lower[:, 1])))
    closed = abs(u[-1, 1] - l[-1, 1]) <= 1e-12
    contour = np.vstack((u[::-1], l[1:-1] if closed else l[1:]))
    n = len(contour)
    geo = [f"Point({i}) = {{{a:.16g}, {b:.16g}, 0, 0.018}};" for i, (a, b) in enumerate(contour, 1)]
    end = f", 1" if closed else ""
    geo += [f"Spline(1) = {{1:{len(u)}}};", f"Spline(2) = {{{len(u)}:{n}{end}}};"]
    wall = "1,2"
    if not closed:
        geo.append(f"Line(3) = {{{n}, 1}};")
        wall = "1,2,3"
    geo.append(f"Curve Loop(1) = {{{wall}}};")
    corners = ((-24, -24), (25, -24), (25, 24), (-24, 24))
    geo.extend(f"Point({num}) = {{{a}, {b}, 0, 3}};" for num,(a,b) in enumerate(corners, 501))
    geo += ["Line(11)={501,502};", "Line(12)={502,503};", "Line(13)={503,504};", "Line(14)={504,501};",
            "Curve Loop(2)={11,12,13,14};", "Plane Surface(1)={2,1};",
            f'Physical Curve("{WALL}")={{{wall}}};', 'Physical Curve("FARFIELD")={11,12,13,14};',
            'Physical Surface("FLUID")={1};', "Mesh.Algorithm=6;", "Mesh.MeshSizeMax=3;",
            "Field[1]=BoundaryLayer;", "Field[1].CurvesList={1,2};", "Field[1].Size=4e-6;",
            "Field[1].Ratio=1.2;", "Field[1].Thickness=.014;", "Field[1].Quads=1;",
            "BoundaryLayer Field=1;", "Field[2]=Distance;", "Field[2].CurvesList={1,2};",
            "Field[2].Sampling=240;", "Field[3]=Threshold;", "Field[3].InField=2;", "Field[3].SizeMin=.015;",
            "Field[3].SizeMax=3;", "Field[3].DistMin=.06;", "Field[3].DistMax=7;", "Background Field=3;"]
    if mesh_revision == CLOSED_TAIL_MESH_REVISION and closed:
        # Split the boundary layer around the trailing-edge cusp. A single
        # layer quad can fold across the sharp tip when both wall tangents meet.
        geo += ["Field[1].FanPointsList={1};", "Field[1].FanPointsSizesList={6};"]
    if scale != 1.:
        geo += [f"Mesh.MeshSizeFactor={scale:.12g};", f"Field[1].Size={4e-6 * scale:.12g};"]
    definition = output.with_suffix(".geo")
    definition.write_text("\n".join(geo)+"\n", encoding="ascii")
    with output.with_suffix(".mesh.log").open("wb") as log:
        proc = subprocess.run([str(MESHER), definition.name, "-2", "-format", "su2", "-o", output.name,
                               "-nopopup", "-nt", "1", "-v", "3"], cwd=output.parent,
                              stdout=log, stderr=subprocess.STDOUT, timeout=120,
                              creationflags=subprocess.CREATE_NO_WINDOW)
    if proc.returncode:
        raise ValueError(f"Gmsh failed with exit {proc.returncode}")
    points, cells, faces = mesh_sections(output, WALL)
    for width in (3, 4):
        connectivity = np.asarray([cell for cell in cells if len(cell)==width], dtype=int)
        if not len(connectivity):
            continue
        polygon = points[connectivity, :2]
        other = np.roll(polygon, -1, axis=1)
        signed_area = (polygon[..., 0]*other[..., 1] - polygon[..., 1]*other[..., 0]).sum(1)
        if np.any(signed_area <= 1e-17):
            raise ValueError("The viscous mesh has an inverted or collapsed cell")

    adjacent = {tuple(sorted(edge)): [] for edge in faces}
    for cell in cells:
        for a,b in zip(cell, (*cell[1:],cell[0]), strict=True):
            edge = tuple(sorted((a,b)))
            if edge in adjacent:
                adjacent[edge].append(cell)
    distances = []
    for (a,b), volume in adjacent.items():
        if len(volume)!=1:
            raise ValueError("A wall edge is missing its unique adjacent cell")
        edge = points[b,:2]-points[a,:2]
        offset = points[np.asarray(volume[0]),:2].mean(0)-(points[a,:2]+points[b,:2])*.5
        distances.append(abs(edge[0]*offset[1]-edge[1]*offset[0])/np.linalg.norm(edge))
    if not np.isfinite(distances).all() or min(distances)<=0:
        raise ValueError("The viscous layer is degenerate")
    return {"mesher": "Gmsh 4.15.2", "mesh_scale": scale, "cells": len(cells), "wall_edges": len(faces),
            **({"mesh_revision": mesh_revision} if mesh_revision else {}),
            "minimum_first_cell_normal_distance_over_chord": float(min(distances)),
            "p95_first_cell_normal_distance_over_chord": float(np.quantile(distances,.95)),
            "maximum_first_cell_normal_distance_over_chord": float(max(distances))}


def verified_section(item):
    admitted = item["points"] if "points" in item else item["matched_points"]
    folder = Path(admitted[0]["receipt_path"]).resolve(strict=True)
    external = (external_case_root(lane) for lane in ("continuous", "shape_search"))
    allowed = (WORK.resolve(), *(path.resolve() for path in external if path is not None))
    if not any(folder.is_relative_to(path) for path in allowed):
        raise ValueError("Source receipt is outside the approved solver workspace")
    path = folder / "section.dat"
    receipt = read_state(folder / "result.json")
    if receipt["status"] != "accepted" or receipt["files"]["section.dat"] != digest(path):
        raise ValueError("Candidate airfoil differs from its accepted VSPAERO receipt")
    return {"candidate": item["id"], "section": path, "section_sha256": digest(path)}


def staged_drag_candidates():
    """Choose validated native drag leaders and recent auxiliary observations for SU2."""
    visited = set()
    for lane in ("shape_search", "continuous"):
        source = WORK / lane / "search.sqlite3"
        snapshot = read_state(WORK / lane / "status.json", {})
        stage = [snapshot["best_drag"]] if snapshot.get("best_drag") else []
        try:
            with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True, timeout=2)) as db:
                columns = {row[1] for row in db.execute("PRAGMA table_info(trials)")}
                if "source" in columns:
                    query = "SELECT result FROM trials WHERE source=? AND state='matched' AND score>0"
                    for order in ("score,id", "generation DESC,id"):
                        rows = db.execute(query + f" ORDER BY {order} LIMIT 12", (AUXILIARY_SOURCE,)).fetchall()
                        stage.extend(json.loads(raw) for (raw,) in rows)
        except (OSError, sqlite3.Error, ValueError) as error:
            print(f"{utc()} SU2 will retry the auxiliary records for {lane}: {error}", flush=True)
        for item in stage:
            if item["id"] in visited:
                continue
            visited.add(item["id"])
            try:
                yield verified_section(item)
            except (OSError, ValueError, KeyError) as error:
                print(f"{utc()} SU2 geometry evidence deferred for {item['id']}: {error}", flush=True)


def staged_candidates(*, drag_stage=False):
    native = read_state(WORK / "vspaero_optimum/native/summary.json")
    archived, = [r for r in native["candidates"] if r["id"] == "section-11"]
    if drag_stage:
        yield verified_section(archived)
        yield from staged_drag_candidates()
        return
    for item in (archived, native["baseline"]):
        yield verified_section(item)
    expanded = read_state(WORK / "shape_search/status.json", {})
    continuous = read_state(WORK / "continuous/status.json", {})
    for lane, key in ((expanded, "best_pitch_eligible"), (continuous, "best_moment_tradeoff")):
        if item := lane.get(key):
            yield verified_section(item)
    source = WORK / "continuous/search.sqlite3"
    with closing(sqlite3.connect(source.as_uri() + "?mode=ro", uri=True, timeout=2)) as db:
        rows = db.execute("SELECT result FROM trials WHERE source='gs-ed-risk-cma30' AND state='matched' AND pitch<=.005 "
                          "ORDER BY generation DESC,id DESC LIMIT 12").fetchall()
    for (record,) in rows:
        yield verified_section(json.loads(record))


def make_deck(case, template, target, attempt_number, *, fixed_angle=None, warm=False):
    changes = {"MESH_FILENAME": "airfoil.su2", "MACH_NUMBER": target["mach"], "REYNOLDS_NUMBER": target["reynolds"],
               "KIND_TURB_MODEL": "SA", "AOA": target["first_alpha_deg"], "FIXED_CL_MODE": "YES",
               "TARGET_CL": target["target_cl"], "DCL_DALPHA": .10, "UPDATE_AOA_ITER_LIMIT": 25,
               "ITER_DCL_DALPHA": 100, "HISTORY_OUTPUT": "(ITER, RMS_RES, AERO_COEFF, AOA)",
               "CFL_NUMBER": 4.0, "CFL_ADAPT_PARAM": "(0.5, 1.2, 2.0, 15.0, 0.01)", "ITER": 1800,
               "CONV_RESIDUAL_MINVAL": -7, "OUTPUT_WRT_FREQ": 600}
    if attempt_number > 1:
        # Retry the identical section and operating point with a gentler numerical setup.
        changes.update(CFL_NUMBER=2.0, CFL_ADAPT_PARAM="(0.5, 1.15, 1.0, 10.0, 0.01)",
                       ITER=3200, LINEAR_SOLVER_ITER=18, ITER_DCL_DALPHA=200)
    if fixed_angle is not None:
        changes.update(AOA=format(fixed_angle, ".12g"), FIXED_CL_MODE="NO", ITER_DCL_DALPHA=0)
        if warm:
            changes.update(RESTART_SOL="YES", READ_BINARY_RESTART="NO", SOLUTION_FILENAME="seed_flow",
                           DISCARD_INFILES="YES")
    for name, value in changes.items():
        match = re.compile(r"(?m)^\s*" + name + r"\s*=.*$")
        template, found = match.subn(f"{name}= {value}", template)
        if found > 1:
            raise ValueError(f"Multi-valued deck key {name}")
        if not found:
            template += f"\n{name}= {value}\n"
    case.write_text(template, encoding="ascii")


def audit_history(path, target):
    with path.open(encoding="utf-8-sig", newline="") as source:
        rows = [{key.strip(): float(value) for key, value in row.items()}
                for row in csv.DictReader(source, skipinitialspace=True)]
    tail = rows[-20:]
    if len(tail) < 20:
        raise ValueError("Insufficient solver history")
    final = tail[-1]
    values = {key: np.asarray([row[key] for row in tail]) for key in ("CL", "CD", "CMz", "AoA", "rms[Rho]")}
    if any(not np.isfinite(value).all() for value in values.values()):
        raise ValueError("Solver history contains nonfinite values")
    lift_error = final["CL"] - target["target_cl"]
    matched = abs(lift_error) <= LIFT_TOLERANCE
    converged = final["rms[Rho]"] <= -5.5 and np.ptp(values["CD"]) <= 2e-5 and np.ptp(values["CMz"]) <= 2e-5
    return {"cl": final["CL"], "lift_error": lift_error, "cd": final["CD"], "cmz_quarter_chord": final["CMz"], "alpha_deg": final["AoA"], "alpha_spread": float(np.ptp(values["AoA"])),
            "rms_density_log10": final["rms[Rho]"], "drag_spread": float(np.ptp(values["CD"])),
            "moment_spread": float(np.ptp(values["CMz"])), "matched_section_lift": bool(matched),
            "steady_screen": bool(converged), "criterion_scope": "Single-mesh research convergence and lift checks"}


def run_su2(store, attempt, candidate, point_name, *, timeout=840):
    cfg = attempt / "case.cfg"
    if (store / "STOP").exists():
        raise RuntimeError("Viscous research is paused")
    with (attempt / "console.log").open("wb") as console:
        env = {**os.environ, "OMP_NUM_THREADS": "1"}
        with subprocess.Popen([str(INSTALL), "-t", "1", cfg.name], cwd=attempt, env=env,
                              stdout=console, stderr=subprocess.STDOUT,
                              creationflags=subprocess.CREATE_NO_WINDOW) as solver:
            limit = time.monotonic() + timeout
            while solver.poll() is None:
                checkpoint(store, "su2_solving", candidate=candidate, point=point_name,
                           solver_pid=solver.pid, work=str(attempt))
                try:
                    solver.wait(timeout=min(15, max(0, limit - time.monotonic())))
                except subprocess.TimeoutExpired:
                    if time.monotonic() >= limit or (store / "STOP").exists():
                        solver.terminate()
                        solver.wait(timeout=10)
                        raise RuntimeError("SU2 reached its per-attempt time limit or a project pause")
            if solver.returncode:
                raise RuntimeError(f"SU2 returned {solver.returncode}")


def cruise_mesh(directory, candidate, attempt, *, mesh_scale=1., mesh_revision=None):
    if mesh_scale == 1. and mesh_revision is None and candidate["section_sha256"] == SECTION11_SHA:
        source = directory / "attempt-032"
        mesh = source / "airfoil.su2"
        if digest(mesh) != SECTION11_MESH_SHA:
            raise ValueError("Section-11's archived cruise mesh differs from the fixed-angle test mesh")
        shutil.copyfile(mesh, attempt / "airfoil.su2")
        return {"source": str(source), "sha256": SECTION11_MESH_SHA, "cells": 9529, "wall_edges": 139}

    record = directory / "cruise-mesh.json"
    if saved := read_state(record, {}):
        mesh = directory / saved["attempt"] / "airfoil.su2"
        if digest(mesh) != saved["mesh_quality"]["sha256"]:
            raise ValueError("Recorded cruise mesh has changed")
        shutil.copyfile(mesh, attempt / "airfoil.su2")
        return saved["mesh_quality"]

    quality = section_mesh(candidate["section"], attempt / "airfoil.su2", scale=mesh_scale,
                           mesh_revision=mesh_revision)
    quality["sha256"] = digest(attempt / "airfoil.su2")
    write_json_durable(record, {"attempt": attempt.name, "mesh_quality": quality})
    return quality


def deck_fields(path):
    fields = {}
    for line in path.read_text(encoding="ascii").splitlines():
        name, equals, value = line.split("%", 1)[0].partition("=")
        if equals:
            fields[name.strip()] = value.strip()
    return fields


def audited_probe(folder, target, angle, mesh_sha, cold_fields):
    if digest(folder / "airfoil.su2") != mesh_sha:
        raise ValueError("Fixed-angle probe used a different mesh")
    fields = deck_fields(folder / "case.cfg")
    expected = {**cold_fields, "AOA": format(angle, ".12g")}
    if fields.get("RESTART_SOL") == "YES":
        expected.update(RESTART_SOL="YES", READ_BINARY_RESTART="NO", SOLUTION_FILENAME="seed_flow", DISCARD_INFILES="YES")
    if fields != expected:
        raise ValueError("Fixed-angle probe configuration differs from the active experiment")
    info = audit_history(folder / "history.csv", target)
    if abs(info["alpha_deg"] - angle) > 1e-7 or info["alpha_spread"] > 1e-7:
        raise ValueError("SU2 did not hold the commanded fixed angle")
    if not info["steady_screen"] or info["cd"] <= 0:
        raise ValueError(f"Fixed-angle flow is unsteady at {angle:.8f} degrees (density {info['rms_density_log10']:.4f})")
    if not (folder / "restart_flow.csv").is_file():
        raise ValueError("Fixed-angle experiment has no restart field")
    return info


def run_cruise(store, directory, attempt, candidate, target, entry):
    template = TEMPLATE.read_text(encoding="utf-8")
    mesh_sha = entry["mesh_quality"]["sha256"]
    baseline = candidate["section_sha256"] == SECTION11_SHA
    deck = attempt / "case.cfg"
    make_deck(deck, template, target, 2, fixed_angle=0.)
    cold_fields = deck_fields(deck)
    samples = {}
    probes = []
    entry["fixed_angle_probes"] = probes

    def load_verified(folder, angle, checksums=None):
        try:
            if checksums is not None and any(digest(folder / name) != checksums[name] for name in PROBE_FILES):
                raise ValueError("A saved fixed-angle artifact has changed")
            info = audited_probe(folder, target, angle, mesh_sha, cold_fields)
        except (OSError, ValueError, KeyError) as error:
            probes.append({"path": str(folder), "alpha_deg": angle, "blocker": str(error)})
            return
        samples[angle] = (folder, info)
        probes.append({"path": str(folder), "alpha_deg": angle, "history": info})

    for evidence in directory.glob("attempt-*/probe-*/probe.json"):
        receipt = read_state(evidence, {})
        if receipt.get("lift_controller") == LIFT_CONTROLLER and receipt.get("mesh_sha256") == mesh_sha:
            load_verified(evidence.parent, receipt["alpha_deg"], receipt["files"])

    if baseline:
        for angle in (-1.5, -.5, .5):
            folder = store / SECTION11_EXPERIMENT / f"alpha-{angle:.3f}"
            completed = read_state(folder / "diagnostic.json", {})
            if completed.get("solver_exit", completed.get("returncode")) == 0:
                load_verified(folder, angle, completed.get("files"))

    for folder, info in samples.values():
        if info["matched_section_lift"]:
            return folder, info

    tried = set(samples)
    for probe_number in range(1, MAX_CRUISE_ANGLES + 1):
        angle = next_angle({a: row[1]["cl"] for a, row in samples.items()}, tried,
                           target_cl=target["target_cl"], angle_bounds=(-6., 6.),
                           start_angle=-1. if baseline else candidate.get("initial_cruise_alpha_deg", target["first_alpha_deg"]),
                           tolerance=LIFT_TOLERANCE)
        if angle is None:
            break
        tried.add(angle)
        seeds = sorted(samples, key=lambda a: abs(a - angle))
        nearest = samples[seeds[0]][0] / "restart_flow.csv" if seeds else None
        for seed in (nearest, None) if nearest else (None,):
            folder = attempt / f"probe-{probe_number:02d}-{'warm' if seed else 'cold'}"
            folder.mkdir()
            shutil.copyfile(attempt / "airfoil.su2", folder / "airfoil.su2")
            if seed:
                shutil.copyfile(seed, folder / "seed_flow.csv")
            make_deck(folder / "case.cfg", template, target, 2, fixed_angle=angle, warm=seed is not None)
            try:
                run_su2(store, folder, candidate["candidate"], "cruise")
                info = audited_probe(folder, target, angle, mesh_sha, cold_fields)
            except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired, KeyError) as error:
                probes.append({"path": str(folder), "alpha_deg": angle, "blocker": str(error)})
                if (store / "STOP").exists():
                    raise
                continue
            write_json_durable(folder / "probe.json", {
                "lift_controller": LIFT_CONTROLLER, "mesh_sha256": mesh_sha, "alpha_deg": angle, "history": info,
                "files": {name: digest(folder / name) for name in PROBE_FILES},
            })
            samples[angle] = (folder, info)
            probes.append({"path": str(folder), "alpha_deg": angle, "history": info})
            if info["matched_section_lift"]:
                return folder, info
            break
    raise ValueError("No verified cruise lift match in this fixed-angle bracket dispatch")


def evaluate(store, candidate, point_name, target, *, mesh_scale=1., mesh_revision=None, resume_interrupted=False):
    description = {"revision": REVISION, "sha256": candidate["section_sha256"], "point": target}
    if mesh_scale != 1.:
        description["mesh_scale"] = mesh_scale
    if mesh_revision is not None:
        description["mesh_revision"] = mesh_revision
    key = identity(description)
    directory = store / "a71-sections" / key / point_name
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / "result.json"
    prior = read_state(path, {})
    if prior:
        age = (datetime.now(timezone.utc) - datetime.fromisoformat(prior["updated_utc"])).total_seconds()
        if prior["status"] in {"section_screen_met", "fails_research_separation", "mesh_rejected"} or (
            not resume_interrupted and age < 1200
            and (point_name != "cruise" or prior.get("lift_controller") == LIFT_CONTROLLER)
        ):
            return None
    attempt_number = len(list(directory.glob("attempt-*"))) + 1
    attempt = directory / f"attempt-{attempt_number:03d}"
    attempt.mkdir()
    entry = {"candidate": candidate["candidate"], "section_sha256": candidate["section_sha256"],
             "point": point_name, "condition": target, "status": "solver_incomplete", "revision": REVISION,
             "source": SOURCE, "path": str(attempt), "scope": "2D section diagnostic at matched research conditions"}
    if mesh_revision is not None:
        entry["mesh_revision"] = mesh_revision
    try:
        if point_name == "cruise":
            entry["lift_controller"] = LIFT_CONTROLLER
            entry["mesh_quality"] = cruise_mesh(directory, candidate, attempt, mesh_scale=mesh_scale,
                                               mesh_revision=mesh_revision)
        else:
            entry["mesh_quality"] = section_mesh(candidate["section"], attempt / "airfoil.su2", scale=mesh_scale,
                                                mesh_revision=mesh_revision)
    except (ValueError, subprocess.TimeoutExpired) as error:
        entry.update(status="mesh_rejected" if isinstance(error, ValueError) else "mesh_retry_pending", blocker=str(error), updated_utc=utc())
        write_json_durable(path, entry)
        return entry
    if point_name != "cruise":
        cfg = attempt / "case.cfg"
        make_deck(cfg, TEMPLATE.read_text(encoding="utf-8"), target, attempt_number)
        entry["config_sha256"] = digest(cfg)
    try:
        if point_name == "cruise":
            attempt, entry["history"] = run_cruise(store, directory, attempt, candidate, target, entry)
            entry["path"] = str(attempt)
            entry["config_sha256"] = digest(attempt / "case.cfg")
        else:
            run_su2(store, attempt, candidate["candidate"], point_name)
            entry["history"] = audit_history(attempt / "history.csv", target)
        angle = math.radians(entry["history"]["alpha_deg"])
        entry["separation"] = su2_section(attempt / "airfoil.su2", attempt / "restart_flow.csv",
                                          WALL, [math.cos(angle), math.sin(angle), 0.], "upper")
        entry["separation"]["method"] = METHOD
        entry["separation"]["research_limit_0p1_met"] = entry["separation"]["area_weighted_indicator"] <= .1
        info = entry["history"]
        physical = info["matched_section_lift"] and info["steady_screen"] and info["cd"] > 0
        entry["files"] = {name: digest(attempt / name) for name in PROBE_FILES}
        entry["status"] = "section_screen_pending"
        if physical:
            entry["status"] = ("fails_research_separation" if point_name == "high-lift"
                               and not entry["separation"]["research_limit_0p1_met"] else "section_screen_met")
    except (OSError, ValueError, RuntimeError, subprocess.TimeoutExpired, KeyError) as error:
        entry["blocker"] = str(error)
    entry["updated_utc"] = utc()
    write_json_durable(path, entry)
    return entry


def prior_drag_receipts(store):
    archive = store.parent / PRIOR_DRAG_COMPARISON
    try:
        report = read_state(archive / "comparison.json", {})
    except (OSError, ValueError):
        return {}
    if report.get("phase") != "complete" or report.get("benchmark_sha256") != digest(BENCHMARK):
        return {}
    return {row["candidate"]: row["su2_receipt"] for row in report["candidates"]
            if (row.get("su2_receipt") or {}).get("status") == "section_screen_met"}


def reuse_drag_cruise(store, candidate, target, record):
    if not record or record.get("status") != "section_screen_met":
        return None
    section = candidate["section_sha256"]
    key = identity({"revision": REVISION, "sha256": section, "point": target})
    result_path = store / "a71-sections" / key / "cruise" / "result.json"
    if read_state(result_path, {}).get("status") == "section_screen_met":
        return None
    try:
        folder = Path(record["path"]).resolve(strict=True)
        expected_root = (store.parent / PRIOR_DRAG_COMPARISON / candidate["candidate"]).resolve(strict=True)
        files = record["files"]
        if (record["candidate"] != candidate["candidate"] or record["section_sha256"] != section
                or record["revision"] != REVISION or record["point"] != "cruise" or record["condition"] != target
                or record["lift_controller"] != LIFT_CONTROLLER or not folder.is_relative_to(expected_root)
                or set(files) != set(PROBE_FILES) or record["config_sha256"] != files["case.cfg"]
                or record["mesh_quality"]["sha256"] != files["airfoil.su2"]
                or any(digest(folder / name) != files[name] for name in PROBE_FILES)):
            return None
        fields = deck_fields(folder / "case.cfg")
        history = audit_history(folder / "history.csv", target)
        if (history != record["history"] or not history["matched_section_lift"] or not history["steady_screen"]
                or history["cd"] <= 0 or fields["FIXED_CL_MODE"] != "NO"
                or float(fields["MACH_NUMBER"]) != target["mach"]
                or float(fields["REYNOLDS_NUMBER"]) != target["reynolds"]
                or history["alpha_spread"] > 1e-7 or abs(history["alpha_deg"] - float(fields["AOA"])) > 1e-7):
            return None
        reused = {**record, "reused_from": str(folder), "imported_utc": utc()}
        result_path.parent.mkdir(parents=True, exist_ok=True)
        write_json_durable(result_path, reused)
        return reused
    except (OSError, TypeError, ValueError, KeyError):
        return None


def publish_section_comparison(store, *, drag_stage=False):
    """Only compare matched, steady paired points from the common 2D protocol."""
    measured = {}
    for path in (store / "a71-sections").glob("*/*/result.json"):
        row = read_state(path)
        if (row["status"] not in {"section_screen_met", "fails_research_separation"}
                or set(row.get("files", {})) != set(PROBE_FILES)):
            continue
        if row["revision"] != REVISION or row["condition"] != COMPUTATIONAL_POINTS[row["point"]]:
            continue
        measured.setdefault(row["candidate"], {})[row["point"]] = row
    paired = []
    reference = measured.get("section-11", {})
    for name, results in measured.items():
        if name == "section-11" or set(results) != set(COMPUTATIONAL_POINTS) or set(reference) != set(COMPUTATIONAL_POINTS):
            continue
        comparison = {"candidate": name, "reference": "section-11", "points": {},
                      "upper_surface_separation_limit_met": results["high-lift"]["status"] == "section_screen_met"}
        for key, row in results.items():
            candidate_cd = row["history"]["cd"]
            reference_cd = reference[key]["history"]["cd"]
            comparison["points"][key] = {"candidate_cd": candidate_cd, "reference_cd": reference_cd,
                                          "cd_change_counts": 1e4*(candidate_cd-reference_cd),
                                          "candidate_cmz": row["history"]["cmz_quarter_chord"],
                                          "reference_cmz": reference[key]["history"]["cmz_quarter_chord"],
                                          "candidate_indicator": row["separation"]["area_weighted_indicator"],
                                          "reference_indicator": reference[key]["separation"]["area_weighted_indicator"]}
        paired.append(comparison)
    if paired:
        paired.sort(key=lambda row: (not row["upper_surface_separation_limit_met"], row["points"]["cruise"]["candidate_cd"]))
    payload = {
        "schema": REVISION, "updated_utc": utc(), "verified_points": {k: sorted(v) for k,v in measured.items()},
        "comparison": paired, "scope": "Sectional SU2 comparison with an upper-surface separation screen. Mesh convergence and aircraft acceptance are separate.",
    }
    if drag_stage:
        cruise = []
        if baseline := reference.get("cruise"):
            ref_cd = baseline["history"]["cd"]
            for name, results in measured.items():
                if name != "section-11" and (row := results.get("cruise")):
                    cd = row["history"]["cd"]
                    cruise.append({"candidate": name, "reference": "section-11", "candidate_cd": cd,
                                   "reference_cd": ref_cd, "cd_change_counts": 1e4 * (cd - ref_cd),
                                   "receipt": row["path"], "full_aircraft_benchmark_verified": False})
        payload.update(sampling_strategy=AUXILIARY_SOURCE, pitching_moment_stage="deferred",
                       cruise_drag_comparison=sorted(cruise, key=lambda row: row["candidate_cd"]))
    write_json_durable(store / "paired-section-comparison.json", payload)


def checkpoint(store, phase, **details):
    state = {"schema": REVISION, "phase": phase, "pid": os.getpid(),
             "updated_utc": utc(), "benchmark_sha256": digest(BENCHMARK), **details}
    if drag_stage_active():
        state.update(sampling_strategy=AUXILIARY_SOURCE, pitching_moment_stage="deferred")
    for retry in range(3):
        try:
            write_json_durable(store / "status.json", state)
            return
        except PermissionError:
            time.sleep(.05 * (retry + 1))  # A live reader must not interrupt a solver.


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--once", action="store_true")
    args = parser.parse_args(argv)
    api = WindowsFiles()
    if api.volume(DRIVE).casefold() != SEAGATE_VOLUME.casefold():
        raise RuntimeError("The registered Seagate research drive is unavailable")
    store = ensure_tree(DRIVE, STORE, create=False)
    benchmark_sha = digest(BENCHMARK)
    drag_stage = drag_stage_active()
    points = {"cruise": COMPUTATIONAL_POINTS["cruise"]} if drag_stage else COMPUTATIONAL_POINTS
    with lease(store / "worker.lock") as owned:
        if not owned:
            return 0
        known = prior_drag_receipts(store) if drag_stage else {}
        while not (store / "STOP").exists():
            selected = None
            if digest(BENCHMARK) != benchmark_sha:
                checkpoint(store, "benchmark_pin_changed")
                return 2
            try:
                if verified_goal(benchmark_sha):
                    checkpoint(store, "verified_goal_met")
                    return 0
                if shutil.disk_usage(store).free < 16 * 1024**3:
                    checkpoint(store, "waiting_for_seagate_space")
                elif not INSTALL.is_file() or not MESHER.is_file() or not TEMPLATE.is_file():
                    checkpoint(store, "waiting_for_solver_inputs")
                else:
                    for candidate in staged_candidates(drag_stage=drag_stage):
                        for point, target in points.items():
                            checkpoint(store, "checking_candidate", candidate=candidate["candidate"], point=point)
                            if drag_stage and candidate["candidate"] in known:
                                selected = reuse_drag_cruise(store, candidate, target, known[candidate["candidate"]])
                            if not selected:
                                selected = evaluate(store, candidate, point, target)
                            if selected:
                                break
                        if selected:
                            break
                    if selected:
                        publish_section_comparison(store, drag_stage=drag_stage)
                    checkpoint(store, "continuing" if selected else "awaiting_distinct_solver_evidence", last=selected)
            except (OSError, sqlite3.Error, KeyError, RuntimeError, ValueError) as error:
                checkpoint(store, "waiting_to_retry", blocker=str(error))
            if args.once:
                return 0
            time.sleep(5 if selected else 35)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
