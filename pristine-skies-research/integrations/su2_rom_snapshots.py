"""Read preserved, converged A-71 SU2 cruise surface snapshots for a ROM pilot."""
from __future__ import annotations

import csv
import json
from pathlib import Path
import re

import numpy as np

from ps.core import digest, identity
from .airfoil_separation import mesh_sections
from .airfoil_viscous_research import (
    BENCHMARK, COMPUTATIONAL_POINTS, LIFT_CONTROLLER, PRIOR_DRAG_COMPARISON,
    PROBE_FILES, REVISION, SECTION11_EXPERIMENT, SECTION11_MESH_SHA, SECTION11_SHA,
    STORE, WALL, audited_probe, deck_fields,
)


TARGET = COMPUTATIONAL_POINTS["cruise"]
FEATURE_NAMES = ("alpha_deg", "camber_x025", "camber_x050", "camber_x075", "section_area_over_chord_squared")
QOI_NAMES = ("cl", "cd")
SURFACE_X = np.linspace(.005, .995, 81)
GAMMA = 1.4
NUMBER = r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[Ee][+-]?\d+)?"
FREESTREAM_PRESSURE = re.compile(
    rf"^\|\s*Static Pressure\s*\|\s*{NUMBER}\s*\|\s*{NUMBER}\s*\|\s*Pa\s*\|\s*({NUMBER})\s*\|",
    re.MULTILINE,
)
# The original two diagnostics predate full file receipts. Pin their preserved local bytes.
LEGACY_DIAGNOSTIC_PINS = {
    "alpha--1.500": (
        "1529fba482d5b7994e529921c96bd0a7395c1038c4e8f8a8d3939213d22547b8",
        SECTION11_MESH_SHA,
        "a19b4658b8f5176bd5bbc98b1de19c911b28cb6bb8606ab8fa6714f70e22f550",
        "57505a7313787b53b53d192009749eb7d4be2b53d3e1e1b840d8b26f2466c9f9",
        "8902a7945d8417598de8170fcfdde9c9e7628a26a3fe759e7bf8e03cd4282de8",
    ),
    "alpha--0.500": (
        "4688e445201f6ee0e886682de878ab51e801d3b84f70216676cb3a340596bc85",
        SECTION11_MESH_SHA,
        "8e28fc2dc1f8da09e423ff0a82a8ee69f6545ddc67b1760644a87ef3f738d546",
        "028a45c75402bc1932b35133fe5be13d7f3bc2f668a9ff12faa06ae5c4fe0702",
        "58918d8688e6f2f7094c85c95bddaa06f6400715f898d2a2233a5c35c053f597",
    ),
}


def document(path):
    with path.open(encoding="utf-8-sig") as stream:
        return json.load(stream)


def cruise_folder(store, geometry_sha):
    key = identity({"revision": REVISION, "sha256": geometry_sha, "point": TARGET})
    return store / "a71-sections" / key / "cruise"


def archive_receipts(store, comparison):
    manifest = document(comparison / "comparison.json")
    if (manifest["phase"] != "complete" or manifest["condition"] != TARGET
            or manifest["benchmark_sha256"] != digest(BENCHMARK)):
        raise ValueError("The SU2 comparison does not match the frozen cruise research contract")

    fixed = store / SECTION11_EXPERIMENT
    for pilot in sorted(fixed.glob("alpha-*/diagnostic.json")):
        yield "section-11", SECTION11_SHA, pilot
    baseline = cruise_folder(store, SECTION11_SHA)
    yield from (("section-11", SECTION11_SHA, p)
                for p in sorted(baseline.glob("attempt-*/probe-*/probe.json")))

    for result in manifest["candidates"]:
        name = result["candidate"]
        receipt = result["su2_receipt"]
        if (receipt["candidate"] != name or receipt["status"] != "section_screen_met"
                or receipt["lift_controller"] != LIFT_CONTROLLER or receipt["condition"] != TARGET
                or not re.fullmatch(r"shape-[a-f0-9]{18}", name)
                or not re.fullmatch(r"[a-f0-9]{64}", receipt["section_sha256"])):
            raise ValueError(f"No verified fixed-angle cruise campaign receipt for {name}")
        geometry = receipt["section_sha256"]
        folder = cruise_folder(comparison / name, geometry)
        probes = sorted(folder.glob("attempt-*/probe-*/probe.json"))
        if not probes:
            raise ValueError(f"No preserved fixed-angle snapshot path for {name}")
        yield from ((name, geometry, p) for p in probes)

    # Every refresh can incorporate new cruise geometries once the solver issues a passing receipt.
    for result_path in sorted((store / "a71-sections").glob("*/cruise/result.json")):
        receipt = document(result_path)
        name = receipt.get("candidate", "")
        geometry = receipt.get("section_sha256", "")
        if (receipt.get("status") != "section_screen_met" or receipt.get("lift_controller") != LIFT_CONTROLLER
                or receipt.get("condition") != TARGET or not re.fullmatch(r"shape-[a-f0-9]{18}|wing-[a-f0-9]{14}", name)
                or not re.fullmatch(r"[a-f0-9]{64}", geometry) or cruise_folder(store, geometry) != result_path.parent):
            continue
        for probe in sorted(result_path.parent.glob("attempt-*/probe-*/probe.json")):
            # The original campaign may accept a steady iteration-limit exit. These training labels require convergence.
            log = probe.with_name("console.log").read_text(encoding="utf-8-sig", errors="replace")
            if "All convergence criteria satisfied." in log:
                yield name, geometry, probe


def verify_probe(receipt_path, cold_fields):
    folder = receipt_path.parent
    receipt = document(receipt_path)
    reference = receipt_path.name == "diagnostic.json"
    if reference:
        if receipt.get("solver_exit", receipt.get("returncode")) != 0:
            raise ValueError(f"Archived diagnostic did not exit normally: {receipt_path}")
        angle = receipt.get("angle_deg", receipt.get("alpha_deg"))
        files = receipt.get("files")
        if files is None:
            pin = LEGACY_DIAGNOSTIC_PINS[folder.name]
            if digest(receipt_path) != pin[-1]:
                raise ValueError(f"Diagnostic receipt does not match its preserved SHA: {receipt_path}")
            files = dict(zip(PROBE_FILES, pin[:-1], strict=True))
        if files["airfoil.su2"] != SECTION11_MESH_SHA:
            raise ValueError("The Section-11 diagnostic must use the original fixed mesh")
        sec = receipt.get("elapsed_seconds")
        runtime = float(sec) if sec is not None else float("nan")
        if sec is not None and (not np.isfinite(runtime) or runtime <= 0):
            raise ValueError(f"Invalid archived solver duration: {receipt_path}")
    else:
        if receipt["lift_controller"] != LIFT_CONTROLLER:
            raise ValueError(f"Unexpected lift controller in {receipt_path}")
        angle, files = receipt["alpha_deg"], receipt["files"]
        if files["airfoil.su2"] != receipt["mesh_sha256"]:
            raise ValueError(f"The probe receipt does not bind its mesh: {receipt_path}")
        runtime = float("nan")

    if set(files) != set(PROBE_FILES) or any(digest(folder / name) != sha for name, sha in files.items()):
        raise ValueError(f"SU2 aerodynamic snapshot differs from its file hashes: {receipt_path}")
    history = audited_probe(folder, TARGET, float(angle), files["airfoil.su2"], cold_fields)
    console = (folder / "console.log").read_text(encoding="utf-8-sig", errors="replace")
    if (history["rms_density_log10"] > -7 or "Exit Success (SU2_CFD)" not in console
            or "All convergence criteria satisfied." not in console):
        raise ValueError(f"SU2 snapshot did not complete numerical convergence: {receipt_path}")
    if reference:
        final = receipt.get("final") or receipt["history_last"]
        if any(final[k] != history[v] for k, v in (("CL", "cl"), ("CD", "cd"), ("AoA", "alpha_deg"),
                                                  ("rms[Rho]", "rms_density_log10"))):
            raise ValueError(f"Diagnostic history does not agree with its receipt: {receipt_path}")
    elif history != receipt["history"]:
        raise ValueError(f"Probe history differs from its receipt: {receipt_path}")

    pressures = FREESTREAM_PRESSURE.findall(console)
    if len(pressures) != 1 or not np.isfinite(float(pressures[0])) or float(pressures[0]) <= 0:
        raise ValueError(f"Could not bind SU2 freestream pressure to the conservative restart: {receipt_path}")
    return history, files, float(pressures[0]), runtime


def wall_branches(points, faces):
    adjacent = {}
    for a, b in faces:
        adjacent.setdefault(a, []).append(b)
        adjacent.setdefault(b, []).append(a)
    if len(adjacent) < 8 or any(len(nodes) != 2 or nodes[0] == nodes[1] for nodes in adjacent.values()):
        raise ValueError("Expected one closed airfoil wall in the archived SU2 mesh")
    wall = np.asarray(list(adjacent))
    nose = int(wall[np.argmin(points[wall, 0])])
    x_le, x_te = points[nose, 0], float(points[wall, 0].max())
    chord = x_te - x_le
    if not .99 <= chord <= 1.01:
        raise ValueError("The archived airfoil wall does not use the pinned unit-chord geometry")
    branches = []
    for first in adjacent[nose]:
        prev, current = nose, first
        path = [nose]
        while current != nose and len(path) < len(adjacent):
            path.append(current)
            if points[current, 0] >= x_te - 1e-8:
                break
            next_nodes = adjacent[current]
            prev, current = current, next_nodes[0] if next_nodes[1] == prev else next_nodes[1]
        if points[path[-1], 0] < x_te - 1e-8:
            raise ValueError("Could not trace an archived airfoil surface from nose to trailing edge")
        nodes = np.asarray(path)
        order = np.argsort(points[nodes, 0], kind="stable")
        x, indexes = np.unique((points[nodes[order], 0] - x_le) / chord, return_index=True)
        nodes = nodes[order[indexes]]
        if len(nodes) < 5 or x[0] > SURFACE_X[0] or x[-1] < SURFACE_X[-1]:
            raise ValueError("Airfoil surface does not bracket the common chordwise grid")
        y = np.interp(SURFACE_X, x, (points[nodes, 1] - points[nose, 1]) / chord)
        branches.append((nodes, x, y))
    branches.sort(key=lambda result: float(result[2].mean()), reverse=True)
    if np.any(branches[0][2] <= branches[1][2]):
        raise ValueError("The interpolated archived upper and lower airfoil surfaces cross")
    return branches


def restart_pressure(path, points):
    names = ("PointID", "x", "y", "Density", "Momentum_x", "Momentum_y", "Energy")
    with path.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        if not set(names).issubset(rows.fieldnames or ()):
            raise ValueError(f"Missing conservative SU2 fields in {path}")
        values = np.asarray([[float(row[name]) for name in names] for row in rows])
    if values.shape != (len(points), len(names)) or not np.isfinite(values).all():
        raise ValueError(f"Incomplete or nonfinite SU2 restart: {path}")
    values = values[np.argsort(values[:, 0])]
    if (not np.array_equal(values[:, 0], np.arange(len(points)))
            or not np.allclose(values[:, 1:3], points[:, :2], rtol=2e-7, atol=2e-9)
            or np.any(values[:, 3] <= 0)):
        raise ValueError(f"Restart points or densities do not match the archived mesh: {path}")
    state = values[:, 3:]
    pressure = (GAMMA - 1) * (state[:, 3] - np.sum(state[:, 1:3] ** 2, axis=1) / (2 * state[:, 0]))
    if not np.isfinite(pressure).all() or np.any(pressure <= 0):
        raise ValueError(f"SU2 conservative restart produced unphysical pressure: {path}")
    return pressure


def load_cases(store=STORE, comparison=None):
    """Return aligned Cp snapshot rows, grouped by exact input section SHA-256."""
    store = Path(store)
    comparison = Path(comparison) if comparison is not None else store.parent / PRIOR_DRAG_COMPARISON
    template = store / SECTION11_EXPERIMENT / "alpha-0.500" / "case.cfg"
    cold_fields = deck_fields(template)
    if (float(cold_fields["MACH_NUMBER"]) != TARGET["mach"]
            or float(cold_fields["REYNOLDS_NUMBER"]) != TARGET["reynolds"]
            or cold_fields["SOLVER"] != "RANS" or cold_fields["KIND_TURB_MODEL"] != "SA"
            or cold_fields["FIXED_CL_MODE"] != "NO" or float(cold_fields.get("GAMMA_VALUE", GAMMA)) != GAMMA
            or cold_fields.get("FLUID_MODEL", "STANDARD_AIR") not in {"STANDARD_AIR", "IDEAL_GAS"}):
        raise ValueError("The archived SU2 deck differs from the pinned ideal-gas cruise conditions")

    descriptors, fields, qoi, groups, runtimes, sources = [], [], [], [], [], []
    known, meshes = set(), {}
    for name, geometry, receipt in archive_receipts(store, comparison):
        history, files, freestream, runtime = verify_probe(receipt, cold_fields)
        angle = history["alpha_deg"]
        key = geometry, round(angle, 8)
        if key in known:
            continue
        known.add(key)
        folder = receipt.parent
        checksum = files["airfoil.su2"]
        if checksum not in meshes:
            points, _, faces = mesh_sections(folder / "airfoil.su2", WALL)
            meshes[checksum] = points, wall_branches(points, faces)
        points, (upper, lower) = meshes[checksum]
        pressure = restart_pressure(folder / "restart_flow.csv", points)
        dynamic_pressure = .5 * GAMMA * freestream * TARGET["mach"] ** 2
        cp = (pressure - freestream) / dynamic_pressure
        fields.append(np.concatenate([np.interp(SURFACE_X, x, cp[nodes]) for nodes, x, _ in (upper, lower)]))
        camber = .5 * (upper[2] + lower[2])
        area = np.trapezoid(upper[2] - lower[2], SURFACE_X)
        descriptors.append([angle, *np.interp([.25, .50, .75], SURFACE_X, camber), area])
        qoi.append([history["cl"], history["cd"]])
        groups.append(geometry)
        runtimes.append(runtime)
        sources.append({"candidate": name, "section_sha256": geometry, "receipt": str(receipt),
                        "receipt_sha256": digest(receipt), "files": files,
                        "runtime_receipt": str(receipt) if np.isfinite(runtime) else None})
    if not descriptors:
        raise ValueError("No converged archived SU2 snapshots matched the pinned cruise contract")
    return {
        "x": np.asarray(descriptors), "fields": np.asarray(fields), "qoi": np.asarray(qoi),
        "groups": np.asarray(groups), "runtime_s": np.asarray(runtimes), "sources": sources,
        "surface_x": SURFACE_X.copy(), "surface_order": ("upper", "lower"),
        "feature_names": FEATURE_NAMES, "qoi_names": QOI_NAMES, "field_name": "surface_cp",
        "condition": {"mach": TARGET["mach"], "reynolds": TARGET["reynolds"], "solver": "SU2 RANS SA"},
    }

