"""Measure the Abdul-Kaiyoom et al. wall-flow direction indicator."""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import numpy as np

from ps.core import digest, save, utc


SOURCE = "https://doi.org/10.2514/1.C037365"
METHOD = "abdul-kaiyoom-directional-separation-v1"
SOLVERS = ("su2", "adflow", "openfoam", "fun3d")


def unit(values, label):
    length = np.linalg.norm(values, axis=-1, keepdims=True)
    if np.any(~np.isfinite(length)) or np.any(length <= 0):
        raise ValueError(f"{label} must have finite nonzero magnitude")
    return values / length


def measure(normals, adjacent_velocity, area, freestream, sweep_deg=0.0):
    """Area-average half the angular cosine loss on selected wet faces."""
    normals = np.asarray(normals, dtype=np.float64)
    velocity = np.asarray(adjacent_velocity, dtype=np.float64)
    area = np.asarray(area, dtype=np.float64)
    inflow = np.asarray(freestream, dtype=np.float64)
    sweep = np.deg2rad(np.asarray(sweep_deg, dtype=np.float64))
    if (normals.ndim != 2 or normals.shape[1] != 3 or not len(normals) or velocity.shape != normals.shape
            or area.shape != (len(normals),) or inflow.shape != (3,) or sweep.shape not in ((), area.shape)):
        raise ValueError("Expected face normals, adjacent velocity and area on the same three-axis wall grid")
    if not np.isfinite(area).all() or np.any(area <= 0) or not np.isfinite(sweep).all():
        raise ValueError("Wall areas must be positive and sweep angles finite")
    normal = unit(normals, "Wall normals")
    velocity = unit(velocity, "First fluid-cell velocity")
    inflow = unit(inflow, "Freestream")
    tangent = unit(inflow - (normal @ inflow)[:, None] * normal, "Projected freestream")
    cross = np.cross(tangent, normal)
    desired = np.cos(sweep)[..., None] * tangent + np.sin(sweep)[..., None] * cross
    cosine = np.clip(np.einsum("ij,ij->i", desired, velocity), -1.0, 1.0)
    indicator = .5 * (1.0 - cosine)
    return {"area_weighted_indicator": float(np.average(indicator, weights=area)),
            "face_count": int(len(area)), "area_or_length": float(np.sum(area)),
            "maximum_face_indicator": float(max(indicator))}


def mesh_sections(path, marker):
    with path.open(encoding="utf-8") as stream:
        lines = iter(line.split("%", 1)[0].strip() for line in stream)
        points, cells, faces = None, None, None
        for line in lines:
            parts = line.split("=", 1)
            if len(parts) != 2:
                continue
            key, value = (x.strip() for x in parts)
            if key in {"NZONE", "NZONE_MESH"} and int(value) != 1:
                raise ValueError("Use a single-zone SU2 mesh")
            if key == "NDIME" and int(value) != 2:
                raise ValueError("The SU2 restart adapter expects a 2D section mesh")
            if key == "NELEM":
                cells = []
                width = {5: 3, 9: 4}
                for _ in range(int(value)):
                    row = next(lines).split()
                    count = width[int(row[0])]
                    cells.append(tuple(int(i) for i in row[1:count + 1]))
                    if len(cells[-1]) != count:
                        raise ValueError("Truncated SU2 volume cell")
            if key == "NPOIN":
                rows = [next(lines).split() for _ in range(int(value.split()[0]))]
                points = np.array([[float(row[0]), float(row[1]), 0.] for row in rows])
                if any(len(row) not in (2, 3, 4) for row in rows):
                    raise ValueError("Unexpected SU2 point row width")
                for i, row in enumerate(rows):
                    # Two-dimensional meshes can still carry a zero Z ordinate.
                    if (len(row) == 4 and (float(row[2]) != 0 or int(row[3]) != i)
                            or len(row) == 3 and float(row[2]) not in (0, i)):
                        raise ValueError("SU2 point IDs do not match point ordering")
            if key == "MARKER_TAG" and value == marker:
                label, count = next(lines).split("=", 1)
                if label.strip() != "MARKER_ELEMS" or faces is not None:
                    raise ValueError("Unexpected SU2 wall marker table")
                faces = []
                for _ in range(int(count)):
                    row = next(lines).split()
                    if row[0] != "3" or len(row) < 3:
                        raise ValueError("Expected line edges on the SU2 section wall")
                    faces.append(tuple(map(int, row[1:3])))
    if points is None or not np.isfinite(points).all() or not cells or not faces:
        raise ValueError(f"SU2 mesh lacks finite point/cell data or wall tag {marker!r}")
    if any(i < 0 or i >= len(points) for cell in (*cells, *faces) for i in cell):
        raise ValueError("SU2 mesh connectivity references an invalid point")
    return points, cells, faces


def restart_velocity(path, points):
    """Read conservative SU2 nodal flow, binding coordinates and IDs to the mesh."""
    with path.open(newline="", encoding="utf-8-sig") as stream:
        reader = csv.DictReader(stream)
        by_key = {k.strip().lower(): k for k in reader.fieldnames or ()}
        expected = ("pointid", "x", "y", "density", "momentum_x", "momentum_y")
        if not all(k in by_key for k in expected):
            raise ValueError("SU2 restart CSV lacks PointID, coordinates, density or momentum")
        state = np.full((len(points), 3), np.nan)
        for row in reader:
            values = [row[by_key[k]] for k in expected]
            i = int(values[0])
            if not 0 <= i < len(points) or np.isfinite(state[i, 0]):
                raise ValueError("SU2 restart includes an invalid or duplicate point ID")
            x, y, density, mx, my = map(float, values[1:])
            if density <= 0 or not np.allclose(points[i, :2], [x, y], rtol=2e-7, atol=2e-9):
                raise ValueError("SU2 restart density or point coordinates differ from the mesh")
            state[i] = density, mx, my
    if not np.isfinite(state).all():
        raise ValueError("SU2 restart is incomplete or nonfinite")
    return state


def su2_section(mesh, restart, marker, freestream, side):
    points, cells, faces = mesh_sections(mesh, marker)
    state = restart_velocity(restart, points)
    adjacency = {tuple(sorted(edge)): [] for edge in faces}
    if len(adjacency) != len(faces):
        raise ValueError("SU2 wall faces are duplicated")
    for cell in cells:
        for a, b in zip(cell, (*cell[1:], cell[0]), strict=True):
            key = tuple(sorted((a, b)))
            if key in adjacency:
                adjacency[key].append(cell)

    normals, velocities, lengths = [], [], []
    for (a, b), incident in adjacency.items():
        if len(incident) != 1:
            raise ValueError("Every solid wall face needs one adjacent volume cell")
        edge = points[b] - points[a]
        normal = np.array([-edge[1], edge[0], 0.])
        nodes = np.asarray(incident[0])
        interior = points[nodes].mean(0) - (points[a] + points[b]) * .5
        orientation = float(normal @ interior)
        if orientation == 0:
            raise ValueError("Wall face is degenerate or lies on its adjacent cell center")
        normal = np.sign(orientation) * normal
        if (side == "upper" and normal[1] <= 0) or (side == "lower" and normal[1] >= 0):
            continue
        density, mx, my = state[nodes].mean(0)
        normals.append(normal)
        velocities.append([mx / density, my / density, 0.])
        lengths.append(np.linalg.norm(edge))
    return measure(normals, velocities, lengths, freestream)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_subparsers(dest="mode", required=True)
    faces = mode.add_parser("faces", help="Evaluate cell-centered RANS face samples")
    faces.add_argument("--solver", required=True, choices=SOLVERS)
    faces.add_argument("--data", required=True, type=Path,
                       help="NPZ containing normals, adjacent_velocity, area, freestream and optional sweep_deg")
    section = mode.add_parser("su2-section", help="Evaluate a 2D SU2 conservative restart")
    section.add_argument("--mesh", required=True, type=Path)
    section.add_argument("--restart", required=True, type=Path)
    section.add_argument("--marker", required=True)
    section.add_argument("--side", choices=("upper", "lower", "all"), default="upper")
    section.add_argument("--alpha-deg", required=True, type=float)
    for sub in (faces, section):
        sub.add_argument("--output", required=True, type=Path)
    args = parser.parse_args(argv)
    try:
        if args.mode == "faces":
            with np.load(args.data, allow_pickle=False) as data:
                report = measure(data["normals"], data["adjacent_velocity"], data["area"], data["freestream"],
                                 data["sweep_deg"] if "sweep_deg" in data else 0.)
            solver, inputs = args.solver, [args.data]
            sampling = "Caller-supplied first volume-cell centers for the selected wall faces"
        else:
            a = np.deg2rad(args.alpha_deg)
            report = su2_section(args.mesh, args.restart, args.marker, [np.cos(a), np.sin(a), 0.], args.side)
            solver, inputs = "su2", [args.mesh, args.restart]
            sampling = "First adjacent element centroid from mean conservative point state; selected by outward normal"
        save(args.output, {**report, "method": METHOD, "source": SOURCE, "solver": solver, "sampling": sampling,
                           "input_sha256": {p.name: digest(p) for p in inputs}, "updated_utc": utc(),
                           "status": "indicator_evaluated", "scope": "Surface diagnostic; convergence and aircraft acceptance independent"})
    except (OSError, ValueError, KeyError, StopIteration) as error:
        print(f"Separation unavailable: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
