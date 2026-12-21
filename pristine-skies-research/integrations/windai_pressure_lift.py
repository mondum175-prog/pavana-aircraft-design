"""Audit lift from the pressure reconstructed on the native HAM2D wall mesh."""

import argparse
import json
from pathlib import Path

import numpy as np

from ps.core import digest, save
from .airfoil_data_subsonic import ALPHA, SOURCE_ETAG
from .windai_field_pilot import BRANCH, MACH, REPORT, STORE


GAMMA = 1.4
WALL_BUFFER = 3.5e-6


def pressure_force(points, cp):
    """Integrate pressure force on ordered chord-normalized wall coordinates."""
    following = np.roll(points, -1, axis=0)
    delta = following - points
    area2 = np.sum(points[:, 0] * following[:, 1] - points[:, 1] * following[:, 0])
    if not np.isfinite(area2) or abs(area2) < 1e-10:
        raise ValueError("The wall does not bound an airfoil section")
    normal_area = np.sign(area2) * np.column_stack((delta[:, 1], -delta[:, 0]))
    return -0.5 * (cp + np.roll(cp, -1)) @ normal_area


def audit(shard):
    import shapely

    receipt = json.loads(shard.with_suffix(".json").read_bytes())
    file_hash = digest(shard)
    if receipt.get("sha256") != file_hash or receipt.get("etag") != SOURCE_ETAG or receipt.get("branch") != BRANCH:
        raise ValueError("The field shard does not match its pinned source receipt")
    with np.load(shard, allow_pickle=False) as field:
        x, y, rho, u_momentum, v_momentum, energy, lift, alpha = (
            field[key] for key in ("x", "y", "rho", "rho_u", "rho_v", "e", "cl", "alpha"))
        polygon = shapely.Polygon(field["landmarks"])
    if not np.array_equal(alpha, ALPHA) or not polygon.is_valid:
        raise ValueError("The angle schedule or wall geometry cannot be audited")
    surface = polygon.buffer(WALL_BUFFER)
    shapely.prepare(surface)
    points = []
    for j, incidence in enumerate(alpha):
        xy = shapely.points(x[:, j], y[:, j])
        wall = np.flatnonzero(shapely.contains(surface, xy))
        if len(wall) < 100:
            raise ValueError(f"Too few wall points for {incidence} degrees")
        wall = wall[np.argsort(shapely.line_locate_point(polygon.exterior, xy[wall]), kind="stable")]
        if np.any(rho[wall, j] <= 0):
            raise ValueError("Wall density must be positive")
        kinetic = (u_momentum[wall, j] ** 2 + v_momentum[wall, j] ** 2) / (2 * rho[wall, j])
        pressure = (GAMMA - 1) * (energy[wall, j] - kinetic)
        if not (np.isfinite(pressure).all() and (pressure > 0).all()):
            raise ValueError("Invalid reconstructed wall pressure")
        cp = (pressure - 1 / GAMMA) / (0.5 * MACH**2)
        force = pressure_force(np.column_stack((x[wall, j], y[wall, j])), cp)
        angle = np.deg2rad(incidence)
        computed = float(force @ np.array([-np.sin(angle), np.cos(angle)]))
        points.append({"alpha_deg": int(incidence), "reference_cl": float(lift[j]), "pressure_only_cl": computed,
                       "error": computed - float(lift[j]), "wall_nodes": len(wall)})
    error = np.asarray([point["error"] for point in points])
    return {"shape": receipt["shape"], "field_sha256": file_hash, "cases": len(points),
            "mae_cl": float(np.abs(error).mean()), "rmse_cl": float(np.sqrt((error**2).mean())), "points": points}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=Path, nargs="+", default=[STORE / "turb-re3m-1770.npz"])
    parser.add_argument("--output", type=Path, default=REPORT.with_name("pressure-lift-audit.json"))
    args = parser.parse_args(argv)
    shapes = [audit(shard) for shard in args.shard]
    report = {"schema": "pavana-windai-surface-pressure-lift-v1", "branch": BRANCH, "source_etag": SOURCE_ETAG,
              "gamma": GAMMA, "mach": MACH, "wall_buffer_chord": WALL_BUFFER,
              "scope": "Pressure-only lift on source CFD fields. Surrogate force accuracy and viscous drag require separate validation.",
              "method": "Ideal-gas pressure from conserved variables. Integrate wall pressure over the closed outline and project perpendicular to freestream.",
              "shapes": shapes}
    save(args.output, report)
    for shape in shapes:
        print(f"Shape {shape['shape']}: pressure-only lift MAE {shape['mae_cl']:.8f}")


if __name__ == "__main__":
    main()
