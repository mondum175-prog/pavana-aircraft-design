"""Build a deterministic PointNet input from an existing OpenVSP surface export."""

import argparse
import hashlib
import io
import os
from pathlib import Path
import sys
from tempfile import NamedTemporaryFile

import numpy as np

PROJECT = Path(__file__).resolve().parents[1]
CAMPAIGN = PROJECT / "artifacts" / "master_campaign"
GEOMETRY = CAMPAIGN / "geometry_screen" / "cad" / "cc543d975a65313d1099"
OUTPUT = CAMPAIGN / "point_cloud"
SOURCE_CUTOFF_M2 = 1e-12  # Matches ps.geometry's report for the source STL.
POINT_COUNT = 8192
SEED = 197
POINT_FIELDS = ["x_m", "y_m", "z_m", "normal_x", "normal_y", "normal_z"]

if str(PROJECT) not in sys.path:
    sys.path.insert(0, str(PROJECT))

from ps.core import digest, identity, read, save
from ps.geometry import triangles


def verified_surface(folder):
    manifest = read(folder / "geometry.json")
    if manifest["execution"]["status"] != "completed":
        raise ValueError("Geometry export did not complete")
    if manifest["reference"]["axis"] != "x aft, y starboard, z up; metres":
        raise ValueError("Surface axes or units do not match the pilot convention")
    if identity(manifest["parameters"]) != manifest["parameter_sha256"]:
        raise ValueError("Geometry parameter hash differs from its manifest")

    checksums = {name: digest(folder / name) for name in ("model.vsp3", "native.stl")}
    if checksums["model.vsp3"] != manifest["model_sha256"]:
        raise ValueError("OpenVSP model does not match its geometry manifest")
    if any(checksum != manifest["file_hashes"][name] for name, checksum in checksums.items()):
        raise ValueError("Native model or STL differs from its committed checksum")

    faces = triangles(folder / "native.stl")
    if len(faces) != manifest["triangles"] or not np.isfinite(faces).all():
        raise ValueError("STL triangle count or coordinates fail the geometry manifest")
    points = faces.reshape(-1, 3)
    bounds = np.vstack((points.min(axis=0), points.max(axis=0)))
    if not np.array_equal(bounds, manifest["native_bounds_m"]):
        raise ValueError("STL bounds differ from its geometry manifest")
    provenance = {
        "source_geometry_directory": str(folder.resolve().relative_to(PROJECT)).replace(os.sep, "/"),
        "geometry_manifest_sha256": digest(folder / "geometry.json"),
        "native_file_sha256": checksums,
        "geometry_revision": manifest["geometry_revision"],
        "family": manifest["family"],
        "parameter_sha256": manifest["parameter_sha256"],
        "axis_and_units": manifest["reference"]["axis"],
        "native_bounds_m": bounds.tolist(),
    }
    return faces, provenance, manifest["degenerate_triangles"]


def sample_surface(faces, count, seed):
    cross = np.cross(faces[:, 1] - faces[:, 0], faces[:, 2] - faces[:, 0])
    lengths = np.linalg.norm(cross, axis=1)
    areas = lengths / 2
    if not np.isfinite(areas).all():
        raise ValueError("Surface has non-finite triangle area")
    valid = areas >= SOURCE_CUTOFF_M2
    retained = np.flatnonzero(valid)
    if not len(retained):
        raise ValueError("No sampleable surface triangles")
    cumulative_area = np.cumsum(areas[retained], dtype=np.float64)
    rng = np.random.Generator(np.random.PCG64(seed))
    weighted_positions = np.minimum(rng.random(count) * cumulative_area[-1], np.nextafter(cumulative_area[-1], 0))
    triangle_index = retained[np.searchsorted(cumulative_area, weighted_positions, side="right")]
    local = rng.random((count, 2))
    root = np.sqrt(local[:, 0])
    barycentric = np.column_stack((1 - root, root * (1 - local[:, 1]), root * local[:, 1]))
    positions = np.einsum("ni,nij->nj", barycentric, faces[triangle_index])
    normals = cross[triangle_index] / lengths[triangle_index, None]
    arrays = {
        "points": np.column_stack((positions, normals)).astype(np.float32),
        "triangle_index": triangle_index.astype(np.int32),
        "barycentric_weights": barycentric,
        "valid_triangle_mask": valid,
    }
    if (not np.isfinite(arrays["points"]).all() or not np.all(valid[triangle_index])
            or not np.allclose(np.linalg.norm(arrays["points"][:, 3:], axis=1), 1, rtol=0, atol=2e-7)):
        raise ValueError("Sampled points or normals failed geometric checks")
    return arrays, areas


def archive_bytes(arrays):
    buffer = io.BytesIO()
    np.savez_compressed(buffer, **arrays)
    return buffer.getvalue()


def prepare(folder):
    faces, source, expected_exclusions = verified_surface(folder)
    arrays, areas = sample_surface(faces, POINT_COUNT, SEED)
    excluded = np.flatnonzero(~arrays["valid_triangle_mask"])
    if len(excluded) != expected_exclusions:
        raise ValueError("Degenerate mask differs from the source geometry manifest")
    archive = archive_bytes(arrays)
    unique_faces = np.unique(arrays["triangle_index"])
    metadata = {
        "evidence_class": "geometry-only representation",
        "optimizer_eligible": False,
        "source": source,
        "generator_sha256": digest(Path(__file__)),
        "numpy": np.__version__,
        "rng": "NumPy PCG64",
        "seed": SEED,
        "sampler": "Area-weighted triangle selection with replacement; square-root barycentric area sampling.",
        "point_count": POINT_COUNT,
        "columns": POINT_FIELDS,
        "shape": list(arrays["points"].shape),
        "normal_convention": "Unit facet normals from STL vertex winding. Global orientation is unverified.",
        "triangle_index_convention": "Zero-based facet order in original native.stl.",
        "triangle_count": len(faces),
        "retained_triangle_count": len(faces) - len(excluded),
        "total_sampleable_stl_facet_area_m2": float(areas[arrays["valid_triangle_mask"]].sum()),
        "sampled_distinct_triangles": len(unique_faces),
        "degenerate_triangle_exclusions": {
            "criterion": f"Triangle area below {SOURCE_CUTOFF_M2:g} square metres",
            "original_zero_based_indices": excluded.tolist(),
            "original_areas_m2": areas[excluded].tolist(),
        },
        "npz_sha256": hashlib.sha256(archive).hexdigest(),
        "solver_calls": 0,
        "component_intersection_status": "unresolved",
        "volumetric_flow_field_status": "unresolved",
        "limitations": [
            "Sampling uses the native tessellation, which may include intersecting or interior surfaces.",
            "Facet area totals are sampling weights, not an independently validated wetted area.",
            "No watertightness, intersection check, flow labels, or aerodynamic coefficients are inferred.",
        ],
    }
    return archive, metadata


def write_archive(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile("wb", dir=path.parent, delete=False) as handle:
        handle.write(payload)
    os.replace(handle.name, path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="Regenerate in memory and verify byte-identical archives")
    args = parser.parse_args()
    archive, metadata = prepare(GEOMETRY)
    archive_path = OUTPUT / "b00_surface_points.npz"
    manifest_path = OUTPUT / "point_cloud.json"
    if not args.check:
        write_archive(archive_path, archive)
        save(manifest_path, metadata)
    if archive_path.read_bytes() != archive or read(manifest_path) != metadata:
        raise ValueError("Persisted point cloud differs from the deterministic rebuild")
    if not args.check:
        save(OUTPUT / "campaign_summary.json", {
            "evidence": "Combined B00 OpenVSP surface point representation",
            "point_count": metadata["point_count"],
            "point_columns": metadata["columns"],
            "source_triangle_count": metadata["triangle_count"],
            "excluded_near_zero_area_triangles": len(metadata["degenerate_triangle_exclusions"]["original_zero_based_indices"]),
            "sampled_distinct_triangles": metadata["sampled_distinct_triangles"],
            "deterministic_npz_sha256": metadata["npz_sha256"],
            "solver_calls": 0,
            "optimizer_eligible": False,
            "limitations": [
                "Source hashes verified and CAD unchanged. Samples follow the existing native STL surface tessellation.",
                "Component intersections, watertightness, and volumetric flow remain unresolved.",
                "No aerodynamic labels were generated.",
            ],
        })
    print(manifest_path)


if __name__ == "__main__":
    main()
