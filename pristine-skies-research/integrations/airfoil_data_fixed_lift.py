"""Build a fixed-lift benchmark from the local, pinned SuperFoil FT assets."""

import argparse
from hashlib import file_digest
import json
from math import comb
from pathlib import Path

import numpy as np
from numpy.polynomial import Polynomial


REPOSITORY = "https://huggingface.co/datasets/yunplus/SuperFoil"
REVISION = "4618985a2ba6177c67dd620663db59233f066bc7"
PAPER = "https://doi.org/10.2514/1.J061972"
ASSETS = {
    "ft-cst.npy": ("cst.npy", "2a5942f5cd9fa1a07ce9010f2630c917c94acb4a7f31956c13c1c982112ded4c"),
    "ft-index.npy": ("index.npy", "01cf2ad383204f4980a95d56261fdc3bfdd41b994f8b2bb25a08997bf01d4dc0"),
}
MACH = 0.76
REYNOLDS = 5_000_000
DECLARED_CL = np.arange(60, 101, 4, dtype=np.float64) / 100
CONDITION_NAMES = ("mach", "reynolds", "target_cl")
OUTPUT_NAMES = ("cl", "cd", "alpha_deg")


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def positive_cst_thickness(coefficients):
    """Check the Bernstein thickness polynomial before adding the positive class function."""
    x = Polynomial((0.0, 1.0))
    degree = len(coefficients) - 1
    curve = sum(value * comb(degree, order) * x**order * (1 - x)**(degree - order)
                for order, value in enumerate(coefficients))
    if min(curve(0.0), curve(1.0)) <= 0:
        return False
    stationary = curve.deriv().roots()
    inside = stationary.real[(abs(stationary.imag) < 1e-9) & (0 < stationary.real) & (stationary.real < 1)]
    return bool(np.all(curve(inside) > 0))


def normalize(source_dir, output_dir, points=129):
    source_dir, output_dir = Path(source_dir), Path(output_dir)
    if points < 17:
        raise ValueError("Use at least 17 chordwise stations per surface")
    sources = {}
    for name, (remote, expected) in ASSETS.items():
        path = source_dir / name
        if sha256(path) != expected:
            raise ValueError(f"Published checksum mismatch for {path}")
        sources[name] = {"url": f"{REPOSITORY}/resolve/{REVISION}/FT/{remote}",
                         "bytes": path.stat().st_size, "sha256": expected}

    coefficients = np.load(source_dir / "ft-cst.npy", allow_pickle=False)
    index = np.load(source_dir / "ft-index.npy", allow_pickle=False)
    if coefficients.shape != (1498, 14) or index.shape != (16478, 10):
        raise ValueError("Unexpected dimensions for the pinned FT files")
    if not np.isfinite(coefficients).all() or not np.isfinite(index).all() or np.any(index[:, 8] <= 0):
        raise ValueError("The source contains non-finite values or nonpositive drag")
    native_id, level = index[:, 0].astype(int), index[:, 1].astype(int)
    if not np.array_equal(index[:, :2], np.column_stack((native_id, level))):
        raise ValueError("Geometry or commanded lift index is not integer-valued")
    ids, ordinal = np.unique(native_id, return_inverse=True)
    expected_ids = np.delete(np.arange(1500), (759, 1093))
    if (not np.array_equal(ids, expected_ids) or not np.array_equal(native_id, np.repeat(expected_ids, 11))
            or not np.array_equal(level, np.tile(np.arange(11), len(expected_ids)))):
        raise ValueError("Published case order differs from the anchored CST row ordering")
    if not (np.all(index[:, 2] == 5) and np.all(index[:, 5] == MACH) and np.all(index[:, 6] == 0.8)):
        raise ValueError("Unexpected reference configuration in the pinned index")

    cst = coefficients.reshape(-1, 2, 7)
    valid = np.array([positive_cst_thickness(delta) for delta in cst[:, 0] - cst[:, 1]])
    keep = valid[ordinal]
    x = (1 - np.cos(np.linspace(0, np.pi, points))) * 0.5
    basis = np.stack([comb(6, order) * x**(order + 0.5) * (1 - x)**(7 - order) for order in range(7)])
    geometry = (cst @ basis).astype(np.float32)
    shape = geometry[ordinal[keep]]
    if not np.all(shape[:, 0, 1:-1] > shape[:, 1, 1:-1]):
        raise ValueError("Sampled coordinates do not preserve positive interior thickness")
    if len(np.unique(geometry[valid], axis=0)) != int(valid.sum()):
        raise ValueError("An identical contour maps to multiple geometry groups")
    commanded = DECLARED_CL[level]
    conditions = np.column_stack((np.full(len(index), MACH), np.full(len(index), REYNOLDS), commanded))
    outputs = index[:, [7, 8, 3]]
    tracking_error = outputs[:, 0] - commanded

    output_dir.mkdir(parents=True, exist_ok=True)
    name = "superfoil_ft.npz"
    npz = output_dir / name
    pending = npz.with_suffix(".npz.part")
    with pending.open("wb") as stream:
        np.savez_compressed(stream, shape=shape, x=x, conditions=conditions[keep], outputs=outputs[keep],
                            group_ids=np.array([f"superfoil-ft-{number}" for number in native_id[keep]]),
                            condition_names=np.array(CONDITION_NAMES), output_names=np.array(OUTPUT_NAMES),
                            source_row=np.flatnonzero(keep), source_geometry_id=native_id[keep],
                            source_cst_row=ordinal[keep], cl_tracking_error=tracking_error[keep])
    pending.replace(npz)

    thickness = (geometry[valid, 0] - geometry[valid, 1]).max(axis=1)
    manifest = {
        "dataset": "SuperFoil FT (A-1)", "dataset_doi": "10.57967/hf/9139", "source": REPOSITORY,
        "dataset_authors": ["Runze Li", "Yunjia Yang"], "source_revision": REVISION,
        "publication": PAPER, "publication_open_copy": "https://arxiv.org/pdf/2204.07934#page=7",
        "license": "CC-BY-SA-4.0", "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
        "changes": "Decoded published upper and lower CST terms on a common cosine grid; omitted geometries with nonpositive interior thickness; retained index lift, drag, and angle-of-attack values unchanged.",
        "source_assets": sources, "output_npz": name, "output_sha256": sha256(npz),
        "rows": int(keep.sum()), "geometry_groups": int(valid.sum()), "rows_per_geometry": 11,
        "raw_rows": len(index), "raw_geometry_groups": len(ids),
        "excluded_rows_nonpositive_thickness": int((~keep).sum()),
        "excluded_geometries_nonpositive_thickness": int((~valid).sum()),
        "index_mapping": "CST rows use the sorted ordinal of native IDs from 0 to 1499, omitting 759 and 1093. Every geometry has all 11 lift levels in source order.",
        "geometry_coordinate_basis": "Two sixth-degree Bernstein polynomials times sqrt(x)*(1-x), coefficient rows upper seven then lower seven. No rescaling or tail changes.",
        "geometry_source_anchors": {
            "volume_url": f"{REPOSITORY}/resolve/{REVISION}/FT/data_vol.npy",
            "source_rows": [0, 11, 8350, 16477], "native_geometry_ids": [0, 1, 760, 1499],
            "observation": "Small public HTTP byte ranges confirmed both wall trailing edges coincide and support the ordinal mapping. No volume fields are needed to regenerate the benchmark.",
        },
        "source_nominal_t_c": 0.095, "sampled_positive_geometry_t_c_min_max": [float(thickness.min()), float(thickness.max())],
        "conditions": {"mach": MACH, "reynolds": REYNOLDS, "target_cl": DECLARED_CL.tolist()},
        "condition_names": list(CONDITION_NAMES), "output_names": list(OUTPUT_NAMES),
        "labels": {"cl": "achieved source CFD lift, index column 7", "cd": "source CFD drag, index column 8",
                   "alpha_deg": "achieved source CFD angle of attack in degrees, index column 3", "cm": None},
        "commanded_lift_trace": {"retained_median_abs": float(np.median(abs(tracking_error[keep]))),
                                  "retained_p95_abs": float(np.quantile(abs(tracking_error[keep]), 0.95)),
                                  "retained_max_abs": float(np.max(abs(tracking_error[keep]))),
                                  "retained_count_abs_error_above_0_01": int((abs(tracking_error[keep]) > 0.01).sum())},
        "surface_order": ["upper", "lower"], "grid_points_per_surface": points,
        "scope": "Two-dimensional CFL3D RANS with SST modeling. Mach and Reynolds number are fixed and support only this exact regime. Commanded CL is an input; achieved CL is a distinct label. Split whole geometry groups. There are no independently converged new solves or pitching moment labels in this extract.",
    }
    manifest_path = output_dir / "manifest.json"
    pending = manifest_path.with_suffix(".json.part")
    pending.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending.replace(manifest_path)
    return manifest


def main():
    root = Path(__file__).resolve().parents[3] / "work/airfoil_tandem"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-dir", type=Path, default=root / "transonic")
    parser.add_argument("--output-dir", type=Path, default=root / "transonic_fixed_lift")
    parser.add_argument("--points", type=int, default=129)
    args = parser.parse_args()
    result = normalize(args.source_dir, args.output_dir, args.points)
    print(json.dumps({key: result[key] for key in ("rows", "geometry_groups", "output_sha256")}))


if __name__ == "__main__":
    main()
