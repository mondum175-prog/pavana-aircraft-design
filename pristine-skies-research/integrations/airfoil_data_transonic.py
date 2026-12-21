"""Normalize the SuperFoil VT-DD transonic RANS surface dataset for PAVANA."""

import argparse
from hashlib import file_digest
import json
from pathlib import Path
from shutil import copyfileobj
from urllib.request import urlopen

import numpy as np


REPOSITORY = "https://huggingface.co/datasets/yunplus/SuperFoil"
REVISION = "4618985a2ba6177c67dd620663db59233f066bc7"
PAPER = "https://doi.org/10.1007/s00158-026-04259-0"
LICENSE = "https://creativecommons.org/licenses/by-sa/4.0/"
ASSETS = {
    "vt-dd-index.npy": ("VT/VT-DD/index.npy", "0ba52b1d92874a8463b889d7d9ac1716889c8ffeefbd24a6ca86ac425447e675"),
    "vt-dd-surface.npy": ("VT/VT-DD/data.npy", "90310a9b4d34c4f45020b2697b0bd4e2861769570c608e551589fb9d79fab082"),
}
CONDITION_NAMES = ("mach", "alpha_deg", "reynolds")
OUTPUT_NAMES = ("cl", "cd", "cm")
REYNOLDS = 20_000_000
MACH, REFERENCE_CL, ALPHA, PUBLISHED_CD, GEOMETRY_ID, TMAX = 3, 6, 9, 10, 11, 12


def sha256(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def source_assets(directory, download=False):
    files = {}
    for local_name, (remote_name, expected_hash) in ASSETS.items():
        path = directory / local_name
        url = f"{REPOSITORY}/resolve/{REVISION}/{remote_name}?download=true"
        if download and not path.exists():
            pending = path.with_suffix(".npy.part")
            with urlopen(url, timeout=30) as response, pending.open("wb") as stream:
                copyfileobj(response, stream)
            if sha256(pending) != expected_hash:
                raise ValueError(f"Published checksum mismatch for {remote_name}")
            pending.replace(path)
        if not path.is_file():
            raise FileNotFoundError(f"Missing {path}. Pass --download to acquire the pinned publication files.")
        if sha256(path) != expected_hash:
            raise ValueError(f"Published checksum mismatch for {path}")
        files[local_name] = {"url": url, "sha256": expected_hash, "bytes": path.stat().st_size}
    return files


def publisher_grid():
    # cfdpost.utils.clustcos defaults, used by the publisher's multipoint API.
    start, end = 0.0079 * np.pi, 0.96 * np.pi
    return (np.cos(start) - np.cos(np.linspace(start, end, 201))) / (np.cos(start) - np.cos(end))


def integrate_surface(surface, x, alpha):
    """Integrate forces and nose-up quarter-chord moment from nodal Cp/Cf."""
    contour_x = np.concatenate((x[::-1], x[1:]))
    y = surface[:, 0]
    dx, dy = np.diff(contour_x), np.diff(y, axis=1)
    cp = 0.5 * (surface[:, 1, 1:] + surface[:, 1, :-1])
    # Stored skin friction is 1000*Cf, oriented downstream on either surface.
    shear = 0.0005 * (surface[:, 2, 1:] + surface[:, 2, :-1]) * np.sign(dx)
    force_x = cp * dy + shear * dx
    force_y = -cp * dx + shear * dy
    cosine, sine = np.cos(np.deg2rad(alpha)), np.sin(np.deg2rad(alpha))
    drag = np.sum(force_x, axis=1) * cosine + np.sum(force_y, axis=1) * sine
    lift = np.sum(force_y, axis=1) * cosine - np.sum(force_x, axis=1) * sine
    center_x = 0.5 * (contour_x[1:] + contour_x[:-1]) - 0.25
    center_y = 0.5 * (y[:, 1:] + y[:, :-1])
    moment = np.sum(force_x * center_y - force_y * center_x, axis=1)
    return lift, drag, moment


def normalize(directory, points=129, download=False):
    directory = Path(directory)
    if points < 17:
        raise ValueError("Use at least 17 stations on each surface")
    directory.mkdir(parents=True, exist_ok=True)
    files = source_assets(directory, download)
    index = np.load(directory / "vt-dd-index.npy", allow_pickle=False)
    surface = np.load(directory / "vt-dd-surface.npy", allow_pickle=False, mmap_mode="r")
    if index.shape != (17386, 13) or surface.shape != (len(index), 3, 401):
        raise ValueError("Unexpected shape for the pinned SuperFoil VT-DD tensors")
    if not np.isfinite(index).all() or not np.isfinite(surface).all():
        raise ValueError("The source contains non-finite values")

    source_id = index[:, GEOMETRY_ID].astype(np.int32)
    if not np.array_equal(index[:, GEOMETRY_ID], source_id) or np.any(index[:, PUBLISHED_CD] <= 0):
        raise ValueError("Invalid publisher geometry IDs or drag labels")
    group_values, group_rows, group_index = np.unique(source_id, return_index=True, return_inverse=True)
    raw_geometry = surface[group_rows, 0]
    if not np.array_equal(surface[:, 0], raw_geometry[group_index]):
        raise ValueError("At least one publisher geometry ID has different contours across conditions")
    raw_upper, raw_lower = raw_geometry[:, 200:], raw_geometry[:, 200::-1]
    raw_depth = raw_upper - raw_lower
    if not np.allclose(raw_depth.max(axis=1)[group_index], index[:, TMAX], atol=1e-10, rtol=0):
        raise ValueError("Decoded contour thickness disagrees with the published index")
    if not np.array_equal(raw_depth[:, 0], np.zeros(len(raw_depth))) or not np.array_equal(raw_depth[:, -1], np.zeros(len(raw_depth))):
        raise ValueError("Force integration expects coincident leading and trailing edge endpoints")

    raw_x = publisher_grid()
    x = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, points)))
    upper = np.stack([np.interp(x, raw_x, row) for row in raw_upper])
    lower = np.stack([np.interp(x, raw_x, row) for row in raw_lower])
    valid_raw = np.all(raw_depth[:, 1:-1] > 0, axis=1)
    valid_common = np.all(upper[:, 1:-1] > lower[:, 1:-1], axis=1)
    keep = (valid_raw & valid_common)[group_index]

    alpha = index[:, ALPHA]
    lift, integrated_drag, moment = integrate_surface(surface, raw_x, alpha)
    lift_error = np.abs(lift - index[:, REFERENCE_CL])
    drag_error = np.abs(integrated_drag - index[:, PUBLISHED_CD])
    if np.median(lift_error) > 0.002 or np.median(drag_error) > 0.001:
        raise ValueError("Surface coefficients do not reconcile with the publisher's case index")

    conditions = np.column_stack((index[:, MACH], alpha, np.full(len(index), REYNOLDS)))
    outputs = np.column_stack((lift, index[:, PUBLISHED_CD], moment))
    shape = np.stack((upper, lower), axis=1)[group_index[keep]].astype(np.float32)
    if not np.all(shape[:, 0, 1:-1] > shape[:, 1, 1:-1]):
        raise ValueError("Output coordinate precision does not preserve positive thickness")
    groups = np.array([f"superfoil-vt-{number}" for number in group_values])[group_index[keep]]

    npz = directory / "superfoil.npz"
    pending_npz = npz.with_suffix(".npz.part")
    with pending_npz.open("wb") as stream:
        np.savez_compressed(stream, shape=shape, x=x, conditions=conditions[keep], outputs=outputs[keep],
                            group_ids=groups, condition_names=np.array(CONDITION_NAMES), output_names=np.array(OUTPUT_NAMES),
                            source_row=np.flatnonzero(keep), published_reference_cl=index[keep, REFERENCE_CL])
    pending_npz.replace(npz)

    at_m78 = np.isclose(conditions[:, 0], 0.78, atol=1e-10, rtol=0)
    manifest = {
        "dataset": "SuperFoil VT-DD", "dataset_doi": "10.57967/hf/9139", "source": REPOSITORY,
        "authors": ["Runze Li", "Yunjia Yang"], "paper": PAPER, "revision": REVISION,
        "license": "CC-BY-SA-4.0", "license_url": LICENSE,
        "changes": "Filtered nonpositive interior thickness at original and resampled coordinates, resampled to a cosine grid, and integrated surface force and moment coefficients.",
        "raw_assets": files, "output_npz": npz.name, "output_sha256": sha256(npz),
        "rows": int(keep.sum()), "geometry_groups": int(np.unique(groups).size),
        "raw_rows": len(index), "raw_geometry_groups": len(group_values),
        "rejected_rows_nonpositive_interior_thickness": int((~keep).sum()),
        "rejected_geometry_groups_nonpositive_interior_thickness": int((~(valid_raw & valid_common)).sum()),
        "rows_at_mach_0_78": int((at_m78 & keep).sum()),
        "mach_range": [float(conditions[keep, 0].min()), float(conditions[keep, 0].max())],
        "alpha_deg_range": [float(conditions[keep, 1].min()), float(conditions[keep, 1].max())],
        "conditions": {"mach": "freestream Mach number", "alpha_deg": "achieved incidence in degrees at the indexed Mach under the fixed-lift CFD procedure", "reynolds": "Reynolds number based on chord, fixed at 20,000,000"},
        "outputs": {"cl": "dimensionless lift from surface pressure and skin friction integration", "cd": "published CFD drag coefficient, dimensionless", "cm": "dimensionless surface-integrated quarter-chord moment, positive nose-up"},
        "tensors": {"shape": [int(keep.sum()), 2, points], "x": [points], "surface_order": ["upper", "lower"],
                    "conditions": list(CONDITION_NAMES), "outputs": list(OUTPUT_NAMES), "group_ids": "publisher geometry identity; split entire groups", "source_row": "zero-based row in both pinned arrays"},
        "integration_check_on_retained_rows": {
            "cl_vs_prescribed_cl_median_abs": float(np.median(lift_error[keep])),
            "cl_vs_prescribed_cl_p95_abs": float(np.quantile(lift_error[keep], 0.95)),
            "cd_vs_published_cd_median_abs": float(np.median(drag_error[keep])),
            "cd_vs_published_cd_p95_abs": float(np.quantile(drag_error[keep], 0.95)),
            "cm_independent_reference": None,
        },
        "scope": "CFL3D RANS with SST turbulence closure; 2D chord-normalized sections at fixed Reynolds and 580 degrees Rankine. Mach sweeps hold lift fixed per geometry by varying angle of attack. An aircraft-level comparison or independent flight validation is outside this dataset.",
        "coordinate_decoder_source": "https://github.com/YangYunjia/floGen/blob/master/flowvae/app/multipoint/api.py",
        "grid_and_force_source": "https://github.com/YangYunjia/cfdpost/blob/master/cfdpost/utils.py",
    }
    manifest_path = directory / "manifest.json"
    pending_manifest = manifest_path.with_suffix(".json.part")
    pending_manifest.write_text(json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    pending_manifest.replace(manifest_path)
    return manifest


def main():
    default = Path(__file__).resolve().parents[3] / "work/airfoil_tandem/transonic"
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=default)
    parser.add_argument("--points", type=int, default=129)
    parser.add_argument("--download", action="store_true", help="Fetch only the two pinned VT-DD surface/index arrays")
    args = parser.parse_args()
    result = normalize(args.directory, args.points, args.download)
    print(json.dumps({key: result[key] for key in ("rows", "geometry_groups", "rows_at_mach_0_78", "output_sha256")}))


if __name__ == "__main__":
    main()
