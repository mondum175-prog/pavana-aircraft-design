"""Acquire a pinned public HAM2D scalar subset by HTTP range and build a 2-D training archive."""

from __future__ import annotations

import argparse
import hashlib
import io
import json
from collections import OrderedDict
from pathlib import Path
import time
from urllib.error import URLError
from urllib.request import Request, urlopen

import numpy as np


SOURCE_URL = (
    "https://nrel-pds-windai.s3.amazonaws.com/"
    "aerodynamic_shapes/2D/2k_airfoils/v1.0.0/airfoil_2k_data.h5"
)
SOURCE_SIZE = 834_639_127_008
SOURCE_ETAG = '"29fc15d57358bd666c9c4a41cdf1f018-6219"'
SOURCE_DOI = "https://doi.org/10.25984/2222586"
SOURCE_LICENSE = "https://creativecommons.org/licenses/by/4.0/"
REYNOLDS = (3_000_000, 6_000_000, 9_000_000)
MACH = 0.1
COEFFICIENTS = ("C_l", "C_d", "C_m")
CONDITION_NAMES = ("alpha_deg", "reynolds", "mach")
OUTPUT_NAMES = ("cl", "cd", "cm")
ALPHA = np.arange(-4, 21, dtype=np.float64)


class PinnedRangeFile(io.RawIOBase):
    """A bounded HDF5 input view; each response must match its pinned byte range."""

    def __init__(self, *, limit_bytes=128 * 1024**2, reserve_request=None):
        super().__init__()
        self.limit_bytes = limit_bytes
        self.reserve_request = reserve_request
        self.position = 0
        self.downloaded_bytes = 0
        self.request_count = 0
        self.pages: OrderedDict[int, bytes] = OrderedDict()

    def readable(self):
        return True

    def seekable(self):
        return True

    def tell(self):
        return self.position

    def seek(self, offset, whence=io.SEEK_SET):
        origin = {io.SEEK_SET: 0, io.SEEK_CUR: self.position, io.SEEK_END: SOURCE_SIZE}[whence]
        if origin + offset < 0:
            raise ValueError("Negative HDF5 file position.")
        self.position = origin + offset
        return self.position

    def _range(self, start, count):
        end = start + count - 1
        if count <= 0 or end >= SOURCE_SIZE:
            raise ValueError("Invalid HDF5 byte range.")
        if self.downloaded_bytes + count > self.limit_bytes:
            raise ValueError("Pinned HDF5 request exceeds the configured transfer budget.")
        headers = {"Range": f"bytes={start}-{end}", "If-Match": SOURCE_ETAG}
        request = Request(SOURCE_URL, headers=headers)
        for attempt in range(3):
            if self.reserve_request is not None:
                self.reserve_request(count)
            try:
                with urlopen(request, timeout=30) as response:
                    actual_range = response.headers.get("Content-Range")
                    identity = response.headers.get("ETag")
                    if (
                        response.status != 206
                        or identity != SOURCE_ETAG
                        or actual_range != f"bytes {start}-{end}/{SOURCE_SIZE}"
                    ):
                        raise ValueError("HTTP response differs from the pinned HDF5 object and requested range.")
                    payload = response.read(count + 1)
                    if len(payload) != count:
                        raise OSError("Truncated HDF5 range.")
                self.request_count += 1
                self.downloaded_bytes += count
                return payload
            except (OSError, URLError):
                if attempt == 2:
                    raise
                time.sleep(0.5 * (attempt + 1))
        raise AssertionError("Three HDF5 range attempts exited unexpectedly.")

    def readinto(self, dest):
        count = min(len(dest), SOURCE_SIZE - self.position)
        if count <= 0:
            return 0
        page_size = 64 * 1024
        if count >= page_size:
            dest[:count] = self._range(self.position, count)
            self.position += count
            return count
        copied = 0
        while copied < count:
            start = self.position // page_size * page_size
            if start not in self.pages:
                self.pages[start] = self._range(start, min(page_size, SOURCE_SIZE - start))
                if len(self.pages) > 32:
                    self.pages.popitem(last=False)
            page = self.pages[start]
            self.pages.move_to_end(start)
            local = self.position - start
            size = min(count - copied, len(page) - local)
            dest[copied:copied + size] = page[local:local + size]
            self.position += size
            copied += size
        return copied


def read_source(raw_path: Path):
    """Return downloaded or cached native coordinate and transition coefficient arrays."""
    if raw_path.exists():
        with np.load(raw_path, allow_pickle=False) as raw:
            if raw["etag"].item() != SOURCE_ETAG or raw["url"].item() != SOURCE_URL:
                raise ValueError("Cached source subset does not identify the pinned HDF5 object.")
            return raw["landmarks"], raw["labels"], json.loads(raw["receipt"].item())

    import h5py

    paths = ["shape/landmarks"]
    for reynolds in REYNOLDS:
        group = f"trans_model/Re{reynolds:08d}"
        paths.extend(f"{group}/{name}" for name in ("alpha", *COEFFICIENTS))
    with PinnedRangeFile() as remote, h5py.File(remote, "r") as source:
        landmarks = source[paths[0]][...]
        if landmarks.shape != (1830, 1001, 2):
            raise ValueError(f"Unexpected landmark array shape {landmarks.shape}.")
        polars = []
        for reynolds in REYNOLDS:
            group = source[f"trans_model/Re{reynolds:08d}"]
            alpha = group["alpha"][...]
            if not np.array_equal(alpha, ALPHA):
                raise ValueError(f"Unexpected alpha schedule for Reynolds {reynolds}.")
            coefficients = np.stack([group[name][...] for name in COEFFICIENTS], axis=-1)
            if coefficients.shape != (landmarks.shape[0], len(ALPHA), len(COEFFICIENTS)):
                raise ValueError(f"Unexpected coefficient dimensions for Reynolds {reynolds}.")
            polars.append(coefficients)
        receipt = {
            "hdf5_datasets": paths,
            "http_range_requests": remote.request_count,
            "http_range_payload_bytes": remote.downloaded_bytes,
        }
    labels = np.stack(polars, axis=1)
    write_npz(
        raw_path, landmarks=landmarks, labels=labels, etag=np.asarray(SOURCE_ETAG),
        url=np.asarray(SOURCE_URL), receipt=np.asarray(json.dumps(receipt, sort_keys=True)),
    )
    return landmarks, labels, receipt


def sample_shape(landmarks: np.ndarray, grid: np.ndarray) -> tuple[np.ndarray | None, bool]:
    """Resample a native lower-TE to upper-TE contour on a fixed chordwise grid."""
    if not np.isfinite(landmarks).all():
        return None, False
    mid = len(landmarks) // 2
    lower = landmarks[:mid + 1][::-1]
    upper = landmarks[mid:]
    trimmed = False
    surfaces = []
    for surface in (upper, lower):
        if abs(surface[0, 0]) > 1e-5 or abs(surface[-1, 0] - 1.0) > 0.005:
            return None, trimmed
        interior = surface[1:-1]
        interior_mask = (interior[:, 0] > 0.0) & (interior[:, 0] < 1.0)
        trimmed |= not bool(np.all(interior_mask))
        retained = interior[interior_mask]
        x = np.r_[0.0, retained[:, 0], 1.0]
        if len(retained) < 3 or np.any(np.diff(x) <= 0.0):
            return None, trimmed
        y = np.r_[surface[0, 1], retained[:, 1], surface[-1, 1]]
        surfaces.append(np.interp(grid, x, y))
    sampled = np.stack(surfaces).astype(np.float32)
    thickness = sampled[0] - sampled[1]
    if np.any(thickness < -1e-6) or np.max(thickness) <= 0.0:
        return None, trimmed
    return sampled, trimmed


def shape_group(sampled: np.ndarray) -> str:
    canonical = np.rint(sampled.astype(np.float64) * 1e7).astype("<i8")
    return "ham2d-" + hashlib.sha256(canonical.tobytes()).hexdigest()[:24]


def write_npz(destination: Path, **arrays):
    partial = destination.with_suffix(".tmp")
    with partial.open("wb") as handle:
        np.savez_compressed(handle, **arrays)
    partial.replace(destination)


def sha256(path: Path) -> str:
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def build(out: Path, points: int):
    out.parent.mkdir(parents=True, exist_ok=True)
    raw_path = out.parent / "ham2d_transition_source_subset.npz"
    landmarks, labels, receipt = read_source(raw_path)
    grid = (1.0 - np.cos(np.linspace(0.0, np.pi, points))) / 2.0
    profiles = np.full((len(landmarks), 2, points), np.nan, dtype=np.float32)
    groups = np.empty(len(landmarks), dtype="<U30")
    accepted = np.zeros(len(landmarks), dtype=bool)
    trimmed_shapes = 0
    max_te_snap = 0.0
    for index, shape in enumerate(landmarks):
        sampled, trimmed = sample_shape(shape, grid)
        if sampled is None:
            continue
        accepted[index] = True
        trimmed_shapes += trimmed
        max_te_snap = max(max_te_snap, float(np.max(np.abs(shape[[0, -1], 0] - 1.0))))
        profiles[index] = sampled
        groups[index] = shape_group(sampled)
    finite = np.isfinite(labels).all(axis=-1)
    valid_drag = labels[..., 1] > 0.0
    usable = accepted[:, None, None] & finite & valid_drag
    shape_index, re_index, alpha_index = np.nonzero(usable)
    if len(shape_index) == 0:
        raise ValueError("No usable HAM2D geometry and coefficient rows remain.")
    conditions = np.column_stack(
        (ALPHA[alpha_index], np.asarray(REYNOLDS, dtype=float)[re_index], np.full(len(shape_index), MACH))
    )
    outputs = labels[shape_index, re_index, alpha_index]
    write_npz(
        out, shapes=profiles[shape_index], x=grid, conditions=conditions, outputs=outputs,
        condition_names=np.asarray(CONDITION_NAMES), output_names=np.asarray(OUTPUT_NAMES),
        group_ids=groups[shape_index], source_shape_index=shape_index.astype(np.int32),
    )
    observed_shapes = np.unique(shape_index)
    manifest = {
        "dataset": "HAM2D transition model: airfoil geometry and scalar coefficients",
        "evidence_class": "published 2D CFD predictions",
        "citation": "Ramos et al. (2023), Airfoil Computational Fluid Dynamics – 2k shapes, 25 AoA's, 3 Re numbers. National Renewable Energy Laboratory / OEDI.",
        "doi": SOURCE_DOI,
        "data_card_url": "https://data.openei.org/submissions/5970",
        "source_url": SOURCE_URL,
        "source_etag": SOURCE_ETAG,
        "source_payload_bytes": SOURCE_SIZE,
        "source_etag_note": "Multipart S3 ETag identifies the remote object; it is not a SHA-256 checksum.",
        "license": "CC BY 4.0",
        "license_url": SOURCE_LICENSE,
        "raw_subset": {"file": raw_path.name, "sha256": sha256(raw_path)},
        "normalized_npz": {"file": out.name, "sha256": sha256(out)},
        **receipt,
        "input_geometry_shapes": len(landmarks),
        "output_geometry_shapes": len(observed_shapes),
        "independent_shape_groups": len(np.unique(groups[shape_index])),
        "geometries_rejected_for_non_graph_or_endpoint": int(np.count_nonzero(~accepted)),
        "geometries_with_a_nominal_chord_boundary_trim": trimmed_shapes,
        "largest_accepted_trailing_edge_snap_chord_fraction": max_te_snap,
        "available_coefficient_rows": int(usable.size),
        "nonfinite_coefficient_rows": int(np.count_nonzero(~finite)),
        "nonpositive_drag_rows_with_finite_coefficients": int(np.count_nonzero(finite & ~valid_drag)),
        "discarded_rows_due_to_shape_after_label_checks": int(
            np.count_nonzero(finite & valid_drag & ~accepted[:, None, None])
        ),
        "rows": len(shape_index),
        "geometry": {
            "shape_format": "[row, surface, point]",
            "surface_order": ["upper", "lower"],
            "x": f"{points} cosine-spaced coordinates including 0 and 1",
            "coordinate_units": "x/c and y/c",
            "resampling": "Split the native outline at its nominal leading-edge landmark. Discard out-of-chord interior nodes, snap endpoint x to the nominal chord bounds while retaining source endpoint y, and linearly interpolate each surface. Reject branches with non-monotone retained x or crossed sampled surfaces.",
            "grouping": "Hash exact same chord-grid geometry rounded to 1e-7 in y/c; all operating points for a shape share its group. Source provides no known aircraft or named airfoil-family identifiers. Nearby synthetic shapes can appear in different shape groups.",
        },
        "conditions": {
            "condition_names": list(CONDITION_NAMES),
            "alpha_deg": ALPHA.tolist(), "reynolds": list(REYNOLDS), "mach": MACH,
            "transition_model": "trans_model, Spalart–Allmaras with Medida–Baeder transition per OEDI source description",
        },
        "outputs": {
            "output_names": list(OUTPUT_NAMES),
            "units": ["dimensionless", "dimensionless", "dimensionless"],
            "mins": np.min(outputs, axis=0).tolist(),
            "maxes": np.max(outputs, axis=0).tolist(),
        },
        "limitations": [
            "Coefficients are published 2D solver predictions. Case-level convergence flags were unavailable among the scalar datasets.",
            "Single Mach number with significant portions of the AoA grid near or beyond possible stall.",
            "The source describes source-normalized coordinates and moment coefficients, but its listed scalar datasets provide no explicit moment reference location or sign metadata.",
            "No wind-tunnel, full-aircraft, propulsion, or mission-fuel verification follows from this archive.",
        ],
    }
    manifest_path = out.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--points", type=int, default=129)
    args = parser.parse_args()
    if not 17 <= args.points <= 257:
        parser.error("--points must be between 17 and 257.")
    info = build(args.output, args.points)
    print(f"{info['rows']:,} rows across {info['independent_shape_groups']:,} distinct geometry groups")
    print(args.output)


if __name__ == "__main__":
    main()

