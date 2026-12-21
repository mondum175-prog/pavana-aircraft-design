"""Import source-linked 3D wing geometry and RANS labels into PAVANA archives."""

import argparse
import csv
import io
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
from http.client import HTTPException
import json
from pathlib import Path
import shutil
import tarfile
from tempfile import NamedTemporaryFile
from urllib.request import Request, urlopen

import numpy as np


REGISTRY = Path(__file__).with_name("wing_3d_sources.json")
SEED = 7107
SPLITS = ("train", "validation", "test")
CHORD = (1 - np.cos(np.linspace(0, np.pi, 33))) * 0.5


def sha256(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def asset_matches(path, spec):
    return path.is_file() and path.stat().st_size == spec["bytes"] and sha256(path) == spec["sha256"]


def ranged_source_download(url, path, size):
    """Download large pinned files as independently checked, bounded HTTP ranges."""
    chunk = 8 << 20
    with path.open("wb") as target:
        target.truncate(size)

    def read_chunk(start):
        last = min(size, start + chunk) - 1
        first = start
        expected_range = f"bytes {first}-{last}/{size}"
        for attempt in range(3):
            try:
                request = Request(url, headers={"Range": f"bytes={first}-{last}"})
                with urlopen(request, timeout=30) as response:
                    if response.status != 206 or response.headers.get("Content-Range") != expected_range:
                        raise ValueError(f"Wrong Content-Range for {expected_range}")
                    content = response.read(last - first + 2)
                if len(content) != last - first + 1:
                    raise ValueError(f"Incomplete {expected_range}")
                break
            except (OSError, ValueError, HTTPException):
                if attempt == 2:
                    raise
        with path.open("r+b") as target:
            target.seek(first)
            target.write(content)
        return len(content)

    received = 0
    with ThreadPoolExecutor(max_workers=8) as pool:
        for count in pool.map(read_chunk, range(0, size, chunk)):
            received += count
            if received % (256 << 20) == 0:
                print(f"{received:,} / {size:,} source bytes received", flush=True)


def source_asset(source, name, destination, cache=None):
    spec = source["assets"][name]
    path = destination / name
    if asset_matches(path, spec):
        return path
    if cache is not None and asset_matches(cache / name, spec):
        return cache / name
    url = f"{source['data']}/resolve/{source['revision']}/{spec['path']}"
    destination.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=destination, suffix=".part", delete=False) as target:
        temp = Path(target.name)
    try:
        if spec["bytes"] > 1 << 30:
            ranged_source_download(url, temp, spec["bytes"])
        else:
            request = Request(url, headers={"User-Agent": "PAVANA-research/1"})
            with urlopen(request, timeout=45) as response, temp.open("wb") as target:
                shutil.copyfileobj(response, target, length=4 << 20)
        if not asset_matches(temp, spec):
            raise ValueError(f"Source asset checksum differs for {name}")
        temp.replace(path)
    finally:
        temp.unlink(missing_ok=True)
    return path


def profile_grid(x, z, span, pressure=None):
    """Sample both sides at matching x/y coordinates and carry the exact same Cp interpolation."""
    leading = int(np.argmin(x))
    if not 1 < leading < len(x) - 2:
        raise ValueError("Wing section does not have two chordwise surfaces")
    points = x[leading] + CHORD * (max(x[0], x[-1]) - x[leading])
    if points[-1] <= points[0]:
        raise ValueError("Wing section chord is nonpositive")
    sides, values = [], []
    for indices in (np.arange(leading, -1, -1), np.arange(leading, len(x))):
        order = indices[np.argsort(x[indices], kind="stable")]
        # Source point repetitions at LE/TE carry duplicate interior surface coordinates.
        _, unique = np.unique(x[order], return_index=True)
        order = order[unique]
        sides.append(np.interp(points, x[order], z[order]))
        if pressure is not None:
            values.append(np.interp(points, x[order], pressure[order]))
    if np.sum(sides[0][1:-1] - sides[1][1:-1]) < 0:
        sides.reverse()
        values.reverse()
    if np.min(sides[0] - sides[1]) < -2e-5 * (points[-1] - points[0]):
        raise ValueError("Resampled wing surfaces cross")
    coords = np.empty((2, len(points), 3), dtype=np.float32)
    coords[:, :, 0] = points
    coords[:, :, 1] = span
    coords[:, :, 2] = np.asarray(sides, dtype=np.float32)
    return coords, np.asarray(values, dtype=np.float32)


def report_and_write(output, name, arrays, provenance):
    n_case = len(arrays["case_geometry"])
    split = {label: arrays[label] for label in SPLITS}
    if not np.array_equal(np.sort(np.concatenate(list(split.values()))), np.arange(n_case)):
        raise ValueError("Splits do not partition the full imported cohort")
    split_groups = {label: set(arrays["groups"][arrays["case_geometry"][ids]].tolist()) for label, ids in split.items()}
    if sum(map(len, split_groups.values())) != len(set.union(*split_groups.values())):
        raise ValueError("Geometry groups cross split boundaries")
    geom = arrays["geometry"]
    if (geom.ndim != 5 or geom.shape[1:] != (9, 2, 33, 3) or not np.isfinite(geom).all()
            or not np.allclose(geom[:, :, 0, :, :2], geom[:, :, 1, :, :2], atol=1e-7, rtol=0)
            or not (np.diff(geom[..., 0], axis=3) > 0).all()
            or not (np.diff(geom[:, :, 0, 0, 1], axis=1) > 0).all()):
        raise ValueError("Invalid physical wing sampling grid")
    if not np.isfinite(arrays["targets"]).all() or not np.isfinite(arrays["conditions"]).all():
        raise ValueError("Nonfinite training labels")
    if "surface_cp" in arrays and (arrays["surface_cp"].shape != (n_case, 9, 2, 33)
                                   or not np.isfinite(arrays["surface_cp"]).all()):
        raise ValueError("Pressure labels and geometry grid do not correspond")
    if len(np.unique(arrays["case_ids"])) != n_case:
        raise ValueError("Source case IDs are not unique")
    output.mkdir(parents=True, exist_ok=True)
    archive = output / f"{name}.npz"
    with NamedTemporaryFile(dir=output, suffix=".npz", delete=False) as temp:
        np.savez_compressed(temp, **arrays)
        archive_temp = Path(temp.name)
    archive_temp.replace(archive)
    report = {
        "schema": "pavana-3d-wing-dataset-v1",
        "artifact": archive.name,
        "artifact_sha256": sha256(archive),
        "source": name,
        "num_cases": n_case,
        "num_geometry_rows": int(len(geom)),
        "geometry_shape": list(geom.shape),
        "condition_names": arrays["condition_names"].tolist(),
        "target_names": arrays["target_names"].tolist(),
        "splits": {k: {"rows": int(len(v)), "groups": len(split_groups[k])} for k, v in split.items()},
        **provenance,
    }
    manifest = output / f"{name}.manifest.json"
    with NamedTemporaryFile(dir=output, suffix=".json", delete=False, mode="w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=2, ensure_ascii=True, allow_nan=False)
        handle.write("\n")
        temp_doc = Path(handle.name)
    temp_doc.replace(manifest)
    print(f"{archive.name}: {n_case:,} cases / {len(geom):,} geometry rows", flush=True)


def optiwing_shape_quarantine(geometry, groups, splits):
    """Prioritize author holdouts when distinct case IDs reuse the same airfoil."""
    fingerprints = []
    for grid in geometry:
        quantized = np.rint(grid / 1e-5).astype(np.int32)
        fingerprints.append(hashlib.sha256(quantized.tobytes()).digest())
    known = set()
    quarantined = {}
    keep = np.ones(len(geometry), dtype=bool)
    for split in reversed(SPLITS):
        ids = splits[split]
        shared = {int(groups[i]) for i in ids if fingerprints[i] in known}
        quarantined[split] = sorted(shared)
        for i in ids:
            keep[i] = int(groups[i]) not in shared
        known.update(fingerprints[i] for i in ids if keep[i])
    return keep, quarantined


def optiwing3d(source, output):
    import pyarrow.parquet as parquet

    names = ("case_num", "slice_num", "coords", "initial", "final", "mach", "reynolds", "alpha",
             "cd_val", "cl_val", "transforms", "te_shifts", "coef_pressure",
             "cl_target", "area_min", "area_initial", "area_case_ratio")
    geometry, cp, conditions, labels, groups, rows, extras = [], [], [], [], [], [], []
    split_rows = {name: [] for name in SPLITS}
    source_counts, rejects = Counter(), Counter()
    for label in SPLITS:
        path = source_asset(source, f"{label}.parquet", output / "raw" / "optiwing3d")
        file = parquet.ParquetFile(path)
        source_counts[label] = file.metadata.num_rows
        for batch in file.iter_batches(batch_size=32, columns=names):
            for row in batch.to_pylist():
                if not (row["initial"] or row["final"]):
                    rejects["near-final optimizer intermediate"] += 1
                    continue
                cond = tuple(float(row[c]) for c in ("mach", "reynolds", "alpha"))
                lift = float(row["cl_val"])
                raw_drag = float(row["cd_val"])
                if not np.isfinite((*cond, lift, raw_drag)).all() or min(lift, raw_drag) <= -999:
                    rejects["missing or failed solver coefficient"] += 1
                    continue
                sections = np.asarray(row["coords"], dtype=float)
                pressure = np.asarray(row["coef_pressure"], dtype=float)
                span = np.asarray(row["transforms"], dtype=float)
                shift = np.asarray(row["te_shifts"], dtype=float)
                if (sections.shape != (9, 192, 2) or pressure.shape != (9, 192)
                        or span.shape != (9,) or shift.shape != (9,) or not (np.diff(span) > 0).all()
                        or not np.isfinite(sections).all() or not np.isfinite(pressure).all()
                        or not np.isfinite(shift).all() or np.max(np.abs(pressure)) >= 100):
                    rejects["invalid source geometry or pressure"] += 1
                    continue
                try:
                    sampled = [
                        profile_grid(section[1:-1, 0], section[1:-1, 1] + elevation, y, c_p[1:-1])
                        for section, y, elevation, c_p in zip(sections, span, shift, pressure, strict=True)
                    ]
                except ValueError:
                    rejects["crossing or degenerate resampled geometry"] += 1
                    continue
                section_coords, section_cp = zip(*sampled, strict=True)
                split_rows[label].append(len(geometry))
                geometry.append(section_coords)
                cp.append(section_cp)
                conditions.append(cond)
                labels.append((lift,))
                groups.append(int(row["case_num"]))
                rows.append(f"{row['case_num']}:{row['slice_num']}")
                extras.append((raw_drag, row["cl_target"], row["area_min"], row["area_initial"],
                               row["area_case_ratio"], int(row["initial"]), int(row["final"])))
    size = len(rows)
    arrays = {
        "geometry": np.asarray(geometry, dtype=np.float32),
        "surface_cp": np.asarray(cp, dtype=np.float32),
        "case_geometry": np.arange(size, dtype=np.int64),
        "case_ids": np.asarray(rows),
        "groups": np.asarray(groups, dtype=np.int64),
        "conditions": np.asarray(conditions, dtype=np.float32),
        "condition_names": np.array(("mach", "reynolds", "alpha_deg")),
        "targets": np.asarray(labels, dtype=np.float32),
        "target_names": np.array(("cl",)),
        "aux_values": np.asarray(extras, dtype=np.float64),
        "aux_names": np.array(("cd_val_author_scale", "cl_target", "volume_min", "volume_initial",
                              "minimum_initial_volume_ratio", "is_initial", "is_final")),
        **{name: np.asarray(ids, dtype=np.int64) for name, ids in split_rows.items()},
    }
    present, quarantined = optiwing_shape_quarantine(arrays["geometry"], arrays["groups"], split_rows)
    retained = np.flatnonzero(present)
    renumber = np.cumsum(present) - 1
    for key in ("geometry", "surface_cp", "case_ids", "groups", "conditions", "targets", "aux_values"):
        arrays[key] = arrays[key][retained]
    arrays["case_geometry"] = np.arange(len(retained), dtype=np.int64)
    for label in SPLITS:
        old = arrays[label]
        arrays[label] = renumber[old[present[old]]]
    rejects["duplicate geometry with higher-priority holdout"] += int(len(present) - len(retained))

    report_and_write(output, "optiwing3d_clean", arrays, {
        "provenance": source,
        "source_rows_by_split": dict(source_counts),
        "quarantined_case_groups_by_split": quarantined,
        "excluded_rows": dict(rejects),
        "coordinates": "x chordwise, y semispan, z vertical; author slice coordinates with trailing-edge elevation restored. One-meter source chord. Retains nine measured source spanwise sections; full tip cap and root below first measured station are outside this representation.",
        "fields": "Original ADflow RANS Cp interpolated from the same respective upper/lower raw chord samples as the geometry at cosine-spaced points.",
        "drag_label": "Raw cd_val retained with author scale in aux_values. No convention was inferred for converting this field to dimensionless CD.",
        "split_method": "Author's EngiBench partition by case_num. Initial and optimized members stay grouped. Same-shape overlaps at 1e-5 chord coordinate rounding are excluded from the lower-priority split (test, then validation, then train). This partition differs from the paper's diffusion experiment.",
    })


def superwing(source, output, cache):
    raw = output / "raw" / "superwing"
    config = source_asset(source, "configs.dat", raw, cache)
    conditions_src = source_asset(source, "index.npy", raw, cache)
    train_src = source_asset(source, "training_samples_index.txt", raw, cache)
    geom_src = source_asset(source, "origingeom.npy", raw)
    geometry_src = np.load(geom_src, mmap_mode="r", allow_pickle=False)
    cases = np.load(conditions_src, allow_pickle=False)
    cfg = np.loadtxt(config, skiprows=1)
    if geometry_src.shape != (4239, 3, 129, 257) or cases.shape != (28856, 12) or cfg.shape != (4239, 55):
        raise ValueError("Normalized source metadata dimensions differ")
    groups = cases[:, 0].astype(np.int64)
    operating_points = cases[:, 1].astype(np.int64)
    if (not np.array_equal(cases[:, :2], np.column_stack((groups, operating_points)))
            or len(np.unique(cfg[:, 0])) != len(cfg)
            or not np.array_equal(cfg[:, 0], cfg[:, 0].astype(np.int64))
            or len(np.unique(cases[:, :2], axis=0)) != len(cases)
            or groups.min() < 0 or groups.max() >= len(cfg)
            or operating_points.min() < 0 or operating_points.max() > 7
            or not np.allclose(cases[:, 3], cfg[groups, 39 + operating_points], atol=1e-10, rtol=0)
            or not np.allclose(cases[:, 2], cfg[groups, 47 + operating_points], atol=1e-10, rtol=0)):
        raise ValueError("SuperWing shape and condition identifiers fail source metadata cross-check")
    span_stations = np.arange(0, 129, 16)
    geometry = np.full((len(geometry_src), 9, 2, len(CHORD), 3), np.nan, dtype=np.float32)
    accepted = np.ones(len(geometry_src), dtype=bool)
    for g, wing in enumerate(geometry_src):
        wing = np.asarray(wing[:, span_stations, :])
        source_span = wing[2, :, 0]
        if (not np.isfinite(wing).all() or not (np.diff(source_span) > 0).all()
                or not np.allclose(wing[2], source_span[:, None], rtol=0, atol=2e-6)):
            raise ValueError(f"SuperWing {g} has inconsistent source span coordinates")
        try:
            geometry[g] = [profile_grid(x, z, span[0])[0] for x, z, span in wing.transpose(1, 0, 2)]
        except ValueError:
            accepted[g] = False
    # The released surface's span must physically agree with the native solver reference.
    if not np.allclose(geometry_src[groups, 2, -1, 0], cases[:, 5], rtol=2e-6, atol=2e-6):
        raise ValueError("SuperWing geometry row mapping does not match solver half-span")
    train_full = np.loadtxt(train_src, dtype=np.int64).ravel()
    if (len(train_full) != 25985 or not np.array_equal(np.unique(train_full), np.sort(train_full))
            or train_full.min() < 0 or train_full.max() >= len(cases)):
        raise ValueError("SuperWing official training split is invalid")
    held_out = np.setdiff1d(np.arange(len(cases)), train_full)
    train_groups = np.unique(groups[train_full])
    if np.intersect1d(train_groups, groups[held_out]).size:
        raise ValueError("SuperWing official test contains a training group")
    validation_groups = np.random.default_rng(SEED).permutation(train_groups)[:382]
    is_validation = np.isin(groups[train_full], validation_groups)
    splits = dict(train=train_full[~is_validation], validation=train_full[is_validation], test=held_out)
    keep_cases = accepted[groups]
    source_rows = np.flatnonzero(keep_cases)
    source_to_case = np.full(len(cases), -1, dtype=np.int64)
    source_to_case[source_rows] = np.arange(len(source_rows), dtype=np.int64)
    source_to_geometry = np.cumsum(accepted) - 1
    names = ("mach", "alpha_deg", "half_area_ref", "half_span_ref")
    accepted_conditions = cases[source_rows]
    if np.any(accepted_conditions[:, 7] <= 0):
        raise ValueError("SuperWing contains a nonpositive native drag coefficient")
    geometry_parameters = [*range(1, 39)]
    with config.open(encoding="utf-8") as f:
        raw_header = f.readline().split()[2:]
    param_names = [*raw_header[:17], *[f"cst_upper_{i}" for i in range(10)],
                   *[f"cst_lower_{i}" for i in range(10)], "tcroot"]
    if len(param_names) != len(geometry_parameters):
        raise ValueError("SuperWing full geometry parameter fields differ")
    arrays = {
        "geometry": geometry[accepted],
        "geometry_params": cfg[accepted][:, geometry_parameters],
        "geometry_param_names": np.asarray(param_names),
        "geometry_original_ids": cfg[accepted, 0].astype(np.int64),
        "case_geometry": source_to_geometry[groups[source_rows]],
        "groups": np.flatnonzero(accepted),
        "case_ids": source_rows,
        "conditions": accepted_conditions[:, [3, 2, 4, 5]].astype(np.float32),
        "condition_names": np.asarray(names),
        "targets": accepted_conditions[:, 6:9].astype(np.float32),
        "target_names": np.array(("cl", "cd_total", "cm_pitch")),
        "aux_values": accepted_conditions[:, 9:12],
        "aux_names": np.array(("remeshed_cl", "remeshed_cd_total", "remeshed_cm_pitch")),
        **{name: source_to_case[ids[keep_cases[ids]]] for name, ids in splits.items()},
    }
    report_and_write(output, "superwing", arrays, {
        "provenance": source,
        "coordinates": "Author's released reference surface points, reordered x/vertical/span to x/span/vertical and sampled at native span indices 0,16,...,128. Section chord stations are cosine-spaced, upper and lower are mapped on the global x lattice. Source geometry starts at its modeled root, leaving any inboard gap intact.",
        "source_case_groups": len(geometry_src),
        "source_case_rows": len(cases),
        "excluded_geometry_groups": np.flatnonzero(~accepted).tolist(),
        "split_method": "Author's untouched geometry-disjoint test; 382 reproducibly selected training geometry groups reserved for validation only.",
        "labels": "Native ADflow RANS total CD and CM_z on original CFD mesh. Reference CM chord is 1.0 in the author convention. Retains structured remeshed outputs separately.",
    })


def blendednetpp(source, output):
    """Import the compact author training metadata without the large surface archive."""
    raw = output / "raw" / "blendednet_plus_plus"
    raw.mkdir(parents=True, exist_ok=True)
    cached_prefix = raw / "train-metadata-prefix.gz.part"
    count = source["range_bytes"]
    expected_range = f"bytes 0-{count - 1}/{source['first_shard_bytes']}"
    if not cached_prefix.is_file():
        req = Request(source["first_shard_url"], headers={"User-Agent": "Mozilla/5.0",
                                                           "Range": f"bytes=0-{count - 1}"})
        with urlopen(req, timeout=35) as response:
            if response.status != 206 or response.headers.get("Content-Range") != expected_range:
                raise ValueError("Dataverse returned an unexpected byte range")
            prefix = response.read(count + 1)
        if len(prefix) != count:
            raise ValueError("Dataverse range has the wrong size")
        if hashlib.sha256(prefix).hexdigest() != source["prefix_sha256"]:
            raise ValueError("Dataverse range fingerprint differs from the pinned source")
        cached_prefix.write_bytes(prefix)
    if cached_prefix.stat().st_size != count or sha256(cached_prefix) != source["prefix_sha256"]:
        raise ValueError("Cached Dataverse range differs from the pinned source")
    allowed = source["member_sha256"]
    found = {}
    with tarfile.open(cached_prefix, mode="r|gz") as archive:
        for member in archive:
            if member.name not in allowed:
                continue
            size_limit = 2 * 1024 * 1024
            if not member.isfile() or member.size > size_limit or member.name in found:
                raise ValueError("Unexpected Dataverse metadata archive member")
            with archive.extractfile(member) as data:
                content = data.read()
            if hashlib.sha256(content).hexdigest() != allowed[member.name]:
                raise ValueError("Dataverse metadata member fingerprint differs")
            found[member.name] = content.decode("ascii")
            if len(found) == len(allowed):
                break
    if len(found) != len(allowed):
        raise ValueError("Expected training case and mesh summaries unavailable")
    cases = io.StringIO(found["train/case_data.dat"])
    header = cases.readline().strip().lstrip("#").split()
    if header != "case_name mesh alt_kft Re_L M_inf alpha_deg beta_deg CD CL CMy".split():
        raise ValueError("Unexpected BlendedNet++ coefficient columns")
    mesh_table = csv.DictReader(io.StringIO(found["train/mesh_parms.csv"]))
    mesh_fields = "mesh B1 B2 B3 C1 C2 C3 C4 S1 S3 X3".split()
    if mesh_table.fieldnames != mesh_fields:
        raise ValueError("Unexpected BlendedNet++ planform columns")
    mesh_rows = {}
    for row in mesh_table:
        mesh = row["mesh"]
        if mesh in mesh_rows:
            raise ValueError(f"Duplicate BlendedNet++ mesh ID: {mesh}")
        mesh_rows[mesh] = {k: float(row[k]) for k in mesh_fields[1:]}
    case_ids, group_ids, geometry, conditions, targets = [], [], [], [], []
    for line in cases:
        if not line.strip():
            continue
        case, mesh, *values = line.split()
        row = mesh_rows[mesh]
        ref = row["C1"]
        if ref <= 0:
            raise ValueError(f"Invalid root chord in BlendedNet++ mesh {mesh}")
        geom = [row[k] / ref for k in ("B1", "B2", "B3", "C2", "C3", "C4", "X3")]
        geom.extend(row[k] for k in ("S1", "S3"))
        alt, reynolds, mach, alpha, beta, cd, cl, cm = map(float, values)
        if not np.isfinite([*geom, alt, reynolds, mach, alpha, beta, cd, cl, cm]).all() or cd <= 0:
            raise ValueError(f"Unexpected BlendedNet++ data for {case}")
        case_ids.append(case)
        group_ids.append(mesh)
        geometry.append(geom)
        conditions.append((alt, reynolds, mach, alpha, beta))
        targets.append((cl, cd, cm))
    count = len(case_ids)
    if count != 9992 or len(set(case_ids)) != count or len(set(group_ids)) != count:
        raise ValueError("BlendedNet++ training rows do not join one-to-one")
    arrays = {
        "geometry_params": np.asarray(geometry, dtype=np.float64),
        "geometry_param_names": np.array(("b1_per_c1", "b2_per_c1", "b3_per_c1",
                                         "c2_per_c1", "c3_per_c1", "c4_per_c1", "x3_per_c1",
                                         "sweep_inner_deg", "sweep_outer_deg")),
        "case_ids": np.asarray(case_ids),
        "groups": np.asarray(group_ids),
        "case_geometry": np.arange(count, dtype=np.int64),
        "conditions": np.asarray(conditions, dtype=np.float64),
        "condition_names": np.array(("alt_kft", "reynolds", "mach", "alpha_deg", "beta_deg")),
        "targets": np.asarray(targets, dtype=np.float64),
        "target_names": np.array(("cl", "cd_total", "cm_pitch")),
        "train": np.arange(count, dtype=np.int64),
        "validation": np.empty(0, dtype=np.int64),
        "test": np.empty(0, dtype=np.int64),
    }
    archive = output / "blendednetpp_train.npz"
    with NamedTemporaryFile(dir=output, suffix=".npz", delete=False) as temp:
        np.savez_compressed(temp, **arrays)
        archive_temp = Path(temp.name)
    archive_temp.replace(archive)
    manifest = {
        "schema": "pavana-parametric-aircraft-dataset-v1",
        "artifact": archive.name,
        "artifact_sha256": sha256(archive),
        "num_cases": count,
        "unmatched_mesh_rows": len(mesh_rows) - count,
        "provenance": source,
        "source_content_range": expected_range,
        "splits": {"train": count, "validation": 0, "test": 0},
        "geometry": "Original nine normalized planform variables. Surface XYZ is outside the imported byte range.",
        "physical_labels": "Original FUN3D coefficient file. Mach range 0.05 to 0.50. Use within this domain only.",
    }
    (output / "blendednetpp_train.manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"{archive.name}: {count:,} official training rows", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", choices=("optiwing3d", "superwing", "blendednet_plus_plus"), required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--superwing-cache", type=Path)
    args = parser.parse_args(argv)
    source = json.loads(REGISTRY.read_text(encoding="utf-8-sig"))["sources"][args.source]
    if args.source == "optiwing3d":
        optiwing3d(source, args.output)
    elif args.source == "superwing":
        superwing(source, args.output, args.superwing_cache)
    else:
        blendednetpp(source, args.output)


if __name__ == "__main__":
    main()

