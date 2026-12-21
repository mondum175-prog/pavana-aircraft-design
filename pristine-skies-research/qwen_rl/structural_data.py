"""Accession controls and append-stable splits for PAVANA's beam benchmark."""

from dataclasses import dataclass
import hashlib
import json
import math
from pathlib import Path
import re


MODEL = "pavana-aluminium-box-beam-v1"
LICENCE = "CC-BY-4.0"
RELEASE_FILES = ("manifest.json", "verification.json", "structures.parquet")
EVIDENCE = b"analytical sizing under assumed loading, not measured"
CARBON_BOUNDARY = b"primary aluminium production proxy, no part manufacturing or use phase"
CASE_RANGES = {
    "span_mm": (550, 3000),
    "max_width_mm": (45, 180),
    "max_height_mm": (65, 250),
    "force_n": (120, 7500),
    "deflection_divisor": (100, 400),
}
CASE_FIELDS = ("support", *CASE_RANGES)
GEOMETRY_FIELDS = ("width_mm", "height_mm", "wall_quarter_mm")
CARBON_FIELDS = {
    "aluminium_co2e_low_kg": 4.5,
    "aluminium_co2e_reference_kg": 15.1,
    "aluminium_co2e_high_kg": 22.0,
}
RESULT_FIELDS = (
    "mass_kg", "deflection_mm", "bending_mpa", "neutral_axis_shear_mpa",
    "von_mises_bound_mpa", "elastic_plate_buckling_mpa", *CARBON_FIELDS,
)
BASELINE = "baseline_6061_mass_kg"
FEASIBLE = "feasible"
INFEASIBLE = "no_feasible_grid_choice"
MATERIAL_YIELD_MPA = {"6061-T6": 262., "7075-T6": 475.}
MATERIAL_DENSITY = {"6061-T6": 2720., "7075-T6": 2800.}
SUPPORTS = {"cantilever", "simple_center"}
GROUP_WIDTH_MM = 200
GROUP_PERIOD = 5
HELDOUT_GROUP = 4
SPLIT_VERSION = "span-band-200mm-v1"
VERSION_PATTERN = re.compile(r"v?(\d+)\.(\d+)\.(\d+)([-+].*)?", re.IGNORECASE)


@dataclass(frozen=True)
class StructuralRelease:
    accession: dict
    rows: tuple[dict, ...]


@dataclass(frozen=True)
class StructuralCorpus:
    train: tuple[dict, ...]
    heldout: tuple[dict, ...]
    releases: tuple[dict, ...]
    rejected: tuple[dict, ...]
    guard_cases: int


def _require(condition, message):
    if not condition:
        raise ValueError(message)


def _unique_object(pairs):
    value = {}
    for key, item in pairs:
        _require(key not in value, f"Duplicate JSON field {key}")
        value[key] = item
    return value


def _reject_constant(name):
    raise ValueError(f"Nonfinite JSON constant {name}")


def _read_object(path):
    data = json.loads(path.read_text(encoding="utf-8-sig"), object_pairs_hook=_unique_object,
                      parse_constant=_reject_constant)
    _require(type(data) is dict, f"{path.name} must hold a JSON object")
    return data


def _int_equals(value, expected, name):
    _require(type(value) is int and value == expected, f"{name} must equal {expected}")


def _compare_number(actual, expected):
    return math.isclose(actual, expected, rel_tol=1e-9, abs_tol=1e-10)


def _check_schema(schema):
    import pyarrow as pa

    expected = pa.schema([
        ("case_id", pa.int32()), ("support", pa.string()),
        *((field, pa.int32()) for field in CASE_RANGES),
        ("status", pa.string()), ("material", pa.string()),
        *((field, pa.int16()) for field in GEOMETRY_FIELDS),
        *((field, pa.float64()) for field in (*RESULT_FIELDS, BASELINE)),
    ])
    _require(schema.remove_metadata() == expected, "Unsupported beam Parquet schema")
    metadata = schema.metadata or {}
    _require(metadata.get(b"model") == MODEL.encode(), "Parquet analysis method differs from the manifest")
    _require(metadata.get(b"evidence") == EVIDENCE, "Unrecognized structural evidence type")
    _require(metadata.get(b"carbon_boundary") == CARBON_BOUNDARY, "Unrecognized carbon boundary")


def _check_row(row, index):
    _int_equals(row["case_id"], index, "Case ID")
    _require(row["support"] in SUPPORTS, f"Invalid support in case {index}")
    for field, (low, high) in CASE_RANGES.items():
        value = row[field]
        _require(type(value) is int and low <= value <= high, f"Invalid {field} in case {index}")
    _require(row["status"] in (FEASIBLE, INFEASIBLE), f"Invalid status in case {index}")
    outputs = ("material", *GEOMETRY_FIELDS, *RESULT_FIELDS)
    if row["status"] == INFEASIBLE:
        _require(all(row[field] is None for field in (*outputs, BASELINE)),
                 f"Infeasible case {index} contains fabricated outputs")
        return
    material = row["material"]
    width, height, quarter_mm = (row[field] for field in GEOMETRY_FIELDS)
    _require(material in MATERIAL_YIELD_MPA and all(type(x) is int for x in (width, height, quarter_mm)),
             f"Missing material or section dimensions in case {index}")
    _require(all(type(row[field]) is float and math.isfinite(row[field]) and row[field] > 0
                 for field in RESULT_FIELDS), f"Nonfinite or missing result in case {index}")
    _require(4 <= quarter_mm <= 32 and min(width, height) > quarter_mm / 2
             and row["span_mm"] >= 8 * max(width, height),
             f"Invalid or nonslender hollow section in case {index}")
    for field, side in (("max_width_mm", width), ("max_height_mm", height)):
        _require(side in {row[field] * share // 100 for share in (65, 80, 100)},
                 f"Section does not belong to the envelope grid in case {index}")
    side_b, side_h, thickness = width / 1000., height / 1000., quarter_mm / 4000.
    area = side_b * side_h - (side_b - 2 * thickness) * (side_h - 2 * thickness)
    expected_mass = area * row["span_mm"] / 1000 * MATERIAL_DENSITY[material]
    _require(_compare_number(row["mass_kg"], expected_mass), f"Mass does not match the geometry in case {index}")
    _require(all(_compare_number(row[field], expected_mass * factor) for field, factor in CARBON_FIELDS.items()),
             f"Carbon scenario does not match the declared mass and factors in case {index}")
    _require(1.5 * row["von_mises_bound_mpa"] <= MATERIAL_YIELD_MPA[material] + 1e-9
             and 1.5 * row["bending_mpa"] <= row["elastic_plate_buckling_mpa"] + 1e-9
             and row["deflection_mm"] <= row["span_mm"] / row["deflection_divisor"] + 1e-9,
             f"Reported feasible case {index} violates a screening threshold")
    baseline = row[BASELINE]
    if baseline is not None:
        _require(type(baseline) is float and math.isfinite(baseline)
                 and baseline >= row["mass_kg"] - 1e-10,
                 f"Invalid matched 6061 baseline in case {index}")
    if material == "6061-T6":
        _require(baseline is not None and _compare_number(baseline, expected_mass),
                 f"6061 winner disagrees with the matched 6061 baseline in case {index}")


def _case_identity(row):
    physical = tuple(row[field] for field in CASE_FIELDS)
    key = hashlib.sha256(json.dumps((MODEL, physical), separators=(",", ":")).encode("ascii")).hexdigest()
    return physical, key


def load_structural_release(path):
    """Load a complete local release only when its source, checksum and receipt agree."""
    import pyarrow as pa
    import pyarrow.parquet as pq

    path = Path(path).resolve()
    manifest_name, verification_name, data_name = RELEASE_FILES
    manifest = _read_object(path / manifest_name)
    verification = _read_object(path / verification_name)
    _require(manifest.get("model") == MODEL, f"Unsupported structural model {manifest.get('model')!r}")
    _require(manifest.get("data_license") == LICENCE, f"Expected dataset licence {LICENCE}")
    _require(manifest.get("file") == data_name and verification.get("dataset") == data_name,
             "Manifest or verifier names a different data object")
    _require(verification.get("status") == "pass" and verification.get("manifest_checked") is True,
             "A passing manifest-checked verification receipt is required")
    payload = (path / data_name).read_bytes()
    fingerprint = hashlib.sha256(payload).hexdigest()
    _require(manifest.get("sha256") == verification.get("sha256") == fingerprint,
             "Parquet SHA-256 differs from the manifest or verification receipt")
    _int_equals(manifest.get("bytes"), len(payload), "Manifest byte count")
    _int_equals(manifest.get("candidate_configurations_per_case"), 522, "Candidate grid size")
    table = pq.read_table(pa.BufferReader(payload))
    _check_schema(table.schema)
    count = table.num_rows
    _require(count > 0, "Empty structural dataset")
    _int_equals(manifest.get("unique_cases"), count, "Manifest unique case count")
    for name in ("cases", "unique_case_keys", "independently_enumerated_cases"):
        _int_equals(verification.get(name), count, name)
    _require(verification.get("independently_enumerated_case_ids") == "all",
             "Partial enumeration receipts cannot accession training data")
    rows = table.to_pylist()
    physical_inputs, geometries, configurations = set(), set(), set()
    feasible = baselines = lighter = 0
    for index, row in enumerate(rows):
        _check_row(row, index)
        physical, key = _case_identity(row)
        _require(physical not in physical_inputs, f"Repeated physical input in case {index}")
        physical_inputs.add(physical)
        row.update(case_key=key, release_sha256=fingerprint, release_version=path.name)
        if row["status"] == FEASIBLE:
            feasible += 1
            sides = sorted((row["width_mm"], row["height_mm"]))
            geometry = (row["span_mm"], *sides, row["wall_quarter_mm"])
            geometries.add(geometry)
            configurations.add((*geometry, row["material"]))
            if row[BASELINE] is not None:
                baselines += 1
                lighter += row[BASELINE] - row["mass_kg"] > 1e-12
    counts = (
        ("feasible_optimized_cases", "feasible_cases", feasible),
        ("no_feasible_grid_choice", "infeasible_cases", count - feasible),
        ("unique_feasible_geometries", "unique_feasible_geometries_without_material", len(geometries)),
        ("unique_feasible_geometry_material_pairs", "unique_feasible_span_section_material_configurations",
         len(configurations)),
        ("case_count_with_feasible_6061_baseline", "case_count_with_feasible_6061_baseline", baselines),
        ("case_count_lighter_than_6061_baseline", "case_count_lighter_than_6061_baseline", lighter),
    )
    for manifest_name, receipt_name, actual in counts:
        _int_equals(manifest.get(manifest_name), actual, f"Manifest {manifest_name}")
        _int_equals(verification.get(receipt_name), actual, f"Receipt {receipt_name}")
    accession = {
        "path": str(path), "version": path.name, "sha256": fingerprint, "bytes": len(payload),
        "cases": count, "feasible": feasible, "infeasible": count - feasible, "split": SPLIT_VERSION,
        "verified_cases": count, "license": LICENCE, "model": MODEL,
    }
    return StructuralRelease(accession, tuple(rows))


def split_for_span(span_mm):
    """Assign full span bands and omit train rows immediately beside held-out bands.

    A section observed at a different load or in a later release keeps its split.
    The guard is at least 20 mm, rising to 2% of span, to separate nearby lengths.
    """
    group, offset = divmod(span_mm, GROUP_WIDTH_MM)
    position = group % GROUP_PERIOD
    if position == HELDOUT_GROUP:
        return "heldout"
    guard = max(20, (span_mm + 49) // 50)
    if (position == (HELDOUT_GROUP + 1) % GROUP_PERIOD and offset < guard) or (
        position == HELDOUT_GROUP - 1 and GROUP_WIDTH_MM - offset <= guard
    ):
        return "guard"
    return "train"


def _release_order(path):
    version = VERSION_PATTERN.fullmatch(path.name)
    if version:
        major, minor, patch, suffix = version.groups()
        return 0, int(major), int(minor), int(patch), suffix or "", str(path)
    return 1, 0, 0, 0, path.name, str(path)


def _discovery(roots):
    candidates, rejected = set(), []
    for root in roots:
        root = Path(root).resolve()
        try:
            if root.is_dir() and (
                VERSION_PATTERN.fullmatch(root.name) or any((root / item).is_file() for item in RELEASE_FILES)
            ):
                candidates.add(root)
                continue
            for child in root.iterdir():
                if child.is_dir() and not child.name.startswith(".") and (
                    VERSION_PATTERN.fullmatch(child.name)
                    or all((child / name).is_file() for name in RELEASE_FILES)
                ):
                    candidates.add(child.resolve())
        except OSError as error:
            rejected.append({"path": str(root), "reason": str(error)})
    return sorted(candidates, key=_release_order), rejected


def _matching_result(first, second):
    for field in ("status", "material", *GEOMETRY_FIELDS, *RESULT_FIELDS, BASELINE):
        left, right = first[field], second[field]
        if left == right:
            continue
        if not (type(left) is float and type(right) is float and _compare_number(left, right)):
            return False
    return True


def load_structural_corpus(root_or_roots):
    """Accession valid releases, keeping duplicate physical inputs in only one partition."""
    roots = (root_or_roots,) if isinstance(root_or_roots, (str, Path)) else tuple(root_or_roots)
    candidates, rejected = _discovery(roots)
    releases, unique = [], {}
    for candidate in candidates:
        try:
            release = load_structural_release(candidate)
            incoming = {}
            for row in release.rows:
                key = row["case_key"]
                if key not in unique:
                    incoming[key] = row
                elif not _matching_result(unique[key], row):
                    raise ValueError(f"Conflicting result for previously admitted physical case {key}")
            releases.append({
                **release.accession,
                "new_cases": len(incoming), "duplicate_cases": len(release.rows) - len(incoming),
                "new_train_cases": sum(split_for_span(row["span_mm"]) == "train" for row in incoming.values()),
                "new_heldout_cases": sum(
                    split_for_span(row["span_mm"]) == "heldout" for row in incoming.values()
                ),
            })
            unique.update(incoming)
        except (OSError, ValueError) as error:
            rejected.append({"path": str(candidate), "reason": str(error)})
    partitions = {"train": [], "heldout": []}
    guards = 0
    for key in sorted(unique):
        row = unique[key]
        split = split_for_span(row["span_mm"])
        if split == "guard":
            guards += 1
        else:
            partitions[split].append(row)
    return StructuralCorpus(tuple(partitions["train"]), tuple(partitions["heldout"]),
                            tuple(releases), tuple(rejected), guards)
