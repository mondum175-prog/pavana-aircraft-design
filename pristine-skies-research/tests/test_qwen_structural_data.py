"""Regression tests for structural training data accession and split isolation."""

import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import pyarrow as pa
import pyarrow.parquet as pq

from qwen_rl import structural_data as data


def _schema():
    return pa.schema([
        ("case_id", pa.int32()), ("support", pa.string()),
        *((field, pa.int32()) for field in data.CASE_RANGES),
        ("status", pa.string()), ("material", pa.string()),
        *((field, pa.int16()) for field in data.GEOMETRY_FIELDS),
        *((field, pa.float64()) for field in (*data.RESULT_FIELDS, data.BASELINE)),
    ], metadata={
        b"model": data.MODEL.encode(), b"evidence": data.EVIDENCE, b"carbon_boundary": data.CARBON_BOUNDARY,
    })


def _case(span, *, force=210, width=80, feasible=True):
    wall = 4
    dims = {"width_mm": width, "height_mm": 80, "wall_quarter_mm": wall}
    thickness = wall / 4000.
    side_b, side_h = width / 1000., .08
    area = side_b * side_h - (side_b - 2 * thickness) * (side_h - 2 * thickness)
    mass = area * span / 1000. * 2720.
    fields = {
        "material": "6061-T6", **dims,
        "mass_kg": mass, "deflection_mm": 1.,
        "bending_mpa": 10., "neutral_axis_shear_mpa": 1.,
        "von_mises_bound_mpa": 11., "elastic_plate_buckling_mpa": 100.,
        **{field: factor * mass for field, factor in data.CARBON_FIELDS.items()},
        data.BASELINE: mass,
    }
    if not feasible:
        fields = dict.fromkeys(fields)
    return {
        "support": "simple_center", "span_mm": span, "max_width_mm": 80, "max_height_mm": 80,
        "force_n": force, "deflection_divisor": 200,
        "status": data.FEASIBLE if feasible else data.INFEASIBLE, **fields,
    }


def _write_release(path, rows, *, manifest_overrides=None, verification_overrides=None):
    path.mkdir()
    table = pa.Table.from_pylist([{"case_id": index, **row} for index, row in enumerate(rows)], schema=_schema())
    dataset = path / "structures.parquet"
    pq.write_table(table, dataset)
    payload = dataset.read_bytes()
    fingerprint = hashlib.sha256(payload).hexdigest()
    feasible = [row for row in rows if row["status"] == data.FEASIBLE]
    geometries = {
        (row["span_mm"], *sorted((row["width_mm"], row["height_mm"])), row["wall_quarter_mm"])
        for row in feasible
    }
    configurations = {(*record, "6061-T6") for record in geometries}
    counts = {
        "case_count_with_feasible_6061_baseline": len(feasible), "case_count_lighter_than_6061_baseline": 0,
    }
    manifest = {
        **counts,
        "model": data.MODEL, "data_license": data.LICENCE, "file": dataset.name, "bytes": len(payload),
        "sha256": fingerprint, "unique_cases": len(rows), "candidate_configurations_per_case": 522,
        "feasible_optimized_cases": len(feasible), "no_feasible_grid_choice": len(rows) - len(feasible),
        "unique_feasible_geometries": len(geometries), "unique_feasible_geometry_material_pairs": len(configurations),
        **(manifest_overrides or {}),
    }
    verification = {
        **counts,
        "status": "pass", "manifest_checked": True, "dataset": dataset.name, "sha256": fingerprint,
        "cases": len(rows), "unique_case_keys": len(rows), "independently_enumerated_cases": len(rows),
        "independently_enumerated_case_ids": "all",
        "feasible_cases": len(feasible), "infeasible_cases": len(rows) - len(feasible),
        "unique_feasible_geometries_without_material": len(geometries),
        "unique_feasible_span_section_material_configurations": len(configurations),
        **(verification_overrides or {}),
    }
    (path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    (path / "verification.json").write_text(json.dumps(verification), encoding="utf-8")
    return dataset


class ReleaseTests(unittest.TestCase):
    def test_ingests_current_schema_and_drops_no_status_labels(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "v0.1.0"
            _write_release(path, [_case(700), _case(900, feasible=False)])
            release = data.load_structural_release(path)
        self.assertEqual(release.accession["verified_cases"], 2)
        self.assertEqual(release.accession["infeasible"], 1)
        self.assertEqual(release.rows[0]["release_sha256"], release.accession["sha256"])
        self.assertEqual(release.rows[1]["status"], data.INFEASIBLE)
        self.assertIsNone(release.rows[1]["mass_kg"])

    def test_partial_unlicensed_and_bad_hash_releases_remain_rejected(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write_release(root / "v0.1.0", [_case(700)])
            _write_release(root / "v0.1.1", [_case(710)], verification_overrides={
                "independently_enumerated_case_ids": [0],
            })
            _write_release(root / "v0.1.2", [_case(710)], manifest_overrides={"data_license": "unknown"})
            payload = _write_release(root / "v0.1.3", [_case(710)])
            payload.write_bytes(payload.read_bytes() + b"edited")
            result = data.load_structural_corpus(root)
        self.assertEqual(len(result.train), 1)
        self.assertEqual(len(result.releases), 1)
        self.assertIn("Partial enumeration", result.rejected[0]["reason"])
        self.assertIn("licence", result.rejected[1]["reason"])
        self.assertIn("SHA-256", result.rejected[2]["reason"])

    def test_solver_outputs_must_be_finite_and_infeasible_outputs_null(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            infeasible = {**_case(700, feasible=False), "mass_kg": 1.}
            nonfinite = {**_case(700), "bending_mpa": float("inf")}
            _write_release(root / "v0.1.0", [infeasible])
            _write_release(root / "v0.1.1", [nonfinite])
            result = data.load_structural_corpus(root)
        self.assertFalse(result.releases)
        self.assertIn("fabricated outputs", result.rejected[0]["reason"])
        self.assertIn("Nonfinite", result.rejected[1]["reason"])

    def test_physical_identity_survives_append_and_conflicts_do_not_ingest(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            first = root / "v0.1.0"
            _write_release(first, [_case(700), _case(900), _case(995)])
            initial = data.load_structural_corpus(root)
            _write_release(root / "v0.1.1", [_case(710), _case(700), _case(1010)])
            _write_release(root / "v0.1.2", [_case(715), _case(700, width=64)])
            result = data.load_structural_corpus([root, first])
        self.assertEqual(len(initial.train), 1)
        self.assertEqual(len(result.train), 2)
        self.assertEqual(len(result.heldout), 2)
        self.assertEqual(result.guard_cases, 1)
        self.assertEqual(result.releases[1]["duplicate_cases"], 1)
        self.assertEqual(result.heldout, initial.heldout)
        self.assertEqual(len(result.rejected), 1)
        self.assertIn("Conflicting result", result.rejected[0]["reason"])
        self.assertEqual({row["span_mm"] for row in result.train}, {700, 710})
        self.assertEqual({row["span_mm"] for row in result.heldout}, {900, 995})

    def test_train_span_bands_keep_a_guard_from_every_heldout_span(self):
        spans = range(550, 3001)
        heldout = [span for span in spans if data.split_for_span(span) == "heldout"]
        train = [span for span in spans if data.split_for_span(span) == "train"]
        self.assertTrue(heldout and train)
        for span in train:
            guard = max(20, (span + 49) // 50)
            self.assertGreaterEqual(min(abs(other - span) for other in heldout), guard)


if __name__ == "__main__":
    unittest.main()
