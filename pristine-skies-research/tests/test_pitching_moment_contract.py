import copy
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path
import sqlite3
from tempfile import TemporaryDirectory
import unittest

from integrations import pitching_moment_contract as pitch
from ps.core import digest, identity, save


def matched(moment, drag=.005):
    return {
        "status": "matched",
        "points": [
            {"status": "matched", "target_cl": target, "actual_cl": target, "cmy": moment, "cdiw": drag}
            for target in pitch.NATIVE_LIFT_TARGETS
        ],
    }


def artifact(folder, name, data):
    path = folder / name
    save(path, data)
    return {"path": str(path), "sha256": digest(path)}


def record(folder, **changes):
    return {
        "run_id": "fixture-a71-1", "group": "research", "assignment": "validation", "method": "A",
        "scope": "native_isolated_wing", "candidate_sha256": "a" * 64,
        "benchmark_sha256": pitch.FROZEN_AIRCRAFT_BENCHMARK_SHA256, "status": "observed",
        "source": artifact(folder, "solver.json", {"status": "matched"}), "result": {"fixture": True},
        **changes,
    }


def independent(folder, evidence, candidate):
    return artifact(folder, "replay.json", {
        "schema": "pavana-pitching-independent-replay-v1", "record_sha256": identity(evidence),
        "candidate_sha256": evidence["candidate_sha256"], "benchmark_sha256": evidence["benchmark_sha256"],
        "scope": evidence["scope"], "independent_replay": True, "status": "verified",
        "native_candidate": candidate, "native_stock": matched(-.10),
    })


class PitchingMomentContractTests(unittest.TestCase):
    def test_native_bound_preserves_existing_stock_magnitude_definition(self):
        policy = pitch.load_contract(pitch.LEGACY_CONFIG_PATH)
        self.assertEqual(policy["allocation"], {"research": 10, "production": 30})
        stock = matched(-.1)
        self.assertTrue(pitch.screen_native(matched(.1), stock, policy=policy)["pitch_pass"])
        candidate = matched(-.104)
        candidate["points"][-1]["cmy"] = -.106
        measured = pitch.screen_native(candidate, stock, policy=policy)
        self.assertFalse(measured["pitch_pass"])
        self.assertAlmostEqual(measured["max_extra_abs_cmy"], .006)
        self.assertFalse(pitch.screen_native(matched(.0051), matched(0), policy=policy)["pitch_pass"])
        self.assertTrue(pitch.screen_native(matched(.005), matched(0), policy=policy)["pitch_pass"])
        candidate["points"][-1]["actual_cl"] = .399
        self.assertIsNone(pitch.screen_native(candidate, stock, policy=policy)["pitch_pass"])
        reported = matched(-.102)
        reported["native_conditions"] = {"mach": .72}
        self.assertIsNone(pitch.screen_native(reported, stock, policy=policy)["pitch_pass"])
        policy["approved_native"]["max_extra_abs_cmy"] = .006
        with self.assertRaisesRegex(ValueError, "unchanged"):
            pitch.screen_native(candidate, stock, policy=policy)

    def test_active_policy_reports_native_moment_without_qualifying_aircraft(self):
        policy = pitch.load_contract()
        native = pitch.screen_native(matched(-.14), matched(-.1), policy=policy)
        self.assertEqual(native["status"], "matched")
        self.assertAlmostEqual(native["max_extra_abs_cmy"], .04)
        self.assertIsNone(native["max_extra_abs_cmy_limit"])
        self.assertIsNone(native["pitch_pass"])
        self.assertFalse(native["wing_cap_enforced"])
        self.assertEqual(native["full_aircraft_trim_status"], "requires_candidate_bound_evidence")
        self.assertEqual(policy["aircraft_acceptance"]["absolute_cm_residual_lt"], .001)

    def test_section_limits_have_research_scope_and_real_uncertainty_buffer(self):
        result = pitch.screen_section(-.091, "C", lower=-.092, uncertainty=.002)
        self.assertTrue(result["point_pass"])
        self.assertFalse(result["uncertainty_buffered_pass"])
        self.assertEqual(result["status"], "provisional_research_comparison")
        self.assertAlmostEqual(pitch.screen_section(-.095, "C", lower=-.092)["violation"], .003)
        self.assertTrue(pitch.screen_section(-.08, "B", target=-.08, half_width=.001)["point_pass"])
        self.assertFalse(pitch.screen_section(-.03, "D", lower=-.092, upper=-.05)["point_pass"])
        self.assertIsNone(pitch.screen_section(-.1, "F")["point_pass"])
        self.assertIsNone(pitch.screen_section(-.1, "C")["point_pass"])
        with self.assertRaises(ValueError):
            pitch.screen_section(True, "C", lower=-.092)

    def test_shared_records_are_idempotent_and_replay_is_independent(self):
        with TemporaryDirectory() as temporary:
            folder = Path(temporary)
            database = folder / "evidence.sqlite3"
            observed = record(folder)
            with ThreadPoolExecutor(3) as pool:
                row_ids = list(pool.map(lambda _: pitch.store_record(database, observed), range(6)))
            self.assertEqual(len(set(row_ids)), 1)
            self.assertEqual(pitch.read_validated(database), [])
            validated = {**observed, "status": "validated"}
            validated["validation"] = independent(folder, validated, matched(-.101))
            pitch.store_record(database, validated)
            result, = pitch.read_validated(database)
            self.assertTrue(result["native_screen"]["pitch_pass"])
            self.assertEqual(result["permitted_use"], "geometry_nomination_or_surrogate_evaluation")
            with closing(sqlite3.connect(database)) as connection:
                self.assertEqual(connection.execute("SELECT count(*) FROM pitch_evidence").fetchone()[0], 2)
            Path(observed["source"]["path"]).write_text("changed", encoding="utf-8")
            with self.assertRaisesRegex(ValueError, "declared hash"):
                pitch.read_validated(database)

    def test_provisional_and_otherwise_valid_pitch_failures_cannot_be_shared(self):
        with TemporaryDirectory() as temporary:
            folder = Path(temporary)
            database = folder / "evidence.sqlite3"
            with self.assertRaisesRegex(ValueError, "Method A"):
                pitch.store_record(database, record(folder, group="production", method="F"))
            wrong_source = artifact(folder, "wrong-run.json", {"run_id": "wrong-run"})
            with self.assertRaisesRegex(ValueError, "Source receipt run_id"):
                pitch.store_record(database, record(folder, source=wrong_source))
            no_proof = record(folder, status="validated")
            with self.assertRaisesRegex(ValueError, "Evidence"):
                pitch.store_record(database, no_proof)
            pitch_fail = no_proof | {"validation": independent(folder, no_proof, matched(-.11))}
            pitch.store_record(database, pitch_fail)
            self.assertEqual(pitch.read_validated(database), [])

    def test_proposal_review_requires_all_evidence_and_separate_explicit_approval(self):
        with TemporaryDirectory() as temporary:
            folder = Path(temporary)
            proposal = {
                "version": "fixture-pitch-v2", "benchmark_sha256": pitch.FROZEN_AIRCRAFT_BENCHMARK_SHA256,
                "candidate_sha256": "a" * 64,
            }
            review = pitch.review_proposal(proposal)
            self.assertIn("aircraft_trim", review["missing"])
            self.assertIn("structural_geometry", review["missing"])
            self.assertFalse(review["approved_for_separate_manual_adoption"])
            proposal["flight_envelopes"] = {
                phase: {"reference": "aircraft_cg_nose_up_positive", "cm_min": -.1,
                        "cm_max": .1, "numerical_tolerance": 1e-4, "uncertainty": .002,
                        "conditions": {"mach": .78, "reynolds": 37_086_707,
                                       "target_cl": .35, "configuration": "test fixture"}}
                for phase in pitch.PHASES
            }
            proposal_hash = identity(proposal)
            proposal["evidence"] = {
                key: artifact(folder, key + ".json", {
                    "schema": "pavana-pitching-proposal-check-v1", "name": key,
                    "proposal_sha256": proposal_hash, "candidate_sha256": proposal["candidate_sha256"],
                    "benchmark_sha256": proposal["benchmark_sha256"], "status": "verified_pass",
                })
                for key in pitch.PROPOSAL_CHECKS
            }
            self.assertEqual(pitch.review_proposal(proposal)["status"], "independently_validated_awaiting_approval")
            approval = artifact(folder, "approval.json", {
                "schema": "pavana-pitching-explicit-approval-v1", "proposal_sha256": proposal_hash,
                "approved_by_user": True, "approval_message_id": "fixture",
            })
            review = pitch.review_proposal(proposal, approval)
            self.assertTrue(review["approved_for_separate_manual_adoption"])
            self.assertFalse(review["active_production_benchmark_changed"])
            changed = copy.deepcopy(proposal)
            changed["flight_envelopes"]["takeoff"]["cm_max"] = .2
            with self.assertRaisesRegex(ValueError, "Independent proposal evidence"):
                pitch.review_proposal(changed, approval)


if __name__ == "__main__":
    unittest.main()

