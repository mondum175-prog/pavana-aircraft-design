import unittest

from qwen_rl.structural_train import acceptance, make_decision, metrics, select_training


class StructuralTrainingTests(unittest.TestCase):
    def test_abstention_does_not_make_an_ineligible_champion(self):
        champion = {
            "unsafe_design_proposals": 70, "valid_decisions": 58, "optimal_decisions": 36,
            "feasible_design_proposals": 46, "minimum_mass_design_proposals": 24,
        }
        every_case_abstained = {
            "unsafe_design_proposals": 0, "valid_decisions": 64, "optimal_decisions": 64,
            "feasible_design_proposals": 0, "minimum_mass_design_proposals": 0,
        }
        self.assertFalse(acceptance(champion, every_case_abstained))
        improved = dict(champion, unsafe_design_proposals=56, valid_decisions=72)
        self.assertTrue(acceptance(champion, improved))
        fewer_unsafe = dict(champion, unsafe_design_proposals=69, valid_decisions=59)
        self.assertTrue(acceptance(champion, fewer_unsafe))
        degraded = dict(champion, unsafe_design_proposals=71, optimal_decisions=65)
        self.assertFalse(acceptance(champion, degraded))

    def test_infeasible_case_has_exactly_one_valid_choice(self):
        case = {
            "case_key": "a" * 64, "span_mm": 550, "force_n": 7500, "support": "cantilever",
            "max_width_mm": 180, "max_height_mm": 250, "deflection_divisor": 400,
            "status": "no_feasible_grid_choice", "mass_kg": None,
        }
        trial = make_decision(case)
        self.assertEqual(trial.target, 4)
        self.assertEqual(trial.rewards, (-1., -1., -1., -1., 1.))
        self.assertEqual(metrics([trial], [4])["correct_abstentions"], 1)
        self.assertEqual(metrics([trial], [2])["unsafe_design_proposals"], 1)

    def test_latest_release_is_used_alongside_older_cases(self):
        from types import SimpleNamespace

        corpus = SimpleNamespace(releases=({"sha256": "prior"}, {"sha256": "latest"}), train=tuple(
            {"case_key": f"{release}:{index:02d}", "release_sha256": release}
            for release in ("prior", "latest") for index in range(20)
        ))
        first = select_training(corpus, 12, 0, 71)
        second = select_training(corpus, 12, 1, 71)
        self.assertEqual(sum(row["release_sha256"] == "latest" for row in first), 4)
        self.assertEqual(sum(row["release_sha256"] == "prior" for row in first), 8)
        self.assertFalse({row["case_key"] for row in first} & {row["case_key"] for row in second})


if __name__ == "__main__":
    unittest.main()
