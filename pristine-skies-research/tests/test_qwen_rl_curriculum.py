import json
from itertools import islice
from types import SimpleNamespace
import unittest

from qwen_rl.curriculum import GoldilocksCurriculum, make_sampler_factory


class CurriculumTests(unittest.TestCase):
    def test_counts_full_groups_and_tokens_once(self):
        curriculum = GoldilocksCurriculum(["a", "b"], ["heldout"])
        self.assertTrue(curriculum.observe("a", [0, 1, 0, 1], [3, 4, 5, 6], group_id="epoch:0:0"))
        self.assertTrue(curriculum.observe("a", [0, 1, 0, 1], [3, 4, 5, 6], group_id="epoch:0:0"))
        self.assertFalse(curriculum.observe("b", [1, 1, 1, 1], [2, 2, 2, 2], group_id="epoch:0:1"))
        report = curriculum.report()
        self.assertEqual(report["observed_groups"], 2)
        self.assertEqual(report["observed_rollouts"], 8)
        self.assertEqual(report["all_passed_groups"], 1)
        self.assertEqual(report["mixed_reward_groups"], 1)
        self.assertEqual(report["prompt_coverage"], 1.)
        self.assertEqual(report["effective_group_fraction"], .5)
        self.assertEqual(report["generated_completion_tokens"], 26)
        self.assertEqual(report["mixed_group_completion_tokens"], 18)
        self.assertAlmostEqual(report["mixed_group_token_fraction"], 18 / 26)

        with self.assertRaisesRegex(ValueError, "Conflicting repeat"):
            curriculum.observe("a", [0, 0, 0, 1], [3, 4, 5, 6], group_id="epoch:0:0")

    def test_never_admits_holdout_or_partial_group(self):
        with self.assertRaises(ValueError):
            GoldilocksCurriculum(["seen"], ["seen"])
        curriculum = GoldilocksCurriculum(["seen"], ["heldout"])
        with self.assertRaisesRegex(ValueError, "training roster"):
            curriculum.observe("heldout", [0, 0, 0, 1])
        for rewards, tokens in (([0, 1], None), ([0, 0, 1, .2], None), ([0, 0, 1, True], None),
                                ([0, 0, 1, 1], [1, 1, 1]), ([0, 0, 1, 1], [1, 1, 1, -1])):
            with self.subTest(rewards=rewards, tokens=tokens), self.assertRaises(ValueError):
                curriculum.observe("seen", rewards, tokens)
        with self.assertRaises(ValueError):
            curriculum.allocate(2, 0)
        self.assertEqual(curriculum.report()["observed_groups"], 0)
        self.assertEqual(curriculum.allocate(1, 0), ["seen"])

    def test_cold_start_exploration_and_revival(self):
        curriculum = GoldilocksCurriculum(["a", "b", "c"], saturated_weight=0.)
        for step in range(24):
            selected, = curriculum.allocate(1, step)
            curriculum.observe(selected, [1, 0, 1, 0])
        self.assertEqual(curriculum.report()["observed_training_prompts"], 3)

        curriculum.observe("b", [0, 0, 0, 0])
        curriculum.observe("b", [0, 0, 0, 0])
        self.assertEqual(curriculum.status("b"), "saturated_hard")
        probes = []
        for step in range(24, 65):
            selected, = curriculum.allocate(1, step)
            probes.append(selected)
            curriculum.observe(selected, [0, 0, 0, 0] if selected == "b" else [1, 0, 1, 0])
        self.assertIn("b", probes)
        self.assertIn("a", probes)
        self.assertIn("c", probes)
        curriculum.observe("b", [1, 0, 1, 0])
        self.assertEqual(curriculum.status("b"), "informative")

    def test_revisits_informative_prompt_before_full_roster_coverage(self):
        cold_ids = [f"cold-{index}" for index in range(256)]
        curriculum = GoldilocksCurriculum(["mixed", *cold_ids], seed=71)
        curriculum.observe("mixed", [0, 1, 0, 1])
        selected = [curriculum.allocate(1, step)[0] for step in range(20)]
        self.assertGreater(selected.count("mixed"), 5)
        self.assertTrue(set(selected).intersection(cold_ids))

    def test_all_saturated_batches_still_return_unique_groups(self):
        curriculum = GoldilocksCurriculum(["a", "b", "c"], saturated_weight=0.)
        for key in curriculum.training_ids:
            for _ in range(2):
                curriculum.observe(key, [0, 0, 0, 0])
        self.assertEqual(set(curriculum.allocate(3, 8)), set(curriculum.training_ids))

    def test_online_allocation_keeps_more_mixed_groups_at_equal_budget(self):
        table = {**{f"easy-{i}": [1, 1, 1, 1] for i in range(6)},
                 **{f"hard-{i}": [0, 0, 0, 0] for i in range(6)},
                 **{f"mixed-{i}": [0, 1, 0, 1] for i in range(4)}}
        adaptive = GoldilocksCurriculum(table, ["heldout"], seed=2026)
        uniform = GoldilocksCurriculum(table, ["heldout"], seed=2026, mode="uniform")
        for step in range(40):
            for curriculum in (adaptive, uniform):
                allocation = curriculum.allocate(4, step)
                self.assertEqual(len(set(allocation)), 4)
                for slot, prompt_id in enumerate(allocation):
                    curriculum.observe(prompt_id, table[prompt_id], [20] * 4, group_id=f"{step}:{slot}")
        result, baseline = adaptive.report(), uniform.report()
        self.assertEqual(result["prompt_coverage"], 1.)
        self.assertEqual(baseline["generated_completion_tokens"], result["generated_completion_tokens"])
        self.assertGreater(result["mixed_reward_groups"], baseline["mixed_reward_groups"])

    def test_checkpoint_replays_allocation_and_observation(self):
        trainer = GoldilocksCurriculum(["b", "c", "a"], ["heldout"], window=2)
        trainer.observe("a", [0, 1, 0, 1], [10, 9, 8, 10], group_id="run:0")
        restored = GoldilocksCurriculum(["c", "a", "b"], ["heldout"], window=2)
        restored.load_state_dict(json.loads(json.dumps(trainer.state_dict())))
        restored.observe("a", [0, 1, 0, 1], [10, 9, 8, 10], group_id="run:0")
        self.assertEqual(restored.allocate(2, 3), trainer.allocate(2, 3))
        self.assertEqual(restored.report(), trainer.report())
        state = trainer.state_dict()
        state["prompts"]["heldout"] = state["prompts"]["a"]
        with self.assertRaisesRegex(ValueError, "prompt roster"):
            restored.load_state_dict(state)

    def test_sampler_keeps_prompt_groups_and_reuse_blocks_intact(self):
        ids = ["a", "b", "c", "d", "e", "f"]
        dataset = [{"id": name} for name in reversed(ids)]
        curriculum = GoldilocksCurriculum(ids, ["heldout"], seed=8)
        factory = make_sampler_factory(curriculum)
        config = SimpleNamespace(generation_batch_size=8, steps_per_generation=2, dataloader_num_workers=0)
        trainer = SimpleNamespace(accelerator=SimpleNamespace(num_processes=1), args=config,
                                  num_generations=4, num_iterations=2)
        sampler = factory(trainer, dataset)
        self.assertEqual(len(sampler), 3 * 8 * 4)
        stream = iter(sampler)
        first = list(islice(stream, 8))
        self.assertEqual(first, [first[0]] * 4 + [first[4]] * 4)
        self.assertNotEqual(first[0], first[4])
        for index in (first[0], first[4]):
            curriculum.observe(dataset[index]["id"], [1, 0, 1, 0])
        for _ in range(3):
            self.assertEqual(list(islice(stream, 8)), first)
        expected = curriculum.allocate(2, 1)
        next_block = list(islice(stream, 8))
        self.assertEqual([dataset[i]["id"] for i in next_block[::4]], expected)

        trainer.accelerator.num_processes = 2
        with self.assertRaises(ValueError):
            factory(trainer, dataset)
        trainer.accelerator.num_processes = 1
        with self.assertRaisesRegex(ValueError, "trainer dataset"):
            factory(trainer, [{"id": "heldout"}, *dataset[1:]])


if __name__ == "__main__":
    unittest.main()
