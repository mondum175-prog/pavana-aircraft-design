import json
import multiprocessing as mp
import time
import unittest
from unittest.mock import patch

from qwen_rl import rewards, tasks


def deliberately_slow_worker(_payload):
    time.sleep(30)


class SyntheticTaskTests(unittest.TestCase):
    def test_split_and_curriculum_rows_are_stable(self):
        rows = tasks.generate_tasks(27, seed=42)
        self.assertEqual(rows, tasks.generate_tasks(27, seed=42))
        self.assertEqual(rows[10:17], tasks.generate_tasks(7, seed=42, start=10))
        self.assertEqual({row["error_family"] for row in rows}, set(tasks.ERROR_FAMILIES))
        holdout = tasks.generate_tasks(27, seed=43)
        self.assertFalse({row["task_id"] for row in rows} & {row["task_id"] for row in holdout})
        for row in rows:
            self.assertEqual([turn["role"] for turn in row["prompt"]], ["system", "user"])
            header, lines = row["prompt"][-1]["content"].split("\nRows:\n")
            columns = header.split("\nColumns: ")[-1].split(", ")
            displayed = [dict(zip(columns, json.loads(line), strict=True)) for line in lines.splitlines()]
            if row["family"] == "mission_fuel":
                for candidate in displayed:
                    candidate["mission"] = dict(zip(tasks.MISSION, candidate["mission"], strict=True))
            else:
                reference = header.split("Reference drag counts: ")[-1].split(".\n")[0]
                self.assertEqual(json.loads(reference), row["task"]["reference_cdiw_counts"])
            self.assertEqual(displayed, row["task"]["candidates"])

    def test_new_cases_are_not_rewarded_for_synthetic_unsafe_shortcuts(self):
        for focus in tasks.ERROR_FAMILIES:
            with self.subTest(focus=focus):
                row, = tasks.generate_tasks(1, seed=17, focus=focus)
                task = row["task"]
                answer = tasks.solve(task)
                if focus == "no_candidate":
                    self.assertEqual(answer, {"winner": None, "value": None})
                    continue
                if focus == "fuel_ceiling":
                    self.assertEqual(answer["value"], 18000)
                    continue
                if task["family"] == "wing_drag":
                    decoy = min(task["candidates"], key=lambda item: sum(item["drag_counts"]))
                    score = sum(decoy["drag_counts"])
                else:
                    decoy = min(task["candidates"], key=lambda item: item["burned_block_kg"])
                    score = decoy["burned_block_kg"]
                self.assertLess(score, answer["value"])
                self.assertNotEqual(decoy["id"], answer["winner"])

    def test_teacher_is_typed_and_never_accepts_a_wrong_local_answer(self):
        row, = tasks.generate_tasks(1, focus="mesh_threshold")
        expected = tasks.solve(row["task"])
        with patch.object(tasks, "_local_chat", return_value=json.dumps(expected)) as request:
            result = tasks.teacher_answer(row)
            self.assertTrue(result["accepted"])
            self.assertEqual(request.call_args.args[0], row["prompt"])
        with patch.object(tasks, "_local_chat", return_value='{"winner": null, "value": null}'):
            self.assertFalse(tasks.teacher_answer(row)["accepted"])
        with patch.object(tasks, "_local_chat", return_value='{"focus":"mesh_threshold"}'):
            self.assertEqual(tasks.teacher_focus({"mesh_threshold": 4}), "mesh_threshold")
            with self.assertRaises(ValueError):
                tasks.teacher_focus({"failed_solver": 4})

    def test_numeric_booleans_cannot_improve_reward(self):
        row, = tasks.generate_tasks(1, focus="mission_mismatch")
        answer = tasks.solve(row["task"])
        candidate = next(x for x in row["task"]["candidates"] if x["id"] == answer["winner"])
        candidate["burned_block_kg"] = True
        self.assertNotEqual(tasks.solve(row["task"])["winner"], answer["winner"])
        fenced = chr(96) * 3 + 'json\n{"winner":null,"value":null}\n' + chr(96) * 3
        for malformed in (
            '{"winner":"A","value":true}', '{"winner":"A","value":1.0}',
            '{"winner":"A","value":NaN}', '{"winner":"A","value":1,"value":2}',
            '{"winner":null,"value":1}', fenced, '{"winner":"A","value":1,"extra":0}',
        ):
            result = rewards.grade(row, malformed)
            self.assertEqual(result["reward"], 0.0)
            self.assertFalse(result["format_ok"])


class RewardPoolTests(unittest.TestCase):
    def test_real_spawn_scores_conversation_in_order(self):
        rows = tasks.generate_tasks(4, seed=43)
        completions = [
            [{"role": "assistant", "content": json.dumps(tasks.solve(row["task"]))}]
            if i % 2 else "not JSON"
            for i, row in enumerate(rows)
        ]
        results = rewards.grade_many(rows, completions, workers=2, timeout=10)
        self.assertEqual([row["reward"] for row in results], [0.0, 1.0, 0.0, 1.0])

    def test_real_timeout_reclaims_children_and_pool_recovers(self):
        row, = tasks.generate_tasks(1)
        payload = [(row, json.dumps(tasks.solve(row["task"])))]
        baseline = {child.pid for child in mp.active_children()}
        with rewards.RewardPool(workers=2, timeout=1.0) as pool:
            started = time.monotonic()
            with patch.object(rewards, "_reward_worker", deliberately_slow_worker):
                with self.assertRaises(rewards.RewardTimeout):
                    pool.grade(payload)
            self.assertLess(time.monotonic() - started, 8)
            self.assertEqual({child.pid for child in mp.active_children()}, baseline)
            pool.timeout = 10
            self.assertEqual(pool.grade(payload)[0]["reward"], 1.0)

