from concurrent.futures import Future
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

from integrations import wing_advisor_synthetic_policy as synthetic
from integrations.wing_advisor_continuous import UltraAdvisor


def host_response(model=synthetic.HOSTED_MODEL, headers=None):
    response = Mock(status=200)
    response.read.return_value = json.dumps({
        "model": model, "choices": [{"finish_reason": "stop", "message": {"content": '{"strategy":"diverse"}'}}],
    }).encode()
    response.getheader.side_effect = lambda name, default=None: (headers or {}).get(
        name, "true" if name == "X-Free-Model" else default,
    )
    return response


class UltraAdviceTests(TestCase):
    def test_hosted_packet_uses_an_allowlisted_exercise(self):
        connection = Mock()
        connection.getresponse.return_value = host_response()
        with patch.object(synthetic, "HTTPSConnection", return_value=connection):
            policy, metadata = synthetic.request_verified_strategy(synthetic.HOSTED_MODEL, exercise=1)
            with self.assertRaises(ValueError):
                synthetic.request_verified_strategy(synthetic.HOSTED_MODEL, exercise="unpublished data")
        body = json.loads(connection.request.call_args.args[2])
        self.assertEqual(body["messages"], list(synthetic.EXERCISES[1]))
        self.assertEqual(policy["synthetic_prompt_sha256"], synthetic.EXERCISE_HASHES[1])
        self.assertEqual(metadata["served_model"], synthetic.HOSTED_MODEL)
        self.assertEqual(len(metadata["response_sha256"]), 64)

    def test_rejects_host_fallback_or_unconfirmed_model(self):
        connection = Mock()
        with patch.object(synthetic, "HTTPSConnection", return_value=connection):
            for response in (
                host_response(headers={"X-Fallback-Used": "true"}),
                host_response(model="nvidia/nemotron-3-nano"),
                host_response(headers={"X-Free-Model": "false"}),
            ):
                with self.subTest(response=response):
                    connection.getresponse.return_value = response
                    with self.assertRaises(ValueError):
                        synthetic.request_verified_strategy(synthetic.HOSTED_MODEL)

    def test_async_refresh_and_backoff_keep_fallback_available(self):
        with TemporaryDirectory() as temp:
            executor = Mock()
            failed, recovered = Future(), Future()
            executor.submit.side_effect = [failed, recovered]
            advisor = UltraAdvisor(Path(temp), executor)
            with patch("integrations.wing_advisor_continuous.monotonic", side_effect=[0, 1, 2, 302, 303]):
                advisor.tick()
                self.assertIsNone(advisor.current())
                failed.set_exception(TimeoutError("host unavailable"))
                advisor.tick()
                advisor.tick()
                self.assertEqual(executor.submit.call_count, 1)
                self.assertEqual(advisor.snapshot()["fallback"], "local_qwen_or_native")
                advisor.tick()
                call = executor.submit.call_args
                exercise = call.kwargs["exercise"]
                recovered.set_result((
                    {"schema": "pavana-fixed-wing-advisor-v1", "model_tag": synthetic.HOSTED_MODEL,
                     "strategy": "near-incumbent", "synthetic_prompt_sha256": synthetic.EXERCISE_HASHES[exercise]},
                    {"served_model": synthetic.HOSTED_MODEL, "response_sha256": "a" * 64},
                ))
                advisor.tick()
            self.assertEqual(advisor.snapshot()["active_policy"], "near-incumbent")
            restarted = UltraAdvisor(Path(temp), Mock())
            self.assertEqual(restarted.current()["response_sha256"], "a" * 64)
