"""Offline checks for the bounded Ollama recovery path."""

from pathlib import Path
import os
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from integrations import campaign_ollama as recovery


@unittest.skipUnless(os.name == "nt", "Ollama recovery is configured for Windows")
class OllamaRecoveryTests(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.directory = Path(scratch.name)
        self.executable = self.directory / "ollama.exe"
        self.receipt = {"release_tag": "v0.40.19", "executable_sha256": "fixed"}
        installed = patch.object(recovery, "installation", return_value=(self.executable, self.receipt))
        installed.start()
        self.addCleanup(installed.stop)

    def test_wildcard_listener_never_touched(self):
        with (patch.object(recovery, "listeners_for_port", return_value=[("0.0.0.0", 356)]),
              patch.object(recovery, "local_json") as http, patch.object(recovery, "spawn") as spawn):
            hold = recovery.ensure_local_ollama(self.directory, self.directory)
        self.assertIn("non-IPv4-loopback", hold)
        http.assert_not_called()
        spawn.assert_not_called()

    def test_foreign_loopback_listener_never_touched(self):
        with (patch.object(recovery, "listeners_for_port", return_value=[(recovery.HOST, 356)]),
              patch.object(recovery, "process_image", return_value=self.directory / "other.exe"),
              patch.object(recovery, "local_json") as http, patch.object(recovery, "spawn") as spawn):
            hold = recovery.ensure_local_ollama(self.directory, self.directory)
        self.assertIn("different process", hold)
        http.assert_not_called()
        spawn.assert_not_called()

    def test_single_launch_waits_for_pending_process(self):
        with (patch.object(recovery, "listeners_for_port", return_value=[]),
              patch.object(recovery, "digest", return_value="fixed"),
              patch.object(recovery, "pending_catalog", return_value=self.directory),
              patch.object(recovery, "spawn", return_value=1234) as spawn,
              patch.object(recovery, "process_image", return_value=self.executable)):
            first = recovery.ensure_local_ollama(self.directory, self.directory)
            second = recovery.ensure_local_ollama(self.directory, self.directory)
        self.assertIn("Started verified local Ollama", first)
        self.assertIn("has not opened its local listener", second)
        spawn.assert_called_once()

    def test_retry_cap_blocks_process_creation(self):
        recovery.save(self.directory / recovery.STATE_NAME,
                      {"attempts": recovery.ATTEMPT_CAP, "last_attempt_at": 0})
        with (patch.object(recovery, "listeners_for_port", return_value=[]),
              patch.object(recovery, "spawn") as spawn):
            hold = recovery.ensure_local_ollama(self.directory, self.directory)
        self.assertIn("three-attempt limit", hold)
        spawn.assert_not_called()

    def test_timed_out_probe_keeps_listener_and_allows_prompt_retry(self):
        with (patch.object(recovery, "listeners_for_port", return_value=[(recovery.HOST, 356)]),
              patch.object(recovery, "process_image", return_value=self.executable),
              patch.object(recovery, "HTTPConnection") as http, patch.object(recovery, "spawn") as spawn):
            http.return_value.getresponse.side_effect = TimeoutError()
            with self.assertRaisesRegex(recovery.OllamaReadinessTimeout, "/api/version"):
                recovery.ensure_local_ollama(self.directory, self.directory)
        http.assert_called_once_with(recovery.HOST, recovery.PORT, timeout=recovery.READINESS_TIMEOUT_S)
        http.return_value.close.assert_called_once()
        spawn.assert_not_called()


if __name__ == "__main__":
    unittest.main()
