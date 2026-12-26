"""Exercise release controls without contacting crates.io or starting Cargo."""

from contextlib import ExitStack, redirect_stderr, redirect_stdout
import io
import json
import subprocess
import unittest
from unittest.mock import patch
from urllib.error import HTTPError

import publish


class ReleaseTests(unittest.TestCase):
    def setUp(self):
        self.packages = [
            {"name": "cauldrun-core", "version": "0.2.0", "publish": None, "dependencies": []},
            {"name": "cauldrun", "version": "0.2.0", "publish": None, "dependencies": []},
        ]
        self.git_status = ""

        stack = ExitStack()
        self.addCleanup(stack.close)

        self.check_output = stack.enter_context(
            patch("publish.subprocess.check_output", side_effect=self._fake_check_output)
        )
        self.run_command = stack.enter_context(patch("publish.subprocess.run"))
        self.index = stack.enter_context(patch("publish.urlopen"))
        stack.enter_context(redirect_stdout(io.StringIO()))
        self.errors = stack.enter_context(redirect_stderr(io.StringIO()))

    def _fake_check_output(self, cmd, **kwargs):
        if cmd[:2] == ["git", "status"]:
            return self.git_status
        return json.dumps({"packages": self.packages})

    def test_default_checks_then_dry_runs_the_workspace(self):
        self.git_status = " M README.md\n"

        rc = publish.main([])

        self.assertEqual(rc, 0)
        commands = [call.args[0] for call in self.run_command.call_args_list]
        self.assertEqual(
            commands[0],
            ["cargo", "fmt", "--check", "-p", "cauldrun-core", "-p", "cauldrun"],
        )
        self.assertEqual(
            commands[-1],
            [
                "cargo",
                "publish",
                "--workspace",
                "--registry",
                "crates-io",
                "--all-features",
                "--dry-run",
                "--allow-dirty",
            ],
        )

    def test_publish_rejects_dirty_worktree(self):
        self.git_status = " M Cargo.toml\n"

        rc = publish.main(["--publish"])

        self.assertEqual(rc, 1)
        self.assertIn("uncommitted changes", self.errors.getvalue())
        self.run_command.assert_not_called()

    def test_resume_skips_exact_live_versions(self):
        self.index.side_effect = [
            io.BytesIO(b'{"vers":"0.2.0","yanked":false}\n'),
            HTTPError("url", 404, "Not Found", {}, None),
        ]

        rc = publish.main(["--publish", "--resume"])

        self.assertEqual(rc, 0)
        command = self.run_command.call_args.args[0]
        self.assertEqual(command[-2:], ["--exclude", "cauldrun-core"])
        self.assertNotIn("--dry-run", command)

    def test_interrupted_upload_suggests_resuming(self):
        with patch("publish.check_workspace"):
            self.run_command.side_effect = subprocess.CalledProcessError(101, "cargo publish")
            rc = publish.main(["--publish"])

        self.assertEqual(rc, 101)
        self.assertIn("--resume --publish", self.errors.getvalue())


if __name__ == "__main__":
    unittest.main()
