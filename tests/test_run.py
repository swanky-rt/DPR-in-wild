"""Tests for CLI entrypoint validation."""

import io
import sys
import unittest
from unittest.mock import patch


class TestRunValidation(unittest.TestCase):
    def test_opencode_clustering_requires_retrieval(self) -> None:
        from src.run import main

        argv = [
            "run",
            "--method",
            "opencode",
            "--no-opencode_skip_clustering",
            "--output_dir",
            "results",
        ]
        with patch.object(sys, "argv", argv), patch.object(sys, "stderr", io.StringIO()):
            with self.assertRaises(SystemExit) as ctx:
                main()
        self.assertEqual(ctx.exception.code, 2)

    def test_retry_missing_requires_merge_only(self) -> None:
        from src.run import main

        argv = [
            "run",
            "--retry_missing",
            "--output_dir",
            "results",
        ]
        with patch.object(sys, "argv", argv), patch.object(sys, "stderr", io.StringIO()):
            with self.assertRaises(SystemExit) as ctx:
                main()
        self.assertEqual(ctx.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
