"""Tests for submitit batching helpers."""

import unittest
from argparse import Namespace
from unittest.mock import MagicMock, patch

from src.submitit_runner import build_submitit_executor, submit_and_wait_batched


class _FakeJob:
    def __init__(self, job_id: str, *, fail: bool = False):
        self.job_id = job_id
        self._fail = fail

    def result(self):
        if self._fail:
            raise RuntimeError(f"job {self.job_id} failed")
        return {"job_id": self.job_id}


class SubmitAndWaitBatchedTests(unittest.TestCase):
    def test_local_batches_submissions(self):
        queries = [{"query_id": f"q{i}"} for i in range(5)]
        submit_calls: list[str] = []
        active_batches: list[int] = []
        current_batch = 0

        def submit_one(query):
            nonlocal current_batch
            submit_calls.append(str(query["query_id"]))
            active_batches.append(current_batch)
            return str(query["query_id"]), _FakeJob(str(query["query_id"]))

        original_wait = submit_and_wait_batched.__globals__["wait_for_submitit_jobs"]

        def track_batches(jobs):
            nonlocal current_batch
            current_batch += 1
            return original_wait(jobs)

        with patch(
            "src.submitit_runner.wait_for_submitit_jobs",
            side_effect=track_batches,
        ):
            completed, failures = submit_and_wait_batched(
                queries,
                local=True,
                max_workers=2,
                submit_one=submit_one,
            )

        self.assertEqual(completed, ["q0", "q1", "q2", "q3", "q4"])
        self.assertEqual(failures, [])
        self.assertEqual(submit_calls, ["q0", "q1", "q2", "q3", "q4"])
        self.assertEqual(active_batches, [0, 0, 1, 1, 2])

    def test_slurm_submits_all_before_waiting(self):
        queries = [{"query_id": f"q{i}"} for i in range(3)]
        submit_calls: list[str] = []

        def submit_one(query):
            submit_calls.append(str(query["query_id"]))
            return str(query["query_id"]), _FakeJob(str(query["query_id"]))

        completed, failures = submit_and_wait_batched(
            queries,
            local=False,
            max_workers=2,
            submit_one=submit_one,
        )

        self.assertEqual(completed, ["q0", "q1", "q2"])
        self.assertEqual(failures, [])
        self.assertEqual(submit_calls, ["q0", "q1", "q2"])

    def test_collects_failures_across_batches(self):
        queries = [{"query_id": f"q{i}"} for i in range(3)]

        def submit_one(query):
            query_id = str(query["query_id"])
            fail = query_id == "q1"
            return query_id, _FakeJob(query_id, fail=fail)

        completed, failures = submit_and_wait_batched(
            queries,
            local=True,
            max_workers=1,
            submit_one=submit_one,
        )

        self.assertEqual(completed, ["q0", "q2"])
        self.assertEqual(len(failures), 1)
        self.assertEqual(failures[0][0], "q1")


class BuildSubmititExecutorTests(unittest.TestCase):
    def test_local_executor_ignores_max_workers(self):
        args = Namespace(
            local=True,
            max_workers=4,
            slurm_partition=None,
            timeout_min=None,
            cpus_per_task=None,
            gpus_per_node=None,
            mem_gb=None,
        )
        fake_executor = MagicMock()
        fake_local = MagicMock(return_value=fake_executor)
        fake_module = MagicMock()
        fake_module.LocalExecutor = fake_local

        with patch.dict("sys.modules", {"submitit": fake_module}):
            executor = build_submitit_executor("/tmp/submitit", args)

        self.assertEqual(executor, fake_executor)
        fake_local.assert_called_once_with(folder="/tmp/submitit")
        fake_executor.update_parameters.assert_called_once_with(timeout_min=35)


if __name__ == "__main__":
    unittest.main()
