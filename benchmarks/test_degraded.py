# Licensed to the Apache Software Foundation (ASF) under one
# or more contributor license agreements.  See the NOTICE file
# distributed with this work for additional information
# regarding copyright ownership.  The ASF licenses this file
# to you under the Apache License, Version 2.0 (the
# "License"); you may not use this file except in compliance
# with the License.  You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing,
# software distributed under the License is distributed on an
# "AS IS" BASIS, WITHOUT WARRANTIES OR CONDITIONS OF ANY
# KIND, either express or implied.  See the License for the
# specific language governing permissions and limitations
# under the License.

"""Tests for degraded.py. Run with `python3 -m unittest` from this directory."""

import contextlib
import json
import os
import signal
import subprocess
import sys
import tempfile
import unittest
from unittest import mock

import degraded


class FakeProcess:
    def __init__(self):
        self.signals = []
        self.killed = False

    def send_signal(self, s):
        self.signals.append(s)

    def kill(self):
        self.killed = True


class FakeCluster:
    port = 1

    def __init__(self):
        self.executors = [FakeProcess(), FakeProcess()]
        self.log = f"{degraded.JOB_STARTED}warm-up] {degraded.JOB_FINISHED}warm-up]"

    def read_log(self):
        return self.log


def args(*argv):
    return degraded.parse_args(["--bin-dir", "bin", "--data", "data", *argv])


class DisturbanceTest(unittest.TestCase):
    def setUp(self):
        self.cluster = FakeCluster()
        self.last = self.cluster.executors[-1]

    def test_slowed_process_is_always_continued(self):
        with degraded.slowed(self.cluster, 100):
            degraded.time.sleep(0.15)
        self.assertGreaterEqual(len(self.last.signals), 2)
        self.assertEqual(self.last.signals[0], signal.SIGSTOP)
        self.assertEqual(self.last.signals[-1], signal.SIGCONT)
        self.assertEqual(self.cluster.executors[0].signals, [])

    def test_the_kill_waits_for_the_job(self):
        with degraded.killed_after(self.cluster, 0) as problem:
            degraded.time.sleep(0.05)
            self.assertFalse(self.last.killed)
            self.cluster.log += degraded.JOB_STARTED
            degraded.time.sleep(0.1)
            self.assertTrue(self.last.killed)
            self.assertIsNone(problem())
        self.assertFalse(self.cluster.executors[0].killed)

    def test_a_kill_after_the_job_is_a_problem(self):
        with degraded.killed_after(self.cluster, 60) as problem:
            self.cluster.log += degraded.JOB_STARTED
            degraded.time.sleep(0.05)
            self.assertIn("finished before", problem())
        self.assertFalse(self.last.killed)
        with degraded.killed_after(self.cluster, 0) as problem:
            self.cluster.log += degraded.JOB_STARTED + degraded.JOB_FINISHED
            degraded.time.sleep(0.1)
            self.assertIn("finished before", problem())

    def test_a_job_that_never_starts_is_a_problem(self):
        with degraded.killed_after(self.cluster, 0) as problem:
            self.assertIn("never reached", problem())


class MeasureTest(unittest.TestCase):
    def measure(self, results, **options):
        """Measures with a fake cluster. Returns the result and what was called."""
        events = []

        @contextlib.contextmanager
        def cluster(_, directory, memory):
            events.append(("cluster", memory))
            yield "cluster"

        def run_query(_, cluster, query, iterations, cwd):
            events.append(("query", iterations, cwd))
            return results.pop(0)

        with (
            mock.patch.object(degraded, "Cluster", cluster),
            mock.patch.object(degraded, "run_query", run_query),
        ):
            return degraded.measure(args(), 1, **options), events

    def disturb(self, problem, events):
        @contextlib.contextmanager
        def disturbed(cluster):
            events.append("start")
            yield lambda: problem
            events.append("stop")

        return disturbed

    def test_options_reach_the_cluster_and_the_query(self):
        ok = [([9.0], None), ([1.0], None)]
        result, events = self.measure(ok, memory="1MB", cwd="dir", iterations=7)
        self.assertEqual(result, ([1.0], None))
        self.assertEqual(
            events, [("cluster", "1MB"), ("query", 1, "dir"), ("query", 7, "dir")]
        )

    def test_only_the_timed_run_is_disturbed(self):
        order = []
        with mock.patch.object(degraded, "Cluster") as cluster:
            cluster.return_value.__enter__.return_value = "cluster"
            with mock.patch.object(
                degraded,
                "run_query",
                side_effect=lambda *_: order.append("query") or ([1.0], None),
            ):
                degraded.measure(args(), 1, disturb=self.disturb(None, order))
        self.assertEqual(order, ["query", "start", "query", "stop"])

    def test_a_problem_is_an_error_unless_the_query_has_its_own(self):
        for timed, expected in (
            (([1.0], None), "no kill"),
            ((None, "boom"), "boom"),
        ):
            results = [([9.0], None), timed]
            result, _ = self.measure(results, disturb=self.disturb("no kill", []))
            self.assertEqual(result, (None, expected))


class RunQueryTest(unittest.TestCase):
    def run_query(self, record, returncode=0):
        """Runs a query with a fake runner, and returns its result and command."""
        commands = []

        def runner(command, **_):
            commands.append(command)
            out = command[command.index("--output") + 1]
            with open(os.path.join(out, "tpch.json"), "w") as f:
                json.dump({"queries": [record]}, f)
            return subprocess.CompletedProcess(command, returncode, "", "stderr")

        with mock.patch.object(degraded.subprocess, "run", runner):
            result = degraded.run_query(args(), FakeCluster(), 9, 2)
        return result, commands[0]

    def test_results_are_verified(self):
        record = {"query": 9, "iterations": [{"elapsed": 1.0}, {"elapsed": 2.0}]}
        result, command = self.run_query(record)
        self.assertEqual(result, ([1.0, 2.0], None))
        self.assertIn("--verify", command)
        self.assertEqual(command[command.index("--iterations") + 1], "2")

    def test_an_error_is_returned(self):
        record = {"query": 9, "iterations": [{"elapsed": 1.0}], "error": "wrong rows"}
        self.assertEqual(self.run_query(record, 1)[0], (None, "after 0 s: wrong rows"))

    def test_a_runner_that_exits_with_an_error_failed(self):
        record = {"query": 9, "iterations": [{"elapsed": 1.0}]}
        self.assertEqual(self.run_query(record, 1)[0], (None, "stderr"))


class ClusterTest(unittest.TestCase):
    def test_executors_get_the_memory_of_the_cluster(self):
        with (
            tempfile.TemporaryDirectory() as directory,
            mock.patch.object(degraded.subprocess, "Popen") as popen,
            mock.patch.object(degraded, "wait_for_port", create=True),
            mock.patch.object(degraded.Cluster, "wait_for_executors"),
            mock.patch.object(degraded.Cluster, "__exit__"),
        ):
            degraded.Cluster(args(), directory, "1MB").__enter__()
        commands = [call.args[0] for call in popen.call_args_list]
        executors = [c for c in commands if c[0].endswith("ballista-executor")]
        self.assertTrue(executors)
        for command in executors:
            self.assertEqual(command[command.index("--memory-pool-size") + 1], "1MB")

    def test_waits_until_every_executor_is_registered(self):
        with tempfile.TemporaryDirectory() as directory:
            cluster = degraded.Cluster(args(), directory, "1MB")
            cluster.executors = [FakeProcess(), FakeProcess()]
            for i, text in enumerate((degraded.REGISTERED, "starting")):
                with open(cluster.log_path(f"executor-{i}"), "w") as f:
                    f.write(text)
            with self.assertRaisesRegex(degraded.ClusterError, "not every executor"):
                cluster.wait_for_executors(timeout=0.3)
            with open(cluster.log_path("executor-1"), "a") as f:
                f.write(degraded.REGISTERED)
            cluster.wait_for_executors(timeout=0.3)


class ScenariosTest(unittest.TestCase):
    def scenarios(self, measure, *argv):
        with mock.patch.object(degraded, "measure", measure):
            parsed = args("--queries", "1", *argv)
            return list(degraded.run_scenarios(parsed, degraded.SCENARIOS))

    def test_each_scenario_asks_for_its_problem(self):
        calls = []

        def measure(_, query, disturb=None, memory=None, cwd=None, iterations=None):
            sql = None
            if cwd:
                with open(os.path.join(cwd, "queries", f"q{query}.sql")) as f:
                    sql = f.read()
            if disturb:
                disturb("cluster")
            calls.append((bool(disturb), memory, iterations, sql))
            return [8.0, 2.0, 4.0][:iterations], None

        with (
            mock.patch.object(degraded, "slowed") as slowed,
            mock.patch.object(degraded, "killed_after") as killed_after,
        ):
            results = self.scenarios(measure, "--low-memory", "1MB")
        slowed.assert_called_once_with("cluster", 4)
        # Half of the first iteration's time.
        killed_after.assert_called_once_with("cluster", 4.0)
        self.assertEqual(
            [call[:3] for call in calls],
            [
                (False, None, None),
                (True, None, None),
                (True, None, 1),
                (False, "1MB", None),
                (False, None, None),
                (False, None, None),
            ],
        )
        self.assertIn("% 10 < 0", calls[4][3])
        self.assertIn("% 10 < 3", calls[5][3])
        self.assertEqual(
            results,
            [
                ("slow", 1, 4.0, 4.0, None),
                ("lost", 1, 8.0, 8.0, None),
                ("memory", 1, 4.0, 4.0, None),
                ("skew", "join", 4.0, 4.0, None),
            ],
        )

    def test_a_failure_does_not_stop_the_other_scenarios(self):
        good, bad = ([1.0], None), (None, "boom")
        results = self.scenarios(mock.Mock(side_effect=[good, bad, good, good, bad]))
        self.assertEqual(results[0], ("slow", 1, 1.0, None, "boom"))
        self.assertEqual(results[1], ("lost", 1, 1.0, 1.0, None))
        self.assertEqual(results[3], ("skew", "join", None, None, "boom"))

    def test_a_cluster_that_does_not_start_is_a_failed_result(self):
        with tempfile.TemporaryDirectory() as bin_dir:
            for name in ("ballista-scheduler", "ballista-executor"):
                path = os.path.join(bin_dir, name)
                with open(path, "w") as f:
                    f.write("#!/bin/sh\necho bad option\nexit 1\n")
                os.chmod(path, 0o755)
            parsed = args("--bin-dir", bin_dir)
            times, error = degraded.measure(parsed, 1)
        self.assertIsNone(times)
        self.assertIn("did not open port", error)
        self.assertIn("bad option", error)


class MainTest(unittest.TestCase):
    def test_sigterm_stops_the_cluster(self):
        """A fake scheduler that never opens its port is gone after a SIGTERM."""
        with tempfile.TemporaryDirectory() as bin_dir:
            pid_file = os.path.join(bin_dir, "pid")
            path = os.path.join(bin_dir, "ballista-scheduler")
            with open(path, "w") as f:
                f.write(f"#!/bin/sh\necho $$ > {pid_file}\nexec sleep 60\n")
            os.chmod(path, 0o755)
            command = [sys.executable, degraded.__file__, "--bin-dir", bin_dir]
            program = subprocess.Popen(
                [*command, "--data", bin_dir], stdout=subprocess.DEVNULL
            )
            pid = ""
            while not pid:
                degraded.time.sleep(0.05)
                with contextlib.suppress(FileNotFoundError), open(pid_file) as f:
                    pid = f.read().strip()
            program.terminate()
            self.assertEqual(program.wait(timeout=30), 128 + signal.SIGTERM)
            with self.assertRaises(ProcessLookupError):
                os.kill(int(pid), 0)

    def test_options_that_make_no_sense(self):
        for argv in (
            ["--executors", "1"],
            ["--iterations", "0"],
            ["--lost-after", "1"],
            ["--executor-timeout", "20"],
        ):
            with self.assertRaises(SystemExit), mock.patch("sys.stderr"):
                args(*argv)


if __name__ == "__main__":
    unittest.main()
