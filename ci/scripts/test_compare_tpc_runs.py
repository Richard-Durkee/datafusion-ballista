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

"""Tests for compare_tpc_runs.py. Run with `python3 -m unittest` from this directory."""

import contextlib
import io
import json
import os
import tempfile
import unittest

import compare_tpc_runs as c


def query(number, times, error=None, **counters):
    iterations = [{"elapsed": t, "row_count": 1} for t in times]
    if counters:
        iterations[-1]["job"] = counters
    result = {"query": number, "iterations": iterations}
    if error:
        result["error"] = error
    return result


class CompareTest(unittest.TestCase):
    def run_main(self, baseline, candidate):
        """Runs the script on lists of runs, and returns its exit code and report."""
        with tempfile.TemporaryDirectory() as tmp:
            args = []
            for name, runs in (("baseline", baseline), ("candidate", candidate)):
                args.append(f"--{name}")
                for i, queries in enumerate(runs):
                    path = os.path.join(tmp, f"{name}-{i}.json")
                    with open(path, "w") as f:
                        json.dump({"queries": queries}, f)
                    args.append(path)
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                code = c.main(args)
        return code, out.getvalue()

    def test_slower_query_is_reported_without_failing(self):
        code, out = self.run_main(
            [[query(1, [2.0])], [query(1, [2.1])]],
            [[query(1, [4.0])], [query(1, [4.2])]],
        )
        self.assertEqual(code, 0)
        self.assertIn("| q1 | 2.00 (2.10) | 4.00 (4.20) | 2.00x | slower |", out)

    def test_slowdown_within_the_baselines_spread_is_not_flagged(self):
        _, out = self.run_main(
            [[query(1, [2.0])], [query(1, [5.0])]],
            [[query(1, [4.0])], [query(1, [4.2])]],
        )
        self.assertIn("No query is slower", out)

    def test_new_failure_fails(self):
        code, out = self.run_main([[query(1, [1.0])]], [[query(1, [], error="boom")]])
        self.assertEqual(code, 1)
        self.assertIn("Failed or missing in the candidate only: q1", out)

    def test_changed_work_is_listed(self):
        _, out = self.run_main(
            [
                [query(1, [1.0], scan_bytes=1000, stages=3)],
                [query(1, [1.0], scan_bytes=1100, stages=3)],
            ],
            [
                [query(1, [1.0], scan_bytes=2000, stages=3)],
                [query(1, [1.0], scan_bytes=2200, stages=3)],
            ],
        )
        self.assertIn("| q1 | scan_bytes | 1,000 to 1,100 | 2,000 to 2,200 |", out)
        self.assertNotIn("| q1 | stages", out)

    def test_overlapping_work_is_not_listed(self):
        _, out = self.run_main(
            [[query(1, [1.0], spill_count=0)], [query(1, [1.0], spill_count=9)]],
            [[query(1, [1.0], spill_count=5)], [query(1, [1.0], spill_count=6)]],
        )
        self.assertIn("none changed", out)

    def test_first_spill_is_listed(self):
        _, out = self.run_main(
            [[query(1, [1.0], spill_count=0)]], [[query(1, [1.0], spill_count=1)]]
        )
        self.assertIn("| q1 | spill_count | 0 | 1 |", out)

    def test_work_of_later_iterations_widens_the_range(self):
        run = query(1, [1.0, 1.0, 1.0])
        for iteration, stages in zip(run["iterations"], (90, 7, 9)):
            iteration["job"] = {"stages": stages}
        _, out = self.run_main([[run]], [[query(1, [1.0], stages=12)]])
        self.assertIn("| q1 | stages | 7 to 9 | 12 |", out)
        _, out = self.run_main([[run]], [[query(1, [1.0], stages=8)]])
        self.assertIn("none changed", out)

    def test_a_cold_first_iteration_does_not_hide_a_slowdown(self):
        code, out = self.run_main(
            [[query(1, [3.0, 2.0])], [query(1, [2.9, 2.0])]],
            [[query(1, [4.0, 2.8])], [query(1, [3.9, 2.8])]],
        )
        self.assertEqual(code, 0)
        self.assertIn("| q1 | 2.00 | 2.80 | 1.40x | slower |", out)

    def test_a_different_number_of_rows_fails(self):
        fewer = query(1, [1.0])
        fewer["iterations"][0]["row_count"] = 0
        code, out = self.run_main([[query(1, [1.0])]], [[fewer]])
        self.assertEqual(code, 1)
        self.assertIn("different number of rows: q1", out)

    def test_a_query_that_the_candidate_fixes_passes(self):
        other = query(2, [1.0])
        code, out = self.run_main(
            [[query(1, [], error="oom"), other]], [[query(1, [1.0]), other]]
        )
        self.assertEqual(code, 0)
        self.assertIn("baseline failed", out)
        self.assertNotIn("number of rows", out)

    def test_rows_returned_before_a_failure_do_not_count(self):
        partly = query(1, [1.0, 1.0], error="oom")
        for i in partly["iterations"]:
            i["row_count"] = 0
        good, other = query(1, [1.0]), query(2, [1.0])
        code, out = self.run_main([[partly, other]], [[good, other]])
        self.assertEqual(code, 0)
        self.assertNotIn("number of rows", out)

    def test_a_query_missing_from_the_candidate_fails(self):
        code, out = self.run_main(
            [[query(1, [1.0]), query(2, [1.0])]], [[query(1, [1.0])]]
        )
        self.assertEqual(code, 1)
        self.assertIn("missing in the candidate only: q2", out)

    def test_a_failure_in_one_of_two_runs_counts(self):
        good = [query(1, [1.0])]
        code, _ = self.run_main([good, good], [good, [query(1, [], error="boom")]])
        self.assertEqual(code, 1)

    def test_small_slowdowns_are_not_flagged(self):
        # Above one threshold but not the other.
        for base, head in ((0.1, 0.3), (10.0, 11.0)):
            _, out = self.run_main([[query(1, [base])]], [[query(1, [head])]])
            self.assertIn("No query is slower", out)

    def test_less_work_is_listed(self):
        _, out = self.run_main(
            [[query(1, [1.0], scan_rows=100)]], [[query(1, [1.0], scan_rows=50)]]
        )
        self.assertIn("| q1 | scan_rows | 100 | 50 |", out)

    def test_nothing_to_compare_fails(self):
        failed = [[query(1, [], error="boom")]]
        code, out = self.run_main(failed, failed)
        self.assertEqual(code, 1)
        self.assertIn("No query passed in both builds", out)
        self.assertNotIn("No query is slower", out)
        self.assertIn("failed in both", out)

    def test_summaries_without_job_metrics_have_no_work_section(self):
        _, out = self.run_main([[query(1, [1.0])]], [[query(1, [1.0], stages=3)]])
        self.assertNotIn("work", out.lower())


if __name__ == "__main__":
    unittest.main()
