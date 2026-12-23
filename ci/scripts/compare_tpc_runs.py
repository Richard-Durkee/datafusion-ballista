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

"""Compare the per-query times of two builds from the tpch/tpcds runner's JSON summaries.

    python3 compare_tpc_runs.py --baseline base-1.json base-2.json \
        --candidate head-1.json head-2.json

Each file is one suite run (`--output` of the `tpch` or `tpcds` binary). The
first iteration of a run that has more is left out, because caches are cold
then. A build's time for a query is its fastest iteration across all of its runs. The
spread between a build's own runs shows how noisy the machine was, so a query is
only flagged as slower when the candidate's best time is above the baseline's
worst time as well as above the ratio and absolute thresholds.

If the summaries hold job metrics, the report also lists the queries that did a
different amount of work, such as scanning more bytes. A counter is listed when
every candidate iteration is outside the range of the baseline's by more than a
few percent.

Prints a Markdown report. Exits 1 if a query passed in the baseline but failed
or did not run in the candidate, if a query returned a different number of rows,
or if no query passed in both builds, and 0 otherwise. Slower queries and changed
work are reported, not failed on.
"""

import argparse
import json
import sys


def warm(iterations):
    """The iterations without the first one, whose caches are cold."""
    return iterations[1:] or iterations


def load_times(paths):
    """Map each query to the list of its iteration times over all runs.

    A query that failed in any run, or is missing from some runs but not others
    (a run killed partway), maps to None.
    """
    runs = []
    for path in paths:
        with open(path) as f:
            runs.append({q["query"]: q for q in json.load(f)["queries"]})
    times = {}
    for number in set().union(*runs):
        results = [run.get(number) for run in runs]
        if any(r is None or r.get("error") is not None for r in results):
            times[number] = None
        else:
            times[number] = [
                it["elapsed"] for r in results for it in warm(r["iterations"])
            ]
    return times


# Fields of a query's job metrics that measure work. The others are times.
COUNTERS = (
    "stages",
    "partitions",
    "scan_rows",
    "scan_bytes",
    "shuffle_rows",
    "shuffle_bytes",
    "spill_count",
    "spill_bytes",
)


def load_work(paths):
    """Map each query to the job metrics of its iterations over all runs.

    Leaves out cold iterations and queries that failed. The adaptive planner reacts to the order
    tasks finish in, so the iterations of one build can differ.
    """
    work = {}
    for path in paths:
        with open(path) as f:
            queries = json.load(f)["queries"]
        for q in queries:
            if q.get("error") is None:
                jobs = [it["job"] for it in warm(q["iterations"]) if it.get("job")]
                if jobs:
                    work.setdefault(q["query"], []).extend(jobs)
    return work


def load_row_counts(paths):
    """Map each query to the set of row counts its iterations returned."""
    counts = {}
    for path in paths:
        with open(path) as f:
            for q in json.load(f)["queries"]:
                rows = {it["row_count"] for it in q["iterations"]}
                counts.setdefault(q["query"], set()).update(rows)
    return counts


def changed_row_counts(baseline, candidate):
    """Queries where a candidate iteration returned a number of rows that no
    baseline iteration did, leaving out those the baseline has no result for."""
    return [
        n
        for n in sorted(baseline)
        if baseline[n] and candidate.get(n, set()) - baseline[n]
    ]


def compare_work(baseline, candidate, tolerance):
    """Return (query, counter, baseline values, candidate values) for each
    counter whose two ranges are apart by more than `tolerance`."""
    changes = []
    for number in sorted(set(baseline) & set(candidate)):
        for counter in COUNTERS:
            base = [job.get(counter, 0) for job in baseline[number]]
            head = [job.get(counter, 0) for job in candidate[number]]
            more = min(head) > max(base) * (1 + tolerance)
            less = max(head) < min(base) * (1 - tolerance)
            if more or less:
                changes.append((number, counter, base, head))
    return changes


def fmt_range(values):
    low, high = min(values), max(values)
    return f"{low:,}" if low == high else f"{low:,} to {high:,}"


def work_report(baseline, candidate, tolerance):
    if not baseline or not candidate:
        return ""
    changes = compare_work(baseline, candidate, tolerance)
    compared = len(set(baseline) & set(candidate))
    if not changes:
        return (
            f"\nThe work of {compared} queries was compared, and none changed by "
            f"more than {tolerance:.0%}.\n"
        )
    lines = [
        "",
        f"The work of {compared} queries was compared. Changes of more than "
        + f"{tolerance:.0%} beyond the builds' own spread:",
        "",
        "| Query | Counter | Baseline | Candidate |",
        "| ---: | --- | ---: | ---: |",
    ]
    for number, counter, base, head in changes:
        lines.append(
            f"| q{number} | {counter} | {fmt_range(base)} | {fmt_range(head)} |"
        )
    return "\n".join(lines) + "\n"


def compare(baseline, candidate, ratio, min_seconds):
    """Return the report rows, the flagged slower queries and the new failures.

    A query the baseline ran and the candidate did not counts as a failure,
    because a candidate run that is killed partway leaves the rest out. One the
    candidate ran and the baseline did not is listed but not flagged.
    """
    rows, slower, new_failures = [], [], []
    for number in sorted(set(baseline) | set(candidate)):
        if number not in candidate:
            if baseline[number]:
                new_failures.append(number)
            rows.append((number, baseline[number], None, None, "not run by candidate"))
            continue
        if number not in baseline:
            rows.append((number, None, candidate[number], None, "not run by baseline"))
            continue
        base, head = baseline[number], candidate[number]
        if not head:
            if base:
                new_failures.append(number)
            status = "FAIL" if base else "failed in both"
            rows.append((number, base, None, None, status))
            continue
        if not base:
            rows.append((number, None, head, None, "baseline failed"))
            continue
        b, h = min(base), min(head)
        change = h / b if b > 0 else None
        is_slower = (
            change is not None
            and change >= ratio
            and h - b >= min_seconds
            and h > max(base)
        )
        if is_slower:
            slower.append(number)
        rows.append((number, base, head, change, "slower" if is_slower else ""))
    return rows, slower, new_failures


def fmt(times):
    """A build's best time, with its worst in brackets when the runs differ."""
    if not times:
        return ""
    best, worst = min(times), max(times)
    if f"{best:.2f}" == f"{worst:.2f}":
        return f"{best:.2f}"
    return f"{best:.2f} ({worst:.2f})"


def report(rows, slower, new_failures, args):
    lines = []
    both = [(min(r[1]), min(r[2])) for r in rows if r[1] and r[2]]
    base_total = sum(b for b, _ in both)
    head_total = sum(h for _, h in both)
    lines.append(
        f"Baseline `{args.baseline_label}`, candidate `{args.candidate_label}`. "
        "Times are each build's best iteration, with its worst in brackets."
    )
    lines.append("")
    if base_total > 0:
        lines.append(
            f"Total over queries that passed in both: {base_total:.1f} s to "
            f"{head_total:.1f} s ({head_total / base_total:.2f}x)."
        )
    else:
        lines.append("No query passed in both builds, so there is nothing to compare.")
    if new_failures:
        lines.append(
            "Failed or missing in the candidate only: "
            + ", ".join(f"q{n}" for n in new_failures)
            + "."
        )
    if slower:
        lines.append(
            f"Slower by at least {args.ratio:.2f}x and {args.min_seconds:.2f} s, "
            "beyond the baseline's own spread: "
            + ", ".join(f"q{n}" for n in slower)
            + "."
        )
    elif both:
        lines.append("No query is slower beyond the thresholds.")
    lines.append("")
    lines.append("| Query | Baseline (s) | Candidate (s) | Change | |")
    lines.append("| ---: | ---: | ---: | ---: | --- |")
    for number, b, h, change, status in rows:
        lines.append(
            f"| q{number} | {fmt(b)} | {fmt(h)} | "
            f"{'' if change is None else f'{change:.2f}x'} | {status} |"
        )
    return "\n".join(lines) + "\n"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--baseline", nargs="+", required=True)
    parser.add_argument("--candidate", nargs="+", required=True)
    parser.add_argument("--baseline-label", default="baseline")
    parser.add_argument("--candidate-label", default="candidate")
    parser.add_argument(
        "--ratio",
        type=float,
        default=1.2,
        help="flag queries at least this many times slower (default 1.2)",
    )
    parser.add_argument(
        "--min-seconds",
        type=float,
        default=0.5,
        help="and at least this many seconds slower (default 0.5)",
    )
    parser.add_argument(
        "--work-tolerance",
        type=float,
        default=0.05,
        help="list counters that changed by more than this fraction (default 0.05)",
    )
    args = parser.parse_args(argv)

    baseline, candidate = load_times(args.baseline), load_times(args.candidate)
    rows, slower, new_failures = compare(
        baseline,
        candidate,
        args.ratio,
        args.min_seconds,
    )
    sys.stdout.write(report(rows, slower, new_failures, args))
    # What a failing query returned before it failed says nothing about the answer.
    passed = {
        n: counts
        for n, counts in load_row_counts(args.baseline).items()
        if baseline[n] is not None
    }
    wrong_rows = changed_row_counts(passed, load_row_counts(args.candidate))
    if wrong_rows:
        queries = ", ".join(f"q{n}" for n in wrong_rows)
        sys.stdout.write(f"\nReturned a different number of rows: {queries}.\n")
    sys.stdout.write(
        work_report(
            load_work(args.baseline), load_work(args.candidate), args.work_tolerance
        )
    )
    passed_in_both = any(base and head for _, base, head, _, _ in rows)
    return 1 if new_failures or wrong_rows or not passed_in_both else 0


if __name__ == "__main__":
    sys.exit(main())
