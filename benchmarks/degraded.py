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

"""Measure how much slower queries get when something goes wrong in the cluster.

    cargo build --release --bin ballista-scheduler --bin ballista-executor --bin tpch
    python3 degraded.py --bin-dir ../target/release --data /path/to/tpch-parquet

Runs each query on a local cluster of several executors, first with nothing
wrong and then in these scenarios:

  slow    one executor is paused for most of the time, like a node that shares
          its CPUs with something else
  lost    one executor is killed after a fraction of the query's normal time
  memory  every executor has a small memory pool
  skew    a join where 30% of the rows have the same key, against the same join
          with the keys as they are

Every scenario gets a new cluster, because a lost executor stays lost. The last
result of each run is checked against DataFusion in one process, so a query that
comes back quickly with the wrong rows counts as failed. The lost scenario runs
the query once, so its result is always checked, and compares that with the
first iteration of the normal run.

Prints a table and, with --output, writes JSON. Exits 1 if a query failed in any
scenario. Only the standard library is used.
"""

import argparse
import contextlib
import glob
import json
import os
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time

HERE = os.path.dirname(os.path.abspath(__file__))
SCENARIOS = ("slow", "lost", "memory", "skew")

# What an executor logs once it is registered, and the scheduler when a job
# starts and succeeds.
REGISTERED = "Executor registration succeed"
JOB_STARTED = "Job queued: ["
JOB_FINISHED = "Job finished successfully: ["

# {hot} of 10 lineitems get the order key 1. At 0 the query does the same work per
# row but changes no key.
SKEW_SQL = """select count(*) as n, sum(l.price) as price, max(o.o_totalprice) as top
from (
    select case when l_partkey % 10 < {hot} then 1 else l_orderkey end as k,
           l_extendedprice as price
    from lineitem
) l
join orders o on l.k = o.o_orderkey
"""
SKEW_QUERY = 1


class ClusterError(Exception):
    """The local cluster did not do what a scenario needs."""


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_for_port(port, process, timeout=60):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if process.poll() is not None:
            break
        with socket.socket() as s:
            if s.connect_ex(("127.0.0.1", port)) == 0:
                return
        time.sleep(0.1)
    raise ClusterError(f"{process.args[0]} did not open port {port}")


class Cluster:
    """A scheduler and several executors on this machine."""

    def __init__(self, args, directory, memory):
        self.args = args
        self.directory = directory
        self.memory = memory
        self.processes = []
        self.executors = []

    def spawn(self, name, *options):
        binary = os.path.join(self.args.bin_dir, f"ballista-{name.partition('-')[0]}")
        with open(self.log_path(name), "w") as log:
            process = subprocess.Popen(
                [binary, "--bind-host", "127.0.0.1", *map(str, options)],
                stdout=log,
                stderr=subprocess.STDOUT,
                # The kill is timed from messages logged at this level.
                env={**os.environ, "RUST_LOG": "info"},
            )
        self.processes.append(process)
        return process

    def log_path(self, name):
        return os.path.join(self.directory, f"{name}.log")

    def read_log(self, name="scheduler"):
        with open(self.log_path(name), errors="replace") as f:
            return f.read()

    def __enter__(self):
        try:
            self.port = free_port()
            scheduler = self.spawn(
                "scheduler",
                "--bind-port",
                self.port,
                "--executor-timeout-seconds",
                self.args.executor_timeout,
            )
            wait_for_port(self.port, scheduler)
            for i in range(self.args.executors):
                work_dir = os.path.join(self.directory, f"work-{i}")
                os.makedirs(work_dir)
                flight, grpc, health = free_port(), free_port(), free_port()
                executor = self.spawn(
                    f"executor-{i}",
                    *("--scheduler-host", "127.0.0.1", "--scheduler-port", self.port),
                    *("--scheduler-connect-timeout-seconds", 10),
                    *("--bind-port", flight, "--bind-grpc-port", grpc),
                    *("--bind-health-port", health, "--work-dir", work_dir),
                    *("--vcores", self.args.vcores),
                    *("--memory-pool-size", self.memory),
                    "--executor-heartbeat-interval-seconds",
                    self.args.heartbeat_interval,
                )
                wait_for_port(flight, executor)
                self.executors.append(executor)
            self.wait_for_executors()
        except ClusterError as e:
            self.__exit__()
            raise ClusterError(f"{e}\n{self.log_tails()}") from None
        except BaseException:
            self.__exit__()
            raise
        return self

    def wait_for_executors(self, timeout=60):
        """An executor opens its port before it registers."""
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            names = [f"executor-{i}" for i in range(len(self.executors))]
            if all(REGISTERED in self.read_log(name) for name in names):
                return
            time.sleep(0.1)
        raise ClusterError("not every executor registered with the scheduler")

    def log_tails(self):
        tails = []
        for path in sorted(glob.glob(os.path.join(self.directory, "*.log"))):
            with open(path, errors="replace") as f:
                tails.append(f"{os.path.basename(path)}: {''.join(f.readlines()[-3:])}")
        return "".join(tails)

    def __exit__(self, *_):
        for process in self.processes:
            if process.poll() is None:
                process.kill()
        for process in self.processes:
            process.wait()


@contextlib.contextmanager
def slowed(cluster, factor):
    """Lets the last executor run for only 1/`factor` of the time."""
    process = cluster.executors[-1]
    stop = threading.Event()
    period = 0.1

    def alternate():
        while not stop.wait(period / factor):
            process.send_signal(signal.SIGSTOP)
            time.sleep(period * (1 - 1 / factor))
            process.send_signal(signal.SIGCONT)

    # A daemon, so that it can't keep the program from ending.
    thread = threading.Thread(target=alternate, daemon=True)
    try:
        thread.start()
        yield
    finally:
        stop.set()
        thread.join()


@contextlib.contextmanager
def killed_after(cluster, seconds):
    """Kills the last executor `seconds` after the next job reaches the scheduler.

    Yields a function that returns what went wrong if that was not while the job
    was running, to call once the query is done.
    """
    seen = len(cluster.read_log())
    stop = threading.Event()
    outcome = ["the query never reached the scheduler"]

    def kill():
        while JOB_STARTED not in cluster.read_log()[seen:]:
            if stop.wait(0.002):
                return
        outcome[0] = "the query finished before the executor was killed"
        if stop.wait(seconds):
            return
        finished = JOB_FINISHED in cluster.read_log()[seen:]
        cluster.executors[-1].kill()
        if not finished:
            outcome[0] = None

    thread = threading.Thread(target=kill, daemon=True)

    def problem():
        stop.set()
        thread.join()
        return outcome[0]

    try:
        thread.start()
        yield problem
    finally:
        stop.set()
        thread.join()


def run_query(args, cluster, query, iterations, cwd=HERE):
    """Runs a query with the tpch runner. Returns its iteration times, or an error."""
    with tempfile.TemporaryDirectory() as out:
        command = [os.path.join(args.bin_dir, "tpch"), "benchmark", "ballista"]
        command += ["--host", "127.0.0.1", "--port", str(cluster.port)]
        command += ["--path", args.data, "--format", "parquet", "--query", str(query)]
        command += ["--partitions", str(args.executors * args.vcores)]
        command += ["--iterations", str(iterations), "--output", out]
        command.append("--verify")
        for config in args.config:
            command += ["-c", config]
        timeout = args.query_timeout * iterations
        start = time.monotonic()
        try:
            result = subprocess.run(
                command,
                cwd=cwd,
                capture_output=True,
                text=True,
                timeout=timeout,
            )
        except subprocess.TimeoutExpired:
            return None, f"not done after {timeout} s"
        summaries = glob.glob(os.path.join(out, "*.json"))
        if summaries:
            with open(summaries[0]) as f:
                (record,) = json.load(f)["queries"]
            if record.get("error"):
                seconds = time.monotonic() - start
                return None, f"after {seconds:.0f} s: {record['error']}"
            if result.returncode == 0:
                return [it["elapsed"] for it in record["iterations"]], None
        return None, (result.stderr.strip() or "the runner failed")[-500:]


def measure(args, query, disturb=None, memory=None, cwd=HERE, iterations=None):
    """Times a query on a new cluster, with `disturb(cluster)` around the timed runs."""
    try:
        with (
            tempfile.TemporaryDirectory() as directory,
            Cluster(args, directory, memory or args.memory) as cluster,
        ):
            # Not timed: the first query on a cluster is slower.
            _, error = run_query(args, cluster, query, 1, cwd)
            if error:
                return None, error
            with disturb(cluster) if disturb else contextlib.nullcontext() as problem:
                times, error = run_query(
                    args, cluster, query, iterations or args.iterations, cwd
                )
                if problem and not error:
                    error = problem()
                return (None, error) if error else (times, None)
    except ClusterError as e:
        return None, str(e)


def run_scenarios(args, scenarios):
    """Yields (scenario, query, normal time, degraded time, error)."""
    median = statistics.median
    for query in args.queries if set(scenarios) - {"skew"} else []:
        normal, error = measure(args, query)
        if error:
            yield "normal", query, None, None, error
            continue
        if "slow" in scenarios:
            times, error = measure(
                args, query, disturb=lambda c: slowed(c, args.slow_factor)
            )
            yield "slow", query, median(normal), times and median(times), error
        if "lost" in scenarios:
            # Later iterations would run without the executor from the start. The
            # first one of a session is slower even when nothing is wrong.
            after = normal[0] * args.lost_after
            times, error = measure(
                args, query, disturb=lambda c: killed_after(c, after), iterations=1
            )
            yield "lost", query, normal[0], times and times[0], error
        if "memory" in scenarios:
            times, error = measure(args, query, memory=args.low_memory)
            yield "memory", query, median(normal), times and median(times), error
    if "skew" in scenarios:
        medians = []
        for hot in (0, 3):
            with tempfile.TemporaryDirectory() as cwd:
                # The runner reads queries/qN.sql from its working directory.
                os.mkdir(os.path.join(cwd, "queries"))
                path = os.path.join(cwd, "queries", f"q{SKEW_QUERY}.sql")
                with open(path, "w") as f:
                    f.write(SKEW_SQL.format(hot=hot))
                times, error = measure(args, SKEW_QUERY, cwd=cwd)
            medians.append(times and median(times))
            if error:
                break
        medians += [None] * (2 - len(medians))
        yield "skew", "join", medians[0], medians[1], error


def parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--bin-dir", required=True, help="Directory of the binaries")
    parser.add_argument("--data", required=True, help="Directory of TPC-H in Parquet")
    parser.add_argument(
        "--scenario", action="append", choices=SCENARIOS, help="Default: all of them"
    )
    parser.add_argument(
        "--queries",
        type=lambda s: [int(q) for q in s.split(",")],
        default=[5, 9, 18, 21],
        help="Comma-separated query numbers (default: 5,9,18,21)",
    )
    parser.add_argument("--iterations", type=int, default=3)
    parser.add_argument("--executors", type=int, default=3)
    parser.add_argument("--vcores", type=int, default=2, help="Per executor")
    parser.add_argument("--memory", default="2GB", help="Memory pool of an executor")
    parser.add_argument(
        "--low-memory", default="128MB", help="The pool in the memory scenario"
    )
    parser.add_argument(
        "--slow-factor", type=float, default=4, help="How much slower one executor is"
    )
    parser.add_argument(
        "--lost-after",
        type=float,
        default=0.5,
        help="When to kill an executor, as a fraction of the normal time",
    )
    parser.add_argument(
        "--executor-timeout",
        type=int,
        default=180,
        help="Seconds without a heartbeat until the scheduler gives up on an "
        "executor (default: 180, like the scheduler's)",
    )
    parser.add_argument(
        "--heartbeat-interval",
        type=int,
        default=60,
        help="Seconds between an executor's heartbeats (default: 60, like the "
        "executor's)",
    )
    parser.add_argument("--query-timeout", type=int, default=600, help="In seconds")
    parser.add_argument(
        "-c", "--config", action="append", default=[], help="Session config, key=value"
    )
    parser.add_argument("--output", help="Write the results to this file as JSON")
    args = parser.parse_args(argv)
    args.bin_dir, args.data = os.path.abspath(args.bin_dir), os.path.abspath(args.data)
    if args.executors < 2:
        parser.error("--executors must be at least 2, since one of them is disturbed")
    if args.slow_factor <= 1:
        parser.error("--slow-factor must be above 1")
    if args.iterations < 1:
        parser.error("--iterations must be at least 1")
    if not 0 <= args.lost_after < 1:
        parser.error("--lost-after must be at least 0 and below 1")
    if args.executor_timeout <= args.heartbeat_interval:
        parser.error("--executor-timeout must be above --heartbeat-interval")
    return args


def write_results(args, results):
    settings = {k: v for k, v in vars(args).items() if k not in ("bin_dir", "data")}
    with open(args.output, "w") as f:
        json.dump({"settings": settings, "results": results}, f, indent=2)


def main():
    args = parse_args()
    # So that the cluster is also stopped when this program is.
    for number in (signal.SIGTERM, signal.SIGHUP):
        signal.signal(number, lambda n, _: sys.exit(128 + n))
    results = []
    print(f"{'scenario':>8} {'query':>6} {'normal(s)':>10} {'degraded(s)':>12} change")
    for scenario, query, normal, degraded, error in run_scenarios(
        args, args.scenario or SCENARIOS
    ):
        seconds = ["" if t is None else f"{t:.2f}" for t in (normal, degraded)]
        change = f"FAILED: {error[:400]}" if error else f"{degraded / normal:.1f}x"
        print(
            f"{scenario:>8} {query:>6} {seconds[0]:>10} {seconds[1]:>12} {change}",
            flush=True,
        )
        results.append(
            {
                "scenario": scenario,
                "query": query,
                "normal": normal,
                "degraded": degraded,
                "error": error,
            }
        )
        if args.output:
            write_results(args, results)
    sys.exit(1 if any(r["error"] for r in results) else 0)


if __name__ == "__main__":
    main()
