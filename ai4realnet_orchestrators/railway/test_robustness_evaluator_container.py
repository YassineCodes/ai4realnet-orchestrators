"""
The robustness/resilience runner (KPI-DF-069 to KPI-RF-078) never loads a submission in
the orchestrator process, but in the evaluator container: the orchestrator side,
the entry point robustness_eval.py and, where Docker is available, the sandbox itself.
"""

import json
import math
import os
import pickle
import subprocess
import sys
from pathlib import Path

import pytest
import requests
from mockito import when, unstub

from ai4realnet_orchestrators.railway import test_runner_robustness_resilience_kpi_069_077 as robustness
from ai4realnet_orchestrators.railway.test_runner_robustness_resilience_kpi_069_077 import (
    KPI_MAPPING,
    MultiAttackerRobustnessTestRunner,
)

TEST_ID = "0ddba8a7-5ef8-45d1-b0d6-0842bc44d2cc"  # KPI-VF-073
SCENARIO_ID = "47a11418-fad5-4d55-a637-6b90a8351500"
BENCHMARK_ID = "3810191b-8cfd-4b03-86b2-f7e530aab30d"
SUBMISSION_ID = "container-test"
REPO_ROOT = Path(__file__).resolve().parents[2]

METRICS = {info["metric_key"]: 0.25 for info in KPI_MAPPING.values()}


class MarkerOnLoad:
    """Unpickling it creates a file: shows whether a submission was loaded."""

    def __init__(self, marker):
        self.marker = marker

    def __reduce__(self):
        return open, (self.marker, "w")


class NoisyForwardPolicy:
    """A valid act_many submission that prints to stdout, as a careless one would."""

    def act_many(self, handles, obs_list):
        print("noise from the submission")
        return {h: 2 for h in handles}


@pytest.fixture(autouse=True)
def _unstub():
    yield
    unstub()


@pytest.fixture
def runner():
    r = MultiAttackerRobustnessTestRunner(test_id=TEST_ID, scenario_ids=[SCENARIO_ID], benchmark_id=BENCHMARK_ID)
    r.EVALUATE_IN_PROCESS = False
    return r


@pytest.fixture
def hostile_pkl(tmp_path):
    marker = tmp_path / "loaded"
    path = tmp_path / "hostile.pkl"
    path.write_bytes(pickle.dumps(MarkerOnLoad(str(marker))))
    return path, marker


def test_init_does_not_load_the_submission(runner, hostile_pkl):
    path, marker = hostile_pkl

    runner.init(submission_data_url=str(path), submission_id=SUBMISSION_ID)

    assert not marker.exists()
    assert runner._defender_agent is None
    assert runner._submission_bytes == path.read_bytes()
    assert runner._submission_format == "pkl"


def test_zip_submission_is_passed_as_zip(runner, tmp_path):
    path = tmp_path / "agent.zip"
    path.write_bytes(b"PK not really a zip")

    runner.init(submission_data_url=str(path), submission_id=SUBMISSION_ID)

    assert runner._submission_format == "zip"


def test_run_scenario_evaluates_in_the_container(runner, hostile_pkl, monkeypatch):
    path, marker = hostile_pkl
    monkeypatch.setattr(robustness, "ROBUSTNESS_EVALUATOR_IMAGE", "evaluator:test")
    calls = []

    def fake_docker_run(args, stdin_data, container_name, timeout):
        calls.append((args, stdin_data, container_name))
        return json.dumps({"metrics": {**METRICS, "perturb_vulnerability": 0.5}}).encode()

    when(runner)._docker_run(...).thenAnswer(fake_docker_run)
    runner.init(submission_data_url=str(path), submission_id=SUBMISSION_ID)

    result = runner.run_scenario(scenario_id=SCENARIO_ID, submission_id=SUBMISSION_ID)

    assert result == {"primary": 0.5}
    assert not marker.exists()
    (args, stdin_data, container_name), = calls
    assert stdin_data == path.read_bytes()
    command = args[args.index("evaluator:test"):]
    assert command == [
        "evaluator:test", "python", "-m", "ai4realnet_orchestrators.railway.robustness_eval",
        "--test-id", TEST_ID, "--scenario-id", SCENARIO_ID, "--format", "pkl",
        "--episodes", str(runner.NUM_EPISODES),
    ]
    assert args[args.index("--name") + 1] == container_name


def test_run_scenario_without_image_fails(runner, hostile_pkl, monkeypatch):
    path, marker = hostile_pkl
    monkeypatch.setattr(robustness, "ROBUSTNESS_EVALUATOR_IMAGE", None)
    runner.init(submission_data_url=str(path), submission_id=SUBMISSION_ID)

    with pytest.raises(RuntimeError, match="ROBUSTNESS_EVALUATOR_IMAGE"):
        runner.run_scenario(scenario_id=SCENARIO_ID, submission_id=SUBMISSION_ID)
    assert not marker.exists()


def test_docker_args_isolate_the_container(monkeypatch):
    monkeypatch.setattr(robustness, "SUDO", False)
    monkeypatch.setattr(robustness, "ROBUSTNESS_EVALUATOR_CPUS", "2")
    args = MultiAttackerRobustnessTestRunner._evaluator_docker_args("c")

    def value(option):
        return args[args.index(option) + 1]

    assert args[:2] == ["docker", "run"]
    assert value("--network") == "none"
    assert "--read-only" in args
    assert value("--cap-drop") == "ALL"
    assert value("--security-opt") == "no-new-privileges"
    assert value("--user") == "65534:65534"
    assert value("--memory") == value("--memory-swap")
    assert {"--cpus", "--pids-limit", "--tmpfs"} <= set(args)
    # No volume, no privileges, no environment beyond the fixed entries.
    assert not {"-v", "--volume", "--mount", "--privileged", "--env-file"} & set(args)
    env = [args[i + 1] for i, a in enumerate(args) if a in ("-e", "--env")]
    assert env == ["HOME=/tmp", "MPLCONFIGDIR=/tmp", "PYTHONUNBUFFERED=1", "PYTHONDONTWRITEBYTECODE=1",
                   "OMP_NUM_THREADS=2"]
    assert value("--cpus") == "2"


@pytest.mark.parametrize("cpus, threads", [("4", 4), ("1.5", 1), ("0.5", 1)])
def test_evaluator_threads_follow_the_cpu_limit(monkeypatch, cpus, threads):
    # torch and BLAS otherwise start one thread per host core, throttled by --cpus (#92).
    monkeypatch.setattr(robustness, "SUDO", False)
    monkeypatch.setattr(robustness, "ROBUSTNESS_EVALUATOR_CPUS", cpus)
    args = MultiAttackerRobustnessTestRunner._evaluator_docker_args("c")
    assert f"OMP_NUM_THREADS={threads}" in args


@pytest.mark.parametrize("stdout, match", [
    (b"not json", "not JSON"),
    (b"\xff\xfe", "not JSON"),
    (b"[1, 2]", "no 'metrics'"),
    (json.dumps({"metrics": {}}).encode(), "no finite value"),
    (json.dumps({"metrics": {**METRICS, "n_steps_survived": float("nan")}}).encode(), "no finite value"),
    (json.dumps({"metrics": {**METRICS, "n_steps_survived": "1"}}).encode(), "no finite value"),
    (json.dumps({"metrics": {**METRICS, "n_steps_survived": True}}).encode(), "no finite value"),
])
def test_invalid_evaluator_output_is_rejected(stdout, match):
    with pytest.raises(ValueError, match=match):
        MultiAttackerRobustnessTestRunner._parse_evaluator_result(stdout)


def test_only_kpi_metrics_are_kept():
    stdout = json.dumps({"metrics": {**METRICS, "n_steps_survived": 7, "extra": 1.0}}).encode()

    metrics = MultiAttackerRobustnessTestRunner._parse_evaluator_result(stdout)

    assert set(metrics) == set(METRICS)
    assert metrics["n_steps_survived"] == 7.0


def test_docker_run_returns_stdout_and_passes_stdin(runner):
    assert runner._docker_run(["sh", "-c", "cat; echo err >&2"], b"payload", "c", timeout=30) == b"payload"


def test_docker_run_fails_on_exit_code(runner):
    with pytest.raises(RuntimeError, match="exit code 3"):
        runner._docker_run(["sh", "-c", "cat >/dev/null; exit 3"], b"x", "c", timeout=30)


def test_docker_run_kills_the_container_on_timeout(runner):
    killed = []
    when(runner)._kill_container(...).thenAnswer(killed.append)

    with pytest.raises(TimeoutError):
        runner._docker_run(["sleep", "30"], b"x", "c", timeout=1)
    assert killed == ["c"]


def test_docker_run_kills_the_container_on_too_much_output(runner):
    killed = []
    when(runner)._kill_container(...).thenAnswer(killed.append)

    with pytest.raises(RuntimeError, match="more than"):
        runner._docker_run(["sh", "-c", f"head -c {robustness.MAX_RESULT_BYTES + 10} /dev/zero; sleep 30"], b"", "c", timeout=30)
    assert killed == ["c"]


def test_docker_run_reads_a_log_line_without_end_in_pieces(runner, monkeypatch, caplog):
    monkeypatch.setattr(robustness, "MAX_LOG_BYTES", 1 << 17)
    script = "head -c 300000 /dev/zero >&2; echo done"  # 300 kB without a newline

    with caplog.at_level("INFO", logger=robustness.logger.name):
        assert runner._docker_run(["sh", "-c", script], b"", "c", timeout=30) == b"done\n"

    logged = [r.getMessage() for r in caplog.records if r.getMessage().startswith("[c]")]
    assert max(len(m) for m in logged) <= len("[c] ") + (1 << 16)
    assert logged[-1] == f"[c] more than {1 << 17} bytes of log, the rest is dropped"


def test_docker_run_drops_the_log_beyond_its_limit(runner, monkeypatch, caplog):
    monkeypatch.setattr(robustness, "MAX_LOG_BYTES", 100)
    script = "for i in $(seq 1 1000); do echo line-$i >&2; done; echo done"

    with caplog.at_level("INFO", logger=robustness.logger.name):
        assert runner._docker_run(["sh", "-c", script], b"", "c", timeout=30) == b"done\n"

    logged = [r.getMessage() for r in caplog.records if r.getMessage().startswith("[c]")]
    assert "[c] line-1" in logged
    assert "[c] line-1000" not in logged
    assert logged[-1] == "[c] more than 100 bytes of log, the rest is dropped"


class _Download:
    """A streamed requests response."""

    def __init__(self, chunks, headers=None):
        self.chunks = chunks
        self.headers = headers or {}
        self.read = 0

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def raise_for_status(self):
        pass

    def iter_content(self, chunk_size):
        for chunk in self.chunks:
            self.read += 1
            yield chunk


URL = "https://example.org/agent.pkl"


def test_fetch_submission_downloads_up_to_the_limit():
    when(requests).get(URL, timeout=300, stream=True).thenReturn(_Download([b"ab", b"cd"]))

    assert MultiAttackerRobustnessTestRunner._fetch_submission(URL, max_bytes=4) == b"abcd"


def test_fetch_submission_stops_a_download_beyond_the_limit():
    download = _Download([b"ab", b"cd", b"ef", b"gh"])
    when(requests).get(URL, timeout=300, stream=True).thenReturn(download)

    with pytest.raises(ValueError, match="larger than 5 bytes"):
        MultiAttackerRobustnessTestRunner._fetch_submission(URL, max_bytes=5)
    assert download.read == 3


def test_fetch_submission_refuses_a_too_large_content_length():
    download = _Download([b"ab"], headers={"Content-Length": "6"})
    when(requests).get(URL, timeout=300, stream=True).thenReturn(download)

    with pytest.raises(ValueError, match="larger than 5 bytes"):
        MultiAttackerRobustnessTestRunner._fetch_submission(URL, max_bytes=5)
    assert download.read == 0


def test_fetch_submission_refuses_a_too_large_local_file(tmp_path):
    path = tmp_path / "agent.pkl"
    path.write_bytes(b"x" * 6)

    assert MultiAttackerRobustnessTestRunner._fetch_submission(str(path), max_bytes=6) == b"x" * 6
    with pytest.raises(ValueError, match="larger than 5 bytes"):
        MultiAttackerRobustnessTestRunner._fetch_submission(str(path), max_bytes=5)


def test_entry_point_writes_only_the_metrics_to_stdout():
    """robustness_eval as the container runs it, one episode, with a submission that prints."""
    submission = pickle.dumps(NoisyForwardPolicy())
    proc = subprocess.run(
        [sys.executable, "-m", "ai4realnet_orchestrators.railway.robustness_eval",
         "--test-id", TEST_ID, "--scenario-id", SCENARIO_ID, "--format", "pkl", "--episodes", "1"],
        input=submission, capture_output=True, cwd=REPO_ROOT, timeout=600,
    )

    assert proc.returncode == 0, proc.stderr.decode()[-3000:]
    assert b"noise from the submission" in proc.stderr
    metrics = MultiAttackerRobustnessTestRunner._parse_evaluator_result(proc.stdout)
    assert all(math.isfinite(v) for v in metrics.values())


# --- The sandbox itself: needs Docker --------------------------------------------------

SANDBOX_IMAGE = os.environ.get("ROBUSTNESS_SANDBOX_TEST_IMAGE", "python:3.13-slim")

# Runs when the "submission" is unpickled; reports what it could reach.
PROBE = r'''
import json, os, socket
def attempt(f):
    try:
        f()
        return True
    except Exception:
        return False
def write(path):
    with open(path, "w") as f:
        f.write("x")
status = dict(line.split(":\t", 1) for line in open("/proc/self/status").read().splitlines() if ":\t" in line)
print(json.dumps({
    "canary": "ROBUSTNESS_CANARY" in os.environ,
    "uid": os.getuid(),
    "connect": attempt(lambda: socket.create_connection(("1.1.1.1", 53), timeout=3).close()),
    "resolve": attempt(lambda: socket.getaddrinfo("github.com", 443)),
    "write_root": attempt(lambda: write("/evil")),
    "write_tmp": attempt(lambda: write("/tmp/ok")),
    "docker_socket": os.path.exists("/var/run/docker.sock"),
    "cap_eff": int(status["CapEff"].strip(), 16),
    "no_new_privs": status["NoNewPrivs"].strip(),
}))
'''


class Probe:
    def __reduce__(self):
        return exec, (PROBE,)


def _docker_available():
    try:
        return subprocess.run(["docker", "info"], capture_output=True, timeout=30).returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False


@pytest.mark.skipif(not _docker_available(), reason="needs Docker")
def test_submission_in_the_container_reaches_nothing(runner, monkeypatch):
    monkeypatch.setattr(robustness, "SUDO", False)
    monkeypatch.setenv("ROBUSTNESS_CANARY", "secret")
    args = runner._evaluator_docker_args("robustness-sandbox-test", workdir="/") + [
        SANDBOX_IMAGE, "python", "-c", "import pickle, sys; pickle.loads(sys.stdin.buffer.read())",
    ]

    stdout = runner._docker_run(args, pickle.dumps(Probe()), "robustness-sandbox-test", timeout=300)

    assert json.loads(stdout) == {
        "canary": False,
        "uid": 65534,
        "connect": False,
        "resolve": False,
        "write_root": False,
        "write_tmp": True,
        "docker_socket": False,
        "cap_eff": 0,
        "no_new_privs": "1",
    }


# --- The real evaluator image: needs Docker ------------------------------------------------

EVALUATOR_DOCKERFILE = REPO_ROOT / "ai4realnet_orchestrators" / "railway" / "evaluator" / "Dockerfile"

# Unpickled, it is a policy that always moves forward; defined in the pickle, so the image needs no test code.
FORWARD_POLICY = "type('Forward', (), {'act_many': lambda self, handles, obs: {h: 2 for h in handles}})()"


class ForwardPolicyPickle:
    def __reduce__(self):
        return eval, (FORWARD_POLICY,)


def _evaluator_image() -> str:
    """ROBUSTNESS_EVALUATOR_TEST_IMAGE, else the image of evaluator/Dockerfile, built from this checkout."""
    image = os.environ.get("ROBUSTNESS_EVALUATOR_TEST_IMAGE")
    if image:
        return image
    image = "ai4realnet-railway-evaluator:test"
    subprocess.run(["docker", "build", "-f", str(EVALUATOR_DOCKERFILE), "-t", image, str(REPO_ROOT)], check=True, timeout=3600)
    return image


@pytest.mark.integration
def test_evaluator_image_evaluates_a_submission(runner, monkeypatch):
    """robustness_eval in the image a deployment uses, with every isolation flag: read-only, user 65534."""
    monkeypatch.setattr(robustness, "SUDO", False)
    monkeypatch.setattr(robustness, "ROBUSTNESS_EVALUATOR_IMAGE", _evaluator_image())
    runner.NUM_EPISODES = 1
    runner._submission_format = "pkl"
    runner._submission_bytes = pickle.dumps(ForwardPolicyPickle())

    metrics = runner._run_in_container(SCENARIO_ID)

    assert set(metrics) == set(METRICS)
    assert all(math.isfinite(v) for v in metrics.values())
