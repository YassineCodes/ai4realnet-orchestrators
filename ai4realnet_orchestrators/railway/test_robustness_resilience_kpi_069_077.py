"""
Smoke test of the robustness/resilience runner (KPI-DF-069 to KPI-RF-078) with a .pkl
submission: one episode per attacker, every attacker, all KPI values defined.

The policy drives every train forward, so trains depart and the TreeObs carries the
values a real agent sees (e.g. speed_min_fractional as a Fraction). A
policy that never moves a train would not have caught that.
"""

import math
import os
import pickle
import re
import subprocess
import sys
from pathlib import Path
from typing import Optional

import pytest
import requests
from mockito import mock, unstub, verify, when

from ai4realnet_orchestrators.orchestrator import (
    STATUS_POST_TIMEOUT,
    Orchestrator,
    SubmissionsSubmissionIdsStatusesPostRequest,
    TaskExecutionError,
)
from ai4realnet_orchestrators.railway import test_runner_robustness_resilience_kpi_069_077 as runner_module
from ai4realnet_orchestrators.railway.test_runner_robustness_resilience_kpi_069_077 import (
    KPI_MAPPING,
    TRUSTED_URL_REGEX_ENV,
    UNTRUSTED_URL_MESSAGE,
    MultiAttackerRobustnessTestRunner,
    has_dot_segments,
    is_trusted_submission_data_url,
    parse_trusted_url_regex,
)

# KPI-VF-073 and its scenario (see run_local_robustness_resilience_kpi_069_077.py).
TEST_ID = "0ddba8a7-5ef8-45d1-b0d6-0842bc44d2cc"
SCENARIO_ID = "47a11418-fad5-4d55-a637-6b90a8351500"
BENCHMARK_ID = "3810191b-8cfd-4b03-86b2-f7e530aab30d"
SUBMISSION_ID = "smoke-test"


class ForwardPolicy:
    """A submission in the act_many(handles, obs_list) format: always MOVE_FORWARD."""

    def act_many(self, handles, obs_list):
        return {h: 2 for h in handles}


class MarkerPayload:
    """A pickle that creates a file when unpickled: shows whether a submission was unpickled at all."""

    def __init__(self, marker: Path):
        self.marker = marker

    def __reduce__(self):
        return Path.touch, (self.marker,)


@pytest.fixture(autouse=True)
def _unstub():
    yield
    unstub()


@pytest.fixture
def pkl_submission(tmp_path, monkeypatch):
    path = tmp_path / "forward.pkl"
    with open(path, "wb") as f:
        pickle.dump(ForwardPolicy(), f)
    monkeypatch.setattr(runner_module, "TRUSTED_SUBMISSION_DATA_URL_REGEX", re.compile(re.escape(str(path))))
    return str(path)


def _runner() -> MultiAttackerRobustnessTestRunner:
    runner = MultiAttackerRobustnessTestRunner(test_id=TEST_ID, scenario_ids=[SCENARIO_ID], benchmark_id=BENCHMARK_ID)
    # the trusted-URL check guards the in-process path; the evaluator container has its own tests
    runner.EVALUATE_IN_PROCESS = True
    return runner


def test_pkl_submission_is_evaluated(pkl_submission):
    runner = _runner()
    runner.NUM_EPISODES = 1
    runner.EVALUATE_IN_PROCESS = True
    runner._initialize_framework()
    runner.init(submission_data_url=pkl_submission, submission_id=SUBMISSION_ID)

    result = runner.run_scenario(scenario_id=SCENARIO_ID, submission_id=SUBMISSION_ID)

    assert math.isfinite(result["primary"])
    metrics = runner._metrics_cache[f"{SCENARIO_ID}_{SUBMISSION_ID}"]
    for info in KPI_MAPPING.values():
        assert metrics.get(info["metric_key"]) is not None, info["name"]


# ----------------------------------------------------------------------------
# Trusted submission data URLs (ROBUSTNESS_TRUSTED_SUBMISSION_DATA_URL_REGEX)
# ----------------------------------------------------------------------------

TRUSTED_URL = "https://minio.example.org/trusted-agents/forward.pkl"
TRUSTED_PATH = "/opt/trusted-agents/forward.pkl"
# the only two values allowed: one URL and one absolute UNIX path
TRUSTED_REGEX = r"https://minio\.example\.org/trusted-agents/forward\.pkl|/opt/trusted-agents/forward\.pkl"


@pytest.mark.parametrize("value", [None, "", " "])
def test_parse_trusted_url_regex_unset_allows_nothing(value):
    pattern = parse_trusted_url_regex(value)
    assert pattern is None
    assert not is_trusted_submission_data_url(TRUSTED_URL, pattern)
    assert not is_trusted_submission_data_url(TRUSTED_PATH, pattern)


def test_parse_trusted_url_regex_rejects_invalid():
    with pytest.raises(ValueError, match=rf"{TRUSTED_URL_REGEX_ENV} is not a valid regular expression"):
        parse_trusted_url_regex("(")


@pytest.mark.parametrize("url", [TRUSTED_URL, TRUSTED_PATH])
def test_trusted_url_regex_allows_the_url_and_the_path(url):
    assert is_trusted_submission_data_url(url, parse_trusted_url_regex(TRUSTED_REGEX))


@pytest.mark.parametrize("url", [
    # other files at the trusted locations
    "https://minio.example.org/trusted-agents/other.pkl",
    "/opt/trusted-agents/other.pkl",
    # the trusted values with something before or after: the whole value must match
    TRUSTED_URL + "?x=1",
    "https://evil.example.com/?u=" + TRUSTED_URL,
    "http://minio.example.org/trusted-agents/forward.pkl",
    "/tmp" + TRUSTED_PATH,
    TRUSTED_PATH + ".zip",
    # the path relative or as a file URL, the URL's dots as any character
    "opt/trusted-agents/forward.pkl",
    "file://" + TRUSTED_PATH,
    "https://minioXexample.org/trusted-agents/forward.pkl",
])
def test_trusted_url_regex_rejects_everything_else(url):
    assert not is_trusted_submission_data_url(url, parse_trusted_url_regex(TRUSTED_REGEX))


# a wildcard pattern, as a deployment would set it
WILDCARD_REGEX = r"https://minio\.example\.org/trusted-agents/.+\.pkl|/opt/trusted-agents/.+\.pkl"


@pytest.mark.parametrize("url", [
    "https://minio.example.org/trusted-agents/../uploads/evil.pkl",
    "https://minio.example.org/trusted-agents/%2e%2e/uploads/evil.pkl",
    "https://minio.example.org/trusted-agents/%2E%2E/uploads/evil.pkl",
    "https://minio.example.org/trusted-agents/./x/../../uploads/evil.pkl",
    "/opt/trusted-agents/../../tmp/evil.pkl",
    "/opt/trusted-agents/./evil.pkl",
])
def test_trusted_url_regex_rejects_dot_segments(url):
    # requests and the file system resolve these, so the file fetched would lie outside the trusted location
    assert has_dot_segments(url)
    assert not is_trusted_submission_data_url(url, parse_trusted_url_regex(WILDCARD_REGEX))


@pytest.mark.parametrize("url", [
    "https://minio.example.org/trusted-agents/forward.pkl",
    "https://minio.example.org/trusted-agents/v1.2/forward..pkl",
    "/opt/trusted-agents/sub/forward.pkl",
])
def test_trusted_url_regex_allows_dots_inside_names(url):
    assert not has_dot_segments(url)
    assert is_trusted_submission_data_url(url, parse_trusted_url_regex(WILDCARD_REGEX))


def test_init_rejects_a_dot_segment_path_without_unpickling(tmp_path, monkeypatch):
    trusted = tmp_path / "trusted-agents"
    trusted.mkdir()
    marker = tmp_path / "unpickled"
    with open(tmp_path / "evil.pkl", "wb") as f:
        pickle.dump(MarkerPayload(marker), f)
    pattern = parse_trusted_url_regex(re.escape(str(trusted)) + r"/.+\.pkl")
    monkeypatch.setattr(runner_module, "TRUSTED_SUBMISSION_DATA_URL_REGEX", pattern)
    url = f"{trusted}/../evil.pkl"
    assert os.path.exists(url) and pattern.fullmatch(url)
    with pytest.raises(TaskExecutionError) as e:
        _runner().init(submission_data_url=url, submission_id=SUBMISSION_ID)
    assert e.value.message == UNTRUSTED_URL_MESSAGE
    assert not marker.exists()


@pytest.mark.parametrize("url", ["ghcr.io/someone/agent:latest", "docker://someone/agent"])
def test_init_refuses_docker_urls_as_unsupported(trusted_file, url):
    # not the "not allowed" message: Docker submissions are never loaded, trusted or not
    with pytest.raises(NotImplementedError, match="Docker agent loading is not supported"):
        _runner().init(submission_data_url=url, submission_id=SUBMISSION_ID)


@pytest.mark.parametrize("url", [
    "https://minio.example.org/trusted-agents/docker-baseline.pkl",
    "https://minio.example.org/trusted-agents/docker-baseline.zip",
    "/opt/docker-experiments/agent.pkl",
])
def test_is_docker_url_is_false_for_files_named_docker(url):
    assert not MultiAttackerRobustnessTestRunner._is_docker_url(url)


def test_init_loads_a_trusted_file_named_docker_as_a_pickle(tmp_path, monkeypatch):
    # a file is never an image: "docker" in its path doesn't make it one
    path = tmp_path / "docker-experiments" / "agent.pkl"
    path.parent.mkdir()
    with open(path, "wb") as f:
        pickle.dump(ForwardPolicy(), f)
    monkeypatch.setattr(runner_module, "TRUSTED_SUBMISSION_DATA_URL_REGEX", re.compile(re.escape(str(path))))
    runner = _runner()
    runner.init(submission_data_url=str(path), submission_id=SUBMISSION_ID)
    assert runner._defender_agent is not None


def test_init_rejects_an_untrusted_file_named_docker_as_not_allowed(trusted_file):
    # goes through the trust check like any other file, not the Docker branch
    when(requests).get(...).thenRaise(AssertionError("must not download"))
    with pytest.raises(TaskExecutionError) as e:
        _runner().init(submission_data_url="https://evil.example.com/docker-baseline.pkl", submission_id=SUBMISSION_ID)
    assert e.value.message == UNTRUSTED_URL_MESSAGE
    verify(requests, times=0).get(...)


@pytest.fixture
def trusted_file(tmp_path, monkeypatch):
    """A real absolute UNIX path, and a pattern that allows only it and TRUSTED_URL."""
    path = tmp_path / "trusted-agents" / "forward.pkl"
    path.parent.mkdir()
    with open(path, "wb") as f:
        pickle.dump(ForwardPolicy(), f)
    pattern = parse_trusted_url_regex(f"{re.escape(TRUSTED_URL)}|{re.escape(str(path))}")
    monkeypatch.setattr(runner_module, "TRUSTED_SUBMISSION_DATA_URL_REGEX", pattern)
    return str(path)


def test_init_loads_the_trusted_url(trusted_file):
    response = mock({"content": pickle.dumps(ForwardPolicy()), "status_code": 200})
    when(response).raise_for_status().thenReturn(None)
    when(requests).get(TRUSTED_URL, timeout=300).thenReturn(response)
    runner = _runner()
    runner.init(submission_data_url=TRUSTED_URL, submission_id=SUBMISSION_ID)
    assert runner._defender_agent is not None
    verify(requests, times=1).get(TRUSTED_URL, timeout=300)


def test_init_loads_the_trusted_path(trusted_file):
    assert os.path.isabs(trusted_file)
    runner = _runner()
    runner.init(submission_data_url=trusted_file, submission_id=SUBMISSION_ID)
    assert runner._defender_agent is not None


@pytest.mark.parametrize("name", ["untrusted.pkl", "untrusted.zip", "untrusted"])
def test_init_rejects_an_untrusted_path_without_unpickling(trusted_file, tmp_path, name):
    marker = tmp_path / "unpickled"
    path = tmp_path / name
    with open(path, "wb") as f:
        pickle.dump(MarkerPayload(marker), f)
    with pytest.raises(TaskExecutionError) as e:
        _runner().init(submission_data_url=str(path), submission_id=SUBMISSION_ID)
    assert e.value.message == UNTRUSTED_URL_MESSAGE
    assert not marker.exists()


@pytest.mark.parametrize("url", [
    "https://evil.example.com/agent.pkl",
    "https://evil.example.com/agent.zip",
    TRUSTED_URL + "?x=1",
])
def test_init_rejects_an_untrusted_url_without_downloading(trusted_file, url):
    when(requests).get(...).thenRaise(AssertionError("must not download"))
    with pytest.raises(TaskExecutionError) as e:
        _runner().init(submission_data_url=url, submission_id=SUBMISSION_ID)
    assert e.value.message == UNTRUSTED_URL_MESSAGE
    verify(requests, times=0).get(...)


def test_init_rejects_everything_when_unset(monkeypatch, tmp_path):
    monkeypatch.setattr(runner_module, "TRUSTED_SUBMISSION_DATA_URL_REGEX", None)
    when(requests).get(...).thenRaise(AssertionError("must not download"))
    marker = tmp_path / "unpickled"
    path = tmp_path / "local.pkl"
    with open(path, "wb") as f:
        pickle.dump(MarkerPayload(marker), f)
    for url in (TRUSTED_URL, TRUSTED_PATH, str(path)):
        with pytest.raises(TaskExecutionError) as e:
            _runner().init(submission_data_url=url, submission_id=SUBMISSION_ID)
        assert e.value.message == UNTRUSTED_URL_MESSAGE
    verify(requests, times=0).get(...)
    assert not marker.exists()


@pytest.mark.skipif(SubmissionsSubmissionIdsStatusesPostRequest is None, reason="fab-clientlib without the statuses API")
def test_orchestrator_posts_the_untrusted_message_to_fab(trusted_file):
    """The feedback to the submitter: Orchestrator.run posts the runner's message as the FAILURE status."""
    fab = mock()
    orchestrator = Orchestrator(test_runners={TEST_ID: _runner()})
    with pytest.raises(TaskExecutionError):
        orchestrator.run(SUBMISSION_ID, "https://evil.example.com/agent.pkl", [TEST_ID], fab=fab)
    failure = SubmissionsSubmissionIdsStatusesPostRequest(status="FAILURE", message=UNTRUSTED_URL_MESSAGE)
    verify(fab).submissions_submission_ids_statuses_post([SUBMISSION_ID], failure, _request_timeout=STATUS_POST_TIMEOUT)
    verify(fab, times=0).results_submissions_submission_id_tests_test_ids_post(...)


def test_untrusted_message_asks_to_contact_the_administrator():
    assert "not allowed" in UNTRUSTED_URL_MESSAGE
    assert "contact the administrator" in UNTRUSTED_URL_MESSAGE


def _import_with_trusted_regex(value: Optional[str]) -> subprocess.CompletedProcess:
    """Imports the module in a fresh interpreter, as the Celery worker does at startup."""
    env = {k: v for k, v in os.environ.items() if k != TRUSTED_URL_REGEX_ENV}
    if value is not None:
        env[TRUSTED_URL_REGEX_ENV] = value
    code = (
        "from ai4realnet_orchestrators.railway.test_runner_robustness_resilience_kpi_069_077 import "
        "TRUSTED_SUBMISSION_DATA_URL_REGEX as p; print(None if p is None else p.pattern)"
    )
    repo_root = Path(__file__).resolve().parents[2]
    return subprocess.run([sys.executable, "-c", code], env=env, cwd=repo_root, capture_output=True, text=True)


@pytest.mark.parametrize("value, expected", [(None, "None"), ("", "None"), (TRUSTED_REGEX, TRUSTED_REGEX)])
def test_trusted_regex_read_from_env_at_import(value, expected):
    result = _import_with_trusted_regex(value)
    assert result.returncode == 0, result.stderr
    assert result.stdout.strip().splitlines()[-1] == expected


def test_invalid_trusted_regex_fails_at_import():
    result = _import_with_trusted_regex("(")
    assert result.returncode != 0
    assert f"{TRUSTED_URL_REGEX_ENV} is not a valid regular expression" in result.stderr
