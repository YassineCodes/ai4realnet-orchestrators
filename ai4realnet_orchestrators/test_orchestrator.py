import socket
import time
import uuid

import mockito
import pytest
from mockito import mock, when, verify, InOrder, ARGS, KWARGS

from ai4realnet_orchestrators import orchestrator as orchestrator_module
from ai4realnet_orchestrators.orchestrator import Orchestrator, TaskExecutionError, SubmissionsSubmissionIdsStatusesPostRequest, STATUS_POST_TIMEOUT
from ai4realnet_orchestrators.test_runner import TestRunner
from fab_clientlib import ApiException, DefaultApi, ResultsSubmissionsSubmissionIdTestsTestIdsPostRequest, ResultsSubmissionsSubmissionIdTestsTestIdsPostRequestDataInner


def test_orchestrator():
    a = str(uuid.uuid4())
    f = str(uuid.uuid4())
    test_runner_dummy: TestRunner = mock()
    test_runner_yummy: TestRunner = mock()
    fab: DefaultApi = mock()
    orchestrator = Orchestrator(test_runners={"dummy": test_runner_dummy, "yummy": test_runner_yummy, })

    when(test_runner_dummy).run().thenReturn([(a, "primary", 55), (a, "secondary", 88)])
    when(test_runner_yummy).run().thenReturn([(f, "primary", 99), (f, "secondary", 101)])
    orchestrator.run("subi", "fancy", ["dummy", "yummy"], fab=fab)
    verify(test_runner_dummy, times=1).init(submission_data_url='fancy', submission_id='subi')
    verify(test_runner_yummy, times=1).init(submission_data_url='fancy', submission_id='subi')
    verify(fab, times=1).results_submissions_submission_id_tests_test_ids_post(
        submission_id="subi",
        test_ids=["dummy"],
        results_submissions_submission_id_tests_test_ids_post_request=ResultsSubmissionsSubmissionIdTestsTestIdsPostRequest(
            data=[
                ResultsSubmissionsSubmissionIdTestsTestIdsPostRequestDataInner(
                    scenario_id=a,
                    scores={"primary": 55},
                ),
                ResultsSubmissionsSubmissionIdTestsTestIdsPostRequestDataInner(
                    scenario_id=a,
                    scores={"secondary": 88},
                )
            ]
        )
    )
    verify(fab, times=1).results_submissions_submission_id_tests_test_ids_post(
        submission_id="subi",
        test_ids=["yummy"],
        results_submissions_submission_id_tests_test_ids_post_request=ResultsSubmissionsSubmissionIdTestsTestIdsPostRequest(
            data=[
                ResultsSubmissionsSubmissionIdTestsTestIdsPostRequestDataInner(
                    scenario_id=f,
                    scores={"primary": 99},
                ),
                ResultsSubmissionsSubmissionIdTestsTestIdsPostRequestDataInner(
                    scenario_id=f,
                    scores={"secondary": 101},
                )
            ]
        )
    )
    mockito.unstub()


def test_orchestrator_undefined_test():
    orchestrator = Orchestrator(test_runners={"it": TestRunner("it")})
    with pytest.raises(TaskExecutionError) as exc_info:
        orchestrator.run("subi", "fancy", ["else"], fab=mock())
    assert exc_info.value.status == {"orchestrator": "FAILED"}
    assert exc_info.value.message == "Test else not implemented in Orchestrator"


class RecordingTestRunner(TestRunner):
    def __init__(self, test_id: str, scenario_ids):
        super().__init__(test_id=test_id, scenario_ids=scenario_ids)
        self.ran = []

    def run_scenario(self, scenario_id: str, submission_id: str):
        self.ran.append(scenario_id)
        return {"primary": 1}


def test_orchestrator_restricted_scenarios():
    a, b = str(uuid.uuid4()), str(uuid.uuid4())
    restricted = RecordingTestRunner("restricted", [a, b])
    full = RecordingTestRunner("full", [a, b])
    fab: DefaultApi = mock()
    orchestrator = Orchestrator(test_runners={"restricted": restricted, "full": full})
    orchestrator.run("subi", "fancy", ["restricted", "full"], fab=fab, scenario_ids={"restricted": [b]})
    assert restricted.ran == [b]
    assert full.ran == [a, b]
    assert restricted.scenario_ids == [a, b]
    verify(fab, times=1).results_submissions_submission_id_tests_test_ids_post(
        submission_id="subi",
        test_ids=["restricted"],
        results_submissions_submission_id_tests_test_ids_post_request=ResultsSubmissionsSubmissionIdTestsTestIdsPostRequest(
            data=[ResultsSubmissionsSubmissionIdTestsTestIdsPostRequestDataInner(scenario_id=b, scores={"primary": 1})]
        )
    )
    mockito.unstub()


def test_orchestrator_unknown_scenario():
    a = str(uuid.uuid4())
    runner = RecordingTestRunner("it", [a])
    fab: DefaultApi = mock()
    orchestrator = Orchestrator(test_runners={"it": runner})
    with pytest.raises(TaskExecutionError) as exc_info:
        orchestrator.run("subi", "fancy", ["it"], fab=fab, scenario_ids={"it": ["unknown"]})
    assert exc_info.value.status == {"orchestrator": "FAILED"}
    assert exc_info.value.message.startswith("Scenarios ['unknown'] not defined for test it")
    assert runner.ran == []
    verify(fab, times=0).results_submissions_submission_id_tests_test_ids_post(*ARGS, **KWARGS)


def test_orchestrator_bad_restriction_on_later_test_runs_nothing():
    """All tests are checked before any runs, so nothing is run or posted for a bad restriction on a later test."""
    a = str(uuid.uuid4())
    first, second = RecordingTestRunner("first", [a]), RecordingTestRunner("second", [a])
    fab: DefaultApi = mock()
    orchestrator = Orchestrator(test_runners={"first": first, "second": second})
    with pytest.raises(TaskExecutionError) as exc_info:
        orchestrator.run("subi", "fancy", ["first", "second"], fab=fab, scenario_ids={"second": ["typo"]})
    assert exc_info.value.message.startswith("Scenarios ['typo'] not defined for test second")
    assert first.ran == []
    verify(fab, times=0).results_submissions_submission_id_tests_test_ids_post(*ARGS, **KWARGS)


def test_orchestrator_unknown_later_test_runs_nothing():
    a = str(uuid.uuid4())
    first = RecordingTestRunner("first", [a])
    fab: DefaultApi = mock()
    with pytest.raises(TaskExecutionError) as exc_info:
        Orchestrator(test_runners={"first": first}).run("subi", "fancy", ["first", "else"], fab=fab)
    assert exc_info.value.message.startswith("Test else not implemented in")
    assert first.ran == []
    verify(fab, times=0).results_submissions_submission_id_tests_test_ids_post(*ARGS, **KWARGS)


@pytest.mark.parametrize("scenario_ids, message", [
    ({"it": []}, "Scenarios for test it must be a non-empty list without duplicates"),
    ({"it": ["A", "A"]}, "Scenarios for test it must be a non-empty list without duplicates"),
    ({"it": "A"}, "Scenarios for test it must be a list of scenario IDs"),
    (["A"], "Scenario restriction must map test IDs to lists of scenario IDs"),
])
def test_orchestrator_invalid_restriction(scenario_ids, message):
    runner = RecordingTestRunner("it", ["A", "B"])
    fab: DefaultApi = mock()
    with pytest.raises(TaskExecutionError) as exc_info:
        Orchestrator(test_runners={"it": runner}).run("subi", "fancy", ["it"], fab=fab, scenario_ids=scenario_ids)
    assert exc_info.value.status == {"orchestrator": "FAILED"}
    assert exc_info.value.message.startswith(message)
    assert runner.ran == []
    verify(fab, times=0).results_submissions_submission_id_tests_test_ids_post(*ARGS, **KWARGS)


requires_statuses_api = pytest.mark.skipif(SubmissionsSubmissionIdsStatusesPostRequest is None, reason="fab-clientlib without statuses API")


def _status(status, message=None):
    return SubmissionsSubmissionIdsStatusesPostRequest(status=status, message=message)


def _failing_runner(error: BaseException) -> TestRunner:
    test_runner: TestRunner = mock()
    when(test_runner).run().thenRaise(error)
    return test_runner


@requires_statuses_api
def test_orchestrator_posts_started_and_success():
    a = str(uuid.uuid4())
    test_runner: TestRunner = mock()
    fab: DefaultApi = mock()
    when(test_runner).run().thenReturn([(a, "primary", 55)])
    in_order = InOrder(fab)

    ret = Orchestrator(test_runners={"dummy": test_runner}).run("subi", "fancy", ["dummy"], fab=fab)

    assert ret["status"] == "SUCCESS"
    in_order.verify(fab).submissions_submission_ids_statuses_post(["subi"], _status("STARTED"), _request_timeout=STATUS_POST_TIMEOUT)
    in_order.verify(fab).results_submissions_submission_id_tests_test_ids_post(...)
    in_order.verify(fab).submissions_submission_ids_statuses_post(["subi"], _status("SUCCESS"), _request_timeout=STATUS_POST_TIMEOUT)
    mockito.unstub()


@requires_statuses_api
def test_orchestrator_failure_posts_failure():
    fab: DefaultApi = mock()
    orchestrator = Orchestrator(test_runners={"af029": _failing_runner(NotImplementedError("KPI-AF-029"))})

    with pytest.raises(TaskExecutionError) as exc_info:
        orchestrator.run("subi", "fancy", ["af029"], fab=fab)

    assert "NotImplementedError" in exc_info.value.message
    assert "Traceback" in exc_info.value.message
    verify(fab).submissions_submission_ids_statuses_post(["subi"], _status("STARTED"), _request_timeout=STATUS_POST_TIMEOUT)
    verify(fab).submissions_submission_ids_statuses_post(["subi"], _status("FAILURE", "NotImplementedError: KPI-AF-029"), _request_timeout=STATUS_POST_TIMEOUT)
    verify(fab, times=0).submissions_submission_ids_statuses_post(["subi"], _status("SUCCESS"), _request_timeout=STATUS_POST_TIMEOUT)
    verify(fab, times=0).submissions_submission_ids_statuses_post(["subi"], _status("FAILURE", "General failure."), _request_timeout=STATUS_POST_TIMEOUT)
    mockito.unstub()


class UnprintableError(Exception):
    def __str__(self):
        raise ValueError("cannot print")


@requires_statuses_api
def test_orchestrator_failure_with_unprintable_exception():
    """Building the failure message must not replace the evaluation's error (F-5)."""
    fab: DefaultApi = mock()
    orchestrator = Orchestrator(test_runners={"it": _failing_runner(UnprintableError())})

    with pytest.raises(TaskExecutionError) as exc_info:
        orchestrator.run("subi", "fancy", ["it"], fab=fab)

    assert "<UnprintableError: str() failed>" in exc_info.value.message
    verify(fab).submissions_submission_ids_statuses_post(
        ["subi"], _status("FAILURE", "UnprintableError: <UnprintableError: str() failed>"), _request_timeout=STATUS_POST_TIMEOUT)
    mockito.unstub()


@requires_statuses_api
def test_orchestrator_failure_message_is_cut_to_fab_column_length():
    fab: DefaultApi = mock()
    orchestrator = Orchestrator(test_runners={"long": _failing_runner(ValueError("x" * 5000))})

    with pytest.raises(TaskExecutionError):
        orchestrator.run("subi", "fancy", ["long"], fab=fab)

    message = ("ValueError: " + "x" * 5000)[:1024]
    verify(fab).submissions_submission_ids_statuses_post(["subi"], _status("FAILURE", message), _request_timeout=STATUS_POST_TIMEOUT)
    mockito.unstub()


@requires_statuses_api
def test_orchestrator_failure_falls_back_to_general_failure():
    fab: DefaultApi = mock()
    when(fab).submissions_submission_ids_statuses_post(["subi"], _status("FAILURE", "NotImplementedError: KPI-AF-029"), _request_timeout=STATUS_POST_TIMEOUT).thenRaise(
        ValueError("too long"))
    orchestrator = Orchestrator(test_runners={"af029": _failing_runner(NotImplementedError("KPI-AF-029"))})

    with pytest.raises(TaskExecutionError):
        orchestrator.run("subi", "fancy", ["af029"], fab=fab)

    verify(fab).submissions_submission_ids_statuses_post(["subi"], _status("FAILURE", "General failure."), _request_timeout=STATUS_POST_TIMEOUT)
    mockito.unstub()


@requires_statuses_api
@pytest.mark.parametrize("status_post_error", [ApiException(status=404, reason="Not Found"), ConnectionError("FAB down")])
def test_orchestrator_status_post_errors_are_ignored(status_post_error):
    a = str(uuid.uuid4())
    test_runner: TestRunner = mock()
    fab: DefaultApi = mock()
    when(test_runner).run().thenReturn([(a, "primary", 55)])
    when(fab).submissions_submission_ids_statuses_post(...).thenRaise(status_post_error)

    ret = Orchestrator(test_runners={"dummy": test_runner}).run("subi", "fancy", ["dummy"], fab=fab)

    assert ret == {"status": "SUCCESS", "message": "Run submission subi for test ['dummy'] on submission data URL fancy"}
    verify(fab, times=1).results_submissions_submission_id_tests_test_ids_post(...)
    # STARTED, SUCCESS
    verify(fab, times=2).submissions_submission_ids_statuses_post(...)

    # failing evaluation: same TaskExecutionError as without status posts
    with pytest.raises(TaskExecutionError) as exc_info:
        Orchestrator(test_runners={"af029": _failing_runner(NotImplementedError("KPI-AF-029"))}).run("subi", "fancy", ["af029"], fab=fab)
    assert exc_info.value.status == {"orchestrator": "FAILED"}
    assert exc_info.value.message.startswith("Run submission subi for test ['af029'] on submission data URL fancy failed with KPI-AF-029")
    mockito.unstub()


@requires_statuses_api
def test_orchestrator_results_upload_failure_fails():
    a = str(uuid.uuid4())
    test_runner: TestRunner = mock()
    fab: DefaultApi = mock()
    when(test_runner).run().thenReturn([(a, "primary", 55)])
    when(fab).results_submissions_submission_id_tests_test_ids_post(...).thenRaise(ConnectionError("FAB down"))

    with pytest.raises(TaskExecutionError) as exc_info:
        Orchestrator(test_runners={"dummy": test_runner}).run("subi", "fancy", ["dummy"], fab=fab)

    assert "FAB down" in exc_info.value.message
    verify(fab).submissions_submission_ids_statuses_post(["subi"], _status("FAILURE", "ConnectionError: FAB down"), _request_timeout=STATUS_POST_TIMEOUT)
    mockito.unstub()


@requires_statuses_api
def test_orchestrator_fresh_client_per_call():
    a = str(uuid.uuid4())
    test_runner: TestRunner = mock()
    fab: DefaultApi = mock()
    when(test_runner).run().thenReturn([(a, "primary", 55)])
    when(orchestrator_module).backend_application_flow(...).thenReturn({"access_token": "token"})
    when(orchestrator_module).DefaultApi(...).thenReturn(fab)

    Orchestrator(test_runners={"dummy": test_runner}).run("subi", "fancy", ["dummy"])

    # STARTED, results, SUCCESS: one token each; the status posts' token fetches are bounded, the results' as before
    verify(orchestrator_module, times=3).backend_application_flow(...)
    verify(orchestrator_module, times=2).backend_application_flow(
        orchestrator_module.CLIENT_ID, orchestrator_module.CLIENT_SECRET, orchestrator_module.TOKEN_URL, timeout=STATUS_POST_TIMEOUT)
    verify(orchestrator_module, times=1).backend_application_flow(
        orchestrator_module.CLIENT_ID, orchestrator_module.CLIENT_SECRET, orchestrator_module.TOKEN_URL, timeout=None)
    verify(fab, times=2).submissions_submission_ids_statuses_post(...)
    verify(fab, times=1).results_submissions_submission_id_tests_test_ids_post(...)
    mockito.unstub()


def test_orchestrator_without_statuses_api(monkeypatch):
    """fab-clientlib 0.13.1 has no statuses API: the evaluation runs as before, without status posts."""
    monkeypatch.setattr(orchestrator_module, "SubmissionsSubmissionIdsStatusesPostRequest", None)
    a = str(uuid.uuid4())
    test_runner: TestRunner = mock()
    fab: DefaultApi = mock()
    when(test_runner).run().thenReturn([(a, "primary", 55)])
    when(orchestrator_module).backend_application_flow(...).thenReturn({"access_token": "token"})
    when(orchestrator_module).DefaultApi(...).thenReturn(fab)

    ret = Orchestrator(test_runners={"dummy": test_runner}).run("subi", "fancy", ["dummy"])

    assert ret["status"] == "SUCCESS"
    # only for the results
    verify(orchestrator_module, times=1).backend_application_flow(...)
    verify(fab, times=1).results_submissions_submission_id_tests_test_ids_post(...)
    verify(fab, times=0).submissions_submission_ids_statuses_post(...)

    with pytest.raises(TaskExecutionError) as exc_info:
        Orchestrator(test_runners={"af029": _failing_runner(NotImplementedError("KPI-AF-029"))}).run("subi", "fancy", ["af029"], fab=fab)
    assert exc_info.value.message.startswith("Run submission subi for test ['af029'] on submission data URL fancy failed with KPI-AF-029")
    verify(fab, times=0).submissions_submission_ids_statuses_post(...)
    mockito.unstub()


@pytest.fixture
def unresponsive_url():
    """URL of a server that accepts connections but never answers."""
    server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    server.bind(("127.0.0.1", 0))
    server.listen(8)
    yield f"http://127.0.0.1:{server.getsockname()[1]}"
    server.close()


@requires_statuses_api
def test_orchestrator_status_post_to_unresponsive_keycloak_is_cut_off(monkeypatch, unresponsive_url):
    """Status posts must not hang the evaluation when Keycloak accepts the connection but never answers (F-1)."""
    monkeypatch.setattr(orchestrator_module, "STATUS_POST_TIMEOUT", 0.5)
    monkeypatch.setattr(orchestrator_module, "TOKEN_URL", f"{unresponsive_url}/token")
    # oauthlib refuses plain http otherwise
    monkeypatch.setenv("OAUTHLIB_INSECURE_TRANSPORT", "1")

    start = time.time()
    posted = Orchestrator()._post_status(None, str(uuid.uuid4()), orchestrator_module.Status.started)

    assert not posted
    # cut off by the timeout, not failed for another reason
    assert 0.4 < time.time() - start < 10


@requires_statuses_api
def test_orchestrator_status_post_to_unresponsive_fab_is_cut_off(monkeypatch, unresponsive_url):
    """Status posts must not hang the evaluation when FAB accepts the connection but never answers (F-1)."""
    monkeypatch.setattr(orchestrator_module, "STATUS_POST_TIMEOUT", 0.5)
    monkeypatch.setattr(orchestrator_module, "FAB_API_URL", unresponsive_url)
    when(orchestrator_module).backend_application_flow(...).thenReturn({"access_token": "token"})

    start = time.time()
    posted = Orchestrator()._post_status(None, str(uuid.uuid4()), orchestrator_module.Status.started)

    assert not posted
    # cut off by the timeout, not failed for another reason
    assert 0.4 < time.time() - start < 10
    mockito.unstub()
