import logging
import os
import traceback
from enum import Enum
from typing import Dict, List, Optional

from fab_clientlib import Configuration, ApiClient, DefaultApi, ResultsSubmissionsSubmissionIdTestsTestIdsPostRequestDataInner, \
    ResultsSubmissionsSubmissionIdTestsTestIdsPostRequest

from ai4realnet_orchestrators.fab_oauth_utils import backend_application_flow
from ai4realnet_orchestrators.test_runner import TestRunner

try:
    # fab-clientlib >= 0.18.4; older versions (e.g. 0.13.1) lack the statuses API: run without posting statuses.
    from fab_clientlib import SubmissionsSubmissionIdsStatusesPostRequest
except (ImportError, AttributeError):
    SubmissionsSubmissionIdsStatusesPostRequest = None

logger = logging.getLogger(__name__)

FAB_API_URL = os.environ.get("FAB_API_URL")
CLIENT_ID = os.environ.get("CLIENT_ID", 'fab-client-credentials')
CLIENT_SECRET = os.environ.get("CLIENT_SECRET")
TOKEN_URL = os.environ.get("TOKEN_URL", "https://keycloak.flatland.cloud/realms/flatland/protocol/openid-connect/token")

# FAB's submission_statuses.message is VARCHAR(1024).
STATUS_MESSAGE_MAX_LENGTH = 1024
GENERAL_FAILURE_MESSAGE = "General failure."
# Seconds a status post (and its token fetch) may take: a Keycloak or FAB that never answers must not hang the evaluation.
STATUS_POST_TIMEOUT = 30


class Status(Enum):
    started = "STARTED"
    success = "SUCCESS"
    failure = "FAILURE"


class TaskExecutionError(Exception):
    def __init__(self, message: str, status: Dict):
        super().__init__(message)
        self.message = message
        self.status = status


class Orchestrator:
    def __init__(self, test_runners: Dict[str, TestRunner] = None):
        self.test_runners = test_runners or {}

    def run(
            self, submission_id: str, submission_data_url: str, tests: List[str] = None, fab: DefaultApi = None,
            scenario_ids: Dict[str, List[str]] = None,
    ):
        """
        In general, no need to override.

        Posts the submission statuses to FAB: `STARTED` before the first test, `SUCCESS` after all results are uploaded,
        `FAILURE` with a short message when the evaluation fails (and `FAILURE` with "General failure." if that post
        fails). A failed status post is logged and never fails or changes the evaluation; a failed results upload
        still fails it.

        Limitations:
        - A failure before `run` starts (e.g. railway's `check_fab_healthy()`) posts no status.
        - Interactive-loop tests get `SUCCESS` when the orchestrator's part is done, although a human still completes
          them.
        - With fab-clientlib older than 0.18.4 (e.g. 0.13.1) no status is posted (one warning per post).
        - "General failure." follows any failed `FAILURE` post, not only one FAB rejects: also a timeout, a connection
          error or 401/403. If FAB saved the first post but answered after `STATUS_POST_TIMEOUT`, it holds two
          `FAILURE` rows; the submission page lists both, newest first, so "General failure." sits on top of the
          real reason. With FAB unreachable, the fallback adds a second timeout before the task fails. Kept as in
          the ecml2026 orchestrator.

        Parameters
        ----------
        submission_id : str
          passed for logging/temp file names.
        submission_data_url
          submission data url specifying the submission to be evaluated in the test.
        tests : List[str]
          singleton list containing test_id
        fab : DefaultApi
          re-use FAB API client. Used in testing. If None, a new client with a fresh token is created per FAB call.
        scenario_ids : Dict[str, List[str]]
          optional map from test_id to the scenario IDs to run; a test without a key runs all its scenarios.
          Checked for all tests before any test runs: a non-empty list of distinct scenario IDs the test's runner
          defines.
        """
        self._post_status(fab, submission_id, Status.started)
        try:
            # check all tests before running any, so a bad test or restriction can't leave partial results behind
            self._check_tests(tests, scenario_ids)
            for test_id in tests:
                test_runner = self.test_runners[test_id]
                requested = (scenario_ids or {}).get(test_id)
                test_runner.init(submission_data_url=submission_data_url, submission_id=submission_id)
                # pass scenario_ids only when restricted, so run() overrides without the parameter keep working unrestricted
                results = test_runner.run(scenario_ids=requested) if requested is not None else test_runner.run()
                print(results)

                # could also be sent at once, but this way we get continuous updates
                if len(results) > 0:
                    self._fab(fab).results_submissions_submission_id_tests_test_ids_post(
                        submission_id=submission_id,
                        test_ids=[test_id],
                        results_submissions_submission_id_tests_test_ids_post_request=ResultsSubmissionsSubmissionIdTestsTestIdsPostRequest(
                            data=[
                                ResultsSubmissionsSubmissionIdTestsTestIdsPostRequestDataInner(
                                    scenario_id=scenario_id,
                                    scores={key: value},
                                )
                                for scenario_id, key, value in results
                            ]
                        ),
                    )
            self._post_status(fab, submission_id, Status.success)
            return {"status": "SUCCESS", "message": f"Run submission {submission_id} for test {tests} on submission data URL {submission_data_url}"}
        except BaseException as e:
            if not self._post_status(fab, submission_id, Status.failure, self._status_message(e)) and SubmissionsSubmissionIdsStatusesPostRequest is not None:
                self._post_status(fab, submission_id, Status.failure, GENERAL_FAILURE_MESSAGE)
            if isinstance(e, TaskExecutionError):
                raise e
            raise TaskExecutionError(
                status={"orchestrator": "FAILED"},
                message=f"Run submission {submission_id} for test {tests} on submission data URL {submission_data_url} failed with {self._exception_text(e)}, {traceback.format_exc()}",
            )

    @staticmethod
    def _fab(fab: Optional[DefaultApi], timeout: Optional[float] = None) -> DefaultApi:
        """
        Returns `fab` if given, else a new FAB client with a fresh token, so a long test cannot outlive the token.
        `timeout` (seconds) bounds the token fetch; None waits forever.
        """
        if fab is not None:
            return fab
        token = backend_application_flow(CLIENT_ID, CLIENT_SECRET, TOKEN_URL, timeout=timeout)
        return DefaultApi(ApiClient(configuration=Configuration(host=FAB_API_URL, access_token=token["access_token"])))

    def _post_status(self, fab: Optional[DefaultApi], submission_id: str, status: Status, message: Optional[str] = None) -> bool:
        """
        Posts a submission status to FAB. Never raises: a failure (token, network, FAB answering 4xx/5xx, a
        fab-clientlib without the statuses API) is logged as a warning. The token fetch and the post are each bounded
        by `STATUS_POST_TIMEOUT`, so a Keycloak or FAB that never answers can't hang the evaluation.

        The timeout applies per attempt, not to the whole post: requests applies it to the connect and to each read
        of the token fetch, and fab-clientlib keeps urllib3's default of 3 retries (`Configuration.retries` is None),
        which retry connect errors also for a POST. A FAB that drops packets can thus cost about 4 x
        `STATUS_POST_TIMEOUT` per post, and the failure path makes up to two posts. Accepted: the post still ends,
        and retries help against short network glitches.

        Returns
        -------
        bool
          whether the status was posted.
        """
        if SubmissionsSubmissionIdsStatusesPostRequest is None:
            logger.warning(f"fab-clientlib has no statuses API, {status.value} not posted for submission_id={submission_id}.")
            return False
        try:
            self._fab(fab, timeout=STATUS_POST_TIMEOUT).submissions_submission_ids_statuses_post(
                [submission_id], SubmissionsSubmissionIdsStatusesPostRequest(status=status.value, message=message),
                _request_timeout=STATUS_POST_TIMEOUT)
            return True
        except Exception as e:
            logger.warning(f"Could not post {status.value} for submission_id={submission_id}.", exc_info=e)
            return False

    @staticmethod
    def _status_message(e: BaseException) -> str:
        """
        Short failure message for FAB, without traceback (that stays in the task result and the logs), cut to FAB's
        column length.
        """
        message = e.message if isinstance(e, TaskExecutionError) else f"{type(e).__name__}: {Orchestrator._exception_text(e)}"
        return str(message)[:STATUS_MESSAGE_MAX_LENGTH]

    @staticmethod
    def _exception_text(e: BaseException) -> str:
        """
        `str(e)`, or a placeholder if that raises (e.g. bad third-party exception args), so building a failure message
        can never replace the evaluation's own error.
        """
        try:
            return str(e)
        except Exception:
            return f"<{type(e).__name__}: str() failed>"

    def _check_tests(self, tests: List[str], scenario_ids: Optional[Dict[str, List[str]]]) -> None:
        """
        Raises `TaskExecutionError` for a test without runner, or a malformed, empty or duplicate restriction or
        one naming scenarios the test's runner doesn't define.
        """
        for test_id in tests:
            if not self.test_runners.get(test_id):
                raise TaskExecutionError(
                    status={"orchestrator": "FAILED"},
                    message=f"Test {test_id} not implemented in {type(self).__name__}",
                )
        if scenario_ids is None:
            return
        if not isinstance(scenario_ids, dict):
            raise TaskExecutionError(
                status={"orchestrator": "FAILED"},
                message=f"Scenario restriction must map test IDs to lists of scenario IDs, got {scenario_ids!r}",
            )
        for test_id in tests:
            requested = scenario_ids.get(test_id)
            if requested is None:
                continue
            if not isinstance(requested, list) or not all(isinstance(scenario_id, str) for scenario_id in requested):
                raise TaskExecutionError(
                    status={"orchestrator": "FAILED"},
                    message=f"Scenarios for test {test_id} must be a list of scenario IDs, got {requested!r}",
                )
            if not requested or len(set(requested)) != len(requested):
                raise TaskExecutionError(
                    status={"orchestrator": "FAILED"},
                    message=f"Scenarios for test {test_id} must be a non-empty list without duplicates, got {requested}",
                )
            unknown = [scenario_id for scenario_id in requested if scenario_id not in self.test_runners[test_id].scenario_ids]
            if unknown:
                raise TaskExecutionError(
                    status={"orchestrator": "FAILED"},
                    message=f"Scenarios {unknown} not defined for test {test_id} in {type(self).__name__}",
                )
