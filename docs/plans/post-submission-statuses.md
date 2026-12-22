# Post submission statuses (STARTED, SUCCESS, FAILURE) to FAB (#68)

> **Status:** plan of 2026-12-09, built by 2026-12-11 (S-2: review finding F-1). Based on `main` `772cb98`, rebased on 2026-12-11 onto `main` `f0e02d4` (with #71 and #69: the statuses are posted around #69's up-front check of all tests). Issue
> [#68](https://github.com/flatland-association/ai4realnet-orchestrators/issues/68) ("Post submission statuses
> (STARTED, SUCCESS, FAILURE) to FAB, without failing the evaluation if the post fails"). Branch
> `68-post-submission-statuses`, no PR yet. Open questions: none (§9.1).
>
> **Why:** FAB shows a submission's status only from what the orchestrator posts; FAB itself writes only `SUBMITTED`.
> The ai4realnet orchestrators post none, so every railway, ATM and power grid submission stays `SUBMITTED` forever,
> and a failed evaluation leaves no trace in FAB.

## 1. Introduction and goals

*What the change is for: the requirements, the qualities that matter, who has a stake, and what it leaves out.*

### 1.1 Requirements overview (functional requirements)

*The issue's text and the numbered requirements the rest of the plan refers to.*

> Post the statuses from `Orchestrator.run` (`ai4realnet_orchestrators/orchestrator.py`, shared by railway, ATM and
> power grid), the same way the ecml2026 / Flatland 3 orchestrator in flatland-benchmarks does […]:
>
> - `STARTED` before the first test runs;
> - `SUCCESS` after all results are uploaded (message: optional, e.g. a termination cause);
> - `FAILURE` when the evaluation fails, with the `TaskExecutionError`'s message (as today's task result), and a
>   fallback `FAILURE` with "General failure." if posting the specific message fails (e.g. too long or not
>   serialisable);
> - the task's own outcome stays as it is: a failed evaluation still raises `TaskExecutionError` to Celery.
>
> **A failed status post must never fail or change the evaluation.** […] Results are different: a failed results
> upload still fails the evaluation (as today), since without results the evaluation is lost.

(Shortened; the issue also lists the changes, tests and a deployment note, used in §4, §11 and §1.4.)

Requirements:

- **REQ-1** `Orchestrator.run` posts `STARTED` before the first test runs.
- **REQ-2** It posts `SUCCESS` after all results are uploaded.
- **REQ-3** It posts `FAILURE` with the failure's message when the evaluation fails, and `FAILURE` with
  "General failure." when posting the specific one fails.
- **REQ-4** A failed status post (any exception) never fails or changes the evaluation: it logs a warning and
  continues.
- **REQ-5** The task's outcome is unchanged: success returns the same dict, a failure still raises
  `TaskExecutionError`, and a failed results upload still fails the evaluation.
- **REQ-6** `fab-clientlib` is bumped to a version with `submissions_submission_ids_statuses_post`, without breaking
  the results upload.
- **REQ-7** The orchestrator still runs with `fab-clientlib==0.13.1` installed (no statuses API): it evaluates and
  uploads results as today, and only skips the status posts with a warning. (Added by the user on 2026-12-09.)

### 1.2 Quality goals (non-functional requirements)

*The few qualities the design must reach, each with a concrete scenario.*

| ID | Priority | Quality goal | Scenario |
|---|---|---|---|
| NFR-1 | 1 | Robustness: status posts never cost an evaluation. | FAB answers 404 (no endpoint, v0.18.0 and older), 403, 400 or is unreachable on every status post, or the installed `fab-clientlib` is 0.13.1 (REQ-7): the evaluation runs, uploads its results and returns as without this change. |
| NFR-2 | 2 | Diagnosability: a failure is visible in FAB. | A test runner raises `NotImplementedError` (as KPI-AF-029 on int on 2026-12-09): FAB shows `FAILURE` with a message naming the error, not "General failure." (Q-3). |
| NFR-3 | 3 | No regression for long evaluations. | A test runs longer than the access token lives (300 s in the dev realm): the results upload after it still succeeds (Q-1). |

### 1.3 Stakeholders

*Who asks for the change, decides on it, reviews it or works with the result, and what they expect.*

| Role | Name | Expectations |
|---|---|---|
| Submitters (ai4realnet partners) | - | See in FAB whether their submission started, finished or failed, and why. |
| FAB / orchestrator operators | flatland-association | Statuses on int and prod; the clientlib bump also in the VM's conda environment; the orchestrator's Keycloak client allowed to post (Q-2). |
| Domain test-runner authors (railway, ATM, power grid) | - | Nothing to change in their `TestRunner`s. |
| Reviewers | flatland-association maintainers | Same behaviour as the ecml2026 orchestrator, small diff. |

### 1.4 Follow-ups (not in this PR)

*What this PR leaves out, why, and where it goes later.*

| Follow-up | Why not in this PR | From | Findings | Issue |
|---|---|---|---|---|
| Bump `fab_clientlib==0.13.1` to `0.19.2` in the ai4realnet VM's conda environment (`ai4realnet/vm/railway-orchestrator-freeze.txt`). | Another repo (flatland-infrastructure-infomaniak); deployment. Until then the VM runs as today, without statuses (REQ-7). | Issue's deployment note, Limitations | - | - |
| Give the orchestrator's Keycloak client the `Admin` client role on int and prod; check how ecml2026's client is set up on prod. | Keycloak configuration of the deployment, not code (Q-2). | Assumptions | - | - |
| Statuses for failures before `Orchestrator.run` (railway's `check_fab_healthy()`, Celery errors). | Outside the shared `Orchestrator`; its connection leak was fixed in flatland-benchmarks#744 (closed). | Limitations | - | - |
| Interactive loop: do not post `SUCCESS` while a human still has to complete the submission. | `Orchestrator` does not know a test's loop type (Q-4). | Limitations | - | - |
| Progress statuses (`STARTED` with "test X - scenario Y", as ecml2026's `_post_started`). | Not asked; one `STARTED` is enough to show the evaluation began. | §4.1 | - | - |
| Bound the results upload (token fetch and post) by a timeout. | Unchanged from `main`; a timeout there fails the evaluation, so it needs its own value and retry decision. | Code review | F-6 | - |
| Integration test: submit with a different account than the orchestrator's, so the Admin role (Q-2) is exercised. | Needs a second Keycloak client in flatland-benchmarks' test realm. | Code review | F-7 | - |
| Skip the status posts on `KeyboardInterrupt`/`SystemExit` (Celery cold shutdown). | Rare; a Celery warm shutdown already waits for the task. | Code review | F-9 | - |
| Tests: inject the token fetch and client factory instead of stubbing the module, so a missing `unstub()` can't leak. | Refactoring of the tests only. | Code review | F-10 | - |
| Split `Orchestrator.run` (results request building, failure handling) and the tests' setup. | Refactoring; would mix with this PR's behaviour change. | Code review | F-14 | - |
| CI job that resolves and installs power grid's `uv.lock` (`uv lock --check`, `uv sync`). | Needs SSH access to a git dependency's submodule in CI. | Code review | F-15 | - |

## 2. Constraints

*What limits the design from outside: platform, organisation and conventions.*

| ID | Constraint | Kind | Explanation |
|---|---|---|---|
| C-1 | FAB's `POST /submissions/{submission_ids}/statuses` only lets the submission's owner or an `Admin` post. | Technical | `submission.controller.mts`'s `postSubmissionStatus` answers 403 otherwise; the orchestrator posts for other users' submissions (Q-2). |
| C-2 | `submission_statuses.message` is `VARCHAR(1024)`. | Technical | flatland-benchmarks migration V17 (v0.18.4); a longer message answers 400 (Q-3). |
| C-3 | Statuses exist in FAB from v0.18.1 (V14), messages from v0.18.4 (V16). | Technical | Older FABs answer 404; covered by REQ-4. |
| C-4 | The shared `Orchestrator` is used by three domains with their own dependency files. | Organisational | Root `requirements.txt` (railway, ATM) and `power_grid/pyproject.toml` + `uv.lock` both pin `fab-clientlib==0.13.1`; deployments may install their own pins (the VM's freeze file), so the code can't rely on the bump (REQ-7). |
| C-5 | Unit tests use `mockito`, not `unittest.mock`. | Convention | `CLAUDE.md`, "Testing conventions". |
| C-6 | Same behaviour as the ecml2026 orchestrator. | Convention | flatland-benchmarks `evaluation/flatland3_benchmarks/orchestrator/orchestrator_common.py`; the issue asks for it. |

### 2.1 Limitations (`Orchestrator.run`'s docstring)

*What the built code gets wrong or ignores, each with the TODO or issue that tracks it.*

- A failure before `Orchestrator.run` starts (railway's `check_fab_healthy()`, task deserialisation) posts no
  status; the submission stays `SUBMITTED`. Follow-up in §1.4.
- Interactive-loop tests get `SUCCESS` when the orchestrator's part is done, although a human still completes them
  (Q-4). Follow-up in §1.4.
- A status post that fails is only logged; FAB keeps the previous status (by design, REQ-4).
- With `fab-clientlib` 0.13.1 installed no status is posted at all (one warning per post); the freeze-file bump in
  §1.4 removes it (REQ-7).

The docstring of `Orchestrator.run` gets the same list (S-1).

### 2.2 Assumptions

*What must hold for the design to be correct, but is not checked in code.*

Not checked in code; they hold by construction of the deployment, and are checked once after deploying (§4.2).

- The orchestrator's client (`CLIENT_ID`) may post statuses for every submission of its queue, i.e. has the `Admin`
  client role in FAB's Keycloak (C-1, Q-2). Without it every post answers 403, is logged and nothing else happens.
- FAB is v0.18.4 or newer on int and prod (ai4realnet int runs v0.19.2 on 2026-12-09).
- The Celery task ID is FAB's submission ID (`submission_id = self.request.id` in each domain's task), as today for
  the results upload.

## 3. Context and scope (checked 2026-12-09 on `main` `772cb98`)

*The code on the base branch that the change works in, as it is before the change, and where the change stops.*

- `ai4realnet_orchestrators/orchestrator.py`: `Orchestrator.run(submission_id, submission_data_url, tests, fab=None)`
  loops over `tests`, runs each `TestRunner` (`init()`, `run()`), and uploads its results with
  `fab.results_submissions_submission_id_tests_test_ids_post`. The FAB client is created inside the loop, after the
  first test ran, with one token from `backend_application_flow(CLIENT_ID, CLIENT_SECRET, TOKEN_URL)`, and reused for
  later tests. Any exception becomes `TaskExecutionError(message=… failed with {e}, {traceback})`, which reaches
  Celery. On success it returns `{"status": "SUCCESS", "message": …}`. It logs with `print`.
- Callers: the Celery tasks `Railway` (`railway/orchestrator.py`, after `check_fab_healthy()`), `ATM`
  (`atm/orchestrator.py`), `PowerGrid` (`power_grid/orchestrator.py`), and the playground's interactive railway
  orchestrator (`railway/playground/orchestrator_interactive.py`). None passes `fab`; only
  `test_orchestrator.py` does. No subclass overrides `run`.
- `test_orchestrator.py`: `test_orchestrator` (mock `fab`, verifies the results posts) and
  `test_orchestrator_undefined_test` (no `fab`; fails before any FAB call today).
- `railway/integrationtests/test_containers_railway.py`'s `_generic_run` submits as `fab-client-credentials`, the
  same client the orchestrator uses, so it owns the submission and its status posts pass C-1.
- Reference: ecml2026's `FlatlandBenchmarksOrchestrator.run` and its `_post_submission_status_*` methods
  (flatland-benchmarks `orchestrator_common.py`). Two flaws not to copy: when the token fetch raises, `_fab` is unbound
  in `_post_submission_status_started` (`return _fab`) and in the fallback call of
  `_post_submission_status_failed_with_specific_failure`, so the "never fails" wrapper itself raises
  `UnboundLocalError`.
- FAB side (flatland-benchmarks `v0.19.2`): `postSubmissionStatus` (C-1), `submission_statuses` (C-2, C-3).
  `fab-clientlib` 0.13.1 → 0.19.2 leaves the results request models and the dependencies unchanged
  (`git diff v0.13.1 v0.19.2 -- fab-clientlib/`: import order only). 0.13.1 has neither
  `SubmissionsSubmissionIdsStatusesPostRequest` nor `DefaultApi.submissions_submission_ids_statuses_post`, so a plain
  top-level import of the request class would make the module fail to import there.

Scope: the change is in `Orchestrator.run` and its tests, plus the clientlib pins. The domain tasks, the
`TestRunner`s and FAB stay as they are.

## 4. Solution strategy

*The fundamental choices and why, the rules the design follows, how it is verified, and the design of each part.*

| Quality goal | Scenario | Solution approach | Details |
|---|---|---|---|
| NFR-1 | Every status post fails. | One private helper wraps each post (token fetch included) in `try/except Exception` and logs a warning. | §4.3, DP-2 |
| NFR-2 | `NotImplementedError` in a runner. | `FAILURE` carries a short message (the exception, without the traceback), cut to 1024 characters. | §4.3, Q-3 |
| NFR-3 | Test longer than the token lifetime. | A fresh FAB client (and token) per FAB call, unless `fab` is passed. | §4.3, Q-1 |

### 4.1 Design principles

*The rules the design follows, each with its decision, the concepts it reuses instead of building new ones, and what
is not new on purpose.*

- **DP-1 The shared `Orchestrator.run` posts the statuses, not the domain tasks.** One place for railway, ATM and power
  grid; test runners don't change. (issue)
- **DP-2 Statuses are best effort, results are not.** A status post never raises; a results upload still fails the
  evaluation. (REQ-4, REQ-5)
- **DP-3 Follow the ecml2026 orchestrator.** Same statuses, same points in time, same "General failure." fallback,
  same `Status` enum values; minus its two unbound-`_fab` flaws (§3). (C-6)
- **DP-4 No FAB client outlives one FAB call** unless the caller passes one. (Q-1)
- **DP-5 The statuses API is optional at runtime.** The code needs only what `fab-clientlib` 0.13.1 has; the statuses
  request class is imported under a guard, and its absence turns the posts into logged no-ops. (REQ-7)

Reused concepts:

| Need | Reused concept | Instead of |
|---|---|---|
| Tell FAB the evaluation's state | FAB's `submission_statuses` and `POST /submissions/{ids}/statuses` via `fab-clientlib` | Storing Celery's task result in FAB (FAB would have to map task states) |
| Failure message | `TaskExecutionError.message`, already the Celery task's result | A new error type |
| FAB client and token | `backend_application_flow` + `DefaultApi`, as today | A token cache with refresh |
| Test seam | `run(..., fab=...)` parameter | A new constructor argument |
| Status values | ecml2026's `Status` enum (`STARTED`, `SUCCESS`, `FAILURE`) | String literals |

Not new on purpose: no new environment variable, endpoint, Celery task, return value or exception type.

### 4.2 Verification

*How each requirement and quality goal is shown to work: tests, CI checks, before and after screenshots.*

Screenshots: none, nothing in this repo is visible. On int, the submission page shows the status after deploying.

| ID | Requirement | Test or check | Result | Screenshots |
|---|---|---|---|---|
| REQ-1, REQ-2 | `STARTED`, then `SUCCESS` after the results | `test_orchestrator_posts_started_and_success` verifies, in order, `STARTED`, the two results posts, `SUCCESS` (`mockito` `InOrder`). Railway integration test reads the statuses back (`SUBMITTED`, `STARTED`, `SUCCESS`). | Unit test ✅ 2026-12-09; integration test: CI (needs Docker). | - |
| REQ-3 | `FAILURE` with message; general fallback | `test_orchestrator_failure_posts_failure`: runner raises, `FAILURE` with the message posted. `test_orchestrator_failure_falls_back_to_general_failure`: first `FAILURE` post raises, "General failure." posted. | ✅ 2026-12-09 | - |
| REQ-4, NFR-1 | Failed posts change nothing | `test_orchestrator_status_post_errors_are_ignored`: every status post raises (`ApiException(status=404)`, `ConnectionError`); results posted and same return value. Same with a failing runner: still `TaskExecutionError` with the same message. | ✅ 2026-12-09 | - |
| NFR-1 (hang) | A Keycloak or FAB that never answers doesn't hang the evaluation (F-1) | `test_orchestrator_status_post_to_unresponsive_keycloak_is_cut_off`, `…_fab_is_cut_off`, `test_fab_oauth_utils.py::test_backend_application_flow_timeout`: a local server that accepts and never answers, timeout 0.5 s; the post returns `False` after about 0.5 s. Without the timeouts both orchestrator tests hang (checked by removing them). | ✅ 2026-12-11 | - |
| REQ-5 | Outcome unchanged; results failure still fails | `test_orchestrator_status_post_errors_are_ignored` (same return value); `test_orchestrator_results_upload_failure_fails`: results post raises, `TaskExecutionError` and `FAILURE` posted. | ✅ 2026-12-09 | - |
| REQ-7 | Runs with `fab-clientlib` 0.13.1 | `test_orchestrator_without_statuses_api`: `orchestrator.SubmissionsSubmissionIdsStatusesPostRequest` monkeypatched to `None`; results posted, same return value, no status post and no token fetch for one; with a failing runner the same `TaskExecutionError`. Once, by hand: the unit tests in a venv with `fab-clientlib==0.13.1` (the status tests skipped there), `import ai4realnet_orchestrators.orchestrator` works. | ✅ 2026-12-09: with 0.13.1, 4 passed, 8 status tests skipped. | - |
| REQ-6 | Clientlib bump keeps results upload | Unit tests and the railway integration test in CI against flatland-benchmarks `main`. | Unit tests ✅ 2026-12-09 with 0.19.2; integration test: CI. | - |
| NFR-2 | Useful failure message | `test_orchestrator_failure_posts_failure` asserts the message names the exception and is at most 1024 characters. On int: resubmit KPI-AF-029, FAB shows `FAILURE` with `NotImplementedError`. | Unit test ✅ 2026-12-09 (`test_orchestrator_failure_message_is_cut_to_fab_column_length` too); int: after deploy. | - |
| NFR-3 | Long tests keep working | `test_orchestrator_fresh_client_per_call`: `backend_application_flow` stubbed, called once per FAB call when `fab` is `None`. | ✅ 2026-12-09 | - |

### 4.3 Status posts in `Orchestrator.run` (REQ-1–REQ-7; Q-1, Q-3)

```python
try:  # fab-clientlib >= 0.18.4; 0.13.1 lacks it (REQ-7)
    from fab_clientlib import SubmissionsSubmissionIdsStatusesPostRequest
except ImportError:
    SubmissionsSubmissionIdsStatusesPostRequest = None

def run(self, submission_id, submission_data_url, tests=None, fab=None):
    self._post_status(fab, submission_id, Status.started)
    try:
        for test_id in tests:
            ...  # unchanged, but self._fab(fab) instead of the inline client creation
        self._post_status(fab, submission_id, Status.success)
        return {"status": "SUCCESS", "message": ...}  # unchanged
    except BaseException as e:
        error = e if isinstance(e, TaskExecutionError) else TaskExecutionError(...)  # unchanged message
        if not self._post_status(fab, submission_id, Status.failure, _status_message(e)) \
                and SubmissionsSubmissionIdsStatusesPostRequest is not None:
            self._post_status(fab, submission_id, Status.failure, "General failure.")
        raise error
```

- `_fab(fab)`: returns `fab` if given, else a new `DefaultApi` with a fresh token (Q-1). Used for the results upload
  too; a token failure there fails the evaluation, as today.
- `_post_status(fab, submission_id, status, message=None) -> bool`: `_fab(fab)` and the post inside one
  `try/except Exception`; on error a `logger.warning(..., exc_info=e)` and `False`. The token fetch and the post are
  each bounded by `STATUS_POST_TIMEOUT` (30 s; `backend_application_flow(..., timeout=)`, `_request_timeout=`), so a
  Keycloak or FAB that accepts the connection but never answers can't hang the evaluation (F-1); the results upload
  stays unbounded, as today. Token errors are caught too (DP-3,
  the flaw in §3). When `SubmissionsSubmissionIdsStatusesPostRequest` is `None` (0.13.1), it logs one warning
  ("fab-clientlib has no statuses API, status not posted") and returns `False` before fetching a token; `run` then
  skips the "General failure." retry (REQ-7). A `DefaultApi` without the method (an odd mix of versions) raises
  `AttributeError` inside the `try` and is caught like any other error.
- `_status_message(e)`: `f"{type(e).__name__}: {e}"` of the original exception (for a `TaskExecutionError`, its
  `message` without the appended traceback), cut to 1024 characters (Q-3). The full message with traceback stays the
  `TaskExecutionError`'s, for Celery and the logs.
- `SUCCESS` has no message: this orchestrator has no termination cause.
- `BaseException` stays caught as today (e.g. Celery's `SoftTimeLimitExceeded`), so a timeout also posts `FAILURE`.
- A module `logger = logging.getLogger(__name__)` for the warnings; the existing `print`s stay.

## 5. Building block view

*The components the change adds or changes: an overview, why the system is split this way, what each is responsible
for, the important interfaces, and the planned data model.*

### 5.1 Orchestrator and FAB

*One white box: its building blocks, why it is split this way, and the interfaces between them.*

```mermaid
flowchart LR
    task["Celery task Railway / ATM / PowerGrid ⬜"] --> orch["Orchestrator 🟨"]
    orch --> runner["TestRunner ⬜"]
    orch -- "results (unchanged)" --> fab["FAB REST API ⬜"]
    orch -- "statuses (added)" --> fab
    orch --> kc["Keycloak token endpoint ⬜"]
```

Notation: [flowchart in Mermaid](https://mermaid.js.org/syntax/flowchart.html); 🟩 added, 🟨 modified, ⬜ unchanged.

**Motivation:** the statuses go where the results already go (DP-1): `Orchestrator.run` is the one place that knows
when an evaluation starts, ends and fails, for all three domains.

**Contained building blocks:**

| Component | Responsibility | Change |
|---|---|---|
| `Orchestrator` | Runs a submission's tests and reports to FAB what happened. Not for domain logic, which stays in the `TestRunner`s, nor for checking FAB's health before a task. | 🟨 modified: FAB shows `STARTED`, then `SUCCESS` or `FAILURE` with the reason for every ai4realnet submission. |
| Celery tasks `Railway`, `ATM`, `PowerGrid` | Receive a submission from FAB's queue and hand it to their `Orchestrator`. | ⬜ unchanged |
| `TestRunner` | Evaluates one test's scenarios. | ⬜ unchanged |

**Important interfaces:** `POST /submissions/{submission_ids}/statuses` with
`SubmissionsSubmissionIdsStatusesPostRequest(status, message)`, newly called by `Orchestrator`. Bodies, values
illustrative:

```diff
+ POST /submissions/b721eca2-4d1c-492f-a65b-18165a78f631/statuses   // added
+ {"status": "STARTED"}
+ {"status": "SUCCESS"}
+ {"status": "FAILURE", "message": "NotImplementedError: KPI-AF-029"}
+ {"status": "FAILURE", "message": "General failure."}               // only if the post above fails
```

Nothing is removed; the results request and the task's return value stay as they are.

## 6. Runtime view

*How the components work together at runtime: the flows and modes the change adds or changes, when it changes behaviour.*

### 6.1 One submission (REQ-1–REQ-5; Q-1)

*One flow or mode, as a sequence or state diagram.*

```mermaid
sequenceDiagram
    participant Task as Celery task
    participant Orch as Orchestrator
    participant Runner as TestRunner
    participant KC as Keycloak
    participant FAB as FAB REST API
    Task->>Orch: run(submission id, data url, tests)
    Orch->>KC: fetch token
    Orch->>FAB: post status STARTED (errors logged and ignored)
    loop each test
        Orch->>Runner: init and run
        Runner-->>Orch: results
        Orch->>KC: fetch token
        Orch->>FAB: post results (errors fail the evaluation)
    end
    alt all tests done
        Orch->>KC: fetch token
        Orch->>FAB: post status SUCCESS (errors logged and ignored)
        Orch-->>Task: SUCCESS dict
    else a test or results upload failed
        Orch->>KC: fetch token
        Orch->>FAB: post status FAILURE with message (errors logged and ignored)
        opt that post failed
            Orch->>FAB: post status FAILURE General failure
        end
        Orch-->>Task: raise TaskExecutionError
    end
```

Notation: [sequence diagram in Mermaid](https://mermaid.js.org/syntax/sequenceDiagram.html). The token fetches
disappear when `fab` is passed (tests).

## 7. Deployment view

*Where the components run and how they are delivered, when the change touches it.*

- Railway and ATM install the root `requirements.txt`, power grid its `pyproject.toml`/`uv.lock`; all three get
  `fab-clientlib==0.19.2` (S-1); the code also runs with 0.13.1, without statuses (REQ-7).
- The ai4realnet VM installs from `railway-orchestrator-freeze.txt` in flatland-infrastructure-infomaniak, which
  needs the same bump (§1.4).
- The orchestrator's Keycloak client needs the right to post statuses (§2.2, Q-2).

## 8. Crosscutting concepts

*What the change introduces that other code will follow, and what it changes for existing callers.*

### 8.1 New patterns

*What is new compared with the base branch.*

Compared with `main` `772cb98`. What is reused, and what is not new on purpose, is in §4.1.

| ID | New | Defined in |
|---|---|---|
| PAT-1 | Best-effort FAB calls: a helper that swallows and logs every exception, returning whether it worked. | §4.3, DP-2 |
| PAT-2 | A fresh FAB client per call instead of one per evaluation. | §4.3, Q-1 |
| PAT-3 | A guarded import of a `fab-clientlib` class that older versions lack, the feature off when it is missing. | §4.3, DP-5 |

### 8.2 Breaking changes

*What breaks for whom, and the migration path.*

None for callers: `Orchestrator.run` keeps its signature, return value and exceptions.

- Dependency: `fab-clientlib` 0.13.1 → 0.19.2 in all three domains. Not breaking: deployments installing from their
  own pin (the VM's freeze file) keep 0.13.1 and run as today, without statuses (REQ-7, DP-5); bumping the freeze
  file turns the statuses on (§1.4).
- Behaviour: `Orchestrator.run` without `fab` now fetches a token before the first test (for `STARTED`). Unit tests
  that call it without `fab` would reach the real `TOKEN_URL`; `test_orchestrator_undefined_test` gets a mock `fab`
  (S-1).

## 9. Decisions

*The decisions behind the plan: the questions still open, the decisions taken, and how each review finding was settled.*

### 9.1 Open questions

*Choices not made yet, each with its options and a proposal.*

~~**(Q-1) How long does a FAB client live?**~~ **Decided 2026-12-09:** b), a fresh client per FAB call.
 The issue proposes one client, created before `STARTED`, reused for
results and statuses. Its token comes from one `backend_application_flow` call; access tokens live 300 s in the dev
realm (`docker/keycloak/flatland-realm.json`, `accessTokenLifespan`). A railway test can run longer, so the results
upload after it would answer 401 and fail the evaluation, which today's code (token fetched after the first test)
avoids.
- a) One client before `STARTED`, as in the issue. Simplest, but risks NFR-3.
- b) A fresh client and token per FAB call (`_fab(fab)`), unless `fab` is passed. Three or four token requests per
  submission; no caching logic.
- c) Refresh the token on 401 or near expiry. Most efficient, most code.

*Proposal:* b), the smallest change that keeps NFR-3; ecml2026 does the same (`_backend_application_flow` per call).

~~**(Q-2) How may the orchestrator post statuses for other users' submissions?**~~ **Decided 2026-12-09:** a), the
`Admin` client role for the orchestrator's client on int and prod, checked on int after the deploy.
 FAB lets only the owner or an
`Admin` post (C-1). In the dev realm `service-account-fab-client-credentials` has only `User`; the integration test
passes only because it submits with the same client. Who decides: the FAB/ai4realnet operators.
- a) Give the orchestrator's client the `Admin` client role in ai4realnet's Keycloak (int, prod). No code; the
  client can then also do other admin actions.
- b) A narrower role in FAB (e.g. `Orchestrator`, allowed to post statuses and results for any submission). Cleaner,
  but a FAB change and release.
- c) Leave it; posts answer 403 and are logged. The feature has no effect.

*Proposal:* a) now, checked on int after the deploy; b) as a FAB follow-up if the operators want the narrower right.
Check first how ecml2026's orchestrator client is set up on prod: it has the same need.

~~**(Q-3) Which message goes with `FAILURE`?**~~ **Decided 2026-12-09:** b), the short message cut to 1024
characters.
 Today's `TaskExecutionError.message` appends the full traceback, so it
is mostly longer than 1024 characters (C-2): FAB answers 400 and the issue's fallback posts "General failure.",
losing the reason (NFR-2).
- a) As the issue: the full message, fallback on any error.
- b) `"<ExceptionType>: <exception>"` of the original exception, cut to 1024 characters; the full message with
  traceback stays in the Celery result and the logs. Fallback kept for the rest (e.g. FAB down).

*Proposal:* b).

~~**(Q-4) `SUCCESS` for interactive-loop tests?**~~ **Decided 2026-12-09:** a), `SUCCESS` for every test;
interactive handling is a follow-up.
 For interactive tests, a human completes the submission after the
orchestrator's part (`CLAUDE.md`), but `Orchestrator` does not know a test's loop.
- a) Post `SUCCESS` for every test; FAB's status then means "the orchestrator is done". Follow-up for interactive
  tests.
- b) A flag (e.g. `TestRunner.interactive`) that suppresses `SUCCESS`. New concept for a case with only a playground
  user today.

*Proposal:* a); the interactive orchestrator is only in `railway/playground/`.

### 9.2 Decision log

*Every decision by date, with why it was taken and what follows from it.*

| Date | Decision | Why | Consequences |
|---|---|---|---|
| 2026-12-09 | ✅ Statuses in the shared `Orchestrator.run`, following ecml2026; failed posts logged and ignored; results failures still fail (issue #68). | One place for three domains; status is information, results are the evaluation. | DP-1–DP-3; S-1. |
| 2026-12-09 | ✅ A fresh FAB client and token per FAB call, unless `fab` is passed (Q-1, §4.3). | Tokens live 300 s in the dev realm; one client before `STARTED` would make the results upload after a long test fail (NFR-3). Token caching with refresh was not taken: more code. | DP-4, PAT-2; 3–4 token requests per submission. |
| 2026-12-09 | ✅ The orchestrator's Keycloak client gets the `Admin` client role on int and prod (Q-2, §2.2). | FAB's ownership check (C-1); no code change. A narrower FAB role was not taken: needs a FAB release. | Follow-up for the operators (§1.4); the client can also do other admin actions. |
| 2026-12-09 | ✅ `FAILURE` carries `"<ExceptionType>: <exception>"`, cut to 1024 characters (Q-3, §4.3). | The full message with traceback mostly exceeds FAB's column (C-2), and the fallback would hide the reason (NFR-2). | Traceback only in the Celery result and the logs. |
| 2026-12-09 | ✅ `SUCCESS` for every test, interactive ones included (Q-4). | `Orchestrator` does not know a test's loop; only the playground runs interactive tests. A `TestRunner.interactive` flag was not taken: a new concept. | Limitation (§2.1) and follow-up (§1.4). |
| 2026-12-09 | ✅ The code runs with `fab-clientlib` 0.13.1 too, skipping the status posts (REQ-7, DP-5, user). | Deployments pin their own clientlib (the VM's freeze file, power grid's `uv.lock`); the orchestrator must not fail before they are bumped. | Guarded import (PAT-3); the freeze-file bump is no longer a breaking change, only what turns statuses on. |
| 2026-12-09 | ✅ `fab-clientlib==0.19.2`, as ecml2026's orchestrator (issue #68). | Has the statuses endpoint; results models and dependencies unchanged since 0.13.1. | S-1; freeze file follow-up (§1.4). |

### 9.3 Code Review Findings

*Findings from code reviews, PR comments and TODOs, with their status and the commits that fix them.*

PR [#70](https://github.com/flatland-association/ai4realnet-orchestrators/pull/70) (based on `main` 772cb98,
checked at 2e1238e), 2026-12-11: F-1 from CleverManu's review thread (approved review, empty body); no conversation
comments, no TODOs added.
Code review findings (F-2–F-15) were added on 2026-12-11, at ee4dfcf (before the rebase onto `f0e02d4`, now 0acdee2); their line numbers refer to ee4dfcf (`/code-review`
and the custom checks, merged).

| Fixed | ID | Source | Category | Severity | Finding | Commit message |
|---|---|---|---|---|---|---|
| ✅ 1650970 | F-1 | [CleverManu, `orchestrator.py:140`](https://github.com/flatland-association/ai4realnet-orchestrators/pull/70#discussion_r4888594502) | correctness | medium | Status posts can hang the evaluation: neither the token fetch (`fetch_token` without `timeout`) nor `submissions_submission_ids_statuses_post` (no `_request_timeout`) is bounded. If Keycloak or FAB accepts the connection and never answers, `STARTED` blocks before any test runs; with no Celery time limit the worker slot is held forever (power grid runs `-P solo`). Breaks NFR-1 for the hang case. Proposed: a 30 s `STATUS_POST_TIMEOUT` for both, passed through `backend_application_flow`. | `fix(orchestrator): bound the status posts and their token fetch with a timeout.` |
| ✅ dc7054a | F-4 | code review | bug | low | `ai4realnet_orchestrators/railway/test_submission.py:67`, `requirements.txt:11`: with fab-clientlib 0.19.2, `submissions_submission_ids_patch` requires a `SubmissionsSubmissionIdsPatchRequest` body; the manual submission script (skipped, "run manually") still calls it with `submission_ids` only and fails with a pydantic `ValidationError` once the results arrived, so the submission is never published. Fix: pass `SubmissionsSubmissionIdsPatchRequest(published=True)`. Only `test_submit` (skipped, run by hand) calls it, no orchestrator does; with 0.13.1 the body-less call goes through but FAB's handler ignores an empty body (`submission.controller.mts`, `patchSubmissionByUuid` answers `[]`), so the script hasn't published since FAB's patch takes fields. Severity lowered from medium on 2026-12-11. Fixed in dc7054a: `SubmissionsSubmissionIdsPatchRequest(published=True)`, imported in the test (needs fab-clientlib >= 0.19.2, checked against 0.21.0). | fix(railway): pass the publish request to submissions_submission_ids_patch in the manual submission script. |
| ✅ 0f2ab78 | F-5 | code review | robustness | low | `ai4realnet_orchestrators/orchestrator.py:109,158`: `_status_message(e)` runs in the `except` block outside `_post_status`'s `try`; an exception whose `__str__` raises (bad third-party exception args) escapes the handler, so Celery gets that error instead of `TaskExecutionError` and no `FAILURE` is posted. Fix: build the message inside a `try` falling back to `type(e).__name__`. Fixed in 0f2ab78. | fix(orchestrator): never let building the failure message replace the evaluation's error. |
| ✅ fdb37c9 | F-8 | code review | ux | low | `ai4realnet_orchestrators/orchestrator.py:85,158`: for an unknown test the `FAILURE` message shown in FAB is "Test `<uuid>` not implemented in <ai4realnet_orchestrators.orchestrator.Orchestrator object at 0x7f…>", an internal repr. Fix: a user-facing message ("Test `<id>` is not implemented by this orchestrator."), keep the repr in the logs. Fixed in fdb37c9. | fix(orchestrator): show a user-facing message for an unknown test. |
| ✅ c6d369c | F-11 | code review | docs | low | `CLAUDE.md` ("`Orchestrator`/`TestRunner` base classes"), `README.md:7`: describe `Orchestrator.run` as running tests and uploading results only; statuses, the best-effort rule, the timeout and the fab-clientlib 0.13.1 fallback are not mentioned. Fix: one or two sentences in each. Fixed in c6d369c. | docs: describe the submission statuses posted by the orchestrator. |
| | F-12 | code review | docs | low | `docs/plans/post-submission-statuses.md:444,485,358-360`: the decision log row of `fab-clientlib==0.19.2` names "S-2" (the bump is in S-1; S-2 is now the timeout), "One step: …" under §11.1 is stale since S-2, and PAT-3 is listed before PAT-2. Fix: S-1, "S-1 is one commit: …", order the rows. Fixed in the commit recording these fixes (S-9). | docs(plans): fix stale step references in the submission status plan. |
| ✅ e33dd2a | F-13 | code review | type-hints | low | `ai4realnet_orchestrators/fab_oauth_utils.py:9`, `ai4realnet_orchestrators/orchestrator.py:129`: `timeout: float = None` and `message: str = None` are implicitly optional (`_fab` already says `Optional[float]`). Fix: `Optional[float]`, `Optional[str]`. Fixed in e33dd2a. | style(orchestrator): mark optional parameters as Optional. |
| ➖ | F-2 | code review | bug | low | `ai4realnet_orchestrators/orchestrator.py:109`: the "General failure." fallback is posted whenever the first `FAILURE` post returns `False`, for any cause (read timeout, connection error, 403, 404), not only when FAB rejects the message. If FAB commits the row but answers after the timeout, a second `FAILURE` "General failure." becomes the newest status and hides the real reason; with FAB unreachable it doubles the time before the task fails. Fix: post the fallback only for an `ApiException` with status 400 or a pydantic `ValidationError` (`_post_status` returns the exception, or a `_post_failure` helper decides). Dropped on 2026-12-11 (documented in 8289841), severity lowered to low: FAB's submission page lists all statuses newest first (`submission.view.html:29-34` in flatland-benchmarks), so the real reason stays visible below "General failure."; the behaviour is kept as in the ecml2026 orchestrator (DP-3) and documented in `Orchestrator.run`'s limitations. | docs(orchestrator): document when the general failure status is posted. |
| ➖ | F-3 | code review | robustness | medium | `ai4realnet_orchestrators/orchestrator.py:126,144`: `STATUS_POST_TIMEOUT` doesn't bound a post: fab-clientlib leaves urllib3's default 3 retries (`Configuration.retries` is `None`, `rest.py:87`), which retry connect timeouts also for POST, so a FAB that drops packets costs about 4 × 30 s per post, plus up to 30 s per phase of the token fetch (requests' timeout is per connect and per read). The failure path makes two posts, so a solo-pool PowerGrid worker stalls for minutes. Fix: `Configuration(..., retries=0)` for the status client (or `urllib3.Retry(0)`), and say "per attempt" in the docstring; a test against a non-routable address if CI allows it. Dropped on 2026-12-11: the retries stay (they help against short network glitches), and `_post_status`'s docstring documents that the timeout is per attempt (8289841). | docs(orchestrator): document that the status post timeout applies per attempt. |
| ➖ | F-6 | code review | robustness | low | `ai4realnet_orchestrators/orchestrator.py:93`: the results upload's token fetch and post are unbounded; a Keycloak that accepts and never answers hangs the task forever, and since S-1 a token is fetched per test with results, not once per run. On `main` the results upload was unbounded as well (one token fetch). Fix: the same timeout for the results client's token fetch and `_request_timeout` for the post, failing the evaluation (DP-2 keeps results strict). Moved to the follow-ups (§1.4) on 2026-12-11. | fix(orchestrator): bound the results upload and its token fetch with a timeout. |
| ➖ | F-7 | code review | test-coverage | low | `ai4realnet_orchestrators/railway/integrationtests/test_containers_railway.py:233`: the integration test submits with the same `fab-client-credentials` account the orchestrator posts with, so FAB's ownership check always passes; a missing `Admin` role (C-1, Q-2) leaves int and prod at `SUBMITTED` while CI stays green. Fix: submit as another user, or assert the orchestrator client's roles; or keep it as an explicit limitation in §2.2. Moved to the follow-ups (§1.4) on 2026-12-11. | test(railway): post the integration test's submission as another user than the orchestrator. |
| ➖ | F-9 | code review | robustness | low | `ai4realnet_orchestrators/orchestrator.py:108`: `except BaseException` now does up to two network posts (token fetch and post each) on `KeyboardInterrupt`/`SystemExit`, e.g. a Celery cold shutdown with FAB unreachable, so the worker may be SIGKILLed before raising. Fix: post statuses only for `Exception` (Celery's `SoftTimeLimitExceeded` is an `Exception`), re-raise other `BaseException`s as today. Moved to the follow-ups (§1.4) on 2026-12-11. | fix(orchestrator): skip status posts on interrupts and system exit. |
| ➖ | F-10 | code review | test-coverage | low | `ai4realnet_orchestrators/test_orchestrator.py:191-204,214-229,263-271`: the tests stub the module (`when(orchestrator_module).backend_application_flow/DefaultApi`) and call `mockito.unstub()` only at the end; a failing assertion leaves the stubs in place, so later tests fail or pass for the wrong reason. Fix: an autouse fixture `yield; mockito.unstub()` (or pytest-mockito's `when` fixture) and drop the trailing calls. Moved to the follow-ups (§1.4) on 2026-12-11. | test(orchestrator): unstub mocks in a fixture so a failing test can't leak stubs. |
| ➖ | F-14 | code review | design | low | `ai4realnet_orchestrators/orchestrator.py:50-116`, `ai4realnet_orchestrators/test_orchestrator.py:84-271`: `run` mixes the loop, the results request building and the failure fallback (including a second `SubmissionsSubmissionIdsStatusesPostRequest is not None` check that duplicates `_post_status`'s); extract `_upload_results(fab, submission_id, test_id, results)` and `_post_failure(fab, submission_id, e)`. In the tests, the "runner returning one result" setup repeats six times and the two hang tests differ only in the URL they point at: a `_runner_returning(...)` helper and one parametrized hang test. Moved to the follow-ups (§1.4) on 2026-12-11. | refactor(orchestrator): extract the results upload and the failure post from Orchestrator.run. |
| ➖ | F-15 | code review | build | low | `ai4realnet_orchestrators/power_grid/uv.lock:1546-1560`, `.github/workflows/checks.yaml:44,60,203`: the hand-edited lock entry is checked only offline (`uv lock --check` in the sandbox); no CI job installs or tests power grid, so a wrong hash or URL shows only at deploy. Fix: run `uv lock --check` (and `uv sync`) on a machine with SSH access, or add a lightweight CI step. Moved to the follow-ups (§1.4) on 2026-12-11. | build(power_grid): verify the fab-clientlib lock entry with uv. |

## 10. Glossary

*The domain and technical words the plan uses, with their code symbols.*

- **Submission status** (`submission_statuses` in FAB, `Status` here): one of `SUBMITTED`, `STARTED`, `SUCCESS`,
  `FAILURE`, appended over time; FAB shows the latest. Not the Celery task state, nor the `"status"` key of
  `Orchestrator.run`'s return dict or `TaskExecutionError.status`.
- **Results** (`results_submissions_submission_id_tests_test_ids_post`): scores per scenario and field. Not statuses.
- **FAB client** (`DefaultApi` from `fab-clientlib`): REST client with one access token. Not the Celery client in
  FAB's backend.
- **Orchestrator** (`Orchestrator`): the shared class running a submission's tests. Not the Celery task function also
  named `orchestrator` in each domain module.
- **General failure**: the fallback `FAILURE` message "General failure.", when the specific one can't be posted.

## 11. Execution plan and status

*The commits that build the change, in order, and which of them are done: the source of the PR's status.*

### 11.1 Steps

*One row per commit: what it does, the findings it fixes, its message, and its SHAs once committed.*

| ID | Findings | Step | Category | Severity | Commit message | Commit(s) | Needs | Blocked by |
|---|---|---|---|---|---|---|---|---|
| ✅ S-1 | - | Bump `fab-clientlib` to 0.19.2 (root `requirements.txt`, `power_grid/pyproject.toml`, `uv.lock`); post the statuses in `Orchestrator.run` (§4.3); limitations in its docstring; guarded import of the statuses request class (REQ-7); unit tests of §4.2; `mockito>=2` in `requirements-dev.txt`; mock `fab` in `test_orchestrator_undefined_test`; statuses read back in the railway integration test. | feature | - | `feat(orchestrator): post STARTED, SUCCESS and FAILURE submission statuses to FAB.` | f255fc8 | - | - |
| ✅ S-2 | F-1 | Bound the status posts by a timeout (30 s): `STATUS_POST_TIMEOUT` as `_request_timeout` of `submissions_submission_ids_statuses_post` and as `timeout` of the token fetch (`backend_application_flow(..., timeout=None)` passing it to `fetch_token`); the results upload stays unbounded as today; tests verify the timeout argument, and a hanging token fetch or post is cut off. | correctness | medium | `fix(orchestrator): bound the status posts and their token fetch with a timeout.` | 1650970 | S-1 | - |
| ✅ S-3 | F-2, F-3 | Document instead of changing: "General failure." follows any failed `FAILURE` post (`Orchestrator.run`'s limitations), and the status post timeout applies per attempt, with urllib3's retries (`_post_status`). | docs | low | `docs(orchestrator): document when the general failure status is posted and that the status post timeout applies per attempt.` | 8289841 | S-2 | - |
| ✅ S-4 | F-4 | The manual submission script passes `SubmissionsSubmissionIdsPatchRequest(published=True)`, imported in the test (fab-clientlib >= 0.19.2, checked against 0.21.0). | bug | low | `fix(railway): pass the publish request to submissions_submission_ids_patch in the manual submission script.` | dc7054a | S-1 | - |
| ✅ S-5 | F-5 | `_exception_text(e)`: `str(e)` or a placeholder if it raises, used for the `FAILURE` message and the task's error; test with an exception whose `__str__` raises. | robustness | low | `fix(orchestrator): never let building the failure message replace the evaluation's error.` | 0f2ab78 | S-1 | - |
| ✅ S-6 | F-8 | The unknown test and unknown scenario errors name the orchestrator's class, not its object repr. | ux | low | `fix(orchestrator): leave the object repr out of the unknown test and scenario errors.` | fdb37c9 | S-1 | - |
| ✅ S-7 | F-13 | `Optional[float]` for `backend_application_flow`'s `timeout`, `Optional[str]` for `_post_status`'s `message`. | type-hints | low | `style(orchestrator): mark optional parameters as Optional.` | e33dd2a | S-2 | - |
| ✅ S-8 | F-11 | `README.md` and `CLAUDE.md` describe the statuses, the best-effort rule, the timeout and the fab-clientlib 0.13.1 fallback. | docs | low | `docs: describe the submission statuses posted by the orchestrator.` | c6d369c | S-1 | - |
| 💡 S-9 | F-12 | Plan: the decision log names S-1 for the bump, "S-1 is one commit", PAT-2 before PAT-3. | docs | low | `docs(plans): fix stale step references in the submission status plan.` | | - | - |

S-1 is one commit: the bump is needed by the code and the tests (the request model is imported), so it can't be green alone.
Q-2 blocks only the deployment, not the step.

## 12. Change inventory

*Every file the change adds, modifies, renames or removes, and what stays unchanged on purpose.*

### 12.1 New files

*The files the change adds, and what each adds.*

| File | Adds |
|---|---|
| `docs/plans/post-submission-statuses.md` | This plan. |
| `ai4realnet_orchestrators/test_fab_oauth_utils.py` | `test_backend_application_flow_timeout` (F-1). |

### 12.2 Modified files

*The files the change modifies, and what changes in each.*

| File | Changes |
|---|---|
| `ai4realnet_orchestrators/orchestrator.py` | Guarded import of `SubmissionsSubmissionIdsStatusesPostRequest`; `Status` enum; `Orchestrator._fab`, `_post_status`, `_status_message`; status posts in `run`; module `logger`; docstring limitations; `STATUS_POST_TIMEOUT` for the status posts and their token fetch (F-1). |
| `ai4realnet_orchestrators/fab_oauth_utils.py` | `backend_application_flow(..., timeout=None)`, passed to `fetch_token`; default keeps today's behaviour (F-1). |
| `ai4realnet_orchestrators/test_orchestrator.py` | New tests of §4.2 (the status tests skipped without the statuses API); `test_orchestrator` unchanged, so it also runs with 0.13.1; mock `fab` in `test_orchestrator_undefined_test`; status-post verifications with `_request_timeout`, hang tests against an unresponsive local server (F-1). |
| `ai4realnet_orchestrators/railway/integrationtests/test_containers_railway.py` | `_generic_run` reads the submission's statuses and asserts `STARTED`, `SUCCESS`. |
| `requirements.txt` | `fab-clientlib==0.19.2`. |
| `ai4realnet_orchestrators/power_grid/pyproject.toml`, `uv.lock` | `fab-clientlib==0.19.2`. The `uv.lock` entry is edited by hand from PyPI's metadata (version, sdist and wheel URLs, hashes, sizes; same dependencies as 0.13.1): `uv lock` can't re-resolve in the sandbox, because a git dependency has an SSH-only submodule (`git@github.com:AI4REALNET/grid2op-scenario.git`). `uv lock --check` passes offline. |
| `requirements-dev.txt` | `mockito>=2`, for `InOrder` in `test_orchestrator.py`. |

Unchanged on purpose: the domain Celery tasks, `check_fab_healthy()`, the `TestRunner`s, `TaskExecutionError`,
the results upload's (unbounded) requests, environment variables, `.github/workflows/checks.yaml`.
