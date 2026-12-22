# Evaluate robustness/resilience submissions in an isolated container (#83)

> **Status:** plan of 2026-12-18, written after the code (built by 2026-12-18). Based on `main` 80df02f, which
> has [#89](https://github.com/flatland-association/ai4realnet-orchestrators/pull/89) and
> [#86](https://github.com/flatland-association/ai4realnet-orchestrators/pull/86) merged. Issue
> [#83](https://github.com/flatland-association/ai4realnet-orchestrators/issues/83) ("robustness/resilience KPIs
> unpickle submissions in the orchestrator"). Branch `83-robustness-evaluator-container`, PR
> [#88](https://github.com/flatland-association/ai4realnet-orchestrators/pull/88) (CleverManu, with one commit by
> chenkins). Open questions: none (§9.1).
> On the VM the orchestrator runs from a git clone, so there is no orchestrator image to reuse: #88 adds the evaluator's own
> image, published for every commit on `main` (S-7–S-9).
>
> **Why:** a `.pkl`/`.zip` submission for KPI-DF-069 to KPI-RF-078 runs any code it carries when it is loaded. On
> `main` it is loaded in the orchestrator, so only submissions from trusted URLs run (#86). #88 moves the loading and
> the whole evaluation into a container that can reach nothing, so any submitter can be evaluated without exposing
> the orchestrator's credentials.

## 1. Introduction and goals

*What the change is for: the requirements, the qualities that matter, who has a stake, and what it leaves out.*

### 1.1 Requirements overview (functional requirements)

*The issue's text and the numbered requirements the rest of the plan refers to.*

> A submission can therefore execute arbitrary code in the orchestrator, with its environment: the S3 and FAB
> credentials, the RabbitMQ connection, and the Docker socket where it is mounted. It can also report any KPI value
> it likes, because the code computing the metrics runs in the same process.
>
> Run the whole robustness evaluation, runner and submission together, in a separate container without
> credentials, and pass only the KPI values back to the orchestrator, which uploads them. Options:
> 1. A container per evaluation (as the other railway KPIs) […]
> 2. Keep the runner in the orchestrator and serve the policy from a submission container over a step-wise
>    interface (`act_many(handles, obs)`), so only observations and actions cross the boundary.
>
> Option 1 keeps the existing code path; option 2 keeps the attackers outside the submission's reach.

(Issue #83, chenkins, shortened.) #88 implements option 1.

Requirements:

- **REQ-1** The orchestrator never loads a submission of these KPIs in its own process (unless configured for
  trusted submissions).
- **REQ-2** The evaluation runs in a container without network, credentials, Docker socket or writable filesystem
  outside a scratch `/tmp`, as an unprivileged user with resource limits and a timeout.
- **REQ-3** Only the KPI values come back, as data that is parsed, never unpickled; anything else fails.
- **REQ-4** The KPI values a submission gets are computed by the runner, not chosen by the submission (the issue's
  second problem). Not met by option 1, see F-1 and Q-1.
- **REQ-5** Local runs and trusted deployments can still evaluate in-process (#86's trusted URLs).
- **REQ-6** The settings are documented.

### 1.2 Quality goals (non-functional requirements)

*The few qualities the design must reach, each with a concrete scenario.*

| ID | Priority | Quality goal | Scenario |
|---|---|---|---|
| NFR-1 | 1 | Containment | A pickle that reads the environment, opens a socket, writes outside `/tmp` or talks to the Docker socket finds nothing (test `test_submission_in_the_container_reaches_nothing`). |
| NFR-2 | 2 | Fail closed | No `ROBUSTNESS_EVALUATOR_IMAGE`, a crash, a timeout, too much or malformed output: the task fails, nothing is uploaded. |
| NFR-3 | 3 | Other KPIs unchanged | The railway unit tests and the integration test stay green. |

### 1.3 Stakeholders

*Who asks for the change, decides on it, reviews it or works with the result, and what they expect.*

| Role | Name | Expectations |
|---|---|---|
| Author of #88 | CleverManu (Manuel Meyer) | Option 1 of #83, so robustness submissions no longer need to be trusted. |
| Issue author, reviewer, author of #86 | chenkins | The orchestrator's credentials stay out of reach; KPI values can be relied on. |
| Operators of the railway orchestrator | AI4REALNET deployment | One new required setting, an image they can build. |
| Submitters | AI4REALNET participants | Their `.pkl`/`.zip` is evaluated without a manual trust review. |

### 1.4 Follow-ups (not in this PR)

*What this PR leaves out, why, and where it goes later.*

| Follow-up | Why not in this PR | From | Findings | Issue |
|---|---|---|---|---|
| Compute the metrics outside the submission's reach: the policy in its own process (inside the container) or container (option 2 of #83), only observations and actions crossing. | A larger change of the runner and the attackers; #88's "Not covered" names it. | Limitations, Q-1 | F-1 | [#90](https://github.com/flatland-association/ai4realnet-orchestrators/issues/90) |
| Bound the download of in-process submissions (`_load_agent_from_pickle`, `_load_agent_from_zip`) as `_fetch_submission` does. | Trusted URLs only (#86); unchanged from `main`. | Limitations | - | untracked |

## 2. Constraints

*What limits the design from outside: platform, organisation and conventions.*

| ID | Constraint | Kind | Explanation |
|---|---|---|---|
| C-1 | The attackers perturb the observation at every step and need the policy's `act` in the same process. | technical | So option 1 runs the whole runner next to the submission (#83, `_load_agent_from_docker`). |
| C-2 | The orchestrator starts containers through the host's Docker socket, with `sudo` unless `SUDO=false`. | technical | As the other railway KPIs (`abstract_test_runner_railway.py`). |
| C-3 | PR #88 is CleverManu's: pushing, retargeting or editing it only when the user asks. | organisational | |

### 2.1 Limitations

*What the built code gets wrong or ignores, each with the TODO or issue that tracks it.*

The code keeps the same list in the comment above `ROBUSTNESS_EVALUATOR_IMAGE`
(`test_runner_robustness_resilience_kpi_069_077.py:115-126`) and the KPI README's "Not covered" paragraph (line 727).

- The submission can report KPI values of its own choosing: it runs in the process that computes and prints them.
  Shown on 2026-12-18 with a pickle that writes forged JSON to the result's file descriptor and exits; the
  orchestrator accepts all ten values. F-1, Q-1, §1.4.
- In-process mode downloads a trusted submission without a size limit, as on `main`. §1.4.

### 2.2 Assumptions

Not checked in code; they hold by construction of the deployment.

- `ROBUSTNESS_EVALUATOR_IMAGE` is the image of `evaluator/Dockerfile` of the same commit as the orchestrator's
  checkout (the tag is the commit SHA, set from `git rev-parse HEAD`); its files are readable by user 65534 (the
  checkout's files are world-readable), and the runner writes only to `/tmp` (`tempfile`).
- The ghcr package `ai4realnet-railway-evaluator` is public, or the VM has a pull token; a new package may start
  private, which is set by hand once.
- The host's Docker daemon enforces `--network none`, `--read-only`, `--cap-drop ALL`, `no-new-privileges` and the
  limits; a container escape is out of scope.
- Who can push images or set the orchestrator's environment is trusted (they choose the image that runs submissions).

## 3. Context and scope (checked 2026-12-18 on `main` 80df02f)

*The code on the base branch that the change works in, as it is before the change, and where the change stops.*

- `MultiAttackerRobustnessTestRunner.init` (`test_runner_robustness_resilience_kpi_069_077.py`) loads the submission
  in the orchestrator: `_load_agent_from_pickle`, `_load_agent_from_zip` (`pickle.load`, `torch.load`, maze's
  `Factory.instantiate`). Since #86 only after `_check_trusted_submission_data_url` matched
  `ROBUSTNESS_TRUSTED_SUBMISSION_DATA_URL_REGEX`; Docker URLs fail as "not supported" (`_is_docker_url`).
- `run_scenario` calls `_run_complete_evaluation` once per submission and caches all ten metrics
  (`_metrics_cache`); each KPI test picks its `metric_key` from `KPI_MAPPING`.
- `run_local_robustness_resilience_kpi_069_077.py` trusts the file given with `--agent`.
- Scope: #88 changes how `init` and `run_scenario` get the metrics; the attackers, the metrics, `Orchestrator` and
  the task payload stay as they are.

## 4. Solution strategy

*The fundamental choices and why, the rules the design follows, how it is verified, and the design of each part.*

| Quality goal | Scenario | Solution approach | Details |
|---|---|---|---|
| NFR-1 | Hostile pickle | The orchestrator only downloads bytes; one `docker run` per scenario evaluation with every isolation flag, the bytes on stdin. | §4.3 |
| NFR-2 | Missing image, bad output | Unset image raises; output is size-capped JSON with exactly the KPI keys as finite numbers; timeout and failures kill the container. | §4.3 |
| NFR-3 | Other KPIs | Only this runner changes; in-process stays available behind a setting. | §4.4 |

### 4.1 Design principles

*The rules the design follows, each with its decision, the concepts it reuses instead of building new ones, and what
is not new on purpose.*

- **DP-1 The orchestrator never deserializes submission data.** It moves bytes in and parses JSON out.
- **DP-2 The container gets nothing it doesn't need:** no network, no mounts, no environment from the orchestrator,
  no capabilities, a tmpfs `/tmp` only.
- **DP-3 One evaluation code path.** The container runs the same runner class in-process
  (`robustness_eval.evaluate`), so container and local runs compute the same metrics.
- **DP-4 Trust is decided where loading happens.** In-process loading keeps #86's trusted-URL check; the container
  trusts the one file it was given (74126d1/718320a).

Reused concepts:

| Need | Reused concept | Instead of |
|---|---|---|
| Run untrusted code isolated | `docker run` with `SUDO`, as the other railway KPIs | A Kubernetes job or a sandbox library |
| Evaluate in the container | `MultiAttackerRobustnessTestRunner` with `EVALUATE_IN_PROCESS = True` | A second evaluator implementation |
| Decide in-process trust | #86's `ROBUSTNESS_TRUSTED_SUBMISSION_DATA_URL_REGEX` and `_is_docker_url` | A second trust setting |
| Evaluator image | flatland-rl's published image `v4.3.0-py3.12` as the base (flatland-rl and its compiled dependencies); `checks.yaml`'s ghcr login and build actions | The orchestrator's image (none on the VM, which runs from a git clone; the integration image has Docker and passwordless sudo); a `python:3.13-slim` base (flatland-rl 4.3.0 and `crowdai_api` are source-only, so it needs a compiler) |
| Same code in orchestrator and container | The commit SHA as the image tag | A version tag or `latest`, which could drift from the checkout |

Not new on purpose: the task payload, `KPI_MAPPING`, the FAB results format, #86's setting.

### 4.2 Verification

*How each requirement and quality goal is shown to work: tests, CI checks, before and after screenshots.*

No screenshots: nothing visible changes.

| ID | Requirement | Test or check | Result | Screenshots |
|---|---|---|---|---|
| REQ-1 | Not loaded in the orchestrator | `test_init_does_not_load_the_submission` (a hostile pickle) | ✅ | - |
| REQ-2 | Isolated container | `test_docker_args_isolate_the_container`; `test_submission_in_the_container_reaches_nothing` (needs Docker) | ✅ flags; ✅ `test_evaluator_image_evaluates_a_submission` (integration): the image of `evaluator/Dockerfile` builds and evaluates a submission read-only as user 65534, in CI run 895 on 841d5d4 (2026-12-18). S-5's first version, with the compose-built orchestrator image, failed in run 894: `docker compose config --images <service>` also lists the service's dependencies; S-9 replaced it (F-4) | - |
| REQ-3 | Only KPI values back | `test_invalid_evaluator_output_is_rejected`, `test_only_kpi_metrics_are_kept`, `test_docker_run_*` | ✅ | - |
| REQ-4 | Values not chosen by the submission | Forging pickle against `robustness_eval` (2026-12-18, local) | ❌ accepted (F-1) | - |
| REQ-5 | In-process for trusted runs | `test_robustness_resilience_kpi_069_077.py` with `EVALUATE_IN_PROCESS = True`; the local script | ✅ | - |
| REQ-6 | Documented | `README.md` settings table, KPI README | ✅; the trusted-URL row corrected (F-2) | - |
| NFR-2 | Fail closed | `test_run_scenario_without_image_fails`, timeout and output-size tests; `test_fetch_submission_*` (size limit), `test_docker_run_drops_the_log_beyond_its_limit` (F-5) | ✅ | - |
| NFR-3 | Other KPIs unchanged | Railway unit tests and `test_orchestrator.py`: 225 passed, 6 skipped (2026-12-18); with S-3–S-6 231 passed, 6 skipped; CI run 895 on 841d5d4 green (railway 217 passed, 4 skipped; integration 3 passed) | ✅ | - |

### 4.3 Evaluator container (REQ-1–REQ-3)

`init` (not in-process) downloads the bytes (`_fetch_submission`) and keeps the format. `run_scenario` →
`_run_in_container` starts `ROBUSTNESS_EVALUATOR_IMAGE` with `_evaluator_docker_args` and
`python -m ai4realnet_orchestrators.railway.robustness_eval`; `_docker_run` feeds stdin, logs stderr, caps stdout at
`MAX_RESULT_BYTES` and kills the container on a timeout or failure; `_parse_evaluator_result` keeps the ten KPI keys. The download stops at `ROBUSTNESS_MAX_SUBMISSION_BYTES`, the logged
stderr at `MAX_LOG_BYTES` (the rest is read and dropped) (F-5).
`robustness_eval.main` points fd 1 at stderr before loading, so only its own JSON reaches stdout (but see F-1: the
submission runs in the same process and can still write to the saved descriptor).

### 4.4 In-process mode and #86 (REQ-5; DP-4)

`ROBUSTNESS_EVALUATE_IN_PROCESS=true` keeps `main`'s path, including #86's trust check. `robustness_eval.evaluate`
sets the trusted pattern to its own temp file before `init`, and the local script sets `EVALUATE_IN_PROCESS`.

## 5. Building block view

*The components the change adds or changes: an overview, why the system is split this way, what each is responsible
for, the important interfaces, and the planned data model.*

### 5.1 Railway orchestrator and evaluator container

*One white box: its building blocks, why it is split this way, and the interfaces between them.*

**Motivation:** the orchestrator keeps everything secret (DP-1); the container gets the submission and the runner
code, nothing else (DP-2, C-1).

**Contained building blocks:**

| Component | Responsibility | Change |
|---|---|---|
| `MultiAttackerRobustnessTestRunner` | Evaluates a submission for the robustness/resilience KPIs. Not for trusting submitters; that is the deployment's settings. | 🟨 modified: submissions from any URL are evaluated, in a container, unless in-process mode is set. |
| `robustness_eval` | Runs one whole evaluation inside the evaluator container and prints the metrics. Not to be run in the orchestrator. | 🟩 added: the container's entry point. |
| `run_local_robustness_resilience_kpi_069_077.py` | Local runs by developers. | 🟨 modified: evaluates in-process, as before. |

**Important interfaces:** stdin: the submission bytes; arguments `--test-id --scenario-id --format --episodes`;
stdout: `{"metrics": {metric_key: number}}`, at most 1 MiB; stderr: log lines.

## 6. Runtime view

*How the components work together at runtime: the flows and modes the change adds or changes.*

### 6.1 Evaluating one submission (REQ-1–REQ-3)

*One flow, as a sequence diagram.*

Notation: [sequence diagram in Mermaid](https://mermaid.js.org/syntax/sequenceDiagram.html).

```mermaid
sequenceDiagram
    participant O as Orchestrator (Celery worker)
    participant R as MultiAttackerRobustnessTestRunner
    participant D as Docker daemon
    participant E as robustness_eval (evaluator container)
    O->>R: init with the submission data URL
    R->>R: download the bytes, no loading
    O->>R: run_scenario
    R->>D: docker run with the isolation flags
    D->>E: start, submission bytes on stdin
    E->>E: load the submission, run all attackers, compute metrics
    E-->>R: metrics as JSON on stdout, log on stderr
    R->>R: keep the ten KPI keys, finite numbers only
    R-->>O: KPI value, uploaded to FAB
```

## 7. Deployment view

*Where the components run and how they are delivered.*

- `.github/workflows/robustness-evaluator-image.yaml` builds `evaluator/Dockerfile` for every commit on `main` (and by
  hand for another branch) and pushes `ghcr.io/flatland-association/ai4realnet-railway-evaluator:<commit SHA>`,
  `linux/amd64` (S-8).
- The orchestrator needs `ROBUSTNESS_EVALUATOR_IMAGE` and the Docker socket it already has. On the VM (a git clone):
  `ROBUSTNESS_EVALUATOR_IMAGE=ghcr.io/flatland-association/ai4realnet-railway-evaluator:$(git rev-parse HEAD)`, pulled
  before the worker starts, else built locally under the same name (README, "Run orchestrator"; S-7). A restart
  after a pull of the clone needs the new tag, so the README sets it from the checkout each time.
- Optional: `ROBUSTNESS_EVALUATOR_WORKDIR`, `_TIMEOUT`, `_MEMORY`, `_CPUS`, `_TMPFS_SIZE`, `ROBUSTNESS_MAX_SUBMISSION_BYTES`;
  `ROBUSTNESS_EVALUATE_IN_PROCESS` with #86's `ROBUSTNESS_TRUSTED_SUBMISSION_DATA_URL_REGEX` for trusted-only
  deployments.

## 8. Crosscutting concepts

*What the change introduces that other code will follow, and what it changes for existing callers.*

### 8.1 New patterns

*What is new compared with the base branch.*

Compared with `main` 80df02f. What is reused, and what is not new on purpose, is in §4.1.

| ID | New | Defined in |
|---|---|---|
| PAT-1 | A test runner runs its whole evaluation in a container and reads the result as JSON from stdout. | §4.3 |
| PAT-2 | This repository publishes an image, tagged with the commit SHA, which a deployment picks by its checkout's SHA. | §7 |

### 8.2 Breaking changes

*What breaks for whom, and the migration path.*

- **Deployments of the railway orchestrator:** without `ROBUSTNESS_EVALUATOR_IMAGE` the robustness/resilience KPIs
  fail ("ROBUSTNESS_EVALUATOR_IMAGE is not set …"). Migration: set it to the published image of the
  deployed commit (§7) before deploying #88, or set `ROBUSTNESS_EVALUATE_IN_PROCESS=true` to keep `main`'s trusted-only behaviour. Documented in the README.
- **Submissions over 512 MiB** fail in container mode ("The submission is larger than …"); before, they were
  downloaded whatever their size. Migration: raise `ROBUSTNESS_MAX_SUBMISSION_BYTES` together with
  `ROBUSTNESS_EVALUATOR_TMPFS_SIZE`.
- Callers of the runner: none; `EVALUATE_IN_PROCESS` is a new class attribute.

## 9. Decisions

*The decisions behind the plan: the questions still open, the decisions taken, and how each review finding was settled.*

### 9.1 Open questions

*Choices not made yet, each with its options and a proposal.*

✅ ~~**(Q-1) Does #88 close #83, while a submission can still choose its own KPI values (F-1)?**~~ **Decided 2026-12-18:** a). Background: #83 names two
problems: code execution with the orchestrator's environment (fixed by #88) and self-reported KPI values (not
fixed; #88's "Not covered" says so). Decided by chenkins (issue author) with CleverManu.
- a) #88 closes #83; a new issue tracks the score forging (option 2 of #83, or the policy in a separate process in
  the container). Results of untrusted submitters stay forgeable until then.
- b) #88 says `Relates to #83`; #83 stays open for the forging part.
- c) As a) or b), and container mode also requires #86's trusted URL until the forging is fixed: the container
  then only limits the damage of a bad reviewed file, and untrusted submitters still can't be evaluated.

*Proposal:* a): #83's title and first problem are about the orchestrator's environment, which #88 solves; the
forging is a separate property with its own design (option 2) and deserves its own issue. Add a sentence to the KPI
README that values of untrusted submissions are not verified.

✅ ~~**(Q-2) Where does this plan live?** #88 is CleverManu's PR.~~ **Decided 2026-12-18:** a), the plan and the fixes of F-2–F-5 are committed on #88's branch (chenkins).
- a) Commit it on #88's branch (chenkins, with CleverManu's consent).
- b) Keep it local and post the findings as review comments on #88.

*Proposal:* b) for F-1–F-5, as per-line review comments; a) only if CleverManu wants the plan in the PR.

### 9.2 Decision log

*Every decision by date, with why it was taken and what follows from it.*

| Date | Decision | Why | Consequences |
|---|---|---|---|
| 2026-12-17 | ✅ Option 1 of #83: one container per evaluation (CleverManu). | Keeps the existing runner and attackers (C-1). | The submission still runs next to the metrics (F-1, Q-1). |
| 2026-12-18 | ✅ #88 closes #83; the self-reported KPI values get their own issue (Q-1 a, chenkins). | #83's main problem, the orchestrator's environment, is solved; the forging needs its own design (option 2). | Follow-up issue #90 for F-1; a README sentence that values of untrusted submitters are not verified; S-4 removes the #83 comments. |
| 2026-12-18 | ✅ An evaluator image of its own, built by GitHub Actions for every commit on `main`, tagged with the commit SHA (chenkins). | On the VM the orchestrator runs from a git clone, so there is no orchestrator image to reuse; the tag ties the image to the checkout. | S-7–S-9; a commit without an image is built locally under the same name; the ghcr package's visibility is set by hand once. |
| 2026-12-18 | ✅ The plan and the fixes of F-2–F-5 go on #88's branch (Q-2 a, chenkins). | Keeps the findings next to the code they fix, in one PR. | CleverManu reviews them in #88. |
| 2026-12-18 | ✅ Stack #88 on #86; in-process mode keeps #86's trust check, the container trusts its own file (chenkins, 74126d1). | #86 merged first as the stopgap. | #86 says `Relates to #83`; #86 and #89 merged on 2026-12-18. |

### 9.3 Code Review Findings

*Findings from code reviews, PR comments and TODOs, with their status and the commits that fix them.*

PR #88, based on `main` 80df02f. Code review findings (F-1–F-5) were added on 2026-12-18, at 74126d1 (same code as
718320a); their line numbers refer to it. No PR review comments yet. Fixed: ✅; ⏭️ taken over by a
follow-up (§1.4).

| Fixed | ID | Source | Category | Severity | Finding | Commit message |
|---|---|---|---|---|---|---|
| ⏭️ | F-1 | code review | security | high | `ai4realnet_orchestrators/railway/robustness_eval.py:58-66`, `test_runner_robustness_resilience_kpi_069_077.py:1034`: the submission runs in the process that computes and prints the metrics, so it can print its own: a pickle whose `__reduce__` writes `{"metrics": {…: 1.0}}` to the saved stdout descriptor and calls `os._exit(0)` gets all ten values accepted by `_parse_evaluator_result` (checked locally, 2026-12-18). Documented in the code (line 123-126) and the KPI README (line 727), but #83 names it as a problem. Open: follow-up #90 (Q-1 a). | fix(railway): compute the robustness metrics outside the submission's process. |
| ✅ | F-2 | code review | docs | low | `README.md:210`: the `ROBUSTNESS_TRUSTED_SUBMISSION_DATA_URL_REGEX` row still says the KPIs "unpickle the submission in the orchestrator's process"; with #88 that holds only with `ROBUSTNESS_EVALUATE_IN_PROCESS=true`, and the setting matters only then. Fixed in 47c5cda (S-3). | docs(railway): say the trusted URL pattern applies only to in-process robustness evaluation. |
| ✅ | F-3 | code review | docs | low | `test_runner_robustness_resilience_kpi_069_077.py:362,919`, `test_robustness_evaluator_container.py:3`: code comments name "#83", which #88 closes; #86 removed such references (its F-5). Fixed in 21587f2 (S-4). | docs(railway): describe the evaluator container without the issue number. |
| ✅ | F-4 | code review | test-coverage | medium | `test_robustness_evaluator_container.py:258`: the only Docker test runs a probe in `python:3.13-slim`; nothing runs `robustness_eval` in the image a deployment uses, read-only and as user 65534 (e.g. a framework file not readable, or a library writing to `$HOME` outside `/tmp`), so such a failure shows only in production. Fixed in 15ef111 (S-5), 03e02c4 (S-9): the test runs the image of `evaluator/Dockerfile`, which a deployment uses since S-7. | test(railway): run the evaluator entry point in the orchestrator image in CI. |
| ✅ | F-5 | code review | robustness | low | `test_runner_robustness_resilience_kpi_069_077.py:923,994`: the download is read into memory without a size limit (as on `main`), and the container's stderr is logged without a limit, so a submission can fill the orchestrator's memory or log. Fixed in 08d0cb8 (S-6). | fix(railway): bound the robustness submission size and the evaluator's log output. |

**Issue references:** #88 says "Closes #83 (option 1)"; no code comment names #83 since 21587f2 (F-3). It closes #83
(Q-1 a); the forging moves to a new issue.

## 10. Glossary

*The domain and technical words the plan uses, with their code symbols.*

- **Evaluator container** (`ROBUSTNESS_EVALUATOR_IMAGE`, `robustness_eval`): the container running one whole
  robustness evaluation. Not the submission's own container of the other railway KPIs.
- **In-process mode** (`EVALUATE_IN_PROCESS`, `ROBUSTNESS_EVALUATE_IN_PROCESS`): loading the submission in the
  orchestrator, for trusted URLs only (#86).
- **Trusted submission data URL** (`ROBUSTNESS_TRUSTED_SUBMISSION_DATA_URL_REGEX`): #86's allow-list.
- **Metric key** (`KPI_MAPPING[…]["metric_key"]`): one of the ten values a robustness evaluation computes.

## 11. Execution plan and status

*The commits that build the change, in order, and which of them are done: the source of the PR's status.*

### 11.1 Steps

*One row per commit: what it does, the findings it fixes, its message, and its SHAs once committed.*

GitHub rebased the branch onto `main` 80df02f on 2026-12-18 (2281917 → 5af818b, 74126d1 → 718320a).

| ID | Findings | Step | Category | Severity | Commit message | Commit(s) | Needs | Blocked by |
|---|---|---|---|---|---|---|---|---|
| ✅ S-1 | - | Evaluator container, entry point, settings, tests, READMEs. | security | high | fix(railway): evaluate robustness/resilience submissions in an isolated container (#83) | 5af818b | - | - |
| ✅ S-2 | - | Combine with #86: the container trusts its own file; shared Docker check. | bug | high | fix(railway): let the evaluator container trust its own submission file and share the Docker check with the in-process path. | 718320a | S-1 | - |
| ✅ S-3 | F-2 | Correct the trusted-URL README row. | docs | low | docs(railway): say the trusted URL pattern applies only to in-process robustness evaluation. | 47c5cda | S-1 | - |
| ✅ S-4 | F-3 | Drop "#83" from code comments. | docs | low | docs(railway): describe the evaluator container without the issue number. | 21587f2 | S-1 | - |
| ✅ S-5 | F-4 | An integration test runs `robustness_eval` in the orchestrator's image (built by flatland-benchmarks' docker compose) with every isolation flag. | test-coverage | medium | test(railway): run the evaluator entry point in the orchestrator image in CI. | 15ef111 | S-1 | - |
| ✅ S-6 | F-5 | `ROBUSTNESS_MAX_SUBMISSION_BYTES` (512 MiB) for the download, `MAX_LOG_BYTES` (10 MiB) for the logged stderr; tests; README row. | robustness | low | fix(railway): bound the robustness submission size and the evaluator's log output. | 08d0cb8 | S-1 | - |
| ✅ S-7 | - | `evaluator/Dockerfile` on flatland-rl's `v4.3.0-py3.12` image, without Docker or sudo, as user 65534; the READMEs name it and show how to pull or build it on the VM. | build | high | feat(railway): add an image for the robustness evaluator container. | def486e | S-6 | - |
| ✅ S-8 | - | A workflow that pushes the image as `:<commit SHA>` for every commit on `main`, and by hand. | ci | high | ci(railway): publish the robustness evaluator image for every commit on main. | e387528 | S-7 | - |
| ✅ S-9 | F-4 | The image test runs against the image of `evaluator/Dockerfile`, built from the checkout, instead of the compose-built orchestrator image. | test-coverage | medium | test(railway): run the evaluator image built from this repository in CI. | 03e02c4 | S-7 | - |

## 12. Change inventory

*Every file the change adds, modifies, renames or removes, and what stays unchanged on purpose.*

### 12.1 New files

*The files the change adds, and what each adds.*

| File | Adds |
|---|---|
| `ai4realnet_orchestrators/railway/robustness_eval.py` | `evaluate`, `main`: the container's entry point. |
| `ai4realnet_orchestrators/railway/test_robustness_evaluator_container.py` | Tests of the container path, the docker arguments, the output parsing and a Docker sandbox probe; the size and log limits (S-6); the evaluator image end to end (S-5, `integration`; built from `evaluator/Dockerfile` since S-9). |
| `docs/plans/robustness-evaluator-container.md` | This plan. |
| `ai4realnet_orchestrators/railway/evaluator/Dockerfile` | The evaluator image (S-7). |
| `ai4realnet_orchestrators/railway/evaluator/Dockerfile.dockerignore` | Keeps `.git`, `.venv`, caches and a nested `flatland-benchmarks/` out of its build context (S-7). |
| `.github/workflows/robustness-evaluator-image.yaml` | Publishes the image per commit on `main` (S-8). |

### 12.2 Modified files

*The files the change modifies, and what changes in each.*

| File | Changes |
|---|---|
| `ai4realnet_orchestrators/railway/test_runner_robustness_resilience_kpi_069_077.py` | `ROBUSTNESS_EVALUATOR_*` settings, `EVALUATE_IN_PROCESS`, `_fetch_submission`, `_evaluator_docker_args`, `_run_in_container`, `_docker_run`, `_kill_container`, `_parse_evaluator_result`; `init`/`run_scenario` branch on the mode; `ROBUSTNESS_MAX_SUBMISSION_BYTES`, `MAX_LOG_BYTES` (S-6). |
| `ai4realnet_orchestrators/railway/test_robustness_resilience_kpi_069_077.py` | The runner fixture evaluates in-process. |
| `ai4realnet_orchestrators/railway/run_local_robustness_resilience_kpi_069_077.py` | Sets `EVALUATE_IN_PROCESS`. |
| `README.md`, `ai4realnet_orchestrators/railway/README_robustness_resilience_kpi_069_077.md` | The new settings; "Not covered"; the trusted-URL row applies only in-process (S-3); `ROBUSTNESS_MAX_SUBMISSION_BYTES` (S-6); the evaluator image and how to set it on the VM (S-7). |

Unchanged on purpose: `Orchestrator`, the attackers and metrics, `KPI_MAPPING`, the task payload, #86's setting and
check.
