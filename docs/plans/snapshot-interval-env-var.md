# Railway: make the trajectory snapshot interval configurable via `SNAPSHOT_INTERVAL` (#74)

> **Status:** plan of 2026-12-15, built by 2026-12-15 (S-1 `c4c571c`, S-2 `a62a87e`: review findings F-3–F-5). Based on `main` `7b0dac3` (local `origin/main` as of the user's last fetch).
> Issue [#74](https://github.com/flatland-association/ai4realnet-orchestrators/issues/74) ("Railway: make the
> trajectory snapshot interval configurable via SNAPSHOT_INTERVAL", chenkins). Branch `74-snapshot-interval`, PR
> [#78](https://github.com/flatland-association/ai4realnet-orchestrators/pull/78). Open questions: none (§9.1).
>
> **Why:** four railway KPIs write a `.pkl` snapshot of the env every 10 steps into every scenario's trajectory, which
> lands on the data volume and in the S3 upload. A deployment that doesn't need them (or wants them more often, for
> debugging) can only change that with a code change and a new image.

## 1. Introduction and goals

*What the change is for: the requirements, the qualities that matter, who has a stake, and what it leaves out.*

### 1.1 Requirements overview (functional requirements)

*The issue's text and the numbered requirements the rest of the plan refers to.*

> Read the interval from an env var, like the runners' other settings (`DATA_VOLUME_MOUNTPATH`, `SUDO`, … in
> `railway/abstract_test_runner_railway.py`) […] and use it in the four runners instead of the literal.
>
> - Default `"10"`: unset, nothing changes.
> - KPI-AF-051 keeps its hardcoded `"0"`: it measures runtime, and snapshots would distort the timing.
> - Validate once at import (`int(SNAPSHOT_INTERVAL) >= 0`), so a typo fails at startup, not mid-submission.

(Shortened; the issue's table of the four runners is in §3, its acceptance criteria are the requirements below.)

Requirements:

- **REQ-1** `SNAPSHOT_INTERVAL` unset: PF-026, DF-016, NF-045 and RS-058 pass `--snapshot-interval 10`, as today.
- **REQ-2** `SNAPSHOT_INTERVAL=0`: they pass `--snapshot-interval 0`; no `serialised_state` snapshots are written.
- **REQ-3** KPI-AF-051 still passes `--snapshot-interval 0`, whatever `SNAPSHOT_INTERVAL` says.
- **REQ-4** A negative or non-integer value fails at startup with a clear message; an empty value counts as unset
  (Q-2).
- **REQ-5** The variable is documented next to the railway orchestrator's other env vars (README / compose / helm
  values).

### 1.2 Quality goals (non-functional requirements)

*The few qualities the design must reach, each with a concrete scenario.*

| ID | Priority | Quality goal | Scenario |
|---|---|---|---|
| NFR-1 | 1 | Backwards compatible. | A deployment without `SNAPSHOT_INTERVAL` gets the same `generate_policy_args` as on `main` for every runner (except NF-045's `no_malfunction` run, which now writes every 10th step instead of every step, Q-1). |
| NFR-2 | 2 | Fail fast. | `SNAPSHOT_INTERVAL=ten` or `-1`: the Celery worker fails on import of the railway orchestrator, naming the variable and the value, before it takes a task. |

### 1.3 Stakeholders

*Who asks for the change, decides on it, reviews it or works with the result, and what they expect.*

| Role | Name | Expectations |
|---|---|---|
| Issue author, reviewer | chenkins | The interval is set per deployment, without a new image. |
| Operators of the railway orchestrator (int/prod) | Flatland Association | Can switch snapshots off to save volume and S3 space, or raise their frequency for debugging. |

### 1.4 Follow-ups (not in this PR)

*What this PR leaves out, why, and where it goes later.*

| Follow-up | Why not in this PR | From | Findings | Issue |
|---|---|---|---|---|
| Set `SNAPSHOT_INTERVAL` in the deployments' helm values (int/prod), if they want a value other than 10. | Lives in the deployment repo, not here; the default keeps today's behaviour. | REQ-5 | - | - |
| Pass `SNAPSHOT_INTERVAL` through flatland-benchmarks' `docker-compose.yml` (`ai4realnet-orchestrator-railway` service), and pin or derive the integration test's expected snapshot keys. | Another repo; the integration test needs no other value than the default (Q-3). | REQ-5 | F-6 | - |
| KPI-RS-058 loads its trajectories from `DATA_VOLUME` instead of `DATA_VOLUME_MOUNTPATH`. | A bug on `main`, unrelated to the interval. | - | F-1 | [#79](https://github.com/flatland-association/ai4realnet-orchestrators/issues/79) |
| KPI-NF-045 reports the with-malfunction punctuality as `punctuality_1`. | A bug on `main` that changes a reported KPI value; its own PR. | - | F-2 | [#80](https://github.com/flatland-association/ai4realnet-orchestrators/pull/80) |
| Drive `flatland3_benchmarks` (flatland-benchmarks) from the same variable. | It already sets the interval via `ADDITIONAL_SUBMISSION_ARGS` (Q-4). | Q-4 | - | untracked |

## 2. Constraints

*What limits the design from outside: platform, organisation and conventions.*

| ID | Constraint | Kind | Explanation |
|---|---|---|---|
| C-1 | The interval is passed as a CLI argument of `flatland-trajectory-generate-from-policy` inside the submission's container (or in-process with `RAILWAY_ORCHESTRATOR_RUN_LOCAL`). | Technical | flatland-rl's `--snapshot-interval` is an `int` option, default `1`, `0` = off (`policy_runner.py`, flatland-rl 4.3.0). |
| C-2 | Runner settings are module-level env reads in `abstract_test_runner_railway.py`. | Convention | `DATA_VOLUME`, `SUDO`, `DATA_VOLUME_MOUNTPATH`, … are read once at import. |
| C-3 | Unit tests use `mockito`, not `unittest.mock`. | Convention | `CLAUDE.md`, "Testing conventions". |

### 2.1 Limitations

*What the built code gets wrong or ignores, each with the TODO or issue that tracks it.*

- One interval for all four KPIs and all their runs; no per-KPI value. Not tracked (not asked for).

### 2.2 Assumptions

*What must hold for the design to be correct, but is not checked in code.*

Not checked in code; they hold by construction of the Celery worker, which imports the runners once at start.

- The env var is set before the worker starts; changing it needs a worker restart (as for every other runner setting).
- Every submission image's flatland-rl accepts `--snapshot-interval` (it does since the runners already pass it).

## 3. Context and scope (checked 2026-12-15 on `main` `7b0dac3`)

*The code on the base branch that the change works in, as it is before the change, and where the change stops.*

Context:

- `ai4realnet_orchestrators/railway/abstract_test_runner_railway.py`: module-level settings (`DATA_VOLUME`,
  `SCENARIOS_VOLUME`, `SUDO`, `DATA_VOLUME_MOUNTPATH`, `SCENARIOS_VOLUME_MOUNTPATH`,
  `RAILWAY_ORCHESTRATOR_RUN_LOCAL`) and `AbtractTestRunnerRailway.exec(generate_policy_args, …)`, which runs the
  submission's image (or flatland-rl in-process) with those args.
- The `--snapshot-interval` literals:

  | Runner | Line | Runs | Value |
  |---|---|---|---|
  | `test_runner_kpi_pf_026_railway.py` | 31 | one | `"10"` |
  | `test_runner_kpi_df_016_railway.py` | 49 | `run_args`, shared by the DLA baseline run and the submission run | `"10"` |
  | `test_runner_kpi_nf_045_railway.py` | 56 | `with_malfunction` | `"10"` |
  | `test_runner_kpi_nf_045_railway.py` | 28–36 | `no_malfunction` | none: flatland-rl's default `1`, a snapshot every step (now follows `SNAPSHOT_INTERVAL`, Q-1) |
  | `test_runner_kpi_rs_058_railway.py` | 52 | `basic_policy_args`, shared by the intervened and non-intervened runs | `"10"` |
  | `test_runner_kpi_af_051_railway.py` | 93 | all | `"0"` (stays, REQ-3) |

  KPI-AF-029 and KPI-069–077 (`test_runner_robustness_resilience_kpi_069_077.py`) pass no `--snapshot-interval`
  through `exec` (checked by grep); they are out of scope.
- Env var documentation: the root `README.md` ("Run orchestrator") lists only the Celery/FAB variables (`DOMAIN`,
  `BROKER_URL`, `CLIENT_ID`, …); the runner settings above are documented nowhere in this repo. flatland-benchmarks'
  `docker-compose.yml` (`ai4realnet-orchestrator-railway`) sets the integration test's; the helm values live in the
  deployment repo.
- Tests: `railway/test_orchestrator_definitions.py` (definitions only); no unit test of a runner's args yet.

Scope: the change touches the abstract runner's settings, the four runners' arg lists and the README; it only reads
flatland-rl's CLI.

## 4. Solution strategy

*The fundamental choices and why, the rules the design follows, how it is verified, and the design of each part.*

| Quality goal | Scenario | Solution approach | Details |
|---|---|---|---|
| NFR-1 | Unset variable. | Default `"10"`, the value the four runners hardcode today. | §4.3 |
| NFR-2 | Typo in the variable. | Parse and check at module import, raise `ValueError` naming variable and value; empty counts as unset. | §4.3 (Q-2) |

### 4.1 Design principles

*The rules the design follows, each with its decision, the concepts it reuses instead of building new ones, and what
is not new on purpose.*

- **DP-1 One setting, read once, where the other runner settings are.** `SNAPSHOT_INTERVAL` is a module constant of
  `abstract_test_runner_railway.py`, imported by the four runners. (issue)
- **DP-2 Every run of the four KPIs follows it; runtime-measuring KPIs don't.** Including NF-045's `no_malfunction`
  run, which passed no interval (Q-1); AF-051 keeps `"0"`, since snapshots distort its timing. (issue)
- **DP-3 Validate at startup, not per scenario.** (issue, Q-2)

Reused concepts:

| Need | Reused concept | Instead of |
|---|---|---|
| A per-deployment runner setting | Module-level `os.environ.get(...)` in `abstract_test_runner_railway.py` | A config file, a task payload field, a constructor argument per runner |
| Switching snapshots off | flatland-rl's `--snapshot-interval 0` | Deleting `serialised_state/` before the S3 upload |

Not new on purpose: the CLI args otherwise, the S3 upload, the trajectory layout, AF-051.

### 4.2 Verification

*How each requirement and quality goal is shown to work: tests, CI checks, before and after screenshots.*

No visible change, no screenshots. New unit test module `railway/test_abstract_test_runner_railway.py` (mockito):
`exec` is stubbed to record its args, so `run_scenario` stops after the first run without Docker.

| ID | Requirement | Test or check | Result | Screenshots |
|---|---|---|---|---|
| REQ-1 | Unset → `10` | `test_parse_snapshot_interval` (`None`, `""`), `test_snapshot_interval_read_from_env_at_import` (unset, fresh interpreter); `test_runner_passes_snapshot_interval`: every run of the four runners passes the module's `SNAPSHOT_INTERVAL` | ✅ | - |
| REQ-2 | `0` → `0` | `test_snapshot_interval_read_from_env_at_import` (`"0"`); `test_runner_passes_snapshot_interval` with `"0"` and `"7"`; fails on `main`'s NF-045 | ✅ | - |
| REQ-3 | AF-051 stays `0` | `test_kpi_af_051_ignores_snapshot_interval` | ✅ | - |
| REQ-4 | Bad value fails at startup | `test_parse_snapshot_interval_rejects_invalid` (`"-1"`, `"ten"`, `"1.5"`, `" "`), `test_invalid_snapshot_interval_fails_at_import` | ✅ | - |
| REQ-5 | Documented | README table of the railway runner settings (Q-3), review | ✅ | - |
| NFR-1 | Backwards compatible | Railway unit tests (`pytest -m "not integration" ai4realnet_orchestrators/railway`: 115 passed, 2026-12-15, locally); CI on `c2036b4`: all jobs passed, including the railway integration test | ✅ | - |
| NFR-2 | Fail fast | `test_invalid_snapshot_interval_fails_at_import` | ✅ | - |

### 4.3 `SNAPSHOT_INTERVAL` setting (REQ-1–REQ-4; Q-1, Q-2)

```python
# railway/abstract_test_runner_railway.py
def parse_snapshot_interval(value: Optional[str]) -> str:
  if not value:
    return "10"
  try:
    interval = int(value)
  except ValueError:
    interval = -1
  if interval < 0:
    raise ValueError(f"SNAPSHOT_INTERVAL must be a non-negative integer (0 = no snapshots), got {value!r}.")
  return str(interval)

SNAPSHOT_INTERVAL = parse_snapshot_interval(os.environ.get("SNAPSHOT_INTERVAL"))
```

The four runners import it and pass `"--snapshot-interval", SNAPSHOT_INTERVAL` instead of `"10"`, NF-045 in both
its runs (Q-1). The README's "Run orchestrator" section gets a table of all railway runner settings, `SNAPSHOT_INTERVAL`
among them (REQ-5, Q-3).

## 5. Building block view

*The components the change adds or changes: an overview, why the system is split this way, what each is responsible
for, the important interfaces, and the planned data model.*

### 5.1 Railway test runners

*One white box: its building blocks, why it is split this way, and the interfaces between them.*

Too small for a diagram: one setting in the base module, read by four of its subclasses.

**Motivation:** the base module already owns every per-deployment runner setting (DP-1).

**Contained building blocks:**

| Component | Responsibility | Change |
|---|---|---|
| `AbtractTestRunnerRailway` module | Runs a railway submission's policy for one scenario and uploads the trajectory; holds the runners' deployment settings. Not for KPI logic. | 🟨 modified: operators set the snapshot interval with `SNAPSHOT_INTERVAL`. |
| PF-026, DF-016, NF-045, RS-058 runners | Compute one KPI each from the trajectories they generate. | 🟨 modified: their snapshots follow `SNAPSHOT_INTERVAL` instead of a fixed 10. |
| AF-051 runner | Measures runtime. | ⬜ unchanged |

## 8. Crosscutting concepts

*What the change introduces that other code will follow, and what it changes for existing callers.*

### 8.1 New patterns

*What is new compared with the base branch.*

Compared with `main`. What is reused, and what is not new on purpose, is in §4.1.

| ID | New | Defined in |
|---|---|---|
| PAT-1 | A runner setting validated at import (the others are read unchecked). | §4.3, Q-2 |

### 8.2 Breaking changes

*What breaks for whom, and the migration path.*

None for deployments: unset, the four runners pass `10` as today. A deployment that happens to have an invalid
`SNAPSHOT_INTERVAL` in its environment already would now fail at worker start (none known). NF-045's
`no_malfunction` run writes a snapshot every 10 steps instead of every step (Q-1): fewer files on the volume and in S3;
the KPI reads only the trajectory's tables.

## 9. Decisions

*The decisions behind the plan: the questions still open, the decisions taken, and how each review finding was settled.*

### 9.1 Open questions

*Choices not made yet, each with its options and a proposal.*

✅ ~~**(Q-1) NF-045's `no_malfunction` run passes no `--snapshot-interval` (flatland-rl's default `1`, a snapshot every
step). Should it follow `SNAPSHOT_INTERVAL` too?**~~ **Decided 2026-12-15:** a), it follows it.
- a) Yes: add `"--snapshot-interval", SNAPSHOT_INTERVAL` to it. Consistent with its `with_malfunction` run, and
  `SNAPSHOT_INTERVAL=0` really switches all the KPI's snapshots off (REQ-2). Changes the default output: every 10th
  step instead of every step.
- b) No: leave it as it is. Strictly what the issue lists, but `SNAPSHOT_INTERVAL=0` still leaves NF-045 writing a
  snapshot every step.

*Proposal:* a), looks like an oversight; the KPI reads only the trajectory's tables, not the snapshots.

✅ ~~**(Q-2) How strict is the validation?**~~ **Decided 2026-12-15:** b), empty counts as unset.
- a) `int(value) >= 0`, raised as `ValueError` at import (the issue's proposal); `" 10 "` is accepted (Python's
  `int` strips blanks) and passed on normalised as `"10"`.
- b) Additionally reject an empty string set on purpose (`SNAPSHOT_INTERVAL=`) by treating it as unset.

*Proposal:* a); an empty value fails with the same clear message, which is the safer reading. (Not taken.)

✅ ~~**(Q-3) Where is the variable documented (REQ-5)?**~~ **Decided 2026-12-15:** b), a README table of all railway
runner settings. This repo had no list of them yet.
- a) The root `README.md`'s "Run orchestrator" section, as an optional `export SNAPSHOT_INTERVAL=10` line with a
  comment; compose and helm stay follow-ups (§1.4), since unset keeps the default.
- b) a) plus a short table of all railway runner settings (`DATA_VOLUME`, `SUDO`, …) in the README.

*Proposal:* a); b) documents settings this issue doesn't touch. (Not taken.)

✅ ~~**(Q-4) Should the same variable also drive `flatland3_benchmarks` in flatland-benchmarks?**~~ (the issue's open
question) **Decided 2026-12-15:** a), no.
- a) No: it already sets the interval via `ADDITIONAL_SUBMISSION_ARGS`.
- b) Yes: a change in flatland-benchmarks.

*Proposal:* a), as the issue proposes; listed in §1.4.

### 9.2 Decision log

*Every decision by date, with why it was taken and what follows from it.*

| Date | Decision | Why | Consequences |
|---|---|---|---|
| 2026-12-15 | ✅ NF-045's `no_malfunction` run follows `SNAPSHOT_INTERVAL` too (Q-1, §4.3). | It passed no interval, so flatland-rl's default `1` applied, and `SNAPSHOT_INTERVAL=0` would not have switched NF-045's snapshots off. Not taken: leave it as the issue lists. | Default output of that run changes from every step to every 10th step (§8.2). |
| 2026-12-15 | ✅ Validate `int(value) >= 0` at import; an empty value counts as unset (Q-2, §4.3). | An empty `SNAPSHOT_INTERVAL=` in a compose or helm file reads as "not set". Not taken: reject empty values too. | A whitespace-only value still fails. |
| 2026-12-15 | ✅ Document all railway runner settings in a README table (Q-3). | The repo listed none of them; operators need them together. Not taken: only an `export SNAPSHOT_INTERVAL` line. | The README grows by one table; compose and helm stay follow-ups (§1.4). |
| 2026-12-15 | ✅ `flatland3_benchmarks` keeps `ADDITIONAL_SUBMISSION_ARGS` (Q-4). | It already has a way to set the interval. | Listed in §1.4, untracked. |

### 9.3 Code Review Findings

*Findings from code reviews, PR comments and TODOs, with their status and the commits that fix them.*

PR [#78](https://github.com/flatland-association/ai4realnet-orchestrators/pull/78), base `main` `7b0dac3`. No PR
comments or reviews and no TODOs added (checked 2026-12-15 on `c2036b4`). Code review findings (F-1–F-7) were added on
2026-12-15, at `c2036b4`; their line numbers refer to it (Claude Code's `/code-review` plus the custom checks).

| Fixed | ID | Source | Category | Severity | Finding | Commit message |
|---|---|---|---|---|---|---|
| ✅ | F-3 | code review | test-coverage | low | `ai4realnet_orchestrators/railway/test_abstract_test_runner_railway.py:109-112`: `test_kpi_af_051_ignores_snapshot_interval` patches only the abstract module's `SNAPSHOT_INTERVAL`, to its default `"10"`; if AF-051 imported and used it, its own binding would be unpatched and the test would still pass. Fix: patch both modules (`raising=False` for AF-051's) to `"7"`. Fixed in a62a87e (S-2). | test(railway): make the KPI-AF-051 snapshot interval test fail if AF-051 follows SNAPSHOT_INTERVAL. |
| ✅ | F-4 | code review | robustness | low | `ai4realnet_orchestrators/railway/test_abstract_test_runner_railway.py:51`: the fresh-interpreter tests find the package only when pytest runs from the repo root (`python -c` puts only the cwd on `sys.path`); from a subdirectory or an IDE they fail with `ModuleNotFoundError`. Fix: `cwd=` the repo root. Fixed in a62a87e (S-2). | test(railway): run the SNAPSHOT_INTERVAL import tests from the repo root, wherever pytest is started. |
| ✅ | F-5 | code review | docs | low | `README.md:191`: the settings table doesn't say that the variables must reach the orchestrator's container: flatland-benchmarks' compose (`ai4realnet-orchestrator-railway`) passes no `SNAPSHOT_INTERVAL`, so exporting it on the host has no effect there. Fix: one sentence (set them in the container's environment, e.g. compose or helm values). Fixed in a62a87e (S-2). | docs(railway): say that the runner settings go into the orchestrator container's environment. |
|  | F-1 | code review | bug | medium | `ai4realnet_orchestrators/railway/test_runner_kpi_rs_058_railway.py:28`: RS-058 loads its trajectory from `f"{DATA_VOLUME}/{data_dir}"`, but `DATA_VOLUME` is the Docker volume name (`${COMPOSE_PROJECT_NAME}_orchestrator-data` in flatland-benchmarks' compose) or unset (`None/...`), while `--data-dir` writes under `DATA_VOLUME_MOUNTPATH`. So `Trajectory.load_existing` fails and RS-058 can't produce a result; it has no integration test. On `main` as well. Open: follow-up [#79](https://github.com/flatland-association/ai4realnet-orchestrators/issues/79) (§1.4). | fix(railway): load KPI-RS-058's trajectories from the data volume's mount path. |
|  | F-2 | code review | bug | medium | `ai4realnet_orchestrators/railway/test_runner_kpi_nf_045_railway.py:113,115,119`: `punctuality_1` ("no malfunction") is computed from `punctuality_tuples_with_malfunction`, the same input as `punctuality_2`, so the two are always equal and the no-malfunction punctuality is never reported; the logs of `success_rate_2` and `punctuality_2` also say "no malfunction". On `main` as well. Open: separate PR [#80](https://github.com/flatland-association/ai4realnet-orchestrators/pull/80) (§1.4). | fix(railway): compute KPI-NF-045's no-malfunction punctuality from the no-malfunction run. |
|  | F-6 | code review | test-coverage | low | `ai4realnet_orchestrators/railway/integrationtests/test_containers_railway.py:79-134,190`: the integration test expects PF-026's exact snapshot keys and `serialised_state/` keys in both NF-045 runs, i.e. the default interval; it fails once the compose stack sets another `SNAPSHOT_INTERVAL`. Taken over by the compose follow-up (§1.4): pin `SNAPSHOT_INTERVAL=10` there or derive the keys. Open: follow-up (§1.4). | test(railway): pin the integration test's snapshot interval. |
|  | F-7 | code review | design | low | `ai4realnet_orchestrators/railway/test_runner_kpi_nf_045_railway.py:36`: with `SNAPSHOT_INTERVAL` unset, NF-045's `no_malfunction` run now writes every 10th step instead of every step (flatland-rl's default `1`), so REQ-1's "nothing changes" doesn't hold for it (`/code-review` rated it important). Dropped: decided in Q-1 and stated in §8.2 and the PR's Summary; the KPI reads only the trajectory's tables, and the initial snapshot is still written. | - |

## 10. Glossary

*The domain and technical words the plan uses, with their code symbols.*

- **Snapshot** (`TrajectorySnapshotCallbacks`, `outputs/serialised_state/*.pkl`): a pickled env state written every
  N steps of a trajectory. Not the trajectory's tables (`trains_rewards_dones_infos`, …), which the KPIs read.
- **Snapshot interval** (`--snapshot-interval`, `SNAPSHOT_INTERVAL`): N above; `0` = no snapshots; unset or empty = `10`.
- **Runner** (`TestRunner_KPI_*_Railway`): computes one KPI. Not the policy runner of flatland-rl
  (`flatland-trajectory-generate-from-policy`), which a runner calls via `exec`.

## 11. Execution plan and status

*The commits that build the change, in order, and which of them are done: the source of the PR's status.*

### 11.1 Steps

*One row per commit: what it does, the findings it fixes, its message, and its SHAs once committed.*

| ID | Findings | Step | Category | Severity | Commit message | Commit(s) | Needs | Blocked by |
|---|---|---|---|---|---|---|---|---|
| ✅ S-1 | - | `SNAPSHOT_INTERVAL` setting with validation, used by every run of PF-026, DF-016, NF-045 and RS-058; unit tests; README table of the railway runner settings | feature | - | `feat(railway): make the trajectory snapshot interval configurable via SNAPSHOT_INTERVAL.` | c4c571c | - | - |
| ✅ S-2 | F-3, F-4, F-5 | Review fixes: the AF-051 test patches AF-051's module too (to `"7"`); the import tests run from the repo root; the README says the settings go into the container's environment | test-coverage | low | `test(railway): harden the SNAPSHOT_INTERVAL tests and say where the runner settings are set.` | a62a87e | S-1 | - |

## 12. Change inventory

*Every file the change adds, modifies, renames or removes, and what stays unchanged on purpose.*

### 12.1 New files

*The files the change adds, and what each adds.*

| File | Adds |
|---|---|
| `ai4realnet_orchestrators/railway/test_abstract_test_runner_railway.py` | Tests of `parse_snapshot_interval`, of reading it at import (fresh interpreter, from the repo root), and of the five runners' `--snapshot-interval` arg (`exec` stubbed with mockito). |

### 12.2 Modified files

*The files the change modifies, and what changes in each.*

| File | Changes |
|---|---|
| `ai4realnet_orchestrators/railway/abstract_test_runner_railway.py` | `parse_snapshot_interval`, `SNAPSHOT_INTERVAL`. |
| `ai4realnet_orchestrators/railway/test_runner_kpi_pf_026_railway.py` | Uses `SNAPSHOT_INTERVAL`. |
| `ai4realnet_orchestrators/railway/test_runner_kpi_df_016_railway.py` | Uses `SNAPSHOT_INTERVAL`. |
| `ai4realnet_orchestrators/railway/test_runner_kpi_nf_045_railway.py` | Uses `SNAPSHOT_INTERVAL` in both runs (Q-1). |
| `ai4realnet_orchestrators/railway/test_runner_kpi_rs_058_railway.py` | Uses `SNAPSHOT_INTERVAL`. |
| `README.md` | Table of the railway runner settings, `SNAPSHOT_INTERVAL` among them (Q-3); set in the container's environment (S-2). |

Unchanged on purpose: `test_runner_kpi_af_051_railway.py` (REQ-3), the S3 upload, flatland-benchmarks'
`docker-compose.yml`, the helm values (§1.4).
