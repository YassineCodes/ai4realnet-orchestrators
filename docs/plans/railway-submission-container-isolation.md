# Confine the railway submission containers in ai4realnet-orchestrators

> **Status:** plan of 2026-12-18, built the same day in `39b71bc`, rebased 2026-12-19 onto PR
> [#93](https://github.com/flatland-association/ai4realnet-orchestrators/pull/93) (head `790e20c`, on `main` `17dcb4b`
> with #88, #84 and #85) as `3c16042`; no conflict, all railway unit tests pass; S-5 and F-7 open (need Docker). Planned on
> `main` `80df02f`, next to the then open PR
> [#88](https://github.com/flatland-association/ai4realnet-orchestrators/pull/88) (merged 2026-12-18). Branch
> `railway-submission-isolation`, PR [#94](https://github.com/flatland-association/ai4realnet-orchestrators/pull/94)
> (stacked on #93); issue [#95](https://github.com/flatland-association/ai4realnet-orchestrators/issues/95). From an
> architecture review of 2026-12-17.
> Open questions: §9.1.
>
> **Why:** the railway KPIs PF-026, DF-016, NF-045, RS-058 and AF-051 run the submitted Docker image with the whole
> data and scenarios volumes and with network. A submission can read and change other submissions' trajectories and
> DF-016's baseline, change the scenarios all later submissions run on, and run without memory or time bounds.

## 1. Introduction and goals

*What the change is for: the requirements, the qualities that matter, who has a stake, and what it leaves out.*

### 1.1 Requirements overview (functional requirements)

*The issue's text and the numbered requirements the rest of the plan refers to.*

Issue [#95](https://github.com/flatland-association/ai4realnet-orchestrators/issues/95), "railway: the submission's
container sees every submission's data and the scenarios, with network and without limits", written after the plan
from its requirements. A trusted simulator is a follow-up (§1.4); untrusted images are Q-5.

Requirements:

- **REQ-1** The submission's container gets only its own run folder of the data volume, at the same path inside as
  today (so `--data-dir` stays). DF-016's submission run doesn't see `dla_baseline`.
- **REQ-2** The scenarios volume is mounted read-only.
- **REQ-3** The container runs with `--network none`, a non-root user, `--cap-drop ALL`, `--read-only` plus a tmpfs
  `/tmp`, `no-new-privileges` (kept), memory without extra swap, CPUs and a process limit.
- **REQ-4** A container that runs longer than its wall-clock timeout is killed, and the task fails with a message
  that names the timeout.
- **REQ-5** The upload skips symlinks and every path whose `resolve()` leaves the scenario's output folder.
- **REQ-6** `OAUTHLIB_INSECURE_TRANSPORT=1` is no longer passed to the submission's container.
- **REQ-7** The limits are settings with defaults, documented in `README.md`'s settings table.
- **REQ-8** AF-051's own `exec` gets the same confinement and keeps its `--cpus` from `KPI_AF_051_CPUS`.

### 1.2 Quality goals (non-functional requirements)

*The few qualities the design must reach, each with a concrete scenario.*

| ID | Priority | Quality goal | Scenario |
|---|---|---|---|
| NFR-1 | 1 | Confinement | A hostile image run as a PF-026 submission can't open a socket, can't list another submission's folder, can't write a scenario file, and is killed at its memory limit and at its timeout. |
| NFR-2 | 2 | Compatibility | Each image on the ai4realnet leaderboard (§4.2) writes the same trajectory for one scenario with and without the new options. |
| NFR-3 | 3 | Fair timing | AF-051 runs every submission with the same limits; the confinement adds the same overhead to every timed run. |

### 1.3 Stakeholders

*Who asks for the change, decides on it, reviews it or works with the result, and what they expect.*

| Role | Name | Expectations |
|---|---|---|
| Maintainer of ai4realnet-orchestrators | the user | Decided Q-1 to Q-7; reviews the PR. |
| Operator of the ai4realnet deployment | operations | Pins the release, sets the settings, rolls out; needs Docker ≥ 26 where named volumes are used (Q-3). |
| Submitters of railway images | leaderboard teams | Their images keep working, or the README says what they must change (Q-7). |

### 1.4 Follow-ups (not in this PR)

*What this PR leaves out, why, and where it goes later.*

| Follow-up | Why not in this PR | From | Findings | Issue |
|---|---|---|---|---|
| A trusted simulator: the submission only serves the policy (`act`), so it can't write its own trajectory. | A redesign of the submission interface (option 2 in #83). | §2.1 | - | - |
| An allow-list of trusted submission images, reusing #86's regex helpers. | Q-5 chose the README note for now. | Q-5 | - | - |
| One shared container helper for #88's evaluator and these runs. | Keeps this PR independent of #88's code; #88 is on `main` since 2026-12-18, so the helper can follow. | Q-2 | - | - |
| Bound the logged output of the submission's container. | `exec_with_logging` buffers all of it; #88 bounds its own. | §2.1 | - | - |
| Tell submitters about the container's constraints in the starter kit. | Another repo (`flatland-benchmarks-f3-starterkit`). | Q-7 | - | - |
| RS-058 reads its trajectory from `DATA_VOLUME` instead of `DATA_VOLUME_MOUNTPATH`. | A separate bug, on the orchestrator's side. | §3 | - | [#79](https://github.com/flatland-association/ai4realnet-orchestrators/issues/79) |
| Pin and roll out with the new settings. | Operations, outside this repo. | - | - | - |

## 2. Constraints

*What limits the design from outside: platform, organisation and conventions.*

| ID | Constraint | Kind | Explanation |
|---|---|---|---|
| C-1 | The local clone is flatland-benchmarks' nested `evaluation/ai4realnet_orchestrators`. | Organisational | It was on `42d442a` (not fetched) and holds local-only files (`ops/`, `run_local2.py`, …): rebase the branch on the fetched `main`, don't clean the clone. |
| C-2 | `DATA_VOLUME` and `SCENARIOS_VOLUME` are named Docker volumes or host directories. | Technical | flatland-benchmarks' `docker-compose.yml` (and so the integration test) sets named volumes (`${COMPOSE_PROJECT_NAME}_orchestrator-data`); a deployment can set host directories. A subfolder of a named volume can't be mounted with `-v <volume>/<subdir>`. |
| C-3 | The worker starts the submission's containers with the `docker` CLI, with `sudo` unless `SUDO=false`. | Technical | A worker on a host can run with rootless Docker and `SUDO=false`; in docker compose and the integration test it runs in a container with the host's Docker socket and `SUDO=true`. All `docker` calls keep the `SUDO` prefix. |
| C-4 | The railway integration test (`-m integration`, flatland-benchmarks' compose stack) and `pytest -s -m "not integration" ai4realnet_orchestrators/railway` stay green. | Conventions | CI on `ubuntu-22.04` runners. |
| C-5 | Unit tests use `mockito`, not `unittest.mock`. | Conventions | ai4realnet-orchestrators' `CLAUDE.md`. |
| C-6 | No Docker in the sandbox. | Technical | Tests that start containers run in CI or on the user's host. |
| C-7 | Public PR (Q-1). | Organisational | Public texts (issue, PR, commits) describe the hardening, not an exploit recipe, and name no infrastructure (hosts, paths, addresses). |

### 2.1 Limitations

*What the built code gets wrong or ignores, each with the TODO or issue that tracks it.*

- The submission still writes the trajectory it is scored on, so it can choose its punctuality and success rate,
  and AF-051's start-up runs can sleep. Follow-up "trusted
  simulator"; until then Q-5.
- The submission sees all scenarios, read-only. They are the public `Test_XX/Level_Y.pkl` files.
- The image chooses the container's user (never root, F-11): with rootful Docker, the files it writes into its run
  folder belong to that uid on the host until the closing `chmod`. The container still sees only its run folder and
  the scenarios. No TODO; with rootless Docker every uid maps to an unprivileged one.
- `exec_with_logging` keeps the container's whole output in memory. Follow-up "bound the logged output".
- `RAILWAY_ORCHESTRATOR_RUN_LOCAL=true` runs the policy in the orchestrator's process, unconfined (local testing only,
  as today).

The code keeps the same list as a comment at the settings in `abstract_test_runner_railway.py` (S-2).

### 2.2 Assumptions

Not checked in code; they hold by construction of the deployment and of FAB's task payload.

- Docker Engine ≥ 26.0 (API 1.45, `volume-subpath`) wherever `DATA_VOLUME` is a named volume (CI's integration
  test, docker compose).
- Where the worker runs rootless Docker with `SUDO=false`, the limits apply only with cgroup v2 and
  the systemd cgroup driver, else Docker ignores them silently; `--cpus` (also KPI-AF-051's) needs the `cpu`
  controller delegated ([rootless tips](https://docs.docker.com/engine/security/rootless/tips/)). Checked at rollout
  with `docker info` and the user slice's `cgroup.controllers`, not in code.
- In rootless Docker, files of the container's user (the image's, or 65534) belong on the host to a subordinate UID
  ([UID/GID mapping](https://docs.docker.com/engine/security/rootless/uid-gid-mapping/)); the closing `alpine`
  `chmod -R a=rwx` (container root = the worker's user) makes them readable and deletable for the worker (F-5).
- No run folder is a parent of another run's folder (Q-6), so no run can plant a symlink in a later run's path; the
  code checks it anyway before mounting (§4.3).
- `submission_id`, `test_id` and `scenario_id` are UUIDs from FAB and the runner's own tables, so `subdir` stays
  inside the volume.
- The orchestrator, `alpine:latest` (`mkdir`, `chmod`) and the DLA image are trusted; the `alpine` helpers keep the
  whole data volume.
- The `alpine` `chmod -R a=rwx` after the run doesn't follow symlinks the submission planted (busybox skips them
  while recursing). Checked by S-5.
- Submission images have `flatland-trajectory-generate-from-policy` and need neither network nor writes outside
  `--data-dir` and `/tmp` (checked in §4.2 for the leaderboard images; Q-7).

## 3. Context and scope (checked 2026-12-18 on `main` `80df02f`)

*The code on the base branch that the change works in, as it is before the change, and where the change stops.*

- `ai4realnet_orchestrators/railway/abstract_test_runner_railway.py`:
  - settings `DATA_VOLUME`, `SCENARIOS_VOLUME`, `SUDO`, `DATA_VOLUME_MOUNTPATH` (`/app/data`),
    `SCENARIOS_VOLUME_MOUNTPATH` (`/app/scenarios`), `RAILWAY_ORCHESTRATOR_RUN_LOCAL` (L12-19);
  - `AbtractTestRunnerRailway.exec(generate_policy_args, scenario_id, submission_id, subdir)` (L44-74): `mkdir -p`
    and `chmod -R a=rwx` of `<submission>/<test>/<scenario>` via `alpine:latest` with the whole `DATA_VOLUME` at
    `/vol`, `docker pull <submission image>`, then
    `docker run --rm -v DATA_VOLUME:DATA_VOLUME_MOUNTPATH -v SCENARIOS_VOLUME:SCENARIOS_VOLUME_MOUNTPATH --security-opt=no-new-privileges -e PYTHONUNBUFFERED=1 -e OAUTHLIB_INSECURE_TRANSPORT=1 <image> flatland-trajectory-generate-from-policy <args>`,
    then `chmod` again;
  - `upload_and_empty_local()` (L87-100): `rglob` over the scenario folder, uploads every non-directory entry;
    `ai4realnet_orchestrators/s3_utils.py:23` opens the path, following symlinks.
- Callers of `exec` and their `subdir` (relative to the data volume):
  - PF-026 `test_runner_kpi_pf_026_railway.py:33`: `<submission>/<test>/<scenario>`;
  - NF-045 `test_runner_kpi_nf_045_railway.py:39`, `:60`: `…/<scenario>/no_malfunction`, `…/with_malfunction`;
  - DF-016 `test_runner_kpi_df_016_railway.py:52-60`: the trusted DLA image (`DLA_DATA_URL`) into
    `…/<scenario>/dla_baseline`, then the submission into `…/<scenario>/submission`;
  - RS-058 `test_runner_kpi_rs_058_railway.py:25`, `:55-62`: `…/<scenario>/intervened`, `…/non_intervened`. It
    reads the trajectory back from `DATA_VOLUME` (`:28`, #79), not from the mount path.
- AF-051 `test_runner_kpi_af_051_railway.py`: its own `exec` (Docker branch L37-71), `--cpus` from
  `KPI_AF_051_CPUS` (default `4`); `time.perf_counter()` wraps only the `docker run` (up to `:66`). Per scenario
  start-up runs into `…/startup_<k>` (`:100`), full runs into `…` itself and `…/retry_<k>` (`:108`).
- `ai4realnet_orchestrators/fab_exec_utils.py:22` `exec_with_logging`: `Popen` + `communicate()` (`:27`) without
  timeout.
- Scenarios: `--env-path SCENARIOS_VOLUME_MOUNTPATH/Test_XX/Level_Y.pkl`, from each runner's `load_scenario_data`.
- Tests: `test_abstract_test_runner_railway.py` (`_record_exec_calls` stubs `exec` with mockito),
  `test_kpi_af_051_railway.py`.
- Neighbours:
  - PR #88's evaluator container (merged 2026-12-18) for KPI-DF-069 to RF-078 (`test_runner_robustness_resilience_kpi_069_077.py`):
    `_evaluator_docker_args` (`--network none`, `--read-only`, `--tmpfs /tmp:rw,nosuid,nodev,size=…`,
    `--cap-drop ALL`, `no-new-privileges`, `--user 65534:65534`, `--memory` = `--memory-swap`, `--cpus`,
    `--pids-limit 512`, `HOME=/tmp`, `MPLCONFIGDIR=/tmp`), `_docker_run` (timeout), `_kill_container`; settings
    `ROBUSTNESS_EVALUATOR_MEMORY` (`4g`), `_CPUS` (`2`), `_TIMEOUT` (`43200`), `_TMPFS_SIZE` (`1g`).
  - PR #86 (merged): `ROBUSTNESS_TRUSTED_SUBMISSION_DATA_URL_REGEX`, `parse_trusted_url_regex`,
    `is_trusted_submission_data_url`.
  - flatland-benchmarks' `docker-compose.yml`: `ai4realnet-orchestrator-railway-setup` makes both volumes
    `a+rwx`; the orchestrator mounts them and the Docker socket.

Scope: the change rewrites how the submission's container is started (`exec`, AF-051's `exec`), adds a timeout to
`exec_with_logging` and filters the upload. It only reads the runners' `subdir` and arguments, and changes the
trajectory layout on S3 only for AF-051's first full run (Q-6).

## 4. Solution strategy

*The fundamental choices and why, the rules the design follows, how it is verified, and the design of each part.*

| Quality goal | Scenario | Solution approach | Details |
|---|---|---|---|
| NFR-1 | Hostile image | One builder of the container's options for all five KPIs; mount only the run folder (bind or `volume-subpath`); timeout with `docker kill`. | §4.3, §4.4, Q-3 |
| NFR-2 | Leaderboard images | Same paths inside the container; tmpfs `/tmp` with `HOME` there, as #88; a compatibility run per image before the defaults are fixed. | §4.2, Q-4, Q-7 |
| NFR-3 | Fair timing | AF-051 uses the same builder with its own `--cpus`; the timeout wrapper is the same for every run. | §4.3 |

### 4.1 Design principles

*The rules the design follows, each with its decision, the concepts it reuses instead of building new ones, and what
is not new on purpose.*

- **DP-1 One place builds the submission container's options.** Both `exec` copies call it, so AF-051 can't drift
  from the others. (REQ-8)
- **DP-2 The submission sees only what it writes.** Its run folder read-write, the scenarios read-only, nothing
  else of the volumes; the trusted `alpine` helpers keep the whole volume. (REQ-1, REQ-2; Q-3)
- **DP-3 Same paths inside the container as today.** `--data-dir` and `--env-path` don't change, so the runners'
  arguments and the trajectory layout stay, except AF-051's first full run (Q-6).
- **DP-4 Follow #88's names and values,** under a `RAILWAY_SUBMISSION_*` family, without depending on #88. (Q-2)
- **DP-5 The orchestrator trusts nothing in the run folder** after the run: it uploads only regular files inside it.
  (REQ-5)

Reused concepts:

| Need | Reused concept | Instead of |
|---|---|---|
| Container options | #88's `_evaluator_docker_args` (options, `HOME=/tmp`, user `65534:65534` as the fallback of F-11, `--pids-limit 512`) | Own choices of flags and values |
| Settings | #88's `ROBUSTNESS_EVALUATOR_{MEMORY,CPUS,TIMEOUT,TMPFS_SIZE}` → `RAILWAY_SUBMISSION_*`; README's settings table | A config file |
| Timeout | `exec_with_logging` with a `timeout`, plus #88's `docker kill <name>` | A second process runner like #88's `_docker_run` |
| Writable run folder for a non-root user | The existing `chmod -R a=rwx` before and after the run | A `chown` to the user, or a user setting |
| Mount of one folder | Docker's `--mount type=bind` of the subfolder, or `type=volume,…,volume-subpath=`; the `-v` rule that an absolute path is a host directory | A fresh volume per run and a copy step |
| Stopgap for untrusted images (Q-5 b) | #86's `parse_trusted_url_regex`, `is_trusted_submission_data_url` | A new allow-list format |

Not new on purpose: the trajectory layout and S3 keys (but AF-051's first full run, Q-6), the runners' `generate_policy_args`, `SUDO`, the `alpine`
helpers, `KPI_AF_051_CPUS`, `RAILWAY_ORCHESTRATOR_RUN_LOCAL`.

### 4.2 Verification

*How each requirement and quality goal is shown to work: tests, CI checks, before and after screenshots.*

Screenshots: none, nothing visible. Docker-based tests run in CI or on the host (C-6).

| ID | Requirement | Test or check | Result | Screenshots |
|---|---|---|---|---|
| REQ-1 | Only the run folder | Unit: the `docker run` arguments per KPI (PF-026, NF-045, DF-016, RS-058, AF-051) mount only `<subdir>` at `DATA_VOLUME_MOUNTPATH/<subdir>` (bind for a host directory, `volume-subpath` for a volume) and no other data mount; AF-051's runs go into sibling folders `startup_<k>`, `full`; a run folder behind a symlink is refused; DF-016's submission run doesn't mount `dla_baseline`. Docker (S-5): another submission's folder is not visible. | - | - |
| REQ-2 | Scenarios read-only | Unit: the scenarios mount is `readonly`. Docker (S-5): writing a scenario fails. | - | - |
| REQ-3 | Container options | Unit: the options as in #88's `test_docker_args_isolate_the_container`. Docker (S-5): no network, not root. | - | - |
| REQ-4 | Timeout | Unit: `exec_with_logging` with a short timeout kills the process and raises; the runner calls `docker kill <name>` and fails with a message naming `RAILWAY_SUBMISSION_TIMEOUT`. | - | - |
| REQ-5 | Upload | Unit: symlinks (to a file outside, to one inside, to a folder outside, at the top) in the output folder are not uploaded, regular files are; the folder is emptied without touching the symlinks' targets. | - | - |
| REQ-6 | No `OAUTHLIB_INSECURE_TRANSPORT` | Unit: not in the arguments; integration test green. | - | - |
| REQ-7 | Settings | Unit: defaults and overrides read at import; README table. | - | - |
| REQ-8 | AF-051 | Unit: AF-051's arguments have the same options and `--cpus=KPI_AF_051_CPUS`. | - | - |
| NFR-1 | Confinement | S-5's hostile image (optional, needs Docker), as #88's `test_robustness_evaluator_container.py`. | - | - |
| NFR-2 | Compatibility | By hand on the host: each leaderboard image once on one scenario, with and without the options, trajectories compared: `ghcr.io/janick96733/snoopy-fab:v2-snoopy-ppo`, `ghcr.io/mariuscaptari/flatland-mat:it-enc_s1-avg`, `ghcr.io/enliteai-maze/flatland-benchmarks-f3-starterkit:maze-xg-boost-v2`, `ghcr.io/flatland-association/flatland-baselines-random:v4.3.0-py3.12`, `DLA_DATA_URL`. Also measures the peak memory for Q-4. | - | - |
| NFR-3 | Fair timing | Review: AF-051's timed call differs from the others only in `--cpus`. | - | - |

### 4.3 Container options and mounts (REQ-1, REQ-2, REQ-3, REQ-6, REQ-7, REQ-8; Q-2, Q-3, Q-4)

- `AbtractTestRunnerRailway._submission_docker_args(container_name, subdir, cpus=None)` returns the `docker run`
  options without `sudo`, image and command, and fails without `DATA_VOLUME`/`SCENARIOS_VOLUME`:
  - `--rm --name <container_name>`, the name `railway-submission-<uuid4>` per run;
  - the run folder, read-write at the same path as today: for a host directory (absolute `DATA_VOLUME`, as
    `docker run -v` decides) `--mount type=bind,src=<DATA_VOLUME>/<subdir>,dst=<DATA_VOLUME_MOUNTPATH>/<subdir>`,
    for a named volume `--mount type=volume,src=<DATA_VOLUME>,dst=<DATA_VOLUME_MOUNTPATH>/<subdir>,volume-subpath=<subdir>`;
  - the scenarios, `--mount type=bind|volume,src=<SCENARIOS_VOLUME>,dst=<SCENARIOS_VOLUME_MOUNTPATH>,readonly`;
  - `--network none --read-only --tmpfs /tmp:rw,nosuid,nodev,size=<RAILWAY_SUBMISSION_TMPFS_SIZE> --cap-drop ALL --security-opt no-new-privileges --user <the image's USER, 65534:65534 if none or root (F-11)> --memory <M> --memory-swap <M> --cpus <cpus> --pids-limit 512`;
  - `-e HOME=/tmp -e MPLCONFIGDIR=/tmp -e PYTHONUNBUFFERED=1`; no `OAUTHLIB_INSECURE_TRANSPORT`.
- `_run_submission_container(generate_policy_args, subdir, cpus=None)` runs the image with these options (§4.4).
  The base `exec` calls it, times it into `_last_simulation_time` (the container run alone) and passes the class
  attribute `submission_cpus` (`None`: `RAILWAY_SUBMISSION_CPUS`); AF-051 sets it to `KPI_AF_051_CPUS` and keeps
  only its in-process branch (F-9). DF-016's DLA run goes through the same `exec` and gets the same options (one code
  path; the DLA image is checked in §4.2, F-7). The closing `alpine chmod` runs in a `finally`, also after a failed
  or killed run (F-5).
- Before the run it refuses a run folder whose path, seen from the orchestrator at `DATA_VOLUME_MOUNTPATH`, contains
  a symlink, or doesn't exist there (`resolve(strict=True)`, F-2): Docker follows symlinks in a bind source and
  would mount another folder. Since Q-6 no run writes into a parent of another's folder, so this is a second line of
  defence.
- New settings (README table): `RAILWAY_SUBMISSION_MEMORY`, `RAILWAY_SUBMISSION_CPUS`, `RAILWAY_SUBMISSION_TIMEOUT`,
  `RAILWAY_SUBMISSION_TMPFS_SIZE`; defaults per Q-4, an empty value gives the default, and the timeout must be a
  positive integer (`parse_submission_timeout`, F-3). User and process limit are constants, as in #88.
- The `mkdir` before the run creates `subdir`, which both mounts need to exist.

### 4.4 Timeout (REQ-4)

- `exec_with_logging(exec_args, …, timeout=None, on_timeout=None)`: on `subprocess.TimeoutExpired` it calls
  `on_timeout` first, then kills the process, collects its output for at most `DRAIN_SECONDS` (10 s), logs it and
  re-raises. Callers without `timeout` behave as today. The order matters with `SUDO=true`: the kill reaches only
  `sudo`, and the `docker` client it started holds the output pipe until the container has stopped (F-1, F-4). The
  call tree and the timing table are in `_run_submission_container`'s docstring.
- `_run_submission_container` passes `RAILWAY_SUBMISSION_TIMEOUT` and, as `on_timeout`,
  `docker kill <container_name>` (errors only logged, at most 60 s, as #88's `_kill_container`); it raises
  `RuntimeError("The submission's container ran longer than RAILWAY_SUBMISSION_TIMEOUT (<n> s) and was killed.")`.
  `Orchestrator.run` turns it into a `FAILURE` status, as any failed scenario today.

### 4.5 Upload (REQ-5)

`upload_and_empty_local` uploads, as today, everything below the scenario's output folder
`<submission>/<test>/<scenario>` (all its runs' folders), but now `f` only if it is no symlink, a regular file and
`f.resolve()` stays inside the folder; it logs a warning per skipped entry. Emptying the folder afterwards removes
symlinks and files at its top with `unlink` instead of `shutil.rmtree`, which raised on them and failed the task.

## 5. Building block view

*The components the change adds or changes: an overview, why the system is split this way, what each is responsible
for, the important interfaces, and the planned data model.*

### 5.1 Railway orchestrator and the submission's container

*One white box: its building blocks, why it is split this way, and the interfaces between them.*

```mermaid
flowchart LR
  subgraph orch["Railway orchestrator container"]
    R["KPI runners PF-026, NF-045, DF-016, RS-058"]
    AF["AF-051 runner"]
    A["AbtractTestRunnerRailway"]
    X["exec_with_logging"]
  end
  H["alpine helpers mkdir, chmod"]
  S["Submission container"]
  DV[("DATA_VOLUME")]
  SV[("SCENARIOS_VOLUME")]
  S3[("S3")]
  R --> A
  AF --> A
  A --> X
  X --> H
  X --> S
  H -- "whole volume" --> DV
  S -- "run folder only, read-write" --> DV
  S -- "read-only" --> SV
  A -- "regular files only" --> S3
  style A fill:#fff3bf,stroke:#e67700,stroke-width:2px,stroke-dasharray:4 2,color:#000
  style AF fill:#fff3bf,stroke:#e67700,stroke-width:2px,stroke-dasharray:4 2,color:#000
  style X fill:#fff3bf,stroke:#e67700,stroke-width:2px,stroke-dasharray:4 2,color:#000
  style S fill:#fff3bf,stroke:#e67700,stroke-width:2px,stroke-dasharray:4 2,color:#000
  style R fill:#f1f3f5,stroke:#868e96,color:#000
  style H fill:#f1f3f5,stroke:#868e96,color:#000
```

Notation: [flowchart in Mermaid](https://mermaid.js.org/syntax/flowchart.html); yellow dashed = 🟨 modified, grey =
⬜ unchanged; cylinders are Docker volumes and S3.

**Motivation:** the options are built in the base class (DP-1), the timeout sits in the one process runner all
`docker` calls already use (§4.4), and the trusted helpers keep their access (DP-2).

**Contained building blocks:**

| Component | Responsibility | Change |
|---|---|---|
| `AbtractTestRunnerRailway` | Starts a submission's run of one scenario and uploads what it wrote. Not for computing the KPI, which stays in each runner. | 🟨 modified: the submission's container sees only its run folder and read-only scenarios, without network, as non-root and within limits; symlinks are not uploaded. |
| `TestRunner_KPI_AF_051_Railway` | Times a submission's runs for AF-051. Not for limits of its own beyond `--cpus`. | 🟨 modified: its timed runs are confined like the others. |
| `exec_with_logging` | Runs a command and logs its output. Not for knowing what the command is. | 🟨 modified: can stop a command after a timeout. |
| Submission container | Runs the submitted policy on one scenario and writes the trajectory. Not trusted with anything else. | 🟨 modified: killed at its timeout; can't reach the network or other runs. |
| KPI runners PF-026, NF-045, DF-016, RS-058 | Compute their KPI from the trajectories. | ⬜ unchanged |

**Important interfaces:** `exec_with_logging(…, timeout=None)` (new optional argument); the `docker run` options
(§4.3); the README settings (§7).

## 6. Runtime view

*How the components work together at runtime: the flows and modes the change adds or changes, when it changes behaviour.*

### 6.1 One run of a submission (REQ-1 to REQ-5)

*One flow or mode, as a sequence or state diagram.*

```mermaid
sequenceDiagram
  participant Runner as KPI runner
  participant Base as AbtractTestRunnerRailway
  participant Docker as Docker daemon
  participant Sub as Submission container
  participant S3 as S3
  Runner->>Base: exec with policy arguments and subdir
  Base->>Docker: alpine mkdir and chmod of the output folder
  Base->>Docker: pull the submission image
  Base->>Docker: run with only the run folder, read-only scenarios, no network, limits and a name
  Docker->>Sub: start as the image's user, never root
  alt finishes in time
    Sub-->>Base: exit code and output
  else runs longer than RAILWAY_SUBMISSION_TIMEOUT
    Base->>Docker: kill the named container
    Base-->>Runner: error naming the timeout
  end
  Base->>Docker: alpine chmod of the output folder
  Runner->>Base: upload and empty the output folder
  Base->>S3: regular files inside the folder only
```

Notation: [sequence diagram in Mermaid](https://mermaid.js.org/syntax/sequenceDiagram.html).

## 7. Deployment view

*Where the components run and how they are delivered, when the change touches it.*

- New settings of the railway orchestrator: `RAILWAY_SUBMISSION_MEMORY`, `RAILWAY_SUBMISSION_CPUS`,
  `RAILWAY_SUBMISSION_TIMEOUT`, `RAILWAY_SUBMISSION_TMPFS_SIZE` (defaults Q-4).
- The host's Docker Engine must be ≥ 26.0 (Q-3); CI's `ubuntu-22.04` runners are checked in S-1.
- Rollout: follow-up (§1.4).

## 8. Crosscutting concepts

*What the change introduces that other code will follow, and what it changes for existing callers.*

### 8.1 New patterns

*What is new compared with the base branch.*

Compared with `main` `80df02f`. What is reused, and what is not new on purpose, is in §4.1.

| ID | New | Defined in |
|---|---|---|
| PAT-1 | Mount only the run folder: a bind mount of a host directory's subfolder, or `volume-subpath` of a named volume; a run folder behind a symlink is refused. | §4.3, Q-3 |
| PAT-2 | A timeout in `exec_with_logging`, with `docker kill` of the named container by the caller. | §4.4 |
| PAT-3 | The upload trusts only regular files inside the output folder. | §4.5 |

### 8.2 Breaking changes

*What breaks for whom, and the migration path.*

None for callers of the Python code: `exec_with_logging` gets an optional argument, `exec` keeps its signature.

For deployments and submitters:
- **Docker Engine < 26** with a named `DATA_VOLUME`: `--mount …,volume-subpath=` fails. Migration: upgrade, or use a
  host directory (Q-3).
- **Submission images** that need network, root, or write outside `--data-dir` and `/tmp` fail. Migration: the
  compatibility check (§4.2) before the defaults are fixed; the README says what images must do (S-6, Q-7).
- **Runs longer than `RAILWAY_SUBMISSION_TIMEOUT`** or larger than `RAILWAY_SUBMISSION_MEMORY` now fail. Migration:
  defaults above the largest measured run (Q-4), settable per deployment.
- **AF-051's first full run** writes into `<scenario>/full` instead of `<scenario>` (Q-6): its trajectory moves on S3
  from `…/<scenario>/` to `…/<scenario>/full/`. Nothing in this repo reads it back from S3; readers elsewhere that
  look for it by path need the new folder. Older submissions keep the old layout.

## 9. Decisions

*The decisions behind the plan: the questions still open, the decisions taken, and how each review finding was settled.*

### 9.1 Open questions

*Choices not made yet, each with its options and a proposal.*

✅ ~~**(Q-1) How is the hole disclosed?**~~ **Decided 2026-12-18:** a branch and a public PR directly, no advisory
and no separate issue. The PR text describes the hardening, not an exploit (C-7).

✅ ~~**(Q-2) Reuse #88's code how?**~~ **Decided 2026-12-18:** copy its pattern into `AbtractTestRunnerRailway` with
`RAILWAY_SUBMISSION_*` names now; factor a shared helper once both are on `main` (follow-up). Not taken: basing this
PR on #88 (couples the reviews), waiting for #88.

✅ ~~**(Q-3) How is only the run folder mounted?**~~ **Decided 2026-12-18, revisited the same day:** as `docker run -v`
reads its source: an absolute `DATA_VOLUME` is a host directory, mounted as
`--mount type=bind,src=<DATA_VOLUME>/<subdir>,…` (any Docker); a volume name gets
`--mount type=volume,src=<DATA_VOLUME>,…,volume-subpath=<subdir>` (Docker Engine ≥ 26.0). The scenarios likewise,
`readonly`. First decided as `volume-subpath` only, on the premise that `DATA_VOLUME` is always a named volume; a
deployment can use host directories, docker compose and the integration test use named volumes. Not taken: a
fresh volume per run copied back by `alpine` (more steps).

✅ ~~**(Q-4) Which defaults?**~~ **Decided 2026-12-18:** the values are the operator's, set per deployment at rollout;
the code ships generous defaults so an unset deployment is still bounded, and the README documents the settings:
`RAILWAY_SUBMISSION_MEMORY` `6g` (above the measured peak of the leaderboard's submissions; #88's `4g` is too low here), `RAILWAY_SUBMISSION_TIMEOUT`
`14400` (4 h; longest scenario 2 h 25 min), `RAILWAY_SUBMISSION_CPUS` `4` (as `KPI_AF_051_CPUS`),
`RAILWAY_SUBMISSION_TMPFS_SIZE` `1g`; the fallback user `65534:65534` and `--pids-limit 512` constants, as in #88. Not taken:
unset means no limit (a forgotten setting leaves the run unbounded).

✅ ~~**(Q-5) Untrusted images until the trusted simulator?**~~ **Decided 2026-12-18:** a README note
that railway submission images must come from trusted submitters; an image allow-list with #86's helpers is a
follow-up.

✅ ~~**(Q-6) AF-051's first full run writes into the scenario's output folder itself**~~ **Decided 2026-12-18:** it
writes into `<submission>/<test>/<scenario>/full`, a sibling of `startup_<k>` and `retry_<k>`, so every run's mount
holds only that run's output. Before, its mount included the same submission's `startup_<k>` outputs and was the
parent of its later `retry_<k>` folders (a symlink planted as `retry_1` would have made Docker mount another folder).
Not taken: keeping the layout with only the symlink check (§4.3), which stays as a second line of defence. The first
full run's trajectory moves on S3 (§8.2).

✅ ~~**(Q-7) What if an image needs network or more writable paths?**~~ **Decided 2026-12-18:** no escape hatch; the
README says what an image must do and the submitter fixes the image. Revisit only if the compatibility check (§4.2)
finds a leaderboard image that needs more.

### 9.2 Decision log

*Every decision by date, with why it was taken and what follows from it.*

| Date | Decision | Why | Consequences |
|---|---|---|---|
| 2026-12-18 | ✅ The trusted simulator is out of scope. | A redesign of the submission interface; the confinement is small and independent of it. | Follow-up; §2.1 keeps its limitations. |
| 2026-12-18 | ✅ Q-1: a branch and a public PR, no advisory. | The user's choice. | C-7 still holds for the PR text. |
| 2026-12-18 | ~~✅ Q-3: `volume-subpath`.~~ Replaced the same day (below). | One option, no copy step. | - |
| 2026-12-18 | ✅ Q-2: copy #88's pattern, shared helper later. | Independent of #88; the shared part is an option list. | Follow-up "shared container helper". |
| 2026-12-18 | ✅ Q-3 revisited: bind mount for a host directory, `volume-subpath` for a named volume. | A deployment's `DATA_VOLUME` can be a host directory, where `volume-subpath` doesn't apply. | Docker ≥ 26 only where named volumes are used (README). |
| 2026-12-18 | ✅ Q-4: generous defaults in code, values set by the operator. | An unset deployment stays bounded; sizing is a rollout decision. | README documents the settings. |
| 2026-12-18 | ✅ Q-5: README note on trusted submitters. | A stopgap until the trusted simulator; an allow-list would reject today's images. | Follow-up "allow-list". |
| 2026-12-18 | ✅ Q-6: AF-051's first full run into `…/full`. | Every run sees only its own output. | AF-051's S3 paths change (§8.2); the symlink check stays as a second line of defence. |
| 2026-12-18 | ✅ Q-7: no escape hatch. | Keeps the confinement uniform. | README lists what images must do. |
| 2026-12-19 | ✅ F-11: the container runs as the image's own `USER`, as `65534:65534` only when the image names none or root (user or group `0`/`root`). | A smoke run of the leaderboard images: every image built from the starter kit runs as `conda` from `/home/conda` (mode 700) and failed at once as `nobody` (exit 126), while the baselines' own images ran. Not taken: requiring partners to rebuild (published submissions could not be evaluated again). | One `docker image inspect` per run, after the pull; S-7. The other restrictions stay; the run folder stays writable for any user (`chmod a=rwx`). Q-7 stands: no setting to switch the confinement off. |

### 9.3 Code Review Findings

*Findings from code reviews, PR comments and TODOs, with their status and the commits that fix them.*

PR [#94](https://github.com/flatland-association/ai4realnet-orchestrators/pull/94). F-11 comes from a smoke run of the leaderboard images on
2026-12-19, at `de9a883`. Code review findings (F-1–F-10) were added on 2026-12-18, at
`42d442a` plus the uncommitted changes of S-1 to S-4 and S-6; their line numbers refer to that working tree. Sources:
`/flatland-association:custom-code-review` and the built-in `/code-review` (medium), merged.

| Fixed | ID | Source | Category | Severity | Finding | Commit message |
|---|---|---|---|---|---|---|
| ✅ | F-1 | code review | bug | high | `ai4realnet_orchestrators/fab_exec_utils.py:35-36`, `ai4realnet_orchestrators/railway/test_railway_submission_container.py:205`: with the default `SUDO=true`, `proc.kill()` kills only `sudo`; the `docker run` client it forked keeps the output pipe open, so the second `proc.communicate()` waits until the container ends by itself and `docker kill` is never reached: a hanging submission hangs the task. Reproduced: a 1 s timeout on `sh -c "sleep 20"` returned after 20 s. The test runs `sleep` directly, without a grandchild. Not hit with `SUDO=false`, hit with the default `SUDO=true` (the integration test). Fix: `exec_with_logging(…, on_timeout=…)` calls the caller's `docker kill` first, then kills the process and drains its output for at most `DRAIN_SECONDS`, logging it (also F-4); test with a pipe-holding grandchild. Fixed in 3c16042: `on_timeout` kills the container first, then the process; output drained for at most `DRAIN_SECONDS`; tests with a pipe-holding grandchild. | fix(railway): stop a timed-out submission's container also when docker runs under sudo. |
| ✅ | F-2 | code review | security | medium | `ai4realnet_orchestrators/railway/abstract_test_runner_railway.py:132-133`: the symlink check uses `resolve()` without `strict=True`; if the run folder doesn't exist in the orchestrator's view (data volume not mounted at `DATA_VOLUME_MOUNTPATH`), it returns the path unchanged and the check passes silently. Fix: `resolve(strict=True)`, failing when the folder `mkdir -p` made is missing. Fixed in 3c16042: `resolve(strict=True)`, test `test_missing_run_folder_is_not_mounted`. | fix(railway): fail when the run folder to mount is missing in the orchestrator. |
| ✅ | F-3 | code review | robustness | low | `ai4realnet_orchestrators/railway/abstract_test_runner_railway.py:30-33`, `README.md:207`: `RAILWAY_SUBMISSION_TIMEOUT=0` or negative kills every run at once; an empty value crashes the worker with a bare `ValueError` (`SNAPSHOT_INTERVAL` takes empty as default); empty `MEMORY`/`CPUS`/`TMPFS_SIZE` give `--memory ''`, rejected only at run time. Fix: parse like `parse_snapshot_interval` (empty = default, timeout > 0), document. Fixed in 3c16042: `parse_submission_timeout`, empty settings give their defaults, README. | fix(railway): treat empty submission container settings as their defaults and require a positive timeout. |
| ✅ | F-4 | code review | robustness | low | `ai4realnet_orchestrators/fab_exec_utils.py:35-36`, `ai4realnet_orchestrators/railway/abstract_test_runner_railway.py:141`: on a timeout the container's output so far is dropped, so the operator can't see where the policy stalled. Fix: log what was read before re-raising (together with F-1). Fixed in 3c16042, with F-1: the drained output is logged. | fix(railway): log a timed-out container's output. |
| ✅ | F-5 | code review | robustness | medium | `ai4realnet_orchestrators/railway/abstract_test_runner_railway.py:75`, `ai4realnet_orchestrators/railway/test_runner_kpi_af_051_railway.py:57`: when the container fails or times out, the closing `chmod -R a=rwx` is skipped, leaving files of uid 65534 in the output folder. With rootless Docker they belong to a subordinate UID on the host, which the worker's user can't delete, so leftovers pile up on the data volume. Fix: the closing `chmod` in a `finally`. On `main` a failed run skipped it as well; the timeout and the non-root user make it worse. Fixed in 3c16042: the closing `chmod` in a `finally`, test for a failed and a killed run. | fix(railway): open a run's output folder to the orchestrator also after a failed run. |
| ✅ | F-6 | code review | docs | low | `ai4realnet_orchestrators/railway/test_runner_kpi_af_051_railway.py:97`, `README.md:217`: AF-051's first full run moves on S3 from `…/<scenario>/` to `…/<scenario>/full/` (Q-6); only the plan says so. Fix: one README sentence on AF-051's run folders, and the commit body. Fixed in 3c16042: README lists every KPI's run folders. | docs(railway): describe KPI-AF-051's run folders. |
|  | F-7 | code review | test-coverage | low | `ai4realnet_orchestrators/railway/abstract_test_runner_railway.py:121`, `ai4realnet_orchestrators/railway/test_runner_kpi_df_016_railway.py:55`: the DLA baseline image of DF-016 and thread-heavy policies run under user 65534, a read-only root and `--pids-limit 512` (threads count) untested; a baseline that needs root fails every DF-016 submission. Fix: the §4.2 compatibility run includes `DLA_DATA_URL`; the integration test covers the integration image. Open: needs Docker, on the user's host. | test(railway): run the DLA baseline image under the submission container's limits. |
| ✅ | F-8 | code review | type-hints | low | `ai4realnet_orchestrators/railway/abstract_test_runner_railway.py:91,128`: `cpus: str = None` instead of `Optional[str]`. Fixed in 3c16042. | style(railway): type the optional CPU budget as Optional[str]. |
| ✅ | F-9 | code review | design | low | `ai4realnet_orchestrators/railway/test_runner_kpi_af_051_railway.py:37-58`: AF-051's `exec` repeats the base `exec`'s `mkdir`, `chmod`, `pull`, `chmod` only to time the run. Fix: the base `exec` times `_run_submission_container` into `_last_simulation_time` and takes `cpus`; AF-051 drops its Docker branch. Fixed in 3c16042: the base `exec` times the container run and takes `submission_cpus`; AF-051 keeps only its in-process branch; test `test_af_051_times_only_the_container_run`. | refactor(railway): time the submission's run in the base runner instead of AF-051's copy of exec. |
| ✅ | F-10 | code review | bug | low | `ai4realnet_orchestrators/fab_exec_utils.py:44-48`: if `Popen` fails (`sudo` or `docker` missing), the `except` reads unassigned `stdout`/`stderr` and raises `UnboundLocalError`, hiding the cause. On `main` it failed as well. Fix: `stdout = stderr = None` before the `try`. Fixed in 3c16042: `stdout = stderr = None` before the `try`, test `test_exec_with_logging_reports_a_command_that_cannot_start`. | fix(railway): report a command that cannot be started instead of an UnboundLocalError. |
| ✅ | F-11 | smoke run | bug | high | `ai4realnet_orchestrators/railway/abstract_test_runner_railway.py:156` (`--user 65534:65534`), `README.md:238`: the images built from `flatland-benchmarks-f3-starterkit` (`FROM flatland-baselines:v4.2.4`) run as `conda` from `/home/conda`, which other users can't enter, so as `nobody` every run fails within a second with `bash: entrypoint_generic.sh: Permission denied` (exit 126), before the policy starts. Partners would have to rebuild their images. Fix: `--user` is the image's own `USER`, `65534:65534` only when it is empty or root (`submission_user`, `_image_user`). Fixed in 2c9daf2. | fix(railway): run the submission's container as the image's own non-root user. |

## 10. Glossary

*The domain and technical words the plan uses, with their code symbols.*

- **Run folder** (`subdir`): the folder one `exec` writes, relative to the data volume, e.g.
  `<submission>/<test>/<scenario>/submission`. Not the output folder, which can hold several run folders.
- **Output folder** of a scenario: `<submission>/<test>/<scenario>` on the data volume, what `upload_and_empty_local`
  uploads and empties. Not the scenarios volume, which holds the inputs.
- **Data volume** (`DATA_VOLUME`, mounted at `DATA_VOLUME_MOUNTPATH`): the named Docker volume or host directory with all runs'
  trajectories. Not S3, where they are uploaded.
- **Scenarios volume** (`SCENARIOS_VOLUME`): the named Docker volume or host directory with the `Test_XX/Level_Y.pkl`
  environments.
- **Submission container**: the container started from the submitted image (`submission_data_url`), running
  `flatland-trajectory-generate-from-policy`. Not #88's evaluator container, which runs this repo's own image.

## 11. Execution plan and status

*The commits that build the change, in order, and which of them are done: the source of the PR's status.*

### 11.1 Steps

*One row per commit: what it does, the findings it fixes, its message, and its SHAs once committed.*

| ID | Findings | Step | Category | Severity | Commit message | Commit(s) | Needs | Blocked by |
|---|---|---|---|---|---|---|---|---|
| ✅ S-1 | - | `_submission_docker_args` with the mounts of §4.3 in both `exec` copies; tests per KPI, DF-016 without `dla_baseline`. | security | important | `fix(railway): give the submission's container only its run folder and read-only scenarios.` | 3c16042 | - | - |
| ✅ S-2 | - | The options and settings of §4.3, without `OAUTHLIB_INSECURE_TRANSPORT`; README settings table; limitations comment (§2.1). | security | important | `fix(railway): run the submission's container without network, as non-root, read-only and within limits.` | 3c16042 | S-1 | - |
| ✅ S-3 | - | Timeout of §4.4 in `exec_with_logging` and both `exec` copies; tests. | security | important | `fix(railway): kill a submission's container that runs longer than RAILWAY_SUBMISSION_TIMEOUT.` | 3c16042 | S-2 | - |
| ✅ S-4 | - | Upload filter of §4.5; tests with symlinks. | security | important | `fix(railway): upload only regular files inside the scenario's output folder.` | 3c16042 | - | - |
| 💡 S-5 | F-7 | Optional Docker test with a hostile image (network, other folders, scenarios, root, symlink after `chmod`), skipped without Docker, as #88; and the DLA baseline image under the same limits (F-7). | test-coverage | nit | `test(railway): check that a hostile submission image stays confined.` |  | S-3 | - |
| ✅ S-6 | - | README: what a railway submission image must do (no network, writes only `--data-dir` and `/tmp`, non-root), and Q-5's note or allow-list. | docs | important | `docs(railway): describe the constraints of the submission's container.` | 3c16042 | S-2 | - |
| ✅ S-7 | F-11 | `--user` from the image's `USER` (`docker image inspect` after the pull, before AF-051's timer), `65534:65534` when none or root; unit tests; Docker tests (skipped without Docker): an image with a mode-700 home runs as its user and fails as `nobody`, images with no user or root run as `65534`; README. | security | important | `fix(railway): run the submission's container as the image's own non-root user.` | 2c9daf2 | S-2 | - |

## 12. Change inventory

*Every file the change adds, modifies, renames or removes, and what stays unchanged on purpose.*

### 12.1 New files

*The files the change adds, and what each adds.*

| File | Adds |
|---|---|
| `ai4realnet_orchestrators/railway/test_railway_submission_container.py` | Unit tests of S-1 to S-4: the `docker run` arguments per KPI for named volumes and host directories, DF-016's mounts, the symlink check, `sudo`, the timeout and kill, `exec_with_logging`'s timeout, the upload filter; the container's user (S-7: `submission_user`, the `docker image inspect` call, and with Docker small alpine images for a private home and for root); later S-5's Docker test, as #88's `test_robustness_evaluator_container.py`. |

### 12.2 Modified files

*The files the change modifies, and what changes in each.*

| File | Changes |
|---|---|
| `ai4realnet_orchestrators/railway/abstract_test_runner_railway.py` | `SUDO`'s comment (sudo, `docker` group, rootless Docker), `parse_submission_timeout`, `submission_cpus`, `RAILWAY_SUBMISSION_*` settings, `_submission_docker_args` (with `user`), `exec` (options, name, timeout, `docker kill`), `submission_user` and `_image_user` (S-7), `upload_and_empty_local` (filter). |
| `ai4realnet_orchestrators/railway/test_runner_kpi_af_051_railway.py` | `submission_cpus = CPUS`; `exec` keeps only its in-process branch and leaves the Docker runs to the base class (F-9), dropping its own `DATA_VOLUME`, `SCENARIOS_VOLUME`, `SUDO`; the first full run writes into `…/full` (Q-6). |
| `ai4realnet_orchestrators/railway/test_kpi_af_051_railway.py` | The first full run's trajectory is read from `…/full`. |
| `ai4realnet_orchestrators/fab_exec_utils.py` | `exec_with_logging(…, timeout=None, on_timeout=None)`, `DRAIN_SECONDS`; `stdout`/`stderr` set before the `try` (F-10). |
| `README.md` | Settings table; the submission container's constraints (S-6). |

Unchanged on purpose: the KPI runners PF-026, NF-045, DF-016, RS-058 (their `subdir` and arguments), `s3_utils.py`,
the existing `test_abstract_test_runner_railway.py` (stubs `exec`, still passes),
flatland-benchmarks' `docker-compose.yml`, the S3 layout of the other KPIs.
