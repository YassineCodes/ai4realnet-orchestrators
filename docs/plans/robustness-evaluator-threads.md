# Give the robustness evaluator container as many threads as CPUs (#92)

> **Status:** plan of 2026-12-19, built the same day in `b59cceb` and `fa85781`; the speed check (NFR-1) needs Docker. Based on `main` `17dcb4b` (#88, the evaluator container, merged
> 2026-12-18). Issue [#92](https://github.com/flatland-association/ai4realnet-orchestrators/issues/92)
> ("railway: the robustness evaluator container starts one torch thread per host core and runs about 70 times slower
> than in-process", chenkins). Branch `92-evaluator-threads`, PR
> [#93](https://github.com/flatland-association/ai4realnet-orchestrators/pull/93). No open question (Q-1 decided 2026-12-19).
>
> **Why:** since #88 a robustness/resilience evaluation (KPI-DF-069 to KPI-RF-078) takes about 1.5 h instead of
> 90 s. torch sizes its thread pool by the host's cores, not by the container's CPU limit, so 8 threads share 2 CPUs
> and are throttled in almost every period.

## 1. Introduction and goals

*What the change is for: the requirements, the qualities that matter, who has a stake, and what it leaves out.*

### 1.1 Requirements overview (functional requirements)

*The issue's text and the numbered requirements the rest of the plan refers to.*

> `_evaluator_docker_args` […] limits the container to `--cpus ROBUSTNESS_EVALUATOR_CPUS` (default 2) and, on purpose,
> passes no environment from the orchestrator, so no `OMP_NUM_THREADS`. torch then sizes its thread pools by the
> host's cores, not by the CPU quota. […] Give the container a thread count that matches its CPU limit, in
> `_evaluator_docker_args`, next to `--cpus` […]. It's a fixed number derived from a setting, so it keeps "nothing
> from the orchestrator's environment". A check in `test_docker_args_isolate_the_container` […] would keep it.

Requirements:

- **REQ-1** The evaluator container runs as many compute threads as its CPU limit allows: `floor(ROBUSTNESS_EVALUATOR_CPUS)`,
  at least 1.
- **REQ-2** The container still gets no environment from the orchestrator: the thread count is a fixed entry derived
  from the setting (#88's DP-2).
- **REQ-3** A test keeps the thread count in the container's arguments.

### 1.2 Quality goals (non-functional requirements)

*The few qualities the design must reach, each with a concrete scenario.*

| ID | Priority | Quality goal | Scenario |
|---|---|---|---|
| NFR-1 | 1 | Performance | One evaluation of the calibration agent (`do-nothing`, 50 episodes) in the container takes about as long as in-process (`ROBUSTNESS_EVALUATE_IN_PROCESS=true`), instead of about 70 times longer. |

### 1.3 Stakeholders

*Who asks for the change, decides on it, reviews it or works with the result, and what they expect.*

| Role | Name | Expectations |
|---|---|---|
| Maintainer, issue author | chenkins | Decides Q-1, reviews the PR. |
| Operator of the ai4realnet VM | infrastructure | Evaluations finish in their time budget with the existing `ROBUSTNESS_EVALUATOR_CPUS`. |

### 1.4 Follow-ups (not in this PR)

*What this PR leaves out, why, and where it goes later.*

| Follow-up | Why not in this PR | From | Findings | Issue |
|---|---|---|---|---|
| Change the default `ROBUSTNESS_EVALUATOR_CPUS` (the issue suggests `1`). | An operator's sizing choice; measure with this fix first. | #92 | - | - |
| KPI-AF-051's timed submission container also gets `--cpus` (`KPI_AF_051_CPUS`) without a thread count. | Changing it changes AF-051's measured times, so its KPI values; needs its own decision. | §3 | - | - |

## 2. Constraints

*What limits the design from outside: platform, organisation and conventions.*

| ID | Constraint | Kind | Explanation |
|---|---|---|---|
| C-1 | No environment from the orchestrator reaches the container. | Conventions | #88's DP-2 (`docs/plans/robustness-evaluator-container.md`); `test_docker_args_isolate_the_container` asserts the exact `-e` list. |
| C-2 | Unit tests use `mockito`; the Docker-based tests skip without Docker. | Conventions | `CLAUDE.md`; no Docker in the sandbox, so the speed check (NFR-1) runs on the user's host. |

### 2.1 Limitations

*What the built code gets wrong or ignores, each with the TODO or issue that tracks it.*

- torch's inter-op pool keeps one thread per host core: `OMP_NUM_THREADS` sets only the intra-op pool
  (checked 2026-12-19 with torch 2.14.1: 8 → 2 intra-op, 8 inter-op). Eager inference step by step hardly uses
  it. No TODO; only worth a change if the measurement (§4.2) stays slow.
- A fractional limit (`--cpus 1.5`) gets the whole part as threads (1).

### 2.2 Assumptions

Not checked in code; they hold by construction of the evaluator image.

- The evaluator's compute libraries honour `OMP_NUM_THREADS`: torch's intra-op pool (checked 2026-12-19, §2.1;
  [`torch.set_num_threads`](https://docs.pytorch.org/docs/stable/generated/torch.set_num_threads.html) sets the same
  pool), OpenBLAS and MKL when their own variables are unset.
- `ROBUSTNESS_EVALUATOR_CPUS` is a number, as `docker run --cpus` needs anyway.

## 3. Context and scope (checked 2026-12-19 on `main` `17dcb4b`)

*The code on the base branch that the change works in, as it is before the change, and where the change stops.*

- `ai4realnet_orchestrators/railway/test_runner_robustness_resilience_kpi_069_077.py`:
  - `ROBUSTNESS_EVALUATOR_CPUS = os.environ.get("ROBUSTNESS_EVALUATOR_CPUS", "2")` (L134); `math` is imported (L29);
  - `MultiAttackerRobustnessTestRunner._evaluator_docker_args(container_name, workdir=None)` (L955-976):
    `--cpus ROBUSTNESS_EVALUATOR_CPUS`, and as "the only environment the container gets" `HOME=/tmp`,
    `MPLCONFIGDIR=/tmp`, `PYTHONUNBUFFERED=1`, `PYTHONDONTWRITEBYTECODE=1`.
- `ai4realnet_orchestrators/railway/test_robustness_evaluator_container.py`: `test_docker_args_isolate_the_container`
  (L130-148) asserts exactly those four `-e` entries.
- `ai4realnet_orchestrators/railway/robustness_eval.py`: the container's entry point; sets no thread count.
- `README.md:209`: the row of `ROBUSTNESS_EVALUATOR_MEMORY`, `ROBUSTNESS_EVALUATOR_CPUS`.

Scope: one more fixed `-e` entry in `_evaluator_docker_args`, its test and the README row. The entry point, the
settings and their defaults stay.

## 4. Solution strategy

*The fundamental choices and why, the rules the design follows, how it is verified, and the design of each part.*

| Quality goal | Scenario | Solution approach | Details |
|---|---|---|---|
| NFR-1 | Evaluation in about the in-process time | `OMP_NUM_THREADS` from `ROBUSTNESS_EVALUATOR_CPUS`, next to `--cpus` | §4.3, Q-1 |

### 4.1 Design principles

*The rules the design follows, each with its decision, the concepts it reuses instead of building new ones, and what
is not new on purpose.*

- **DP-1 The CPU limit decides the thread count.** One setting, `ROBUSTNESS_EVALUATOR_CPUS`, gives both `--cpus`
  and the threads, so they can't disagree. (Q-1)
- **DP-2 Fixed environment only** (#88's DP-2): the entry is computed from a setting, nothing is passed through.

Reused concepts:

| Need | Reused concept | Instead of |
|---|---|---|
| Thread count in the container | The standard `OMP_NUM_THREADS`, read by torch, OpenBLAS and MKL | `torch.set_num_threads` in `robustness_eval.py` with a new argument; one variable per library |
| Its value | `ROBUSTNESS_EVALUATOR_CPUS` | A new `ROBUSTNESS_EVALUATOR_THREADS` setting |

Not new on purpose: no new setting, no new argument of `robustness_eval.py`, the defaults (`--cpus 2`).

### 4.2 Verification

*How each requirement and quality goal is shown to work: tests, CI checks, before and after screenshots.*

Screenshots: none, nothing visible.

| ID | Requirement | Test or check | Result | Screenshots |
|---|---|---|---|---|
| REQ-1 | Threads = CPUs | Unit: `_evaluator_docker_args` carries `OMP_NUM_THREADS=2` for `2` (the isolation test), `1` for `1.5` and `0.5`, `4` for `4`. | ✅ passes | - |
| REQ-2 | Fixed environment only | Unit: `test_docker_args_isolate_the_container`'s exact `-e` list, now with `OMP_NUM_THREADS=2`. | ✅ passes | - |
| REQ-3 | Kept by a test | The two unit checks above. | ✅ passes | - |
| NFR-1 | Speed | On the host with Docker: one evaluation of the calibration agent in the container, timed against `ROBUSTNESS_EVALUATE_IN_PROCESS=true`; inside the container `python -c "import torch; print(torch.get_num_threads())"` prints `2`. | - | - |

### 4.3 Thread count (REQ-1, REQ-2; Q-1)

In `_evaluator_docker_args`, after `PYTHONDONTWRITEBYTECODE=1`:

```diff
             "-e", "PYTHONDONTWRITEBYTECODE=1",
+            # As many compute threads as the CPU limit allows: torch and BLAS otherwise start one per host core,
+            # which the --cpus quota throttles in almost every period (#92).
+            "-e", f"OMP_NUM_THREADS={max(1, math.floor(float(ROBUSTNESS_EVALUATOR_CPUS)))}",
         ]
```

## 5. Building block view

*The components the change adds or changes: an overview, why the system is split this way, what each is responsible
for, the important interfaces, and the planned data model.*

### 5.1 Robustness test runner and the evaluator container

*One white box: its building blocks, why it is split this way, and the interfaces between them.*

```mermaid
flowchart LR
  R["MultiAttackerRobustnessTestRunner"] -- "docker run with CPU limit and thread count" --> C["Evaluator container"]
  style R fill:#fff3bf,stroke:#e67700,stroke-width:2px,stroke-dasharray:4 2,color:#000
  style C fill:#f1f3f5,stroke:#868e96,color:#000
```

Notation: [flowchart in Mermaid](https://mermaid.js.org/syntax/flowchart.html); yellow dashed = 🟨 modified, grey =
⬜ unchanged.

**Motivation:** the runner already owns the container's options (#88); the thread count is one of them (DP-1).

**Contained building blocks:**

| Component | Responsibility | Change |
|---|---|---|
| `MultiAttackerRobustnessTestRunner` | Evaluates a robustness/resilience submission in an isolated container. Not for the attackers or metrics, which run inside it. | 🟨 modified: an evaluation takes about as long as in-process again. |
| Evaluator container | Runs the evaluation, with nothing from the orchestrator. | ⬜ unchanged |

## 8. Crosscutting concepts

*What the change introduces that other code will follow, and what it changes for existing callers.*

### 8.1 New patterns

*What is new compared with the base branch.*

Compared with `main` `17dcb4b`. What is reused, and what is not new on purpose, is in §4.1.

| ID | New | Defined in |
|---|---|---|
| PAT-1 | A container with a CPU limit gets `OMP_NUM_THREADS` derived from it. | §4.3 |

### 8.2 Breaking changes

*What breaks for whom, and the migration path.*

None for callers. A non-numeric `ROBUSTNESS_EVALUATOR_CPUS`, which `docker run` rejected before, now fails when the
arguments are built, with a `ValueError` instead of Docker's error.

## 9. Decisions

*The decisions behind the plan: the questions still open, the decisions taken, and how each review finding was settled.*

### 9.1 Open questions

*Choices not made yet, each with its options and a proposal.*

~~**(Q-1) How is the thread count set?**~~ **Decided 2026-12-19:** a), `OMP_NUM_THREADS` only.

✅ **(Q-1)**
- a) `OMP_NUM_THREADS` only, in `_evaluator_docker_args`: torch's intra-op pool (checked), OpenBLAS and MKL fall back
  to it; one line, no new argument.
- b) As a), plus `MKL_NUM_THREADS` (the issue's sketch) and `OPENBLAS_NUM_THREADS`: explicit per library, but they
  only repeat what `OMP_NUM_THREADS` already gives.
- c) `torch.set_num_threads(...)` in `robustness_eval.py` from a new `--threads` argument: torch only, numpy's BLAS
  stays at one thread per core, and the entry point gets an argument.

*Proposal:* a).

### 9.2 Decision log

*Every decision by date, with why it was taken and what follows from it.*

| Date | Decision | Why | Consequences |
|---|---|---|---|
| 2026-12-19 | ✅ Q-1 a): the container gets `OMP_NUM_THREADS` from `ROBUSTNESS_EVALUATOR_CPUS`, nothing else (chenkins). | One line; torch's intra-op pool, OpenBLAS and MKL read it. Not b), which only repeats it, nor c), which misses numpy and adds an argument. | S-1; torch's inter-op pool stays per host core (§2.1). |

### 9.3 Code Review Findings

*Findings from code reviews, PR comments and TODOs, with their status and the commits that fix them.*

PR [#93](https://github.com/flatland-association/ai4realnet-orchestrators/pull/93). Code review findings (F-1–F-2) were added on 2026-12-19, at `b59cceb`; their
line numbers refer to it.

| Fixed | ID | Source | Category | Severity | Finding | Commit message |
|---|---|---|---|---|---|---|
| ✅ | F-1 | code review | design | low | `ai4realnet_orchestrators/railway/test_runner_robustness_resilience_kpi_069_077.py:978,981-984`: `_evaluator_threads()` is a one-line helper with a single caller, and the tests reach it only through `_evaluator_docker_args`. Inline the expression next to `--cpus` with the existing comment (as §4.3 first planned). Fixed in fa85781: the expression sits next to `--cpus`, the helper is gone. | refactor(railway): compute the evaluator's thread count next to its CPU limit. |
| ✅ | F-2 | code review | test-coverage | low | `ai4realnet_orchestrators/railway/test_robustness_evaluator_container.py:154`: the case `("2", 2)` repeats what `test_docker_args_isolate_the_container` already asserts (L132, L149-150). Drop it, keep `4`, `1.5`, `0.5`. Fixed in fa85781: the case is dropped. | test(railway): drop the thread-count case the isolation test already covers. |

## 10. Glossary

*The domain and technical words the plan uses, with their code symbols.*

- **Evaluator container** (`ROBUSTNESS_EVALUATOR_IMAGE`, started by `_run_in_container`): the container in which
  KPI-DF-069 to KPI-RF-078 load and evaluate a submission (#88). Not the submission's own image of the other railway
  KPIs.
- **Intra-op / inter-op pool**: torch's two thread pools, for work inside one operation and for running operations
  in parallel; `OMP_NUM_THREADS` sizes the first.
- **Throttled period**: a cgroup CPU period in which the container used up its `--cpus` quota (`cpu.stat`).

## 11. Execution plan and status

*The commits that build the change, in order, and which of them are done: the source of the PR's status.*

### 11.1 Steps

*One row per commit: what it does, the findings it fixes, its message, and its SHAs once committed.*

| ID | Findings | Step | Category | Severity | Commit message | Commit(s) | Needs | Blocked by |
|---|---|---|---|---|---|---|---|---|
| ✅ S-1 | - | §4.3, the tests of §4.2 and the README row. | performance | high | `fix(railway): give the robustness evaluator container as many threads as CPUs (#92).` | b59cceb | - | - |
| ✅ S-2 | F-1, F-2 | Inline the thread count next to `--cpus`; drop the test case the isolation test covers. | design | low | `refactor(railway): compute the evaluator's thread count next to its CPU limit.` | fa85781 | S-1 | - |

## 12. Change inventory

*Every file the change adds, modifies, renames or removes, and what stays unchanged on purpose.*

### 12.1 New files

*The files the change adds, and what each adds.*

| File | Adds |
|---|---|
| `docs/plans/robustness-evaluator-threads.md` | This plan. |

### 12.2 Modified files

*The files the change modifies, and what changes in each.*

| File | Changes |
|---|---|
| `ai4realnet_orchestrators/railway/test_runner_robustness_resilience_kpi_069_077.py` | `_evaluator_docker_args`: `-e OMP_NUM_THREADS=<the whole part of ROBUSTNESS_EVALUATOR_CPUS, at least 1>`. |
| `ai4realnet_orchestrators/railway/test_robustness_evaluator_container.py` | `test_docker_args_isolate_the_container`: the `-e` list with `OMP_NUM_THREADS=2` (`ROBUSTNESS_EVALUATOR_CPUS` pinned to `2`); new `test_evaluator_threads_follow_the_cpu_limit` for `4`, `1.5`, `0.5`. |
| `README.md` | `ROBUSTNESS_EVALUATOR_CPUS`'s row: the container also runs that many compute threads. |

Unchanged on purpose: `robustness_eval.py`, the settings and their defaults, the KPI-AF-051 submission container.
