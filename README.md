# AI4REALNET Validation Campaign Hub Orchestrator

AI4REALNET Campaign Hub Orchestrator integrates with Validation Campaign Hub (aka. FAB).

This repo contains the domain-specific orchestrator and test runner implementations.

It uses the Python library [fab-clientlib](https://pypi.org/project/fab-clientlib/) to upload results to the Validation Campaign Hub (FAB),
and to post each submission's status (`STARTED`, then `SUCCESS` or `FAILURE` with a short message). Posting a status
is best effort: a failed post is logged and never changes the evaluation; with fab-clientlib older than 0.18.4 no status
is posted.

> [!TIP]
> This repo is run [trunk-based](https://www.atlassian.com/continuous-delivery/continuous-integration/trunk-based-development) using shared `main` branch as "
> trunk" and prs to merge only short-lived feature branches into the "trunk"

## Organization and Responsibilities

1. The campaign benchmarks are set up in the Validation Campaign Hub by domain-specific project managers (TU Delft, RTE, Flatland) together with FLATLAND IT
   administrator.
2. The domain-specific orchestrators are configured and deployed by the domain-specific IT administrators: see `orchestrator.py` in the blueprint
3. Experiments (Test Runners, Test Evaluator) are implemented by KPI Owners: see `test_runner_evaluator.py` in the blueprint.
4. Experiments are carried out by Algorithmic Researchers, Human Factors Researchers and results are uploaded as a submission to FAB.

## Experiment Workflows

* **offline-loop**: manually upload your test results (JSON) via
  * FAB UI to initiate a submission
    * FAB REST API using Python FAB Client Lib
* **closed-loop**:
  * Algorithmic Researcher starts experiment from hub
  * Orchestrator uploads results (JSON) to hub and closes submission
* **interactive-loop**:
  * Human Factors Researcher starts experiment from hub
  * Orchestrator uploads results (JSON) to hub
    * Human Factors Researcher complements submission manually via FAB UI or Python CLI
    * Human Factors Researcher closes submission manually

> [!TIP]
> Beware that interactive-loop is meant here from a technical perspective:  
> For closed-loop and interactive-loop, a message is sent to the Domain Orchestrator's queue, whereas no message is sent in the offline-loop case.
> An interactive-loop, some results are uploaded automatically as in closed-loop and some results are entered manually as in offline-loop. The submission is
> published manually when the results are complete.
> An offline-loop can involve an interactive experiment, but the results are entered manually in the campaign hub via the Web UI.

## Architecture

The following diagram gives an overview of the roundtrip from triggering an experiment in the browser to
a test runner running the experiment in the domain X infrastructure.

```mermaid
architecture-beta
group api(cloud)[Flatland Association Infrastructure]
group railway(cloud)[Domain X Infrastructure]

service browser(server)[Browser]

service hub(server)[Validation Campaign Hub] in api

service queue(server)[Domain X Queue] in api

service orchestrator(server)[Domain X Orchestrator] in railway

service testrunner1(server)[Test Runner 1] in railway
service testrunner2(server)[Test Runner 2] in railway


junction junctionCenter

hub:R <--> L:queue
queue:B <--> T:orchestrator

hub:B <-- T:junctionCenter
orchestrator:L -- R:junctionCenter

orchestrator:R <--> L:testrunner1
orchestrator:B <--> T:testrunner2

browser:R <--> L:hub
```

Domain Queue names according to [KPI-cards](https://github.com/AI4REALNET/KPIs-cards/blob/main/data/card-data.ts), with white spaces removed.

* `Railway`
* `ATM`
* `PowerGrid`

Arrows indicate information flow and not control flow.

```mermaid
sequenceDiagram
  participant FAB
  participant Orchestrator
  participant TestRunner_TestEvaluator
  participant HumanFactorsResearcher
  alt closed-loop
    FAB ->> Orchestrator: BenchmarkId, SubmissionId, List[TestId], SubmissionDataUrl
    Orchestrator ->> TestRunner_TestEvaluator: BenchmarkId,TestId,SubmissionId,SubmissionDataUrl
    TestRunner_TestEvaluator ->> Orchestrator: <TestId>_<SubmissionId>.json
    Orchestrator ->> FAB: <TestId>_<SubmissionId>.json
    Orchestrator ->> FAB: close submission
  else interactive-loop
    FAB ->> Orchestrator: BenchmarkId, SubmissionId, List[TestId], SubmissionDataUrl
    Orchestrator ->> TestRunner_TestEvaluator: BenchmarkId,TestId,SubmissionId,SubmissionDataUrl
    opt automatic partial scoring
      TestRunner_TestEvaluator ->> Orchestrator: <TestId>_<SubmissionId>.json
      Orchestrator ->> FAB: upload <TestId>_<SubmissionId>.json
    end
    TestRunner_TestEvaluator ->> HumanFactorsResearcher: Any
    HumanFactorsResearcher ->> FAB: upload/complement/edit <TestId>_<SubmissionId>.json
    HumanFactorsResearcher ->> FAB: close submission
  else offline-loop
    HumanFactorsResearcher ->> TestRunner_TestEvaluator: Any
    TestRunner_TestEvaluator ->> HumanFactorsResearcher: Any
    HumanFactorsResearcher ->> FAB: create new submission SubmissionId
    HumanFactorsResearcher ->> FAB: upload/complement/edit <TestId>_<SubmissionId>.json
    HumanFactorsResearcher ->> FAB: close submission
  end
```

## TL;DR;

### Start Domain-Specific Orchestrator for Interactive-Loop and Closed-Loop Experiments

In your domain-specific infrastructure:

1. Clone this repo.
2. Implement orchestrator:

- In your `<domain>/orchestrator.py`, uncomment the test runner for the KPI you want to implement
  - Implement the test runner:
    ```python
    from ai4realnet_orchestrators.test_runner import TestRunner
    def load_submission_data(submission_data_url: str):
        raise NotImplementedError()
  
    def load_model(submission_data):
      raise NotImplementedError()
  
    def load_scenario_data(scenario_id: str):
      raise NotImplementedError()
    
    class YourTestRunner(TestRunner):
      def init(self, submission_data_url: str):
        super().init(submission_data_url=submission_data_url)
        submission_data = load_submission_data(submission_data_url)
        self.model = load_model(submission_data)
  
      def run_scenario(self, scenario_id: str, submission_id: str):
        # here you would implement the logic to run the test for the scenario:
        scenario_data = load_scenario_data(scenario_id)
        model = self.model
  
        # data and other stuff initialized in the init method can be used here
        # for demonstration, we return a dummy result
        return {
          "primary": -999,
        }
    ```
    * `load_scenario_data`: map the `scenario_id` to your test configuration, e.g. path to data you want to load for the KPI
    * `load_submission_data`: get the submission data from the string, e.g. parse the opaque `submission_data_url` string or fetch data from URL
    * `load_model`: load the model from the submission data, e.g. pull a Docker image from a remote registry
    * `return` a dict containing the scenario scores (floats); by default, there is one field called `primary`;
      * please contact Flatland Association if you need to change or have secondary fields as well.
      * the full configuration can be found [here (json)](https://github.com/flatland-association/flatland-benchmarks/blob/main/definitions/ai4realnet/ai4realnet_definitions.json) and [here (sql)](https://github.com/flatland-association/flatland-benchmarks/blob/main/definitions/ai4realnet/ai4realnet_definitions.sql)


3. Run orchestrator: The following command loads the railway orchestrator in the background:

```shell
export DOMAIN="Railway"
export BACKEND_URL=rpc://
export BROKER_URL=amqps://<USER - get it from Flatland>:<PW - get it from Flatland>@rabbitmq-int.flatland.cloud:5671//
export CLIENT_ID=<get it from Flatland>
export CLIENT_SECRET=<get it from Flatland>
export FAB_API_URL=https://ai4realnet-int.flatland.cloud:8000
export RABBITMQ_KEYFILE=.../certs/tls.key # get it from Flatland
export RABBITMQ_CERTFILE=.../certs/tls.crt # get it from Flatland
export RABBITMQ_CA_CERTS=.../certs/ca.crt # get it from Flatland
...
# robustness/resilience KPIs: the evaluator image of this very commit, published for every commit on main, else built here
export ROBUSTNESS_EVALUATOR_IMAGE=ghcr.io/flatland-association/ai4realnet-railway-evaluator:$(git rev-parse HEAD)
sudo docker pull "$ROBUSTNESS_EVALUATOR_IMAGE" || sudo docker build -f ai4realnet_orchestrators/railway/evaluator/Dockerfile -t "$ROBUSTNESS_EVALUATOR_IMAGE" .


conda create -n railway-orchestrator python=3.13
conda activate railway-orchestrator
python -m pip install -r requirements.txt -r ai4realnet_orchestrators/railway/requirements.txt
python -m celery -A ai4realnet_orchestrators.railway.orchestrator worker -l info -n orchestrator@%n -Q ${DOMAIN} --logfile=$PWD/railway-orchestrator.log --pidfile=$PWD/railway-orchestrator.pid --detach
```

See https://docs.celeryq.dev/en/stable/reference/cli.html#celery-worker for the available options to start a Celery worker.
In particular, use `concurrency` option to determine the worker pool size.

The railway test runners read these additional, optional environment variables once at startup (restart the worker
after changing them). Set them in the orchestrator container's environment (e.g. docker compose or helm values), not
only on the host:

| Variable | Default | Meaning |
|---|---|---|
| `DATA_VOLUME` | - | Docker volume, or host directory (absolute path), for the trajectories. The submission's container gets only its own run folder of it. A volume needs Docker Engine 26 or newer (`volume-subpath`). |
| `SCENARIOS_VOLUME` | - | Docker volume, or host directory (absolute path), with the scenarios, mounted read-only into the submission's container. |
| `DATA_VOLUME_MOUNTPATH` | `/app/data` | Where `DATA_VOLUME` is mounted, in the orchestrator's and the submission's container. |
| `SCENARIOS_VOLUME_MOUNTPATH` | `/app/scenarios` | Where `SCENARIOS_VOLUME` is mounted. |
| `SUDO` | `true` | Run the `docker` commands with `sudo`. `false` with the worker's user in the `docker` group is just as privileged ([Docker daemon attack surface](https://docs.docker.com/engine/security/#docker-daemon-attack-surface)); with [rootless Docker](https://docs.docker.com/engine/security/rootless/), which actually reduces the worker's privileges, set `false`. |
| `RAILWAY_ORCHESTRATOR_RUN_LOCAL` | `false` | `true`/`1`: run the policy in-process instead of in the submission's container (for local testing). |
| `ROBUSTNESS_EVALUATOR_IMAGE` | - | Image in which the robustness/resilience KPIs (KPI-DF-069 to KPI-RF-078) evaluate a submission, isolated from the orchestrator: no network, no credentials, read-only. Built from `ai4realnet_orchestrators/railway/evaluator/Dockerfile` and published for every commit on `main` as `ghcr.io/flatland-association/ai4realnet-railway-evaluator:<commit SHA>`: use the SHA of the orchestrator's checkout (`git rev-parse HEAD`), so both run the same code; for a commit without a published image, build it under that name (see "Run orchestrator"). Unset, these KPIs fail. |
| `ROBUSTNESS_EVALUATOR_WORKDIR` | `/app/ai4realnet_orchestrators` | Directory in that image from which `python -m ai4realnet_orchestrators.railway.robustness_eval` runs. |
| `ROBUSTNESS_EVALUATOR_TIMEOUT` | `43200` | Seconds before the evaluator container is killed. |
| `ROBUSTNESS_EVALUATOR_MEMORY`, `ROBUSTNESS_EVALUATOR_CPUS` | `4g`, `2` | Memory (no swap on top) and CPUs of the evaluator container. The container also gets as many compute threads (`OMP_NUM_THREADS`, the whole part, at least 1), so torch doesn't start one per host core. |
| `ROBUSTNESS_EVALUATOR_TMPFS_SIZE` | `1g` | Size of its writable `/tmp`, the only writable path. |
| `ROBUSTNESS_MAX_SUBMISSION_BYTES` | `536870912` (512 MiB) | Largest submission the orchestrator downloads for the evaluator container; a larger one fails the task. Keep it well below `ROBUSTNESS_EVALUATOR_TMPFS_SIZE`, where the container stores it. |
| `ROBUSTNESS_EVALUATE_IN_PROCESS` | `false` | `true`/`1`: load the submission in the orchestrator process instead, which runs any code it carries. For trusted submissions only. |
| `SNAPSHOT_INTERVAL` | `10` | Write a snapshot of the env (`outputs/serialised_state/*.pkl`) every N steps of a trajectory, uploaded with it; `0` writes none. Applies to KPI-PF-026, KPI-DF-016, KPI-NF-045 and KPI-RS-058; KPI-AF-051 never writes snapshots, as they would distort its timing. A negative or non-integer value fails at startup. |
| `ROBUSTNESS_TRUSTED_SUBMISSION_DATA_URL_REGEX` | - (none allowed) | Python regular expression of the submission data URLs (or absolute paths in the orchestrator's container) that the robustness/resilience KPIs KPI-DF-069 to KPI-RF-078 may load: the whole URL must match. Applies only with `ROBUSTNESS_EVALUATE_IN_PROCESS=true`, which unpickles the submission in the orchestrator's process ([#83](https://github.com/flatland-association/ai4realnet-orchestrators/issues/83)): only list locations where only trusted people put reviewed files, e.g. `https://minio\.example\.org/trusted-agents/[^/]+\.(pkl\|zip)`. Other submissions fail with "The submission data URL is not allowed … Please contact the administrator." Unset or empty allows none; an invalid pattern fails at startup. |
| `DLA_DATA_URL` | `ghcr.io/flatland-association/flatland-baselines-deadlock-avoidance-heuristic:v4.3.0-py3.12` | Image of the deadlock avoidance baseline that KPI-DF-016 compares the submission with. |
| `RAILWAY_SUBMISSION_MEMORY` | `6g` | Memory of the submission's container, without swap on top. A submission that needs more fails. |
| `RAILWAY_SUBMISSION_CPUS` | `4` | CPUs of the submission's container, except KPI-AF-051's (`KPI_AF_051_CPUS`). |
| `RAILWAY_SUBMISSION_TIMEOUT` | `14400` (4 h) | Seconds one run of the submission's container (one scenario, or one of its runs) may take; then the container is killed and the submission fails. Anything but a positive integer fails at startup. |
| `RAILWAY_SUBMISSION_TMPFS_SIZE` | `1g` | Size of the container's `/tmp`, its only writable path besides its run folder. |
| `KPI_AF_051_CPUS` | `4` | CPUs of the timed container of KPI-AF-051, the same for every submission. |
| `KPI_AF_051_STARTUP_REPEATS` | `3` | One-step start-up runs per scenario of KPI-AF-051; the minimum is used. |
| `S3_BUCKET`, `AI4REALNET_S3_UPLOAD_ROOT` | `aicrowd-production`, `ai4realnet/submissions/` | Where the trajectories are uploaded. |
| `AWS_ACCESS_KEY_ID`, `AWS_SECRET_ACCESS_KEY`, `AWS_ENDPOINT_URL` | - | S3 credentials and endpoint. |

The memory and timeout defaults are sized for the largest runs seen so far (4.4 GiB, 2 h 25 min for one scenario);
set them per deployment; an empty value gives the default. With rootless Docker, the memory, CPU and process limits only apply with cgroup v2 and the
systemd cgroup driver (`docker info`: `Cgroup Driver: systemd`); otherwise Docker ignores them without a warning, and
`--cpus` needs the `cpu` controller delegated to the user
([rootless Docker: limiting resources](https://docs.docker.com/engine/security/rootless/tips/)).

#### The railway submission's container

KPI-PF-026, KPI-DF-016, KPI-NF-045, KPI-RS-058 and KPI-AF-051 run `flatland-trajectory-generate-from-policy` from
the submitted image, one container per run. The container:

- sees only its own run folder (read-write, at the `--data-dir` it gets) and the scenarios (read-only);
- has no network: everything the policy needs (weights, packages) must be in the image;
- runs as the image's own user (its `USER`, e.g. `conda` in the starter kit's images), with `HOME=/tmp`; as user
  `65534:65534` (nobody) when the image names none or root, then the files it needs must be readable by any user
  (not under `/root`);
- has a read-only filesystem except its run folder and `/tmp` (`RAILWAY_SUBMISSION_TMPFS_SIZE`);
- has no capabilities, at most 512 processes (threads count too), and the memory, CPU and time limits above.

Each run writes into a folder of its own in the scenario's output folder `<submission>/<test>/<scenario>/`, which is
uploaded to S3 as a whole: KPI-PF-026 into the folder itself (its only run), KPI-NF-045 into `no_malfunction/` and
`with_malfunction/`, KPI-RS-058 into `intervened/` and `non_intervened/`, KPI-DF-016 into `dla_baseline/` and
`submission/`, KPI-AF-051 into `startup_<k>/`, `full/` and, if the full run was too short to time, `retry_<k>/`.

The submission still writes the trajectory it is scored on, so it could report results of its own choosing: run only
submission images from trusted submitters. The orchestrator uploads only regular files from the run folders, no
symlinks.


