import logging
import os
import shutil
import subprocess
import time
import uuid
from pathlib import Path
from typing import List, Optional

from ai4realnet_orchestrators.fab_exec_utils import exec_with_logging
from ai4realnet_orchestrators.s3_utils import s3_utils, S3_BUCKET, AI4REALNET_S3_UPLOAD_ROOT
from ai4realnet_orchestrators.test_runner import TestRunner

# required only for docker in docker
DATA_VOLUME = os.environ.get("DATA_VOLUME")
SCENARIOS_VOLUME = os.environ.get("SCENARIOS_VOLUME")
# Run every `docker` command with `sudo` (default `true`: the integration test's image runs as user `runner`, which may
# sudo). Either way the worker controls the Docker daemon: a user who may run `sudo docker` without a password, and a
# user in the `docker` group, are both the same as root on the host
# (https://docs.docker.com/engine/security/#docker-daemon-attack-surface). `SUDO=false` with the worker's user in the
# `docker` group does the same with less machinery: no sudoers entry, and no `sudo` process between the worker and the
# `docker` client. What actually reduces it is rootless Docker (https://docs.docker.com/engine/security/rootless/),
# whose daemon runs as the worker's user: fine to use, with `SUDO=false`, as `sudo docker` would reach the root daemon
# (or none) instead of the worker's rootless one.
SUDO = os.environ.get("SUDO", "true").lower() == "true"

DATA_VOLUME_MOUNTPATH = os.environ.get("DATA_VOLUME_MOUNTPATH", "/app/data")
SCENARIOS_VOLUME_MOUNTPATH = os.environ.get("SCENARIOS_VOLUME_MOUNTPATH", "/app/scenarios")
RAILWAY_ORCHESTRATOR_RUN_LOCAL = os.environ.get("RAILWAY_ORCHESTRATOR_RUN_LOCAL", "false").lower() in ("1", "true")

# Limits of the submission's container, the same for every submission (see README.md). The container sees only its own
# run folder of DATA_VOLUME and the scenarios read-only, has no network and runs as the image's own user, never as
# root (`submission_user`).
# Limitations:
# - The submission still writes the trajectory it is scored on, so it can choose its punctuality and success rate,
#   and KPI-AF-051's start-up runs can wait on purpose; only a simulator outside the submission's image would fix that.
# - It sees all scenarios, read-only.
# - The image chooses the container's user (never root): with rootful Docker, the files it writes into its run folder
#   belong to that uid on the host until the closing chmod.
# - exec_with_logging keeps the container's whole output in memory.
# - RAILWAY_ORCHESTRATOR_RUN_LOCAL runs the policy in this process, unconfined (local testing only).
def parse_submission_timeout(value: Optional[str]) -> int:
  """
  RAILWAY_SUBMISSION_TIMEOUT in seconds: a positive integer. Unset or empty gives the default (4 h). Raises
  `ValueError` for anything else, so a typo or `0` fails at startup instead of killing every run at once.
  """
  if not value or not value.strip():
    return 4 * 3600
  try:
    timeout = int(value)
  except ValueError:
    timeout = 0
  if timeout <= 0:
    raise ValueError(f"RAILWAY_SUBMISSION_TIMEOUT must be a positive integer (seconds), got {value!r}.")
  return timeout


# unset or empty (e.g. `RAILWAY_SUBMISSION_MEMORY=` from a compose file) gives the default
RAILWAY_SUBMISSION_MEMORY = os.environ.get("RAILWAY_SUBMISSION_MEMORY") or "6g"
RAILWAY_SUBMISSION_CPUS = os.environ.get("RAILWAY_SUBMISSION_CPUS") or "4"
RAILWAY_SUBMISSION_TIMEOUT = parse_submission_timeout(os.environ.get("RAILWAY_SUBMISSION_TIMEOUT"))
RAILWAY_SUBMISSION_TMPFS_SIZE = os.environ.get("RAILWAY_SUBMISSION_TMPFS_SIZE") or "1g"
# user of the submission's container when the image names none, or root
SUBMISSION_USER = "65534:65534"
SUBMISSION_PIDS_LIMIT = "512"


def parse_snapshot_interval(value: Optional[str]) -> str:
  """
  `--snapshot-interval` for the policy runner: a non-negative integer, `0` switches the snapshots off.
  Unset or empty gives the default `10`. Raises `ValueError` for anything else, so a typo fails at startup.
  """
  if not value:
    return "10"
  try:
    interval = int(value)
  except ValueError:
    interval = -1
  if interval < 0:
    raise ValueError(f"SNAPSHOT_INTERVAL must be a non-negative integer (0 = no snapshots), got {value!r}.")
  return str(interval)


def submission_user(image_user: str) -> str:
  """
  `--user` of the submission's container: the image's own user, so that it can read its home and entry point (e.g.
  the starter kit's images run as `conda` from `/home/conda`, mode 700, which `nobody` can't enter). `SUBMISSION_USER`
  when the image names no user or root (`0` or `root`, as user or group): the container never runs as root.
  """
  if not image_user or any(part in ("0", "root") for part in image_user.split(":")):
    return SUBMISSION_USER
  return image_user


# Trajectory snapshot interval of the PF-026, DF-016, NF-045 and RS-058 runs; not AF-051's, which measures runtime.
SNAPSHOT_INTERVAL = parse_snapshot_interval(os.environ.get("SNAPSHOT_INTERVAL"))

logger = logging.getLogger(__name__)


class AbtractTestRunnerRailway(TestRunner):
  # CPUs of the submission's container; None: RAILWAY_SUBMISSION_CPUS. KPI-AF-051 sets its own.
  submission_cpus: Optional[str] = None

  def exec(self, generate_policy_args: List[str], scenario_id: str, submission_id: str, subdir: str):
    """
    Runs the policy into `subdir` of the data volume: in the submission's container, or in-process with
    RAILWAY_ORCHESTRATOR_RUN_LOCAL. In the container case, `_last_simulation_time` is the container run alone, without
    the setup before and after it (KPI-AF-051 times with it).
    """
    if not RAILWAY_ORCHESTRATOR_RUN_LOCAL:
      # --data-dir must exist -- TODO fix in flatland-rl instead
      args = ["docker", "run", "--rm", "-v", f"{DATA_VOLUME}:/vol", "alpine:latest", "mkdir", "-p", f"/vol/{subdir}"]
      exec_with_logging(args if not SUDO else ["sudo"] + args)
      args = ["docker", "run", "--rm", "-v", f"{DATA_VOLUME}:/vol", "alpine:latest", "chmod", "-R", "a=rwx",
              f"/vol/{submission_id}/{self.test_id}/{scenario_id}"]
      exec_with_logging(args if not SUDO else ["sudo"] + args)

      # update image
      args = ["docker", "pull", self.submission_data_url, ]
      exec_with_logging(args if not SUDO else ["sudo"] + args)
      # before the timer: KPI-AF-051 times the container run alone
      user = submission_user(self._image_user(self.submission_data_url))
      try:
        start = time.perf_counter()
        self._run_submission_container(generate_policy_args, subdir, cpus=self.submission_cpus, user=user)
        self._last_simulation_time = time.perf_counter() - start
      finally:
        # also after a failed or killed run: the files of the container's user (with rootless Docker a subordinate
        # UID on the host) must stay readable and deletable for the orchestrator
        args = ["docker", "run", "--rm", "-v", f"{DATA_VOLUME}:/vol", "alpine:latest", "chmod", "-R", "a=rwx",
                f"/vol/{submission_id}/{self.test_id}/{scenario_id}"]
        exec_with_logging(args if not SUDO else ["sudo"] + args)
    else:
      from flatland.trajectories.policy_runner import generate_trajectory_from_policy
      Path(f"{DATA_VOLUME_MOUNTPATH}/{subdir}").mkdir(parents=True, exist_ok=False)
      try:
        print(subdir)
        print(generate_policy_args)
        generate_trajectory_from_policy(generate_policy_args)
      except SystemExit as e_info:
        if e_info.code != 0:
          print(e_info)
        assert e_info.code == 0

  @staticmethod
  def _submission_docker_args(container_name: str, subdir: str, cpus: Optional[str] = None,
                              user: str = SUBMISSION_USER) -> List[str]:
    """
    `docker run` options of the submission's container, without `sudo`, image and command: only its run folder
    `subdir` of `DATA_VOLUME` (read-write, at the same path as in the orchestrator), the scenarios read-only, no
    network, a read-only filesystem but `/tmp`, no capabilities, a non-root `user` and limits.
    """
    if not DATA_VOLUME or not SCENARIOS_VOLUME:
      raise RuntimeError("DATA_VOLUME and SCENARIOS_VOLUME must be set when running via Docker")
    # as `docker run -v`: an absolute path is a host directory (bind mount), anything else a named volume, whose
    # subfolder needs volume-subpath (Docker Engine >= 26)
    if DATA_VOLUME.startswith("/"):
      data_mount = f"type=bind,src={DATA_VOLUME}/{subdir},dst={DATA_VOLUME_MOUNTPATH}/{subdir}"
    else:
      data_mount = f"type=volume,src={DATA_VOLUME},dst={DATA_VOLUME_MOUNTPATH}/{subdir},volume-subpath={subdir}"
    scenarios_type = "bind" if SCENARIOS_VOLUME.startswith("/") else "volume"
    return [
      "docker", "run", "--rm",
      "--name", container_name,
      "--mount", data_mount,
      "--mount", f"type={scenarios_type},src={SCENARIOS_VOLUME},dst={SCENARIOS_VOLUME_MOUNTPATH},readonly",
      "--network", "none",
      "--read-only",
      "--tmpfs", f"/tmp:rw,nosuid,nodev,size={RAILWAY_SUBMISSION_TMPFS_SIZE}",
      "--cap-drop", "ALL",
      # Don't allow subprocesses to raise privileges, see https://github.com/codalab/codabench/blob/43e01d4bc3de26e8339ddb1463eef7d960ddb3af/compute_worker/compute_worker.py#L520
      "--security-opt", "no-new-privileges",
      "--user", user,
      "--memory", RAILWAY_SUBMISSION_MEMORY,
      "--memory-swap", RAILWAY_SUBMISSION_MEMORY,
      "--cpus", cpus or RAILWAY_SUBMISSION_CPUS,
      "--pids-limit", SUBMISSION_PIDS_LIMIT,
      "-e", "HOME=/tmp",
      "-e", "MPLCONFIGDIR=/tmp",
      # Don't buffer python output, so we don't lose any
      "-e", "PYTHONUNBUFFERED=1",
    ]

  def _run_submission_container(self, generate_policy_args: List[str], subdir: str, cpus: Optional[str] = None,
                                user: Optional[str] = None):
    """
    Runs the policy in the submission's container as `user` (None: from the image, see `submission_user`); stops it
    after RAILWAY_SUBMISSION_TIMEOUT seconds.

    On a timeout, the container is killed before the output is collected. With SUDO=true the process tree is
    `worker -> sudo -> docker run (client) ~> container N` (the container is the daemon's child): killing the process
    reaches only `sudo`, and the `docker` client keeps the output pipe open until container N has stopped. Waiting for
    the output first would block until the container ends by itself, and `docker kill` would come too late, or never.

    Call tree of a timeout::

      _run_submission_container(generate_policy_args, subdir)
      └── exec_with_logging([sudo] docker run --name N ..., timeout=RAILWAY_SUBMISSION_TIMEOUT,
          │                 on_timeout=lambda: _kill_container(N))
          ├── Popen(...)                                 starts: [sudo ->] docker run ~> container N
          ├── proc.communicate(timeout=...)              raises TimeoutExpired
          ├── on_timeout()
          │   └── _kill_container(N)
          │       └── exec_with_logging([sudo] docker kill N, timeout=60)
          │             the daemon kills container N -> the docker client exits -> the pipe closes
          ├── proc.kill()                                sudo exited already, or dies now
          ├── proc.communicate(timeout=DRAIN_SECONDS)    EOF at once: the output so far
          │   └── on TimeoutExpired (docker kill failed or hung): close the pipe, wait, drop the output
          ├── log the output                             what the container printed before it was killed
          └── raise TimeoutExpired
      └── raise RuntimeError("... ran longer than RAILWAY_SUBMISSION_TIMEOUT ...") -> FAILURE of the submission

    How long the stop takes after the timeout:

    =============================  ==============================  ==========================  ======================
    Case                           docker kill                     Drain                       Total after the timeout
    =============================  ==============================  ==========================  ======================
    SUDO=true, kill works          container stops, client exits   returns at once, output     about the docker kill
    SUDO=false, kill works         same                            same                        same
    docker kill fails or hangs     logged, after at most 60 s      gives up after              at most about 70 s
                                                                   DRAIN_SECONDS, no output
    =============================  ==============================  ==========================  ======================
    """
    # Every run writes into a folder of its own, never into a parent of another run's folder. Should a symlink still
    # be in the path (a layout change, a leftover), Docker would follow it and mount another folder: refuse. strict:
    # the folder (made by `mkdir -p` before) must exist here, else the check would pass on a path it can't see.
    data_volume = Path(DATA_VOLUME_MOUNTPATH).resolve(strict=True)
    if (data_volume / subdir).resolve(strict=True) != data_volume / subdir:
      raise RuntimeError(f"The run folder {subdir} contains a symlink: not mounted into the submission's container.")
    container_name = f"railway-submission-{uuid.uuid4()}"
    if user is None:
      user = submission_user(self._image_user(self.submission_data_url))
    args = self._submission_docker_args(container_name, subdir, cpus, user) + [
      self.submission_data_url,
      "flatland-trajectory-generate-from-policy",
    ] + generate_policy_args
    try:
      exec_with_logging(args if not SUDO else ["sudo"] + args, log_level_stdout=logging.DEBUG, timeout=RAILWAY_SUBMISSION_TIMEOUT,
                        on_timeout=lambda: self._kill_container(container_name))
    except subprocess.TimeoutExpired:
      raise RuntimeError(
        f"The submission's container ran longer than RAILWAY_SUBMISSION_TIMEOUT ({RAILWAY_SUBMISSION_TIMEOUT} s) and was killed.") from None

  @staticmethod
  def _image_user(image: str) -> str:
    """The image's `USER` (`Config.User`), empty when it names none. The image must be pulled."""
    args = ["docker", "image", "inspect", "--format", "{{.Config.User}}", image]
    stdout, _ = exec_with_logging(args if not SUDO else ["sudo"] + args, collect=True, timeout=60)
    return "".join(stdout).strip()

  @staticmethod
  def _kill_container(container_name: str):
    args = ["docker", "kill", container_name]
    try:
      exec_with_logging(args if not SUDO else ["sudo"] + args, timeout=60)
    except (RuntimeError, subprocess.TimeoutExpired) as e:
      logger.warning(f"Could not kill container {container_name}: {e}")

  def upload_and_empty_local(self, submission_id: str, scenario_id: str):
    data_volume = Path(DATA_VOLUME_MOUNTPATH)
    scenario_folder = data_volume / submission_id / self.test_id / scenario_id
    resolved_scenario_folder = scenario_folder.resolve()
    logger.info(f"Uploading {scenario_folder} to s3 {S3_BUCKET}/{AI4REALNET_S3_UPLOAD_ROOT}{scenario_folder.relative_to(data_volume)}")
    for f in scenario_folder.rglob("**/*"):
      # the submission writes into this folder: upload only regular files that stay inside it
      if f.is_symlink() or (f.exists() and not f.resolve().is_relative_to(resolved_scenario_folder)):
        logger.warning(f"Not uploading {f}: a symlink or outside {scenario_folder}.")
        continue
      if not f.is_file():
        continue
      relative_upload_key = str(f.relative_to(data_volume))
      s3_utils.upload_to_s3(f, relative_upload_key)
      print(relative_upload_key)
    logger.info(f"Deleting {scenario_folder} after uploading s3 {S3_BUCKET}/{AI4REALNET_S3_UPLOAD_ROOT}/{scenario_folder.relative_to(data_volume)}")
    # a bit hacky: in test_containers_railway, /app/data is mounted as root.
    for d in scenario_folder.iterdir():
      if d.is_dir() and not d.is_symlink():
        shutil.rmtree(d)
      else:
        d.unlink()
