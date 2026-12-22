# https://stackoverflow.com/questions/21953835/run-subprocess-and-print-output-to-logging
import logging
import subprocess
from io import TextIOWrapper, BytesIO
from typing import Callable, List, Optional

logger = logging.getLogger(__name__)

# How long to wait for the output of a timed-out command after `on_timeout` and the kill, see exec_with_logging.
DRAIN_SECONDS = 10


# https://stackoverflow.com/questions/21953835/run-subprocess-and-print-output-to-logging
def log_subprocess_output(pipe, level=logging.DEBUG, label="", collect: bool = False) -> Optional[List[str]]:
    s = []
    for line in pipe.readlines():
        logger.log(level, "[from subprocess %s] %s", label, line)
        if collect:
            s.append(line)
    if collect:
        return s
    return None


def exec_with_logging(exec_args: List[str], log_level_stdout=logging.DEBUG, log_level_stderr=logging.WARN, collect: bool = False,
                      timeout: Optional[float] = None, on_timeout: Optional[Callable[[], None]] = None):
    """
    Runs `exec_args` and logs its output.

    With `timeout` (seconds), a command still running then is stopped, in this order: `on_timeout` (e.g. `docker kill`
    of the container the command runs), then a kill of the process, then its output so far is collected for at most
    `DRAIN_SECONDS` and logged; then `subprocess.TimeoutExpired` is raised. The order matters under `sudo`: the kill
    reaches only `sudo`, while the process it started (a `docker` client) keeps the output pipe open until what it runs
    has stopped. See `AbtractTestRunnerRailway._run_submission_container` for the call tree.
    """
    logger.debug(f"/ Start %s", exec_args)
    stdout = stderr = None
    try:
        print(exec_args)
        proc = subprocess.Popen(exec_args, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        try:
            stdout, stderr = proc.communicate(timeout=timeout)
        except subprocess.TimeoutExpired:
            if on_timeout is not None:
                on_timeout()
            proc.kill()
            try:
                stdout, _ = proc.communicate(timeout=DRAIN_SECONDS)
            except subprocess.TimeoutExpired:
                # what the process started still holds the pipe: give up on the output rather than block
                proc.stdout.close()
                proc.wait()
                stdout = b""
            logger.warning("Timed out after %s s: %s", timeout, exec_args)
            log_subprocess_output(TextIOWrapper(BytesIO(stdout)), level=log_level_stdout, label=str(exec_args))
            raise
        stdo = log_subprocess_output(TextIOWrapper(BytesIO(stdout)), level=log_level_stdout, label=str(exec_args), collect=collect)
        stde = log_subprocess_output(TextIOWrapper(BytesIO(stderr)), level=log_level_stderr, label=str(exec_args), collect=collect)
        logger.debug("\\ End %s", exec_args)
        if proc.returncode != 0:
            raise RuntimeError(f"Failed to run {exec_args} with returncode={proc.returncode}. Stdout={stdout}. Stderr={stderr}")
        return stdo, stde
    except (OSError, subprocess.CalledProcessError) as exception:
        print("err")
        print(stderr)
        logger.error(stderr)
        raise RuntimeError(f"Failed to run {exec_args}. Stdout={stdout}. Stderr={stderr}") from exception