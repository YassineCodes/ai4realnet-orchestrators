"""
Entry point of the evaluator container of the robustness/resilience KPIs (KPI-DF-069 to
KPI-RF-078), see ROBUSTNESS_EVALUATOR_IMAGE in test_runner_robustness_resilience_kpi_069_077.py.

Reads the submission (.pkl or .zip) from stdin, runs the whole evaluation with every
attacker and writes `{"metrics": {metric_key: value}}` as JSON to stdout. Everything else
printed, by the framework or by the submission, goes to stderr, which the orchestrator logs.

    python -m ai4realnet_orchestrators.railway.robustness_eval \\
        --test-id <KPI test id> --scenario-id <id> --format pkl --episodes 50 < agent.pkl

Loading the submission runs any code it carries: run this only in that container.
"""

import argparse
import json
import logging
import os
import sys
import tempfile
from typing import Dict

SUBMISSION_ID = "evaluator"


def evaluate(test_id: str, scenario_id: str, submission_format: str, submission: bytes, episodes: int) -> Dict[str, float]:
    """All metrics of the submission, evaluated in this process."""
    import re

    from ai4realnet_orchestrators.railway import test_runner_robustness_resilience_kpi_069_077 as runner_module
    from ai4realnet_orchestrators.railway.test_runner_robustness_resilience_kpi_069_077 import MultiAttackerRobustnessTestRunner

    runner = MultiAttackerRobustnessTestRunner(test_id=test_id, scenario_ids=[scenario_id], benchmark_id=None)
    runner.EVALUATE_IN_PROCESS = True
    runner.NUM_EPISODES = episodes
    with tempfile.TemporaryDirectory() as tmp:
        path = os.path.join(tmp, f"submission.{submission_format}")
        with open(path, "wb") as f:
            f.write(submission)
        # the container is what isolates the submission: it trusts the one file it was given, as the local script does
        runner_module.TRUSTED_SUBMISSION_DATA_URL_REGEX = re.compile(re.escape(path))
        runner.init(submission_data_url=path, submission_id=SUBMISSION_ID)
        metrics = runner._run_complete_evaluation(scenario_id, SUBMISSION_ID)
    return {key: float(value) for key, value in metrics.items()}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--test-id", required=True)
    parser.add_argument("--scenario-id", required=True)
    parser.add_argument("--format", choices=["pkl", "zip"], required=True)
    parser.add_argument("--episodes", type=int, required=True)
    args = parser.parse_args(argv)

    # Keep stdout for the result alone: point fd 1 (and sys.stdout) at stderr.
    sys.stdout.flush()
    result = os.fdopen(os.dup(1), "w")
    os.dup2(2, 1)
    sys.stdout = sys.stderr
    logging.basicConfig(level=logging.INFO, stream=sys.stderr)

    submission = sys.stdin.buffer.read()
    metrics = evaluate(args.test_id, args.scenario_id, args.format, submission, args.episodes)
    with result:
        json.dump({"metrics": metrics}, result)
    return 0


if __name__ == "__main__":
    sys.exit(main())
