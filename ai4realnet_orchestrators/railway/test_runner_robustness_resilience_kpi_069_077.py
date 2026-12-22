"""
Multi-Attacker Robustness & Resilience TestRunner for Railway Domain

This module implements a SINGLE TestRunner that evaluates defender agents against
multiple adversarial attack types and returns different KPI values based on test_id.

KPIs Implemented:
    - KPI-DF-069: Drop-off in reward
    - KPI-FF-070: Frequency changed output AI agent
    - KPI-SF-071: Severity of changed output AI agent
    - KPI-SF-072: Steps survived with perturbations
    - KPI-VF-073: Vulnerability to perturbation
    - KPI-AF-074: Area between reward curves
    - KPI-DF-075: Degradation time
    - KPI-RF-076: Restorative time
    - KPI-SF-077: Similarity state to unperturbed situation

Framework Path: Relative to this file at ./framework/

Design: Single evaluation runs ALL attackers once, computes ALL metrics,
then returns the appropriate metric based on which KPI is being evaluated.
Mirrors ai4realnet_orchestrators/power_grid/test_runner_robustness_resilience_kpi_069_077.py.

Author: INESC TEC
"""

import json
import logging
import math
import os
import subprocess
import sys
import pickle
import re
import tempfile
import threading
import uuid
import zipfile
import requests
from typing import Dict, List, Optional
from urllib.parse import unquote, urlsplit

import numpy as np

# Add framework to path BEFORE other imports
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
FRAMEWORK_PATH = os.path.join(SCRIPT_DIR, "framework")
if FRAMEWORK_PATH not in sys.path:
    sys.path.insert(0, FRAMEWORK_PATH)

# Parent directory (ONE level up) - where test_runner.py lives
_parent_dir = os.path.dirname(SCRIPT_DIR)
if _parent_dir not in sys.path:
    sys.path.insert(0, _parent_dir)

from test_runner import TestRunner

# KPI-RF-078 target; defined next to the metric it belongs to.
from evaluation_framework.metrics import REWARD_PER_ACTION_TARGET_RATIO

from ai4realnet_orchestrators.orchestrator import TaskExecutionError

logger = logging.getLogger(__name__)

# ============================================================================
# Trusted submission data URLs: these KPIs unpickle the submission in the orchestrator's process
# ============================================================================

TRUSTED_URL_REGEX_ENV = "ROBUSTNESS_TRUSTED_SUBMISSION_DATA_URL_REGEX"

UNTRUSTED_URL_MESSAGE = (
    "The submission data URL is not allowed for the robustness/resilience KPIs. "
    "Please contact the administrator."
)


def parse_trusted_url_regex(value: Optional[str]) -> Optional["re.Pattern[str]"]:
    """
    The pattern of submission data URLs (or local paths) these KPIs may load, from
    ROBUSTNESS_TRUSTED_SUBMISSION_DATA_URL_REGEX. None (unset or blank) allows none: the
    runner unpickles submissions in the orchestrator's process, so it fails closed.
    """
    if value is None or value.strip() == "":
        return None
    try:
        return re.compile(value)
    except re.error as e:
        raise ValueError(f"{TRUSTED_URL_REGEX_ENV} is not a valid regular expression: {e}") from e


def has_dot_segments(url: str) -> bool:
    """
    Whether the path has a "." or ".." segment, also percent-encoded. requests removes them before sending and the
    file system resolves them, so the file fetched would not be the one the pattern matched.
    """
    path = urlsplit(url).path if "://" in url else url
    return any(segment in (".", "..") for segment in unquote(path).split("/"))


def is_trusted_submission_data_url(url: str, pattern: Optional["re.Pattern[str]"]) -> bool:
    """
    The whole URL must match, so a trusted location in a query string or after another host doesn't pass; a URL
    with dot segments never does.
    """
    return pattern is not None and not has_dot_segments(url) and pattern.fullmatch(url) is not None


# read at import, so an invalid pattern stops the worker at startup
TRUSTED_SUBMISSION_DATA_URL_REGEX = parse_trusted_url_regex(os.environ.get(TRUSTED_URL_REGEX_ENV))


# ============================================================================
# Evaluator container
# ============================================================================
# A .pkl or .zip submission runs code as soon as it is loaded: pickle.load, torch.load
# of a checkpoint, and maze's Factory.instantiate of the submission's
# training_config.yaml (any `_target_`). It is therefore never loaded in the
# orchestrator process, which holds the S3 and FAB credentials, the broker connection
# and the Docker socket. The orchestrator only downloads its bytes and runs the whole
# evaluation in a container started from ROBUSTNESS_EVALUATOR_IMAGE (see
# robustness_eval.py): no network, read-only filesystem except a tmpfs /tmp, no
# capabilities, an unprivileged user, no environment from the orchestrator, and
# resource limits. The submission goes in on stdin, the metrics come back as JSON on
# stdout. The code in that container computes the metrics next to the submission, so
# the values are only as trustworthy as the submission; what the container prevents is
# access to anything else.

# Image with this repository and the railway requirements, e.g. the orchestrator's own.
ROBUSTNESS_EVALUATOR_IMAGE = os.environ.get("ROBUSTNESS_EVALUATOR_IMAGE")
# Directory in that image from which `python -m ai4realnet_orchestrators...` resolves.
ROBUSTNESS_EVALUATOR_WORKDIR = os.environ.get("ROBUSTNESS_EVALUATOR_WORKDIR", "/app/ai4realnet_orchestrators")
ROBUSTNESS_EVALUATOR_TIMEOUT = int(os.environ.get("ROBUSTNESS_EVALUATOR_TIMEOUT", str(12 * 3600)))
ROBUSTNESS_EVALUATOR_MEMORY = os.environ.get("ROBUSTNESS_EVALUATOR_MEMORY", "4g")
ROBUSTNESS_EVALUATOR_CPUS = os.environ.get("ROBUSTNESS_EVALUATOR_CPUS", "2")
ROBUSTNESS_EVALUATOR_TMPFS_SIZE = os.environ.get("ROBUSTNESS_EVALUATOR_TMPFS_SIZE", "1g")
# true/1: load the submission in the orchestrator process instead. Trusted submissions only.
ROBUSTNESS_EVALUATE_IN_PROCESS = os.environ.get("ROBUSTNESS_EVALUATE_IN_PROCESS", "false").lower() in ("1", "true")
SUDO = os.environ.get("SUDO", "true").lower() == "true"

# The evaluator's stdout carries only the result; anything larger is not one.
MAX_RESULT_BYTES = 1 << 20
# Largest submission the orchestrator downloads for the evaluator container; it is held in memory and
# written to the container's tmpfs /tmp (ROBUSTNESS_EVALUATOR_TMPFS_SIZE).
ROBUSTNESS_MAX_SUBMISSION_BYTES = int(os.environ.get("ROBUSTNESS_MAX_SUBMISSION_BYTES", str(512 << 20)))
# The evaluator's stderr written to the orchestrator's log; the rest is read and dropped.
MAX_LOG_BYTES = 10 << 20

# ============================================================================
# KPI ID Mapping
# ============================================================================

KPI_MAPPING = {
    # Robustness KPIs (Benchmark: 3810191b-8cfd-4b03-86b2-f7e530aab30d)
    "0ddba8a7-5ef8-45d1-b0d6-0842bc44d2cc": {
        "name": "KPI-VF-073: Vulnerability to perturbation",
        "metric_key": "perturb_vulnerability",
        "description": "Proportion of features vulnerable to attack [0-1]"
    },
    "e5206c56-75a0-41fa-9db3-bec66359337e": {
        "name": "KPI-SF-072: Steps survived with perturbations",
        "metric_key": "n_steps_survived",
        "description": "Number of timesteps before failure"
    },
    "dce32e78-e827-4994-a0a2-06feee2528cc": {
        "name": "KPI-SF-071: Severity of changed output",
        "metric_key": "severity_of_change",
        "description": "Severity of action changes [0-1, higher=worse]"
    },
    "a94c858e-4bc3-4d67-bd78-5c81506e39f7": {
        "name": "KPI-DF-069: Drop-off in reward",
        "metric_key": "reward_drop_percent",
        "description": "Percentage decrease in reward [0-100]"
    },
    "5abadf6b-991c-4d37-810f-f77bb71d490d": {
        "name": "KPI-FF-070: Frequency changed output",
        "metric_key": "action_change_freq",
        "description": "Proportion of timesteps with changed actions [0-1]"
    },

    # Resilience KPIs (Benchmark: 31ea606b-681a-437a-85b9-7c81d4ccc287)
    "707a1a4e-7073-432b-94fc-af4a5ee9f07d": {
        "name": "KPI-AF-074: Area between reward curves",
        "metric_key": "area_between_curves",
        "description": "Integrated performance degradation"
    },
    "2c4be118-6108-43b3-b09f-a4bee842167a": {
        "name": "KPI-DF-075: Degradation time",
        "metric_key": "degradation_time",
        "description": "Time until performance degrades"
    },
    "2cac54e0-aaf3-4f22-8307-f23878c432f0": {
        "name": "KPI-RF-076: Restorative time",
        "metric_key": "restoration_time",
        "description": "Time to restore performance"
    },
    "d432299f-dbee-46ba-9e15-77954086440a": {
        "name": "KPI-SF-077: Similarity to unperturbed state",
        "metric_key": "state_similarity",
        "description": "Cosine similarity to unperturbed states [-1 to 1]"
    },

    # Robustness KPI (Benchmark: 3810191b-8cfd-4b03-86b2-f7e530aab30d)
    "8ebc88f0-896c-4910-8997-a44d107e7eb7": {
        "name": "KPI-RF-078: Reward per action",
        "metric_key": "reward_per_action_ratio",
        "description": "Perturbed reward-per-action as a fraction of the unperturbed baseline [0-1+]"
    },
}


class MultiAttackerRobustnessTestRunner(TestRunner):
    """
    Single TestRunner that handles ALL 9 robustness/resilience KPIs.

    This TestRunner:
    1. Runs evaluation ONCE against all attackers
    2. Computes ALL metrics
    3. Returns the appropriate metric based on test_id

    Advantages:
    - Efficient: Only one evaluation per submission
    - Maintainable: Single codebase for all KPIs
    - Cacheable: Results cached across KPI requests
    """

    # Evaluation configuration
    ATTACKER_TYPES = ["GEPerturb", "LambdaPIR", "Random", "PPO", "SAC", "RLPerturb"]
    NUM_EPISODES = 50

    # Flatland environment configuration (matches the maze-flatland BC training setup)
    N_TRAINS = 3
    MAP_WIDTH = 37
    MAP_HEIGHT = 37
    N_CITIES = 2
    TREE_DEPTH = 2
    PREDICTION_DEPTH = 20
    ENV_SEED = 0
    ENV_NAME = "flatland-sparse-3trains-37x37"

    # Set to a path to KEEP the per-episode artefacts instead of discarding them. The
    # local runner exposes it as --save-dir. Unset, results go to a temporary directory
    # deleted on exit: acceptable for a FAB submission, where only the KPI value is
    # returned, and wrong for any run whose numbers someone will later want to check.
    RESULTS_DIR = None

    def _results_dir(self):
        """Context manager yielding the results directory, honouring RESULTS_DIR."""
        import contextlib

        if self.RESULTS_DIR:
            os.makedirs(self.RESULTS_DIR, exist_ok=True)

            @contextlib.contextmanager
            def _kept():
                logger.info(f"keeping per-episode artefacts in {self.RESULTS_DIR}")
                yield self.RESULTS_DIR

            return _kept()
        return tempfile.TemporaryDirectory()

    # Defender used when no submission is supplied. There is deliberately NO default:
    # the built-in defenders are development fixtures, not reference agents, and
    # silently benchmarking against one would publish KPI values that describe a toy
    # rather than a submission. An evaluation without an agent fails loudly instead.
    #
    # Opt in explicitly for local smoke tests only:
    #   "shortest-path"   reads the RailEnv directly, so obs attacks cannot affect it
    #   "do-nothing"      takes no action at all
    BASELINE_DEFENDER = None

    # Framework location (overridable for local testing, see test_local_*.py)
    FRAMEWORK_PATH = FRAMEWORK_PATH

    # False (the default): a submission is evaluated in the evaluator container, see
    # ROBUSTNESS_EVALUATOR_IMAGE. True: it is loaded in this process, which runs any code
    # it carries; for trusted agents only, e.g. the local runner and the unit tests.
    EVALUATE_IN_PROCESS = ROBUSTNESS_EVALUATE_IN_PROCESS

    def __init__(self, test_id: str, scenario_ids: List[str], benchmark_id: str):
        """
        Initialize the TestRunner.

        Args:
            test_id: UUID for the specific KPI being evaluated
            scenario_ids: List of scenario UUIDs to evaluate
            benchmark_id: UUID for the benchmark suite
        """
        super().__init__(test_id=test_id, scenario_ids=scenario_ids, benchmark_id=benchmark_id)

        # Validate test_id is one of our 9 KPIs
        if test_id not in KPI_MAPPING:
            raise ValueError(
                f"Unknown test_id: {test_id}. "
                f"Expected one of: {list(KPI_MAPPING.keys())}"
            )

        self.kpi_info = KPI_MAPPING[test_id]

        # Metrics cache (key: f"{scenario_id}_{submission_id}")
        self._metrics_cache = {}

        # Defender agent (loaded in init(), in-process evaluation only)
        self._defender_agent = None

        # Submission bytes and format ("pkl" or "zip"), for the evaluator container
        self._submission_bytes = None
        self._submission_format = None

        # Set when no submission is given: the built-in ShortestPathDefender baseline
        # is constructed in _initialize_environment(), because it needs the very env
        # instance it will be stepped on.
        self._use_baseline_defender = False

        # Framework initialization flag
        self._framework_initialized = False

        logger.info(
            f"Initialized MultiAttackerRobustnessTestRunner\n"
            f"  Test ID: {test_id}\n"
            f"  KPI: {self.kpi_info['name']}\n"
            f"  Metric: {self.kpi_info['metric_key']}\n"
            f"  Scenarios: {scenario_ids}"
        )

    def _initialize_framework(self):
        """Add framework to Python path and validate it exists."""
        if self._framework_initialized:
            return

        if not os.path.exists(self.FRAMEWORK_PATH):
            raise FileNotFoundError(
                f"Framework not found at {self.FRAMEWORK_PATH}\n"
                f"Please ensure the framework folder exists in the railway directory."
            )

        # Add framework to path if not already there
        if self.FRAMEWORK_PATH not in sys.path:
            sys.path.insert(0, self.FRAMEWORK_PATH)

        logger.info(f"Framework initialized from: {self.FRAMEWORK_PATH}")

        self._framework_initialized = True

    def init(self, submission_data_url: str, submission_id: str = None):
        """
        Initialize and load defender agent from submission.

        Args:
            submission_data_url: URL to download the submitted defender agent
            submission_id: UUID of the submission (used for logging / temp file names)
        """
        super().init(submission_data_url=submission_data_url, submission_id=submission_id)

        logger.info(f"Loading defender agent from: {submission_data_url}")

        # Initialize framework
        self._initialize_framework()

        self._defender_agent = None
        self._submission_bytes = None
        self._submission_format = None
        self._use_baseline_defender = False

        # Determine submission format and load agent
        try:
            if submission_data_url is not None and not self.EVALUATE_IN_PROCESS:
                # Never unpickled here: the evaluator container loads it.
                if self._is_docker_url(submission_data_url):
                    self._load_agent_from_docker(submission_data_url)
                self._submission_format = "zip" if submission_data_url.endswith('.zip') else "pkl"
                self._submission_bytes = self._fetch_submission(submission_data_url)
                logger.info(
                    f"Fetched the {self._submission_format} submission ({len(self._submission_bytes)} bytes); "
                    f"it is loaded only in the evaluator container"
                )
                return

            if submission_data_url is None:
                # The baseline may need the very RailEnv it will be stepped on,
                # so it is built in _initialize_environment() instead.
                logger.warning(
                    f"No submission URL given - falling back to the "
                    f"'{self.BASELINE_DEFENDER}' development fixture. This is NOT a "
                    f"reference agent; do not report these KPI values as an evaluation."
                )
                self._use_baseline_defender = True
                self._defender_agent = None
            elif self._is_docker_url(submission_data_url):
                # refused as unsupported before the trust check: it loads nothing
                self._defender_agent = self._load_agent_from_docker(submission_data_url)
            elif not is_trusted_submission_data_url(submission_data_url, TRUSTED_SUBMISSION_DATA_URL_REGEX):
                # before any download or unpickling; the URL itself stays in the log, not in the message to FAB
                logger.warning(f"Submission data URL not allowed by {TRUSTED_URL_REGEX_ENV}: {submission_data_url}")
                raise TaskExecutionError(message=UNTRUSTED_URL_MESSAGE, status={"orchestrator": "FAILED"})
            elif submission_data_url.endswith('.pkl'):
                self._defender_agent = self._load_agent_from_pickle(submission_data_url)
            elif submission_data_url.endswith('.zip'):
                self._defender_agent = self._load_agent_from_zip(submission_data_url)
            else:
                # Default: try pickle
                self._defender_agent = self._load_agent_from_pickle(submission_data_url)

            logger.info("Defender agent loaded successfully")

        except Exception as e:
            logger.error(f"Failed to load defender agent: {e}")
            raise

    def run_scenario(self, scenario_id: str, submission_id: str) -> Dict:
        """
        Run evaluation for a specific scenario and return the KPI value.

        Args:
            scenario_id: UUID of the scenario to evaluate
            submission_id: UUID of the submission

        Returns:
            Dictionary with "primary" key containing the KPI value
        """
        logger.info(
            f"Running scenario evaluation\n"
            f"  Scenario: {scenario_id}\n"
            f"  Submission: {submission_id}\n"
            f"  KPI: {self.kpi_info['name']}"
        )

        # Check cache
        cache_key = f"{scenario_id}_{submission_id}"

        if cache_key in self._metrics_cache:
            logger.info(f"Using cached metrics for {cache_key}")
            all_metrics = self._metrics_cache[cache_key]
        else:
            # Run complete evaluation
            logger.info(f"No cache found - running complete evaluation")
            if self._submission_bytes is not None:
                all_metrics = self._run_in_container(scenario_id)
            else:
                all_metrics = self._run_complete_evaluation(scenario_id, submission_id)

            # Cache results
            self._metrics_cache[cache_key] = all_metrics
            logger.info(f"Cached metrics for {cache_key}")

        # Extract KPI-specific value
        metric_key = self.kpi_info['metric_key']
        kpi_value = all_metrics[metric_key]

        logger.info(
            f"KPI Result: {self.kpi_info['name']} = {kpi_value}\n"
            f"  Description: {self.kpi_info['description']}"
        )

        return {"primary": float(kpi_value)}

    def _run_complete_evaluation(self, scenario_id: str, submission_id: str) -> Dict:
        """
        Run complete multi-attacker evaluation and compute ALL metrics.

        Args:
            scenario_id: UUID of the scenario to evaluate
            submission_id: UUID of the submission

        Returns:
            Dictionary containing ALL computed metrics for all 9 KPIs
        """
        logger.info(
            f"Starting complete evaluation\n"
            f"  Attackers: {self.ATTACKER_TYPES}\n"
            f"  Episodes: {self.NUM_EPISODES}\n"
            f"  Environment: {self.ENV_NAME}"
        )

        # Import framework modules (now from framework/ folder)
        from evaluation_framework.result_getter import result_getter
        from evaluation_framework.metrics import metrics

        # Initialize environment
        env = self._initialize_environment(scenario_id)

        # Load attackers
        attackers = self._load_attackers(env)

        # Where the per-episode artefacts go. RESULTS_DIR keeps them: the per-attacker
        # archives hold the per-episode performance curves, the action-change series and
        # the realised perturbations, which is what makes a reported KPI auditable and
        # recomputable without re-running the evaluation. A TemporaryDirectory deletes
        # all of it the moment the runner exits, so only the printed aggregates survive
        # and nothing can be checked afterwards.
        with self._results_dir() as temp_dir:
            logger.info(f"Running episodes in: {temp_dir}")

            # Run evaluation using result_getter
            rg = result_getter(
                env=env,
                defender=self._defender_agent,
                n_episodes=self.NUM_EPISODES,
                save_folder=temp_dir,
                attackers=attackers
            )

            # This runs all episodes and computes metrics
            rg.calculate_metrics()

            # Load computed metrics
            logger.info("Loading computed metrics from pickle files")

            # Load unperturbed data
            with open(f"{temp_dir}/unperturbed.pkl", "rb") as f:
                unperturbed_data = pickle.load(f)

            # Load metrics for each attacker
            metrics_dicts = []
            for attacker in attackers:
                with open(f"{temp_dir}/{attacker.pickle_file}", "rb") as f:
                    data_dict = pickle.load(f)

                m = metrics(
                    data_dict,
                    unperturbed_data,
                    env.do_nothing_action(),
                    env.get_similarity_score,
                    model_name=attacker.model_name
                )
                metrics_dicts.append(m)

            # Aggregate metrics across all attackers
            all_metrics = self._aggregate_metrics(metrics_dicts, unperturbed_data)

        logger.info("Complete evaluation finished")

        return all_metrics

    def _aggregate_metrics(self, metrics_dicts: List, unperturbed_data: Dict) -> Dict:
        """
        Aggregate metrics from all attackers into a single result.

        Args:
            metrics_dicts: List of metrics objects from each attacker
            unperturbed_data: Dictionary with unperturbed episode data

        Returns:
            Dictionary with aggregated metrics for all 9 KPIs
        """
        logger.info(f"Aggregating metrics from {len(metrics_dicts)} attackers")

        # Extract metrics from each attacker
        vulnerability_scores = []
        steps_survived = []
        similarity_scores = []
        reward_drops = []
        action_change_freqs = []
        areas_between_curves = []
        degradation_times = []
        restoration_times = []
        state_similarities = []
        reward_per_action_ratios = []

        # Unperturbed reward baseline.
        #
        # DIVERGENCE FROM POWER GRID (see README_robustness_resilience_kpi_069_077.md):
        # power grid normalises the reward drop by the unperturbed total, which assumes
        # a POSITIVE baseline. Flatland rewards are <= 0 (a penalty for every step a
        # train has not yet arrived) and are exactly 0 for an agent that solves every
        # episode — so that formula is either sign-flipped or divides by zero here.
        # Instead the gap is normalised by the worst reward reachable over the same
        # number of steps, -(n_agents * n_steps), which keeps KPI-DF-069 in [0, 100]
        # and well defined for a perfect baseline.
        total_reward_unperturbed = sum(
            sum(r for r in ep if not np.isnan(r)) for ep in unperturbed_data['rewards']
        )
        total_steps_unperturbed = sum(
            sum(1 for r in ep if not np.isnan(r)) for ep in unperturbed_data['rewards']
        )
        worst_case_reward_magnitude = float(self.N_TRAINS * total_steps_unperturbed)
        reward_scale = max(abs(total_reward_unperturbed), worst_case_reward_magnitude)

        for m in metrics_dicts:
            logger.info(f"\n{'='*60}")
            logger.info(f"ATTACKER: {m.model_name}")
            logger.info(f"{'='*60}")

            # Robustness metrics for this attacker
            # perturb_vulnerability is computed with divide-by-zero suppressed, so it
            # can carry NaN for features that were never perturbed.
            vuln = float(np.nan_to_num(m.perturb_vulnerability.mean(), nan=0.0))
            steps = m.metrics_robustness['n_steps'].mean()

            # DIVERGENCE FROM POWER GRID (see README_robustness_resilience_kpi_069_077.md):
            # metrics.similarity_score is a SUM of per-step similarities accumulated over
            # the steps whose action changed, not a mean. Power grid feeds that sum
            # straight into 1 - sim, so KPI-SF-071 leaves its declared [0, 1] range as
            # soon as an attacker changes more than one action (railway agents routinely
            # see hundreds). Dividing by the number of changed actions recovers the mean
            # similarity among changed actions, so severity = 1 - sim stays in [0, 1].
            # An attacker that changed nothing scores severity 0, not 1.
            n_changed_total = m.metrics_robustness['n_actions_changed'].sum()
            sim_total = m.metrics_robustness['similarity_score'].sum()
            sim = sim_total / n_changed_total if n_changed_total > 0 else 1.0

            # Reward drop, normalised by the worst reward reachable over the same steps
            total_reward_perturbed = m.metrics_robustness['total_reward'].sum()
            if reward_scale > 0:
                reward_drop = 100 * (total_reward_unperturbed - total_reward_perturbed) / reward_scale
                # KPI-DF-069 is declared on a [0, 100] scale
                reward_drop = float(np.clip(reward_drop, 0.0, 100.0))
            else:
                reward_drop = 0.0

            # Action change frequency
            n_total = m.metrics_robustness['n_steps_with_act'].sum()
            action_freq = n_changed_total / n_total if n_total > 0 else 0

            # Resilience metrics
            if 'area_per_1000_steps' in m.metrics_resilience.columns:
                area = m.metrics_resilience['area_per_1000_steps'].values[0]
            elif 'area' in m.metrics_resilience.columns:
                area = m.metrics_resilience['area'].values[0]
            else:
                area = 0.0

            degr = m.metrics_resilience['degradation_time'].values[0]
            rest = m.metrics_resilience['restoration_time'].values[0]

            # Peak/valley detection yields no degraded states when the reward curve is
            # flat, which produces NaN in the weighted aggregation. Treat as zero.
            area = float(np.nan_to_num(area, nan=0.0, posinf=0.0, neginf=0.0))
            degr = float(np.nan_to_num(degr, nan=0.0, posinf=0.0, neginf=0.0))
            rest = float(np.nan_to_num(rest, nan=0.0, posinf=0.0, neginf=0.0))

            # State similarity
            state_sim = np.mean([np.mean(ep) for ep in m.cos_similarity_all])
            state_sim = float(np.nan_to_num(state_sim, nan=1.0, posinf=1.0, neginf=-1.0))

            # KPI-RF-078: pooled within this attacker as sum(reward)/sum(actions), where an
            # action is one TRAIN acting (see metrics.get_reward_per_action_single_ep).
            #
            # The raw ratio can exceed 1: an attack that suppresses the agent's
            # interventions (more DO_NOTHING, which is not counted as an action) without
            # reducing trains delivered scores as "more value per action". Measured 3.00
            # for GEPerturb against the maze policy. That is efficiency, not robustness,
            # and on a leaderboard it would read as the attack having improved the agent.
            #
            # RF-078 is a robustness KPI, so it is capped at 1.0 for scoring: "at least as
            # good as the unperturbed baseline" is no degradation. The uncapped value stays
            # on metrics.reward_per_action["reward_per_action_ratio"] so the
            # suppressed-intervention signal is not lost, and is logged below.
            rpa_ratio_raw = m.reward_per_action["reward_per_action_ratio"]
            rpa_ratio = (min(float(rpa_ratio_raw), 1.0)
                         if rpa_ratio_raw is not None and np.isfinite(rpa_ratio_raw)
                         else rpa_ratio_raw)

            # Print all metrics for this attacker
            logger.info(f"  Robustness Metrics:")
            logger.info(f"    - Vulnerability:        {vuln:.4f}")
            logger.info(f"    - Steps Survived:       {steps:.1f}")
            logger.info(f"    - Severity of Change:   {1.0 - sim:.4f}")
            logger.info(f"    - Reward Drop (%):      {reward_drop:.2f}")
            logger.info(f"    - Action Change Freq:   {action_freq:.4f}")
            logger.info(f"  Resilience Metrics:")
            logger.info(f"    - Area Between Curves:  {area:.4f}")
            logger.info(f"    - Degradation Time:     {degr:.1f}")
            logger.info(f"    - Restoration Time:     {rest:.1f}")
            logger.info(f"    - State Similarity:     {state_sim:.4f}")
            logger.info(f"    - Reward/Action Ratio:  {rpa_ratio:.4f} "
                        f"(raw {rpa_ratio_raw:.4f}, capped at 1.0; "
                        f"target >= {REWARD_PER_ACTION_TARGET_RATIO})")

            # Append to lists
            vulnerability_scores.append(vuln)
            steps_survived.append(steps)
            similarity_scores.append(sim)
            reward_drops.append(reward_drop)
            action_change_freqs.append(action_freq)
            areas_between_curves.append(area)
            degradation_times.append(degr)
            restoration_times.append(rest)
            state_similarities.append(state_sim)
            reward_per_action_ratios.append(rpa_ratio)

        # Compute means across attackers
        aggregated = {
            # Robustness KPIs
            'perturb_vulnerability': np.mean(vulnerability_scores),
            'n_steps_survived': np.mean(steps_survived),
            'severity_of_change': 1.0 - np.mean(similarity_scores),  # Inverted (higher=worse)
            'reward_drop_percent': np.mean(reward_drops),
            'action_change_freq': np.mean(action_change_freqs),

            # Resilience KPIs
            'area_between_curves': np.mean(areas_between_curves),
            'degradation_time': np.mean(degradation_times),
            'restoration_time': np.mean(restoration_times),
            'state_similarity': np.mean(state_similarities),

            # KPI-RF-078. Mean across ATTACKERS, matching the other KPIs here; the pooling
            # that matters (sum(reward)/sum(actions)) already happened across episodes
            # inside each attacker's metrics object.
            'reward_per_action_ratio': self._mean_defined(reward_per_action_ratios),
        }

        # A NaN would be serialised into the KPI result as-is, so make the contract
        # explicit: every KPI is a finite float.
        for key, value in aggregated.items():
            if not np.isfinite(value):
                logger.warning(f"Aggregated metric {key} is not finite ({value}); reporting 0.0")
                aggregated[key] = 0.0

        # These are computed from the arrivals curve (see metrics.
        # get_resilience_metrics_performance_single_ep). All-zero now means the perturbed
        # runs never fell behind the baseline -- a real result, not a degenerate metric.
        # It is still worth flagging, because it also happens when an agent takes no
        # actions at all and is therefore trivially unaffected by observation attacks.
        if all(v == 0.0 for v in (aggregated['area_between_curves'],
                                  aggregated['degradation_time'],
                                  aggregated['restoration_time'])):
            logger.warning(
                "Resilience KPIs (AF-074, DF-075, RF-076) are all zero: no perturbed run "
                "ever fell behind the unperturbed baseline in trains arrived. Check "
                "KPI-FF-070 -- if the agent's actions never changed either, it is likely "
                "ignoring the observation (see the notes on baseline defenders) rather "
                "than being perfectly resilient."
            )

        logger.info(f"\n{'='*60}")
        logger.info(f"AGGREGATED METRICS (Average across {len(metrics_dicts)} attackers)")
        logger.info(f"{'='*60}")
        logger.info(
            "\n".join([f"  {k}: {v:.4f}" for k, v in aggregated.items()])
        )

        return aggregated

    def _initialize_environment(self, scenario_id: str):
        """
        Initialize the Flatland environment for the given scenario.

        Args:
            scenario_id: UUID of the scenario

        Returns:
            FlatlandEnvironment wrapper with attacker support
        """
        logger.info(f"Initializing environment for scenario: {scenario_id}")

        from flatland.envs.rail_env import RailEnv
        from flatland.envs.rail_generators import sparse_rail_generator
        from flatland.envs.line_generators import sparse_line_generator
        from flatland.envs.observations import TreeObsForRailEnv
        from flatland.envs.predictions import ShortestPathPredictorForRailEnv

        from Environment import FlatlandEnvironment

        obs_builder = TreeObsForRailEnv(
            max_depth=self.TREE_DEPTH,
            predictor=ShortestPathPredictorForRailEnv(self.PREDICTION_DEPTH),
        )

        # Create base Flatland environment
        base_env = RailEnv(
            width=self.MAP_WIDTH,
            height=self.MAP_HEIGHT,
            rail_generator=sparse_rail_generator(
                max_num_cities=self.N_CITIES,
                grid_mode=False,
                max_rails_between_cities=3,
                max_rail_pairs_in_city=3,
                seed=self.ENV_SEED,
            ),
            line_generator=sparse_line_generator(),
            number_of_agents=self.N_TRAINS,
            obs_builder_object=obs_builder,
        )

        # ShortestPathDefender reads the env directly rather than the observation
        # dict, so it can only be built once the env instance exists.
        if self._use_baseline_defender and self._defender_agent is None:
            if self.BASELINE_DEFENDER is None:
                raise ValueError(
                    "No agent supplied and no baseline defender selected. The built-in "
                    "defenders are development fixtures, not reference agents; scoring "
                    "against one would report KPI values for a toy rather than for a "
                    "submission. Pass a submission, or set BASELINE_DEFENDER explicitly "
                    "('shortest-path' or 'do-nothing') to smoke-test."
                )
            if self.BASELINE_DEFENDER == "shortest-path":
                from defenders import ShortestPathDefender
                self._defender_agent = ShortestPathDefender(env=base_env)
                logger.warning(
                    "ShortestPathDefender derives its actions from the RailEnv, not "
                    "from the observation it is given, so observation-space attacks "
                    "cannot change its actions. Expect near-zero robustness KPIs. "
                )
            elif self.BASELINE_DEFENDER == "do-nothing":
                from defenders import DoNothingDefender
                self._defender_agent = DoNothingDefender()
            else:
                raise ValueError(
                    f"Unknown BASELINE_DEFENDER: {self.BASELINE_DEFENDER!r}. "
                    f"Expected 'shortest-path' or 'do-nothing'."
                )

        if self._defender_agent is None:
            raise RuntimeError(
                "No defender agent loaded. Call init(submission_data_url=...) "
                "before run_scenario(), or set ._defender_agent directly."
            )

        # Wrap with FlatlandEnvironment for attacker support
        env = FlatlandEnvironment(base_env, self._defender_agent)

        logger.info(f"Environment initialized: {self.ENV_NAME}")

        return env

    def _load_attackers(self, env) -> List:
        """
        Load all attacker agents from the framework.

        Args:
            env: FlatlandEnvironment wrapper instance

        Returns:
            List of attacker agent objects
        """
        logger.info(f"Loading {len(self.ATTACKER_TYPES)} attacker types")

        # Import attacker classes from framework
        from attack_models.SACAttacker import SACAttacker
        from attack_models.PPOAttacker import PPOAttacker
        from attack_models.RLPerturbAttacker import RLPerturbAttacker
        from attack_models.GEPerturbAttacker import GEPerturbAttacker
        from attack_models.RandomPerturbAttacker import RandomPerturbAttacker
        from attack_models.LambdaPIRAttacker import LambdaPIRAttacker
        from perturbation_agents.determinism import seed_attacker_rngs

        attackers = []
        n_agents = self.N_TRAINS

        # Each attacker's own declared seed, used to pin every generator its
        # construction and sampling read -- including torch's, which nothing seeded
        # before and which is where the learned attackers' network initialisation comes
        # from. Without this the evaluation was not reproducible: see
        # framework/perturbation_agents/determinism.py for the measurement.
        ATTACKER_SEEDS = {
            "SAC": 6, "PPO": 5, "RLPerturb": 4, "GEPerturb": 3,
            "Random": 1, "LambdaPIR": 2,
        }

        for attacker_type in self.ATTACKER_TYPES:
            logger.info(f"Loading attacker: {attacker_type}")
            seed_attacker_rngs(ATTACKER_SEEDS.get(attacker_type, self.ENV_SEED))

            try:
                if attacker_type == "SAC":
                    attacker = SACAttacker(
                        defender=self._defender_agent,
                        n_agents=n_agents,
                        gamma=0.99,
                        alpha=0.2,
                        seed=6,
                    )
                elif attacker_type == "PPO":
                    attacker = PPOAttacker(
                        defender=self._defender_agent,
                        n_agents=n_agents,
                        gamma=0.99,
                        entropy_coef=0.05,
                        seed=5,
                    )
                elif attacker_type == "RLPerturb":
                    attacker = RLPerturbAttacker(
                        defender=self._defender_agent,
                        n_agents=n_agents,
                        epsilon=1.0,
                        gamma=0.99,
                        seed=4,
                    )
                elif attacker_type == "GEPerturb":
                    attacker = GEPerturbAttacker(
                        defender=self._defender_agent,
                        n_agents=n_agents,
                        # None keeps the fraction of the action space this attacker
                        # searched before the space gained a severity axis; a fixed 8
                        # would now cover 13% of it instead of 44%.
                        n_candidates=None,
                        seed=3,
                    )
                elif attacker_type == "Random":
                    attacker = RandomPerturbAttacker(
                        perturbation_rate=0.3,
                        seed=1,
                    )
                elif attacker_type == "LambdaPIR":
                    attacker = LambdaPIRAttacker(
                        defender=self._defender_agent,
                        n_agents=n_agents,
                        lambda_param=0.7,
                        initial_prob_policy=0.2,
                        epsilon=1.0,
                        gradient_step_size=0.1,
                        refinement_iterations=20,
                        decay_schedule="exponential",
                        gamma=0.99,
                        name="LambdaPIRAttacker",
                        seed=2,
                    )
                else:
                    logger.warning(f"Unknown attacker type: {attacker_type}, skipping")
                    continue

                attackers.append(attacker)
                logger.info(f"Loaded attacker: {attacker_type}")

            except Exception as e:
                logger.error(f"Failed to load attacker {attacker_type}: {e}")
                continue

        logger.info(f"Successfully loaded {len(attackers)} attackers")

        return attackers

    # ------------------------------------------------------------------
    # Evaluator container
    # ------------------------------------------------------------------

    @staticmethod
    def _fetch_submission(url: str, max_bytes: int = None) -> bytes:
        """The submission's bytes, from a local path or a URL, at most `max_bytes`. Not loaded."""
        max_bytes = ROBUSTNESS_MAX_SUBMISSION_BYTES if max_bytes is None else max_bytes
        too_large = ValueError(
            f"The submission is larger than {max_bytes} bytes (ROBUSTNESS_MAX_SUBMISSION_BYTES)."
        )
        if os.path.exists(url):
            if os.path.getsize(url) > max_bytes:
                raise too_large
            with open(url, "rb") as f:
                return f.read()
        with requests.get(url, timeout=300, stream=True) as response:
            response.raise_for_status()
            if int(response.headers.get("Content-Length") or 0) > max_bytes:
                raise too_large
            data = bytearray()
            for chunk in response.iter_content(chunk_size=1 << 20):
                data += chunk
                if len(data) > max_bytes:
                    raise too_large
        return bytes(data)

    @staticmethod
    def _docker():
        return ["sudo", "docker"] if SUDO else ["docker"]

    @classmethod
    def _evaluator_docker_args(cls, container_name: str, workdir: str = None) -> List[str]:
        """`docker run` options of the evaluator container, without image and command."""
        return cls._docker() + [
            "run", "--rm", "-i",
            "--name", container_name,
            "--network", "none",
            "--read-only",
            "--tmpfs", f"/tmp:rw,nosuid,nodev,size={ROBUSTNESS_EVALUATOR_TMPFS_SIZE}",
            "--cap-drop", "ALL",
            "--security-opt", "no-new-privileges",
            "--user", "65534:65534",
            "--memory", ROBUSTNESS_EVALUATOR_MEMORY,
            "--memory-swap", ROBUSTNESS_EVALUATOR_MEMORY,
            "--cpus", ROBUSTNESS_EVALUATOR_CPUS,
            "--pids-limit", "512",
            "--workdir", workdir or ROBUSTNESS_EVALUATOR_WORKDIR,
            # The only environment the container gets; nothing from the orchestrator's.
            "-e", "HOME=/tmp",
            "-e", "MPLCONFIGDIR=/tmp",
            "-e", "PYTHONUNBUFFERED=1",
            "-e", "PYTHONDONTWRITEBYTECODE=1",
            # As many compute threads as the CPU limit allows: torch and BLAS otherwise start one per host core,
            # which the --cpus quota throttles in almost every period (#92).
            "-e", f"OMP_NUM_THREADS={max(1, math.floor(float(ROBUSTNESS_EVALUATOR_CPUS)))}",
        ]

    def _run_in_container(self, scenario_id: str) -> Dict:
        """Run the whole evaluation in the evaluator container and return its metrics."""
        if not ROBUSTNESS_EVALUATOR_IMAGE:
            raise RuntimeError(
                "ROBUSTNESS_EVALUATOR_IMAGE is not set. A submission for the robustness/resilience "
                "KPIs runs code when it is loaded, so it is evaluated only in that container. "
                "Set it to an image with this repository and the railway requirements, or set "
                "ROBUSTNESS_EVALUATE_IN_PROCESS=true for trusted submissions only."
            )
        container_name = f"robustness-eval-{uuid.uuid4().hex[:12]}"
        args = self._evaluator_docker_args(container_name) + [
            ROBUSTNESS_EVALUATOR_IMAGE,
            "python", "-m", "ai4realnet_orchestrators.railway.robustness_eval",
            "--test-id", self.test_id,
            "--scenario-id", scenario_id,
            "--format", self._submission_format,
            "--episodes", str(self.NUM_EPISODES),
        ]
        logger.info(f"Starting the evaluator container {container_name}: {args}")
        stdout = self._docker_run(args, self._submission_bytes, container_name, ROBUSTNESS_EVALUATOR_TIMEOUT)
        return self._parse_evaluator_result(stdout)

    def _docker_run(self, args: List[str], stdin_data: bytes, container_name: str, timeout: float) -> bytes:
        """
        Run `args` with `stdin_data` on stdin, log its stderr line by line and return its
        stdout (at most MAX_RESULT_BYTES). The container is killed on a timeout, on too
        much output and on any other failure.
        """
        proc = subprocess.Popen(args, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        out = {}

        def _read_stdout():
            out["data"] = proc.stdout.read(MAX_RESULT_BYTES + 1)

        def _log_stderr():
            logged = 0
            # at most 64 KiB per read, so a line without an end can't fill the memory either
            for line in iter(lambda: proc.stderr.readline(1 << 16), b""):
                if logged <= MAX_LOG_BYTES:
                    logged += len(line)
                    if logged > MAX_LOG_BYTES:
                        logger.warning("[%s] more than %d bytes of log, the rest is dropped", container_name, MAX_LOG_BYTES)
                    else:
                        logger.info("[%s] %s", container_name, line.decode("utf-8", "replace").rstrip())
                # read on even when dropped, so the container never blocks on a full pipe

        def _write_stdin():
            try:
                proc.stdin.write(stdin_data)
                proc.stdin.close()
            except (BrokenPipeError, ValueError, OSError):
                # Exited (or was killed) before reading it all; the return code says why.
                pass

        readers = [threading.Thread(target=_read_stdout, daemon=True), threading.Thread(target=_log_stderr, daemon=True)]
        for t in readers + [threading.Thread(target=_write_stdin, daemon=True)]:
            t.start()
        try:
            readers[0].join(timeout)
            if readers[0].is_alive():
                raise TimeoutError(f"evaluator container {container_name} did not finish within {timeout} s")
            if len(out["data"]) > MAX_RESULT_BYTES:
                raise RuntimeError(f"evaluator container {container_name} wrote more than {MAX_RESULT_BYTES} bytes to stdout")
            returncode = proc.wait(timeout)
            readers[1].join(10)
        except BaseException:
            self._kill_container(container_name)
            proc.kill()
            proc.wait()
            raise
        if returncode != 0:
            raise RuntimeError(f"evaluator container {container_name} failed with exit code {returncode}, see its log above")
        return out["data"]

    def _kill_container(self, container_name: str):
        """Best effort: the container may already be gone."""
        try:
            subprocess.run(self._docker() + ["kill", container_name], capture_output=True, timeout=60)
        except Exception as exc:
            logger.warning(f"could not kill the evaluator container {container_name}: {exc}")

    @staticmethod
    def _parse_evaluator_result(stdout: bytes) -> Dict[str, float]:
        """
        The KPI values from the evaluator's output, `{"metrics": {metric_key: value}}`.
        Plain JSON only, never unpickled; exactly the KPI metric keys are kept, and each
        must be a finite number.
        """
        try:
            result = json.loads(stdout.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise ValueError(f"evaluator output is not JSON: {exc}") from exc
        metrics = result.get("metrics") if isinstance(result, dict) else None
        if not isinstance(metrics, dict):
            raise ValueError("evaluator output has no 'metrics' object")
        values = {}
        for info in KPI_MAPPING.values():
            key = info["metric_key"]
            value = metrics.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
                raise ValueError(f"evaluator output has no finite value for {key}: {value!r}")
            values[key] = float(value)
        return values

    def _load_agent_from_pickle(self, url: str):
        """
        Load agent from pickle file.

        The pickle must contain either a RailwayDefender (used as-is) or a policy
        object exposing act_many(handles, obs_list), which is wrapped in an
        ObsPolicyDefender.

        Args:
            url: URL to pickle file

        Returns:
            RailwayDefender instance
        """
        logger.info(f"Loading agent from pickle: {url}")

        if os.path.exists(url):
            # Local path (used by test_local_*.py)
            with open(url, 'rb') as f:
                obj = pickle.load(f)
        else:
            # Download file
            response = requests.get(url, timeout=300)
            response.raise_for_status()

            with tempfile.NamedTemporaryFile(delete=False, suffix='.pkl') as f:
                f.write(response.content)
                temp_path = f.name

            with open(temp_path, 'rb') as f:
                obj = pickle.load(f)

            os.remove(temp_path)

        logger.info("Agent loaded from pickle successfully")

        return self._wrap_as_defender(obj)

    def _load_agent_from_zip(self, url: str):
        """
        Load agent from zip file.

        Two layouts are supported:
          1. A maze-flatland checkpoint: state_dict-*.pt + spaces_config.pkl
             -> wrapped in MazeFlatlandDefender.
          2. A pickled policy at agent.pkl / policy.pkl
             -> wrapped in ObsPolicyDefender.

        Args:
            url: URL to zip file containing the agent

        Returns:
            RailwayDefender instance
        """
        logger.info(f"Loading agent from zip: {url}")

        if os.path.exists(url):
            temp_zip = url
            cleanup_zip = False
        else:
            response = requests.get(url, timeout=300)
            response.raise_for_status()

            with tempfile.NamedTemporaryFile(delete=False, suffix='.zip') as f:
                f.write(response.content)
                temp_zip = f.name
            cleanup_zip = True

        temp_dir = tempfile.mkdtemp()

        with zipfile.ZipFile(temp_zip, 'r') as zip_ref:
            zip_ref.extractall(temp_dir)

        # A submission may ship the code its pickled defender needs (for example its own
        # agent/ and robustness/ packages). Put the extracted directory on sys.path so
        # those modules import during unpickling; without it the load fails with
        # ModuleNotFoundError. The entry stays on the path because the modules are used
        # for the whole episode, not only while unpickling.
        if temp_dir not in sys.path:
            sys.path.insert(0, temp_dir)

        if cleanup_zip:
            os.remove(temp_zip)

        # Layout 1: maze-flatland checkpoint
        checkpoint = None
        spaces_config = None
        training_config = None
        for root, _dirs, files in os.walk(temp_dir):
            for name in files:
                if name.startswith("state_dict") and name.endswith(".pt"):
                    checkpoint = os.path.join(root, name)
                elif name == "spaces_config.pkl":
                    spaces_config = os.path.join(root, name)
                elif name == "training_config.yaml":
                    training_config = os.path.join(root, name)

        if checkpoint and spaces_config:
            logger.info("Detected maze-flatland checkpoint layout")
            from defenders_maze import (
                MazeFlatlandDefender, build_maze_env, build_maze_env_from_config,
                load_maze_policy, load_training_config,
            )

            # The submission's own config is authoritative for BOTH the network and the
            # environment stack it was trained under. Rebuilding the reference agent's
            # setup by hand instead forced every submission into one architecture and
            # one wrapper stack: a different network failed in load_state_dict, and a
            # different observation conversion with the same shapes was scored wrongly
            # with no error at all.
            policy = load_maze_policy(checkpoint, spaces_config, training_config)

            maze_env = None
            if training_config:
                cfg = load_training_config(training_config)
                try:
                    # n_trains is NOT forced to the runner's default: the submission's
                    # own declaration wins, so the agent is scored on the setup it was
                    # trained on. Deliberately varying it is a separate experiment.
                    maze_env = build_maze_env_from_config(cfg, n_trains=None)
                except Exception as exc:
                    logger.warning(
                        f"could not build the environment from the submission's "
                        f"training_config.yaml ({exc}); falling back to the reference setup"
                    )
            if maze_env is None:
                logger.warning(
                    "evaluating on the reference environment setup (%d trains, %dx%d, "
                    "%d cities) rather than the submission's own: include "
                    "training_config.yaml in the submission so the agent is scored "
                    "under the stack it was trained on",
                    self.N_TRAINS, self.MAP_WIDTH, self.MAP_HEIGHT, self.N_CITIES,
                )
                maze_env = build_maze_env(
                    n_trains=self.N_TRAINS,
                    width=self.MAP_WIDTH,
                    height=self.MAP_HEIGHT,
                    n_cities=self.N_CITIES,
                )
            # The defender's train count must match the environment that was actually
            # built, not the runner's default: it sizes the sub-step budget and the
            # layout of the recorded perturbation vector.
            n_trains = self.N_TRAINS
            try:
                rail = getattr(maze_env, "rail_env", None) or maze_env.core_env.rail_env
                n_trains = int(rail.number_of_agents or n_trains)
            except Exception as exc:
                logger.debug(f"could not read the train count from the env: {exc}")
            logger.info(
                f"Agent loaded from zip successfully (maze-flatland), {n_trains} trains"
            )
            return MazeFlatlandDefender(maze_env, policy, n_trains=n_trains)

        # Layout 2: pickled policy
        for candidate in ("agent.pkl", "policy.pkl"):
            for root, _dirs, files in os.walk(temp_dir):
                if candidate in files:
                    with open(os.path.join(root, candidate), 'rb') as f:
                        obj = pickle.load(f)
                    logger.info("Agent loaded from zip successfully (pickled policy)")
                    return self._wrap_as_defender(obj)

        raise ValueError(
            f"Unrecognised submission layout in {url}. Expected either a "
            f"maze-flatland checkpoint (state_dict-*.pt + spaces_config.pkl) "
            f"or a pickled policy at agent.pkl / policy.pkl."
        )

    @staticmethod
    def _mean_defined(values):
        """
        Mean over the entries that are defined, ignoring NaN.

        KPI-RF-078 is NaN whenever the baseline reward-per-action is zero or undefined.
        On Flatland that is not a corner case: the reward is a per-step penalty that sums
        to exactly 0 for an agent that gets every train home, so a PERFECT baseline makes
        the ratio undefined. Reporting 0.0 in that situation would read as catastrophic
        rather than as "not measurable", so the warning below is important context.

        Returns:
            float: mean of the defined values, or 0.0 when none are defined.
        """
        defined = [v for v in values if v is not None and np.isfinite(v)]
        if not defined:
            logger.warning(
                "KPI-RF-078 is undefined for every attacker. On Flatland this usually "
                "means the unperturbed baseline scored exactly 0 (every train arrived), "
                "which leaves reward-per-action undefined rather than bad. Reporting 0.0 "
                "-- do not read it as a failing agent without checking the baseline."
            )
            return 0.0
        return float(np.mean(defined))

    @staticmethod
    def _is_docker_url(url: str) -> bool:
        # a .pkl/.zip file is a file, even if "docker" appears in its URL or path
        if url.endswith(('.pkl', '.zip')):
            return False
        return url.startswith(('ghcr.io/', 'docker://')) or 'docker' in url.lower()

    def _load_agent_from_docker(self, url: str):
        """
        Load agent from Docker image.

        Args:
            url: Docker image URL

        Returns:
            RailwayDefender instance
        """
        logger.info(f"Loading agent from Docker: {url}")

        # The other railway KPI runners (see abstract_test_runner_railway.py) drive
        # containerised policies via flatland-trajectory-generate-from-policy, which
        # replays a trajectory rather than exposing a live act() the attacker can
        # perturb step by step. Perturbation requires in-process policy inference.
        raise NotImplementedError(
            "Docker agent loading is not supported for the robustness/resilience KPIs. "
            "These KPIs perturb the agent's observation at every step, which requires "
            "in-process inference rather than trajectory replay. "
            "Please submit agents as a pickled policy (.pkl) or a zip archive."
        )

    @staticmethod
    def _wrap_as_defender(obj):
        """
        Wrap a loaded submission object into a RailwayDefender.

        Args:
            obj: Either a RailwayDefender or a policy with act_many(handles, obs_list)

        Returns:
            RailwayDefender instance
        """
        from defenders import RailwayDefender, ObsPolicyDefender

        if isinstance(obj, RailwayDefender):
            return obj
        if hasattr(obj, "act_many") or hasattr(obj, "act"):
            return ObsPolicyDefender(obj)

        raise TypeError(
            f"Submitted object of type {type(obj).__name__} is neither a "
            f"RailwayDefender nor a policy exposing act_many(handles, obs_list)."
        )


# ============================================================================
# Convenience aliases for each KPI (all use the same TestRunner)
# These allow FAB orchestrator to reference specific KPIs
# ============================================================================

# Robustness KPIs
class TestRunner_KPI_DF_069_Railway(MultiAttackerRobustnessTestRunner):
    """KPI-DF-069: Drop-off in reward"""
    pass

class TestRunner_KPI_FF_070_Railway(MultiAttackerRobustnessTestRunner):
    """KPI-FF-070: Frequency changed output AI agent"""
    pass

class TestRunner_KPI_SF_071_Railway(MultiAttackerRobustnessTestRunner):
    """KPI-SF-071: Severity of changed output AI agent"""
    pass

class TestRunner_KPI_SF_072_Railway(MultiAttackerRobustnessTestRunner):
    """KPI-SF-072: Steps survived with perturbations"""
    pass

class TestRunner_KPI_VF_073_Railway(MultiAttackerRobustnessTestRunner):
    """KPI-VF-073: Vulnerability to perturbation"""
    pass

# Resilience KPIs
class TestRunner_KPI_AF_074_Railway(MultiAttackerRobustnessTestRunner):
    """KPI-AF-074: Area between reward curves"""
    pass

class TestRunner_KPI_DF_075_Railway(MultiAttackerRobustnessTestRunner):
    """KPI-DF-075: Degradation time"""
    pass

class TestRunner_KPI_RF_076_Railway(MultiAttackerRobustnessTestRunner):
    """KPI-RF-076: Restorative time"""
    pass

class TestRunner_KPI_SF_077_Railway(MultiAttackerRobustnessTestRunner):
    """KPI-SF-077: Similarity state to unperturbed situation"""
    pass

class TestRunner_KPI_RF_078_Railway(MultiAttackerRobustnessTestRunner):
    """KPI-RF-078: Reward per action"""
    pass
