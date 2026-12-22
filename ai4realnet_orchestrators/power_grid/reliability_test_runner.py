"""
Reliability Test Runner - Domain Shift KPIs
===========================================

KPI-DF-052 (adaptation time), KPI-DF-053 (generalization gap), KPI-DF-057 (performance drop)
and KPI-DF-090 (forgetting), all computed from one run per submission:

    0. DsGeneralizationGap: the agent, as submitted, is evaluated on the original and shifted
       environments (evaluate());
    1. DsAdaptation: the agent is evaluated on the original and shifted environments;
    2. if it can be fine-tuned, it is fine-tuned on the shifted environment until its
       performance drop is below ACCEPTANCE_THRESHOLD x its original performance, or
       FINE_TUNE_BUDGET steps are spent;
    3. it is evaluated again on the original environment (forgetting).

Agents that cannot be fine-tuned only get KPI-DF-053 and KPI-DF-057 (the drop without fine-tuning).
"""
import logging
import os
import tempfile
from typing import Dict

import numpy as np
from domain_shift_kpis import DsAdaptation, DsGeneralizationGap, EvalResult, FunctionalAgent
from grid2op.Reward import LinesCapacityReward
from LJNAgent.modules.rewards import PPO_Reward

from ai4realnet_orchestrators.power_grid.agent_template import AI4RealNetAgent
from ai4realnet_orchestrators.power_grid.power_grid_test_runner import PowerGridTestRunner

logger = logging.getLogger(__name__)

# ============================================================================
# Settings, the same for every agent
# ============================================================================
EVAL_REWARD = LinesCapacityReward            # reward of the evaluation (mean_reward)
EXTRA_REWARDS = {"ppo_reward": PPO_Reward}   # also reported, as metrics of the same episodes
METRIC = "mean_reward"                       # or "ppo_reward", "mean_episode_length"
EVAL_EPISODES = 10
EVAL_SEED = 0
ACCEPTANCE_THRESHOLD = 0.2                   # adapted when the drop is below 20 % of the original performance
FINE_TUNE_BUDGET = 8 * 2048                  # at most 8 fine-tuning chunks
TRAIN_STEPS = 2048                           # steps per chunk: one PPO rollout (SB3 n_steps), so the count is exact
SAVE_PATH = os.environ.get("RELIABILITY_SAVE_PATH")  # folder for the KPI history (local debugging)

# KPI ID to metric mapping
RELIABILITY_KPI_MAPPING = {
    # Reliability KPIs (Benchmark: 43040944-39ac-47c9-b91d-bc8ca5693b3c)
    "855729a4-6729-4ae2-bb8d-443ef4867d94": {
        "name": "KPI-DF-052: Domain shift adaptation time",
        "metric_key": "adaptation_time",
        "description": "Fine-tuning steps required for an agent to adapt its policy to domain shift"
    },
    "17b805b2-b773-4c22-8ba9-598780e7a40d": {
        "name": "KPI-DF-053: Domain shift generalization gap",
        "metric_key": "generalization_gap",
        "description": "Absolute difference between the performance on the original and shifted domains, without training"
    },
    "c5e4f893-4302-47e8-98d6-b5fbcb10963a": {
        "name": "KPI-DF-057: Domain shift success rate drop",
        "metric_key": "performance_drop",
        "description": "The performance drop on the shifted domain, after fine-tuning"
    },
    "648afbec-80ad-4490-869f-6c3d8088d50f": {
        "name": "KPI-DF-090: Domain shift forgetting rate",
        "metric_key": "forgetting",
        "description": "The performance lost on the original domain after fine-tuning on the shifted one"
    },
}


def evaluate(agent, env) -> EvalResult:
    """Evaluation of the agents: one episode on each of EVAL_EPISODES scenarios of ``env``.

    The scenarios and seeds are the same for every agent and for both environments (same
    scenario names). ``mean_reward`` uses the reward of ``env`` (EVAL_REWARD); the rewards of
    EXTRA_REWARDS and ``mean_episode_length`` are reported as metrics.
    """
    names = sorted(os.path.basename(os.path.normpath(path)) for path in env.chronics_handler.real_data.subpaths)
    scenarios = sorted(np.random.default_rng(EVAL_SEED).choice(names, min(EVAL_EPISODES, len(names)), replace=False))
    extra = {name: reward_class() for name, reward_class in EXTRA_REWARDS.items()}
    for reward_fn in extra.values():
        reward_fn.initialize(env)

    totals = {name: [] for name in ["reward", "length", *extra]}
    for i, scenario in enumerate(scenarios):
        obs = env.reset(seed=EVAL_SEED + i, options={"time serie id": str(scenario)})
        agent.reset(obs)  # grid2op BaseAgent contract: clears the agent's per-episode state
        for reward_fn in extra.values():
            reward_fn.reset(env)
        reward, done = env.reward_range[0], False
        episode = dict.fromkeys(totals, 0.0)
        while not done:
            action = agent.act(obs, reward, done)
            obs, reward, done, info = env.step(action)
            episode["reward"] += float(reward)
            episode["length"] += 1
            # same arguments as grid2op's own reward computation in env.step
            has_error = len(info.get("exception", [])) > 0
            is_illegal = bool(info.get("is_illegal") or info.get("is_dispatching_illegal") or info.get("is_illegal_reco"))
            for name, reward_fn in extra.items():
                episode[name] += float(reward_fn(action, env, has_error, done, is_illegal, bool(info.get("is_ambiguous"))))
        for name, value in episode.items():
            totals[name].append(value)

    return EvalResult.from_episodes(totals["reward"], totals["length"],
                                    mean_episode_length=float(np.mean(totals["length"])),
                                    **{name: float(np.mean(totals[name])) for name in extra})


def train_expert_agent(agent, env, train_steps: int) -> None:
    """Fine-tuning of ExpertAgentRL (not an AI4RealNetAgent yet): PPO on a gym copy of ``env``
    with the reward it was trained with."""
    from ExpertAgent.utils.helper_functions import make_gymenv

    # env may be after a game over (last evaluation episode), and copy() needs a valid state;
    # resetting it does not affect the KPI, every evaluation episode resets with its own seed
    env.reset()
    env_train = env.copy()
    env_train.change_reward(PPO_Reward)
    env_gym = make_gymenv(env_train, obs_attr_to_keep=["rho"], action_space_path="read_from_file",
                          act_to_keep=("set_bus",))
    agent.nn_model.set_env(env_gym)  # PPO.load() leaves the model without an environment
    with tempfile.TemporaryDirectory() as save_path:
        # no intermediate checkpoint nor evaluation callback: the KPI evaluates the agent
        agent.train_static(agent, env_gym, train_steps=train_steps, save_path=save_path,
                           save_freq=10**9, eval_freq=10**9)


def train_curriculum_agent(agent, env, train_steps: int) -> None:
    """Fine-tuning of CurriculumAgent (not an AI4RealNetAgent yet): one RLlib PPO iteration of
    ``train_steps`` steps of its Senior on the scenarios of ``env``, with the reward it was trained with."""
    with tempfile.TemporaryDirectory() as save_path:
        # num_workers=0: sampling in this process (no extra Ray rollout workers)
        agent.train(env, iterations=1, save_path=save_path, num_workers=0, train_batch_size=train_steps)
        # train() rebuilds the agent with the Senior's settings (topo=True): reload the fine-tuned
        # model with the settings it is deployed with (load_agent), so that only the weights change
        agent.load(os.path.join(save_path, "model"), os.path.join(save_path, "actions"), best_action_threshold=0.95)


class ReliabilityTestRunner(PowerGridTestRunner):
    """
    Extended TestRunner for Reliability KPIs (052, 053, 057, 090).

    One DsGeneralizationGap and one DsAdaptation run compute all the metrics, cached per submission.
    """

    # Class-level cache: {submission_id: all_metrics_dict}
    _metrics_cache: Dict[str, Dict] = {}

    # Specific KPI mapping for this category
    KPI_MAPPING = RELIABILITY_KPI_MAPPING

    def _compute_all_metrics(self, env, env_shift, agent) -> Dict:
        """Run DsGeneralizationGap, then DsAdaptation (which may fine-tune the agent), and return all the results."""
        if env_shift is None:
            raise ValueError("The Reliability KPIs need a shifted environment (scenario_shift_name in the submission)")
        env.change_reward(EVAL_REWARD)
        env_shift.change_reward(EVAL_REWARD)

        if isinstance(agent, AI4RealNetAgent) and agent.trainable:
            train_fn = lambda model, env, train_steps: model.train(env, train_steps)  # noqa: E731
        elif type(agent).__name__ == "ExpertAgentRL":
            train_fn = train_expert_agent
        elif type(agent).__name__ == "CurriculumAgent":
            train_fn = train_curriculum_agent
        else:
            train_fn = None  # never called: no fine-tuning budget
            logger.warning(f"{type(agent).__name__} cannot be fine-tuned: only KPI-DF-053 and KPI-DF-057 are computed")
        functional_agent = FunctionalAgent(model=agent, train_fn=train_fn, eval_fn=evaluate)

        # before DsAdaptation: the gap is the one of the agent as submitted
        gap = DsGeneralizationGap(agent=functional_agent, env=env, env_shift=env_shift,
                                  check_spaces=False)  # Grid2Op environments of the same grid
        gap_results = gap.compute(metric=METRIC, save_path=SAVE_PATH)

        kpi = DsAdaptation(agent=functional_agent, env=env, env_shift=env_shift, check_spaces=False)
        results = kpi.compute(acceptance_threshold=ACCEPTANCE_THRESHOLD,
                              threshold_mode="relative",
                              fine_tune_budget=FINE_TUNE_BUDGET if train_fn else 0,
                              train_steps=TRAIN_STEPS,
                              metric=METRIC,
                              save_path=SAVE_PATH)
        results["generalization_gap"] = gap_results["agent"]["generalization_gap"]
        if train_fn is None:
            results["adaptation_time"] = None
            results["forgetting"] = None
        return results

    def getResult(self, env, env_shift, agent) -> dict:
        """As PowerGridTestRunner.getResult, but no score when the KPI does not apply to the agent."""
        cache_key = getattr(self, "submission_id", "default")
        if cache_key not in self._metrics_cache:
            self._metrics_cache[cache_key] = self._compute_all_metrics(env, env_shift, agent)
        if self._metrics_cache[cache_key].get(self.kpi_info["metric_key"]) is None:
            logger.warning(f"{self.kpi_info['name']} does not apply to {type(agent).__name__}: no score")
            return {}
        return super().getResult(env, env_shift, agent)


class TestRunner_KPI_DF_052_Power_Grid(ReliabilityTestRunner):
    """KPI-DF-052: Domain shift adaptation time"""
    pass


class TestRunner_KPI_DF_053_Power_Grid(ReliabilityTestRunner):
    """KPI-DF-053: Domain shift generalization gap"""
    pass


class TestRunner_KPI_DF_057_Power_Grid(ReliabilityTestRunner):
    """KPI-DF-057: Domain shift success rate drop (performance drop)"""
    pass


class TestRunner_KPI_DF_090_Power_Grid(ReliabilityTestRunner):
    """KPI-DF-090: Domain shift forgetting rate (forgetting)"""
    pass
