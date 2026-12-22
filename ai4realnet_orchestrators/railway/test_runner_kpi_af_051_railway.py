import logging
import os
import time
from pathlib import Path
from typing import List

from flatland.trajectories.trajectories import Trajectory

from ai4realnet_orchestrators.railway.abstract_test_runner_railway import AbtractTestRunnerRailway
from ai4realnet_orchestrators.railway.test_runner_kpi_pf_026_railway import mean_punctuality_aggregator

DATA_VOLUME_MOUNTPATH = os.environ.get("DATA_VOLUME_MOUNTPATH", "/app/data")
SCENARIOS_VOLUME_MOUNTPATH = os.environ.get("SCENARIOS_VOLUME_MOUNTPATH", "/app/scenarios")
RAILWAY_ORCHESTRATOR_RUN_LOCAL = os.environ.get("RAILWAY_ORCHESTRATOR_RUN_LOCAL", "false").lower() in ("1", "true")

# Fixed CPU budget for the timed container, so that every submission gets the same compute.
CPUS = os.environ.get("KPI_AF_051_CPUS", "4")
# Number of one-step start-up runs per scenario (the minimum is used, as timing noise only ever adds time),
# and the most full runs per scenario while a full run is no longer than start-up.
STARTUP_REPEATS = int(os.environ.get("KPI_AF_051_STARTUP_REPEATS", "3"))

logger = logging.getLogger(__name__)


# KPI-AF-051: AI-Agent Scalability Testing (Railway)
class TestRunner_KPI_AF_051_Railway(AbtractTestRunnerRailway):
  submission_cpus = CPUS

  def __init__(self, *args, **kwargs):
    super().__init__(*args, **kwargs)
    self._last_simulation_time = None

  def exec(self, generate_policy_args: List[str], scenario_id: str, submission_id: str, subdir: str):
    """Times only the simulation: in Docker the base class times the container run alone (with `submission_cpus`),
    in-process this times the policy run."""
    if not RAILWAY_ORCHESTRATOR_RUN_LOCAL:
      super().exec(generate_policy_args, scenario_id, submission_id, subdir)
    else:
      from flatland.trajectories.policy_runner import generate_trajectory_from_policy
      Path(f"{DATA_VOLUME_MOUNTPATH}/{subdir}").mkdir(parents=True, exist_ok=True)
      try:
        start = time.perf_counter()
        generate_trajectory_from_policy(generate_policy_args)
        self._last_simulation_time = time.perf_counter() - start
      except SystemExit as e_info:
        self._last_simulation_time = time.perf_counter() - start
        if e_info.code != 0:
          print(e_info)
        assert e_info.code == 0

  def run_scenario(self, scenario_id: str, submission_id: str):
    env_path, complexity_metrics = TestRunner_KPI_AF_051_Railway.load_scenario_data(scenario_id)

    subdir = f"{submission_id}/{self.test_id}/{scenario_id}"
    data_dir = f"{DATA_VOLUME_MOUNTPATH}/{subdir}"
    generate_policy_args = [
      "--rewards-pkg", "flatland.envs.rewards", "--rewards-cls", "PunctualityRewards",
      "--ep-id", scenario_id,
      "--env-path", f"{SCENARIOS_VOLUME_MOUNTPATH}/{env_path}",
      "--snapshot-interval", "0",
    ]

    # Start-up (container start, imports, model and env loading, first step): minimum over repeated one-step runs.
    startup_times = []
    for k in range(STARTUP_REPEATS):
      self.exec(["--data-dir", f"{data_dir}/startup_{k}", "--end-step", "1"] + generate_policy_args, scenario_id, submission_id, f"{subdir}/startup_{k}")
      startup_times.append(self._last_simulation_time)
    startup_seconds = min(startup_times)
    logger.info(f"startup_seconds: {startup_seconds}")

    # Start-up and full run are separate executions, so on short scenarios noise can make the full run no longer than start-up; retry then.
    # Each retry needs its own (empty) data dir, as flatland appends to an existing trajectory. Every run gets a sibling
    # folder of its own, so no run's container sees another run's output.
    for k in range(STARTUP_REPEATS):
      run_subdir = f"{subdir}/full" if k == 0 else f"{subdir}/retry_{k}"
      self.exec(["--data-dir", f"{DATA_VOLUME_MOUNTPATH}/{run_subdir}"] + generate_policy_args, scenario_id, submission_id, run_subdir)
      total_time_seconds = self._last_simulation_time
      logger.info(f"total_time_seconds: {total_time_seconds}")
      if total_time_seconds > startup_seconds:
        break
    else:
      # Still no longer than start-up: the step loop takes less than the container start varies by (small scenarios, busy host),
      # i.e. it is below what this measurement resolves. Report that variation (the spread of the start-up runs) as an upper
      # bound of the step loop. Not failing the submission: a missing scenario score would make FAB's MEAN over the scenarios,
      # i.e. the whole test score, empty. Not 0 either: that is the best possible score, for a run that was not timed.
      # Punctuality and success rate are unaffected.
      startup_spread_seconds = max(startup_times) - min(startup_times)
      logger.warning(f"full run ({total_time_seconds:.3f} s) not longer than start-up ({startup_seconds:.3f} s) after {STARTUP_REPEATS} full runs: "
                     f"time per step is below measurement resolution, reporting the start-up spread ({startup_spread_seconds:.3f} s) as upper bound")
      total_time_seconds = startup_seconds + startup_spread_seconds

    trajectory = Trajectory.load_existing(data_dir=Path(f"{DATA_VOLUME_MOUNTPATH}/{run_subdir}"), ep_id=scenario_id)
    num_agents = trajectory.trains_rewards_dones_infos["agent_id"].max() + 1
    num_timesteps = len(trajectory.trains_rewards_dones_infos) // num_agents
    logger.info(f"num_timesteps: {num_timesteps}, num_agents: {num_agents}")

    # Steady-state time per step: start-up and the first step are removed, the remaining steps share the rest.
    time_per_step = (total_time_seconds - startup_seconds) / max(num_timesteps - 1, 1)
    logger.info(f"time_per_step: {time_per_step}")

    # punctuality and success rate (same pattern as KPI-PF-026)
    df_trains_arrived = trajectory.trains_arrived
    assert len(df_trains_arrived) == 1
    success_rate = df_trains_arrived.iloc[0]["success_rate"]
    logger.info(f"success_rate: {success_rate}")

    agent_scores = trajectory.trains_rewards_dones_infos["reward"].to_list()
    punctuality = mean_punctuality_aggregator(agent_scores)
    logger.info(f"punctuality: {punctuality}")

    self.upload_and_empty_local(submission_id=submission_id, scenario_id=scenario_id)

    return {
      'primary': time_per_step,
      'punctuality': punctuality,
      'success_rate': success_rate,
    }

  @staticmethod
  def load_scenario_data(scenario_id: str):
    """
    70 scenarios: Test_{00,01,02,03,04,06,08} x Level_0-Level_9.
    """
    return {
      # Test_00: 2 cities, 7 agents, 30x30
      "1f2b1af1-dc36-49ae-9322-e61656951545": ["Test_00/Level_0.pkl", {'n_cities': 2, 'n_agents': 7}],
      "ab95689d-7f9f-470f-b592-605aabac27a2": ["Test_00/Level_1.pkl", {'n_cities': 2, 'n_agents': 7}],
      "d583896e-302a-4aaf-81d7-1bbd4fe7e21d": ["Test_00/Level_2.pkl", {'n_cities': 2, 'n_agents': 7}],
      "2a151c85-ba4c-4c0e-b13d-afa632b538ae": ["Test_00/Level_3.pkl", {'n_cities': 2, 'n_agents': 7}],
      "ebf91e6d-2dc7-49a8-b351-ddd6586e02af": ["Test_00/Level_4.pkl", {'n_cities': 2, 'n_agents': 7}],
      "e32e5da2-31b3-48e9-aab3-b9e8625099a8": ["Test_00/Level_5.pkl", {'n_cities': 2, 'n_agents': 7}],
      "3ac4a16d-d32d-4e94-9b28-2442efa8f687": ["Test_00/Level_6.pkl", {'n_cities': 2, 'n_agents': 7}],
      "ce11f977-4e42-48ad-9500-bea236878cf3": ["Test_00/Level_7.pkl", {'n_cities': 2, 'n_agents': 7}],
      "65a0fef9-1b8f-4fce-993b-6e0446365367": ["Test_00/Level_8.pkl", {'n_cities': 2, 'n_agents': 7}],
      "1dd34bd4-68a5-4655-853d-da444d3fdfdc": ["Test_00/Level_9.pkl", {'n_cities': 2, 'n_agents': 7}],
      # Test_01: 2 cities, 7 agents, 30x30
      "c602ca49-e3b6-4839-9759-7c575bf3b4c6": ["Test_01/Level_0.pkl", {'n_cities': 2, 'n_agents': 7}],
      "ae501ff1-a909-47a6-972b-7dcdcc1e4727": ["Test_01/Level_1.pkl", {'n_cities': 2, 'n_agents': 7}],
      "ecbcd8a1-a55d-4bb8-b939-534da5610817": ["Test_01/Level_2.pkl", {'n_cities': 2, 'n_agents': 7}],
      "6d2d0ac8-ca32-41f0-a68d-5f14c8df3a43": ["Test_01/Level_3.pkl", {'n_cities': 2, 'n_agents': 7}],
      "4e76e857-4553-44ec-9401-6aa1ab807f04": ["Test_01/Level_4.pkl", {'n_cities': 2, 'n_agents': 7}],
      "27b755ea-b2eb-4202-b347-6884d7eb5b17": ["Test_01/Level_5.pkl", {'n_cities': 2, 'n_agents': 7}],
      "f537d900-705b-40a6-b0f8-d087d85b8e49": ["Test_01/Level_6.pkl", {'n_cities': 2, 'n_agents': 7}],
      "ff34748f-e153-43fc-a307-7fbc7797e38d": ["Test_01/Level_7.pkl", {'n_cities': 2, 'n_agents': 7}],
      "62e0ca85-b215-4b0c-8d71-d84c73b8964e": ["Test_01/Level_8.pkl", {'n_cities': 2, 'n_agents': 7}],
      "74269915-0807-404a-8e30-9246d78cfbc1": ["Test_01/Level_9.pkl", {'n_cities': 2, 'n_agents': 7}],
      # Test_02: 3 cities, 20 agents, 30x30
      "7654d2e0-0cdd-4979-a2a4-86e78294f845": ["Test_02/Level_0.pkl", {'n_cities': 3, 'n_agents': 20}],
      "62fc1b72-585d-4404-9e0c-714064b8e57c": ["Test_02/Level_1.pkl", {'n_cities': 3, 'n_agents': 20}],
      "017d0427-7f7a-4313-8447-dc0d96d7545f": ["Test_02/Level_2.pkl", {'n_cities': 3, 'n_agents': 20}],
      "8467e5b8-6a6e-40bb-bf41-a7e57bebdcab": ["Test_02/Level_3.pkl", {'n_cities': 3, 'n_agents': 20}],
      "a02b4ce9-8a48-40f8-8218-52f13e884e8b": ["Test_02/Level_4.pkl", {'n_cities': 3, 'n_agents': 20}],
      "f76eaff0-55ee-4a28-a84f-7ec76a92a0f8": ["Test_02/Level_5.pkl", {'n_cities': 3, 'n_agents': 20}],
      "28d075d1-16a9-4257-aa17-51e2be3b8241": ["Test_02/Level_6.pkl", {'n_cities': 3, 'n_agents': 20}],
      "59abf56e-b2b4-4870-8af4-0224d16b96a4": ["Test_02/Level_7.pkl", {'n_cities': 3, 'n_agents': 20}],
      "efc02b03-cf88-477a-bf01-ae9043b45d6c": ["Test_02/Level_8.pkl", {'n_cities': 3, 'n_agents': 20}],
      "a061a1f6-8269-4f35-9093-525be03fc7fe": ["Test_02/Level_9.pkl", {'n_cities': 3, 'n_agents': 20}],
      # Test_03: 3 cities, 50 agents, 30x35
      "829f1344-b859-496c-bd9e-bd03b8c67608": ["Test_03/Level_0.pkl", {'n_cities': 3, 'n_agents': 50}],
      "891561ca-b60f-48d6-be38-6a79cf8bcda5": ["Test_03/Level_1.pkl", {'n_cities': 3, 'n_agents': 50}],
      "339be7cc-4b9e-4f0d-92e3-cb650126b3bf": ["Test_03/Level_2.pkl", {'n_cities': 3, 'n_agents': 50}],
      "a31080a1-2657-462a-9fce-538a2755488e": ["Test_03/Level_3.pkl", {'n_cities': 3, 'n_agents': 50}],
      "a06fb1c9-f472-41e3-af2e-8838756de1c3": ["Test_03/Level_4.pkl", {'n_cities': 3, 'n_agents': 50}],
      "1623a323-d23c-406b-a3a5-7e1cdeb8c86d": ["Test_03/Level_5.pkl", {'n_cities': 3, 'n_agents': 50}],
      "31c93f7e-0c93-4f62-a068-1aca9f09cde3": ["Test_03/Level_6.pkl", {'n_cities': 3, 'n_agents': 50}],
      "89cf8105-912a-4767-9853-d52150dafdf8": ["Test_03/Level_7.pkl", {'n_cities': 3, 'n_agents': 50}],
      "981ae2c6-9a6e-4a15-b724-c057fcf687f6": ["Test_03/Level_8.pkl", {'n_cities': 3, 'n_agents': 50}],
      "0f823c46-1827-41f2-ad35-cfc08b3f8128": ["Test_03/Level_9.pkl", {'n_cities': 3, 'n_agents': 50}],
      # Test_04: 5 cities, 80 agents, 35x30
      "0579850c-d3b9-4e47-997d-cfb180a0f52b": ["Test_04/Level_0.pkl", {'n_cities': 5, 'n_agents': 80}],
      "a7540207-ff49-42b3-b882-7dfcf3146411": ["Test_04/Level_1.pkl", {'n_cities': 5, 'n_agents': 80}],
      "bf9bd611-88c5-412c-8872-56a43ea3c749": ["Test_04/Level_2.pkl", {'n_cities': 5, 'n_agents': 80}],
      "b1c390a0-d77f-4bc0-8c9f-8bdfa0d96fb2": ["Test_04/Level_3.pkl", {'n_cities': 5, 'n_agents': 80}],
      "b6e72d02-2262-41fa-98b8-360ae7f2466e": ["Test_04/Level_4.pkl", {'n_cities': 5, 'n_agents': 80}],
      "054709be-a626-4e63-a4b5-27c4bc8be505": ["Test_04/Level_5.pkl", {'n_cities': 5, 'n_agents': 80}],
      "567dba68-97c6-4dce-af70-78c8fa3e8a84": ["Test_04/Level_6.pkl", {'n_cities': 5, 'n_agents': 80}],
      "1c9405bf-a569-4b14-9fa4-42be23d2dcb5": ["Test_04/Level_7.pkl", {'n_cities': 5, 'n_agents': 80}],
      "4bd2769b-9474-4f5c-a087-fe5ad0aea817": ["Test_04/Level_8.pkl", {'n_cities': 5, 'n_agents': 80}],
      "4e4d1309-6fc8-45a8-915d-bade70f85b88": ["Test_04/Level_9.pkl", {'n_cities': 5, 'n_agents': 80}],
      # Test_06: 9 cities, 80 agents, 40x60
      "1bda6bb5-e7ef-4131-9399-35baaa940d1f": ["Test_06/Level_0.pkl", {'n_cities': 9, 'n_agents': 80}],
      "6fe496a7-2049-4277-983b-1db6c9732e2b": ["Test_06/Level_1.pkl", {'n_cities': 9, 'n_agents': 80}],
      "6c832b5f-52ec-459f-a4ec-e16cc5a5e31a": ["Test_06/Level_2.pkl", {'n_cities': 9, 'n_agents': 80}],
      "4bb5e407-cb10-47dc-b153-1294b17e3b82": ["Test_06/Level_3.pkl", {'n_cities': 9, 'n_agents': 80}],
      "bd416fc0-e782-41f3-90a2-46b4a4b63eea": ["Test_06/Level_4.pkl", {'n_cities': 9, 'n_agents': 80}],
      "477a5ee7-449e-462a-a95b-39c5f34b002a": ["Test_06/Level_5.pkl", {'n_cities': 9, 'n_agents': 80}],
      "44d29d72-7858-420c-9e73-dffae37867c3": ["Test_06/Level_6.pkl", {'n_cities': 9, 'n_agents': 80}],
      "b5fdf95e-df6f-4d7c-bebb-f6903da79d96": ["Test_06/Level_7.pkl", {'n_cities': 9, 'n_agents': 80}],
      "bec7a4c3-75dc-4be2-b332-d5ebff8acef2": ["Test_06/Level_8.pkl", {'n_cities': 9, 'n_agents': 80}],
      "bd590597-37a4-40f4-9af7-07a057726a74": ["Test_06/Level_9.pkl", {'n_cities': 9, 'n_agents': 80}],
      # Test_08: 17 cities, 80 agents, 60x60
      "aebaa657-2781-4038-83cf-63e8767c8501": ["Test_08/Level_0.pkl", {'n_cities': 17, 'n_agents': 80}],
      "b10abc06-f883-4a22-b585-aecfe83ea182": ["Test_08/Level_1.pkl", {'n_cities': 17, 'n_agents': 80}],
      "c4b15a03-f023-4448-8888-4020eb320124": ["Test_08/Level_2.pkl", {'n_cities': 17, 'n_agents': 80}],
      "4477e970-d0e8-4510-8637-abb647a1861d": ["Test_08/Level_3.pkl", {'n_cities': 17, 'n_agents': 80}],
      "2db0d7d8-9669-4040-a3bc-0974875cb4e6": ["Test_08/Level_4.pkl", {'n_cities': 17, 'n_agents': 80}],
      "2407bb13-fdb3-4555-9caf-e4480802ebeb": ["Test_08/Level_5.pkl", {'n_cities': 17, 'n_agents': 80}],
      "9f7fd103-4647-412c-8016-a43322067402": ["Test_08/Level_6.pkl", {'n_cities': 17, 'n_agents': 80}],
      "e19be6a7-5bf4-4f0c-a0bc-33504b34a920": ["Test_08/Level_7.pkl", {'n_cities': 17, 'n_agents': 80}],
      "f196b336-0e0b-4ab4-96f9-4a21c04a81ea": ["Test_08/Level_8.pkl", {'n_cities': 17, 'n_agents': 80}],
      "743f0dbe-ecd4-47de-9dae-2ea8e4dca8ba": ["Test_08/Level_9.pkl", {'n_cities': 17, 'n_agents': 80}],
    }[scenario_id]
