from pathlib import Path
from types import SimpleNamespace

import pandas as pd
import pytest
from flatland.envs.step_utils.states import TrainState
from flatland.trajectories.trajectories import Trajectory
from mockito import ANY, unstub, when

from ai4realnet_orchestrators.railway.test_runner_kpi_nf_045_railway import DATA_VOLUME_MOUNTPATH, TestRunner_KPI_NF_045_Railway

TEST_ID = "e075d4a7-5cda-4d3c-83ac-69a0db1d74dd"
SCENARIO_ID = "f84dcf0c-4bde-460b-9139-ea76e3694267"
SUBMISSION_ID = "some-submission"


@pytest.fixture(autouse=True)
def _unstub():
  yield
  unstub()


def _trajectory(rewards, success_rate, malfunction_agent=None):
  """A trajectory of two agents: one step per agent, then the episode's final rewards (num_punctual, num_waypoints)."""
  rows = []
  for agent_id in range(2):
    malfunction = 30 if agent_id == malfunction_agent else 0
    state = TrainState.MALFUNCTION if malfunction > 0 else TrainState.MOVING
    rows.append({"agent_id": agent_id, "info": {"malfunction": malfunction, "state": state.value}, "done": False, "reward": (0, 0)})
  for agent_id, reward in enumerate(rewards):
    rows.append({"agent_id": agent_id, "info": {"malfunction": 0, "state": TrainState.DONE.value}, "done": True, "reward": reward})
  return SimpleNamespace(trains_rewards_dones_infos=pd.DataFrame(rows), trains_arrived=pd.DataFrame([{"success_rate": success_rate}]))


def test_punctuality_1_and_2_come_from_their_own_runs():
  runner = TestRunner_KPI_NF_045_Railway(test_id=TEST_ID, scenario_ids=[SCENARIO_ID], benchmark_id="some-benchmark")
  subdir = f"{SUBMISSION_ID}/{TEST_ID}/{SCENARIO_ID}"
  exec_calls = {}

  def record(generate_policy_args, scenario_id, submission_id, exec_subdir):
    exec_calls[exec_subdir] = generate_policy_args

  when(runner).exec(ANY, SCENARIO_ID, SUBMISSION_ID, ANY).thenAnswer(record)
  when(runner).upload_and_empty_local(submission_id=SUBMISSION_ID, scenario_id=SCENARIO_ID).thenReturn(None)
  data_dir = f"{DATA_VOLUME_MOUNTPATH}/{subdir}"
  when(Trajectory).load_existing(data_dir=Path(f"{data_dir}/no_malfunction"), ep_id=SCENARIO_ID).thenReturn(
    _trajectory(rewards=[(2, 2), (2, 2)], success_rate=1.0))
  when(Trajectory).load_existing(data_dir=Path(f"{data_dir}/with_malfunction"), ep_id=SCENARIO_ID).thenReturn(
    _trajectory(rewards=[(1, 2), (2, 2)], success_rate=0.5, malfunction_agent=0))

  scores = runner.run_scenario(SCENARIO_ID, SUBMISSION_ID)

  # each run writes to its own folder, the one it is loaded from above, and only the second one has a malfunction
  assert set(exec_calls) == {f"{subdir}/no_malfunction", f"{subdir}/with_malfunction"}
  for run in ["no_malfunction", "with_malfunction"]:
    args = exec_calls[f"{subdir}/{run}"]
    assert args[args.index("--data-dir") + 1] == f"{data_dir}/{run}"
  no_malfunction_args = exec_calls[f"{subdir}/no_malfunction"]
  assert no_malfunction_args[no_malfunction_args.index("--effects-generator-pkg") + 1] == "flatland.core.effects_generator"
  with_malfunction_args = exec_calls[f"{subdir}/with_malfunction"]
  assert with_malfunction_args[with_malfunction_args.index("--effects-generator-cls") + 1] == "ConditionalMalfunctionEffectsGenerator"

  assert scores["success_rate_1"] == 1.0
  assert scores["punctuality_1"] == 1.0
  assert scores["success_rate_2"] == 0.5
  assert scores["punctuality_2"] == 0.75
  # one of two trains is no longer punctual
  assert scores["network_impact_propagation"] == 0.5
