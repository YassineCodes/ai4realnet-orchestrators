import logging
from pathlib import Path
import shutil
import os

import numpy as np
from flatland.trajectories.trajectories import Trajectory

from ai4realnet_orchestrators.railway.abstract_test_runner_railway import AbtractTestRunnerRailway, SNAPSHOT_INTERVAL, DATA_VOLUME, SCENARIOS_VOLUME, DATA_VOLUME_MOUNTPATH, SCENARIOS_VOLUME_MOUNTPATH, RAILWAY_ORCHESTRATOR_RUN_LOCAL
logger = logging.getLogger(__name__)
   
# KPI-RS-058: Robustness to operator input (Railway)
class TestRunner_KPI_RS_058_Railway(AbtractTestRunnerRailway):
    """
    This implements KPI 058 (robustness to operator input). It assumes that submission_data_url points to a docker 
    image implemening the testing code of the KPI itself. How the docker image should be implemented is explained in 
    https://github.com/SebastiaanDePeuter/AI4RealNet_KPI-RS-058. A correctly implemented docker image will contain the 
    flatland simulator, the agent to be tested, and a random "human" intervention policy. Performance of the agent is 
    evaluated and key measurements are recorded into flatland's own data format for trajectory data and written to the 
    DATA_VOLUME. Robustness to an operator is measured by comparing the performance of the agent itself, with its 
    performance when part of its actions (10%) is overridden by the human policy.
    """

    def _run_scenario(self, scenario_id: str, submission_id: str, generate_policy_args, data_dir):
        self.exec(generate_policy_args, scenario_id, submission_id, data_dir)

        try:
            trajectory = Trajectory.load_existing(data_dir=Path(f"{DATA_VOLUME}/{data_dir}"), ep_id=scenario_id)
        except Exception as e: 
            logger.error(f"Failed to load trajectory: {e}")
            raise

        # return success_rate, punctuality
        if len(trajectory.trains_arrived) == 0:
            success_rate = 0.0
            punctuality = 0.0
        else:
            num_agents = trajectory.trains_rewards_dones_infos["agent_id"].max() + 1
            success_rate = trajectory.trains_arrived.iloc[0]["success_rate"]
            punctuality = mean_punctuality_aggregator([r for r in trajectory.trains_rewards_dones_infos.tail(num_agents)["reward"].to_list()])

        return success_rate, punctuality

    
    def run_scenario(self, scenario_id: str, submission_id: str):
        env_path = TestRunner_KPI_RS_058_Railway.load_scenario_data(scenario_id)
        data_dir = f"{submission_id}/{self.test_id}/{scenario_id}"
        basic_policy_args = [
            "--rewards-pkg", "flatland.envs.rewards", "--rewards-cls", "PunctualityRewards",
            "--ep-id", scenario_id,
            "--env-path", f"{SCENARIOS_VOLUME_MOUNTPATH}/{env_path}",
            "--snapshot-interval", SNAPSHOT_INTERVAL,
        ]

        runner_data_dir_intervention = f"{data_dir}/intervened"
        intervened_policy_args = ["--data-dir", f"{DATA_VOLUME_MOUNTPATH}/{runner_data_dir_intervention}"] + basic_policy_args

        runner_data_dir_no_intervention = f"{data_dir}/non_intervened"
        non_intervened_policy_args = basic_policy_args + ["--data-dir", f"{DATA_VOLUME_MOUNTPATH}/{runner_data_dir_no_intervention}", "--policy", "intervened_policies.random_intervention_policy.NoOperatorInterventionPolicy"]

        success_rate, punctuality = self._run_scenario(scenario_id, submission_id, intervened_policy_args, runner_data_dir_intervention)
        base_success_rate, base_punctuality = self._run_scenario(scenario_id, submission_id, non_intervened_policy_args, runner_data_dir_no_intervention)

        self.upload_and_empty_local(submission_id=submission_id, scenario_id=scenario_id)

        return {
            'primary': success_rate - base_success_rate,
            'gained_success_rate': success_rate - base_success_rate,
            'gained_punctuality': punctuality - base_punctuality,
        }

    @staticmethod
    def load_scenario_data(scenario_id: str) -> str:
        return {
            "7a1c9dac-ec75-42e1-9355-34d88eabc52f": "Test_00/Level_0.pkl",
            "31a1d391-1674-4dab-8646-068f6352b4ca": "Test_00/Level_1.pkl",
            "90d04c74-fcb4-40a8-a8ed-218082a3dc1f": "Test_00/Level_2.pkl",
            "23b408f5-cdc9-4850-8b5b-b68df01c944e": "Test_00/Level_3.pkl",
            "72da257c-c962-4c73-94f2-384ef29dd428": "Test_00/Level_4.pkl",
            "b65f7a9c-de78-4ccb-a4e3-026bde970f4f": "Test_00/Level_5.pkl",
            "112cbd1f-46af-4383-b9cd-04b2352810ed": "Test_00/Level_6.pkl",
            "48de141b-d842-461c-a271-55559b092e51": "Test_00/Level_7.pkl",
            "045d9491-b232-42c1-899c-b1795c8d1b2b": "Test_00/Level_8.pkl",
            "5c8dd9b4-0247-4c1c-a947-d8f35f24f5e4": "Test_00/Level_9.pkl",
            "32eb3396-3b75-4a0c-8d3b-b495d28b0a3a": "Test_02/Level_0.pkl",
            "185f08b4-611a-4dc4-a850-dcd6d9e5cf24": "Test_02/Level_1.pkl",
            "5c2df438-2baa-4f70-8631-d6b34764cd86": "Test_02/Level_2.pkl",
            "315d9f98-f782-4d4c-baf2-737c77f81dc1": "Test_02/Level_3.pkl",
            "a03cec9c-00f2-49f6-a847-dca41142b5b2": "Test_02/Level_4.pkl",
            "41a0f117-4dc5-4887-a99c-576dd7b49b95": "Test_02/Level_5.pkl",
            "fbb94df9-95d7-46b9-b5f8-366422a3d819": "Test_02/Level_6.pkl",
            "8d5ad18b-10d6-404e-bc24-0d55114c4eb7": "Test_02/Level_7.pkl",
            "fd267e9e-e541-4667-9e2c-257d19ad04d4": "Test_02/Level_8.pkl",
            "3ab18332-4e95-40af-982a-c011a2e1e251": "Test_02/Level_9.pkl",
            "8ae85491-50c4-4f45-b383-f1800019c556": "Test_04/Level_0.pkl",
            "e99078d6-835e-42cb-b150-9ba404f88d61": "Test_04/Level_1.pkl",
            "28cab995-eab5-4056-aab6-5973386d4f4f": "Test_04/Level_2.pkl",
            "1dc5ce60-64c4-46be-8bff-0a282cbefcc5": "Test_04/Level_3.pkl",
            "76f5d373-0edf-42c1-9492-610f33422ed2": "Test_04/Level_4.pkl",
            "4e263fb4-962a-4a2d-8428-39c50004ff55": "Test_04/Level_5.pkl",
            "79e63cb0-ef61-494a-82b2-f8b665a5d629": "Test_04/Level_6.pkl",
            "ebc0a135-7b16-46d0-a990-c3e5a13cc349": "Test_04/Level_7.pkl",
            "91e4a314-afc0-480f-a0a6-4cd573a03225": "Test_04/Level_8.pkl",
            "4b9daead-f17e-4922-863e-ad18426d0541": "Test_04/Level_9.pkl",
            "e12394b4-fd97-46fb-a5ff-243fed1a0741": "Test_06/Level_0.pkl",
            "96b3203b-07ea-4b25-af4b-aa15a3d3f6da": "Test_06/Level_1.pkl",
            "f708e54c-6b79-4e45-9a71-d0cdebb27358": "Test_06/Level_2.pkl",
            "72b02860-833b-434f-88c1-bdb85c71ba73": "Test_06/Level_3.pkl",
            "7bca64f3-cbdb-416d-87e7-5cf98ad5b9bf": "Test_06/Level_4.pkl",
            "41580314-3ca1-4187-a956-157f80e08984": "Test_06/Level_5.pkl",
            "03d6b4bf-56d6-4a0d-ac0d-7a65f43295b1": "Test_06/Level_6.pkl",
            "63a64a05-6b31-4079-b6bc-2be68817dcbe": "Test_06/Level_7.pkl",
            "817bbc0e-2ce6-4bd6-bf00-ba30c7daf0a1": "Test_06/Level_8.pkl",
            "c4e99457-cb96-450e-a970-c0b2d26f5c42": "Test_06/Level_9.pkl",
            "8225e8ff-48e4-41a2-91c5-5f7d41e11474": "Test_08/Level_0.pkl",
            "30f48ce1-8d44-411b-b232-253faabdc1a0": "Test_08/Level_1.pkl",
            "4389aa6c-99cb-4484-8d60-619f74c881b8": "Test_08/Level_2.pkl",
            "050cede5-e8a2-4d49-9409-0dfd564bfde1": "Test_08/Level_3.pkl",
            "de55474d-90d6-4ee4-9abe-dd683b22ffcd": "Test_08/Level_4.pkl",
            "b3db09ba-b057-477d-b6a8-764ee6b875a5": "Test_08/Level_5.pkl",
            "3d1938c2-7312-41a3-9779-e8ad7e349cc2": "Test_08/Level_6.pkl",
            "b0a7f361-9958-4683-945b-8eb8d956a362": "Test_08/Level_7.pkl",
            "1eebdb79-9995-45c1-ac87-0d10d14a192d": "Test_08/Level_8.pkl",
            "1904fc77-283c-443f-a633-6e045635012e": "Test_08/Level_9.pkl",
        }[scenario_id]

def mean_punctuality_aggregator(scores):
    data = np.array(scores).transpose()
    # step rewards are (0,0), only take episode rewards with >0 agents in the second column:
    n_stops_on_time = data[0][data[1] > 0]
    n_stops = data[1][data[1] > 0]
    scenario_punctuality = np.divide(n_stops_on_time, n_stops)
    return np.mean(scenario_punctuality)

