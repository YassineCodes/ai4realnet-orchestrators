import uuid

from ai4realnet_orchestrators.test_runner import TestRunner


class DummyTestRunner(TestRunner):
    def run_scenario(self, scenario_id: str, submission_id: str):
        return {
            "key_1": "value_1",
            "key_2": "value_2",
        }


def test_test_runner_run():
    test_id = uuid.uuid4()
    scenario1_id = str(uuid.uuid4())
    scenario2_id = str(uuid.uuid4())
    results = DummyTestRunner(
        test_id=str(test_id), scenario_ids=[scenario1_id, scenario2_id]
    ).run()
    assert results == [(scenario1_id, "key_1", "value_1"),
                       (scenario1_id, "key_2", "value_2"),
                       (scenario2_id, "key_1", "value_1"),
                       (scenario2_id, "key_2", "value_2"), ]


def test_test_runner_run_restricted():
    scenario1_id = str(uuid.uuid4())
    scenario2_id = str(uuid.uuid4())
    test_runner = DummyTestRunner(test_id=str(uuid.uuid4()), scenario_ids=[scenario1_id, scenario2_id])
    results = test_runner.run(scenario_ids=[scenario2_id])
    assert results == [(scenario2_id, "key_1", "value_1"),
                       (scenario2_id, "key_2", "value_2"), ]
    # the runner's own scenarios stay untouched for later submissions
    assert test_runner.scenario_ids == [scenario1_id, scenario2_id]


def test_test_runner_run_empty_restriction_runs_nothing():
    test_runner = DummyTestRunner(test_id=str(uuid.uuid4()), scenario_ids=[str(uuid.uuid4())])
    assert test_runner.run(scenario_ids=[]) == []
