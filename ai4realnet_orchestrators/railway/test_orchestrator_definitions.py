from ai4realnet_orchestrators.railway.orchestrator_definitions import railway_orchestrator

KPI_AF_051_RAILWAY = "b2e91a79-1390-414f-bf5d-8a6fd93c6080"
KPI_RS_058_RAILWAY = "1cbf44c3-0c82-4f9e-9857-c7c1d96d3ab9"


def test_scenario_ids_belong_to_one_test():
  # FAB accepts a result only for a scenario of the same test, so a scenario ID must not be shared between tests.
  test_ids_by_scenario_id = {}
  for test_id, test_runner in railway_orchestrator.test_runners.items():
    for scenario_id in test_runner.scenario_ids:
      other_test_id = test_ids_by_scenario_id.setdefault(scenario_id, test_id)
      assert other_test_id == test_id, f"Scenario {scenario_id} is in tests {other_test_id} and {test_id}."


def test_scenario_ids_have_scenario_data():
  for test_id in [KPI_AF_051_RAILWAY, KPI_RS_058_RAILWAY]:
    test_runner = railway_orchestrator.test_runners[test_id]
    for scenario_id in test_runner.scenario_ids:
      # raises KeyError for a scenario without a scenario file
      test_runner.load_scenario_data(scenario_id)
