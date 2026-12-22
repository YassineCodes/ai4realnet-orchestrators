import os
import subprocess
import sys
from pathlib import Path
from typing import Optional

import pytest
from mockito import ANY, unstub, when

from ai4realnet_orchestrators.railway import abstract_test_runner_railway, test_runner_kpi_af_051_railway, test_runner_kpi_df_016_railway, \
  test_runner_kpi_nf_045_railway, test_runner_kpi_pf_026_railway, test_runner_kpi_rs_058_railway
from ai4realnet_orchestrators.railway.abstract_test_runner_railway import parse_snapshot_interval
from ai4realnet_orchestrators.railway.orchestrator_definitions import railway_orchestrator

KPI_AF_051_RAILWAY = "b2e91a79-1390-414f-bf5d-8a6fd93c6080"
KPI_DF_016_RAILWAY = "6ff3c588-357c-41a6-a45a-2bd946b158c8"
KPI_NF_045_RAILWAY = "e075d4a7-5cda-4d3c-83ac-69a0db1d74dd"
KPI_PF_026_RAILWAY = "98ceb866-5479-47e6-a735-81292de8ca65"
KPI_RS_058_RAILWAY = "1cbf44c3-0c82-4f9e-9857-c7c1d96d3ab9"


@pytest.fixture(autouse=True)
def _unstub():
  yield
  unstub()


@pytest.mark.parametrize("value, expected", [
  (None, "10"),
  ("", "10"),
  ("0", "0"),
  ("1", "1"),
  ("25", "25"),
  (" 5 ", "5"),
])
def test_parse_snapshot_interval(value, expected):
  assert parse_snapshot_interval(value) == expected


@pytest.mark.parametrize("value", ["-1", "ten", "1.5", " "])
def test_parse_snapshot_interval_rejects_invalid(value):
  with pytest.raises(ValueError, match=r"SNAPSHOT_INTERVAL must be a non-negative integer"):
    parse_snapshot_interval(value)


def _import_with_snapshot_interval(value: Optional[str]) -> subprocess.CompletedProcess:
  """Imports the module in a fresh interpreter, as the Celery worker does at startup."""
  env = {k: v for k, v in os.environ.items() if k != "SNAPSHOT_INTERVAL"}
  if value is not None:
    env["SNAPSHOT_INTERVAL"] = value
  code = "from ai4realnet_orchestrators.railway.abstract_test_runner_railway import SNAPSHOT_INTERVAL; print(SNAPSHOT_INTERVAL)"
  # from the repo root, so the package is found wherever pytest is started
  repo_root = Path(__file__).resolve().parents[2]
  return subprocess.run([sys.executable, "-c", code], env=env, cwd=repo_root, capture_output=True, text=True)


@pytest.mark.parametrize("value, expected", [(None, "10"), ("0", "0")])
def test_snapshot_interval_read_from_env_at_import(value, expected):
  result = _import_with_snapshot_interval(value)
  assert result.returncode == 0, result.stderr
  assert result.stdout.strip().splitlines()[-1] == expected


def test_invalid_snapshot_interval_fails_at_import():
  result = _import_with_snapshot_interval("-1")
  assert result.returncode != 0
  assert "SNAPSHOT_INTERVAL must be a non-negative integer (0 = no snapshots), got '-1'." in result.stderr


class _Stop(Exception):
  pass


def _record_exec_calls(test_id: str, num_calls: int):
  """Runs the runner's first scenario with `exec` stubbed: records the `generate_policy_args` of its first
  `num_calls` calls, then stops the scenario."""
  test_runner = railway_orchestrator.test_runners[test_id]
  calls = []

  def record(generate_policy_args, *args):
    calls.append(generate_policy_args)
    if len(calls) == num_calls:
      raise _Stop()

  when(test_runner).exec(ANY, ANY, ANY, ANY).thenAnswer(record)
  with pytest.raises(_Stop):
    test_runner.run_scenario(test_runner.scenario_ids[0], "some-submission")
  return calls


def _snapshot_interval(generate_policy_args):
  assert generate_policy_args.count("--snapshot-interval") == 1, generate_policy_args
  return generate_policy_args[generate_policy_args.index("--snapshot-interval") + 1]


@pytest.mark.parametrize("snapshot_interval", ["0", "7"])
@pytest.mark.parametrize("test_id, module, num_calls", [
  (KPI_PF_026_RAILWAY, test_runner_kpi_pf_026_railway, 1),
  # DLA baseline and submission run
  (KPI_DF_016_RAILWAY, test_runner_kpi_df_016_railway, 2),
  # no_malfunction and with_malfunction run
  (KPI_NF_045_RAILWAY, test_runner_kpi_nf_045_railway, 2),
  # the intervened run; the non-intervened run shares its args
  (KPI_RS_058_RAILWAY, test_runner_kpi_rs_058_railway, 1),
])
def test_runner_passes_snapshot_interval(test_id, module, num_calls, snapshot_interval, monkeypatch):
  monkeypatch.setattr(module, "SNAPSHOT_INTERVAL", snapshot_interval)
  calls = _record_exec_calls(test_id, num_calls)
  assert [_snapshot_interval(args) for args in calls] == [snapshot_interval] * num_calls


def test_kpi_af_051_ignores_snapshot_interval(monkeypatch):
  # AF-051 imports nothing of it today; patch its module too, so the test fails if it ever follows SNAPSHOT_INTERVAL
  monkeypatch.setattr(abstract_test_runner_railway, "SNAPSHOT_INTERVAL", "7")
  monkeypatch.setattr(test_runner_kpi_af_051_railway, "SNAPSHOT_INTERVAL", "7", raising=False)
  calls = _record_exec_calls(KPI_AF_051_RAILWAY, 1)
  assert _snapshot_interval(calls[0]) == "0"
