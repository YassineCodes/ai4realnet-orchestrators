# Loaded by Python at start-up in the processes started by Ray (node agent, dashboard, workers) only:
# CurriculumAgent.train() puts this folder in their PYTHONPATH. Ray 2.5 (pinned by curriculumagent)
# only supports pydantic 1 and runs without pydantic (minimal installation); pydantic 2 (required by
# fab-clientlib) makes its node agent crash, and the raylet with it. pydantic is hidden from them.
import sys

sys.modules["pydantic"] = None  # "import pydantic..." raises ImportError
