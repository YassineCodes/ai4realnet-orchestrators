# The evaluator container of the robustness/resilience KPIs (ROBUSTNESS_EVALUATOR_IMAGE): this repository and the
# railway requirements, without Docker or sudo. The orchestrator starts it read-only, without network, as user
# 65534 (see _evaluator_docker_args in test_runner_robustness_resilience_kpi_069_077.py). Built from the repository
# root, for every commit on main by .github/workflows/robustness-evaluator-image.yaml:
#
#   docker build -f ai4realnet_orchestrators/railway/evaluator/Dockerfile -t <image> .

# Has flatland-rl and its compiled dependencies; keep its version in step with railway/requirements.txt.
FROM ghcr.io/flatland-association/flatland-rl:v4.3.0-py3.12

ENV PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1

COPY requirements.txt /tmp/requirements/requirements.txt
COPY ai4realnet_orchestrators/railway/requirements.txt /tmp/requirements/railway-requirements.txt
RUN python -m pip install --no-cache-dir -r /tmp/requirements/requirements.txt -r /tmp/requirements/railway-requirements.txt \
 && rm -rf /tmp/requirements

# ROBUSTNESS_EVALUATOR_WORKDIR's default
WORKDIR /app/ai4realnet_orchestrators
COPY . .

USER 65534:65534
CMD ["python", "-m", "ai4realnet_orchestrators.railway.robustness_eval", "--help"]
