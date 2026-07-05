# Evaluation Pipeline Report

## Architecture

The submission implements two configurable Airflow DAGs: `dags/evaluate_agent.py` for the required/easy path and `dags/evaluate_agent_docker.py` for the optional DockerOperator path. Both DAGs run:

```text
prepare_run -> run_agent -> run_eval -> summarize_and_log
```

`prepare_run` reads Airflow parameters and creates `runs/<run-id>/config.json`. `run_agent` calls `mini-extra swebench` and stores predictions plus trajectories under `run-agent/`. `run_eval` calls the SWE-bench harness and stores the evaluation report and summary log under `run-eval/`. `summarize_and_log` writes `metrics.json`, uploads the run folder to GCS, and logs params, metrics, and artifact references to MLflow.

`evaluate_agent_docker` runs the agent and evaluation steps inside the Docker image `mlops-assignment-e2e-ml-pipeline:latest` via Airflow `DockerOperator`.

## Airflow Parameters

The DAG is configurable from the Airflow UI. Important parameters:

| Parameter | Meaning | Example |
|---|---|---|
| `split` | SWE-bench split | `test` |
| `subset` | SWE-bench subset | `verified` |
| `workers` | Parallel workers | `1` |
| `model` | LiteLLM/Nebius model id | `nebius/moonshotai/Kimi-K2.6` |
| `task_slice` | Dataset slice | `0:1` |
| `run_id` | Optional fixed run id | empty for automatic |
| `cost_limit` | mini-swe-agent cost limit override | `0.5` |
| `step_limit` | mini-swe-agent step limit override | `50` |
| `dry_run` | Test wiring without model/eval cost | `false` |
| `artifact_bucket` | GCS bucket for run artifacts | `family-album-yupale-mlops-ex3-artifacts` |

## Artifact Layout

Each run writes a reconstructable directory:

```text
runs/<run-id>/
  config.json
  manifest.json
  metrics.json
  run-agent/
    preds.json
    trajectories/
  run-eval/
    logs/
      evaluation-summary.log
    reports/
      report.json
```

The same run folder is uploaded to:

```text
gs://family-album-yupale-mlops-ex3-artifacts/runs/<run-id>
```

A complete sample run folder is committed at `runs/run-20260705T091735Z/` (the successful real run) so the artifact structure can be inspected without GCS access.

## Completed Runs

Dry-run verification:

```text
run-20260705T085119Z
```

First real low-limit run:

```text
run-20260705T090938Z
resolved: 0 / 1
dry_run: false
```

Successful real run:

```text
run-20260705T091735Z
resolved: 1 / 1
resolution_rate: 1.0
dry_run: false
artifact_uri: gs://family-album-yupale-mlops-ex3-artifacts/runs/run-20260705T091735Z
mlflow_run_id: 3116994a833a48519b03694d38bee769
```

Optional DockerOperator dry-run verification:

```text
run-20260705T100240Z
DAG: evaluate_agent_docker
state: success
execution_mode: docker_operator
artifact_uri: gs://family-album-yupale-mlops-ex3-artifacts/runs/run-20260705T100240Z
```

## How To Run

Start Airflow and MLflow on the VM, then open:

```text
Airflow: http://localhost:8080
MLflow: http://localhost:5000
```

Trigger the `evaluate_agent` DAG with a small real configuration:

```json
{
  "dry_run": false,
  "task_slice": "0:1",
  "workers": 1,
  "cost_limit": 0.5,
  "step_limit": 50,
  "artifact_bucket": "family-album-yupale-mlops-ex3-artifacts"
}
```

For a no-cost wiring test, set `dry_run` to `true`.

To run the optional DockerOperator DAG from the VM CLI:

```bash
AIRFLOW_HOME=~/airflow AIRFLOW__CORE__DAGS_FOLDER=~/mlops-ex3/mlops-assignment-e2e-ml-pipeline/dags \
  ~/.local/bin/uv tool run --from apache-airflow --with apache-airflow-providers-docker \
  airflow dags test evaluate_agent_docker 2026-07-18
```

## MLflow

Experiment name:

```text
coding-agent-evals
```

Logged data includes parameters, metrics, local artifact path, and GCS `artifact_uri`.

## Screenshots

Airflow graph view of a completed `evaluate_agent` run (all four tasks `success`):

![Airflow DAG](screenshots/airflow_dag.png)

MLflow `coding-agent-evals` experiment with logged runs and the `resolution_rate`, `resolved`, and `total` metric columns:

![MLflow runs](screenshots/mlflow_runs.png)

GCS bucket listing showing uploaded run folders and the full artifact tree of the successful run (`gcloud storage ls` output):

![Object storage artifacts](screenshots/object_storage_artifacts.png)

## Deployment Notes

The verified deployment used standalone Airflow and MLflow on a GCP VM. A `docker-compose.yaml` is included as a production-style starting point for running Airflow and MLflow services together.

`evaluate_agent` covers the required/easy-mode subprocess path. `evaluate_agent_docker` covers the optional production-style path by isolating the agent and SWE-bench evaluation steps in Docker containers. To use it from Airflow, the Docker provider must be installed or Airflow must be started with `apache-airflow-providers-docker`.
