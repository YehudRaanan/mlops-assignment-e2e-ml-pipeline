from datetime import datetime
from pathlib import Path
import sys

sys.path.append(str(Path(__file__).resolve().parents[1]))

from airflow.decorators import dag, task
from airflow.models.param import Param
from airflow.operators.python import get_current_context

from pipeline.evaluate_steps import (
    PROJECT_ROOT,
    build_run_config,
    collect_metrics,
    log_mlflow_run,
    prepare_run_dir,
    subprocess,
    update_manifest,
    upload_run_artifacts,
)

try:
    from docker.types import Mount
    from airflow.providers.docker.operators.docker import DockerOperator
except ImportError:
    DockerOperator = None
    Mount = None

IMAGE = "mlops-assignment-e2e-ml-pipeline:latest"
CONTAINER_PROJECT_ROOT = "/workspace"
CONTAINER_MINI_SWE_ROOT = "/mini-swe-agent"

COMMON_PARAMS = {
    "split": Param("test", type="string"),
    "subset": Param("verified", type="string"),
    "workers": Param(1, type="integer", minimum=1),
    "model": Param("nebius/moonshotai/Kimi-K2.6", type="string"),
    "task_slice": Param("0:1", type="string"),
    "run_id": Param("", type="string"),
    "cost_limit": Param(0, type="number", minimum=0),
    "step_limit": Param(20, type="integer", minimum=1),
    "dry_run": Param(True, type="boolean"),
    "artifact_bucket": Param("family-album-yupale-mlops-ex3-artifacts", type="string"),
}


def docker_mounts():
    return [
        Mount(source=str(PROJECT_ROOT), target=CONTAINER_PROJECT_ROOT, type="bind"),
        Mount(source=str(PROJECT_ROOT.parent / "mini-swe-agent"), target=CONTAINER_MINI_SWE_ROOT, type="bind"),
        Mount(source="/var/run/docker.sock", target="/var/run/docker.sock", type="bind"),
    ]


def docker_environment():
    return {
        "PROJECT_ROOT": CONTAINER_PROJECT_ROOT,
        "RUNS_ROOT": f"{CONTAINER_PROJECT_ROOT}/runs",
        "MINI_SWE_AGENT_ROOT": CONTAINER_MINI_SWE_ROOT,
        "UV_BIN": "/bin/uv",
        "MSWEA_COST_TRACKING": "ignore_errors",
    }


if DockerOperator is not None:

    @dag(
        dag_id="evaluate_agent_docker",
        start_date=datetime(2024, 1, 1),
        schedule=None,
        catchup=False,
        params=COMMON_PARAMS,
    )
    def evaluate_agent_docker_dag():
        @task
        def prepare_run() -> str:
            context = get_current_context()
            run_config = build_run_config(context["params"])
            prepare_run_dir(run_config)
            return run_config["run_id"]

        @task
        def summarize_and_log(pipeline_run_id: str) -> str:
            run_path = PROJECT_ROOT / "runs" / pipeline_run_id
            metrics_path = collect_metrics(str(run_path / "run-eval"))
            update_manifest(
                run_path,
                {
                    "predictions": "run-agent/preds.json",
                    "trajectories_dir": "run-agent/trajectories",
                    "eval_logs_dir": "run-eval/logs",
                    "eval_report": "run-eval/reports/report.json",
                    "metrics": "metrics.json",
                    "mlflow_experiment": "coding-agent-evals",
                    "execution_mode": "docker_operator",
                    "docker_image": IMAGE,
                },
            )
            artifact_uri = upload_run_artifacts(run_path)
            if artifact_uri:
                update_manifest(run_path, {"artifact_uri": artifact_uri})
                subprocess.run(
                    ["gcloud", "storage", "cp", str(run_path / "manifest.json"), f"{artifact_uri}/manifest.json"],
                    cwd=PROJECT_ROOT,
                    check=True,
                )

            mlflow_run_id = log_mlflow_run(metrics_path, artifact_uri)
            update_manifest(run_path, {"mlflow_run_id": mlflow_run_id})
            if artifact_uri:
                subprocess.run(
                    ["gcloud", "storage", "cp", str(run_path / "manifest.json"), f"{artifact_uri}/manifest.json"],
                    cwd=PROJECT_ROOT,
                    check=True,
                )
            return metrics_path

        run_id = prepare_run()

        run_agent = DockerOperator(
            task_id="run_agent",
            image=IMAGE,
            command=(
                "python -m pipeline.evaluate_steps run-agent "
                f"{CONTAINER_PROJECT_ROOT}/runs/{{{{ ti.xcom_pull(task_ids='prepare_run') }}}}"
            ),
            working_dir=CONTAINER_PROJECT_ROOT,
            mounts=docker_mounts(),
            environment=docker_environment(),
            docker_url="unix://var/run/docker.sock",
            network_mode="bridge",
            mount_tmp_dir=False,
        )

        run_eval = DockerOperator(
            task_id="run_eval",
            image=IMAGE,
            command=(
                "python -m pipeline.evaluate_steps run-eval "
                f"{CONTAINER_PROJECT_ROOT}/runs/{{{{ ti.xcom_pull(task_ids='prepare_run') }}}}/run-agent/preds.json"
            ),
            working_dir=CONTAINER_PROJECT_ROOT,
            mounts=docker_mounts(),
            environment=docker_environment(),
            docker_url="unix://var/run/docker.sock",
            network_mode="bridge",
            mount_tmp_dir=False,
        )

        run_id >> run_agent >> run_eval >> summarize_and_log(run_id)


    evaluate_agent_docker = evaluate_agent_docker_dag()

else:

    @dag(
        dag_id="evaluate_agent_docker",
        start_date=datetime(2024, 1, 1),
        schedule=None,
        catchup=False,
        params=COMMON_PARAMS,
    )
    def evaluate_agent_docker_missing_provider_dag():
        @task
        def missing_provider() -> None:
            raise ImportError(
                "Install apache-airflow-providers-docker to use evaluate_agent_docker."
            )

        missing_provider()


    evaluate_agent_docker = evaluate_agent_docker_missing_provider_dag()
