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
    run_agent_batch,
    run_swebench_eval,
    subprocess,
    update_manifest,
    upload_run_artifacts,
)


@dag(
    dag_id="evaluate_agent",
    start_date=datetime(2024, 1, 1),
    schedule=None,
    catchup=False,
    params={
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
    },
)
def evaluate_agent_dag():
    @task
    def prepare_run() -> str:
        context = get_current_context()
        run_config = build_run_config(context["params"])
        return prepare_run_dir(run_config)

    @task
    def run_agent(run_dir: str) -> str:
        return run_agent_batch(run_dir)

    @task
    def run_eval(preds_path: str) -> str:
        return run_swebench_eval(preds_path)

    @task
    def summarize_and_log(eval_dir: str) -> str:
        metrics_path = collect_metrics(eval_dir)
        run_path = Path(metrics_path).parent
        update_manifest(
            run_path,
            {
                "predictions": "run-agent/preds.json",
                "trajectories_dir": "run-agent/trajectories",
                "eval_logs_dir": "run-eval/logs",
                "eval_report": "run-eval/reports/report.json",
                "metrics": "metrics.json",
                "mlflow_experiment": "coding-agent-evals",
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

    run_dir = prepare_run()
    preds_path = run_agent(run_dir)
    eval_dir = run_eval(preds_path)
    summarize_and_log(eval_dir)


evaluate_agent = evaluate_agent_dag()
