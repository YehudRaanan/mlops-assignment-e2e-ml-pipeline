import json
import os
import re
import shutil
import subprocess
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(os.environ.get("PROJECT_ROOT", Path(__file__).resolve().parents[1]))
RUNS_ROOT = Path(os.environ.get("RUNS_ROOT", PROJECT_ROOT / "runs"))
MINI_SWE_AGENT_ROOT = Path(os.environ.get("MINI_SWE_AGENT_ROOT", PROJECT_ROOT.parent / "mini-swe-agent"))


def uv_bin() -> str:
    configured = os.environ.get("UV_BIN")
    if configured:
        return configured
    discovered = shutil.which("uv")
    if discovered:
        return discovered
    return str(Path.home() / ".local" / "bin" / "uv")


def _safe_run_id(value: str) -> str:
    run_id = re.sub(r"[^A-Za-z0-9_.-]+", "-", value.strip())
    return run_id.strip("-") or _default_run_id()


def _default_run_id() -> str:
    return datetime.now(timezone.utc).strftime("run-%Y%m%dT%H%M%SZ")


def build_run_config(params: dict[str, Any]) -> dict[str, Any]:
    run_id = params.get("run_id") or _default_run_id()

    return {
        "run_id": _safe_run_id(str(run_id)),
        "split": params["split"],
        "subset": params["subset"],
        "workers": int(params["workers"]),
        "model": params["model"],
        "task_slice": params.get("task_slice") or "0:1",
        "cost_limit": float(params.get("cost_limit", 0)),
        "step_limit": int(params.get("step_limit", 20)),
        "dry_run": bool(params.get("dry_run", True)),
        "artifact_bucket": params.get("artifact_bucket") or "",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }


def load_dotenv_file() -> dict[str, str]:
    env_path = PROJECT_ROOT / ".env"
    if not env_path.exists():
        return {}

    values = {}
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        values[key.strip()] = value.strip().strip('"').strip("'")
    return values


def prepare_run_dir(run_config: dict[str, Any]) -> str:
    run_dir = RUNS_ROOT / run_config["run_id"]
    (run_dir / "run-agent" / "trajectories").mkdir(parents=True, exist_ok=True)
    (run_dir / "run-eval" / "logs").mkdir(parents=True, exist_ok=True)
    (run_dir / "run-eval" / "reports").mkdir(parents=True, exist_ok=True)

    config_path = run_dir / "config.json"
    config_path.write_text(json.dumps(run_config, indent=2) + "\n", encoding="utf-8")

    manifest = {
        "run_id": run_config["run_id"],
        "config": "config.json",
        "run_agent_dir": "run-agent",
        "run_eval_dir": "run-eval",
    }
    (run_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n",
        encoding="utf-8",
    )

    return str(run_dir)


def run_agent_batch(run_dir: str) -> str:
    run_path = Path(run_dir)
    run_config = json.loads((run_path / "config.json").read_text(encoding="utf-8"))
    agent_dir = run_path / "run-agent"
    trajectories_dir = agent_dir / "trajectories"

    if run_config["dry_run"]:
        preds_path = agent_dir / "preds.json"
        preds = [
            {
                "instance_id": "dry-run",
                "model_name_or_path": run_config["model"],
                "model_patch": "",
            }
        ]
        preds_path.write_text(json.dumps(preds, indent=2) + "\n", encoding="utf-8")
        (trajectories_dir / "dry-run.txt").write_text(
            "Dry run: mini-swe-agent was not executed.\n",
            encoding="utf-8",
        )
        return str(preds_path)

    command = [
        uv_bin(),
        "run",
        "mini-extra",
        "swebench",
        "--subset",
        run_config["subset"],
        "--split",
        run_config["split"],
        "--model",
        run_config["model"],
        "--slice",
        run_config["task_slice"],
        "--config",
        str(MINI_SWE_AGENT_ROOT / "src" / "minisweagent" / "config" / "benchmarks" / "swebench.yaml"),
        "--workers",
        str(run_config["workers"]),
        "-o",
        str(trajectories_dir),
    ]

    if run_config["cost_limit"] > 0:
        command.extend(["-c", f"agent.cost_limit={run_config['cost_limit']}"])
    if run_config["step_limit"] > 0:
        command.extend(["-c", f"agent.step_limit={run_config['step_limit']}"])

    subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        env={**os.environ, **load_dotenv_file(), "MSWEA_COST_TRACKING": "ignore_errors"},
        check=True,
    )

    preds_path = trajectories_dir / "preds.json"
    if not preds_path.exists():
        raise FileNotFoundError(f"Expected predictions file was not created: {preds_path}")

    final_preds_path = agent_dir / "preds.json"
    final_preds_path.write_text(preds_path.read_text(encoding="utf-8"), encoding="utf-8")
    return str(final_preds_path)


def run_swebench_eval(preds_path: str) -> str:
    preds = Path(preds_path)
    run_path = preds.parents[1]
    run_config = json.loads((run_path / "config.json").read_text(encoding="utf-8"))
    eval_dir = run_path / "run-eval"
    logs_dir = eval_dir / "logs"
    reports_dir = eval_dir / "reports"

    if run_config["dry_run"]:
        report = {
            "run_id": run_config["run_id"],
            "dry_run": True,
            "resolved": 0,
            "total": 1,
            "note": "Dry run: SWE-bench evaluation was not executed.",
        }
        (reports_dir / "report.json").write_text(
            json.dumps(report, indent=2) + "\n",
            encoding="utf-8",
        )
        (logs_dir / "dry-run.log").write_text(
            "Dry run: SWE-bench evaluation was not executed.\n",
            encoding="utf-8",
        )
        return str(eval_dir)

    command = [
        uv_bin(),
        "run",
        "python",
        "-m",
        "swebench.harness.run_evaluation",
        "--dataset_name",
        "princeton-nlp/SWE-bench_Verified",
        "--predictions_path",
        str(preds),
        "--max_workers",
        str(run_config["workers"]),
        "--run_id",
        run_config["run_id"],
    ]

    subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        env={**os.environ, **load_dotenv_file()},
        check=True,
    )

    report_candidates = sorted(
        PROJECT_ROOT.glob(f"*.{run_config['run_id']}.json"),
        key=lambda path: path.stat().st_mtime,
        reverse=True,
    )
    if not report_candidates:
        raise FileNotFoundError(f"SWE-bench report for run_id={run_config['run_id']} was not found")

    report_path = reports_dir / "report.json"
    shutil.copyfile(report_candidates[0], report_path)
    report = json.loads(report_path.read_text(encoding="utf-8"))
    summary_lines = [
        f"run_id={run_config['run_id']}",
        f"report={report_candidates[0].name}",
        f"submitted_instances={report.get('submitted_instances', 0)}",
        f"completed_instances={report.get('completed_instances', 0)}",
        f"resolved_instances={report.get('resolved_instances', 0)}",
        f"empty_patch_instances={report.get('empty_patch_instances', 0)}",
        f"error_instances={report.get('error_instances', 0)}",
    ]
    (logs_dir / "evaluation-summary.log").write_text("\n".join(summary_lines) + "\n", encoding="utf-8")
    return str(eval_dir)


def collect_metrics(eval_dir: str) -> str:
    eval_path = Path(eval_dir)
    run_path = eval_path.parent
    report_path = eval_path / "reports" / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))

    total = int(report.get("total", report.get("submitted_instances", report.get("total_instances", 0))))
    resolved = int(report.get("resolved", report.get("resolved_instances", 0)))
    metrics = {
        "total": total,
        "resolved": resolved,
        "resolution_rate": resolved / total if total else 0.0,
        "empty_patch": int(report.get("empty_patch_instances", 0)),
        "error": int(report.get("error_instances", 0)),
        "dry_run": bool(report.get("dry_run", False)),
    }

    metrics_path = run_path / "metrics.json"
    metrics_path.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    return str(metrics_path)


def _mlflow_request(tracking_uri: str, method: str, path: str, payload: dict[str, Any] | None = None) -> dict[str, Any]:
    url = tracking_uri.rstrip("/") + path
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        headers["Content-Type"] = "application/json"

    request = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(request, timeout=30) as response:
            body = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8")
        raise RuntimeError(f"MLflow request failed: {method} {url} -> {exc.code}: {body}") from exc

    return json.loads(body) if body else {}


def _get_or_create_experiment(tracking_uri: str, name: str) -> str:
    query = urllib.parse.urlencode({"experiment_name": name})
    try:
        response = _mlflow_request(
            tracking_uri,
            "GET",
            f"/api/2.0/mlflow/experiments/get-by-name?{query}",
        )
        experiment = response.get("experiment")
        if experiment:
            return experiment["experiment_id"]
    except RuntimeError:
        pass

    response = _mlflow_request(
        tracking_uri,
        "POST",
        "/api/2.0/mlflow/experiments/create",
        {"name": name},
    )
    return response["experiment_id"]


def update_manifest(run_path: Path, updates: dict[str, Any]) -> None:
    manifest_path = run_path / "manifest.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    manifest.update(updates)
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


def upload_run_artifacts(run_path: Path) -> str:
    config = json.loads((run_path / "config.json").read_text(encoding="utf-8"))
    bucket = str(config.get("artifact_bucket", "")).strip()
    if not bucket:
        return ""

    bucket = bucket.removeprefix("gs://").rstrip("/")
    artifact_uri = f"gs://{bucket}/runs/{config['run_id']}"
    subprocess.run(
        ["gcloud", "storage", "cp", "--recursive", str(run_path), artifact_uri],
        cwd=PROJECT_ROOT,
        check=True,
    )
    return artifact_uri


def log_mlflow_run(metrics_path: str, artifact_uri: str = "") -> str:
    metrics_file = Path(metrics_path)
    run_path = metrics_file.parent
    config = json.loads((run_path / "config.json").read_text(encoding="utf-8"))
    metrics = json.loads(metrics_file.read_text(encoding="utf-8"))
    env = {**os.environ, **load_dotenv_file()}
    tracking_uri = env.get("MLFLOW_TRACKING_URI", "http://localhost:5000")

    experiment_id = _get_or_create_experiment(tracking_uri, "coding-agent-evals")
    run_response = _mlflow_request(
        tracking_uri,
        "POST",
        "/api/2.0/mlflow/runs/create",
        {
            "experiment_id": experiment_id,
            "start_time": int(time.time() * 1000),
            "run_name": config["run_id"],
        },
    )
    mlflow_run_id = run_response["run"]["info"]["run_id"]

    params = [
        {"key": key, "value": str(value)}
        for key, value in config.items()
        if key != "created_at"
    ]
    metric_entries = [
        {"key": key, "value": float(value), "timestamp": int(time.time() * 1000), "step": 0}
        for key, value in metrics.items()
        if isinstance(value, (int, float, bool))
    ]
    tags = [
        {"key": "artifact_path", "value": str(run_path)},
        {"key": "config_path", "value": str(run_path / "config.json")},
    ]
    if artifact_uri:
        tags.append({"key": "artifact_uri", "value": artifact_uri})

    _mlflow_request(
        tracking_uri,
        "POST",
        "/api/2.0/mlflow/runs/log-batch",
        {"run_id": mlflow_run_id, "params": params, "metrics": metric_entries, "tags": tags},
    )
    _mlflow_request(
        tracking_uri,
        "POST",
        "/api/2.0/mlflow/runs/update",
        {"run_id": mlflow_run_id, "status": "FINISHED", "end_time": int(time.time() * 1000)},
    )
    return mlflow_run_id



def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Run evaluation pipeline steps")
    subparsers = parser.add_subparsers(dest="command", required=True)

    run_agent_parser = subparsers.add_parser("run-agent")
    run_agent_parser.add_argument("run_dir")

    run_eval_parser = subparsers.add_parser("run-eval")
    run_eval_parser.add_argument("preds_path")

    collect_parser = subparsers.add_parser("collect-metrics")
    collect_parser.add_argument("eval_dir")

    args = parser.parse_args()
    if args.command == "run-agent":
        print(run_agent_batch(args.run_dir))
    elif args.command == "run-eval":
        print(run_swebench_eval(args.preds_path))
    elif args.command == "collect-metrics":
        print(collect_metrics(args.eval_dir))


if __name__ == "__main__":
    main()
