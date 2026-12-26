"""Run RAG evaluation and save settings, scores, and files to MLflow."""

import json
import os
from datetime import datetime
from pathlib import Path

import mlflow
from dotenv import load_dotenv

from src.app.rag_workflow import langfuse, langfuse_prompt
from src.config.parameter_config import PROJECT_ROOT, params_config
from src.data.generate_eval_dataset import generate_evaluation_dataset
from src.evals.application_evals.evaluate_rag_app import evaluate_app


load_dotenv(PROJECT_ROOT / ".env")


def flatten_params(values: dict, prefix: str = "") -> dict:
    """Turn nested settings into MLflow-friendly key/value pairs."""
    flattened = {}
    for key, value in values.items():
        full_key = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            flattened.update(flatten_params(value, full_key))
        else:
            flattened[full_key] = str(value)
    return flattened


def latest_file(folder: Path, suffix: str) -> Path:
    candidates = list(folder.glob(f"*{suffix}"))
    if not candidates:
        raise FileNotFoundError(f"No {suffix} files found in {folder}")
    return max(candidates, key=lambda path: path.stat().st_mtime)


def average_metrics(results_path: Path) -> dict[str, float]:
    """Read DeepEval scores and calculate one average per metric."""
    with results_path.open(encoding="utf-8") as file:
        results = json.load(file)

    averages = {}
    for metric in results.get("metricsScores", []):
        scores = [float(score) for score in metric.get("scores", [])]
        if scores:
            name = metric["metric"].replace("[GEval]", "").strip()
            name = name.lower().replace(" ", "_")
            averages[name] = round(sum(scores) / len(scores), 4)
    if not averages:
        raise ValueError(f"No metric scores were found in {results_path}")
    return averages


def run_experiment() -> str:
    """Generate a fresh eval dataset, evaluate it, and record the run."""
    tracking_uri = os.getenv("MLFLOW_TRACKING_URI")
    if not tracking_uri:
        database_path = (PROJECT_ROOT / "mlflow.db").as_posix()
        tracking_uri = f"sqlite:///{database_path}"
    mlflow.set_tracking_uri(tracking_uri)
    mlflow.set_experiment(params_config["experiment"]["name"])

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"{params_config['rag_app']['prompt_label']}_{timestamp}"
    print("Starting an experiment: evaluation will make paid model calls.")

    with mlflow.start_run(run_name=run_name) as run:
        mlflow.log_params(flatten_params(params_config))

        print("Creating evaluation dataset from the golden questions...")
        evaluation_dataset_path = generate_evaluation_dataset()

        print("Scoring the RAG answers...")
        evaluate_app()

        results_dir = PROJECT_ROOT / "reports" / params_config["evaluation"]["results_dir"]
        report_dir = PROJECT_ROOT / "reports" / params_config["evaluation"]["report_dir"]
        results_path = latest_file(results_dir, ".json")
        report_path = latest_file(report_dir, ".md")

        mlflow.log_metrics(average_metrics(results_path))
        mlflow.log_artifact(str(results_path), artifact_path="results")
        mlflow.log_artifact(str(report_path), artifact_path="reports")
        mlflow.log_artifact(str(evaluation_dataset_path), artifact_path="datasets")

        golden_path = (
            PROJECT_ROOT
            / "data"
            / "evaluation"
            / "goldens"
            / f"{params_config['golden_dataset']['filename']}.json"
        )
        mlflow.log_artifact(str(golden_path), artifact_path="datasets")

        mlflow.log_text(langfuse_prompt.prompt, "system_prompt.txt")
        mlflow.log_param("langfuse.prompt_version", str(langfuse_prompt.version))

        code_paths = [
            PROJECT_ROOT / "params.yaml",
            PROJECT_ROOT / "pyproject.toml",
            PROJECT_ROOT / "uv.lock",
            PROJECT_ROOT / "src" / "config" / "parameter_config.py",
            PROJECT_ROOT / "src" / "aicredits_config.py",
            PROJECT_ROOT / "src" / "app" / "rag_workflow.py",
            PROJECT_ROOT / "src" / "data" / "generate_goldens.py",
            PROJECT_ROOT / "src" / "data" / "generate_eval_dataset.py",
            PROJECT_ROOT / "src" / "evals" / "application_evals" / "evaluate_rag_app.py",
            Path(__file__).resolve(),
        ]
        for code_path in code_paths:
            mlflow.log_artifact(str(code_path), artifact_path="code")

        print(f"Experiment recorded in MLflow. Run ID: {run.info.run_id}")
        return run.info.run_id
    

if __name__ == "__main__":
    try:
        run_experiment()
    finally:
        langfuse.flush()
