"""Run one RAG evaluation and record its parameters, metrics, and artifacts."""

import json
import logging
from datetime import datetime
from pathlib import Path

import mlflow
from dotenv import load_dotenv

from src.app.rag_workflow import langfuse
from src.config.parameter_config import PROJECT_ROOT, params_config
from src.data.generate_eval_dataset import generate_evaluation_dataset
from src.evals.application_evals.evaluate_rag_app import evaluate_app
from utils.mlflow_utils import (
    CHALLENGER,
    configure_tracking,
    demote_stale_challengers,
    get_experiment_id,
    log_run_info,
    set_stage,
)


load_dotenv(PROJECT_ROOT / ".env")
LOGGER = logging.getLogger("experiment")


def flatten_params(values: dict, prefix: str = "") -> dict[str, str | int | float | bool]:
    """Flatten nested settings so MLflow can store each setting as a parameter."""
    flattened = {}
    for key, value in values.items():
        full_key = f"{prefix}.{key}" if prefix else key
        if isinstance(value, dict):
            flattened.update(flatten_params(value, full_key))
        else:
            flattened[full_key] = value
    return flattened


def latest_file(folder: Path, suffix: str) -> Path:
    candidates = list(folder.glob(f"*{suffix}"))
    if not candidates:
        raise FileNotFoundError(f"No {suffix} files found in {folder}")
    return max(candidates, key=lambda path: path.stat().st_mtime)


def metrics_from_results(results_path: Path) -> dict[str, float]:
    """Average each DeepEval metric score from its JSON report."""
    with results_path.open(encoding="utf-8") as file:
        results = json.load(file)

    averages = {}
    for metric in results.get("metricsScores", []):
        scores = [float(score) for score in metric.get("scores", [])]
        if scores:
            metric_name = metric["metric"]
            name = (
                metric_name.removesuffix("[GEval]")
                if "[GEval]" in metric_name
                else metric_name.strip()
            )
            averages[name] = round(sum(scores) / len(scores), 2)
    if not averages:
        raise ValueError(f"No metric scores found in {results_path}")
    return averages


def get_code_files() -> list[Path]:
    """Return the project files that define this experiment."""
    return [
        PROJECT_ROOT / "params.yaml",
        PROJECT_ROOT / "pyproject.toml",
        PROJECT_ROOT / "uv.lock",
        PROJECT_ROOT / "src" / "config" / "parameter_config.py",
        PROJECT_ROOT / "src" / "app" / "rag_workflow.py",
        PROJECT_ROOT / "src" / "app" / "clients.py",
        PROJECT_ROOT / "src" / "app" / "vector_store.py",
        PROJECT_ROOT / "src" / "data" / "generate_eval_dataset.py",
        PROJECT_ROOT / "src" / "data" / "generate_goldens.py",
        PROJECT_ROOT / "src" / "evals" / "application_evals" / "evaluate_rag_app.py",
        PROJECT_ROOT / "utils" / "mlflow_utils.py",
        Path(__file__).resolve(),
        PROJECT_ROOT / "src" / "experiment" / "promote_challenger.py",
        PROJECT_ROOT / "src" / "experiment" / "reject_challenger.py",
    ]


def run_experiment() -> str:
    """Build a fresh evaluation set, score it, and save one tracked MLflow run."""
    tracking_uri = configure_tracking()
    experiment_name = params_config["experiment"]["name"]
    mlflow.set_experiment(experiment_name)
    experiment_id = get_experiment_id(experiment_name)

    removed = demote_stale_challengers(experiment_id)
    LOGGER.info("Pre-flight: demoted %s stale challenger run(s).", removed)

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_name = f"candidate_{params_config['rag_app']['prompt_label']}_{timestamp}"
    LOGGER.info("Tracking at %s", tracking_uri)
    LOGGER.info("Starting candidate run. Evaluation uses sequential model calls.")

    run = None
    try:
        with mlflow.start_run(run_name=run_name) as active_run:
            run = active_run
            mlflow.log_params(flatten_params(params_config))

            LOGGER.info("Creating the evaluation dataset from golden questions...")
            evaluation_dataset_path = generate_evaluation_dataset()

            LOGGER.info("Scoring the saved answers sequentially...")
            evaluate_app()

            results_dir = PROJECT_ROOT / "reports" / params_config["evaluation"]["results_dir"]
            reports_dir = PROJECT_ROOT / "reports" / params_config["evaluation"]["report_dir"]
            results_path = latest_file(results_dir, ".json")
            report_path = latest_file(reports_dir, ".md")
            mlflow.log_metrics(metrics_from_results(results_path))
            mlflow.log_artifact(str(results_path), artifact_path="results")
            mlflow.log_artifact(str(report_path), artifact_path="reports")
            mlflow.log_artifact(str(evaluation_dataset_path), artifact_path="datasets/evaluation")

            golden_path = (
                PROJECT_ROOT
                / "data"
                / "evaluation"
                / "goldens"
                / f"{params_config['golden_dataset']['filename']}.json"
            )
            mlflow.log_artifact(str(golden_path), artifact_path="datasets/goldens")
            prompt = langfuse.get_prompt(
                name=params_config["rag_app"]["prompt_name"],
                type="text",
                label=params_config["rag_app"]["prompt_label"],
            )
            mlflow.log_text(prompt.prompt, "system_prompt.txt")
            mlflow.log_param("langfuse.prompt_version", str(prompt.version))
            for code_path in get_code_files():
                if code_path.is_file():
                    mlflow.log_artifact(str(code_path), artifact_path="code")

        set_stage(run.info.run_id, CHALLENGER)
        LOGGER.info("Run tagged stage=%s", CHALLENGER)

        log_run_info(run.info.run_id, run.info.run_name)
        LOGGER.info("Experiment complete. Run ID: %s", run.info.run_id)
        return run.info.run_id
    finally:
        langfuse.flush()


def main() -> None:
    run_experiment()


if __name__ == "__main__":
    main()
