"""Shared runner for scoring one metric against the saved evaluation set."""

from pathlib import Path

from deepeval.dataset.dataset import EvaluationDataset
from dotenv import load_dotenv

from src.aicredits_config import configure_aicredits
from src.config.parameter_config import PROJECT_ROOT, params_config


def run_metric(metric, metric_name: str) -> None:
    load_dotenv(PROJECT_ROOT / ".env")
    configure_aicredits()

    dataset_name = params_config["evaluation_dataset"]["filename"]
    dataset_path = (
        PROJECT_ROOT
        / "data"
        / "evaluation"
        / "eval_dataset"
        / f"{dataset_name}.json"
    )
    if not dataset_path.exists():
        raise FileNotFoundError(
            f"Evaluation dataset not found: {dataset_path}. "
            "Generate the evaluation dataset first."
        )

    dataset = EvaluationDataset()
    dataset.add_test_cases_from_json_file(
        file_path=dataset_path,
        input_key_name="input",
        actual_output_key_name="actual_output",
        expected_output_key_name="expected_output",
        retrieval_context_key_name="retrieval_context",
    )

    print(f"Scoring {len(dataset.test_cases)} cases with {metric_name}.")
    scores = []
    for index, test_case in enumerate(dataset.test_cases, start=1):
        metric.measure(test_case)
        score = float(metric.score)
        scores.append(score)
        print(f"Case {index}/{len(dataset.test_cases)}: score={score:.3f}")

    average = sum(scores) / len(scores) if scores else 0.0
    print(f"{metric_name} average score: {average:.3f}")
