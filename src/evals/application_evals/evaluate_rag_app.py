"""Score the saved RAG answers with DeepEval."""

from pathlib import Path

from deepeval.dataset.dataset import EvaluationDataset
from deepeval.evaluate import evaluate
from deepeval.evaluate.configs import AsyncConfig, DisplayConfig
from deepeval.metrics import (
    AnswerRelevancyMetric,
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    ContextualRelevancyMetric,
    FaithfulnessMetric,
    GEval,
)
from deepeval.metrics.g_eval import Rubric
from deepeval.test_case.llm_test_case import SingleTurnParams
from dotenv import load_dotenv

from src.aicredits_config import configure_aicredits
from src.config.parameter_config import params_config


ROOT_DIR = Path(__file__).resolve().parents[3]
load_dotenv(ROOT_DIR / ".env")
configure_aicredits()

evaluation_params = params_config["evaluation"]
evaluation_dataset_params = params_config["evaluation_dataset"]
DATASET_PATH = (
    ROOT_DIR
    / "data"
    / "evaluation"
    / "eval_dataset"
    / f"{evaluation_dataset_params['filename']}.json"
)


def evaluate_app() -> None:
    """Evaluate the saved dataset and write DeepEval reports."""
    if not DATASET_PATH.exists():
        raise FileNotFoundError(
            f"Evaluation dataset not found: {DATASET_PATH}. "
            "Generate it before running evaluation."
        )

    model = evaluation_params["judge_model"]
    metrics = [
        ContextualRecallMetric(model=model),
        ContextualPrecisionMetric(model=model),
        AnswerRelevancyMetric(model=model),
        FaithfulnessMetric(model=model),
        ContextualRelevancyMetric(model=model),
        GEval(
            name="answer correctness",
            evaluation_params=[
                SingleTurnParams.EXPECTED_OUTPUT,
                SingleTurnParams.ACTUAL_OUTPUT,
            ],
            criteria="""Evaluate the LLM response based on correctness of answer. Compare
            the 'expected_output' with the 'actual_output'. Penalize wrong facts strictly""",
            rubric=[
                Rubric(score_range=(0, 5), expected_outcome="Answer has incorrect facts"),
                Rubric(
                    score_range=(6, 9),
                    expected_outcome="Answer is mostly correct but has minor differences",
                ),
                Rubric(score_range=(10, 10), expected_outcome=r"100% correct"),
            ],
            model=model,
        ),
        GEval(
            name="simple explanation",
            evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT],
            evaluation_steps=[
                "Read the 'actual output' first and then the 'input'",
                "Check whether the response is simple and easy to understand or not",
                "Make sure the response has least number of technical jargons and is student friendly",
            ],
            rubric=[
                Rubric(score_range=(0, 3), expected_outcome="Too Difficult"),
                Rubric(score_range=(4, 7), expected_outcome="Slightly difficult"),
                Rubric(score_range=(8, 9), expected_outcome="moderately simple"),
                Rubric(score_range=(10, 10), expected_outcome="very simple"),
            ],
            model=model,
        ),
    ]

    dataset = EvaluationDataset()
    dataset.add_test_cases_from_json_file(
        file_path=DATASET_PATH,
        input_key_name="input",
        actual_output_key_name="actual_output",
        expected_output_key_name="expected_output",
        retrieval_context_key_name="retrieval_context",
    )
    print(f"Evaluating {len(dataset.test_cases)} RAG answers with {len(metrics)} metrics.")

    evaluate(
        test_cases=dataset.test_cases,
        metrics=metrics,
        async_config=AsyncConfig(
            throttle_value=evaluation_params["throttle_value"],
            max_concurrent=evaluation_params["max_concurrent"],
        ),
        display_config=DisplayConfig(
            results_folder=(
                ROOT_DIR / "reports" / evaluation_params["results_dir"]
            ).as_posix(),
            file_type="md",
            file_output_dir=(
                ROOT_DIR / "reports" / evaluation_params["report_dir"]
            ).as_posix(),
        ),
    )


if __name__ == "__main__":
    evaluate_app()
