"""Run only the simple explanation metric on the saved evaluation set."""

from deepeval.metrics import GEval
from deepeval.metrics.g_eval import Rubric
from deepeval.test_case.llm_test_case import SingleTurnParams

from src.config.parameter_config import params_config
from src.evals.individual_evals._runner import run_metric


def main() -> None:
    model = params_config["evaluation"]["judge_model"]
    metric = GEval(
        name="simple explanation",
        evaluation_params=[SingleTurnParams.INPUT, SingleTurnParams.ACTUAL_OUTPUT],
        evaluation_steps=[
            "Read the actual output first, then the input.",
            "Check whether the response is simple and easy to understand.",
            "Check that it uses little technical language and is student friendly.",
        ],
        rubric=[
            Rubric(score_range=(0, 3), expected_outcome="Too Difficult"),
            Rubric(score_range=(4, 7), expected_outcome="Slightly difficult"),
            Rubric(score_range=(8, 9), expected_outcome="moderately simple"),
            Rubric(score_range=(10, 10), expected_outcome="very simple"),
        ],
        model=model,
    )
    run_metric(metric, "Simple explanation")


if __name__ == "__main__":
    main()
