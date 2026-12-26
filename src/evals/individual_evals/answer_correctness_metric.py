"""Run only the answer correctness metric on the saved evaluation set."""

from deepeval.metrics import GEval
from deepeval.metrics.g_eval import Rubric
from deepeval.test_case.llm_test_case import SingleTurnParams

from src.config.parameter_config import params_config
from src.evals.individual_evals._runner import run_metric


def main() -> None:
    model = params_config["evaluation"]["judge_model"]
    metric = GEval(
        name="answer correctness",
        evaluation_params=[SingleTurnParams.EXPECTED_OUTPUT, SingleTurnParams.ACTUAL_OUTPUT],
        criteria="""Compare the expected and actual answers. Penalize wrong facts strictly.""",
        rubric=[
            Rubric(score_range=(0, 5), expected_outcome="Answer has incorrect facts"),
            Rubric(
                score_range=(6, 9),
                expected_outcome="Answer is mostly correct but has minor differences",
            ),
            Rubric(score_range=(10, 10), expected_outcome="100% correct"),
        ],
        model=model,
    )
    run_metric(metric, "Answer correctness")


if __name__ == "__main__":
    main()
