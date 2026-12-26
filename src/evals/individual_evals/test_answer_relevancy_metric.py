"""Run only the answer relevancy metric on the saved evaluation set."""

from deepeval.metrics import AnswerRelevancyMetric

from src.config.parameter_config import params_config
from src.evals.individual_evals._runner import run_metric


def main() -> None:
    metric = AnswerRelevancyMetric(model=params_config["evaluation"]["judge_model"])
    run_metric(metric, "Answer relevancy")


if __name__ == "__main__":
    main()
