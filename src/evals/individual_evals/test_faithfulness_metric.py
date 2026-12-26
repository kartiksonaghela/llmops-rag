"""Run only the faithfulness metric on the saved evaluation set."""

from deepeval.metrics import FaithfulnessMetric

from src.config.parameter_config import params_config
from src.evals.individual_evals._runner import run_metric


def main() -> None:
    metric = FaithfulnessMetric(model=params_config["evaluation"]["judge_model"])
    run_metric(metric, "Faithfulness")


if __name__ == "__main__":
    main()
