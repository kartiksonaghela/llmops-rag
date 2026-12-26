"""Run only the contextual precision metric on the saved evaluation set."""

from deepeval.metrics import ContextualPrecisionMetric

from src.config.parameter_config import params_config
from src.evals.individual_evals._runner import run_metric


def main() -> None:
    metric = ContextualPrecisionMetric(model=params_config["evaluation"]["judge_model"])
    run_metric(metric, "Contextual precision")


if __name__ == "__main__":
    main()
