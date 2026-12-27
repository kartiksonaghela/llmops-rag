"""Small example showing how this project writes a run to MLflow."""

import mlflow

from src.config.parameter_config import params_config
from utils.mlflow_utils import configure_tracking


def main() -> None:
    tracking_uri = configure_tracking()
    mlflow.set_experiment(params_config["experiment"]["name"])
    with mlflow.start_run(run_name="tracking_basics_example"):
        mlflow.log_param("example", "tracking basics")
        mlflow.log_metric("example_metric", 1.0)
    print(f"Saved a sample run to {tracking_uri}")


if __name__ == "__main__":
    main()
