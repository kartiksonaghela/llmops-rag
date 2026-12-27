"""Reject the current challenger after a gate test fails.

The challenger's ``stage`` tag is cleared. Its MLflow run and metrics remain,
and the champion is left unchanged.
"""

from src.config.parameter_config import params_config
from utils.mlflow_utils import (
    CHALLENGER,
    configure_tracking,
    get_experiment_id,
    get_run_by_stage,
    reject_challenger,
)


def main() -> None:
    configure_tracking()
    experiment_id = get_experiment_id(params_config["experiment"]["name"])
    challenger = get_run_by_stage(CHALLENGER, experiment_id)
    print(f"challenger : {challenger.info.run_id}  ({challenger.info.run_name})")

    reject_challenger(experiment_id)
    print(f"cleared stage tag from {challenger.info.run_id}")


if __name__ == "__main__":
    main()
