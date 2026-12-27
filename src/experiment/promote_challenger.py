"""Promote the challenger after both quality gates pass.

Run this after the regression and promotion tests pass. The current champion
becomes archived and the challenger becomes the new champion. The first
champion must be tagged manually in MLflow before this script can run.
"""

from src.config.parameter_config import params_config
from utils.mlflow_utils import (
    CHAMPION,
    CHALLENGER,
    configure_tracking,
    get_experiment_id,
    get_run_by_stage,
    promote_challenger,
)


def main() -> None:
    configure_tracking()
    experiment_id = get_experiment_id(params_config["experiment"]["name"])
    champion = get_run_by_stage(CHAMPION, experiment_id)
    challenger = get_run_by_stage(CHALLENGER, experiment_id)

    print(f"current champion : {champion.info.run_id}  ({champion.info.run_name})")
    print(f"challenger       : {challenger.info.run_id}  ({challenger.info.run_name})")

    old_champion_id, new_champion_id = promote_challenger(experiment_id)
    print(f"archived  {old_champion_id}")
    print(f"promoted  {new_champion_id} -> {CHAMPION}")


if __name__ == "__main__":
    main()
