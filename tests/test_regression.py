"""Check challenger metrics against the champion with a noise allowance."""

import json
from pathlib import Path

import pytest

from src.config.parameter_config import params_config
from utils.mlflow_utils import (
    configure_tracking,
    get_experiment_id,
    get_metrics_from_stage,
    get_run_by_stage,
)


PROJECT_ROOT = Path(__file__).resolve().parents[1]
THRESHOLD_VALUES_PATH = PROJECT_ROOT / "thresholds.json"
NOISE_MULTIPLIER = 2

configure_tracking()
experiment_id = get_experiment_id(params_config["experiment"]["name"])
champion_metrics = get_metrics_from_stage("champion", experiment_id)
challenger_metrics = get_run_by_stage("challenger", experiment_id).data.metrics
with THRESHOLD_VALUES_PATH.open(encoding="utf-8") as file:
    noise_thresholds = json.load(file)["noise_thresholds"]

champion_metric_names = list(champion_metrics)
challenger_metric_names = list(challenger_metrics)


def test_similar_metric_names():
    assert champion_metric_names == challenger_metric_names, (
        "Comparison metrics differ; use the same metrics for comparison."
    )


@pytest.mark.parametrize("metric", challenger_metric_names)
def test_regression_on_metrics(metric: str):
    if metric not in noise_thresholds:
        pytest.fail(
            f"No noise threshold for metric {metric!r}; thresholds.json and the eval metrics "
            "are out of sync"
        )
    allowed_drop = NOISE_MULTIPLIER * noise_thresholds[metric]
    lower_bound = champion_metrics[metric] - allowed_drop
    assert challenger_metrics[metric] >= lower_bound, (
        f"Metric {metric!r} regressed: challenger={challenger_metrics[metric]:.4f} < "
        f"champion={champion_metrics[metric]:.4f} - {NOISE_MULTIPLIER} * "
        f"noise({allowed_drop:.4f}) = {lower_bound:.4f}"
    )
