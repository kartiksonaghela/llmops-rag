"""Check whether a challenger can replace the champion."""

import json
from pathlib import Path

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
MIN_METRICS_TO_PASS = 5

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


def test_promotion_majority_vote():
    verdicts = []
    better_or_equal_count = 0
    tolerance_breaches = []

    for metric in challenger_metric_names:
        champion_value = champion_metrics[metric]
        challenger_value = challenger_metrics[metric]
        tolerance = NOISE_MULTIPLIER * noise_thresholds[metric]
        delta = challenger_value - champion_value
        is_better_or_equal = delta >= 0
        is_within_tolerance = delta >= -tolerance

        if is_better_or_equal:
            better_or_equal_count += 1
        if not is_within_tolerance:
            tolerance_breaches.append(metric)

        status = "BETTER" if is_better_or_equal else "NOISE" if is_within_tolerance else "FAIL"
        verdicts.append(
            f"  [{status}] {metric!r}: challenger={challenger_value:.4f} "
            f"champion={champion_value:.4f} delta={delta:+.4f} tolerance=+/-{tolerance:.4f}"
        )

    total = len(challenger_metric_names)
    detail = "\n".join(verdicts)
    assert not tolerance_breaches, (
        f"Promotion gate failed: metric(s) {tolerance_breaches} regressed beyond their noise "
        f"tolerance.\nPer-metric detail:\n{detail}"
    )
    assert better_or_equal_count >= MIN_METRICS_TO_PASS, (
        f"Promotion gate failed: {better_or_equal_count}/{total} metrics were better than or "
        f"equal to champion (need at least {MIN_METRICS_TO_PASS}/{total}).\nPer-metric "
        f"detail:\n{detail}"
    )
