"""Calculate metric noise from repeated runs tagged noise_threshold."""

import json
from pathlib import Path

import numpy as np

from src.config.parameter_config import params_config
from utils.mlflow_utils import configure_tracking, get_experiment_id, get_metrics_from_runs


PROJECT_ROOT = Path(__file__).resolve().parents[1]
THRESHOLDS_PATH = PROJECT_ROOT / "thresholds.json"


def calculate_noise_threshold(metrics: list[dict[str, float]]) -> dict[str, float]:
    """Return sample standard deviation for each metric across calibration runs."""
    if len(metrics) < 2:
        raise ValueError("At least two noise_threshold runs are required to calculate std.")

    metric_names = list(metrics[0])
    if any(set(run_metrics) != set(metric_names) for run_metrics in metrics[1:]):
        raise ValueError("Noise-threshold runs do not contain the same metric names.")

    matrix = np.array([[run_metrics[name] for name in metric_names] for run_metrics in metrics])
    standard_deviations = np.std(matrix, axis=0, ddof=1).tolist()
    return dict(zip(metric_names, standard_deviations, strict=True))


def save_thresholds(path: Path, noise_values: dict[str, float]) -> None:
    existing = {}
    if path.exists() and path.stat().st_size > 0:
        with path.open(encoding="utf-8") as file:
            existing = json.load(file)
        if not isinstance(existing, dict):
            raise ValueError(f"Threshold file must contain a JSON object: {path}")
    with path.open("w", encoding="utf-8") as file:
        json.dump(
            {
                "noise_thresholds": noise_values,
                "historical_thresholds": existing.get("historical_thresholds"),
            },
            file,
            indent=4,
        )


def main() -> None:
    configure_tracking()
    experiment_id = get_experiment_id(params_config["experiment"]["name"])
    metrics = get_metrics_from_runs("noise_threshold", experiment_id)
    print(f"Retrieved {len(metrics)} noise-threshold run(s) from MLflow.")
    values = calculate_noise_threshold(metrics)
    print(values)
    save_thresholds(THRESHOLDS_PATH, values)


if __name__ == "__main__":
    main()
