"""Evaluation metrics for PEMS and grid traffic datasets."""

from __future__ import annotations

from typing import Dict

import numpy as np


def _validate_pair(prediction: np.ndarray, target: np.ndarray):
    prediction = np.asarray(prediction, dtype=np.float64)
    target = np.asarray(target, dtype=np.float64)
    if prediction.shape != target.shape:
        raise ValueError(
            f"Prediction/target shape mismatch: "
            f"{prediction.shape} vs {target.shape}."
        )
    if prediction.size == 0:
        raise ValueError("Cannot compute metrics on empty arrays.")
    return prediction, target


def _metrics_on_mask(
    prediction: np.ndarray,
    target: np.ndarray,
    mask: np.ndarray,
    mape_eps: float,
    empty_value: float = float("nan"),
) -> Dict[str, float]:
    prediction, target = _validate_pair(prediction, target)
    mask = np.asarray(mask, dtype=bool)
    if mask.shape != target.shape:
        raise ValueError("Metric mask must have the same shape as target.")
    if not mask.any():
        return {
            "mae": float(empty_value),
            "rmse": float(empty_value),
            "mape": float(empty_value),
        }

    prediction = prediction[mask]
    target = target[mask]
    error = prediction - target
    return {
        "mae": float(np.mean(np.abs(error))),
        "rmse": float(np.sqrt(np.mean(np.square(error)))),
        "mape": float(
            np.mean(np.abs(error) / np.maximum(np.abs(target), mape_eps)) * 100.0
        ),
    }


def pems_metrics(
    prediction: np.ndarray,
    target: np.ndarray,
    zero_eps: float = 1e-6,
) -> Dict[str, float]:
    """PEMS MAE/RMSE/MAPE over all 12 prediction steps.

    Zero-valued targets are excluded from all three metrics.
    """
    prediction, target = _validate_pair(prediction, target)
    if prediction.shape[-1] != 1:
        raise ValueError(
            f"PEMS expects one output channel, got {prediction.shape[-1]}."
        )
    valid = np.abs(target) > float(zero_eps)
    return _metrics_on_mask(
        prediction,
        target,
        valid,
        mape_eps=zero_eps,
        empty_value=0.0,
    )


def grid_metrics(
    prediction: np.ndarray,
    target: np.ndarray,
    mask_threshold: float = 10.0,
    mape_eps: float = 1e-5,
) -> Dict[str, float]:
    """Masked grid metrics with separate, equally weighted flow channels.

    Inflow and outflow are evaluated independently using ``target >= 10``.
    Their MAE, RMSE, and MAPE values are then averaged with equal weight.
    """
    prediction, target = _validate_pair(prediction, target)
    if prediction.shape[-1] != 2:
        raise ValueError(
            f"Grid datasets expect two output channels, got {prediction.shape[-1]}."
        )

    names = ("inflow", "outflow")
    channel_results: Dict[str, Dict[str, float]] = {}
    output: Dict[str, float] = {}
    for channel, name in enumerate(names):
        channel_prediction = prediction[..., channel]
        channel_target = target[..., channel]
        valid = channel_target >= float(mask_threshold)
        metrics = _metrics_on_mask(
            channel_prediction,
            channel_target,
            valid,
            mape_eps=mape_eps,
        )
        channel_results[name] = metrics
        for metric_name, value in metrics.items():
            output[f"{name}_{metric_name}"] = value

    for metric_name in ("mae", "rmse", "mape"):
        values = np.asarray(
            [
                channel_results["inflow"][metric_name],
                channel_results["outflow"][metric_name],
            ],
            dtype=np.float64,
        )
        output[metric_name] = (
            float(np.nanmean(values))
            if np.isfinite(values).any()
            else float("nan")
        )
    return output
