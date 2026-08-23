"""Training and evaluation entry point for the traffic forecasting model."""

from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import math
import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import torch
import torch.nn.functional as F
from torch import Tensor, nn
from torch.optim import Optimizer
from torch.utils.data import DataLoader

from config_loader import ConfigError, load_dataset_defaults
from dataloader import (
    DEFAULT_DATASET_DIR,
    PROJECT_ROOT,
    DataBundle,
    StandardScaler,
    build_data_bundle,
    load_ud_matrix,
    normalize_dataset_name,
)
from metrics import grid_metrics, pems_metrics
from model import SPATIAL_MODES, UnifiedTrafficForecaster


DEFAULT_LOG_DIR = PROJECT_ROOT / "logs"
DEFAULT_MODEL_DIR = PROJECT_ROOT / "bestmodels"
DEFAULT_SEED_COUNT = 5


TRAINING_SPECS: Dict[str, Dict[str, Any]] = {
    # PEMS training settings.
    "PEMS03": {
        "max_epochs": 300,
        "patience": 10,
        "weight_decay": 0.0005,
        "milestones": [15, 30, 40],
        "scheduler": "multistep",
        "loss": "masked_huber",
        "huber_delta": 1.0,
        "clip_grad": 0.0,
    },
    "PEMS04": {
        "max_epochs": 300,
        "patience": 10,
        "weight_decay": 0.0005,
        "milestones": [25, 40, 60],
        "scheduler": "multistep",
        "loss": "huber",
        "huber_delta": 1.0,
        "clip_grad": 0.0,
    },
    "PEMS07": {
        "max_epochs": 300,
        "patience": 10,
        "weight_decay": 0.001,
        "milestones": [25, 40, 60],
        "scheduler": "multistep",
        "loss": "huber",
        "huber_delta": 1.0,
        "clip_grad": 0.0,
    },
    "PEMS08": {
        "max_epochs": 200,
        "patience": 10,
        "weight_decay": 0.0015,
        "milestones": [30, 45, 65],
        "scheduler": "multistep",
        "loss": "huber",
        "huber_delta": 1.0,
        "clip_grad": 0.0,
    },
    # Grid training settings.
    "T-DRIVE": {
        "max_epochs": 200,
        "patience": 50,
        "weight_decay": 0.05,
        "scheduler": "warmup_cosine",
        "loss": "huber",
        "huber_delta": 2.0,
        "clip_grad": 5.0,
        "warmup_epochs": 5,
    },
    "NYCTAXI": {
        "max_epochs": 200,
        "patience": 50,
        "weight_decay": 0.05,
        "scheduler": "warmup_cosine",
        "loss": "huber",
        "huber_delta": 2.0,
        "clip_grad": 5.0,
        "warmup_epochs": 5,
    },
}


@dataclass
class TrainingResult:
    seed: int
    best_epoch: int
    trained_epochs: int
    best_train_loss: float
    best_val_loss: float
    checkpoint: str


def _jsonable(value: Any) -> Any:
    if isinstance(value, Path):
        return str(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Tensor):
        return value.detach().cpu().tolist()
    if isinstance(value, dict):
        return {str(key): _jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(item) for item in value]
    return value


def _public_training_args(args) -> Dict[str, Any]:
    """Remove machine-specific paths before logging a run configuration."""
    values = dict(vars(args))
    for key in ("data_dir", "log_dir", "model_dir"):
        values.pop(key, None)
    for key in ("config", "data_file", "ud_path"):
        value = values.get(key)
        if value:
            values[key] = Path(value).name
    return _jsonable(values)


def create_logger(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger(f"traffic_forecasting.{log_path.stem}")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    logger.handlers.clear()

    formatter = logging.Formatter(
        fmt="%(asctime)s | %(levelname)s | %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    file_handler = logging.FileHandler(log_path, encoding="utf-8")
    file_handler.setFormatter(formatter)
    stream_handler = logging.StreamHandler()
    stream_handler.setFormatter(formatter)
    logger.addHandler(file_handler)
    logger.addHandler(stream_handler)
    return logger


def default_seeds() -> List[int]:
    return [11 * index for index in range(1, DEFAULT_SEED_COUNT + 1)]


def resolve_seeds(
    seed: Optional[int],
    seeds: Optional[Sequence[int]],
) -> List[int]:
    if seeds:
        return [int(value) for value in seeds]
    if seed is not None:
        return [int(seed)]
    return default_seeds()


def set_seed(seed: int, deterministic: bool) -> None:
    seed = int(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    if deterministic:
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
        torch.backends.cudnn.allow_tf32 = False
        if torch.cuda.is_available():
            torch.backends.cuda.matmul.allow_tf32 = False
        try:
            torch.use_deterministic_algorithms(True, warn_only=True)
        except TypeError:
            torch.use_deterministic_algorithms(True)
    else:
        torch.backends.cudnn.deterministic = False
        torch.backends.cudnn.benchmark = True


def _seed_worker(_: int) -> None:
    worker_seed = torch.initial_seed() % (2**32)
    random.seed(worker_seed)
    np.random.seed(worker_seed)


class WarmupCosineLRScheduler:
    """Epoch-aware cosine scheduler with linear warmup."""

    def __init__(
        self,
        optimizer: Optimizer,
        t_initial: int,
        t_mul: float = 1.0,
        lr_min: float = 0.0,
        decay_rate: float = 1.0,
        warmup_t: int = 0,
        warmup_lr_init: float = 0.0,
        warmup_prefix: bool = False,
        cycle_limit: int = 0,
        t_in_epochs: bool = True,
    ) -> None:
        if int(t_initial) <= 0:
            raise ValueError("t_initial must be > 0.")
        if float(lr_min) < 0:
            raise ValueError("lr_min must be nonnegative.")
        self.optimizer = optimizer
        self.t_initial = int(t_initial)
        self.t_mul = float(t_mul)
        self.lr_min = float(lr_min)
        self.decay_rate = float(decay_rate)
        self.warmup_t = int(warmup_t)
        self.warmup_lr_init = float(warmup_lr_init)
        self.warmup_prefix = bool(warmup_prefix)
        self.cycle_limit = int(cycle_limit)
        self.t_in_epochs = bool(t_in_epochs)

        for group in self.optimizer.param_groups:
            group.setdefault("initial_lr", group["lr"])
        self.base_values = [
            float(group["initial_lr"]) for group in self.optimizer.param_groups
        ]
        if self.warmup_t:
            self.warmup_steps = [
                (value - self.warmup_lr_init) / self.warmup_t
                for value in self.base_values
            ]
            self.update_groups(self.warmup_lr_init)
        else:
            self.warmup_steps = [1.0 for _ in self.base_values]

    def state_dict(self) -> Dict[str, Any]:
        return {
            key: value
            for key, value in self.__dict__.items()
            if key != "optimizer"
        }

    def load_state_dict(self, state_dict: Dict[str, Any]) -> None:
        self.__dict__.update(state_dict)

    def update_groups(self, values) -> None:
        if not isinstance(values, (list, tuple)):
            values = [values] * len(self.optimizer.param_groups)
        for group, value in zip(self.optimizer.param_groups, values):
            group["lr"] = float(value)

    def _get_lr(self, t: int):
        t = int(t)
        if t < self.warmup_t:
            return [
                self.warmup_lr_init + t * step
                for step in self.warmup_steps
            ]
        if self.warmup_prefix:
            t -= self.warmup_t

        if self.t_mul != 1:
            cycle = math.floor(
                math.log(
                    1 - t / self.t_initial * (1 - self.t_mul),
                    self.t_mul,
                )
            )
            cycle_steps = self.t_mul**cycle * self.t_initial
            current = (
                t
                - (1 - self.t_mul**cycle)
                / (1 - self.t_mul)
                * self.t_initial
            )
        else:
            cycle = t // self.t_initial
            cycle_steps = self.t_initial
            current = t - self.t_initial * cycle

        gamma = self.decay_rate**cycle
        lr_min = self.lr_min * gamma
        lr_max_values = [value * gamma for value in self.base_values]
        if self.cycle_limit == 0 or cycle < self.cycle_limit:
            return [
                lr_min
                + 0.5
                * (lr_max - lr_min)
                * (1 + math.cos(math.pi * current / cycle_steps))
                for lr_max in lr_max_values
            ]
        return [self.lr_min for _ in self.base_values]

    def step(self, epoch: int, metric: Optional[float] = None) -> None:
        if self.t_in_epochs:
            self.update_groups(self._get_lr(int(epoch)))

    def step_update(
        self,
        num_updates: int,
        metric: Optional[float] = None,
    ) -> None:
        if not self.t_in_epochs:
            self.update_groups(self._get_lr(int(num_updates)))


def build_loaders(
    bundle: DataBundle,
    batch_size: int,
    num_workers: int,
    seed: int,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    generator = torch.Generator()
    generator.manual_seed(int(seed))
    common = {
        "batch_size": int(batch_size),
        "num_workers": int(num_workers),
        "pin_memory": True,
        "drop_last": False,
        "worker_init_fn": _seed_worker,
    }
    train_loader = DataLoader(
        bundle.train_dataset,
        shuffle=True,
        generator=generator,
        **common,
    )
    val_loader = DataLoader(bundle.val_dataset, shuffle=False, **common)
    test_loader = DataLoader(bundle.test_dataset, shuffle=False, **common)
    return train_loader, val_loader, test_loader


def _masked_values(
    prediction: Tensor,
    target: Tensor,
    mask_threshold: Optional[float],
    mask_zero: bool,
) -> Tuple[Tensor, Tensor]:
    if mask_threshold is not None:
        valid = target >= float(mask_threshold)
    elif mask_zero:
        valid = target.abs() > 1e-6
    else:
        return prediction, target
    if not valid.any():
        return prediction.reshape(-1)[:0], target.reshape(-1)[:0]
    return prediction[valid], target[valid]


def build_loss(
    name: str,
    huber_delta: float,
    mask_threshold: Optional[float],
    mask_zero: bool,
) -> Callable[[Tensor, Tensor], Tensor]:
    """Return an experiment-replaceable loss callable."""
    name = str(name).lower().strip()
    valid_names = {"huber", "mae", "masked_huber", "masked_mae"}
    if name not in valid_names:
        raise ValueError(f"loss must be one of {sorted(valid_names)}.")

    def loss_fn(prediction: Tensor, target: Tensor) -> Tensor:
        pred = prediction
        truth = target
        if name.startswith("masked_"):
            pred, truth = _masked_values(
                prediction=prediction,
                target=target,
                mask_threshold=mask_threshold,
                mask_zero=mask_zero,
            )
            if pred.numel() == 0:
                return prediction.sum() * 0.0
        if name.endswith("huber"):
            return F.huber_loss(
                pred,
                truth,
                reduction="mean",
                delta=float(huber_delta),
            )
        return torch.mean(torch.abs(pred - truth))

    return loss_fn


def raw_scale_loss(
    prediction: Tensor,
    target: Tensor,
    scaler: StandardScaler,
    loss_fn: Callable[[Tensor, Tensor], Tensor],
    target_is_scaled: bool,
) -> Tensor:
    prediction_raw = scaler.inverse_transform(prediction)
    target_raw = scaler.inverse_transform(target) if target_is_scaled else target
    return loss_fn(prediction_raw, target_raw)


def prepare_inputs(
    inputs: Tensor,
    scaler: StandardScaler,
    input_is_scaled: bool,
) -> Tensor:
    if input_is_scaled:
        return inputs
    inputs = inputs.clone()
    inputs[..., 0] = scaler.transform(inputs[..., 0])
    return inputs


@torch.no_grad()
def evaluate_loss(
    model: nn.Module,
    loader: DataLoader,
    scaler: StandardScaler,
    loss_fn: Callable[[Tensor, Tensor], Tensor],
    device: torch.device,
    input_is_scaled: bool,
    target_is_scaled: bool,
) -> float:
    """Evaluate mean loss over a data loader."""
    model.eval()
    losses: List[float] = []
    for inputs, targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)
        inputs = prepare_inputs(inputs, scaler, input_is_scaled)
        predictions = model(inputs)
        loss = raw_scale_loss(
            predictions,
            targets,
            scaler,
            loss_fn,
            target_is_scaled=target_is_scaled,
        )
        if torch.isfinite(loss):
            losses.append(float(loss.detach().cpu().item()))
    if not losses:
        return float("nan") if target_is_scaled else 0.0
    return float(np.mean(losses))


def _cpu_state_dict(model: nn.Module) -> Dict[str, Tensor]:
    return {
        key: value.detach().cpu().clone()
        for key, value in model.state_dict().items()
    }


def train_model(
    model: UnifiedTrafficForecaster,
    train_loader: DataLoader,
    val_loader: DataLoader,
    scaler: StandardScaler,
    optimizer: Optimizer,
    scheduler,
    loss_fn: Callable[[Tensor, Tensor], Tensor],
    device: torch.device,
    max_epochs: int,
    patience: int,
    clip_grad: float,
    grad_accum_steps: int,
    scheduler_name: str,
    input_is_scaled: bool,
    target_is_scaled: bool,
    seed: int,
    checkpoint_path: Path,
    checkpoint_metadata: Dict[str, Any],
    logger: logging.Logger,
) -> TrainingResult:
    """Train a model and restore the checkpoint with the lowest validation loss."""
    model.to(device)
    best_state = _cpu_state_dict(model)
    best_epoch = 0
    best_train_loss = float("inf")
    best_val_loss = float("inf")
    wait = 0
    trained_epochs = 0
    batches_seen = 0
    grad_accum_steps = max(1, int(grad_accum_steps))

    for epoch in range(1, int(max_epochs) + 1):
        model.train()
        train_losses: List[float] = []
        accumulation_count = 0
        optimizer.zero_grad(set_to_none=True)
        lr_before = float(optimizer.param_groups[0]["lr"])

        for inputs, targets in train_loader:
            inputs = inputs.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)
            inputs = prepare_inputs(inputs, scaler, input_is_scaled)

            predictions = model(inputs)
            loss = raw_scale_loss(
                predictions,
                targets,
                scaler,
                loss_fn,
                target_is_scaled=target_is_scaled,
            )
            if not torch.isfinite(loss):
                optimizer.zero_grad(set_to_none=True)
                accumulation_count = 0
                continue

            train_losses.append(float(loss.detach().cpu().item()))
            batches_seen += 1
            accumulation_count += 1
            (loss / grad_accum_steps).backward()

            if accumulation_count % grad_accum_steps == 0:
                if float(clip_grad) > 0:
                    torch.nn.utils.clip_grad_norm_(
                        model.parameters(), float(clip_grad)
                    )
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)
                if (
                    scheduler is not None
                    and scheduler_name == "warmup_cosine"
                ):
                    scheduler.step_update(batches_seen)

        if (
            accumulation_count > 0
            and accumulation_count % grad_accum_steps != 0
        ):
            if float(clip_grad) > 0:
                torch.nn.utils.clip_grad_norm_(
                    model.parameters(), float(clip_grad)
                )
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            if scheduler is not None and scheduler_name == "warmup_cosine":
                scheduler.step_update(batches_seen)

        train_loss = (
            float(np.mean(train_losses))
            if train_losses
            else (float("nan") if target_is_scaled else 0.0)
        )
        val_loss = evaluate_loss(
            model=model,
            loader=val_loader,
            scaler=scaler,
            loss_fn=loss_fn,
            device=device,
            input_is_scaled=input_is_scaled,
            target_is_scaled=target_is_scaled,
        )
        trained_epochs = epoch

        if scheduler is not None:
            if scheduler_name == "warmup_cosine":
                scheduler.step(epoch)
            else:
                scheduler.step()

        logger.info(
            "seed=%d | epoch=%d/%d | train_loss=%.8f | "
            "val_loss=%.8f | lr=%.8g",
            seed,
            epoch,
            max_epochs,
            train_loss,
            val_loss,
            lr_before,
        )

        if math.isfinite(val_loss) and val_loss < best_val_loss:
            best_state = _cpu_state_dict(model)
            best_epoch = epoch
            best_train_loss = train_loss
            best_val_loss = val_loss
            wait = 0
        else:
            wait += 1

        if wait >= int(patience):
            logger.info(
                "seed=%d | early_stop_epoch=%d | best_epoch=%d | "
                "best_val_loss=%.8f",
                seed,
                epoch,
                best_epoch,
                best_val_loss,
            )
            break

    model.load_state_dict(best_state)
    model.to(device)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state_dict": best_state,
            "seed": int(seed),
            "best_epoch": int(best_epoch),
            "trained_epochs": int(trained_epochs),
            "best_train_loss": float(best_train_loss),
            "best_val_loss": float(best_val_loss),
            **_jsonable(checkpoint_metadata),
        },
        checkpoint_path,
    )
    logger.info(
        "seed=%d | best_model_saved=%s | best_epoch=%d | "
        "best_train_loss=%.8f | best_val_loss=%.8f",
        seed,
        checkpoint_path.name,
        best_epoch,
        best_train_loss,
        best_val_loss,
    )
    return TrainingResult(
        seed=int(seed),
        best_epoch=int(best_epoch),
        trained_epochs=int(trained_epochs),
        best_train_loss=float(best_train_loss),
        best_val_loss=float(best_val_loss),
        checkpoint=str(checkpoint_path.name),
    )


@torch.no_grad()
def evaluate_predictions(
    model: UnifiedTrafficForecaster,
    loader: DataLoader,
    scaler: StandardScaler,
    data_type: str,
    device: torch.device,
    grid_mask_threshold: float,
    input_is_scaled: bool,
    target_is_scaled: bool,
) -> Dict[str, float]:
    """Compute dataset-specific metrics over a data loader."""
    model.eval()
    predictions: List[np.ndarray] = []
    targets: List[np.ndarray] = []
    for inputs, batch_targets in loader:
        inputs = inputs.to(device, non_blocking=True)
        batch_targets = batch_targets.to(device, non_blocking=True)
        inputs = prepare_inputs(inputs, scaler, input_is_scaled)
        batch_predictions = model(inputs)
        predictions.append(
            scaler.inverse_transform(batch_predictions).detach().cpu().numpy()
        )
        target_raw = (
            scaler.inverse_transform(batch_targets)
            if target_is_scaled
            else batch_targets
        )
        targets.append(target_raw.detach().cpu().numpy())
    if not predictions:
        raise RuntimeError("Test loader is empty.")

    prediction_array = np.concatenate(predictions, axis=0)
    target_array = np.concatenate(targets, axis=0)
    if data_type == "pems":
        return pems_metrics(prediction_array, target_array)
    return grid_metrics(
        prediction_array,
        target_array,
        mask_threshold=float(grid_mask_threshold),
    )


def build_optimizer(
    model: nn.Module,
    optimizer_name: str,
    data_type: str,
    learning_rate: float,
    weight_decay: float,
    adam_beta1: float,
    adam_beta2: float,
    adam_eps: float,
) -> Optimizer:
    optimizer_name = str(optimizer_name).lower().strip()
    if optimizer_name == "auto":
        optimizer_name = "adam" if data_type == "pems" else "adamw"
    if optimizer_name == "adam":
        return torch.optim.Adam(
            model.parameters(),
            lr=float(learning_rate),
            weight_decay=float(weight_decay),
            betas=(float(adam_beta1), float(adam_beta2)),
            eps=float(adam_eps),
        )
    if optimizer_name == "adamw":
        return torch.optim.AdamW(
            model.parameters(),
            lr=float(learning_rate),
            weight_decay=float(weight_decay),
            betas=(float(adam_beta1), float(adam_beta2)),
            eps=float(adam_eps),
        )
    raise ValueError("optimizer must be auto, adam, or adamw.")


def build_scheduler(args, optimizer: Optimizer):
    if args.scheduler == "none":
        return None, "none"
    if args.scheduler == "multistep":
        return (
            torch.optim.lr_scheduler.MultiStepLR(
                optimizer,
                milestones=[int(item) for item in args.lr_milestones_resolved],
                gamma=float(args.lr_gamma),
            ),
            "multistep",
        )
    if args.scheduler == "cosine":
        return (
            torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=int(args.max_epochs_resolved),
                eta_min=float(args.lr_eta_min),
            ),
            "cosine",
        )
    if args.scheduler == "warmup_cosine":
        return (
            WarmupCosineLRScheduler(
                optimizer=optimizer,
                t_initial=int(args.max_epochs_resolved),
                lr_min=float(args.lr_eta_min),
                decay_rate=float(args.lr_decay_ratio),
                warmup_t=int(args.lr_warmup_epochs_resolved),
                warmup_lr_init=float(args.lr_warmup_init),
            ),
            "warmup_cosine",
        )
    raise ValueError(f"Unknown scheduler={args.scheduler!r}.")


def _resolve_device(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device = torch.device(device_arg)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is not available.")
    return device


def _validate_ratios(values: Iterable[float], name: str) -> List[float]:
    ratios: List[float] = []
    for value in values:
        ratio = float(value)
        if not math.isfinite(ratio) or not 0.0 <= ratio <= 1.0:
            raise ValueError(f"{name} values must be in [0,1], got {ratio}.")
        if ratio not in ratios:
            ratios.append(ratio)
    return ratios


def _model_config(
    args,
    bundle: DataBundle,
    spatial_mode: str,
    residual_ratio: float,
    ud_matrix: Optional[Tensor],
) -> Dict[str, Any]:
    dow_dim = (
        int(args.dow_embedding_dim)
        if args.dow_embedding_dim is not None
        else (24 if bundle.use_dow else 0)
    )
    spatial_layers = (
        int(args.spatial_layers)
        if args.spatial_layers is not None
        else bundle.default_spatial_layers
    )
    return {
        "data_type": bundle.data_type,
        "num_nodes": bundle.num_nodes,
        "in_steps": bundle.in_steps,
        "out_steps": bundle.out_steps,
        "output_dim": bundle.output_dim,
        "steps_per_day": bundle.steps_per_day,
        "spatial_mode": spatial_mode,
        "flow_embedding_dim": int(args.flow_embedding_dim),
        "congestion_embedding_dim": (
            int(args.congestion_embedding_dim)
            if bundle.data_type == "pems"
            else 0
        ),
        "tod_embedding_dim": int(args.tod_embedding_dim),
        "dow_embedding_dim": dow_dim,
        "adaptive_embedding_dim": int(args.adaptive_embedding_dim),
        "feed_forward_dim": int(args.feed_forward_dim),
        "num_heads": int(args.num_heads),
        "temporal_layers": int(args.temporal_layers),
        "spatial_layers": spatial_layers,
        "dropout": float(args.dropout),
        "ud_matrix": ud_matrix,
        "u_fast": bool(args.u_fast),
        "residual_ratio": float(residual_ratio),
        "front_compensation": bool(args.front_compensation),
        "use_mixed_proj": bool(args.mixed_proj),
    }


def _public_model_config(config: Dict[str, Any]) -> Dict[str, Any]:
    return {
        key: ("precomputed_external_matrix" if key == "ud_matrix" and value is not None else value)
        for key, value in config.items()
        if key != "ud_matrix" or value is not None
    }


def _configuration_key(row: Dict[str, Any]) -> Tuple[Any, ...]:
    return (
        row["spatial_mode"],
        row["residual_ratio"],
        row["front_compensation"],
    )


def summarize_results(
    rows: Sequence[Dict[str, Any]],
    logger: logging.Logger,
) -> List[Dict[str, Any]]:
    grouped: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(_configuration_key(row), []).append(row)

    summaries: List[Dict[str, Any]] = []
    for key, values in grouped.items():
        summary: Dict[str, Any] = {
            "spatial_mode": key[0],
            "residual_ratio": key[1],
            "front_compensation": key[2],
            "seeds": [int(value["seed"]) for value in values],
        }
        metric_names = sorted(
            {
                metric
                for value in values
                for metric in value.get("test_metrics", {})
            }
        )
        for metric in metric_names:
            metric_values = np.asarray(
                [value["test_metrics"].get(metric, float("nan")) for value in values],
                dtype=np.float64,
            )
            summary[f"{metric}_mean"] = (
                float(np.nanmean(metric_values))
                if np.isfinite(metric_values).any()
                else float("nan")
            )
            summary[f"{metric}_std"] = (
                float(np.nanstd(metric_values))
                if np.isfinite(metric_values).any()
                else float("nan")
            )
        summaries.append(summary)
        logger.info(
            "summary | mode=%s | residual_ratio=%.4f | front_comp=%d | "
            "MAE=%.6f±%.6f | RMSE=%.6f±%.6f | MAPE=%.6f±%.6f",
            summary["spatial_mode"],
            summary["residual_ratio"],
            int(summary["front_compensation"]),
            summary.get("mae_mean", float("nan")),
            summary.get("mae_std", float("nan")),
            summary.get("rmse_mean", float("nan")),
            summary.get("rmse_std", float("nan")),
            summary.get("mape_mean", float("nan")),
            summary.get("mape_std", float("nan")),
        )
    return summaries


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Traffic forecasting training entry point."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Optional multi-dataset YAML configuration file.",
    )
    parser.add_argument("--dataset", default="PEMS03")
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATASET_DIR)
    parser.add_argument("--data-file", default=None)
    parser.add_argument("--npz-key", default=None)
    parser.add_argument("--flow-index", type=int, default=0)
    parser.add_argument("--speed-index", type=int, default=2)
    parser.add_argument("--free-flow-quantile", type=float, default=0.95)
    parser.add_argument("--part-train-ratio", type=float, default=1.0)
    parser.add_argument(
        "--grid-scaler",
        choices=["standard", "none"],
        default="standard",
    )

    parser.add_argument(
        "--spatial-modes",
        nargs="+",
        default=["u_trans"],
        choices=SPATIAL_MODES,
    )
    parser.add_argument("--ud-path", default=None)
    parser.add_argument("--ud-key", default=None)
    parser.add_argument(
        "--u-fast",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="U-Trans only: mean broadcast when enabled, dense U when disabled.",
    )
    parser.add_argument(
        "--residual-ratios",
        type=float,
        nargs="+",
        default=[0.0, 0.25, 0.5, 0.75, 1.0],
        help="Residual ratio r for independently trained RI-Trans.",
    )
    parser.add_argument(
        "--posthoc-ratios",
        type=float,
        nargs="*",
        default=[],
        help="Optional fixed-checkpoint RI evaluation after S/RI training.",
    )
    parser.add_argument(
        "--front-compensation",
        action=argparse.BooleanOptionalAction,
        default=False,
    )

    parser.add_argument("--flow-embedding-dim", type=int, default=24)
    parser.add_argument("--congestion-embedding-dim", type=int, default=24)
    parser.add_argument("--tod-embedding-dim", type=int, default=24)
    parser.add_argument("--dow-embedding-dim", type=int, default=None)
    parser.add_argument("--adaptive-embedding-dim", type=int, default=80)
    parser.add_argument("--feed-forward-dim", type=int, default=256)
    parser.add_argument("--num-heads", type=int, default=4)
    parser.add_argument("--temporal-layers", type=int, default=3)
    parser.add_argument("--spatial-layers", type=int, default=None)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument(
        "--mixed-proj",
        action=argparse.BooleanOptionalAction,
        default=True,
    )

    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--patience", type=int, default=None)
    parser.add_argument(
        "--optimizer", choices=["auto", "adam", "adamw"], default="auto"
    )
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--weight-decay", type=float, default=None)
    parser.add_argument("--adam-beta1", type=float, default=0.9)
    parser.add_argument("--adam-beta2", type=float, default=0.999)
    parser.add_argument("--adam-eps", type=float, default=1e-8)
    parser.add_argument(
        "--loss",
        choices=["auto", "huber", "mae", "masked_huber", "masked_mae"],
        default="auto",
    )
    parser.add_argument("--huber-delta", type=float, default=None)
    parser.add_argument("--grid-mask-threshold", type=float, default=10.0)
    parser.add_argument("--clip-grad", type=float, default=None)
    parser.add_argument("--grad-accum-steps", type=int, default=1)
    parser.add_argument(
        "--scheduler",
        choices=["auto", "none", "multistep", "cosine", "warmup_cosine"],
        default="auto",
    )
    parser.add_argument(
        "--lr-milestones", type=int, nargs="+", default=None
    )
    parser.add_argument("--lr-gamma", type=float, default=0.1)
    parser.add_argument("--lr-eta-min", type=float, default=1e-4)
    parser.add_argument("--lr-decay-ratio", type=float, default=0.1)
    parser.add_argument("--lr-warmup-epochs", type=int, default=None)
    parser.add_argument("--lr-warmup-init", type=float, default=1e-6)

    parser.add_argument("--num-workers", type=int, default=8)
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Run one specified random seed. Ignored when --seeds is provided.",
    )
    parser.add_argument(
        "--seeds",
        type=int,
        nargs="+",
        default=None,
        help="Run the specified random seeds.",
    )
    parser.add_argument(
        "--deterministic",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--log-dir", type=Path, default=DEFAULT_LOG_DIR)
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    return parser


def parse_args(argv: Optional[Sequence[str]] = None):
    bootstrap = argparse.ArgumentParser(add_help=False)
    bootstrap.add_argument("--config", type=Path, default=None)
    bootstrap.add_argument("--dataset", default=None)
    preliminary, _ = bootstrap.parse_known_args(argv)

    parser = build_parser()
    if preliminary.config is not None:
        selected_dataset = (
            preliminary.dataset
            if preliminary.dataset is not None
            else parser.get_default("dataset")
        )
        try:
            yaml_defaults = load_dataset_defaults(
                config_path=preliminary.config,
                selected_dataset=selected_dataset,
                parser=parser,
                normalize_dataset=normalize_dataset_name,
            )
        except ConfigError as exc:
            parser.error(str(exc))
        parser.set_defaults(**yaml_defaults)

    args = parser.parse_args(argv)
    try:
        args.dataset = normalize_dataset_name(args.dataset)
    except ValueError as exc:
        parser.error(str(exc))
    return args


def main() -> None:
    args = parse_args()
    args.log_dir.mkdir(parents=True, exist_ok=True)
    args.model_dir.mkdir(parents=True, exist_ok=True)
    Path(args.data_dir).mkdir(parents=True, exist_ok=True)

    run_id = dt.datetime.now().strftime("%Y%m%d-%H%M%S")
    log_path = args.log_dir / f"{args.dataset}-{run_id}.log"
    logger = create_logger(log_path)
    if "ud_trans" in args.spatial_modes and args.ud_path is None:
        args.spatial_modes = [
            mode for mode in args.spatial_modes if mode != "ud_trans"
        ]
        logger.info(
            "skipped_spatial_mode=ud_trans | reason=ud_path_not_supplied"
        )
    if not args.spatial_modes:
        logger.info("No spatial modes selected; nothing to run.")
        return
    device = _resolve_device(args.device)
    seeds = resolve_seeds(seed=args.seed, seeds=args.seeds)
    set_seed(seeds[0], deterministic=bool(args.deterministic))

    bundle = build_data_bundle(
        dataset=args.dataset,
        data_dir=args.data_dir,
        data_file=args.data_file,
        npz_key=args.npz_key,
        flow_index=args.flow_index,
        speed_index=args.speed_index,
        free_flow_quantile=args.free_flow_quantile,
        part_train_ratio=args.part_train_ratio,
        grid_scaler_type=args.grid_scaler,
        train_order_seed=seeds[0],
    )
    if bundle.data_type == "grid" and "ud_trans" in args.spatial_modes:
        raise ValueError("UD-Trans cannot be run on grid datasets.")
    if args.front_compensation and any(
        mode not in {"s_trans", "ri_trans"} for mode in args.spatial_modes
    ):
        raise ValueError(
            "Front compensation requires all selected modes to be S/RI-Trans."
        )

    args.residual_ratios = _validate_ratios(
        args.residual_ratios, "residual_ratios"
    )
    args.posthoc_ratios = _validate_ratios(
        args.posthoc_ratios, "posthoc_ratios"
    )
    training_spec = TRAINING_SPECS[bundle.dataset]
    args.max_epochs_resolved = (
        int(args.max_epochs)
        if args.max_epochs is not None
        else int(training_spec["max_epochs"])
    )
    args.patience_resolved = (
        int(args.patience)
        if args.patience is not None
        else int(training_spec["patience"])
    )
    args.weight_decay_resolved = (
        float(args.weight_decay)
        if args.weight_decay is not None
        else float(training_spec["weight_decay"])
    )
    args.huber_delta_resolved = (
        float(args.huber_delta)
        if args.huber_delta is not None
        else float(training_spec["huber_delta"])
    )
    args.clip_grad_resolved = (
        float(args.clip_grad)
        if args.clip_grad is not None
        else float(training_spec["clip_grad"])
    )
    args.lr_milestones_resolved = (
        [int(value) for value in args.lr_milestones]
        if args.lr_milestones is not None
        else [int(value) for value in training_spec.get("milestones", [])]
    )
    args.lr_warmup_epochs_resolved = (
        int(args.lr_warmup_epochs)
        if args.lr_warmup_epochs is not None
        else int(training_spec.get("warmup_epochs", 0))
    )
    if args.scheduler == "auto":
        args.scheduler = str(training_spec["scheduler"])
    args.loss_resolved = (
        str(training_spec["loss"]) if args.loss == "auto" else str(args.loss)
    )
    logger.info("dataset=%s | data_type=%s | device=%s", bundle.dataset, bundle.data_type, device)
    logger.info("random_seeds=%s", seeds)
    logger.info("data_config=%s", json.dumps(bundle.public_config(), ensure_ascii=False))
    logger.info(
        "training_config=%s",
        json.dumps(
            _jsonable(
                {
                    **_public_training_args(args),
                    "max_epochs": args.max_epochs_resolved,
                    "patience": args.patience_resolved,
                    "weight_decay": args.weight_decay_resolved,
                    "huber_delta": args.huber_delta_resolved,
                    "loss": args.loss_resolved,
                    "scheduler": args.scheduler,
                    "lr_milestones": args.lr_milestones_resolved,
                    "lr_warmup_epochs": args.lr_warmup_epochs_resolved,
                    "clip_grad": args.clip_grad_resolved,
                }
            ),
            ensure_ascii=False,
            sort_keys=True,
        ),
    )

    ud_matrix = None
    if "ud_trans" in args.spatial_modes:
        ud_matrix = load_ud_matrix(
            dataset=bundle.dataset,
            num_nodes=bundle.num_nodes,
            path=args.ud_path,
            key=args.ud_key,
            data_dir=args.data_dir,
        )

    all_rows: List[Dict[str, Any]] = []
    for spatial_mode in args.spatial_modes:
        ratios = args.residual_ratios if spatial_mode == "ri_trans" else [1.0]
        for residual_ratio in ratios:
            for seed in seeds:
                set_seed(seed, deterministic=bool(args.deterministic))
                train_loader, val_loader, test_loader = build_loaders(
                    bundle=bundle,
                    batch_size=args.batch_size,
                    num_workers=args.num_workers,
                    seed=seed,
                )
                config = _model_config(
                    args=args,
                    bundle=bundle,
                    spatial_mode=spatial_mode,
                    residual_ratio=residual_ratio,
                    ud_matrix=ud_matrix if spatial_mode == "ud_trans" else None,
                )
                model = UnifiedTrafficForecaster(**config)
                optimizer = build_optimizer(
                    model=model,
                    optimizer_name=args.optimizer,
                    data_type=bundle.data_type,
                    learning_rate=args.learning_rate,
                    weight_decay=args.weight_decay_resolved,
                    adam_beta1=args.adam_beta1,
                    adam_beta2=args.adam_beta2,
                    adam_eps=args.adam_eps,
                )
                scheduler, scheduler_name = build_scheduler(args, optimizer)
                loss_fn = build_loss(
                    name=args.loss_resolved,
                    huber_delta=args.huber_delta_resolved,
                    mask_threshold=(
                        args.grid_mask_threshold
                        if bundle.data_type == "grid"
                        else None
                    ),
                    mask_zero=bundle.data_type == "pems",
                )

                ratio_tag = f"r{residual_ratio:.2f}".replace(".", "p")
                front_tag = f"front{int(args.front_compensation)}"
                checkpoint_path = args.model_dir / (
                    f"{bundle.dataset}-{spatial_mode}-{ratio_tag}-"
                    f"{front_tag}-seed{seed}-{run_id}.pt"
                )
                logger.info(
                    "run_start | mode=%s | residual_ratio=%.4f | "
                    "front_comp=%d | u_fast=%d | seed=%d",
                    spatial_mode,
                    residual_ratio,
                    int(args.front_compensation),
                    int(args.u_fast),
                    seed,
                )
                training = train_model(
                    model=model,
                    train_loader=train_loader,
                    val_loader=val_loader,
                    scaler=bundle.scaler,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    loss_fn=loss_fn,
                    device=device,
                    max_epochs=args.max_epochs_resolved,
                    patience=args.patience_resolved,
                    clip_grad=args.clip_grad_resolved,
                    grad_accum_steps=args.grad_accum_steps,
                    scheduler_name=scheduler_name,
                    input_is_scaled=bundle.inputs_scaled,
                    target_is_scaled=bundle.targets_scaled,
                    seed=seed,
                    checkpoint_path=checkpoint_path,
                    checkpoint_metadata={
                        "model_config": _public_model_config(config),
                        "data_config": bundle.public_config(),
                    },
                    logger=logger,
                )

                test_result = evaluate_predictions(
                    model=model,
                    loader=test_loader,
                    scaler=bundle.scaler,
                    data_type=bundle.data_type,
                    device=device,
                    grid_mask_threshold=args.grid_mask_threshold,
                    input_is_scaled=bundle.inputs_scaled,
                    target_is_scaled=bundle.targets_scaled,
                )
                logger.info(
                    "final_test | mode=%s | residual_ratio=%.4f | seed=%d | %s",
                    spatial_mode,
                    residual_ratio,
                    seed,
                    " | ".join(
                        f"{key}={value:.6f}"
                        for key, value in sorted(test_result.items())
                    ),
                )
                row: Dict[str, Any] = {
                    **asdict(training),
                    "dataset": bundle.dataset,
                    "spatial_mode": spatial_mode,
                    "residual_ratio": float(residual_ratio),
                    "front_compensation": bool(args.front_compensation),
                    "u_fast": bool(args.u_fast),
                    "test_metrics": test_result,
                    "posthoc": [],
                }

                if args.posthoc_ratios:
                    if spatial_mode not in {"s_trans", "ri_trans"}:
                        raise ValueError(
                            "posthoc_ratios require S-Trans or RI-Trans."
                        )
                    for posthoc_ratio in args.posthoc_ratios:
                        model.set_residual_ratio(posthoc_ratio)
                        posthoc_metrics = evaluate_predictions(
                            model=model,
                            loader=test_loader,
                            scaler=bundle.scaler,
                            data_type=bundle.data_type,
                            device=device,
                            grid_mask_threshold=args.grid_mask_threshold,
                            input_is_scaled=bundle.inputs_scaled,
                            target_is_scaled=bundle.targets_scaled,
                        )
                        row["posthoc"].append(
                            {
                                "residual_ratio": float(posthoc_ratio),
                                "test_metrics": posthoc_metrics,
                            }
                        )
                        logger.info(
                            "posthoc_test | trained_mode=%s | "
                            "trained_residual_ratio=%.4f | eval_residual_ratio=%.4f | "
                            "seed=%d | %s",
                            spatial_mode,
                            residual_ratio,
                            posthoc_ratio,
                            seed,
                            " | ".join(
                                f"{key}={value:.6f}"
                                for key, value in sorted(posthoc_metrics.items())
                            ),
                        )
                all_rows.append(row)

    summaries = summarize_results(all_rows, logger)
    summary_path = args.log_dir / f"{bundle.dataset}-{run_id}-summary.json"
    summary_path.write_text(
        json.dumps(
            _jsonable(
                {
                    "dataset": bundle.dataset,
                    "random_seeds": seeds,
                    "data_config": bundle.public_config(),
                    "runs": all_rows,
                    "summaries": summaries,
                }
            ),
            ensure_ascii=False,
            indent=2,
            sort_keys=True,
        ),
        encoding="utf-8",
    )
    logger.info("summary_saved=%s", summary_path.name)


if __name__ == "__main__":
    main()
