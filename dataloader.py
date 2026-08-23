"""Dataset loading and preprocessing for the supported PEMS and grid datasets.

Accepted raw NPZ data
---------------------
The loader first looks for an array named ``data``. If the NPZ contains only
one array, that array is used automatically. Use ``npz_key`` when an archive
contains multiple arrays under other names.

Dimension symbols:
    T = number of time steps
    N = number of sensor/grid nodes
    H = grid height
    W = grid width
    F = number of raw feature channels

PEMS raw input:
    shape ``[T, N, F]``

    ``flow_index`` selects flow (default channel 0), and ``speed_index``
    selects speed (default channel 2). Therefore F must be greater than both
    selected indices. Other raw channels are not passed to the model.

Grid raw input accepts any one of:
    shape ``[T, N, F]``    -- an already flattened grid
    shape ``[T, H, W, F]`` -- channel-last grid data
    shape ``[T, F, H, W]`` -- channel-first grid data

    The first two traffic channels must be inflow and outflow. Any existing
    TOD/DOW channels are ignored because this loader regenerates them.

Canonical model input produced by this file
-------------------------------------------
PEMS ``[T, N, 4]``:
    channel 0 = flow
    channel 1 = congestion degree
    channel 2 = time-of-day slot
    channel 3 = day-of-week slot

Grid ``[T, N, 4]``:
    channel 0 = inflow
    channel 1 = outflow
    channel 2 = time-of-day slot
    channel 3 = day-of-week slot

Grid TOD and DOW start at 0 and are always regenerated. T-DRIVE uses TOD
0..23, NYCTAXI uses TOD 0..47, and DOW always uses 0..6.

Path convention
---------------
All paths are resolved relative to this file. By default, data and precomputed
UD matrices are read from the sibling ``dataset`` directory.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random
from typing import Any, Dict, Optional, Tuple

import numpy as np
import torch
from torch import Tensor
from torch.utils.data import Dataset


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_DATASET_DIR = PROJECT_ROOT / "dataset"


DATASET_ALIASES = {
    "PEMS03": "PEMS03",
    "PEMS3": "PEMS03",
    "PEMS04": "PEMS04",
    "PEMS4": "PEMS04",
    "PEMS07": "PEMS07",
    "PEMS7": "PEMS07",
    "PEMS08": "PEMS08",
    "PEMS8": "PEMS08",
    "TDRIVE": "T-DRIVE",
    "T-DRIVE": "T-DRIVE",
    "T_DRIVE": "T-DRIVE",
    "NYCTAXI": "NYCTAXI",
    "NYC-TAXI": "NYCTAXI",
    "NYC_TAXI": "NYCTAXI",
}


DATASET_SPECS: Dict[str, Dict[str, Any]] = {
    "PEMS03": {
        "data_type": "pems",
        "in_steps": 12,
        "out_steps": 12,
        "output_dim": 1,
        "steps_per_day": 288,
        "train_ratio": 0.6,
        "val_ratio": 0.2,
        "start_dow": 5,
        "use_dow": False,
        "default_spatial_layers": 1,
    },
    "PEMS04": {
        "data_type": "pems",
        "in_steps": 12,
        "out_steps": 12,
        "output_dim": 1,
        "steps_per_day": 288,
        "train_ratio": 0.6,
        "val_ratio": 0.2,
        "start_dow": 0,
        "use_dow": True,
        "default_spatial_layers": 1,
    },
    "PEMS07": {
        "data_type": "pems",
        "in_steps": 12,
        "out_steps": 12,
        "output_dim": 1,
        "steps_per_day": 288,
        "train_ratio": 0.6,
        "val_ratio": 0.2,
        "start_dow": 0,
        "use_dow": True,
        "default_spatial_layers": 3,
    },
    "PEMS08": {
        "data_type": "pems",
        "in_steps": 12,
        "out_steps": 12,
        "output_dim": 1,
        "steps_per_day": 288,
        "train_ratio": 0.6,
        "val_ratio": 0.2,
        "start_dow": 4,
        "use_dow": True,
        "default_spatial_layers": 1,
    },
    "T-DRIVE": {
        "data_type": "grid",
        "in_steps": 6,
        "out_steps": 1,
        "output_dim": 2,
        "steps_per_day": 24,
        "train_ratio": 0.7,
        "val_ratio": 0.1,
        "start_dow": 0,
        "use_dow": True,
        "default_spatial_layers": 3,
    },
    "NYCTAXI": {
        "data_type": "grid",
        "in_steps": 6,
        "out_steps": 1,
        "output_dim": 2,
        "steps_per_day": 48,
        "train_ratio": 0.7,
        "val_ratio": 0.1,
        "start_dow": 0,
        "use_dow": True,
        "default_spatial_layers": 1,
    },
}


def normalize_dataset_name(dataset: str) -> str:
    key = str(dataset).upper().strip().replace(" ", "")
    if key not in DATASET_ALIASES:
        choices = ", ".join(DATASET_SPECS)
        raise ValueError(f"Unsupported dataset={dataset!r}; choose from {choices}.")
    return DATASET_ALIASES[key]


class StandardScaler:
    """Per-output-channel Z-score scaler fitted from training-set statistics."""

    def __init__(
        self,
        mean: np.ndarray,
        std: np.ndarray,
        eps: float = 1e-8,
        preserve_dtype: bool = False,
    ):
        dtype = None if preserve_dtype else np.float32
        self.mean = np.asarray(mean, dtype=dtype).reshape(-1)
        self.std = np.asarray(std, dtype=dtype).reshape(-1)
        if self.mean.shape != self.std.shape:
            raise ValueError("mean and std must have the same shape.")
        self.std = np.where(np.abs(self.std) < eps, 1.0, self.std)
        if not preserve_dtype:
            self.std = self.std.astype(np.float32)

    def transform(self, data):
        if isinstance(data, Tensor):
            mean = torch.as_tensor(self.mean, device=data.device, dtype=data.dtype)
            std = torch.as_tensor(self.std, device=data.device, dtype=data.dtype)
            return (data - mean) / std
        array = np.asarray(data)
        return (array - self.mean) / self.std

    def inverse_transform(self, data):
        if isinstance(data, Tensor):
            mean = torch.as_tensor(self.mean, device=data.device, dtype=data.dtype)
            std = torch.as_tensor(self.std, device=data.device, dtype=data.dtype)
            return data * std + mean
        array = np.asarray(data)
        return array * self.std + self.mean

    def state_dict(self) -> Dict[str, list]:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}


class IdentityScaler:
    """No-op scaler that leaves all values unchanged."""

    def transform(self, data):
        return data

    def inverse_transform(self, data):
        return data

    def state_dict(self) -> Dict[str, list]:
        return {"mean": [0.0], "std": [1.0]}


class TrafficDataset(Dataset):
    """In-memory sliding-window dataset."""

    def __init__(self, inputs: np.ndarray, targets: np.ndarray) -> None:
        if inputs.shape[0] != targets.shape[0]:
            raise ValueError("inputs and targets must have equal sample counts.")
        self.inputs = torch.from_numpy(np.asarray(inputs, dtype=np.float32))
        self.targets = torch.from_numpy(np.asarray(targets, dtype=np.float32))

    def __len__(self) -> int:
        return int(self.inputs.shape[0])

    def __getitem__(self, index: int):
        return self.inputs[index], self.targets[index]


@dataclass
class DataBundle:
    dataset: str
    data_type: str
    train_dataset: TrafficDataset
    val_dataset: TrafficDataset
    test_dataset: TrafficDataset
    scaler: StandardScaler | IdentityScaler
    num_nodes: int
    in_steps: int
    out_steps: int
    output_dim: int
    steps_per_day: int
    use_dow: bool
    default_spatial_layers: int
    inputs_scaled: bool
    targets_scaled: bool
    source_file: Path

    def public_config(self) -> Dict[str, Any]:
        return {
            "dataset": self.dataset,
            "data_type": self.data_type,
            "num_nodes": self.num_nodes,
            "in_steps": self.in_steps,
            "out_steps": self.out_steps,
            "output_dim": self.output_dim,
            "steps_per_day": self.steps_per_day,
            "use_dow": self.use_dow,
            "default_spatial_layers": self.default_spatial_layers,
            "inputs_scaled": self.inputs_scaled,
            "targets_scaled": self.targets_scaled,
            "source_file": self.source_file.name,
            "scaler": self.scaler.state_dict(),
        }


def _candidate_data_files(dataset: str, data_dir: Path) -> Tuple[Path, ...]:
    compact = dataset.replace("-", "")
    underscored = dataset.replace("-", "_")
    common = (
        data_dir / f"{dataset}.npz",
        data_dir / f"{dataset.lower()}.npz",
        data_dir / f"{compact}.npz",
        data_dir / f"{compact.lower()}.npz",
        data_dir / f"{underscored}.npz",
        data_dir / dataset / f"{dataset}.npz",
        data_dir / dataset / "data.npz",
    )
    if dataset == "NYCTAXI":
        return common + (
            data_dir / "NYCTaxi.npz",
            data_dir / "NYC_Taxi.npz",
            data_dir / "raw_data" / "NYCTaxi" / "NYCTaxi.npz",
        )
    if dataset == "T-DRIVE":
        return common + (
            data_dir / "T-Drive.npz",
            data_dir / "TDrive.npz",
            data_dir / "raw_data" / "T-Drive" / "T-Drive.npz",
        )
    return common


def _resolve_data_file(
    dataset: str,
    data_dir: Path,
    data_file: Optional[str | Path],
) -> Path:
    if data_file is not None:
        path = Path(data_file)
        if not path.is_absolute():
            path = data_dir / path
        if not path.is_file():
            raise FileNotFoundError(f"Dataset file not found: {path}")
        return path

    for path in _candidate_data_files(dataset, data_dir):
        if path.is_file():
            return path
    tried = "\n  - ".join(str(path) for path in _candidate_data_files(dataset, data_dir))
    raise FileNotFoundError(
        f"No NPZ file found for {dataset}. Expected one of:\n  - {tried}"
    )


def _load_npz_array(path: Path, key: Optional[str]) -> np.ndarray:
    with np.load(path) as archive:
        if key is not None:
            if key not in archive.files:
                raise KeyError(
                    f"NPZ key {key!r} not found; available keys={archive.files}."
                )
            array = archive[key]
        elif "data" in archive.files:
            array = archive["data"]
        elif len(archive.files) == 1:
            array = archive[archive.files[0]]
        else:
            raise KeyError(
                f"{path.name} contains multiple arrays {archive.files}; "
                "provide npz_key."
            )
    return np.asarray(array)


def _make_grid_time_channels(
    time_steps: int,
    num_nodes: int,
    steps_per_day: int,
    start_dow: int,
) -> Tuple[np.ndarray, np.ndarray]:
    index = np.arange(time_steps, dtype=np.int64)
    tod = index % int(steps_per_day)
    dow = (int(start_dow) + index // int(steps_per_day)) % 7
    tod = np.broadcast_to(tod[:, None], (time_steps, num_nodes)).astype(np.float32)
    dow = np.broadcast_to(dow[:, None], (time_steps, num_nodes)).astype(np.float32)
    return tod, dow


def _make_pems_time_channels(
    time_steps: int,
    num_nodes: int,
    steps_per_day: int,
    start_dow: int,
) -> Tuple[np.ndarray, np.ndarray]:
    """Construct zero-based PEMS time-of-day and day-of-week channels."""
    index = np.arange(time_steps, dtype=np.int64)
    tod = index % int(steps_per_day)
    dow = (int(start_dow) + index // int(steps_per_day)) % 7
    tod = np.broadcast_to(tod[:, None], (time_steps, num_nodes)).astype(np.float32)
    dow = np.broadcast_to(dow[:, None], (time_steps, num_nodes)).astype(np.float32)
    return tod, dow


def _prepare_pems(
    raw: np.ndarray,
    spec: Dict[str, Any],
    flow_index: int,
    speed_index: int,
    free_flow_quantile: float,
) -> np.ndarray:
    if raw.ndim != 3:
        raise ValueError(f"PEMS data must have shape [T,N,F], got {raw.shape}.")
    if raw.shape[-1] <= max(flow_index, speed_index):
        raise ValueError(
            f"PEMS data has F={raw.shape[-1]}, but flow_index={flow_index} "
            f"and speed_index={speed_index} were requested."
        )
    if not 0.0 < free_flow_quantile <= 1.0:
        raise ValueError("free_flow_quantile must be in (0, 1].")

    time_steps, num_nodes, _ = raw.shape
    held_out_ratio = 1.0 - float(spec["train_ratio"])
    train_end = max(1, time_steps - int(time_steps * held_out_ratio))
    flow = np.asarray(raw[..., flow_index], dtype=np.float32)
    speed_source = raw[..., speed_index]
    speed = np.asarray(speed_source, dtype=np.float32)
    free_flow_speed = np.quantile(
        speed_source[:train_end], free_flow_quantile, axis=0
    ).astype(np.float32)
    free_flow_speed = np.maximum(free_flow_speed, 1e-6)

    congestion = 1.0 - speed / (free_flow_speed[None, :] + 1e-6)
    congestion = np.clip(congestion, 0.0, 1.0).astype(np.float32)

    # A zero speed is treated as missing, so its congestion degree is set to 0.
    congestion[speed == 0] = 0.0

    tod, dow = _make_pems_time_channels(
        time_steps=time_steps,
        num_nodes=num_nodes,
        steps_per_day=int(spec["steps_per_day"]),
        start_dow=int(spec["start_dow"]),
    )
    return np.stack([flow, congestion, tod, dow], axis=-1).astype(np.float32)


def _flatten_grid_traffic(raw: np.ndarray) -> np.ndarray:
    """Return grid traffic as [T,N,2], ignoring any existing time columns."""
    if raw.ndim == 3:
        if raw.shape[-1] < 2:
            raise ValueError(
                f"Grid [T,N,F] data needs at least two channels, got {raw.shape}."
            )
        return raw[..., :2].astype(np.float32)

    if raw.ndim != 4:
        raise ValueError(
            "Grid data must be [T,N,F], [T,H,W,F], or [T,F,H,W]; "
            f"got {raw.shape}."
        )

    # Prefer an axis whose size is exactly the two traffic channels. This
    # disambiguates NYCTAXI shapes such as [T,2,15,5].
    if raw.shape[-1] == 2:
        traffic = raw[..., :2]
        return traffic.reshape(raw.shape[0], -1, 2).astype(np.float32)

    if raw.shape[1] == 2:
        traffic = raw[:, :2].transpose(0, 2, 3, 1)
        return traffic.reshape(raw.shape[0], -1, 2).astype(np.float32)

    # Fall back to a clearly small feature axis when extra raw channels exist.
    if 2 <= raw.shape[-1] <= 4 and raw.shape[1] > 4:
        traffic = raw[..., :2]
        return traffic.reshape(raw.shape[0], -1, 2).astype(np.float32)
    if 2 <= raw.shape[1] <= 4 and raw.shape[-1] > 4:
        traffic = raw[:, :2].transpose(0, 2, 3, 1)
        return traffic.reshape(raw.shape[0], -1, 2).astype(np.float32)

    raise ValueError(
        "Cannot infer the inflow/outflow axis of grid data with "
        f"shape={raw.shape}."
    )


def _prepare_grid(raw: np.ndarray, spec: Dict[str, Any]) -> np.ndarray:
    raw = raw.copy()
    raw[np.isnan(raw)] = 0.0
    traffic = _flatten_grid_traffic(raw)
    time_steps, num_nodes, _ = traffic.shape
    tod, dow = _make_grid_time_channels(
        time_steps=time_steps,
        num_nodes=num_nodes,
        steps_per_day=int(spec["steps_per_day"]),
        start_dow=0,
    )

    # Grid channel 0: inflow
    # Grid channel 1: outflow
    # Grid channel 2: regenerated TOD slot
    # Grid channel 3: regenerated DOW slot
    return np.concatenate(
        [traffic, tod[..., None], dow[..., None]], axis=-1
    ).astype(np.float32)


def _generate_windows(
    data: np.ndarray,
    in_steps: int,
    out_steps: int,
    output_dim: int,
) -> Tuple[np.ndarray, np.ndarray]:
    sample_count = data.shape[0] - in_steps - out_steps + 1
    if sample_count <= 0:
        raise ValueError(
            f"Not enough time steps: T={data.shape[0]}, "
            f"in_steps={in_steps}, out_steps={out_steps}."
        )

    inputs = np.empty(
        (sample_count, in_steps, data.shape[1], data.shape[2]),
        dtype=np.float32,
    )
    targets = np.empty(
        (sample_count, out_steps, data.shape[1], output_dim),
        dtype=np.float32,
    )
    for start in range(sample_count):
        split = start + in_steps
        inputs[start] = data[start:split]
        targets[start] = data[split : split + out_steps, :, :output_dim]
    return inputs, targets


def _split_raw_time_axis(
    data: np.ndarray,
    val_ratio: float,
    test_ratio: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Split a raw time axis chronologically."""
    data_len = int(data.shape[0])
    test_count = int(data_len * float(test_ratio))
    tail_count = int(data_len * float(test_ratio + val_ratio))
    if test_count <= 0 or tail_count <= test_count:
        raise ValueError("Validation and test splits must be nonempty.")
    return (
        data[:-tail_count],
        data[-tail_count:-test_count],
        data[-test_count:],
    )


def _fit_scaler(
    training_traffic: np.ndarray,
    scaler_type: str,
    preserve_dtype: bool = False,
) -> StandardScaler | IdentityScaler:
    scaler_type = str(scaler_type).lower().strip()
    if scaler_type in {"none", "identity"}:
        return IdentityScaler()
    if scaler_type != "standard":
        raise ValueError("scaler_type must be 'standard' or 'none'.")
    mean = training_traffic.mean(axis=tuple(range(training_traffic.ndim - 1)))
    std = training_traffic.std(axis=tuple(range(training_traffic.ndim - 1)))
    return StandardScaler(
        mean=mean,
        std=std,
        preserve_dtype=preserve_dtype,
    )


def _scale_splits(
    scaler: StandardScaler | IdentityScaler,
    output_dim: int,
    splits,
    scale_inputs: bool,
    scale_targets: bool,
):
    scaled = []
    for index, array in enumerate(splits):
        array = array.copy().astype(np.float32)
        if index % 2 == 0 and scale_inputs:
            array[..., :output_dim] = scaler.transform(
                array[..., :output_dim]
            )
        elif scale_targets:
            array = scaler.transform(array).astype(np.float32)
        scaled.append(array)
    return scaled


def build_data_bundle(
    dataset: str,
    data_dir: Optional[str | Path] = None,
    data_file: Optional[str | Path] = None,
    npz_key: Optional[str] = None,
    flow_index: int = 0,
    speed_index: int = 2,
    free_flow_quantile: float = 0.95,
    part_train_ratio: float = 1.0,
    grid_scaler_type: str = "standard",
    train_order_seed: Optional[int] = None,
) -> DataBundle:
    """Load one dataset using its dataset-specific split protocol."""
    name = normalize_dataset_name(dataset)
    spec = dict(DATASET_SPECS[name])
    resolved_dir = (
        DEFAULT_DATASET_DIR if data_dir is None else Path(data_dir).expanduser()
    )
    source_file = _resolve_data_file(name, resolved_dir, data_file)
    raw = _load_npz_array(source_file, npz_key)

    if spec["data_type"] == "pems":
        canonical = _prepare_pems(
            raw=raw,
            spec=spec,
            flow_index=int(flow_index),
            speed_index=int(speed_index),
            free_flow_quantile=float(free_flow_quantile),
        )
    else:
        canonical = _prepare_grid(raw=raw, spec=spec)

    raw_train, raw_val, raw_test = _split_raw_time_axis(
        canonical,
        val_ratio=float(spec["val_ratio"]),
        test_ratio=1.0 - float(spec["train_ratio"]) - float(spec["val_ratio"]),
    )

    if spec["data_type"] == "grid":
        if not 0.0 < float(part_train_ratio) <= 1.0:
            raise ValueError("part_train_ratio must be in (0, 1].")
        train_start = int(raw_train.shape[0] * (1.0 - float(part_train_ratio)))
        raw_train = raw_train[train_start:]

    split_windows = []
    for raw_split in (raw_train, raw_val, raw_test):
        split_windows.extend(
            _generate_windows(
                raw_split,
                in_steps=int(spec["in_steps"]),
                out_steps=int(spec["out_steps"]),
                output_dim=int(spec["output_dim"]),
            )
        )
    splits = tuple(split_windows)

    if spec["data_type"] == "pems":
        raw_train_end = raw.shape[0] - int(
            raw.shape[0] * (1.0 - float(spec["train_ratio"]))
        )
        training_flow = raw[:raw_train_end, :, int(flow_index) : int(flow_index) + 1]
        scaler = _fit_scaler(
            training_flow,
            scaler_type="standard",
            preserve_dtype=True,
        )
    else:
        scaler = _fit_scaler(
            raw_train[..., : int(spec["output_dim"])],
            scaler_type=grid_scaler_type,
        )

    scaled_splits = _scale_splits(
        scaler=scaler,
        output_dim=int(spec["output_dim"]),
        splits=splits,
        scale_inputs=True,
        scale_targets=True,
    )
    x_train, y_train, x_val, y_val, x_test, y_test = scaled_splits
    if spec["data_type"] == "pems" and train_order_seed is not None:
        order = list(range(x_train.shape[0]))
        random.Random(int(train_order_seed)).shuffle(order)
        x_train = x_train[order]
        y_train = y_train[order]

    return DataBundle(
        dataset=name,
        data_type=str(spec["data_type"]),
        train_dataset=TrafficDataset(x_train, y_train),
        val_dataset=TrafficDataset(x_val, y_val),
        test_dataset=TrafficDataset(x_test, y_test),
        scaler=scaler,
        num_nodes=int(canonical.shape[1]),
        in_steps=int(spec["in_steps"]),
        out_steps=int(spec["out_steps"]),
        output_dim=int(spec["output_dim"]),
        steps_per_day=int(spec["steps_per_day"]),
        use_dow=bool(spec["use_dow"]),
        default_spatial_layers=int(spec["default_spatial_layers"]),
        inputs_scaled=True,
        targets_scaled=True,
        source_file=source_file,
    )


def load_ud_matrix(
    dataset: str,
    num_nodes: int,
    path: str | Path,
    key: Optional[str] = None,
    data_dir: Optional[str | Path] = None,
) -> Tensor:
    """Load and validate a precomputed PEMS UD matrix."""
    name = normalize_dataset_name(dataset)
    if DATASET_SPECS[name]["data_type"] != "pems":
        raise ValueError("UD matrices are defined only for PEMS datasets.")

    resolved_dir = (
        DEFAULT_DATASET_DIR if data_dir is None else Path(data_dir).expanduser()
    )
    matrix_path = Path(path)
    if not matrix_path.is_absolute():
        matrix_path = resolved_dir / matrix_path
    if not matrix_path.is_file():
        raise FileNotFoundError(f"UD matrix not found: {matrix_path}")

    try:
        payload = torch.load(matrix_path, map_location="cpu", weights_only=False)
    except TypeError:
        payload = torch.load(matrix_path, map_location="cpu")

    if isinstance(payload, dict):
        if key is not None:
            if key not in payload:
                raise KeyError(
                    f"UD key {key!r} not found; available keys={list(payload)}."
                )
            payload = payload[key]
        else:
            for candidate in (
                "adj",
                "adj_mx",
                "adjacency",
                "graph",
                "A",
                "fixed_graph_matrix",
            ):
                if candidate in payload:
                    payload = payload[candidate]
                    break
            else:
                if len(payload) != 1:
                    raise KeyError(
                        "UD file contains multiple dictionary entries; "
                        "provide ud_key explicitly."
                    )
                payload = next(iter(payload.values()))

    matrix = torch.as_tensor(payload, dtype=torch.float32)
    if matrix.shape != (num_nodes, num_nodes):
        raise ValueError(
            f"UD matrix must have shape {(num_nodes, num_nodes)}, "
            f"got {tuple(matrix.shape)}."
        )
    if not torch.isfinite(matrix).all():
        raise ValueError("UD matrix must contain only finite values.")

    # Preserve the precomputed matrix values.
    return matrix.contiguous()
