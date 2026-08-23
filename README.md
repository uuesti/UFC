# Unified Traffic Forecasting

This repository provides a unified implementation for traffic forecasting on
four PEMS sensor datasets and two grid datasets. All spatial variants share the
same input representation, temporal encoder, output head, training entry point,
and evaluation pipeline.

## Package structure

```text
.
├── config_loader.py  # Strict YAML-to-argparse configuration adapter
├── dataloader.py     # Dataset loading, preprocessing, splitting, and scaling
├── modules.py        # Temporal and spatial neural-network blocks
├── model.py          # Unified model and dataset-specific input embeddings
├── metrics.py        # PEMS and grid evaluation metrics
├── train.py          # Training, validation, checkpointing, and test evaluation
├── utrans.yaml       # Dataset-specific experiment configuration
├── requirements.txt
├── dataset/          # Place public datasets and optional UD matrices here
├── logs/             # Per-epoch logs and run summaries
└── bestmodels/       # Best-validation checkpoints
```

Place downloaded dataset files in the `dataset/` directory. Supported filenames
and data formats are described below.

## Environment

Python 3.11 or newer is recommended for the pinned environment. The core
dependencies are NumPy, PyYAML, and PyTorch:

```bash
python -m pip install -r requirements.txt
```

The pinned package versions are:

```text
numpy 2.4.3
PyYAML 6.0.3
torch 2.11.0+cu130
```

Install the PyTorch build compatible with the local operating system,
accelerator, and driver when a CUDA-specific wheel is needed. CPU execution is
also supported.

## Data placement and accepted formats

By default, all data are read from the sibling `dataset/` directory. A different
directory or file can be selected with `--data-dir` or `--data-file`. NPZ files
use the array named `data`; if an archive contains one array only, that array is
selected automatically. Use `--npz-key` for another key.

### PEMS03, PEMS04, PEMS07, and PEMS08

The raw NPZ array must have shape:

```text
[T, N, F]
```

where `T` is the number of time steps, `N` is the number of sensors, and `F` is
the raw feature count. The defaults are:

```text
channel 0: traffic flow
channel 2: speed
```

Change these positions with `--flow-index` and `--speed-index` when necessary.
Other raw channels are ignored. The loader constructs the model input
`[flow, congestion degree, TOD, DOW]` with zero-based TOD and DOW slots; PEMS03
automatically disables the DOW embedding in the default model configuration.

Examples of automatically recognized filenames are `PEMS03.npz`,
`PEMS04.npz`, `PEMS07.npz`, and `PEMS08.npz`. An explicit filename always takes
precedence:

```bash
python train.py --dataset PEMS04 --data-file PEMS04.npz
```

### T-DRIVE and NYCTAXI

The first two traffic channels must be inflow and outflow. The loader accepts:

```text
[T, N, F]       flattened grid
[T, H, W, F]    channel-last grid
[T, F, H, W]    channel-first grid
```

Any time channels already stored in the raw data are ignored. The loader
regenerates TOD and DOW from zero:

```text
T-DRIVE TOD:  0 ... 23
NYCTAXI TOD:  0 ... 47
DOW:          0 ... 6
```

The grid model input is `[inflow, outflow, TOD, DOW]`. The raw time axis is
split chronologically before window generation, and the scaler is fitted on the
raw training interval.

### UD matrices

UD-Trans is available for PEMS datasets and requires a precomputed square matrix
of shape `[N, N]`. The matrix must contain the neighborhood weights and row
averaging expected by UD-Trans. It is loaded without additional normalization
or self-loop modification.

Select the matrix file explicitly:

```bash
python train.py --dataset PEMS03 --spatial-modes ud_trans \
  --ud-path PEMS03_ud.pt
```

Use `--ud-key KEY` when the selected PyTorch file contains multiple entries.
When `ud_trans` is selected without `--ud-path`, that mode is skipped and the
remaining selected modes continue normally.

## YAML configuration

`utrans.yaml` contains one validated section for each supported dataset. Use
`--dataset` to select the section:

```bash
python train.py --config utrans.yaml --dataset PEMS04
python train.py --config utrans.yaml --dataset NYCTAXI
```

The loader rejects duplicate YAML keys, unknown section names, unknown
parameters, invalid choices, incorrect scalar/list types, and a mismatched inner
`dataset` value. CLI options take precedence over values loaded from YAML:

```bash
python train.py --config utrans.yaml --dataset PEMS04 \
  --spatial-modes u_trans --batch-size 32
```

When `--config` is omitted, the built-in CLI defaults are used.

## Running experiments

All commands are run from the archive root. The supported spatial modes are:

```text
no_sab  i_trans  ud_trans  u_trans  s_trans  ri_trans
```

### Main spatial comparison

PEMS:

```bash
python train.py --dataset PEMS04 \
  --spatial-modes no_sab i_trans ud_trans u_trans s_trans
```

Add `--ud-path MATRIX.pt` to include `ud_trans`; otherwise it is skipped.

For grid datasets, select the applicable spatial modes:

```bash
python train.py --dataset T-DRIVE \
  --spatial-modes no_sab i_trans u_trans s_trans
```

The default configuration is selected automatically for each dataset,
including the input/output lengths, DOW use, spatial depth, optimizer,
scheduler, loss, early-stopping patience, and output dimensions.

### U-Trans implementations

The default fast path computes the node mean and broadcasts it without
materializing an `N`-by-`N` matrix:

```bash
python train.py --dataset PEMS04 --spatial-modes u_trans --u-fast
```

The mathematically equivalent explicit uniform-matrix implementation is:

```bash
python train.py --dataset PEMS04 --spatial-modes u_trans --no-u-fast
```

### Independently trained RI-Trans

```bash
python train.py --dataset NYCTAXI --spatial-modes ri_trans \
  --residual-ratios 0 0.25 0.5 0.75 1
```

Here `r=0` is multi-head uniform attention and `r=1` is standard spatial
attention. Each requested coefficient is trained independently.

### Inference-only interpolation

```bash
python train.py --dataset NYCTAXI --spatial-modes s_trans \
  --posthoc-ratios 0 0.25 0.5 0.75 1
```

This evaluates different interpolation coefficients while keeping each trained
checkpoint fixed.

### Front global-mean compensation

```bash
python train.py --dataset PEMS04 --spatial-modes s_trans \
  --front-compensation
```

Compensation is inserted once after the temporal encoder and before the spatial
block stack.

### Input-representation ablations

Set the dimension of an unused branch to zero. For example:

```bash
python train.py --dataset PEMS04 --spatial-modes u_trans s_trans \
  --congestion-embedding-dim 0 \
  --tod-embedding-dim 0 \
  --dow-embedding-dim 0 \
  --adaptive-embedding-dim 24
```

The full representation uses 24-dimensional flow, congestion, TOD, and DOW
branches and an 80-dimensional adaptive embedding. PEMS03 omits DOW
automatically; grid datasets omit congestion automatically.

## Random seeds

The default seeds are:

```text
11 22 33 44 55
```

Use `--seed` to run one specified seed or `--seeds` to supply a different
sequence. The resolved seeds are recorded in the log and summary.

## Outputs

Training and validation losses are written after every epoch. Each run saves
the checkpoint with the lowest validation loss and reports its test metrics.
When `--posthoc-ratios` is specified, additional test metrics are reported for
each requested interpolation ratio.

Default outputs are:

```text
logs/<dataset>-<time>.log
logs/<dataset>-<time>-summary.json
bestmodels/<dataset>-<mode>-<ratio>-<front>-<seed>-<time>.pt
```

Prediction tensor shapes are:

```text
PEMS:  [batch, 12, N, 1]
grid:  [batch, 1, N, 2]
```

Run the complete command-line reference with:

```bash
python train.py --help
```
