# BatchMargin

BatchMargin is a Python library for checking and tuning PyTorch training on a single NVIDIA GPU. Use it to check gradients and optimizer updates, compare batch sizes and DataLoader settings within a VRAM budget, or verify that gradient accumulation preserves full-batch gradients. The gradient audit also runs on CPU.

## Quickstart

The gradient audit and JSON reports require version 0.4.0. To try that version directly from GitHub, run `python -m pip install git+https://github.com/prasadanand412/batchmargin.git@v0.4.0`.

Use Python 3.10 or newer in an environment with [CUDA-enabled PyTorch](https://pytorch.org/get-started/locally/). Install BatchMargin from PyPI and run the preflight.

```console
python -m pip install batchmargin
batchmargin preflight
```

The demo runs a disposable CNN on synthetic data and prints a training, VRAM, throughput, and loader report. To try just the batch-size search, run `batchmargin demo --cap 32`. For a source checkout, install with `python -m pip install -e .`.

In Google Colab, select a GPU runtime and run `%pip install batchmargin` followed by `!python -m batchmargin.cli preflight`. The demo needs no dataset.

A synthetic demo run on an RTX 5060 Laptop GPU measured 412.3 MiB peak allocated and 548.0 MiB peak reserved at batch 16.

## JSON reports for scripts

Both synthetic demos accept `--json` and emit a single versioned document on standard output.

```console
batchmargin demo --cap 32 --json
batchmargin preflight --json > preflight.json
```

Read `schema_version`, `ok`, `error` and `report`. The exit code is 0 when the requested demo succeeds or 1 if tuning or setup fails. CLI argument parsing errors use exit code 2. A partial report is available when a tuning stage stops early. Non-finite one-batch losses appear as `null` with the failure reason. The preflight JSON contains the raw repeats and the selected loader configuration. The text report shows the median and range when more than one repeat produced measurements.

These commands test the built-in synthetic models. Use the Python API to check your own model. Batch recommendations optimize measured throughput within the VRAM budget. Validate convergence and learning-rate settings separately when changing the effective batch size.

## Which tool fits your workflow?

| Task | Tool |
| --- | --- |
| Check a custom training loop and compare candidate batches by VRAM and measured training throughput | BatchMargin |
| Find a workable batch size inside an existing Lightning Trainer | [Lightning BatchSizeFinder](https://lightning.ai/docs/pytorch/stable/api/lightning.pytorch.callbacks.BatchSizeFinder.html) |
| Time an individual PyTorch operation | [torch.utils.benchmark](https://docs.pytorch.org/docs/stable/benchmark_utils.html) |
| Inspect an operator trace or investigate which CUDA operations use time and memory | [PyTorch Profiler](https://docs.pytorch.org/docs/stable/profiler.html) |

## Use it with your training code

[Notebook 12](12-training-preflight.ipynb) is a runnable synthetic example. For your own model, use `PreflightWorkload.from_training()` with these project functions.

| Callback | Contract |
| --- | --- |
| `make_state()` | Create a disposable model and optimizer. |
| `make_batch(size)` | Return a representative fixed-size batch for memory and throughput probes. |
| `loss(model, batch)` | Move inputs and targets to the model device as needed, then return a scalar PyTorch loss. |
| `make_loader(size, config)` | Return a fresh loader with enough full batches for the timed steps. |

Pass the workload to `run_preflight()` with candidate batch sizes and `LoaderConfig` settings. You can pass your existing optimizer update as `train_step` for the benchmarks. The one-batch check uses the supplied loss and a standard backward pass and optimizer step. Your loss or custom step must handle CPU batches from the loader, even when `pin_memory=True`. For example, move both inputs and targets with `.to(device, non_blocking=True)`.

Preflight checks the VRAM budget again during throughput and loader trials. Trials that exceed it still show their timings, and only candidates that fit in every trial qualify for a recommendation.

You can also call the individual tools: `find_batch_size()`, `check_one_batch()`, `benchmark_throughput()`, `benchmark_dataloader()`, `check_memory_growth()`, `replay_oom()`, and `plan_variable_batches()`. Batch-size probes report additional peak allocated and reserved PyTorch memory above the pre-probe baselines. Allocated memory describes live tensors. Reserved memory is the allocator's reservation and drives the VRAM budget check. Recheck if GPU load, input shapes, model, precision, or optimizer changes.

## Check gradient accumulation

Run the [synthetic weighted-loss demo](20-weighted-loss-gradient-audit.ipynb) on CPU. It reproduces a gradient mismatch with two equal-size chunks whose class weights differ.

`audit_gradients()` compares your full-batch backward pass with your own microbatch implementation from the same initial model state. It names the parameters whose gradients differ or go missing. It works on CPU or CUDA, so you can use a small reference batch that fits on your machine.

```python
import torch
from torch import nn
from torch.nn.functional import mse_loss
from batchmargin import audit_gradients

x = torch.arange(1., 6.).reshape(-1, 1)
y = torch.zeros_like(x)

def full_batch(model):
    mse_loss(model(x), y).backward()

def microbatches(model):
    for inputs, targets in zip(x.split(3), y.split(3)):
        # The chunks have 3 and 2 examples. Give each example equal weight.
        loss = mse_loss(model(inputs), targets, reduction="sum")
        (loss / len(x)).backward()

report = audit_gradients(lambda: nn.Linear(1, 1), full_batch, microbatches)
print(report.summary())
```

Use the same deterministic examples for both paths and pick tolerances appropriate to the dtype. Dropout, training-mode BatchNorm, mixed precision, and objectives that depend on the whole batch can produce legitimate differences. The example uses one loss value per example. If your loss averages valid pixels or tokens, use their total count across the reference batch. Compare gradients before optimizer updates. For a single-GPU run, put the model and inputs on CUDA and pass `cuda_device="cuda:0"` to compare peak PyTorch-allocated memory during the two backward callbacks. Compare peaks in an isolated run so unrelated tensors and concurrent work do not skew the result.

On an RTX 5060 Laptop GPU, a synthetic FP32 CNN with seven 128×128 images peaked at 50.3 MiB for the full batch and 28.8 MiB for a 4+3 split. Gradients matched within the default tolerances with correct weighting. The equal-weighted version used the same peak and failed the gradient check.

## Benchmarks

On one Windows laptop with an **NVIDIA RTX 5060 Laptop GPU**, both search methods returned the same verified batch in all 16 paired trials. Median times include final verification.

| DENTEX workload | Verified batch | BatchMargin | Doubling then binary |
| --- | ---: | ---: | ---: |
| Shallow CNN, FP32 | 103 | 3.03 s | 9.15 s |
| Shallow CNN, BF16 | 159 | 10.39 s | 41.22 s |
| Encoder-decoder, FP32 | 43 | 3.95 s | 13.98 s |
| Encoder-decoder, BF16 | 71 | 3.88 s | 78.12 s |

These measurements came from the original notebook 07 run on PyTorch `2.12.0.dev20260408+cu128` (CUDA 12.8). The speedups were 3.0× to 4.0× in three configurations. In the encoder-decoder BF16 case, the 20.1× result included two especially expensive over-budget baseline probes at batches 128 and 96.

To reproduce, download `training_data.zip` from the [DENTEX release](https://zenodo.org/records/7812323). Extract the PNGs inside `training_data/quadrant-enumeration-disease/xrays/` directly into `data/dentex-train-full/`. Install NumPy, Pillow, and a Jupyter environment in the same Python environment. Open [notebook 07](07-dentex-doubling-comparison.ipynb) from the repo root and run all cells. Its CSVs appear under `results/`. [Notebook 17](17-dentex-shape-planner.ipynb) uses 48 of these images to verify batch sizes at three resolutions.

## Development

```console
python -m pip install -e .
python -m unittest discover -s tests
```

The release candidate was verified with Python 3.12 on Windows and the RTX 5060 Laptop GPU. The first external test will help establish coverage for other environments. See [LICENSE](LICENSE) for the software license.
