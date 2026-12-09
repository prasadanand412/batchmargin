# BatchMargin

A local PyTorch preflight for single-GPU NVIDIA CUDA training. Check that your model learns one batch, find a batch size that fits, and compare training and DataLoader throughput before a long run.

## Quickstart

Use Python 3.10 or newer in an environment with [CUDA-enabled PyTorch](https://pytorch.org/get-started/locally/). Download the wheel from the GitHub release and run these commands from its folder.

```console
python -m pip install batchmargin-0.3.1-py3-none-any.whl
batchmargin preflight
```

The demo runs a disposable CNN on synthetic data and prints a training, VRAM, throughput, and loader report. To try just the batch-size search, run `batchmargin demo --cap 32`. For a source checkout, install with `python -m pip install -e .`.

## Use it with your training code

[Notebook 12](12-training-preflight.ipynb) is a runnable synthetic example. For your own model, use `PreflightWorkload.from_training()` with these project functions.

| Callback | Contract |
| --- | --- |
| `make_state()` | Create a disposable model and optimizer. |
| `make_batch(size)` | Return a representative fixed-size batch for memory and throughput probes. |
| `loss(model, batch)` | Return a scalar PyTorch loss. |
| `make_loader(size, config)` | Return a fresh loader with enough full batches for the timed steps. |

Pass the workload to `run_preflight()` with candidate batch sizes and `LoaderConfig` settings. You can pass your existing optimizer update as `train_step` for the benchmarks. The one-batch check uses the supplied loss and a standard backward pass and optimizer step.

You can also call the individual tools: `find_batch_size()`, `check_one_batch()`, `benchmark_throughput()`, `benchmark_dataloader()`, `check_memory_growth()`, `replay_oom()`, and `plan_variable_batches()`. The memory tools report PyTorch allocator measurements for the tested workload. Recheck if GPU load, input shapes, model, precision, or optimizer changes.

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
