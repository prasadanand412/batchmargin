# BatchMargin

BatchMargin is a Python library for checking and tuning PyTorch training on a single NVIDIA GPU. Use it to check gradients and optimizer updates, compare batch sizes and DataLoader settings within a VRAM budget, or verify that gradient accumulation preserves full-batch gradients. The gradient audit also runs on CPU.

## Quickstart

The custom-workload CLI, `tune()`, memory diagnostics, and Markdown reports are available from v0.5.0. Report comparison and optional strict CI warnings are available from v0.6.0.

Use Python 3.10 or newer in an environment with [CUDA-enabled PyTorch](https://pytorch.org/get-started/locally/). Install BatchMargin from PyPI and run the preflight.

```console
python -m pip install batchmargin
batchmargin preflight
```

The demo runs a disposable CNN on synthetic data and prints a training, VRAM, throughput, and loader report. To try just the batch-size search, run `batchmargin demo --cap 32`. For a source checkout, install with `python -m pip install -e .`.

In Google Colab, select a GPU runtime and run `%pip install batchmargin` followed by `!python -m batchmargin.cli preflight`. The demo needs no dataset.

A synthetic demo run on an RTX 5060 Laptop GPU measured 412.3 MiB peak allocated and 548.0 MiB peak reserved at batch 16.

For a standard supervised dataset, start with [tune()](#tune-a-supervised-model). Use the [custom CLI workload](#run-your-workload-from-the-cli) for a script or CI job, and use [training memory diagnostics](#diagnose-training-memory-and-ooms) for a focused investigation.

Memory and throughput benchmarks are verified on NVIDIA CUDA. ROCm PyTorch uses the same `cuda:0` device syntax, and reports can identify its runtime. Dedicated Radeon compatibility still needs validation.

## JSON reports for scripts

Both CLI commands accept `--json` and emit a single versioned document on standard output.

```console
batchmargin demo --cap 32 --json
batchmargin preflight --json > preflight.json
```

Read `schema_version`, `ok`, `error` and `report`. The exit code is 0 when the requested demo succeeds or 1 if tuning or setup fails. CLI argument parsing errors use exit code 2. A partial report is available when a tuning stage stops early. Non-finite one-batch losses appear as `null` with the failure reason. The preflight JSON contains the raw repeats and the selected loader configuration. The text report shows the median and range when more than one repeat produced measurements.

Batch recommendations optimize measured throughput within the VRAM budget. Validate convergence and learning-rate settings separately when changing the effective batch size.

After a completed one-batch check, `observed_loss_change` gives the last measured loss minus the first. Both values are measured before their corresponding optimizer updates. A single observation yields no comparison. `trainable_without_gradients` lists trainable parameters that never received a gradient on that batch. Preflight reports a `warnings` array with stable codes for flat or rising loss, a relative loss drop below the target, unused trainable parameters, and sustained allocated memory growth. The default target is 1% of the absolute initial loss. Use `--min-loss-drop 0.02` for a 2% target and add `--fail-on-warning` to use advisories as a CI gate. A zero initial loss has no relative drop, so the report gives the observed change. Conditional branches can legitimately be unused on a particular batch.

Use `--min-throughput SAMPLES_PER_SECOND` with `preflight` to require the selected loader's median end-to-end rate. The threshold is inclusive. A failure returns exit code 1 and retains the report, including `throughput_check`. Choose a threshold using measurements from a consistent hardware and workload configuration.

## Share and compare reports

```console
batchmargin preflight --markdown > preflight.md
batchmargin preflight my_workload.py:make_workload --workload-id ecg-rev1 --precision fp32 --sample-shape 1 252 --json > preflight.json
```

Both formats record the GPU, operating system, Python and PyTorch versions, runtime backend, and trial settings. For a custom workload, supply a stable `--workload-id` identifying the model and data revision. Supply `--precision` and `--sample-shape` to describe its settings. These labels describe what your factory already does. Sample dimensions exclude the batch dimension.

The Markdown tables show throughput medians, trial ranges, allocator reservation peaks, and budget-fit counts. Keep comparisons to matching workload revisions, shapes, precision, and trial settings. Use `render_preflight_markdown(json.load(file))` to regenerate a report from archived version 1 preflight JSON.

Compare two successful reports with matching workload IDs, precision labels, input shapes, and trial settings.

```console
batchmargin compare baseline.json candidate.json
batchmargin compare baseline.json candidate.json --json
```

The comparison uses medians from configurations that fit in every trial. Loader rates are compared at a common selected batch size. The reports can come from different GPUs, operating systems, or PyTorch builds.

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

## Tune a supervised model

For an indexable dataset yielding `(input_tensor, target_tensor)`, use `tune()` with a fresh-state factory and a scalar loss.

```python
from batchmargin import tune
from torch.nn.functional import cross_entropy

report = tune(make_state, train_dataset, cross_entropy, batch_sizes=[8, 16, 32])
print(report.summary())
```

`make_state()` creates a fresh model on the selected device and its optimizer for each trial. `tune()` moves input and target tensors to that device. It uses the first examples for fixed-batch probes, so put representative samples early in the dataset. Supply enough examples for full loader batches through warmup and measurement, or lower the cap or step counts. The CLI and `tune()` default to three warmup and ten measured steps. For a quicker screening pass, use one or two warmup steps and four measured steps.

For dict or multi-input batches, pass `batch_loss(model, batch)` instead of `loss_fn` and supply a `collate_fn` if needed. Your batch loss handles device transfer and can enter autocast. Pass `train_step(model, optimizer, batch)` to run custom updates in the memory and throughput trials, including AMP. The one-batch check uses the loss and a standard optimizer update.

Loader diagnosis compares the first tested configuration with the fastest eligible one. It reports an improvement when at least two trials per setting show separated throughput ranges and consistently lower host wait. Otherwise it reports an inconclusive result. The measurements can overlap GPU work, and the advisory does not assign a transfer or GPU bottleneck.

## Run your workload from the CLI

Put a factory in a Python file and return a `PreflightWorkload`. The CLI calls it once with the selected CUDA device as `device`, then uses its disposable callbacks for the trials.

```python
# my_workload.py
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from batchmargin import PreflightWorkload


def make_workload(*, device):
    rng = torch.Generator().manual_seed(42)
    inputs = torch.randn(1024, 16, generator=rng)
    targets = (inputs[:, 0] > 0).long()
    dataset = TensorDataset(inputs, targets)

    def make_state():
        model = nn.Linear(16, 2).to(device)
        return model, torch.optim.AdamW(model.parameters(), lr=0.02)

    def make_batch(size):
        return inputs[:size].to(device), targets[:size].to(device)

    def loss(model, batch):
        x, y = batch
        return nn.functional.cross_entropy(
            model(x.to(device, non_blocking=True)), y.to(device, non_blocking=True),
        )

    def make_loader(size, config):
        return DataLoader(
            dataset, batch_size=size, num_workers=config.num_workers,
            pin_memory=config.pin_memory, drop_last=True,
        )

    return PreflightWorkload.from_training(
        make_state=make_state, make_batch=make_batch, loss=loss, make_loader=make_loader,
    )
```

```console
batchmargin preflight my_workload.py:make_workload --batch-sizes 8 16 32 64 --json > preflight.json
```

The CLI also accepts an importable reference such as `my_project.workloads:make_workload`. It executes Python from that reference, so use files or modules you trust. In JSON mode, Python prints from the workload are redirected to stderr. Send subprocess and worker logs to stderr as well.

Preflight starts with zero DataLoader workers so file-based workloads and notebooks can run without multiprocessing setup. Use `--loader-workers 0 1 2` to test each worker count with and without pinned memory. On Windows, use importable dataset and collate definitions when enabling workers. Use `--cap` to set the upper bound on the memory search and `--headroom` to reserve a fraction of available VRAM. See `batchmargin preflight --help` for repeat and step counts. Batch and loader factories must support the requested sizes and provide full batches for both warmup and measurement.

## Diagnose training memory and OOMs

```python
from batchmargin import explain_oom, profile_training_memory

profile = profile_training_memory(make_one_batch_run, steps=2)
print(profile.summary())

if profile.oom_message:
    print(explain_oom(profile.oom_message, memory_profile=profile).summary())
```

The factory returns a disposable `OneBatchRun`. The profiler synchronizes phases and measures allocator peaks during setup, gradient reset, forward, backward, and the optimizer step. It counts known dense parameter, buffer, gradient, and optimizer storage after each phase. Shared storage is counted once. The unattributed value is a measurement at that boundary and can include input tensors, retained activations, and workspace memory. Use an isolated device for the comparison.

`explain_oom(replay_report)` summarizes fields present in a PyTorch OOM and lists the replay shapes and precision settings that completed. A measured memory profile can supply additional phase context.

Two disposable ECG CNN steps on an RTX 5060 at batch 128 peaked during the second backward pass. BatchMargin measured 79,682,560 allocated bytes. Mosaic reported 79,676,376 bytes from the same run, a difference of 6,184 bytes. Use [PyTorch Mosaic](https://docs.pytorch.org/tutorials/beginner/mosaic_memory_profiling_tutorial.html) for detailed snapshot categories and stacks.

Use `--verify-steps 30` to add a fixed-batch memory-growth check after preflight. It appears under `verification` in JSON. Sustained growth is advisory. An OOM withdraws the recommendation and fails the CLI. This repeats the workload's fixed-batch step with fresh state at the recommended size.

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

### Real-model loader comparison

MedVision's 1D ECG CNN on 42,537 MIT-BIH training beats, Windows 11, RTX 5060 Laptop GPU, PyTorch `2.12.0.dev20260408+cu128`, FP32, batch 64, zero workers. Each configuration ran five trials with three warmup and twenty measured steps per trial.

| Run | Pinned memory | Median samples/s | Trial range | Median host wait |
| --- | --- | ---: | ---: | ---: |
| 1 | Off | 24,449.6 | 17,251.0–25,255.2 | 0.454 ms |
| 1 | On | 19,224.9 | 17,687.6–23,530.5 | 0.626 ms |
| 2 | Off | 18,152.7 | 16,848.2–21,671.9 | 0.573 ms |
| 2 | On | 18,018.7 | 13,386.5–19,599.3 | 0.609 ms |

The ranges overlapped in both runs. The loader diagnosis was inconclusive on this workload.

### Matched T4 and RTX 5060 checks

BatchMargin's development build ran the same synthetic workloads in both environments with FP32, TF32 disabled, and five repeats per setting. The T4 ran Colab Linux with PyTorch 2.14.1 and CUDA 13.0. The RTX 5060 Laptop GPU ran Windows 11 with PyTorch 2.12 dev and CUDA 12.8. These results compare the full environments.

| Training-step benchmark, batch 32 | Tesla T4 | RTX 5060 Laptop GPU |
| --- | ---: | ---: |
| Small ECG CNN | 22,186 samples/s | 18,739 samples/s |
| Image CNN, 1.17M parameters, 128 × 128 inputs | 726 samples/s | 1,002 samples/s |

At batch 32 with pinned memory off, median end-to-end throughput on the larger model was 714 samples/s on the T4 and 966 on the RTX 5060. Both runs reached the configured batch search cap of 32.

## Development

```console
python -m pip install -e .
python -m unittest discover -s tests
```

The release candidate was verified with Python 3.12 on Windows and the RTX 5060 Laptop GPU. The first external test will help establish coverage for other environments. See [LICENSE](LICENSE) for the software license.
