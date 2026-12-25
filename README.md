# BatchMargin

BatchMargin is a Python library for checking and tuning PyTorch training on a single NVIDIA GPU. Use it to check gradients and optimizer updates, compare batch sizes and DataLoader settings within a VRAM budget, or verify that gradient accumulation preserves full-batch gradients. The gradient audit also runs on CPU.

## Quickstart

The custom-workload CLI, `tune()`, memory diagnostics, and Markdown reports are available from v0.5.0. Report comparison and optional strict CI warnings are available from v0.6.0. Version 0.7.0 adds [decoded image caching](#cache-decoded-images-and-augment-them-online), [CUDA batch prefetching](#overlap-batch-transfers-with-training), and a [noise-aware CI regression gate](#share-and-compare-reports).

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

The demo, preflight, compare and precision commands accept `--json` and emit a single versioned document on standard output.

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
batchmargin compare baseline.json candidate.json --max-regression 0.05 --json
```

The comparison shows medians and observed ranges for configurations that fit in every trial. Loader rates are compared at a common selected batch size. Known environment differences are listed in the output, so you can compare results across GPUs, operating systems, or PyTorch builds.

Use `--max-regression 0.05` to exit with status 1 if the candidate's fastest trial is more than 5% slower than the baseline's slowest trial in any compared batch or loader setting. Overlapping ranges are inconclusive. The gate needs at least one matching setting with two or more trials per report. Use a consistent environment and enough repeats for CI. JSON output retains the comparison on failure.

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

`make_state()` creates a fresh model on the selected device and its optimizer for each trial. `tune()` moves input and target tensors to that device. It uses the first examples for fixed-batch probes. For variable-length data, a custom workload can choose representative worst-case examples in its `make_batch` callback. The dataset needs enough examples for full loader batches at the largest candidate through warmup and measurement. Reduce candidate sizes or timing steps for a short dataset. The CLI and `tune()` default to three warmup and ten measured steps. For a quicker screening pass, use one or two warmup steps and four measured steps.

For dict or multi-input batches, pass `batch_loss(model, batch)` instead of `loss_fn` and supply a `collate_fn` if needed. Your batch loss handles device transfer and can enter autocast. Pass `train_step(model, optimizer, batch)` to run custom updates in the memory and throughput trials, including AMP. The one-batch check uses the loss and a standard optimizer update.

Loader diagnosis compares the first tested configuration with the fastest eligible one. It reports an improvement when at least two trials per setting show separated throughput ranges and consistently lower host wait. Otherwise it reports an inconclusive result. The measurements can overlap GPU work, and the advisory does not assign a transfer or GPU bottleneck.

### Overlap batch transfers with training

`prefetch_to_device()` is an opt-in CUDA batch iterator. Use a DataLoader with `pin_memory=True` and move the model to the same device.

```python
from batchmargin import prefetch_to_device

for inputs, targets in prefetch_to_device(train_loader, "cuda:0"):
    optimizer.zero_grad(set_to_none=True)
    loss = loss_fn(model(inputs), targets)
    loss.backward()
    optimizer.step()
```

The iterator preserves batch order and stages at most one extra batch on a separate CUDA stream. It supports tensor batches nested in dictionaries, lists, tuples and named tuples. Keep pinned source tensors immutable during the copy, and enqueue the work for each yielded batch on the current CUDA stream before advancing the iterator. Compare throughput and peak VRAM against your pinned loader with non-blocking transfers to see whether the overlap helps on your workload.

To try reusable GPU buffers, pass `reuse_buffers=True`. Matching contiguous tensors without gradients rotate through two GPU slots. A smaller final batch or a change in shape or dtype gets a matching allocation. The yielded tensors are temporary. Complete their forward and backward work on the consumer stream before advancing, and clone any input or view you want to retain for later.

### Tune GPU-resident batching

For small fixed-shape tensor datasets, `tune_resident_batches()` compares a tuned pinned CPU loader with uploading the dataset once and gathering batches on CUDA. Supply your best pinned-loader configuration. Both modes train on the same shuffled orders and use the same callback and fresh model and optimizer state. Move any shared transforms into that CUDA callback so the loader yields the raw tensors in index order.

```python
import torch
from torch.utils.data import DataLoader, TensorDataset
from batchmargin import resident_batches, tune_resident_batches

# features and labels are dense CPU tensors aligned along their sample axis.
dataset = TensorDataset(features, labels)

def make_pinned_loader(batches):
    return DataLoader(
        dataset, batch_sampler=batches, pin_memory=True,
        num_workers=best_workers, persistent_workers=best_workers > 0,
    )

# make_state() returns a fresh CUDA model and optimizer.
# train_step(model, optimizer, batch) performs an update on the CUDA batch.
budget = 512 * 2**20
report = tune_resident_batches(
    (features, labels), make_pinned_loader, make_state, train_step,
    batch_size=128, budget_bytes=budget,
)
print(report.summary())

if report.recommends_resident:
    with resident_batches(features, labels, budget_bytes=budget) as resident:
        model, optimizer = make_state()
        for _ in range(num_epochs):
            order = torch.randperm(len(dataset))
            for batch in resident.epoch(order, batch_size=128):
                train_step(model, optimizer, batch)
```

The default gate requires all trials to complete under the cap, a matching short training audit, and at least a 5% speedup in two thirds of the paired trials. The report includes absolute peak allocated and reserved VRAM, one-time data upload, and break-even estimates for pairs with a speed gain. Per-epoch index uploads count toward resident timing. The native PyTorch allocator cap covers this process on the selected CUDA device, including training allocations, and the previous cap is restored on exit. Keep the original CPU data for fallback if a later run runs out of memory.

### Tune CUDA Graph training

`tune_cuda_graph()` compares eager training and CUDA Graph replay using a fresh model, optimizer, and batch iterator for each trial. Supply a graph-safe training step. For AdamW, use `capturable=True` and keep gradient buffers in place with `zero_grad(set_to_none=False)`. Put data-dependent control flow, scalar reads, scheduling, and logging outside the captured step. Use dense CUDA tensors with a fixed full-batch shape. Short batches with matching dtype and trailing dimensions use eager execution.

```python
from itertools import chain, islice

import torch
from batchmargin import cuda_graph_step, tune_cuda_graph

budget = 1536 * 2**20

def make_state():
    model = build_model().cuda()
    return model, torch.optim.AdamW(model.parameters(), lr=1e-3, foreach=True, capturable=True)

def train_step(model, optimizer, batch):
    inputs, labels = batch
    optimizer.zero_grad(set_to_none=False)
    loss_fn(model(inputs), labels).backward()
    optimizer.step()

# cuda_batches() returns CUDA tensor tuples in a reproducible order and starts full-size.
report = tune_cuda_graph(
    make_state, cuda_batches, train_step,
    budget_bytes=budget, warmup_steps=8, measured_steps=64,
)
print(report.summary())

if report.recommends_graph:
    model, optimizer = make_state()
    batches = iter(cuda_batches())
    example = next(batches)
    warmup = islice(chain((example,), batches), 8)
    with cuda_graph_step(
        lambda batch: train_step(model, optimizer, batch),
        example, warmup, budget_bytes=budget,
    ) as step:
        for batch in batches:
            step(batch)
```

The default recommendation requires complete trials under the native allocator cap, matching final model, buffer, and optimizer state, and a gain of at least 5% in two thirds of the pairs. Capture setup and the estimated break-even update count are reported separately. The public context runs the supplied warmup batches as real training updates and restores the previous cap on exit. Use the returned step sequentially on the context's entry stream. Recreate state if a user-supplied capture fails after warmup. A short batch keeps its original row count and loss.

### Cache decoded images and augment them online

Install the image extra with `python -m pip install "batchmargin[images]>=0.7.0"` or use `python -m pip install -e ".[images]"` from the checkout. `DecodedImageCache` decodes images once into a shared CPU pixel buffer. Set `max_bytes` in bytes. Images that do not fit are decoded from the source on demand. A zero budget runs the same pipeline with caching off.

```python
from batchmargin import DecodedImageCache
from torch.utils.data import DataLoader, Dataset
from torchvision import datasets, transforms


class TrainingImages(Dataset):
    def __init__(self, cache, targets, augment):
        self.cache = cache
        self.targets = targets
        self.augment = augment

    def __len__(self):
        return len(self.cache)

    def __getitem__(self, index):
        return self.augment(self.cache[index]), self.targets[index]


if __name__ == "__main__":
    folder = datasets.ImageFolder("data/train")
    paths, targets = zip(*folder.samples)
    augment = transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
    ])
    with DecodedImageCache(paths, max_bytes=512 * 2**20, mode="RGB") as cache:
        print(f"{cache.cached_images}/{len(cache)} cached, {cache.cached_bytes / 2**20:.1f} MiB")
        train_loader = DataLoader(
            TrainingImages(cache, targets, augment), batch_size=16,
            num_workers=2, shuffle=True, pin_memory=True,
        )
        for images, labels in train_loader:
            # Run your training step here.
            pass
```

Keep the cache open until DataLoader workers finish. With `persistent_workers=True`, release the loader and any live iterators before leaving the context. Use importable Dataset classes and openers when using spawned workers. For sources such as ZIP members, pass a picklable `open_image` callback that receives a source and returns a PIL image.

The budget covers the shared decoded pixel buffer. Loader queues, temporary decode buffers, and images returned to transforms use additional RAM. Images use their original dimensions and the requested color mode. The cache returns pixels without file metadata. Images are selected in input order when they fit, and Linux shared-memory availability can lower the effective budget.

For a smaller cache, pass `max_size=(width, height)` to downsize images before caching. This keeps their aspect ratio and leaves smaller images alone. The same resize also runs when an image misses the cache or when `max_bytes=0`. Keep random augmentation in your Dataset. Resizing changes the pixels available to your model, so validate model quality at the chosen size.

### Cache decoded images on disk

`PackedImageCache` writes decoded pixels and an index into an SSD directory. A worker opens read-only mappings on demand and evicts the least recently used mapping at its configured limit. Store the paths in the same order as your labels. The reader returns an independent PIL image for your usual online transforms. Keep the cache directory intact while readers are active and build a new cache when sources or deterministic preprocessing change.

Install Pillow for the reader with `pip install "batchmargin[images]"`. For the tuner, use `pip install "batchmargin[image-tuning]"` to add process RAM sampling. The tuner builds temporary caches once per distinct shard size and removes them after trials. Use a scratch SSD with room for one decoded dataset per tested shard size.

```python
from contextlib import contextmanager

import torch
from torch.utils.data import DataLoader
from batchmargin import PackedCacheConfig, PackedImageCache, tune_packed_image_cache

MiB = 2**20
configs = [PackedCacheConfig(size * MiB, mappings) for size in (64, 128) for mappings in (2, 4)]

@contextmanager
def make_trial(cache):
    # Use the same seed, order, model, optimizer and augmentation in each trial.
    train_batch = make_training_step_from_checkpoint()
    loader = DataLoader(TrainingImages(cache, targets, augment), batch_size=8,
                        num_workers=2, pin_memory=True)
    batches = iter(loader)  # Provide at least nine full batches for this example.
    try:
        train_batch(next(batches))
        torch.cuda.synchronize()

        def timed_epoch():
            for _ in range(8):
                train_batch(next(batches))
            torch.cuda.synchronize()
            return 64

        yield timed_epoch
    finally:
        del batches

report = tune_packed_image_cache(
    image_paths, "ssd/cache-scratch", configs, make_trial,
    ram_budget_bytes=3 * 2**30, mode="L",
)
if report.recommended is not None:
    with PackedImageCache.build(image_paths, "ssd/train-cache", config=report.recommended, mode="L") as cache:
        train_with(TrainingImages(cache, targets, augment))
```

Use the usual `if __name__ == "__main__":` guard for scripts that start Windows DataLoader workers. Close workers before leaving the trial context or deleting a cache. Reopen an existing cache with `PackedImageCache("ssd/train-cache", max_open_mappings=2)`. Build destinations must be new. If one decoded image is larger than the shard size, increase the size or set `max_size`.

The tuner selects the highest median images/s among configurations that stay within the sampled RAM budget in every repeat. RAM is summed resident memory of the caller and its child processes, including warmup and shared mapped pages that may be counted more than once. The budget is a selection gate rather than an OS limit. Run in a dedicated process to avoid unrelated workers affecting it. The mapping limit applies independently in each worker.

On the RTX 5060 Laptop GPU, the 512-image DENTEX sweep used the same 1.17M CNN, batch 8, two pinned-memory loader workers, and matched online crop, flip, and brightness. Each row uses three full timed passes.

| Cache | Open mappings per worker | Median images/s | Loader wait / batch | Peak summed RAM |
| --- | ---: | ---: | ---: | ---: |
| Joblib | Per image | 126.5 | 52.5 ms | 2.20 GiB |
| 64 MiB shards | 2 | 150.2 | 42.4 ms | 2.23 GiB |
| 64 MiB shards | 4 | 151.3 | 41.7 ms | 2.24 GiB |
| 128 MiB shards | 2 | 161.7 | 38.1 ms | 2.23 GiB |
| 128 MiB shards | 4 | 169.9 | 36.2 ms | 2.25 GiB |

The 128 MiB cache built in 47.6 s and used 1.85 GiB on disk. With four mappings it beat Joblib by 24.9% in the median paired trial. The paired gain over 64 MiB shards with two mappings was 1.6% and varied across trials. All 512 augmented images and four audited AdamW updates matched the PNG path bit for bit. In a separate 512-image run, 64 MiB shards reduced peak summed RAM by 47% versus one packed file at a 7.6% median paired throughput cost.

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

## Batch inputs by shape

Use `ShapeBatchSampler(bucket_shapes, plan)` with a `VariableBatchPlan` from `plan_variable_batches()`. Supply one planned padded shape per dataset item, such as `(3, 256, 256)` for an image. The sampler groups items with the same assigned shape and uses that shape's verified batch limit. It keeps short final batches by default.

```python
from batchmargin import ShapeBatchSampler
from torch.utils.data import DataLoader

sampler = ShapeBatchSampler(bucket_shapes, plan, seed=42)
loader = DataLoader(dataset, batch_sampler=sampler, collate_fn=pad_to_bucket)
for epoch in range(epochs):
    sampler.set_epoch(epoch)
    for batch in loader:
        train_step(batch)
```

Have your collator pad to the assigned shape, and reverify the plan when the model, precision, or input shapes change. Check peak VRAM over a full epoch, including short tails. A smaller batch can select a CUDA kernel with a larger workspace than the verified batch. Variable batches can also change the number of optimizer updates and how examples are weighted.

### Verify and mask short batch tails

Pass `sampler.short_tails` to `verify_tail_padding()`. Your probe receives a `ReplayConfig` with the proposed padded shape and the real row count. It should run representative training steps with fresh model and optimizer state and set dummy class targets to `-100`. The verifier tries row counts in increasing order and keeps the first size that fits on every repeat. It compares isolated peaks against a fresh full-batch measurement. Pass `budget_bytes` to add an explicit reserved-memory ceiling.

```python
from functools import partial
from batchmargin import verify_tail_padding


def collate_verified(samples, padding):
    inputs, targets = pad_to_bucket(samples)
    return padding.pad_batch(inputs, targets)


padding = verify_tail_padding(plan, probe, sampler.short_tails, device="cuda:0")
loader = DataLoader(
    dataset, batch_sampler=sampler, collate_fn=partial(collate_verified, padding=padding),
)
for images, targets in loader:
    optimizer.zero_grad(set_to_none=True)
    loss = padding.cross_entropy(model(images.to("cuda:0")), targets.to("cuda:0"))
    loss.backward()
    optimizer.step()
```

The helper supports class-index cross-entropy. It averages the loss over real rows and gives dummy logits zero gradient. Layers that mix information across examples, such as training-mode BatchNorm, can still see dummy inputs. Verify end-to-end behavior for those models.

### Diagnose a short batch that spikes VRAM

Use `diagnose_tail_padding()` to find the first batch that exceeds an absolute peak PyTorch reserved-VRAM budget or runs out of CUDA memory. It reports the 1-based batch number, input shape, and reserved memory before and during the step. If that batch is a planned short tail, it uses the existing verifier to find the smallest passing masked padding and replays the schedule with that padding for matching tails.

```python
from batchmargin import diagnose_tail_padding

def make_trial():
    # Use fresh model and optimizer state on every call. Replay the same batches.
    train_step = make_training_step()
    return iter(cpu_batches), train_step

report = diagnose_tail_padding(
    plan, make_trial, probe, budget_bytes=3000 * 2**20, device="cuda:0",
)
print(report.summary())
if report.padding_passed:
    print(report.verified_padding.decisions)
```

`cpu_batches` yields unpadded input tensors and one `torch.long` class index per row, on CPU. The training step moves them to CUDA and uses cross-entropy with `ignore_index=-100`. `probe(config, real_rows)` is the same isolated callback used by `verify_tail_padding()`. Give it representative inputs in `config.shape`, use the same training operations and precision, and mark any dummy targets with `-100`.

The diagnosis synchronizes each batch to capture the memory peak. The limit is a reporting threshold and does not cap allocations. An isolated probe can pass while the full replay still exceeds the budget. Check `report.padding_passed` before using the candidate. If model setup exceeds the budget or the first failure is a full batch, the diagnostic reports that case without attempting tail padding.

On an RTX 5060 Laptop GPU, the DENTEX FP32 CNN trace flagged batch 6, a two-image 256 × 256 tail that grew reserved VRAM from 1,372 to 3,502 MiB. The verifier accepted three rows with one masked in both isolated probes. The replay processed the same 384 images in 32 batches, added four masked rows across four epochs, and stayed under 3,000 MiB with a 1,208 MiB peak. A loss check verified that the dummy row received zero gradient and that real-logit gradients matched.

## Compare AdamW implementations

`tune_adamw()` measures full training-step throughput and peak allocated and reserved CUDA memory for plain, foreach, and fused AdamW. It uses your model, optimizer settings, and a representative fixed batch. Set `baseline` to the implementation you already use. For a typical CUDA AdamW with default implementation flags, use `baseline="foreach"` if that is what your PyTorch build uses.

```python
import torch
from batchmargin import OneBatchRun, tune_adamw

device = "cuda:0"
inputs, targets = next(iter(train_loader))
inputs, targets = inputs.to(device), targets.to(device)


def make_run():
    model = MyModel().to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    return OneBatchRun(model, optimizer, lambda: loss_fn(model(inputs), targets))


report = tune_adamw(make_run, batch_size=len(inputs), baseline="foreach", device=device)
print(report.summary())

if report.recommended is not None:
    print("Use these AdamW keyword arguments:", report.recommended.optimizer_flags)
```

Return fresh, disposable model and optimizer objects each time. If testing from a checkpoint, load the model weights into the factory's model and create an empty AdamW. The tuner uses the same starting weights and PyTorch RNG seed across variants. Keep any other randomness in your factory repeatable.

The optimizer replay feeds the same baseline gradients to each variant and compares parameter changes and AdamW state on the first and last verification steps. It holds a second set of optimizer parameters and state on CUDA outside the timing trials. A separate training-path check recomputes gradients on each variant's own weights and reports differences as warnings. Both checks use the same tolerances.

A switch also requires at least two complete paired timing rounds. Each pair compares the candidate and baseline in the same repeat, with order balanced across repeats. By default, the candidate must be at least 5% faster in two thirds of pairs. Set `min_speedup` to change the required fractional gain, or `repeats=6` to run each order once. The report shows the median paired gain and win count.

### Try 8-bit AdamW under a VRAM budget

Install the optional backend with `python -m pip install "batchmargin[8bit]"`. `tune_adamw8bit()` compares PyTorch fused AdamW with non-paged bitsandbytes AdamW8bit. Both callbacks receive an optimizer factory so you can reuse your own model, training loop, accumulation, and evaluation.

```python
from batchmargin import tune_adamw8bit


def make_step(build_optimizer):
    model = fresh_model().to("cuda:0")
    optimizer = build_optimizer(model.parameters(), lr=1e-3)
    batches = iter(make_representative_batches())
    return lambda: train_one_update(model, optimizer, next(batches))


def evaluate_ap(build_optimizer, seed):
    model = fresh_model(seed=seed).to("cuda:0")
    optimizer = build_optimizer(model.parameters(), lr=1e-3)
    train_for_fixed_updates(model, optimizer, seed=seed)
    return held_out_macro_ap(model)


report = tune_adamw8bit(
    make_step,
    batch_size=64,  # Examples per optimizer update, including accumulation.
    budget_bytes=3000 * 2**20,
    evaluate_ap=evaluate_ap,
)
print(report.summary())
```

The functions for training and evaluation in this example belong to your project. The timed callback must have enough batches for warmup and measurement. Use the same checkpoint, examples, augmentation, optimizer arguments and evaluation split within each pair. The quality callback returns macro AP on a 0–1 scale. The report measures peak PyTorch reserved VRAM including setup and warmup, and unique GPU optimizer tensor storage after warmup. A timing trial may run above the target so its peak can be measured.

A switch requires fused to exceed the budget in every completed repeat and 8-bit to fit in every repeat with actual 8-bit CUDA state. It also requires equal optimizer update counts for each of five matched seeds and a paired 95% macro AP interval entirely within ±1 percentage point. If the report recommends `8bit`, create your training optimizer with `bitsandbytes.optim.AdamW8bit(model.parameters(), lr=1e-3, is_paged=False)` using the same optimizer arguments you tested.

#### Try a hybrid AdamW policy

Pass `hybrid=True` to try `hybrid-12` first. This keeps the twelve largest trainable tensors eligible for 8-bit AdamW (at least 4,096 elements each) in non-paged bitsandbytes state and runs fused AdamW on the remaining tensors. If the hybrid cannot complete the timing trials under budget or pass the held-out check, the tuner can still evaluate full 8-bit AdamW. A switch still requires fused AdamW to exceed the peak reserved budget in every trial.

```python
report = tune_adamw8bit(
    make_step,
    batch_size=64,
    budget_bytes=3000 * 2**20,
    evaluate_ap=evaluate_ap,
    hybrid=True,
)
print(report.summary())
if (choice := report.recommended) is not None:
    optimizer = choice.make_optimizer(training_model.parameters(), lr=1e-3)
```

Use a flat parameter iterable and the same common AdamW arguments (`lr`, `betas`, `eps`, and `weight_decay`) in the timing, AP, and application paths. Recreate the model with the same parameter order to resume a hybrid optimizer checkpoint. Its state dictionary contains a fused and an 8-bit optimizer state. The quality report includes each evaluated candidate and verifies equal update counts across matched seeds.

### Offload selected FP32 AdamW moments

Use `tune_adamw_state_offload()` when fused AdamW exceeds your VRAM cap and you want to preserve FP32 optimizer state. The offloaded path keeps the selected tensors' two moments in pinned host memory and stages one tensor at a time through a reusable CUDA buffer pair. It runs the fused AdamW update on the GPU. `offload_tensors` selects that many of the largest trainable parameters. Timings include the transfer cost.

```python
from batchmargin import AdamWOffloadRun, offloaded_adamw, tune_adamw_state_offload

# make_model() and make_training_batches() return fresh, matched inputs.
def make_run(make_optimizer):
    model = make_model().cuda()
    make_optimizer(model.parameters(), lr=1e-3)
    batches = iter(make_training_batches())

    def backward():
        # Run forward/backward for all microbatches and return the mean loss.
        return backward_effective_batch(model, next(batches))

    return AdamWOffloadRun(model, backward)

report = tune_adamw_state_offload(
    make_run, batch_size=64, budget_bytes=2_900 * 2**20,
    offload_tensors=12, audit_budget_bytes=4_400 * 2**20,
)
print(report.summary())

if report.recommended is not None:
    optimizer = offloaded_adamw(model.parameters(), offload_tensors=report.recommended, lr=1e-3)
```

The tuner zeros gradients and steps AdamW once per callback. Use the returned optimizer with your normal `zero_grad()`, `backward()` and `step()` training loop. A switch requires every offloaded timing trial to fit, the separate fused reference to exceed the cap, and every audited parameter and optimizer state tensor to match byte for byte after replaying the same gradients. The reference can use additional VRAM for the audit. `audit_budget_bytes` limits that diagnostic run.

The optimizer uses one flat group of contiguous FP32 parameters on one CUDA device. Use one CUDA stream with BF16 autocast or FP32 training. Restore optimizer checkpoints into the same parameter order and offload selection. Pinned moments read through `state_dict()` are synchronized first.

## Tune activation checkpointing

`tune_checkpointing()` tests checkpointing off and the named block setups you supply. It recommends the fastest measured setup that stays below your PyTorch peak reserved VRAM budget in every timing trial and passes a gradient and registered-buffer check. Use a fresh-state factory with a representative fixed batch, like the factory for the AdamW tuner.

```python
import torch
from batchmargin import checkpoint_blocks, tune_checkpointing

blocks = tuple(f"encoder.layers.encoder_layer_{i}" for i in range(0, 12, 2))
save_ops = (torch.ops.aten.mm.default, torch.ops.aten.addmm.default)

report = tune_checkpointing(
    make_run,
    {"whole-block": blocks, "selective": blocks},
    selective_ops={"selective": save_ops},
    batch_size=32,
    budget_bytes=3000 * 2**20,
)
print(report.summary())

# Apply the measured setup to the model you actually train.
choice = report.recommended
if choice is not None:
    checkpoint_blocks(training_model, choice.blocks, save_ops=choice.save_ops or None)
```

Selective checkpointing is opt-in. Supply specific `torch.ops` overloads in `selective_ops` for named candidates. PyTorch saves those operation outputs and can recompute the other operations in the selected blocks. It needs a PyTorch version with [selective checkpointing support](https://docs.pytorch.org/docs/stable/checkpoint.html#torch.utils.checkpoint.create_selective_checkpoint_contexts). Leave out `selective_ops` for whole-block checkpointing. The report's `save_ops` tuple records the policy to apply to your training model.

Use names from `model.named_modules()` for your own architecture. Choose blocks that can safely run twice during forward and backward. The check covers gradients and registered buffers on the supplied batch. The cap covers the selected GPU's PyTorch allocator peaks during setup, warmup, and timing.

If the uncheckpointed batch is too large for the audit, pass `make_audit_run=make_small_run`. This second factory returns fresh state for the same model and loss on a smaller fixed batch. Both sides of the gradient and buffer audit use that smaller workload. Timing and VRAM checks still use the original training batch.

## Tune CNN memory layout

`tune_layout()` is opt-in. It times contiguous and channels-last training at your current precision, then selects the fastest median among layouts that pass the gradient audit and stay at or below the PyTorch **peak reserved VRAM** budget in every trial. Peaks include setup and warmup. The report shows samples/s and both allocated and reserved VRAM.

```python
import torch
from batchmargin import OneBatchRun, tune_layout

device = "cuda:0"


def make_run(memory_format):
    # Use the same fresh model, optimizer settings, and fixed CPU batch for both formats.
    model = build_model().to(device=device, memory_format=memory_format)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)

    def loss():
        images = image_batch.to(device=device, non_blocking=True, memory_format=memory_format)
        labels = label_batch.to(device=device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return torch.nn.functional.cross_entropy(model(images), labels)

    return OneBatchRun(model, optimizer, loss)


report = tune_layout(make_run, batch_size=len(image_batch), budget_bytes=700 * 2**20)
print(report.summary())

if report.recommended is not None:
    memory_format = report.recommended.memory_format
    training_model = build_model().to(device=device, memory_format=memory_format)
    # Use the same memory_format in images.to(...) in your training loop.
    optimizer = torch.optim.AdamW(training_model.parameters(), lr=1e-3)
```

Supply four-dimensional NCHW image tensors and a CNN from `build_model()`. The memory format changes tensor strides while preserving the logical NCHW shape. Convert the model before constructing its optimizer. Use the same precision for both candidates. If the timing factory reads a live DataLoader, pass `make_audit_run` with the same training settings and a fixed representative batch. Contiguous gradients serve as the reference even if contiguous training exceeds the requested budget. A layout is ineligible if that audit cannot complete or match. The tuner can return `None` when neither layout qualifies.

## Tune training precision

`tune_precision()` is opt-in. Give it a disposable `OneBatchRun` that uses FP32 weights and a representative fixed batch. It compares strict FP32, TF32, BF16 autocast and FP16 autocast with gradient scaling. The tuner changes precision for you. Keep the loss closure free of its own autocast and optimizer calls.

```python
import torch
from batchmargin import OneBatchRun, tune_precision

def make_run():
    model = build_model().to(device="cuda:0", dtype=torch.float32)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    return OneBatchRun(model, optimizer, lambda: loss_fn(model(images), targets))

report = tune_precision(
    make_run,
    batch_size=len(images),
    budget_bytes=2500 * 2**20,
)
print(report.summary())
if report.recommended is not None:
    print("Precision to try:", report.recommended.mode)
```

Here `images` and `targets` are a fixed batch on CUDA. The report shows throughput, peak allocated and reserved VRAM, skipped FP16 updates, and gradient drift against strict FP32. Only complete trials count, and the selected mode must fit the peak reserved budget in every trial and pass the finite-gradient screen.

To enforce gradient agreement, pass either or both of `min_gradient_cosine=0.995` and `max_relative_gradient_error=0.05`. These are example thresholds. The tuner checks the least similar and largest relative L2 error across parameters. The relative L2 denominator has a floor of `1e-5` for tiny reference gradients. With either limit, a mode needs a usable strict FP32 reference to qualify. The report distinguishes the timing winner from the fastest mode that passed the gradient check.

After an FP16 overflow, the tuner restores registered model buffers and the default Python, Torch CPU, and selected CUDA device random states before retrying the same batch. Snapshots and retries count toward timing and VRAM. If the loss uses NumPy, custom generators, or other mutable state outside the model, manage that state in your workload.

The precision budget is **absolute peak PyTorch reserved VRAM** during the short trial, including setup, warmup and memory already reserved when a trial starts. The generic throughput benchmark instead reports how much the peak rises above its starting reservation. The precision budget filters the recommendation after measurement, so a trial can exceed it. Allocator peaks exclude memory outside PyTorch, and the budget does not apply to the separate held-out runs.

Pass `evaluate_quality(mode, seed)` to rank eligible modes by speed and check the faster alternatives against strict FP32 in that order. The tuner reuses the FP32 score for each seed. It selects the first passing mode, or keeps FP32 if eligible when the alternatives fail or are inconclusive. With no eligible result it returns no recommendation. Without the callback, the report says **held-out quality not evaluated**.

The default gate checks whether the one-sided 95% lower bound for the paired score difference exceeds `-quality_margin`. With `quality_margin=0.01`, it checks for evidence that the candidate loses less than 1 percentage point. A clear improvement can pass. Use `quality_rule="equivalence"` to require the two-sided 95% interval entirely inside ±1 point. With the default five seeds, the two-sided interval's half-width is about 1.24 times the standard deviation of the paired differences. Small validation sets and noisy seeds often produce an inconclusive result. Choose the margin and seed count in advance based on the smallest drop that matters and the variation you expect. The intervals apply to individual comparisons.

### Check held-out macro AP

This example uses your project's model, loss, training batch stream and macro AP evaluator. Each mode starts fresh with the same seed, receives the same batch sequence, retries the same batch after an FP16 skip and evaluates its final model in strict FP32. Keep the held-out split separate from checkpoint selection. For models with mutable buffers or stochastic forwards, your training loop should also restore that state when retrying. The tuner's own short trial does this automatically.

```python
from batchmargin import precision_settings

def evaluate_quality(mode, seed):
    torch.manual_seed(seed)
    model = build_model().to(device="cuda:0", dtype=torch.float32).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3)
    scaler = torch.amp.GradScaler("cuda", enabled=mode == "fp16")

    # Yield deterministic batches on CUDA, including matched augmentations per seed.
    batches = iter(training_batches(seed))
    with precision_settings(mode) as dtype:
        for _ in range(80):
            images, targets = next(batches)
            for _ in range(9):
                optimizer.zero_grad(set_to_none=True)
                with torch.autocast("cuda", dtype=dtype, enabled=dtype is not None):
                    loss = loss_fn(model(images), targets)
                scaler.scale(loss).backward()
                scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.get_scale() >= scale:
                    break
            else:
                raise RuntimeError("Too many FP16 overflows on the same batch.")

    with precision_settings("fp32"), torch.inference_mode():
        return float(held_out_macro_ap(model.eval()))  # Fixed split, score from 0 to 1.

report = tune_precision(
    make_run, batch_size=len(images), budget_bytes=2500 * 2**20,
    evaluate_quality=evaluate_quality, quality_seeds=(42, 43, 44, 45, 46),
)
print(report.summary())
```

### Run the precision tuner from the CLI

```bash
batchmargin precision workload.py:make_precision_workload --batch-size 32 --budget-mib 2500 --json
```

The CLI imports your workload file. Use a trusted file with a `make_precision_workload(*, device, batch_size)` factory that returns a `make_run` callback or a `(make_run, evaluate_quality)` pair. The callbacks have the same signatures as in the Python examples. This command runs the precision sweep. The option `preflight --precision` records a label in a general preflight report. An exit code of 1 signals an error or that no mode qualified.

To apply the result in a training loop, use `with precision_settings(report.recommended.mode) as autocast_dtype:` around the run. Use `torch.autocast("cuda", dtype=autocast_dtype, enabled=autocast_dtype is not None)` around the forward and loss only. Use a `GradScaler` for FP16 updates. The context restores PyTorch precision flags on exit. Run the tuner in a process without concurrent training because those flags apply across the process.

## Tune chunked cross-entropy

`tune_chunked_cross_entropy()` keeps standard cross-entropy when every trial fits the supplied native CUDA allocator cap. If standard exceeds the cap, it compares chunk sizes and recommends the fastest candidate that completes every trial and passes the loss, gradient, and optimizer-update checks.

```python
from batchmargin import (
    OneBatchRun, chunked_linear_cross_entropy, tune_chunked_cross_entropy,
)

def make_run(chunk_size):
    model, optimizer = make_state()  # Fresh CUDA state from the same checkpoint.

    def loss():
        features = model.features(input_ids).bfloat16()
        return chunked_linear_cross_entropy(
            features, model.lm_head.weight.bfloat16(), labels,
            chunk_size=chunk_size, ignore_index=-100,
        )

    return OneBatchRun(model, optimizer, loss)

report = tune_chunked_cross_entropy(
    make_run, (256, 512, 1024), tokens=labels.numel(),
    budget_bytes=3_000 * 2**20, audit_budget_bytes=4_000 * 2**20,
)
print(report.summary())
if report.recommended is not None:
    chosen = report.recommended.chunk_size  # None selects standard cross-entropy.
```

Pass the recommendation to `chunked_linear_cross_entropy()` in your training loop. It accepts BF16 or FP32 features and weight for a bias-free linear head, plus aligned integer labels. It computes mean cross-entropy in FP32, excludes ignored labels, and recomputes chunks for first-order backward. Keep data, optimizer settings, and the initial state matched between factories.

The audit uses the same effective batch as timing. It can use a separate larger cap because it needs a full-logit reference. If that reference cannot run, the tuner returns no verified recommendation. By default it allows an absolute loss difference of 0.001 and a 1% global relative L2 difference for gradients and weight updates.

## Tune loss chunk size and gradient accumulation

`tune_loss_accumulation()` compares explicit pairs of microbatch rows and loss chunk tokens at a fixed effective batch size. It picks the highest median throughput among setups that fit the native CUDA allocator cap in every timed trial and match the full-logit reference on loss, gradients, and one optimizer update. The reference runs even if a chunked candidate also fits. If the reference audit needs more space, set `audit_budget_bytes` separately. An unavailable reference audit means there is no verified recommendation.

```python
from batchmargin import (
    LossAccumulationConfig,
    LossAccumulationRun,
    accumulated_cross_entropy_step,
    chunked_linear_cross_entropy,
    tune_loss_accumulation,
)

# input_ids and labels are aligned CUDA tensors, shaped [64, 256] here.
def training_run(model, optimizer, input_ids, labels):
    def linear_head(rows):
        features = model.features(input_ids[rows]).bfloat16()
        return features, model.lm_head.weight.bfloat16()

    def loss(rows, chunk_size):
        features, weight = linear_head(rows)
        return chunked_linear_cross_entropy(
            features, weight, labels[rows], chunk_size=chunk_size, ignore_index=-100,
        )

    return LossAccumulationRun(model, optimizer, labels, loss, linear_head=linear_head)

def make_run():
    model, optimizer = make_state()  # Fresh CUDA state from the same checkpoint.
    return training_run(model, optimizer, input_ids, labels)

report = tune_loss_accumulation(
    make_run,
    [
        LossAccumulationConfig(32, 1024),
        LossAccumulationConfig(64, 1024),
        LossAccumulationConfig(64, 1024, skip_ignored=True),
        LossAccumulationConfig(64, 1024, precompute_gradients=True),
        LossAccumulationConfig(64, 1024, skip_ignored=True, precompute_gradients=True),
    ],
    reference=LossAccumulationConfig(16),  # Four microbatches with full-logit loss.
    tokens=labels.numel(),
    budget_bytes=3_000 * 2**20,
)
print(report.summary())

# Inside a training loop, use the live optimizer and the current effective batch.
if report.recommended is not None:
    run = training_run(model, optimizer, input_ids, labels)
    loss = accumulated_cross_entropy_step(run, report.recommended)
```

The helper zeros gradients and steps the optimizer once per effective batch. Each microbatch contributes according to its number of valid target tokens, including when the last microbatch is short. The callback must return mean cross-entropy over the nonignored targets in its slice. Throughput counts processed token slots, including padding. Compare with matched inputs, initial weights, optimizer state, and settings in an idle process. The audit covers the tested batch and parameter update. Validate on representative batches before applying a recommendation to variable-length data, stochastic layers, or models with batch-dependent behavior. Keep schedulers, gradient scaling, and distributed training in your own loop.

The optional `skip_ignored=True` candidate uses `linear_head(rows)` to get hidden features and the bias-free head weight before vocabulary projection. The feature tensor must have the target slice's shape followed by the hidden dimension. The backbone still sees every token. The loss gathers rows whose targets differ from the run's `ignore_index`, then projects and chunks only those rows. The tuner measures gathering overhead and can keep another candidate when it is faster. Use the same linear head and loss semantics for both callbacks and tune with a representative ignored-target ratio. For direct calls, `chunked_linear_cross_entropy(..., chunk_size=1024, skip_ignored=True)` enables the same path.

`precompute_gradients=True` requires a chunk size and the same `linear_head` callback. It uses each chunk's vocabulary scores for both loss and first-order gradients before releasing the scores. The gradients are saved until backward, which avoids recomputing the scores. The microbatch's valid-token weight is applied before gradients are cast back to BF16. The flag works with or without `skip_ignored=True`. Pass the selected config to `accumulated_cross_entropy_step()` to use the same path in training.

In the RTX 5060 Laptop GPU prototype benchmark, a 37.8M Transformer used BF16, fused AdamW, 16,384 token slots per update, and a 3,000 MiB cap. Chunked runs used 1,024-token chunks. At 75% ignored targets both chunked paths removed ignored targets before vocabulary projection.

| Ignored targets | Loss path | Median token slots/s | Peak allocated / reserved MiB |
| --- | --- | ---: | ---: |
| 0% | Full logits | 113,501 | 2,355 / 2,486 |
| 0% | Chunked, recompute | 91,935 | 1,564 / 1,748 |
| 0% | Chunked, precompute | 108,989 | 1,372 / 1,444 |
| 75% | Skip ignored, recompute | 235,023 | 1,540 / 1,620 |
| 75% | Skip ignored, precompute | 253,668 | 1,348 / 1,428 |

Precomputation improved median paired throughput by 18.1% and 7.9% versus the corresponding chunked recomputation paths. Full logits was still fastest at 0% ignored under this cap. At audited updates 1 and 4, loss, gradients, and AdamW weight updates passed the default tolerances against the matched chunked paths. The precomputed path at 0% also passed against full logits.

The joint tuner was also verified on the same GPU and model with a fixed calibration batch for each mask ratio. It kept full logits at 0% ignored and selected precomputed gradients with skip-ignored chunking at 75% ignored. At 75%, that selection measured 258,563 token slots/s at 1,363 MiB allocated and 1,460 MiB reserved, and passed all three numerical checks against full logits.

## Tune length-aware microbatches

`tune_length_microbatching()` compares ordinary dynamic padding with stable grouping by length and padding rounded to 1, 16, or 32 tokens. It keeps the examples in each optimizer update fixed and weights each microbatch by its supervised-token count. The tuner recommends the highest median real-token throughput among configurations that fit the native CUDA allocator cap in every trial and pass loss, gradient, and weight-update audits against dynamic padding.

Use it with a causal model and right-padded data. Supply CPU `torch.long` inputs, already aligned next-token targets, and the real lengths, including prompt context. Targets after each length must use the ignore index. The callback returns the mean loss over supervised targets. CPU batch planning is outside the timed window. Transfers, forward, backward, and optimizer updates are included.

### Skip ignored rows in the final Transformer block

Add `skip_final_block_rows=True` alongside `skip_ignored=True` and a positive chunk size. The tuner passes `final_block_head(rows, keep)` the microbatch slice and a 1D tensor of valid token indices local to that slice, flattened in row-major order. Return the selected features in that order and the same bias-free vocabulary weight as `linear_head`. Fully supervised slices use `linear_head` directly. Fully ignored slices are skipped.

For the two-block causal Transformer used in the benchmark, add this callback inside `training_run` above. Adapt the names and attention settings to your model. Preserve all context through the final attention operation. Only skip work after the last operation that mixes tokens. This example assumes a tokenwise feed-forward network, tokenwise normalization, and no auxiliary loss on ignored positions.

```python
    import torch
    from torch.nn import functional as F

    def final_block_head(rows, keep):
        block = model.blocks[-1]
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x = model.blocks[0](model.embed(input_ids[rows]))
            batch, length, width = x.shape
            qkv = block.qkv(block.norm1(x)).view(batch, length, 3, 8, 64)
            q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
            attended = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            context = attended.transpose(1, 2).reshape(-1, width).index_select(0, keep)
            residual = x.reshape(-1, width).index_select(0, keep)
            h = residual + block.output(context)
            features = model.norm(h + block.ff(block.norm2(h)))
        return features.bfloat16(), model.lm_head.weight.bfloat16()

    return LossAccumulationRun(model, optimizer, labels, loss, linear_head=linear_head,
                               final_block_head=final_block_head)
```

Use the same autocast settings for the ordinary `linear_head`. Include this candidate in the list passed to `tune_loss_accumulation()` and use the recommended configuration with `accumulated_cross_entropy_step()` as above.

```python
LossAccumulationConfig(64, 1024, skip_ignored=True, precompute_gradients=True,
                       skip_final_block_rows=True)
```

The RTX 5060 Laptop GPU benchmark used the 37.8M Transformer, BF16, fused AdamW, 16,384 token slots per update, and a 3,000 MiB cap. Both paths used 1,024-token chunks and precomputed gradients. The baseline removed ignored rows immediately before vocabulary projection. Rates count all token slots. Gains are medians of six paired throughput ratios.

| Ignored targets | Baseline slots/s | Final block slots/s | Paired gain | Baseline allocated / reserved MiB | Final block allocated / reserved MiB |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 0% | 107,097 | 107,370 | +0.02% | 1,404 / 1,476 | 1,404 / 1,476 |
| 50% | 170,797 | 178,182 | +7.5% | 1,404 / 1,480 | 1,308 / 1,388 |
| 75% | 243,249 | 269,400 | +9.8% | 1,396 / 1,480 | 1,252 / 1,324 |
| 90% | 334,256 | 378,403 | +15.4% | 1,391 / 1,460 | 1,219 / 1,304 |

All trials fit. At updates 1 and 4, the largest differences against the matched baseline were 0.0000324 in loss, 0.244% in gradient relative L2 and 0.267% in AdamW update relative L2. The tuner separately checks each candidate against full logits.

```python
from batchmargin import CausalTokenBatch, length_microbatch_step, tune_length_microbatching

# Each entry describes one optimizer update, with CPU tensors.
batches = [CausalTokenBatch(ids, labels, lengths) for ids, labels, lengths in calibration_batches]

report = tune_length_microbatching(
    make_state,  # Fresh matched CUDA model and optimizer.
    batches,
    loss,  # loss(model, device_input_ids, device_targets) -> scalar mean loss.
    microbatch_size=16,
    budget_bytes=1_600 * 2**20,
    audit_batches=batches[-3:],
    audit_budget_bytes=3_000 * 2**20,
)
print(report.summary())

if report.recommended is not None:
    for ids, labels, lengths in training_batches:
        loss_value = length_microbatch_step(
            model, optimizer, CausalTokenBatch(ids, labels, lengths), loss,
            config=report.recommended, microbatch_size=16,
        )
```

Match the loss callback's ignore index to the tuner and the training helper. If rounding requires more columns than the supplied input width, the helper adds right padding, using `pad_token_id` for inputs and the ignore index for labels. The first timed batch is audited by default. Include representative length distributions and tails in `audit_batches`. The training helper applies the plan to each new batch. Retest if the workload changes materially.

## Tune the attention backend

`tune_attention_backend()` compares your current PyTorch attention path with forced cuDNN scaled dot-product attention. The factory can use different checkpoint policies for the two modes, such as default attention with selective checkpointing and cuDNN without checkpointing. Match the starting checkpoint, optimizer, effective batch, precision, and batch order within each seed.

cuDNN must complete every paired timing trial under the native CUDA allocator cap and meet the speed threshold in at least two thirds of pairs. The default threshold is 5%. The held-out macro AP callback is required for a cuDNN recommendation. The tuner runs equal numbers of optimizer updates and requires the entire two-sided paired 95% interval for cuDNN minus default to fit inside ±1 percentage point. A confidence interval that crosses the margin retains the default path if that path fit.

```python
from batchmargin import AttentionBackendRun, attention_backend, tune_attention_backend

def make_run(backend, seed):
    model, optimizer = load_fresh_checkpoint(seed)
    if backend == "default":
        enable_selective_checkpointing(model)
    batches = iter(training_batches(seed))

    def step():
        # Zero gradients, accumulate over two microbatches of 32,
        # step the optimizer once, and return the scalar loss tensor.
        return train_one_update(model, optimizer, next(batches))

    return AttentionBackendRun(model, optimizer, step)

def evaluate_ap(model, seed):
    model.eval()
    return macro_ap_on_fixed_holdout(model)  # Return AP on the [0, 1] scale.

report = tune_attention_backend(
    make_run,
    samples_per_update=64,
    budget_bytes=3_000 * 2**20,
    evaluate_ap=evaluate_ap,
    quality_updates=80,
    quality_seeds=(42, 43, 44, 45, 46),
)
print(report.summary())

if report.recommended is not None:
    run = make_run(report.recommended, seed=42)
    with attention_backend(report.recommended):
        for _ in range(training_updates):
            run.step()
```

Supply enough batches for the larger of the timed or held-out update counts. Each training callback must complete one optimizer update, keep gradients available for the audit, and avoid skipped loss-scaling steps. The evaluator uses the same inference settings and held-out split in both arms. The tuner verifies cuDNN backward dispatch and reports per-tensor gradient and weight-update mismatches separately from the held-out gate. To audit a later update, pass `make_audit_run` with the same signature and load a shared later checkpoint and batch. Situations that require matching individual updates should check `report.audit.update_mismatches` before switching.

## Cache frozen backbone features

Use `cache_frozen_features()` when the backbone stays frozen and the head trains on fixed input views. The encoder runs once over the training data. Later epochs gather the stored features and targets in any supplied index order, including a short final batch. CPU storage is the default. Pass `device="cuda:0"` to keep the cache on the GPU.

```python
import torch
from batchmargin import cache_frozen_features

device = "cuda:0"
backbone = backbone.to(device).requires_grad_(False).eval()
head = head.to(device)
optimizer = torch.optim.AdamW(head.parameters(), lr=1e-3)

def encode(backbone, images):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        return backbone(images.to(device))  # Return embeddings for the head.

cache = cache_frozen_features(
    backbone,
    fixed_view_loader,  # Yields (images, targets), once per example, in a stable order.
    encode,
    num_samples=len(fixed_view_loader.dataset),  # Include short batches.
    max_bytes=32 * 2**20,
    # device="cuda:0",  # Optional GPU storage.
)
del backbone  # Drop your last reference to release the backbone before training.

for epoch in range(num_epochs):
    order = torch.randperm(len(cache), generator=torch.Generator().manual_seed(42 + epoch))
    for features, targets in cache.epoch(order, batch_size=64):
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = loss_fn(head(features.to(device)), targets.to(device))
        loss.backward()
        optimizer.step()
```

`max_bytes` covers the stored feature and target tensors. The cache raises `MemoryError` before allocating them if they exceed the cap. Encoding temporaries, gathered batches, and allocator reservations use additional memory. Read `cache.storage_bytes` for the combined payload. For CPU storage, `pin_memory=True` optionally pins the backing tensors on a CUDA machine. Match the encoder and head precision to your usual training path.

Build a fresh cache when the backbone weights, preprocessing, or chosen views change. To use several fixed augmented views, include each as a distinct cache row and provide the matching target. Recompute online when training needs new augmentations on every visit or when the backbone is trainable.

## Save training checkpoints in the background

`BackgroundCheckpointWriter` is an opt-in, single-process writer for ordinary `torch.save` checkpoints. At an optimizer boundary, it copies the supplied state to CPU so training can continue while one file is written. A second save waits for the pending write before making a new snapshot. Exiting the context drains the final save and surfaces any write error.

```python
import torch
from batchmargin import BackgroundCheckpointWriter

# Create the output directory before training.
with BackgroundCheckpointWriter(max_bytes=1_152 * 2**20) as writer:
    for step, batch in enumerate(loader, start=1):
        train_one_update(model, optimizer, batch)
        if step % 100 == 0:
            writer.save({
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "cpu_rng": torch.random.get_rng_state(),
                "cuda_rng": torch.cuda.get_rng_state(),
                "step": step,
            }, "training.pt")

checkpoint = torch.load("training.pt", map_location="cpu", weights_only=True)
model.load_state_dict(checkpoint["model"])
optimizer.load_state_dict(checkpoint["optimizer"])
torch.random.set_rng_state(checkpoint["cpu_rng"])
torch.cuda.set_rng_state(checkpoint["cuda_rng"])
# Resume the data order at checkpoint["step"] + 1.
```

The cap counts the bytes of unique tensor storage in the CPU snapshot. A snapshot that exceeds it raises `MemoryError` before copying tensors. Python objects, serialization workspace, and the OS file cache use additional memory. The writer supports dense CPU and CUDA tensors and containers of basic values. It preserves tensor views and state-dict metadata. Call `save()` from the training stream after the update, and synchronize any other streams that modify saved tensors before submitting.

The writer flushes a temporary file before replacing the destination. A failed write leaves the previous checkpoint in place. Call `flush()` to wait for the current save before reading it. For an exact resume, also include any scheduler, scaler, sampler, or application state your loop uses and resume with the same model settings and data order.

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

`plan_accumulation()` times different microbatch sizes at a fixed effective batch size. Each timed step processes the entire effective batch and performs one optimizer update. The planner tries candidates in throughput order and recommends the first one that fits the reserved VRAM budget and matches the unsplit batch's gradients and registered buffers.

```python
from batchmargin import plan_accumulation
from torch.nn.functional import cross_entropy

def loss_sum(model, start, stop):
    logits = model(images[start:stop])
    return cross_entropy(logits, labels[start:stop], reduction="sum")

plan = plan_accumulation(
    make_state,  # Create a fresh model and optimizer on the selected device.
    loss_sum,
    effective_batch_size=len(images),
    microbatch_sizes=(8, 16, 24, 32),
    budget_bytes=2_450 * 2**20,
)
print(plan.summary())
```

The callback operates on a fixed batch and returns a summed loss numerator. Each slice, including a shorter final microbatch, is divided by the same denominator. For a weighted mean or token-level loss, pass the full batch's sum of weights or number of valid tokens as `normalization_weight`. Use the same model mode and deterministic inputs during verification. Batch-dependent layers and stochastic operations can make the split and unsplit paths differ. The full batch must fit on the device for the audit, even when it exceeds the requested training budget. The planner returns no recommendation if the full-batch audit runs out of memory.

Use `mode="verified_fit"` for a shorter search. It starts at the largest supplied candidate and favors a candidate at most half as large after a memory failure. It stops at the first candidate that fits and passes the gradient and buffer audit. It uses one optimizer update per probe by default. Set `probe_steps` to check more updates per candidate. The default throughput mode still times all candidate sizes. Both modes stop an over-budget trial after setup, a microbatch forward or backward pass, or the optimizer update. These checks observe PyTorch allocator peaks and may see a transient overshoot before stopping.

Verified-fit mode can compare gradients on the GPU for models without registered buffers or custom extra state. This uses extra VRAM during the audit and falls back to the two-model audit with CPU gradient storage on CUDA OOM.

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

### Accumulation planning and BF16 layout on the RTX 5060

The planner tested a fixed effective batch of 64 on an 87.5M-parameter DENTEX ViT with fused AdamW and strict FP32. At a 2,450 MiB cap, four microbatches of 16 matched all 152 parameter gradients. They ran at 179.4 images/s and 2,332 MiB peak reserved VRAM. The unsplit batch ran at 184.9 images/s and peaked at 4,004 MiB reserved. The split cut reserved VRAM by 41.8% at a 3.0% throughput cost.

At a 3,300 MiB cap, the optimized `verified_fit` path chose two microbatches of 32 in all three trials and matched all 152 gradients. Tuning took a median of 4.69 seconds, with a range of 4.65–5.18 seconds, down from 9.89 seconds in the earlier verified-fit run.

A separate precision run on the same checkpoint found that BF16 with two microbatches of 32 increased throughput from 173.1 to 474.3 images/s and reduced peak reserved VRAM from 3,008 to 2,658 MiB. The split's worst relative gradient error against unsplit BF16 was 0.33%, within that run's 5% relative L2 and 0.995 minimum cosine thresholds.

We then compared layouts at BF16, two microbatches of 32, and the same 3,300 MiB cap. Each layout ran six alternating paired trials. The channels-last run repacked the patch projection's AdamW moment tensors to match the weight strides and verified that the stored values stayed identical.

| BF16 layout | Median images/s | Trial range (images/s) | Peak allocated / reserved VRAM | Gradients within layout tolerance |
| --- | ---: | ---: | ---: | ---: |
| Contiguous | 469.4 | 467.9–475.1 | 2,363.3 / 2,658 MiB | Reference |
| Channels-last | 475.8 | 457.4–478.3 | 2,359.5 / 2,640 MiB | 150/152 |

Channels-last had a 1.4% median paired throughput gain with overlapping trial ranges. The classifier head's weight and bias exceeded the layout check's `rtol=1e-4` and `atol=1e-6`. We kept BF16 contiguous at two microbatches of 32 for this ViT. These short runs did not measure held-out quality.

### Accumulation on Fashion-MNIST and Red Wine Quality

On the RTX 5060 Laptop GPU, we used strict FP32, AdamW, and the same fixed, labeled [Fashion-MNIST](https://www.kaggle.com/datasets/zalando-research/fashionmnist) and [Red Wine Quality](https://www.kaggle.com/datasets/uciml/red-wine-quality-cortez-et-al-2009) batches as the earlier precision tests. The effective batch was 64 images for the CNN and 128 rows for the MLP. Every split performed one optimizer update per effective batch. Training throughput was measured with two warmup and 12 timed updates per trial, four trials per sweep, and three sweeps.

With BatchNorm in training mode and a 512 MiB reserved VRAM budget, both planner modes picked the full batch. The full batch matched all 10 gradient tensors for each model. In separate audits, half-size splits matched only 2 of 10 tensors and quarter-size splits matched 1 of 10. Training-mode BatchNorm uses each microbatch's own statistics.

| Workload | Selected microbatch | Verified-fit time | Full sweep time | Median throughput | Peak allocated / reserved VRAM |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fashion-MNIST CNN | 64 | 0.279 s | 3.338 s | 12,618 images/s | 108.7 / 132 MiB |
| Red Wine Quality MLP | 128 | 0.266 s | 2.872 s | 36,320 rows/s | 65.1 / 66 MiB |

Putting only BatchNorm in eval mode kept its running statistics fixed while its affine parameters still trained. All tested splits then matched all 10 gradient tensors and the registered buffers. The full batch remained fastest on both workloads.

| Workload | Microbatch | Single-split verify time | Median throughput | Peak allocated / reserved VRAM |
| --- | ---: | ---: | ---: | ---: |
| Fashion-MNIST CNN | 64 | 0.234 s | 21,190 images/s | 108.7 / 132 MiB |
| Fashion-MNIST CNN | 32 | 0.238 s | 12,138 images/s | 87.1 / 102 MiB |
| Fashion-MNIST CNN | 16 | 0.245 s | 6,645 images/s | 75.7 / 88 MiB |
| Red Wine Quality MLP | 128 | 0.238 s | 47,188 rows/s | 65.1 / 66 MiB |
| Red Wine Quality MLP | 64 | 0.237 s | 26,842 rows/s | 65.0 / 66 MiB |
| Red Wine Quality MLP | 32 | 0.242 s | 13,685 rows/s | 64.9 / 66 MiB |

The three-candidate sweeps with BatchNorm in eval mode took a median of 2.46 s on Fashion-MNIST and 2.47 s on Red Wine Quality. The first Fashion-MNIST sweep took 9.07 s.

At a tighter **110 MiB reserved VRAM budget**, Fashion-MNIST with BatchNorm still in eval mode selected **two microbatches of 32** in all three verified-fit runs. All 10 gradient tensors and the registered buffers matched. Median tuning time was **0.364 s**, including the audit. The first run took 5.27 s. For steady-state timing at a higher budget, batch 64 ran at 18,677 images/s with 108.7 / 132 MiB peak allocated / reserved. The split ran at 12,509 images/s with 87.1 / 102 MiB. It saved 30 MiB of reserved VRAM (23%) at a median paired throughput cost of 33%. The short fixed-batch tests did not measure held-out quality.

### GPU-resident batches on the RTX 5060

Fashion-MNIST used all 60,000 images, a small FP32 CNN and batch 64. Red Wine Quality used all 1,599 rows, a FP32 MLP and batch 128. Both used AdamW, matched shuffled orders and vectorized pinned collation with zero workers, selected over two workers in the pilot. Each row shows median throughput and peak PyTorch VRAM. Per-batch transfers are part of timing.

| Workload and loading mode | Median samples/s | Peak allocated / reserved VRAM | Bulk upload |
| --- | ---: | ---: | ---: |
| Fashion-MNIST pinned, six-pair follow-up | 14,826 | 113.3 / 160 MiB | — |
| Fashion-MNIST resident, six-pair follow-up | 16,278 | 159.2 / 206 MiB | 10.21 ms |
| Red Wine pinned | 43,775 | 64.9 / 66 MiB | — |
| Red Wine BatchMargin prefetch | 41,091 | 64.9 / 130 MiB | — |
| Red Wine resident | 46,990 | 65.4 / 66 MiB | 0.44 ms |

Resident batching won four of six pairs against the tuned pinned loader in each workload. The median paired gains were 13.1% on Fashion-MNIST and 6.1% on Red Wine. The upload paid back in 0.014–0.022 and 0.035–0.255 epochs in the respective wins. In the earlier three-way Fashion-MNIST sweep, resident batching beat prefetch in all three pairs by a 13.2% median paired gain. On Red Wine, it beat prefetch in five of six pairs by a 12.4% median paired gain. These are prototype measurements with the timed index orders uploaded up front. The tested modes matched model weights, buffers, and AdamW state bit for bit.

The public tuner rerun on Red Wine used a 96 MiB cap and measured 38,279 rows/s pinned versus 40,347 resident, both at 66 MiB peak reserved. The paired median gain was 8.1%, with four of six pairs clearing 5%. The update audit passed, so the tuner recommended residency. Median upload break-even in faster pairs was 0.451 epochs.

### CUDA Graph replay on the RTX 5060

Six paired trials per workload used GPU-resident data, FP32, identical capturable foreach AdamW settings, and in-place gradient zeroing. Replay timing includes gathering each batch, copying it to the fixed input buffers, and running short tails eagerly. Memory includes training setup and resident inputs.

| Workload | Eager median samples/s | Graph median samples/s | Eager peak allocated / reserved | Graph peak allocated / reserved | Median capture setup | Break-even updates |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Red Wine Quality MLP, batch 128 | 32,346 | 291,823 | 449.4 / 452 MiB | 449.4 / 454 MiB | 4.02 ms | 1–3 |
| Fashion-MNIST CNN, batch 64 | 14,786 | 44,126 | 926.7 / 1,068 MiB | 926.7 / 1,012 MiB | 4.93 ms | 2–3 |

Graph replay won every pair, with median paired speedups of 8.79× for Red Wine and 2.99× for Fashion-MNIST. Model weights, buffers, and AdamW state matched bit for bit in all 12 pairs.

The public tuner recommended replay in three additional paired trials per workload. Under a 768 MiB cap, Red Wine reached 288,270 rows/s versus 34,850 eager and peaked at 134 MiB reserved. Under a 1,536 MiB cap, Fashion-MNIST reached 44,207 images/s versus 14,719 eager and peaked at 318 MiB reserved. Both training-state audits passed.

### Chunked cross-entropy on the RTX 5060

A 37.8M-parameter Transformer used synthetic token batches, a 32,768-token vocabulary, BF16 matmuls, FP32 loss, and matched fused AdamW state. Four timing rounds used 4,096 tokens under a 3,000 MiB allocator cap. All modes returned loss 10.230402 in the matched one-update audit.

| Loss | Median tokens/s | Peak allocated / reserved at 4,096 | Relative gradient / update error | Largest tested fit at 3,000 MiB |
| --- | ---: | ---: | ---: | ---: |
| Standard | 103,263 | 2,456 / 2,482 MiB | Reference | 5,120 |
| 256-token chunks | 71,349 | 860 / 946 MiB | 0.28% / 0.23% | 63,488 |
| 512-token chunks | 79,025 | 988 / 1,042 MiB | 1.17% / 0.48% | 63,488 |
| 1,024-token chunks | 82,628 | 1,244 / 1,394 MiB | 0.37% / 0.27% | 53,248 |

The 512-token choice exceeded the 1% gradient threshold in that audit. The capacity tests confirmed each reported fit across two fresh trials of two updates. The next tested sizes ran out of memory. The largest batch sizes describe allocator fit, with numerical agreement measured at 4,096 tokens.

In the public tuner rerun at 4,096 tokens, standard loss ran out of memory under the 1,800 MiB cap. A separate 3,000 MiB audit captured its full-logit reference. The tuner selected 1,024-token chunks at 80,647 tokens/s and 1,266 MiB peak reserved, with 0.37% gradient error and 0.27% update error. The faster eligible chunk cleared every timed repeat.

### Joint loss chunk and accumulation tuning on the RTX 5060

The development tuner ran a 37.8M-parameter synthetic Transformer on an RTX 5060 Laptop GPU with PyTorch `2.12.0.dev20260408+cu128`, BF16 matmuls, FP32 cross-entropy, and fused AdamW from a shared checkpoint. The effective batch was 16,384 token slots and the native allocator cap was 3,000 MiB. Six rotated repeats used two warmup and four timed updates each.

| Microbatches per update | Loss chunk (tokens) | Median tokens/s | Peak allocated / reserved | Relative gradient / update error |
|---|---:|---:|---:|---:|
| 4 × 4,096 | Full logits | **104,096** | 2,345.7 / 2,484 MiB | Reference |
| 2 × 8,192 | 1,024 | 84,813 | **1,452.6 / 1,540 MiB** | 0.423% / 0.549% |
| 1 × 16,384 | 1,024 | 84,835 | 1,563.0 / 1,652 MiB | 0.423% / 0.544% |

All three passed the audits. The tuner selected full logits at 4 × 4,096 under this cap. The 2 × 8,192 setup used 38.0% less peak reserved VRAM and ran 18.5% slower. In the preceding matched experiment, the full-logit and 1 × 16,384 chunked setups reached held-out mean token NLL of 10.552146 and 10.551950 after 48 equal updates over three matched seeds on independent synthetic tokens.

### Skipping ignored targets on the RTX 5060

Six rotated trials per mask level used the 37.8M synthetic Transformer, BF16 matmuls, fused AdamW, 16,384 token slots per update, and a 3,000 MiB native allocator cap. Full logits used four 4,096-slot microbatches. Both chunked modes used one microbatch and 1,024-token chunks. Timing includes gathering the supervised rows.

| Ignored targets | Full-logit slots/s | Current chunked slots/s | Skip-ignored slots/s | Peak reserved MiB, full / chunked / skip |
|---:|---:|---:|---:|---:|
| 0% | 113,065 | 93,020 | 92,022 | 2,486 / 1,748 / 1,652 |
| 50% | 113,181 | 92,960 | 155,636 | 2,486 / 1,748 / 1,652 |
| 75% | 113,323 | 92,774 | 232,815 | 2,486 / 1,748 / 1,620 |
| 90% | 113,232 | 93,431 | 333,347 | 2,486 / 1,748 / 1,520 |

Peak allocated VRAM was 2,347 MiB for full logits and 1,564 MiB for regular chunking. Skip-ignored allocation was 1,565, 1,549, 1,541, and 1,433 MiB respectively. All trials fit. Both chunked paths passed the loss, gradient, and update audits against full logits. The maximum loss difference was 0.00000191, and the worst global relative gradient and weight-update errors were 0.423% and 0.544%. Skip-ignored won all six paired comparisons against regular chunking at each nonzero mask level.

### Length-aware microbatches on the RTX 5060

Both prototype sweeps used the same 37.8M BF16 Transformer, synthetic right-padded sequences, skip-ignored chunked loss, and 64 examples per update in four microbatches. Five rotated trials per cap used the same examples and supervised targets. Throughput here measures training with batches already on the GPU.

| Padding strategy | Real tokens/s at 3,000 MiB | Peak allocated / reserved MiB | Real tokens/s at 1,600 MiB | Peak allocated / reserved MiB | Padding waste |
|---|---:|---:|---:|---:|---:|
| Fixed at 256 | 92,322 | 1,139 / 1,836 | 94,754 | 1,139 / 1,580 | 53.7% |
| Ordinary dynamic | 95,857 | 1,139 / 1,816 | 97,921 | 1,139 / 1,560 | 49.0% |
| Grouped, exact | 103,498 | 1,241 / 1,524 | 104,712 | 1,242 / 1,524 | 18.2% |
| Grouped, round to 16 | 105,042 | 1,243 / 1,626 | 104,924 | 1,244 / 1,544 | 22.0% |
| Grouped, round to 32 | 101,901 | 1,242 / 1,544 | 107,514 | 1,242 / 1,544 | 26.0% |

All modes fit and passed three loss, gradient, and update audits per sweep. The tight-cap run used a separate 3,000 MiB diagnostic cap. The largest differences against fixed padding were about 0.000001 in loss, 0.30% in gradients, and 0.35% in weight updates. The fastest grouped mode beat ordinary dynamic padding by a median of 8.4% across pairs at 3,000 MiB and 12.3% at 1,600 MiB.

### Attention backend tuning on the RTX 5060

Four paired trials on the 320 × 320 DENTEX ViT used BF16, fused AdamW, 2 × 32 images per update, and a 3,000 MiB native allocator cap. Each arm replayed 52 distinct batches from 256 images, with four warmup and 48 timed updates. The longer paired run measured a 7.0% median speed gain for plain cuDNN, with wins in all four pairs.

| Training path | Median images/s | Peak allocated / reserved VRAM | OOMs |
|---|---:|---:|---:|
| Default attention, selective checkpointing | 298.7 | 2,562.3 / 2,896 MiB | 0/4 |
| cuDNN attention, checkpointing off | 318.4 | 2,726.3 / 2,982 MiB | 0/4 |

Both paths then completed 80 updates per seed across five matched seeds and were evaluated on the same 138-image holdout. Mean macro AP was 48.405% for default selective and 48.404% for plain cuDNN. The paired 95% interval for the difference was **−0.045 to +0.043 percentage points**, inside the ±1-point margin. The held-out result applies to the tested training recipe and split.

On matched replays at updates 1, 25, and 52, all 152 gradient tensors passed the BF16 audit. At update 52, 130 of 152 weight-update tensors passed, with a worst relative error of 36.7%. Treat the update disagreement as a separate result when choosing a backend.

### Frozen backbone feature caching on the RTX 5060

A prototype compared online frozen ViT features with pinned CPU and GPU feature caches on the RTX 5060 Laptop GPU. All three trained the same head on 552 DENTEX images at 320 × 320 with BF16 autocast, one fixed seeded view per image, and 90 optimizer updates over ten epochs. Each mode ran three rotated trials.

| Mode | Median training imgs/s | Median cache build | Median total time | Estimated break-even |
|---|---:|---:|---:|---:|
| Online frozen ViT | 794 | — | 8.18 s | — |
| Pinned CPU feature cache | 21,914 | 0.65 s | 2.05 s | 0.75 epochs |
| GPU feature cache | 41,159 | 0.65 s | 1.85 s | 0.72 epochs |

Total time includes setup, cache construction, and head training. Timing excludes shared image preprocessing and held-out evaluation. Whole-run peak reserved VRAM was 628 MiB for each mode. After the build, training peaked at 628 MiB online, 66 MiB with the CPU cache, and 86 MiB with the GPU cache. The stored features occupied 1.62 MiB in either location. Sampled peak host working sets were 2,277 MiB online and about 2,247 MiB for either cache.

Both caches reproduced the online gradients and weight updates exactly at steps 1, 46, and 90. Final head weights matched exactly, and all three scored 51.976% macro AP on the same 138 held-out images.

### Background checkpoint writes on the RTX 5060

The prototype compared synchronous `torch.save`, a one-pending-write background writer capped at 1,152 MiB of staging tensors, and single-process PyTorch async checkpointing with its default CPU staging. All three used the same 320 × 320 BF16 DENTEX ViT, 2 × 32 images per update, fused AdamW, selective activation checkpointing, and the same F: SSD partition. Each trial saved three roughly 1,001 MiB checkpoints. Timings are medians over three rotated trials per mode and include the final write.

| Save interval | Writer | Blocked per save | Total time | Final write wait | Peak process RAM |
|---|---|---:|---:|---:|---:|
| 20 updates | Synchronous | 1.720 s | 19.91 s | ~0 s | 1,873 MiB |
| 20 updates | Background | 0.303 s | **15.67 s** | 1.225 s | 2,595 MiB |
| 20 updates | PyTorch async | **0.280 s** | 17.20 s | 1.559 s | 2,421 MiB |
| 100 updates | Synchronous | 1.354 s | 66.22 s | ~0 s | 2,243 MiB |
| 100 updates | Background | **0.232 s** | 66.11 s | 1.178 s | 2,695 MiB |
| 100 updates | PyTorch async | 0.235 s | **65.45 s** | 1.236 s | 2,617 MiB |

All modes peaked at 2,562 MiB allocated and 2,896 MiB reserved VRAM. The background writer won all three rounds with saves every 20 updates. At 100 updates it cut synchronous save stalls by 83%, and PyTorch async had the fastest median total time. One background trial waited 7.76 seconds for its final write. At both intervals, the final checkpoint from each mode restored model, AdamW, and RNG state exactly, and the next update matched uninterrupted training bit for bit.

### Paired AdamW tuning on a ViT

An 87.5M-parameter Vision Transformer on an RTX 5060 Laptop GPU used one fixed batch of eight labeled DENTEX images, FP32 with TF32 off, and six paired rounds. Each round had four warmup and twelve measured steps. The three modes ran in all six possible orders.

| AdamW | Median images/s | Median paired gain vs. foreach | Rounds with at least 5% gain | Peak allocated / reserved |
| --- | ---: | ---: | ---: | ---: |
| Plain | 106.6 | +0.5% | 2/6 | 1,436 / 1,688 MiB |
| Foreach | 105.6 | Baseline | — | 1,741 / 2,028 MiB |
| Fused | 127.4 | +24.9% | 5/6 | 1,436 / 1,668 MiB |

Fused passed identical-gradient replay and the paired speed gate. The separate training-path check warned about `conv_proj.weight` after three independently computed updates. The tolerance stayed at `atol=1e-6` and `rtol=1e-4`.

### 8-bit AdamW on the 320 × 320 DENTEX ViT

The RTX 5060 Laptop GPU ran the 87.5M-parameter ViT with BF16 autocast, checkpointing off, and two microbatches of 32. Both optimizers started from the same model weights with fresh optimizer state. Throughput includes host-to-GPU transfer and is the median of four paired trials with 48 timed updates per trial. The 8-bit optimizer was bitsandbytes 0.51.0.

| Optimizer | Median images/s | GPU optimizer state | Peak allocated / reserved VRAM |
| --- | ---: | ---: | ---: |
| PyTorch fused AdamW | 318.7 | 667.3 MiB | 2,788.9 / 3,016 MiB |
| bitsandbytes AdamW8bit | 293.6 | 170.2 MiB | 2,295.9 / 2,436 MiB |

AdamW8bit reduced GPU optimizer state by 74.5% and peak reserved VRAM by 580 MiB. It ran 7.7% slower by median paired difference. A separate run completed all 52 updates with the 3,000 MiB allocator cap enforced, peaking at 2,436 MiB reserved including initialization.

In a separate held-out quality test, five matched seed pairs ran 80 successful updates per optimizer and evaluated the same 138-image holdout. Mean macro AP was 53.82% fused and 53.83% 8-bit. The paired 95% confidence interval for 8-bit minus fused was −0.22 to +0.24 percentage points, within the preset ±1 point margin at update 80.

### Hybrid AdamW on the 320 × 320 DENTEX ViT

Four paired RTX 5060 Laptop GPU trials compared the policies at BF16, 2 × 32, with checkpointing off and 48 measured updates per trial. Both hybrids ran with a 3,000 MiB allocator cap. Fused was measured above the cap to keep the same batch split.

| Policy | Median images/s | Peak allocated / reserved VRAM | Held-out macro AP |
| --- | ---: | ---: | ---: |
| Fused AdamW | 273.1 | 2,788.9 / 3,016 MiB | 53.82% |
| Hybrid, 5 tensors | 264.5 | 2,722.6 / 2,940 MiB | 54.09% |
| Hybrid, 12 tensors | 267.8 | 2,626.5 / 2,834 MiB | 53.95% |

The twelve-tensor hybrid saved 182 MiB reserved and ran 1.9% slower by median paired difference. Timing ranges overlapped. Both hybrid policies passed the ±1-point held-out margin on the 138-image holdout at 80 updates over five matched seeds. The paired 95% interval for the twelve-tensor policy minus fused was −0.16 to +0.42 percentage points.

### Selective FP32 AdamW offload on the 320 × 320 DENTEX ViT

Three paired trials on the RTX 5060 Laptop GPU used BF16, two microbatches of 32, checkpointing off, and a 2,900 MiB allocator cap. The fused reference hit CUDA OOM after one update under the cap, so its throughput was measured separately with a 4,400 MiB cap.

| Optimizer | Median images/s | Median optimizer step | Peak allocated / reserved MiB | Pinned optimizer RAM |
| --- | ---: | ---: | ---: | ---: |
| Fused AdamW, diagnostic | 318.0 | 8.45 ms | 2,789 / 3,016 | 0 MiB |
| 12-tensor 8-bit hybrid | 314.0 | 10.52 ms | 2,629 / 2,834 | 0 MiB |
| 12-tensor FP32 state offload | 272.9 | 41.62 ms | 2,589 / 2,886 | 216 MiB |

Both candidates completed every capped trial. Offload matched fused AdamW bit for bit across two identical-gradient updates, including 152 weight-update tensors, 304 moment tensors, and all step counters. It was 13.1% slower than the 8-bit hybrid in the median paired trial.

### Activation checkpointing on a ViT

The same 87.5M-parameter ViT and RTX 5060 used labeled DENTEX batches, fused AdamW, and FP32 with TF32 off. The checkpointed configuration recomputed all 12 encoder blocks. All 152 parameter tensors matched exactly in the gradient audits.

| Batch | Checkpointing | Median images/s | Peak allocated / reserved VRAM |
| ---: | --- | ---: | ---: |
| 8 | Off | 135.5 | 1,432 / 1,648 MiB |
| 8 | All 12 blocks | 109.7 | 1,416 / 1,588 MiB |
| 16 | Off | 149.4 | 1,743 / 1,956 MiB |
| 16 | All 12 blocks | 116.6 | 1,468 / 1,660 MiB |
| 32 | Off | 148.9 | 2,388 / 2,644 MiB |
| 32 | All 12 blocks | 122.2 | 1,543 / 1,700 MiB |

At batch 32, checkpointing saved 845 MiB allocated and 944 MiB reserved at an 18% throughput cost. Each mode ran six trials at batches 16 and 32, and eight trials at batch 8.

A separate two-trial run of the public tuner at batch 32 and a 1,800 MiB budget selected all twelve blocks at 1,700 MiB reserved. Off and the first-four setup peaked at 2,644 and 2,200 MiB reserved, respectively.

### Selective checkpointing on the 320 × 320 DENTEX ViT

On an RTX 5060 Laptop GPU, we ran the 87.5M-parameter ViT with BF16 autocast, contiguous layout, fused AdamW, and effective batch 64. The selective policy checkpointed every other encoder block and saved the efficient attention kernel, matrix multiplication, and linear projection outputs. These runs compared two separate training-loop configurations with a 3,000 MiB reserved VRAM cap.

| Configuration | Median images/s | Trial range (images/s) | Peak allocated / reserved VRAM |
| --- | ---: | ---: | ---: |
| Plain 4 × 16 | 292.6 | 275.6–297.8 | 2,189.1 / 2,374 MiB |
| Selective 2 × 32 | 298.1 | 290.1–306.3 | 2,562.3 / 2,896 MiB |

Each mode ran four trials with 48 timed optimizer updates on reshuffled batches from 256 labeled DENTEX images. Selective won all four pairs with a median paired gain of 3.2%. The throughput ranges overlapped. Neither mode exceeded the cap or hit CUDA OOM. In a separate BF16 replay at update 52, turning selective checkpointing on at the same weights, batch and 2 × 32 split matched all 152 gradient tensors exactly.

For held-out quality, five matched seed pairs ran 80 successful updates per configuration and evaluated final checkpoints in FP32 on the same 138-image holdout. Both averaged 48.405% macro AP. The paired 95% confidence interval for selective minus plain was −0.025 to +0.025 percentage points, within the preset ±1 point margin. Peak reserved VRAM in this separate quality run was 2,374 MiB for plain and 2,824 MiB for selective, with all ten runs completing.

### Channels-last training on the heavier DENTEX CNN

On the RTX 5060 Laptop GPU, all modes used batch 8, 256 × 256 images, fused AdamW, and online augmentation on 50 labeled DENTEX images cached after decode. The table shows median end-to-end throughput across eight paired rounds and the largest allocator peaks. FP32 ran with TF32 off.

| Precision | Layout | Median images/s | Peak allocated / reserved VRAM | Gradient check vs. contiguous |
| --- | --- | ---: | ---: | --- |
| FP32 | Contiguous | 182.3 | 787.6 / 1,162 MiB | Reference |
| FP32 | Channels-last | 162.8 | 516.4 / 584 MiB | Passed |
| BF16 | Contiguous | 453.3 | 293.6 / 584 MiB | Reference |
| BF16 | Channels-last | 587.8 | 300.4 / 586 MiB | Exact match |

BF16 channels-last beat its contiguous baseline by a median paired 31.1%. All eight pairs cleared 5%. FP32 channels-last saved 578 MiB reserved and was 11.1% slower by the same paired measure. The audit compared 18 parameter gradients on each of two batches within each precision. A follow-up BF16 audit found an exact match after five contiguous optimizer steps, while the same batches at initialization exceeded the default tolerance (maximum absolute difference 1.53e-5). In a 700 MiB public-API smoke test at initialization, the tuner therefore kept contiguous BF16 even though channels-last was faster. For a switch during training, audit from the checkpoint where you intend to switch.

#### BF16 layout tuning from a five-step checkpoint

On the same DENTEX CNN and RTX 5060 Laptop GPU, both layouts resumed from the same BF16 checkpoint, including the AdamW state. The tuner ran four paired trials at batch 8 with five warmup steps and 24 timed steps per trial.

| Layout | Median images/s | Peak allocated / reserved VRAM | Gradient audit |
| --- | ---: | ---: | --- |
| Contiguous | 502.6 | 289.2 / 472 MiB | Passed |
| Channels-last | 641.1 | 295.1 / 340 MiB | Exact match |

The tuner selected channels-last under a 700 MiB reserved VRAM budget. The median paired gain was 24.6%, with all four pairs above 5%. Channels-last used 132 MiB less peak reserved VRAM. All 18 parameter gradients matched exactly on the fixed audit batch with the default tolerances (`rtol=1e-4`, `atol=1e-6`).

### Precision on the DENTEX Vision Transformer

On the RTX 5060 Laptop GPU, four rotated trials started at the same three-step checkpoint of the 87.5M-parameter ViT. All used batch 32 and fused AdamW. The gradient column shows the largest relative L2 error across tensors with reference gradient norm at least 1e-5.

| Precision | Median images/s | Peak allocated / reserved VRAM | Worst gradient error vs. strict FP32 | Skipped updates |
| --- | ---: | ---: | ---: | ---: |
| Strict FP32 | 178.8 | 2,386 / 2,638 MiB | Exact repeat | 0/44 |
| TF32 | 246.4 | 2,386 / 3,566 MiB | 0.112% | 0/44 |
| BF16 autocast | 449.8 | 1,999 / 2,302 MiB | 1.455% | 0/44 |
| FP16 autocast + scaler | 438.5 | 1,999 / 2,302 MiB | 0.313% | 0/44 |

BF16 and FP16 each won two head-to-head rounds. The speed gap between them was inconclusive in the short benchmark.

In a separate quality test, each of five matched seeds used 90 successful updates and the same 138-image holdout. All models used strict FP32 evaluation. Neither mixed-precision mode skipped an update.

| Training precision | Mean held-out macro AP | Difference vs. FP32 in points | Paired 95% interval in points |
| --- | ---: | ---: | ---: |
| Strict FP32 | 49.09% | Reference | |
| BF16 | 48.79% | −0.29 | −0.86 to +0.27 |
| FP16 | 49.01% | −0.08 | −0.43 to +0.27 |

Both intervals met the predeclared ±1 point margin for the mean paired difference on this workload. BF16 was 1.02 points below FP32 on one seed.

#### v0.15.0 held-out gate rerun

The rerun on the RTX 5060 Laptop GPU reproduced all 15 macro AP scores from the original 87.5M-parameter DENTEX ViT run. It used the original five seeds (42–46), 90 successful updates per mode after a shared three-update FP32 warmup per seed, and strict FP32 evaluation on the same 138 held-out images. No updates were skipped.

| Training precision | Mean held-out macro AP | Difference vs. FP32 (pp) | Old two-sided 95% interval (pp) | New one-sided 95% lower bound (pp) |
| --- | ---: | ---: | ---: | ---: |
| Strict FP32 | 49.09% | Reference | | |
| BF16 | 48.79% | −0.29 | −0.86 to +0.27 | −0.73 |
| FP16 | 49.01% | −0.08 | −0.43 to +0.27 | −0.35 |

Both mixed-precision modes passed both gates at the 1 percentage point margin. BF16 still led the recommendation when we kept the original short-test speed ranking fixed. The gate applies to the mean paired difference across seeds. BF16 was 1.02 points behind FP32 on seed 46.

### v0.11.0 gradient limits and smaller checkpoint audits

On the RTX 5060 Laptop GPU with PyTorch `2.12.0.dev20260408+cu128`, the 87.5M-parameter DENTEX ViT resumed from the same three-update strict-FP32 checkpoint with fused AdamW. Each mode ran two trials with one warmup and three timed updates. The precision run used batch 32, a 4,500 MiB reserved VRAM budget, a maximum relative gradient error of 5%, and a minimum gradient cosine of 0.995.

| Precision | Median images/s | Peak allocated / reserved VRAM | Worst relative gradient error | Minimum gradient cosine |
| --- | ---: | ---: | ---: | ---: |
| Strict FP32 | 180.3 | 2,386.2 / 2,638 MiB | 0% | 1.000000 |
| TF32 | 247.2 | 2,386.2 / 3,566 MiB | 0.112% | 0.999999 |
| BF16 autocast | 448.7 | 1,998.7 / 2,302 MiB | 1.455% | 0.999898 |
| FP16 autocast + scaler | 411.2 | 1,998.7 / 2,302 MiB | 0.313% | 0.999995 |

All four modes passed the configured gradient limits and BF16 was recommended. Held-out quality was not evaluated in this run. The FP16 ViT run had zero skipped updates. A separate CUDA regression test forced overflow and verified that the timed retry and the gradient-audit retry both restored BatchNorm buffers and replayed the same random draws.

The checkpointing comparison used BF16 autocast at training batch 64, with a 2,750 MiB reserved VRAM budget. Both audit paths used batch 8.

| Checkpointed ViT blocks | Median images/s | Peak allocated / reserved VRAM at batch 64 | Result |
| --- | ---: | ---: | --- |
| Off | 488.0 | 2,752.9 / 3,086 MiB | Over budget |
| All 12 | 395.5 | 1,574.8 / 1,838 MiB | Fits budget and passes gradient and buffer checks at batch 8 |

#### Cloud GPU validation

The Colab and Kaggle notebooks installed the same checksum-verified v0.11.0 wheel as the local RTX 5060 test. The cloud checks used synthetic inputs. On Kaggle, the notebook ran the three checks separately on each device.

| Platform | GPUs tested | PyTorch | Gradient limits | FP16 buffer and RNG rollback | Smaller checkpoint audit |
| --- | --- | --- | --- | --- | --- |
| Colab | 1 × Tesla T4 | `2.14.1+cu130` | Pass | Pass | Pass |
| Kaggle | 2 × Tesla T4 | `2.11.0+cu130` | Pass on both | Pass on both | Pass on both |

The T4 gradient check used a deliberately incorrect FP16 training path. The two Kaggle GPUs were tested individually.

#### Fashion-MNIST and Red Wine Quality across GPUs

We ran the same published v0.11.0 wheel on a CNN using [Fashion-MNIST](https://www.kaggle.com/datasets/zalando-research/fashionmnist) and an MLP using [Red Wine Quality](https://www.kaggle.com/datasets/uciml/red-wine-quality-cortez-et-al-2009). Each runtime verified the same data archives and used the same fixed labeled batches sampled with seed 42. The image batch had 64 examples and the wine batch had 128. Both models used AdamW. The precision and checkpointing comparisons used four trials with two warmup and six timed updates per trial, under a 512 MiB reserved VRAM budget. The precision limits were a minimum per-parameter gradient cosine of 0.95 and a maximum relative L2 error of 10%.

| Runtime | Dataset | Strict FP32 samples/s | Strict FP32 peak allocated / reserved VRAM | Incorrect FP16 gradients rejected | FP16 buffer and RNG rollback | Checkpoint audit at batch 8 |
| --- | --- | ---: | ---: | --- | --- | --- |
| RTX 5060 Laptop GPU | Fashion-MNIST | 27,699.6 | 108.7 / 132 MiB | Pass | Pass, 5 forced skips | Pass |
| RTX 5060 Laptop GPU | Red Wine Quality | 78,307.2 | 65.1 / 66 MiB | Pass | Pass, 5 forced skips | Pass |
| Colab Tesla T4 | Fashion-MNIST | 14,146.2 | 60.9 / 74 MiB | Pass | Pass, 5 forced skips | Pass |
| Colab Tesla T4 | Red Wine Quality | 59,891.1 | 17.4 / 22 MiB | Pass | Pass, 5 forced skips | Pass |
| Kaggle Tesla T4, device 0 | Fashion-MNIST | 12,585.9 | 77.9 / 90 MiB | Pass | Pass, 5 forced skips | Pass |
| Kaggle Tesla T4, device 0 | Red Wine Quality | 69,842.8 | 18.4 / 24 MiB | Pass | Pass, 5 forced skips | Pass |
| Kaggle Tesla T4, device 1 | Fashion-MNIST | 12,578.1 | 77.9 / 90 MiB | Pass | Pass, 5 forced skips | Pass |
| Kaggle Tesla T4, device 1 | Red Wine Quality | 64,235.8 | 18.4 / 24 MiB | Pass | Pass, 5 forced skips | Pass |

The tuner recommended strict FP32 and kept checkpointing off for both datasets on every device. On Fashion-MNIST, FP16 was the timing winner on Kaggle at 14,256.6 and 14,045.2 images/s. Its minimum gradient cosine was −0.404492 on each T4, below the configured limit. The tuner reported TF32 and BF16 unavailable on the T4.

Throughput figures are medians for short training steps. The 5060 ran PyTorch `2.12.0.dev20260408+cu128`, Colab ran `2.14.1+cu130`, and Kaggle ran `2.11.0+cu130`. Software and host differences affect the timing comparison. Held-out quality was not evaluated.

### Batch-size search

On one Windows laptop with an **NVIDIA RTX 5060 Laptop GPU**, both search methods returned the same verified batch in all 16 paired trials. Median times include final verification.

| DENTEX workload | Verified batch | BatchMargin | Doubling then binary |
| --- | ---: | ---: | ---: |
| Shallow CNN, FP32 | 103 | 3.03 s | 9.15 s |
| Shallow CNN, BF16 | 159 | 10.39 s | 41.22 s |
| Encoder-decoder, FP32 | 43 | 3.95 s | 13.98 s |
| Encoder-decoder, BF16 | 71 | 3.88 s | 78.12 s |

These measurements came from the original notebook 07 run on PyTorch `2.12.0.dev20260408+cu128` (CUDA 12.8). The speedups were 3.0× to 4.0× in three configurations. In the encoder-decoder BF16 case, the 20.1× result included two especially expensive over-budget baseline probes at batches 128 and 96.

To reproduce, download `training_data.zip` from the [DENTEX release](https://zenodo.org/records/7812323). Extract the PNGs inside `training_data/quadrant-enumeration-disease/xrays/` directly into `data/dentex-train-full/`. Install NumPy, Pillow, and a Jupyter environment in the same Python environment. Open [notebook 07](07-dentex-doubling-comparison.ipynb) from the repo root and run all cells. Its CSVs appear under `results/`. [Notebook 17](17-dentex-shape-planner.ipynb) uses 48 of these images to verify batch sizes at three resolutions.

### DENTEX decoded image cache

On Windows 11 with an RTX 5060 Laptop GPU and PyTorch `2.12.0.dev20260408+cu128`, we trained a 1.17M-parameter CNN on 50 real [DENTEX validation](https://zenodo.org/records/7812323) PNGs using synthetic labels for timing. Each mode used 256 × 256 inputs, FP32 with TF32 off, batches of eight, and two persistent DataLoader workers. Crop, flip, and brightness augmentation ran online for every mode. GPU prefetching was off, with pinned memory and non-blocking CUDA copies enabled. Each steady-state figure uses four trials, with three warmup and eight timed steps per trial.

| Cache | Limit or matched selection | Images cached | Cache storage | Median images/s | Trial range (images/s) | Mean loader wait per batch |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| BatchMargin | 0 MiB | 0/50 | 0 MiB | 23.6 | 20.4–36.3 | 310.5 ms |
| BatchMargin | 32 MiB | 9/50 | 31.59 MiB RAM | 23.1 | 21.7–35.9 | 305.0 ms |
| BatchMargin | 256 MiB | 50/50 | 180.23 MiB RAM | 188.4 | 174.7–197.6 | 11.7 ms |
| MONAI 1.6.2 | 32 MiB | 9/50 | 31.59 MiB RAM | 21.9 | 21.0–23.1 | 346.5 ms |
| MONAI 1.6.2 | 256 MiB | 50/50 | 180.23 MiB RAM | 185.8 | 179.4–197.3 | 3.6 ms |
| Joblib 1.6.0 | 32 MiB | 9/50 | 31.59 MiB disk | 22.4 | 21.3–35.3 | 312.0 ms |
| Joblib 1.6.0 | 256 MiB | 50/50 | 180.25 MiB disk | 187.7 | 179.5–193.1 | 18.9 ms |

The full BatchMargin cache took 6.1 seconds to build and raised steady-state throughput 8.0×. The partial cache had overlapping throughput ranges with the uncached baseline. MONAI cached the same selected images as shared CPU tensors. Joblib memory-mapped those images from disk, with OS page-cache residency outside the storage measurement. All three full-cache trial ranges overlapped. Cache storage excludes temporary buffers, DataLoader queues, and the rest of the training process. Augmented pixels matched across modes on eight checked sample indices.

In a separate uncached DENTEX prefetch benchmark with the same model and loader settings, median throughput was 20.44 images/s with GPU prefetch off and 20.80 images/s with it on. The trial ranges overlapped. A follow-up profile measured 63–64 ms per image for PNG decoding and less than 0.6 ms per batch for GPU transfer.

### Reusable GPU buffers

Six paired trials per workload compared the current prefetcher with two reusable slots on the RTX 5060. Both modes used the same FP32 training steps and pinned batches. The 512 × 512 test used synthetic pre-pinned inputs at batch 16. Cached DENTEX used two DataLoader workers, online augmentation, 256 × 256 inputs, and batch 8.

| Workload | Median images/s, current → reusable | Peak allocated, current → reusable | Peak reserved, current → reusable |
| --- | ---: | ---: | ---: |
| 512 × 512 transfer test | 2,127.3 → 2,117.4 | 329.2 → 376.6 MiB | 526 → 468 MiB |
| Cached DENTEX | 182.0 → 182.9 | 790.0 → 791.5 MiB | 866 → 866 MiB |

Reuse removed two allocator calls per training step in both workloads. Throughput ranges overlapped. The reusable slots increased peak live allocation in the transfer test while lowering the allocator's peak reservation.

### Shape-aware batching and verified tails

On the RTX 5060, six rounds used the same 96 augmented DENTEX samples at 128, 192, and 256 pixels per side. The shape plans used batches of 16, 16, and 10. The padded mode added one masked dummy row to the two-image 256 × 256 tail. Three rows was the smallest padded size that fit and measured 584 MiB reserved in both isolated probes.

| Batching | Median real images/s | Padding waste | Peak allocated / reserved VRAM |
| --- | ---: | ---: | ---: |
| Fixed, batch 10 | 193.6 | 38.7% | 821 / 1,168 MiB |
| Shape-aware, unpadded | 287.8 | 0% | 2,268 / 3,624 MiB |
| Shape-aware, masked tail padding | 307.3 | 1.7% | 821 / 1,494 MiB |

Padding waste includes the spatial padding and the pixels processed for dummy rows. The isolated tail measurement and full-epoch peaks are separate measurements.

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
