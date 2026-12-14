# Changelog

## 0.13.0 · 2026-12-14

### Added

- `tune_checkpointing()` accepts opt-in `selective_ops` for named candidates. PyTorch saves the specified operation outputs and can recompute the remaining operations inside the selected blocks.
- `checkpoint_blocks()` accepts `save_ops` so training code can apply the recommended selective policy. The tuner still requires every timing trial to fit the reserved VRAM budget and requires the gradient and registered-buffer audit to pass.

### Benchmarks

- On an RTX 5060 Laptop GPU, selective 2 × 32 was 3.2% faster in paired trials than plain 4 × 16 on the 320 × 320 DENTEX ViT, with overlapping timing ranges. A separate five-seed held-out test met the ±1 percentage point macro AP margin at update 80.

## 0.12.0 · 2026-12-13

### Added

- `plan_accumulation()` selects a microbatch at a fixed effective batch size under a peak reserved VRAM budget. It verifies gradients and registered buffers against an unsplit batch and supports uneven final microbatches and custom loss normalization.
- The default mode compares throughput across supplied sizes. The opt-in `verified_fit` mode stops at the first fitting split that passes the audit.

### Performance

- Accumulation probes stop early when setup, forward, backward, or the optimizer update exceeds the reserved VRAM budget.
- Verified-fit mode can compare reference gradients on CUDA for models without buffers or custom extra state. It falls back to CPU gradient storage if the CUDA comparison runs out of memory.

## 0.11.0 · 2026-12-13

### Added

- `tune_precision()` accepts optional `min_gradient_cosine` and `max_relative_gradient_error` limits against strict FP32. The report identifies the fastest mode within the VRAM budget and the fastest mode that also passed the gradient check.
- `tune_checkpointing()` accepts a separate `make_audit_run` factory so a smaller batch can verify gradient and buffer agreement while the original batch is used for timing and VRAM checks.

### Fixed

- FP16 overflow retries restore registered model buffers and the default Python, PyTorch CPU, and selected CUDA device random states. The same rollback applies during the gradient audit.

## 0.10.1 · 2026-12-13

### Fixed

- Copies of checkpointed models use their own parameters for forward and backward passes.
- The AdamW tuner rejects a candidate whose training-path check finds non-finite parameters or optimizer state. Finite numerical drift still appears as a warning.
- Preflight starts the one-batch diagnostic within the configured cap and retries smaller batches with fresh training state on CUDA out-of-memory errors when the workload supports resizing. The report lists attempted batch sizes.
- The one-batch diagnostic releases its references to previous gradients before the next forward pass.
- Preflight clears the batch recommendation when every loader configuration fails. Python and the CLI now report the same failure reason.

## [0.10.0](https://github.com/prasadanand412/batchmargin/releases/tag/v0.10.0) · 2026-12-12

### Added

- Opt-in `tune_precision()` compares strict FP32, TF32, BF16 autocast, and FP16 autocast. It selects the fastest eligible mode under a peak reserved VRAM budget and reports gradient drift and skipped updates.
- Optional five-seed held-out check verifies that the paired 95% interval fits within the quality margin. With no check, the report says “quality not evaluated.” If the check fails or is inconclusive, the tuner keeps strict FP32 when it qualifies.
- `precision_settings()` applies the selected mode’s PyTorch precision flags and restores the original values on exit.

### Performance

- The one-batch check batches non-finite gradient checks into one read per GPU per step.
- Gradient audits avoid a duplicate copy of CPU candidate gradients.
- Unshuffled shape batches are generated on demand.

### Verification

- All 106 tests passed against the wheel in a fresh Python 3.12 environment.
- On the RTX 5060, the installed tuner selected BF16 at 453.8 images/s and 2,302 MiB peak reserved VRAM under a 2,500 MiB budget. The held-out macro AP difference had a paired 95% interval of −0.86 to +0.27 percentage points. A deliberate five-point drop triggered the strict FP32 fallback.

[PyPI release](https://pypi.org/project/batchmargin/0.10.0/) · [Changes since v0.9.0](https://github.com/prasadanand412/batchmargin/compare/v0.9.0...v0.10.0)
