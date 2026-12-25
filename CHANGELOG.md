# Changelog

## 0.29.0 · 2026-12-25

### Added

- `LossAccumulationConfig(skip_final_block_rows=True)` lets the joint tuner skip ignored rows after final attention. Supply `LossAccumulationRun.final_block_head`, enable `skip_ignored` and set a positive chunk size. The callback must preserve full attention context.
- The tuner checks peak reserved VRAM on every trial and compares loss, gradients and optimizer updates against full logits before recommending a candidate.

### Benchmarks

- On the RTX 5060 Laptop GPU, the 37.8M BF16 Transformer with 75% ignored targets gained 9.8% median paired throughput over precomputed skip-ignored loss. Peak allocated / reserved VRAM fell from 1,396 / 1,480 MiB to 1,252 / 1,324 MiB. At 90% ignored, the gain was 15.4%.

## 0.28.0 · 2026-12-24

### Added

- `offloaded_adamw()` stores selected FP32 AdamW moments in pinned host memory and stages one tensor at a time for fused CUDA updates.
- `tune_adamw_state_offload()` recommends offload only when fused AdamW exceeds the VRAM cap, offload fits every trial, and identical-gradient replay matches parameters, moments and step counters exactly.

### Benchmarks

- On the RTX 5060 Laptop GPU, the BF16 320 × 320 DENTEX ViT at 2 × 32 exceeded the 2,900 MiB cap with fused AdamW. Offloading 12 tensors reached 272.9 images/s at 2,886 MiB peak reserved with 216 MiB of pinned optimizer RAM. Two replayed updates matched fused AdamW bit for bit.

## 0.27.0 · 2026-12-22

### Added

- `PackedImageCache` stores decoded image pixels in reusable SSD shards. Each DataLoader worker maps shards on demand and evicts old mappings at its configured limit. Augmentation can still run online.
- `tune_packed_image_cache()` compares shard sizes and mapping limits, then picks the fastest median image throughput that fits the sampled process-tree RAM budget in every trial. Install the optional `image-tuning` extra for RAM sampling.

### Benchmarks

- On the RTX 5060 Laptop GPU, 128 MiB shards with four mappings per worker reached 169.9 images/s on the 512-image DENTEX CNN workload, a 24.9% median paired gain over Joblib. All 512 augmented images and four AdamW updates matched the PNG path bit for bit.

## 0.26.0 · 2026-12-21

### Added

- `LossAccumulationConfig(precompute_gradients=True)` reuses chunk logits to compute first-order gradients during the forward pass. It requires a chunk size and a bias-free `linear_head` callback, and can be combined with `skip_ignored=True`. Recommendations still require all timing trials to fit the VRAM cap and pass loss, gradient, and optimizer-update checks against full logits.

### Benchmarks

- On the RTX 5060 Laptop GPU, precomputation improved median paired throughput versus chunked recomputation by 18.1% at 0% ignored targets and 7.9% at 75% on a 37.8M BF16 Transformer. Full logits remained fastest at 0% under the 3,000 MiB cap. At 75%, the joint tuner selected precomputation with skip-ignored chunking and passed all numerical checks.

## 0.25.0 · 2026-12-20

### Added

- `tune_length_microbatching()` compares dynamic padding with length-grouped exact, 16-token, and 32-token padding for causal training, then selects the fastest fit that passes loss, gradient, and update audits.
- `length_microbatch_step()` applies a selected padding configuration while preserving the effective batch and supervised-token weighting.

### Benchmarks

- On an RTX 5060 Laptop GPU, length grouping on the 37.8M BF16 Transformer beat ordinary dynamic padding by 8.4% across paired trials at 3,000 MiB (round to 16) and 12.3% at 1,600 MiB (round to 32). All tested modes fit and passed the loss, gradient, and optimizer-update audits.

## 0.24.0 · 2026-12-20

### Added

- `LossAccumulationConfig(skip_ignored=True)` adds an opt-in candidate that skips vocabulary projection for ignored targets. The joint tuner still selects the fastest configuration that fits the VRAM cap and passes the loss, gradient, and update checks.

### Benchmarks

- On the RTX 5060 Laptop GPU, skipping ignored targets reached 155,636, 232,815, and 333,347 token slots/s at 50%, 75%, and 90% masking on the 37.8M Transformer. All modes fit the 3,000 MiB cap and passed the loss, gradient, and optimizer-update audits. Full logits remained fastest at 0% masking.

## 0.23.0 · 2026-12-18

### Added

- `BackgroundCheckpointWriter` captures a byte-capped CPU snapshot and writes one `torch.save` checkpoint at a time in the background. Completed files replace the destination atomically, and context exit waits for the final write.

### Benchmarks

- On the RTX 5060 Laptop GPU, the background writer reduced median total time from 19.91 to 15.67 seconds when saving the BF16 DENTEX ViT every 20 updates. At 100 updates it cut the synchronous save stall from 1.354 to 0.232 seconds. PyTorch async had the fastest median total time at that interval.
- The final checkpoint from every mode restored model, fused AdamW, and RNG state exactly at both intervals. The next update matched uninterrupted training bit for bit.

## 0.22.0 · 2026-12-18

### Added

- `cache_frozen_features()` precomputes features and aligned targets for head-only training, with CPU storage by default, optional CUDA storage, and a byte cap on the cached tensors.

### Benchmarks

- Frozen 320 × 320 DENTEX ViT on an RTX 5060 Laptop GPU. Ten epochs took 8.18 seconds online, 2.05 seconds with a pinned CPU feature cache, and 1.85 seconds with a GPU feature cache, including cache construction. Both caches matched the sampled head updates, final head weights, and held-out macro AP.

## 0.21.0 · 2026-12-17

### Added

- `tune_attention_backend()` optionally recommends cuDNN SDPA after paired throughput, VRAM, and held-out macro AP checks. It reports gradient and optimizer-update mismatches separately.
- `attention_backend()` applies the selected attention backend for a training scope.

### Benchmarks

- On an RTX 5060 Laptop GPU, plain cuDNN won all four paired DENTEX ViT runs at 320 px with BF16 and 2 × 32 images per update. It reached 318.4 images/s and 2,982 MiB peak reserved under a 3,000 MiB cap. The paired speed gain over default attention with selective checkpointing was 7.0%.
- After 80 updates on each of five matched seeds, the held-out macro AP difference had a paired 95% interval of −0.045 to +0.043 percentage points. The separate same-state replay flagged 22 of 152 weight-update tensors at update 52.

## 0.20.0 · 2026-12-17

### Added

- `tune_loss_accumulation()` compares loss chunk sizes and gradient accumulation splits at a fixed effective token count. It picks the fastest candidate that fits the VRAM cap and passes same-batch loss, gradient, and optimizer-update checks.
- `accumulated_cross_entropy_step()` applies a selected configuration and weights each microbatch by its valid-token count.

### Benchmarks

- On an RTX 5060 Laptop GPU at 16,384 tokens per update under a 3,000 MiB cap, the joint tuner selected four full-logit microbatches at 104,096 tokens/s and 2,484 MiB peak reserved. The 1,024-token chunk with two microbatches used 1,540 MiB peak reserved at 84,813 tokens/s. All setups passed the loss, gradient, and update checks.

## 0.19.0 · 2026-12-16

### Added

- `chunked_linear_cross_entropy()` computes bias-free linear cross-entropy in token chunks and recomputes logits during backward.
- `tune_chunked_cross_entropy()` keeps standard loss when it fits the VRAM cap. Otherwise, it picks the fastest fitting chunk that passes a same-batch loss, gradient, and optimizer-update audit.

### Benchmarks

- On an RTX 5060 Laptop GPU, the public tuner selected 1,024-token chunks at 80,647 tokens/s and 1,266 MiB peak reserved when the full-logit loss ran out of memory under a 1,800 MiB cap. The loss matched, with 0.37% global relative gradient error and 0.27% weight-update error.
- In a separate 3,000 MiB capacity sweep, 256-token chunks fit 63,488 tokens per update, compared with 5,120 for the full-logit loss. Agreement was audited at 4,096 tokens.

## 0.18.0 · 2026-12-16

### Added

- `tune_cuda_graph()` compares captured training with eager execution using paired measurements, a CUDA allocator cap, and a final training-state audit.
- `cuda_graph_step()` captures eligible full batches and runs short batches eagerly. It reports capture costs through the tuner, including the estimated number of updates needed to break even.

### Benchmarks

- On an RTX 5060 Laptop GPU, the six-pair prototype measured 8.79× median paired speedup on the Red Wine Quality MLP and 2.99× on the Fashion-MNIST CNN. Model weights, buffers, and AdamW state matched bit for bit in all 12 pairs.
- The public tuner also recommended replay for both workloads. Its graph trials peaked at 134 MiB reserved on Red Wine and 318 MiB on Fashion-MNIST under the 768 and 1,536 MiB caps, respectively.

## 0.17.0 · 2026-12-15

### Added

- `resident_batches()` keeps dense CPU tensors resident on a selected CUDA device under a native PyTorch allocator cap and gathers shuffled batches by index.
- `tune_resident_batches()` checks matched updates and recommends residency only when complete paired trials beat a tuned pinned loader by the required margin and stay within the VRAM budget. It reports bulk upload time and per-pair break-even.

### Benchmarks

- On the RTX 5060 Laptop GPU, prototype GPU residency was 13.1% faster on Fashion-MNIST and 6.1% faster on Red Wine Quality by median paired comparison with the tuned pinned loader. It won four of six pairs in each follow-up and matched weights, buffers, and AdamW state.
- The public tuner rerun on Red Wine measured an 8.1% median paired gain, with both modes at 66 MiB peak reserved under a 96 MiB budget. Four of six pairs cleared the 5% speed gate, and the update audit passed.

## 0.16.0 · 2026-12-15

### Added

- `diagnose_tail_padding()` traces CUDA batches to identify the first shape that exceeds a reserved VRAM budget or runs out of memory. It uses the existing verifier for a planned short tail, reports the selected masked padding, and shows whether the full replay stayed within budget.
- `verify_tail_padding()` accepts `require_padding=True` when the original short batch has already failed in context.

### Benchmarks

- On the RTX 5060 Laptop GPU, the DENTEX CNN trace identified the two-image 256 × 256 tail at batch 6. Adding one masked row let the full replay fit, reducing peak reserved VRAM from 3,502 to 1,208 MiB for that run.

## 0.15.0 · 2026-12-15

### Added

- Run the precision tuner on a custom workload with `batchmargin precision`. The CLI supports versioned JSON, gradient limits and held-out gate settings.
- Choose the paired seed count and set `quality_rule="equivalence"` to use the previous two-sided margin.

### Changed

- The default precision gate uses a one-sided 95% lower bound against the allowed quality drop, so a clear held-out improvement can pass.
- Faster eligible modes are checked in speed order. The tuner reuses strict FP32 scores and reports each attempted quality check.

### Fixed

- Precision benchmarks restore PyTorch backend flags when a trial fails, including when CUDA runs out of memory during synchronization.

### Benchmarks

- The matched five-seed RTX 5060 Laptop GPU DENTEX ViT rerun reproduced all original macro AP scores at update 90. BF16 and FP16 cleared the 1 percentage point margin under both rules. BF16 remained the recommendation with the original speed ranking.

## 0.14.0 · 2026-12-15

### Added

- `tune_adamw8bit()` compares PyTorch fused AdamW with bitsandbytes AdamW8bit through the optional `8bit` extra. It reports throughput, peak allocated and reserved VRAM, and GPU optimizer-state storage.
- An 8-bit recommendation requires fused to exceed the reserved VRAM budget, AdamW8bit to fit with quantized CUDA state, and a five-seed held-out macro AP comparison with equal update counts and a paired 95% interval within ±1 percentage point.
- Pass `hybrid=True` to try 8-bit optimizer state for the twelve largest eligible tensors and fused AdamW for the rest. The hybrid is tried before full 8-bit and must pass the same VRAM and held-out macro AP gates. The recommendation can recreate its optimizer policy.

### Benchmarks

- On an RTX 5060 Laptop GPU, 8-bit AdamW cut optimizer-state storage by 74.5% and reserved VRAM by 580 MiB on the 320 × 320 BF16 DENTEX ViT. It was 7.7% slower in paired trials. A separate held-out comparison met the AP margin at update 80.
- In longer paired trials, the twelve-tensor hybrid used 2,834 MiB reserved under the 3,000 MiB cap and ran 1.9% slower than fused AdamW by median paired difference. Its paired held-out macro AP interval was −0.16 to +0.42 percentage points at update 80.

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
