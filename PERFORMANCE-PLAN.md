# BatchMargin performance plan for December 11, 2026

## Where to start

Prototype a byte-budgeted cache for the output of **deterministic image preprocessing**. Start with the 32 MiB DENTEX case. Keep random crop, flip, and brightness augmentation online. If time permits, run the AdamW comparison next. The remaining items are experiments for later.

| RTX 5060 DENTEX baseline | Images cached | Median images/s | Mean loader wait |
| --- | ---: | ---: | ---: |
| Cache off | 0/50 | 23.6 | 310.5 ms/batch |
| 32 MiB budget | 9/50 | 23.1 | 305.0 ms/batch |
| 256 MiB budget | 50/50 | 188.4 | 11.7 ms/batch |

The full cache held 180.23 MiB of pixels. The original profile measured 63–64 ms per image for PNG decoding and less than 0.6 ms per batch for CPU-to-GPU transfer. The 32 MiB result makes cache coverage the first hypothesis to test.

## Experiments

| Order | Feature | What would actually change during training | How to judge it |
| ---: | --- | --- | --- |
| 1 | **Cache after deterministic preprocessing** | Let users cache pixels after a fixed resize or other deterministic step. Keep the shorter representation in shared RAM so more images can fit. Optionally compare input-order selection with a policy that favors expensive-to-decode, frequently used images per byte. | Test 0, 32, and 256 MiB with the same deterministic preprocessing in every mode. Verify exact cached and uncached outputs after applying the same random seeds. Record images/s, loader wait, hit rate, cache bytes, and build time. Compare mean saved time per epoch with the one-time build cost. |
| 2 | **Optimizer speed and memory chooser** | Try PyTorch's plain, foreach, and fused AdamW implementations on disposable state. Give the user one optimizer setting to change based on the training throughput and VRAM that actually result. | Use identical starting weights, data, learning rate, and effective batch. Check parameter and optimizer-state updates within tolerance after one step and several steps. Report step time, end-to-end images/s, peak allocated VRAM, and peak reserved VRAM. |
| 3 | **Budgeted reusable GPU transfer buffers** | Reuse two GPU input buffers for fixed-shape batches instead of allocating fresh destination tensors for every copy. Use CUDA events to keep each slot alive until training has finished with it. | Compare ordinary pinned copies, the v0.7.0 prefetcher, and reusable buffers. Use the transfer-heavy workload first, then the real cached CNN. Measure throughput, peak allocated and reserved VRAM, and allocator traffic. Preserve training updates and verify early exit and a short final batch. |
| 4 | **Shape-aware sampler driven by measured limits** | Batch inputs with similar dimensions and apply the batch limit already verified for each shape. This can reduce padding work and prevent an expensive shape from blowing the VRAM budget. | Benchmark variable-length or variable-resolution inputs. Measure real examples and useful tokens or pixels per second, padding, and peak VRAM. Verify coverage, shuffle behavior, and weighting when the effective batch size changes. |
| 5 | **Checkpoint placement measured against a VRAM target** | Test a few user-selected model blocks with activation checkpointing, which saves VRAM by re-running some computations during the backward pass. Select a measured option that fits the requested memory budget. | Report saved VRAM and step-time cost for each placement. Use the gradient audit to verify updates, and let the user choose the option that fits their speed and memory goals. |

MONAI already caches deterministic transforms, PyTorch already supplies optimizer variants and checkpointing, and Hugging Face already groups similar lengths. BatchMargin's opportunity is to measure these choices under a byte limit and check their effect on real throughput, memory, and training correctness.

[MONAI CacheDataset](https://monai.readthedocs.io/en/latest/data.html#cachedataset) · [PyTorch AdamW](https://docs.pytorch.org/docs/stable/generated/torch.optim.AdamW.html) · [PyTorch CUDA streams](https://docs.pytorch.org/docs/main/notes/cuda.html#cuda-streams) · [Hugging Face length grouping](https://huggingface.co/docs/transformers/main/en/trainer_recipes) · [PyTorch activation checkpointing](https://docs.pytorch.org/docs/stable/checkpoint.html)

## Benchmark rules

- Use the same RTX 5060, training loop, precision, samples and augmentation seeds on both sides of an A/B test. Test the existing settings first. Use fresh model and optimizer state for each trial and rotate trial order.
- Record end-to-end throughput and observed trial ranges. Report peak allocated VRAM for live PyTorch tensors separately from peak reserved VRAM for the allocator's pool. Record the CPU cache footprint separately.
- Compare only equivalent preprocessing within each cache/no-cache pair. If a fixed resize changes what reaches the model, measure the quality impact separately before recommending that pipeline.
- Keep a prototype opt-in. For a performance claim, show a repeatable speed gain or a meaningful memory reduction with its throughput cost. Save raw trials and verify outputs or parameter updates before reporting a win.

[Existing DENTEX results](README.md#dentex-decoded-image-cache)
