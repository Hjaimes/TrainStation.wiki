# VRAM Optimization

Running out of VRAM is the most common obstacle in model training. TrainStation offers several techniques to reduce VRAM usage, each with different trade-offs.

## Quick Reference

| Technique | Config Field | VRAM Savings | Quality Impact | Speed Impact |
|-----------|-------------|--------------|----------------|--------------|
| Gradient checkpointing | `model.gradient_checkpointing` | ~30-50% | None | ~20% slower |
| FP8 quantization | `model.quantization: "fp8"` | ~40-50% | Minimal | Slight slowdown |
| NF4 quantization | `model.quantization: "nf4"` | ~60-70% | Moderate | Slight slowdown |
| Block swap | `model.block_swap_count` | Varies (per block) | None | Slower (CPU↔GPU transfers) |
| Fused backward | `training.fused_backward` | ~25-40% | None | Negligible |
| Activation offloading | `model.activation_offloading` | ~10-20% | None | Slower |
| Stochastic rounding | `training.stochastic_rounding` | Indirect | None | Negligible |
| Mixed precision (bf16) | `training.mixed_precision` | ~50% vs fp32 | None | Faster |

## How Much VRAM Do I Need?

| VRAM | What You Can Do |
|------|----------------|
| **8 GB** | LoRA on smaller models (Wan 1.3B, SDXL) with FP8 + block swap + fused backward |
| **12 GB** | LoRA on most models with FP8 quantization |
| **24 GB** | Comfortable LoRA on any model. Full fine-tune on smaller models. |
| **48 GB+** | Full fine-tune on larger models. Multiple experiments. |

## Techniques

### Gradient Checkpointing

**What it does:** Instead of storing all intermediate activations during the forward pass (needed for the backward pass), it discards them and recomputes them on-the-fly during backward. This trades compute for memory.

**Config:** `model.gradient_checkpointing: true` (on by default)

**Trade-off:** ~20% slower training, but saves 30-50% activation VRAM. Almost always worth it. The quality impact is zero - the gradients are mathematically identical.

### Quantization

**What it does:** Compresses model weights from 16-bit to 8-bit or 4-bit, reducing the memory needed to store the base model.

**Config:** `model.quantization`

| Type | Bits | VRAM Savings | Quality | Notes |
|------|------|--------------|---------|-------|
| `null` | 16 | Baseline | Best | No quantization |
| `"fp8"` | 8 | ~40-50% | Very good | **Recommended.** Best quality-to-savings ratio |
| `"fp8_scaled"` | 8 | ~40-50% | Slightly better than fp8 | Per-tensor scaling factors |
| `"int8"` | 8 | ~40-50% | Good | Via bitsandbytes |
| `"nf4"` | 4 | ~60-70% | Moderate | Maximum savings, more quality loss. Via bitsandbytes |

**When to use:** When your model doesn't fit in VRAM at full precision. FP8 is the go-to first choice - it provides significant savings with minimal quality degradation.

### Block Swap

**What it does:** Offloads transformer blocks to CPU RAM during forward/backward passes. Only the blocks currently being computed reside on the GPU; the rest are on CPU.

**Config:** `model.block_swap_count: N`

Each block offloaded saves VRAM proportional to the block size (varies by architecture, but typically 200-500 MB per block). The cost is CPU↔GPU transfer time per step.

**Typical values:**
- 2-4: Moderate savings, minimal slowdown
- 4-8: Significant savings, noticeable slowdown
- 8+: Maximum savings for tight VRAM budgets

**When to use:** When quantization alone isn't enough. Block swap is especially useful for large video models (Wan 14B, HunyuanVideo) on 8-12 GB cards.

### Fused Backward Pass

**What it does:** Normally, PyTorch computes all gradients during backward, stores them, then the optimizer steps through all parameters. Fused backward instead steps the optimizer for each parameter immediately as its gradient is computed. This means you never store all gradients simultaneously.

**Config:** `training.fused_backward: true`

**Savings:** ~25-40% of gradient VRAM, which can be substantial for large models.

**Limitations:**
- Single-GPU only (not compatible with DDP/FSDP)
- Not all optimizers support it (AdamW, AdamW Advanced, and adamw8bit do)

### Activation Offloading

**What it does:** When gradient checkpointing recomputes activations during backward, activation offloading moves the stored checkpoints to CPU RAM between uses, freeing GPU memory.

**Config:** `model.activation_offloading: true`

**Trade-off:** Adds CPU↔GPU transfer overhead on top of the recomputation cost. Use this as a last resort when other techniques aren't enough.

### Stochastic Rounding

**What it does:** When optimizer states or parameters are in BF16, small updates get rounded to zero due to limited precision. Stochastic rounding probabilistically rounds to the nearest representable value, preserving small updates over time.

**Config:** `training.stochastic_rounding: true` (training loop level) or `optimizer_kwargs.stochastic_rounding: true` (AdamW Advanced)

This doesn't directly save VRAM, but it enables effective training in lower precision (BF16 states instead of FP32 states), which does.

### Mixed Precision

**What it does:** Performs computations in 16-bit (BF16 or FP16) instead of 32-bit. This halves the memory for activations and speeds up computation on modern GPUs.

**Config:** `training.mixed_precision: "bf16"` (default)

BF16 is recommended over FP16 - it has the same memory footprint but better numerical stability (wider exponent range). FP16 can cause NaN issues during training.

## Recommended Combos by VRAM Tier

### 8 GB (RTX 3060, 4060, etc.)

```yaml
model:
  quantization: "fp8"
  gradient_checkpointing: true
  block_swap_count: 6
training:
  batch_size: 1
  fused_backward: true
  mixed_precision: bf16
```

At 8 GB you'll likely be limited to smaller models or image-only architectures. Video training may require NF4 quantization and aggressive block swapping.

### 12 GB (RTX 3060 12GB, 4070, etc.)

```yaml
model:
  quantization: "fp8"
  gradient_checkpointing: true
training:
  batch_size: 1
  fused_backward: true
  mixed_precision: bf16
```

12 GB is the sweet spot for LoRA training. FP8 quantization gets most models to fit comfortably. Block swap usually isn't needed but is available if a particular architecture is tight.

### 24 GB (RTX 3090, 4090, A5000, etc.)

```yaml
model:
  gradient_checkpointing: true
training:
  batch_size: 1
  mixed_precision: bf16
```

24 GB is usually enough for LoRA without any quantization. You might want FP8 for the largest models (Wan 14B with video) or to fit a larger batch size. Full fine-tuning of smaller models is possible here.

### 48 GB+ (A6000, A100, etc.)

Most configurations will work without optimization. Consider `batch_size: 2-4` for faster convergence, and `gradient_checkpointing: true` is still recommended to leave headroom.

## Stacking Techniques

These techniques combine additively - you can stack multiple:

1. **Always on:** gradient checkpointing + mixed precision BF16
2. **First step:** Add FP8 quantization
3. **Second step:** Add fused backward pass
4. **Third step:** Add block swap (start with 2-4, increase as needed)
5. **Last resort:** Add activation offloading and/or switch to NF4

Each step gives you more headroom. Monitor VRAM usage in the training UI to see how close you are to the limit.