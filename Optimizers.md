# Optimizers

TrainStation includes 10 built-in optimizers plus support for any PyTorch-compatible optimizer via dotted-path import.

## Quick Reference

| Optimizer | Type | Best For | Extra Install | VRAM Usage |
|-----------|------|----------|---------------|------------|
| `adamw` | Built-in | General purpose | No | High (fp32 states) |
| `adamw8bit` | bitsandbytes | **Default recommendation** | `bitsandbytes` | Medium (8-bit states) |
| `adamw_advanced` | Built-in | Power users wanting fine-grained control | No | Medium - High |
| `adam` | Built-in | General (without decoupled WD) | No | High |
| `sgd` | Built-in | Simple, when Adam isn't needed | No | Low |
| `adafactor` | Built-in | Large models, memory-constrained | No | Low |
| `prodigy` | External | When you don't want to tune LR | `prodigyopt` | High |
| `lion` | External | Efficient alternative to Adam | `lion-pytorch` | Medium |
| `came` | External | Large models | `came-pytorch` | Medium |
| `schedule_free_adamw` | External | Removing the scheduler variable | `schedulefree` | High |

## Optimizer Details

### `adamw`

Standard AdamW (Adam with decoupled weight decay). The baseline optimizer. Uses full fp32 optimizer states, so it consumes ~2× the model size in VRAM for states. Reliable and well-understood.

**Typical config:**
```yaml
optimizer:
  optimizer_type: adamw
  learning_rate: 1.0e-4
  weight_decay: 0.01
```

### `adamw8bit`

8-bit quantized AdamW via bitsandbytes. Same algorithm as AdamW but stores optimizer states in 8-bit, cutting state VRAM roughly in half. Minimal quality difference from full AdamW. **This is the recommended default for most users.**

Requires: `pip install bitsandbytes`

**Typical config:**
```yaml
optimizer:
  optimizer_type: adamw8bit
  learning_rate: 1.0e-4
  weight_decay: 1.0e-4
```

### `adamw_advanced`

A custom AdamW implementation with 10 toggleable advanced features. All features are off by default, making it behave identically to standard AdamW. Enable features individually via `optimizer_kwargs`. See the [AdamW Advanced deep-dive](#adamw-advanced-deep-dive) below.

### `adafactor`

Google's Adafactor optimizer. Uses factored second-moment estimation to dramatically reduce memory usage - especially beneficial for very large models. The learning rate behavior differs from Adam-family optimizers; it often works best with its built-in LR scaling.

**Typical config:**
```yaml
optimizer:
  optimizer_type: adafactor
  learning_rate: 1.0e-4
```

### `prodigy`

Prodigy is a learning-rate-free optimizer that automatically determines the optimal learning rate during training. Set the initial LR to `1.0` and let it adapt. Good when you don't want to do LR sweeps, but can be unpredictable with some training setups.

Requires: `pip install prodigyopt`

**Typical config:**
```yaml
optimizer:
  optimizer_type: prodigy
  learning_rate: 1.0
  weight_decay: 0.01
```

> **Warning:** Prodigy can cause weight explosion with shared parameter setups (like DRFT shared steering vectors) because amplified gradient signals trigger a feedback loop. Use fixed-LR optimizers for such cases.

### `lion`

LION (EvoLved Sign Momentum) uses only the sign of the gradient momentum for updates. Uses less memory than Adam (no second moment) and can converge faster for some tasks, but is more sensitive to learning rate and weight decay choices.

Requires: `pip install lion-pytorch`

**Typical config:**
```yaml
optimizer:
  optimizer_type: lion
  learning_rate: 3.0e-5
  weight_decay: 0.1
```

Note: LION typically needs a lower learning rate (~3-10× lower) and higher weight decay than Adam.

### `came`

CAME (Confidence-guided Adaptive Memory Efficient) optimizer. A memory-efficient alternative designed for large-scale training. Adds a confidence-guided mechanism to Adafactor.

Requires: `pip install came-pytorch`

### `schedule_free_adamw`

Schedule-Free AdamW from Meta. Eliminates the need for a learning rate scheduler by building the schedule implicitly into the optimizer state. The training LR stays constant but the effective behavior is similar to cosine decay.

Requires: `pip install schedulefree`

**Typical config:**
```yaml
optimizer:
  optimizer_type: schedule_free_adamw
  learning_rate: 1.0e-4
  scheduler_type: constant  # no scheduler needed
```

### Custom Optimizers

You can use any PyTorch-compatible optimizer by specifying its full dotted import path:

```yaml
optimizer:
  optimizer_type: "my_package.optimizers.MyCustomOptimizer"
  optimizer_kwargs:
    custom_arg: value
```

---

## AdamW Advanced Deep-Dive

AdamW Advanced is a custom optimizer with 10 toggleable features, inspired by OneTrainer's AdamW_Adv. All features default to off, giving standard AdamW behavior. Enable what you need via `optimizer_kwargs`.

### Feature Quick Reference

| Feature | Kwarg | Default | Description |
|---------|-------|---------|-------------|
| Bias correction | `use_bias_correction` | `true` | Standard Adam bias correction |
| Cautious weight decay | `cautious_wd` | `false` | Only apply WD where param & update signs agree |
| Cautious masking | `cautious_mask` | `false` | Zero momentum where it contradicts the gradient |
| GRAMS | `grams_moment` | `false` | `sign(grad) × |momentum|` direction-magnitude decoupling |
| OrthoGrad | `orthogonal_gradient` | `false` | Project gradient orthogonal to parameters |
| atan2 update | `use_atan2` | `false` | Scale-invariant bounded update rule |
| AdEMAMix | `use_ademamix` | `false` | Dual-momentum with slow EMA |
| SMMF | `nnmf_factor` | `false` | Rank-1 factorize optimizer states |
| Kourkoutas-β | `kourkoutas_beta` | `false` | Layer-wise adaptive β₂ |
| Stochastic rounding | `stochastic_rounding` | `false` | BF16-safe stochastic rounding |

### Feature Details

#### AdEMAMix (`use_ademamix`)

Adds a second, slow-moving exponential moving average of the momentum. The slow EMA (`beta3_ema`, default 0.9999) provides long-term memory that stabilizes training, especially in noisy or small-batch settings. The `ademamix_alpha` (default 5.0) controls how much the slow momentum contributes.

**When to use:** Long training runs, small batch sizes, or when you see training instability with standard AdamW. Particularly effective with shared parameters (like shared steering vectors) where gradients accumulate from multiple sources.

```yaml
optimizer_kwargs:
  use_ademamix: true
  beta3_ema: 0.9999
  ademamix_alpha: 5.0
```

#### Cautious Masking (`cautious_mask`)

Zeroes out momentum components where the momentum direction contradicts the current gradient. This prevents the optimizer from "overshooting" when the gradient direction has recently changed. The mask is normalized to preserve the overall update magnitude.

**When to use:** When training oscillates or when loss spikes occur.

> **Note:** Incompatible with GRAMS. If both are set, cautious masking is automatically disabled.

#### Cautious Weight Decay (`cautious_wd`)

Standard weight decay pushes all parameters toward zero. Cautious weight decay only applies decay where the parameter sign and the update direction agree - it won't push a positive parameter toward zero if the optimizer is trying to increase it.

**When to use:** When you want weight decay's regularization benefits without it fighting the optimizer on recently-changed parameters.

#### GRAMS (`grams_moment`)

Gradient-sign-scaled Momentum. Replaces the standard momentum term with `sign(grad) × |momentum|`. This decouples the direction (from the current gradient) and magnitude (from accumulated momentum), which can improve convergence stability.

**When to use:** Experimental. Try it if cautious masking alone isn't enough to stabilize training.

> **Note:** Incompatible with cautious masking. If both are set, cautious masking is disabled.

#### OrthoGrad (`orthogonal_gradient`)

Projects the gradient to be orthogonal to the parameter vector. This prevents updates from simply scaling the parameter up/down and instead forces the optimizer to change the direction of the parameter. Can help prevent weight collapse.

**When to use:** When you observe weight norms growing monotonically or parameters collapsing to the same direction.

#### atan2 Update Rule (`use_atan2`)

Replaces the standard `update / sqrt(v)` with `atan2(update, sqrt(v))`, which is bounded and scale-invariant. The update magnitude is always in `[-π/2, π/2]` regardless of the gradient scale. Scaled by `4/π` to match standard Adam's behavior near the origin.

**When to use:** When gradient scales vary wildly across different parameter groups or when you see occasional gradient explosions.

#### SMMF Factorization (`nnmf_factor`)

Structured Markov Matrix Factorization compresses optimizer states (momentum and velocity) into rank-1 factors plus 1-bit signs. This reduces optimizer state memory by ~60-70% for large tensors, at the cost of some approximation error in the stored states.

**When to use:** When you need to reduce optimizer VRAM usage significantly. Particularly useful for large models where optimizer states dominate memory.

Additional kwargs:
- `vector_reshape` (bool, default `false`): Also compress 1D tensors by reshaping them to 2D first.

#### Kourkoutas Dynamic β₂ (`kourkoutas_beta`)

Dynamically adjusts β₂ per-layer based on gradient variance. During "sunspike" periods (high gradient variance), β₂ is lowered to let the second moment adapt faster. This prevents stale variance estimates from producing bad step sizes.

**When to use:** When training has sudden loss spikes or when different layers have very different gradient characteristics.

Additional kwargs:
- `beta2_min` (float, default `0.9`): Minimum β₂ value during high variance
- `ema_alpha` (float, default `0.95`): Decay for gradient norm EMA
- `k_warmup_steps` (int, default `0`): Steps before adaptive β₂ activates

```yaml
optimizer_kwargs:
  kourkoutas_beta: true
  betas: [0.9, 0.99]
  beta2_min: 0.88
  k_warmup_steps: 100
```

#### Stochastic Rounding (`stochastic_rounding`)

When parameters are in BF16, small updates can be rounded to zero, causing training to stall. Stochastic rounding probabilistically rounds up or down based on the fractional part, ensuring small updates are captured over time.

**When to use:** When training in BF16 and you observe loss plateauing or very slow convergence.

> **Note:** This is the optimizer's own stochastic rounding, applied during the parameter update step. The `training.stochastic_rounding` config field is a separate implementation applied at the training loop level.

### Example: Full-Featured Config

```yaml
optimizer:
  optimizer_type: adamw_advanced
  learning_rate: 1.0e-4
  weight_decay: 0.01
  optimizer_kwargs:
    betas: [0.9, 0.99]
    use_ademamix: true
    beta3_ema: 0.9999
    ademamix_alpha: 5.0
    cautious_wd: true
    grams_moment: true
    stochastic_rounding: true
    kourkoutas_beta: true
    beta2_min: 0.88
```

---

## Schedulers

The learning rate scheduler controls how LR changes during training. Set via `optimizer.scheduler_type`.

| Scheduler | Behavior | Best For |
|-----------|----------|----------|
| `cosine` | Smooth decay following a cosine curve | **Default recommendation** - smooth and effective |
| `constant` | Fixed LR throughout | Prodigy, Schedule-Free, or very short runs |
| `constant_with_warmup` | Warmup → constant | When you want warmup without decay |
| `linear` | Linear decay to zero | Simple decay, common in NLP |
| `exponential` | Exponential decay | When you want faster early decay |
| `inverse_sqrt` | Decays as 1/√step | Traditional transformer training |

### Warmup

All schedulers support warmup via `warmup_steps` or `warmup_ratio`. During warmup, the LR linearly increases from 0 to the base LR. This helps prevent large, destabilizing updates in early training when the model hasn't settled into a good region yet.

**Typical values:** 100 - 500 steps, or 5 - 10% of total steps via `warmup_ratio`.

### Minimum LR

`min_lr_ratio` sets the floor for schedulers that decay. For example, with `min_lr_ratio: 0.1` and `learning_rate: 1e-4`, the LR won't drop below `1e-5`. This prevents the LR from becoming negligibly small in the final phase of training.