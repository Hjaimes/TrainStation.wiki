# Configuration Reference

TrainStation configs are YAML files organized into sections. This page documents every setting with a quick-reference table and detailed explanations.

**Jump to:** [Model](#model) · [Training](#training) · [Optimizer](#optimizer) · [Network](#network) · [Data](#data) · [Saving](#saving) · [Sampling](#sampling) · [Logging](#logging) · [Validation](#validation)

---

## Model

Controls which model to load and how.

### Quick Reference

| Setting | Type | Default | Description |
|---------|------|---------|-------------|
| `architecture` | string | *(required)* | Model architecture identifier |
| `base_model_path` | string | *(required)* | Path to model weights or HuggingFace ID |
| `vae_path` | string | `null` | Path to VAE weights (if separate from model) |
| `dtype` | string | `"bf16"` | Model weight precision: `bf16`, `fp16`, `fp32` |
| `vae_dtype` | string | `"bf16"` | VAE weight precision |
| `quantization` | string | `null` | Weight quantization: `null`, `"fp8"`, `"fp8_scaled"`, `"nf4"`, `"int8"` |
| `attn_mode` | string | `"sdpa"` | Attention implementation: `sdpa`, `flash`, `xformers` |
| `split_attn` | bool | `false` | Split attention computation to reduce peak VRAM |
| `gradient_checkpointing` | bool | `true` | Recompute activations during backward to save VRAM |
| `compile_model` | bool | `false` | Apply `torch.compile` for faster training |
| `block_swap_count` | int | `0` | Number of transformer blocks to offload to CPU |
| `activation_offloading` | bool | `false` | Offload activations to CPU during gradient checkpointing |
| `weight_bouncing` | bool | `false` | Weight bouncing regularization |
| `model_kwargs` | dict | `{}` | Architecture-specific extra arguments |

### Detailed Guide

#### `architecture`

The model architecture to train. Must match one of TrainStation's registered architectures:

| Value | Model |
|-------|-------|
| `wan` | Wan (T2V, I2V, FLF2V) |
| `hunyuan_video` | HunyuanVideo |
| `hunyuan_video_1_5` | HunyuanVideo 1.5 |
| `framepack` | FramePack |
| `flux_1` | Flux 1 |
| `flux_2` | Flux 2 |
| `flux_kontext` | Flux Kontext |
| `sdxl` | SDXL |
| `sd3` | SD3 |
| `kandinsky5` | Kandinsky 5 |
| `qwen_image` | Qwen Image |
| `zimage` | ZImage |

#### `base_model_path`

Path to the base model weights. This can be:
- A local directory containing `.safetensors` files
- A HuggingFace model ID like `Wan-AI/Wan2.1-T2V-14B` (downloaded automatically)

For gated models on HuggingFace, run `huggingface-cli login` first.

#### `vae_path`

Some architectures ship the VAE separately from the transformer/UNet. Set this to the VAE weights path if needed. Supports HuggingFace IDs too.

#### `dtype`

Precision for loading model weights. `bf16` (BFloat16) is recommended - it has the same VRAM footprint as `fp16` but better numerical stability for training. Use `fp32` only for debugging.

#### `quantization`

Compresses model weights to reduce VRAM usage. See [[VRAM Optimization]] for a detailed comparison.

- `null` - no quantization (full precision)
- `"fp8"` - 8-bit floating point. Best balance of savings and quality. Recommended for 12 GB cards.
- `"fp8_scaled"` - FP8 with per-tensor scaling factors. Slightly better quality than basic FP8.
- `"nf4"` - 4-bit NormalFloat (via bitsandbytes). Maximum VRAM savings but more quality loss.
- `"int8"` - 8-bit integer (via bitsandbytes). Similar savings to FP8.

#### `attn_mode`

Which attention implementation to use:
- `"sdpa"` - PyTorch's built-in Scaled Dot Product Attention. Works everywhere, good performance.
- `"flash"` - Flash Attention 2. Faster and more memory-efficient but requires a separate install and only works on certain GPUs.
- `"xformers"` - xFormers memory-efficient attention. Requires the xformers package.

If unsure, stick with `sdpa`.

#### `gradient_checkpointing`

On by default. Trades compute for VRAM by recomputing intermediate activations during the backward pass instead of storing them all. The VRAM savings are significant (often 30-50%) and the speed cost is modest (~20% slower). Almost always worth keeping on.

#### `compile_model`

Applies `torch.compile` to the model for potentially faster training. Can provide 10-30% speedups but has a long initial compilation time and may not work with all configurations. Experimental.

#### `block_swap_count`

Offloads N transformer blocks to CPU RAM during forward/backward. Each block offloaded saves VRAM proportional to the block size but adds CPU↔GPU transfer overhead. Typical values are 2-8. Higher values save more VRAM but training gets slower. See [[VRAM Optimization]].

#### `activation_offloading`

When `gradient_checkpointing` is on, this additionally offloads stored activations to CPU during the recomputation phase. Saves more VRAM but adds CPU↔GPU transfer overhead. Use this when you're still running out of memory after enabling other optimizations.

#### `model_kwargs`

Extra arguments passed to the architecture's model loading code. The most common use is specifying the Wan task variant:

```yaml
model_kwargs:
  task: t2v-14B    # or t2v-1.3B, i2v-14B, etc.
```

Check the architecture's documentation for supported kwargs.

---

## Training

Controls the training loop behavior.

### Quick Reference

| Setting | Type | Default | Description |
|---------|------|---------|-------------|
| `method` | string | `"lora"` | Training method: `"lora"` or `"full_finetune"` |
| `epochs` | int | `1` | Number of full passes through the dataset |
| `max_steps` | int | `null` | Stop after N steps (overrides epochs if set) |
| `batch_size` | int | `1` | Samples per training step |
| `gradient_accumulation_steps` | int | `1` | Accumulate gradients over N steps before updating |
| `mixed_precision` | string | `"bf16"` | Mixed precision mode: `bf16`, `fp16`, `fp32` |
| `seed` | int | `null` | Random seed for reproducibility |
| `max_grad_norm` | float | `1.0` | Gradient clipping threshold |
| `noise_offset` | float | `0.0` | Noise offset for improved contrast |
| `noise_offset_type` | string | `"simple"` | `"simple"` or `"generalized"` |
| `min_timestep` | float | `0.0` | Minimum timestep for sampling |
| `max_timestep` | float | `1.0` | Maximum timestep for sampling |
| `timestep_sampling` | string | `"uniform"` | Distribution: `uniform`, `sigmoid`, `logit_normal` |
| `discrete_flow_shift` | float | `1.0` | Flow matching shift parameter |
| `sigmoid_scale` | float | `1.0` | Scale for sigmoid timestep sampling |
| `logit_mean` | float | `0.0` | Mean for logit-normal sampling |
| `logit_std` | float | `1.0` | Std dev for logit-normal sampling |
| `mode_scale` | float | `1.29` | Mode scale for logit-normal |
| `weighting_scheme` | string | `"none"` | Loss weighting: `none`, `min_snr_gamma`, `debiased`, `p2` |
| `snr_gamma` | float | `5.0` | Gamma for min-SNR weighting |
| `p2_gamma` | float | `1.0` | Gamma for P2 weighting |
| `zero_terminal_snr` | bool | `false` | Rescale noise schedule for zero terminal SNR |
| `loss_type` | string | `"mse"` | Loss function: `mse`, `l1`, `mae`, `huber` |
| `huber_delta` | float | `1.0` | Delta for Huber loss |
| `guidance_scale` | float | `1.0` | Classifier-free guidance scale during training |
| `ema_enabled` | bool | `false` | Enable EMA weight tracking |
| `ema_decay` | float | `0.9999` | EMA decay rate |
| `ema_device` | string | `"cpu"` | Where to store EMA weights |
| `resume_from` | string | `null` | Path to checkpoint to resume from |
| `dynamic_timestep_shift` | bool | `false` | Resolution-dependent timestep shifting |
| `shift_base` | float | `0.5` | Base shift at base sequence length |
| `shift_max` | float | `1.15` | Max shift at max sequence length |
| `progressive_timesteps` | bool | `false` | Blend from uniform to target distribution |
| `progressive_warmup_steps` | int | `1000` | Steps to blend from uniform to full distribution |
| `stochastic_rounding` | bool | `false` | BF16-safe stochastic rounding |
| `fused_backward` | bool | `false` | Fuse optimizer step into backward pass |
| `train_text_encoder` | bool | `false` | Also train the text encoder |
| `text_encoder_lr` | float | `null` | Separate LR for text encoder |
| `text_encoder_gradient_checkpointing` | bool | `true` | Gradient checkpointing for text encoder |

### Detailed Guide

#### `method`

- `"lora"` - Train a lightweight adapter (LoRA/LoHa/LoKr/DoRA). Requires a `[network]` section. This is the most common approach.
- `"full_finetune"` - Update all model weights. Requires much more VRAM and produces large checkpoint files. Must NOT have a `[network]` section.

#### `epochs` / `max_steps`

`epochs` controls how many complete passes through your dataset the training will do. `max_steps` overrides this - if set, training stops after exactly that many optimizer steps regardless of how many epochs have passed.

**Rules of thumb:**
- Small dataset (10-50 images): 10-20 epochs
- Medium dataset (50-200): 5-10 epochs
- Large dataset (200+): 1-3 epochs

#### `batch_size` / `gradient_accumulation_steps`

`batch_size` is how many samples are processed per GPU step. `gradient_accumulation_steps` accumulates gradients over multiple steps before updating weights. The **effective batch size** is `batch_size × gradient_accumulation_steps`.

Larger effective batch sizes give more stable training but use more VRAM (for batch_size) or are slower (for accumulation). Start with batch_size=1 and increase accumulation if you want larger effective batches without extra VRAM.

#### `noise_offset`

Adds a small random offset to the noise at each step. This helps the model learn to generate images with more extreme brightness/darkness. A value of 0.03-0.05 is typical. Set to 0 to disable.

`noise_offset_type`:
- `"simple"` - constant offset added to noise
- `"generalized"` - offset scales with `sqrt(timestep)`, giving more offset at higher noise levels

#### `timestep_sampling`

Controls how timesteps are sampled during training. Different distributions emphasize different noise levels:

- `"uniform"` - equal probability across all timesteps. Simple and general-purpose.
- `"sigmoid"` - concentrates sampling around the middle timesteps. **Recommended for video models** (Wan, HunyuanVideo, FramePack) as it focuses training on the most impactful denoising steps.
- `"logit_normal"` - bell-curve distribution with configurable mean and std. Useful for fine-grained control over which timestep range to emphasize.

`sigmoid_scale` controls the spread of the sigmoid distribution (higher = more concentrated in the middle).

#### `weighting_scheme`

Applies importance weighting to the loss at different timesteps:

- `"none"` - equal weight for all timesteps. Default.
- `"min_snr_gamma"` - Min-SNR weighting (Hang et al., 2023). Reduces the contribution of very noisy timesteps that produce noisy gradients. Set `snr_gamma` to control the cutoff (default 5.0).
- `"debiased"` - Debiased estimation weighting.
- `"p2"` - P2 weighting with configurable `p2_gamma`.

#### `loss_type`

- `"mse"` - Mean Squared Error. Standard and most common.
- `"l1"` / `"mae"` - Mean Absolute Error. More robust to outliers but slower convergence.
- `"huber"` - Huber loss. Behaves like MSE for small errors and L1 for large errors. Set `huber_delta` to control the transition point.

#### `ema_enabled`

Exponential Moving Average maintains a smoothed copy of model weights. The EMA weights often produce better inference quality than the raw trained weights. `ema_decay` controls the smoothing (0.9999 = very smooth, slow to update).

Set `ema_device` to `"cpu"` to avoid doubling VRAM usage (the EMA copy lives on CPU and only moves to GPU for saving).

#### `stochastic_rounding`

When training in BF16, normal rounding can accumulate errors because small updates get rounded to zero. Stochastic rounding probabilistically rounds up or down based on the fractional part, ensuring small updates are captured over time. Enable this when you see training stalling or loss plateauing. See also [[Optimizers]] - AdamW Advanced has its own stochastic rounding toggle.

#### `fused_backward`

Instead of computing all gradients, storing them, then stepping the optimizer, fused backward steps the optimizer for each parameter immediately during the backward pass. This avoids storing all gradients simultaneously, saving ~25-40% VRAM. Single-GPU only. See [[VRAM Optimization]].

#### `train_text_encoder`

Enables training the text encoder alongside the main model. This can improve how well the model follows specific prompts or learns new concepts, but increases VRAM usage and training time. When enabled, raw captions are loaded alongside cached latents.

`text_encoder_lr` lets you set a separate (usually lower) learning rate for the text encoder.

#### `dynamic_timestep_shift`

Used by Flux and SD3 architectures. Shifts the timestep distribution based on the input resolution - higher resolution images get shifted toward noisier timesteps. `shift_base` and `shift_max` control the range.

#### `progressive_timesteps`

Gradually transitions from uniform timestep sampling to your configured distribution over `progressive_warmup_steps`. This can help stabilize early training when using aggressive distributions like sigmoid.

---

## Optimizer

Controls the optimizer and learning rate schedule.

### Quick Reference

| Setting | Type | Default | Description |
|---------|------|---------|-------------|
| `optimizer_type` | string | `"adamw"` | Optimizer to use |
| `learning_rate` | float | `1e-4` | Base learning rate |
| `weight_decay` | float | `0.01` | L2 regularization |
| `scheduler_type` | string | `"cosine"` | LR schedule: `cosine`, `constant`, `linear`, `constant_with_warmup`, `exponential`, `inverse_sqrt` |
| `warmup_steps` | int | `0` | Linear warmup steps |
| `warmup_ratio` | float | `0.0` | Warmup as fraction of total steps |
| `min_lr_ratio` | float | `0.0` | Minimum LR as fraction of base LR |
| `lr_scaling` | string | `"none"` | Scale LR by batch size: `none`, `linear`, `sqrt` |
| `optimizer_kwargs` | dict | `{}` | Extra arguments for the optimizer |
| `component_lr_overrides` | dict | `null` | Per-component LR overrides |

### Detailed Guide

#### `optimizer_type`

See [[Optimizers]] for a full comparison of all 10 optimizers. Quick summary:
- `"adamw8bit"` - best default choice. Good performance with half the memory of full AdamW.
- `"adamw"` - full precision AdamW. More VRAM but no quality compromise.
- `"adamw_advanced"` - AdamW with 10+ toggleable features. See [[Optimizers#AdamW Advanced]].
- `"prodigy"` - adaptive LR optimizer. Good if you don't want to tune the learning rate.

#### `learning_rate`

The base learning rate. `1e-4` (0.0001) works well for most optimizers and most training scenarios. Prodigy uses a higher starting rate (typically `1.0`) since it adapts internally.

#### `scheduler_type`

How the learning rate changes over training:
- `"cosine"` - smoothly decays from `learning_rate` to `min_lr_ratio × learning_rate` following a cosine curve. **Recommended default.**
- `"constant"` - fixed learning rate throughout.
- `"constant_with_warmup"` - constant after warmup.
- `"linear"` - linearly decays to zero.
- `"exponential"` - exponential decay.
- `"inverse_sqrt"` - decays as `1/sqrt(step)`. Common in transformer training.

#### `warmup_steps` / `warmup_ratio`

Gradually increases the learning rate from 0 to `learning_rate` over this many steps. Helps prevent early training instability. Set either `warmup_steps` (absolute) or `warmup_ratio` (fraction of total steps). 100-500 warmup steps is typical.

#### `optimizer_kwargs`

Extra keyword arguments passed directly to the optimizer constructor. This is how you configure AdamW Advanced toggles:

```yaml
optimizer:
  optimizer_type: adamw_advanced
  optimizer_kwargs:
    use_ademamix: true
    beta3_ema: 0.9999
    stochastic_rounding: true
```

#### `component_lr_overrides`

Set different learning rates for different model components:

```yaml
component_lr_overrides:
  text_encoder: 1.0e-5
  norm: 5.0e-5
```

---

## Network

Configuration for LoRA/LoHa/LoKr/DoRA adapters. Only used when `training.method = "lora"`.

### Quick Reference

| Setting | Type | Default | Description |
|---------|------|---------|-------------|
| `network_type` | string | `"lora"` | Adapter type: `lora`, `loha`, `lokr`, `dora` |
| `rank` | int | `16` | Adapter rank (dimensionality) |
| `alpha` | float | `16.0` | Scaling factor (effective scale = alpha/rank) |
| `dropout` | float | `null` | Dropout probability on adapter outputs |
| `rank_dropout` | float | `null` | Dropout on individual rank dimensions |
| `module_dropout` | float | `null` | Probability of skipping the adapter entirely |
| `network_args` | dict | `{}` | Extra arguments for the network module |
| `scale_weight_norms` | float | `null` | Constrain adapter weight norms |
| `loraplus_lr_ratio` | float | `null` | LoRA+ ratio (higher LR for B matrix) |
| `network_weights` | string | `null` | Path to pre-trained adapter weights |
| `exclude_patterns` | list | `[]` | Module name patterns to exclude |
| `include_patterns` | list | `[]` | Module name patterns to include |
| `save_dtype` | string | `null` | Cast adapter weights to this dtype when saving |
| `use_dora` | bool | `false` | Use Weight-Decomposed LoRA (DoRA) |
| `block_lr_multipliers` | list | `null` | Per-block learning rate multipliers |

### Detailed Guide

#### `rank`

The rank (dimensionality) of the adapter. Higher rank = more expressive but larger file size and more VRAM.

- Image models: start with **16**
- Video models: start with **32** (more complex temporal relationships to learn)
- Very detailed subjects: try 64 or higher

#### `alpha`

Scaling factor for the adapter. The effective scale is `alpha / rank`. When `alpha = rank` (the default), the effective scale is 1.0. Lower alpha values reduce the adapter's influence.

**Common patterns:**
- `alpha = rank` - full-strength adapter. Recommended starting point.
- `alpha = rank / 2` - half-strength, more conservative training.

#### `use_dora`

Weight-Decomposed LoRA (DoRA) decomposes weight updates into magnitude and direction components. Can produce better results than standard LoRA for some training scenarios, at the cost of slightly more VRAM and computation.

#### `loraplus_lr_ratio`

Implements LoRA+ which uses a higher learning rate for the B (up) matrix relative to the A (down) matrix. A ratio of 16 means the B matrix gets 16× the base learning rate. Can improve convergence for some tasks.

#### `exclude_patterns` / `include_patterns`

Control which model layers get adapter modules. Patterns match against module names. For example:
- `exclude_patterns: ["norm", "embed"]` - skip normalization and embedding layers
- `include_patterns: ["attn"]` - only apply to attention layers

#### `block_lr_multipliers`

A list of multipliers applied to the learning rate for each transformer block. For example, `[0.5, 0.75, 1.0, 1.0]` trains early blocks at half the learning rate. This can help when early blocks should change less than later blocks.

---

## Data

Controls dataset loading, caching, and augmentation.

### Quick Reference

| Setting | Type | Default | Description |
|---------|------|---------|-------------|
| `dataset_config_path` | string | `null` | Path to TOML dataset config |
| `datasets` | list | `[]` | Inline dataset entries |
| `cache_latents` | bool | `true` | Cache VAE-encoded latents |
| `cache_latents_to_disk` | bool | `false` | Save cached latents to disk |
| `cache_text_encoder_outputs` | bool | `true` | Cache text encoder outputs |
| `num_workers` | int | `2` | Data loading worker threads |
| `persistent_workers` | bool | `true` | Keep workers alive between epochs |
| `resolution` | int | `512` | Target resolution |
| `enable_bucket` | bool | `true` | Enable resolution bucketing |
| `bucket_min_resolution` | int | `256` | Minimum bucket resolution |
| `bucket_max_resolution` | int | `2048` | Maximum bucket resolution |
| `flip_aug` | bool | `false` | Random horizontal flip |
| `crop_jitter` | int | `0` | Random crop jitter radius in pixels |
| `shuffle_tags` | bool | `false` | Randomly shuffle caption tags each step |
| `keep_tags_count` | int | `0` | Fixed leading tags during shuffle/dropout |
| `token_dropout_rate` | float | `0.0` | Fraction of tags to randomly drop |
| `caption_delimiter` | string | `","` | Tag delimiter in captions |
| `masked_training` | bool | `false` | Enable masked loss computation |
| `mask_weight` | float | `1.0` | Weight for masked regions |
| `unmasked_probability` | float | `0.0` | Probability of ignoring mask |
| `normalize_masked_area_loss` | bool | `true` | Normalize loss by mask area |
| `reg_data_path` | string | `null` | Regularization data TOML path |
| `prior_loss_weight` | float | `1.0` | Weight for regularization loss |

### Detailed Guide

#### `dataset_config_path` vs `datasets`

Two ways to define your training data:

1. **TOML config** (`dataset_config_path`): Point to a Musubi Tuner-compatible TOML file. This is the more flexible option for complex dataset setups.

2. **Inline datasets** (`datasets`): Define datasets directly in your YAML config:
```yaml
data:
  datasets:
    - path: /path/to/images
      caption_extension: ".txt"
      repeats: 10
      is_video: false
```

Each dataset entry has:
- `path` - directory containing your training files
- `caption_extension` - file extension for captions (default `.txt`)
- `repeats` - how many times to repeat this dataset per epoch
- `weight` - relative weight when mixing multiple datasets
- `is_video` / `num_frames` - for video training data
- `frame_extraction` - `"uniform"` (evenly spaced) or `"head"` (from start)

#### `cache_latents`

Encodes all images/videos through the VAE once before training and caches the results. This avoids re-encoding every epoch, significantly speeding up training. **Almost always leave this on.**

`cache_latents_to_disk` additionally saves the cached latents to disk, so subsequent training runs on the same data skip encoding entirely.

#### `resolution` / `enable_bucket`

`resolution` is the target training resolution. With `enable_bucket` on (default), images are grouped into resolution buckets near this target rather than all being resized to exactly this resolution. This preserves aspect ratios and produces better results.

`bucket_min_resolution` and `bucket_max_resolution` bound the bucket sizes.

#### `shuffle_tags` / `token_dropout_rate`

Caption augmentation techniques that improve generalization:

- `shuffle_tags` randomly reorders comma-separated tags each step, preventing the model from learning tag order.
- `token_dropout_rate` randomly drops a fraction of tags each step, making the model more robust to missing descriptions.
- `keep_tags_count` protects the first N tags from shuffling/dropout (useful for trigger words).

#### `masked_training`

When enabled, looks for mask images alongside training images (same filename with a mask suffix). Loss is only computed on masked regions, letting you focus training on specific parts of the image.

`mask_weight` > 1 increases emphasis on masked regions. `unmasked_probability` randomly ignores the mask for some samples to maintain overall quality.

#### `reg_data_path`

Path to regularization (class) images for prior preservation. This helps prevent the model from forgetting how to generate the broader class when learning a specific concept. `prior_loss_weight` controls the balance.

---

## Saving

Controls checkpoint output.

### Quick Reference

| Setting | Type | Default | Description |
|---------|------|---------|-------------|
| `output_dir` | string | `"./output"` | Directory for saved checkpoints |
| `output_name` | string | `"trained"` | Base filename for checkpoints |
| `save_every_n_steps` | int | `null` | Save a checkpoint every N steps |
| `save_every_n_epochs` | int | `1` | Save a checkpoint every N epochs |
| `max_keep_ckpts` | int | `null` | Maximum checkpoints to keep (oldest deleted) |

### Detailed Guide

#### `save_every_n_steps` / `save_every_n_epochs`

You can save checkpoints at step intervals, epoch intervals, or both. Checkpoints are named `{output_name}_epoch{N}` or `{output_name}_step{N}`.

#### `max_keep_ckpts`

If set, only keeps the most recent N checkpoints, automatically deleting older ones. Useful to prevent filling your disk during long training runs.

---

## Sampling

Controls sample image/video generation during training.

### Quick Reference

| Setting | Type | Default | Description |
|---------|------|---------|-------------|
| `enabled` | bool | `false` | Enable sample generation |
| `prompts` | list | `[]` | Prompts to use for sampling |
| `prompts_file` | string | `null` | Path to a file with prompts (one per line) |
| `sample_every_n_steps` | int | `null` | Generate samples every N steps |
| `sample_every_n_epochs` | int | `null` | Generate samples every N epochs |
| `sample_at_first` | bool | `false` | Generate a sample before training starts |
| `width` | int | `512` | Sample width |
| `height` | int | `512` | Sample height |
| `num_frames` | int | `1` | Number of frames (for video) |
| `num_inference_steps` | int | `20` | Denoising steps for samples |
| `guidance_scale` | float | `7.5` | CFG scale for samples |
| `seed` | int | `42` | Random seed for reproducible samples |

### Detailed Guide

#### Using Samples

Samples let you visually track training progress. Enable sampling, provide some prompts, and set an interval:

```yaml
sampling:
  enabled: true
  prompts:
    - "a photo of sks person smiling"
    - "a photo of sks person in a park"
  sample_every_n_epochs: 1
  width: 1024
  height: 1024
  guidance_scale: 7.5
```

`sample_at_first` generates a sample before any training - useful as a baseline to compare against.

For video models, set `num_frames` to generate video samples. Resolution and frame count affect VRAM usage during sampling.

---

## Logging

Controls experiment tracking.

### Quick Reference

| Setting | Type | Default | Description |
|---------|------|---------|-------------|
| `logging_dir` | string | `null` | Directory for log files |
| `log_with` | string | `null` | Tracker: `"tensorboard"` or `"wandb"` |
| `log_prefix` | string | `null` | Prefix for run names |
| `vram_profiling` | bool | `false` | Log detailed VRAM usage per step |

### Detailed Guide

#### `log_with`

- `"tensorboard"` - logs to TensorBoard format. View with `tensorboard --logdir <logging_dir>`.
- `"wandb"` - logs to Weights & Biases. Requires a W&B account and `wandb` package.
- `null` - no external logging (loss is still shown in the UI and CLI).

#### `vram_profiling`

Logs detailed VRAM allocation information at each training step. Useful for debugging memory issues but adds overhead. Don't leave this on for production runs.

---

## Validation

Controls validation loss computation during training.

### Quick Reference

| Setting | Type | Default | Description |
|---------|------|---------|-------------|
| `enabled` | bool | `false` | Enable validation |
| `data_path` | string | `null` | Path to validation data TOML |
| `interval_steps` | int | `500` | Run validation every N steps |
| `num_steps` | int | `10` | Number of validation batches to average |
| `fixed_timestep` | float | `0.5` | Fixed timestep for reproducibility |

### Detailed Guide

Validation computes loss on a held-out dataset at regular intervals. This helps detect overfitting - if validation loss starts increasing while training loss decreases, you're overfitting.

Set `data_path` to a TOML config pointing to your validation data (separate from training data). The validation loss is reported in the UI and logged to TensorBoard/W&B if configured.