# Troubleshooting and FAQ

## Troubleshooting

### "Virtual environment not found"

Run the install script first:
```
install.bat          # Windows
./install.sh         # Linux / Mac
```

### Frontend not loading / blank page

Make sure Node.js 18+ is installed, then rebuild:
```bash
cd ui/frontend && npm install && npm run build
```

If you recently updated, try running the update script which handles this automatically.

### CUDA out of memory

Try these in order (see [[VRAM Optimization]] for details):

1. **Enable FP8 quantization:** `model.quantization: "fp8"`
2. **Enable fused backward:** `training.fused_backward: true`
3. **Reduce batch size to 1**
4. **Add block swap:** `model.block_swap_count: 4` (increase if needed)
5. **Switch to NF4:** `model.quantization: "nf4"` (more savings, more quality loss)
6. **Enable activation offloading:** `model.activation_offloading: true`

Make sure `gradient_checkpointing` is on (it's on by default).

### Training loss is NaN

- **Reduce the learning rate.** NaN often means the LR is too high. Try halving it.
- **Check your data.** Corrupt images/videos or empty caption files can cause NaN.
- **Try FP32 mixed precision.** If BF16 is causing instability: `training.mixed_precision: "fp32"` (uses more VRAM).
- **Reduce gradient clipping.** Lower `training.max_grad_norm` (e.g., from 1.0 to 0.5).
- **Disable noise offset** if it's set to a high value.

### HuggingFace model download fails

- **Check your internet connection.**
- **For gated models** (require accepting terms on HuggingFace), run: `huggingface-cli login`
- **Disk space:** Model downloads can be large (10-30+ GB). Ensure you have enough free space.
- **Proxy/firewall:** If behind a corporate proxy, set the `HTTPS_PROXY` environment variable.

### "No module named X"

Make sure you've activated the virtual environment:
```
# Windows
.venv\Scripts\activate

# Linux / Mac
source .venv/bin/activate
```

### Optional optimizers not available

Install them manually:
```bash
pip install bitsandbytes prodigyopt lion-pytorch came-pytorch schedulefree
```

Or re-run the installer and choose "yes" when asked about optional optimizers.

### "training.method='lora' requires a [network] section"

When using LoRA training (`method: lora`), you must include a network configuration:

```yaml
training:
  method: lora
network:
  network_type: lora
  rank: 16
  alpha: 16
```

If you don't want a network adapter, use `method: full_finetune` instead.

### Training is very slow

- **Block swap too high?** Each swapped block adds CPU↔GPU transfer time. Try reducing `block_swap_count`.
- **Resolution too high?** Higher resolution = more computation per step. Try reducing if quality allows.
- **Check GPU utilization:** Use `nvidia-smi` to verify the GPU is actually being used. Low utilization might indicate a data loading bottleneck - try increasing `data.num_workers`.
- **torch.compile:** Setting `model.compile_model: true` can speed up training 10-30% after an initial compilation delay. Experimental.

### Samples look wrong / all noise

- **Too early in training.** Samples from the first few steps/epochs will look noisy. Give it time.
- **Guidance scale too low/high.** Try adjusting `sampling.guidance_scale` (7.5 is a good starting point for most models).
- **Not enough inference steps.** Increase `sampling.num_inference_steps` to 30-50.

---

## FAQ

### Which optimizer should I use?

- **Start with `adamw8bit`** - it works well for almost everything with reasonable VRAM usage.
- **Use `adamw_advanced`** if you want to experiment with advanced features like AdEMAMix or cautious updates.
- **Use `prodigy`** if you don't want to tune the learning rate (but read the caveats in [[Optimizers]]).
- **Use `adafactor`** if VRAM is extremely tight - it uses less memory for optimizer states.

### What rank should I use?

- **Image models:** Start with **16**. Increase to 32-64 if results lack detail.
- **Video models:** Start with **32**. Video has more complex temporal patterns to learn.
- **General rule:** Higher rank = more expressive, larger file, more VRAM. Most training works fine at rank 16-32.

### How many epochs do I need?

Depends on your dataset size:
- **10-50 images:** 10-20 epochs
- **50-200 images:** 5-10 epochs
- **200+ images:** 1-3 epochs

Watch the loss chart - if loss plateaus or starts increasing, you're done (or overfitting).

### What learning rate should I use?

- **Most optimizers:** `1e-4` (0.0001) is the standard starting point
- **LION:** `3e-5` (needs lower LR than Adam-family)
- **Prodigy:** `1.0` (it adapts internally)
- **If loss spikes or goes NaN:** Halve the learning rate
- **If loss barely decreases:** Try doubling it

### Should I cache latents?

**Yes, almost always.** Latent caching encodes your images/videos through the VAE once and reuses the results. Without caching, the VAE runs on every image every epoch, wasting significant time. The only reason to disable it is if you need per-step augmentations that modify the pixel data (like color jitter).

### What's the difference between epochs and max_steps?

- **Epochs:** One epoch = one complete pass through your entire dataset. The total number of steps depends on dataset size, batch size, and accumulation steps.
- **max_steps:** Stops training after exactly this many optimizer steps, regardless of how many epochs have passed.

If `max_steps` is set, it overrides `epochs`.

### Can I resume training?

Yes. Set `training.resume_from` to the path of a saved checkpoint:

```yaml
training:
  resume_from: "./output/trained_epoch5.safetensors"
```

Training continues from where it left off, including the optimizer state and learning rate schedule.

### What timestep sampling should I use?

- **Video models (Wan, HunyuanVideo, FramePack):** Use `sigmoid`. It concentrates training on the mid-range timesteps that matter most for video quality.
- **Image models:** `uniform` works well as a default. `logit_normal` can be better for some architectures.
- **If unsure:** Use a preset - they set the right timestep sampling for each architecture.

### LoRA vs LoHa vs LoKr?

- **LoRA** - the default and most widely supported. Works well for everything. Start here.
- **LoHa** (Hadamard product) - can be more parameter-efficient than LoRA at the same rank. Less widely tested.
- **LoKr** (Kronecker product) - similar to LoHa, different decomposition. Also less widely tested.
- **DoRA** (Weight-Decomposed LoRA) - decomposes updates into magnitude and direction. Can give better results than standard LoRA, at slightly higher cost. Enable with `network.use_dora: true`.

Unless you have a specific reason, stick with LoRA.

### How do I train on video data?

1. Set your architecture to a video model (Wan, HunyuanVideo, FramePack, etc.)
2. In your dataset entry, set `is_video: true` and `num_frames` to the number of frames to extract
3. Set `frame_extraction` to `"uniform"` (evenly spaced) or `"head"` (from the start)
4. Set the sampling resolution and `num_frames` in the sampling config

Video training uses more VRAM per sample. Consider FP8 quantization and a lower batch size.