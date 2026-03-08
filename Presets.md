# Presets

Presets are partial YAML configs that give you sensible defaults for a specific architecture and VRAM tier. They save you from configuring everything from scratch.

## How Presets Work

A preset is a YAML file that only contains the settings it wants to override. When you load a preset, its values are **deep-merged** with TrainStation's defaults - any setting not in the preset keeps its default value.

For example, a preset might set:
```yaml
model:
  architecture: wan
  dtype: bf16
optimizer:
  optimizer_type: adamw8bit
  learning_rate: 1.0e-4
network:
  rank: 32
```

Everything else (batch size, scheduler, saving config, etc.) uses TrainStation's defaults.

## Using Presets

### Web UI

Select a preset from the **Presets** dropdown at the top of the page. The form fields update to match the preset values. You can then customize any setting before training.

### CLI

Presets are applied when you reference them in your config or select them through the UI before exporting a config.

## Builtin Presets

TrainStation ships with 15 builtin presets covering all 12 architectures:

| Preset | Architecture | VRAM Tier | Quantization | Rank | Optimizer | Key Notes |
|--------|-------------|-----------|-------------|------|-----------|-----------|
| `wan-lora-12gb` | Wan T2V 14B | 12 GB | FP8 | 32 | adamw8bit | Block swap 4 |
| `wan-lora-24gb` | Wan T2V 14B | 24 GB | None | 32 | adamw8bit | Sigmoid timesteps |
| `flux1-lora-12gb` | Flux 1 | 12 GB | FP8 | 16 | adamw8bit | - |
| `flux1-lora-24gb` | Flux 1 | 24 GB | None | 16 | adamw8bit | - |
| `flux2-lora-24gb` | Flux 2 | 24 GB | None | 16 | adamw8bit | - |
| `flux-kontext-lora-24gb` | Flux Kontext | 24 GB | None | 16 | adamw8bit | - |
| `sdxl-lora-24gb` | SDXL | 24 GB | None | 16 | adamw8bit | - |
| `sd3-lora-24gb` | SD3 | 24 GB | None | 16 | adamw8bit | - |
| `hunyuan-video-lora-12gb` | HunyuanVideo | 12 GB | FP8 | 32 | adamw8bit | Block swap |
| `hunyuan-video-lora-24gb` | HunyuanVideo | 24 GB | None | 32 | adamw8bit | Sigmoid timesteps |
| `hunyuan-video-1.5-lora-24gb` | HunyuanVideo 1.5 | 24 GB | None | 32 | adamw8bit | Sigmoid timesteps |
| `framepack-lora-24gb` | FramePack | 24 GB | None | 32 | adamw8bit | Sigmoid timesteps |
| `kandinsky5-lora-24gb` | Kandinsky 5 | 24 GB | None | 16 | adamw8bit | - |
| `qwen-image-lora-24gb` | Qwen Image | 24 GB | None | 16 | adamw8bit | - |
| `zimage-lora-24gb` | ZImage | 24 GB | None | 16 | adamw8bit | - |

**Patterns across presets:**
- **Image models** use rank 16, **video models** use rank 32
- Alpha always matches rank (effective scale = 1.0)
- `adamw8bit` at LR `1e-4` with cosine schedule is universal
- Video models use `sigmoid` timestep sampling
- 12 GB presets enable FP8 quantization (and sometimes block swap)

## Creating Your Own Presets

Save a YAML file in the `presets/user/` directory. Only include the settings you want to override:

```yaml
# my-custom-preset.yaml
# Wan T2V with AdamW Advanced and AdEMAMix
model:
  architecture: wan
  model_kwargs:
    task: t2v-14B
training:
  method: lora
  timestep_sampling: sigmoid
optimizer:
  optimizer_type: adamw_advanced
  learning_rate: 1.0e-4
  optimizer_kwargs:
    use_ademamix: true
    beta3_ema: 0.9999
    stochastic_rounding: true
network:
  rank: 64
  alpha: 64
```

Your preset will appear in the Web UI's preset dropdown alongside the builtins.

## Sharing Presets

Presets are just YAML files. To share:
1. Send the `.yaml` file to the other person
2. They drop it in their `presets/user/` directory
3. It appears in their preset dropdown

Builtin presets live in `presets/builtin/` - these ship with TrainStation and are updated when you run the update script.