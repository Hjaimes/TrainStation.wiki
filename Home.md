# TrainStation

TrainStation is a modern AI model training application with a web UI and CLI. Fine-tune diffusion and video generation models with LoRA, LoHa, LoKr, DoRA, and full fine-tuning - all from your browser or a single command.

> **Note:** TrainStation is a Work in Progress. Some features may be incomplete or experimental.

## Supported Architectures

| Architecture | Type | Status |
|---|---|---|
| Wan (T2V, I2V, FLF2V) | Video | Fully implemented |
| HunyuanVideo | Video | Fully implemented |
| HunyuanVideo 1.5 | Video | Fully implemented |
| FramePack | Video | Fully implemented |
| Flux 1 | Image | Fully implemented |
| Flux 2 | Image | Fully implemented |
| Flux Kontext | Image | Fully implemented |
| SDXL | Image | Fully implemented |
| SD3 | Image | Fully implemented |
| Kandinsky 5 | Image | Fully implemented |
| Qwen Image | Image | Fully implemented |
| ZImage | Image | Fully implemented |

## Key Features

- **10 optimizers** including AdamW Advanced with 10+ toggleable features (AdEMAMix, cautious updates, SMMF compression, and more)
- **VRAM optimization** - FP8/NF4/INT8 quantization, block swap, fused backward pass, activation offloading
- **Web UI** with live loss chart, training queue, sample generation, preset system, and native file browser
- **HuggingFace integration** - type a repo ID (e.g. `Wan-AI/Wan2.1-T2V-14B`) and it downloads automatically
- **15 builtin presets** covering all 12 architectures at various VRAM tiers
- **CLI** for headless and scripted training

## Wiki Pages

| Page | What's Inside |
|------|---------------|
| [[Getting Started]] | Installation, your first training run, CLI usage |
| [[Configuration Reference]] | Every setting explained - quick reference tables + detailed guides |
| [[Optimizers]] | All 10 optimizers, AdamW Advanced deep-dive, scheduler overview |
| [[VRAM Optimization]] | Quantization, block swap, fused backward - what to enable at each VRAM tier |
| [[Presets]] | Builtin presets, creating your own, sharing |
| [[Troubleshooting and FAQ]] | Common errors, frequently asked questions |

**New here?** Start with [[Getting Started]].