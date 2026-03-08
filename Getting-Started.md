# Getting Started

## Prerequisites

- **Python 3.10** or newer
- **Node.js 18+** (for building the frontend)
- **NVIDIA GPU** with CUDA support
  - 8 GB VRAM: LoRA with quantization + block swap
  - 12 GB VRAM: LoRA with quantization
  - 24 GB+ VRAM: Comfortable LoRA or full fine-tuning

> CPU-only mode works for testing configs but isn't practical for actual training.

## Installation

### Windows

```
git clone https://github.com/Hjaimes/TrainStation.git
cd TrainStation
install.bat
```

### Linux / Mac

```bash
git clone https://github.com/Hjaimes/TrainStation.git
cd TrainStation
chmod +x install.sh start_ui.sh start_train.sh update.sh
./install.sh
```

The installer will:
1. Create a Python virtual environment
2. Ask which PyTorch version to install (CUDA 12.8, 12.4, or CPU)
3. Install all Python dependencies
4. Optionally install extra optimizers (bitsandbytes, Prodigy, LION, CAME, Schedule-Free)
5. Build the SvelteKit frontend

## Your First Training Run

### 1. Start the UI

```
start_ui.bat          # Windows
./start_ui.sh         # Linux / Mac
```

Open [http://localhost:8000](http://localhost:8000) in your browser.

### 2. Pick a Preset

Use the **Presets** dropdown at the top of the page. Presets give you sensible defaults for a specific architecture and VRAM tier. For example, `wan-lora-24gb` sets up Wan T2V 14B LoRA training for a 24 GB card.

See [[Presets]] for the full list.

### 3. Set Your Model Path

In the **Model** section, set the `Base Model Path`. You can either:
- Browse to a local directory containing the model weights
- Type a HuggingFace model ID like `Wan-AI/Wan2.1-T2V-14B` - TrainStation will download it automatically when training starts

If your model needs a separate VAE, set the `VAE Path` too.

### 4. Set Your Dataset

In the **Data** section, point to your training data:
- **Dataset Config Path**: Path to a TOML file describing your dataset (Musubi Tuner compatible)
- **Or use inline datasets**: Add dataset entries directly with a path, caption extension, and repeat count

Your dataset folder should contain image/video files with matching `.txt` caption files.

### 5. Adjust Training Settings (Optional)

The preset handles most settings, but you might want to tweak:
- **Epochs** - how many full passes through your data (start with 10-20 for small datasets)
- **Learning Rate** - `1e-4` works well for most optimizers
- **Rank** - 16 for image models, 32 for video models is a good starting point

### 6. Train

Click **Start Training**. You'll see:
- A live loss chart updating in real-time
- Step count, epoch progress, and learning rate
- VRAM usage

### 7. Find Your Output

Trained weights are saved to the **Output Directory** (default: `./output`). You'll find `.safetensors` files ready to use in your inference pipeline.

## CLI Usage

For headless or scripted training:

```
start_train.bat --config your_config.yaml          # Windows
./start_train.sh --config your_config.yaml          # Linux / Mac
```

Config files are YAML. You can export one from the UI or write it by hand - see [[Configuration Reference]] for all settings.

## Updating

```
update.bat            # Windows
./update.sh           # Linux / Mac
```

This pulls the latest code from GitHub, updates Python dependencies, and rebuilds the frontend. Your configs and presets in `presets/user/` are preserved.