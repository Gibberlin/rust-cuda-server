# Models

Place your `.gguf` model files in this directory. They are ignored by Git via `.gitignore`.

## Quick Launch (Windows)

From the repository root, run:

```powershell
.\run-model.ps1
```

This builds `target\release\llama-rs-cuda.exe` once (auto-enabling CUDA if `nvcc` is installed), lets you choose a model from `models\`, and starts either the interactive CLI or the OpenAI-compatible HTTP server.

## Direct Usage

```powershell
# Interactive CLI
.\target\release\llama-rs-cuda.exe -m models\your-model.gguf --ngl 20

# HTTP server (for OpenClaw / OpenAI clients)
.\target\release\llama-rs-cuda.exe -m models\your-model.gguf --ngl 20 --serve 8080
```

Supported format: **GGUF v3** (`llama`, `qwen2`, and `spark2_5` architectures with `F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_K`, or `Q6_K` tensors). Not supported: `Q2_K`, `Q3_K`, `Q5_K`, `IQ*` quants, MoE, or multimodal/vision models.
