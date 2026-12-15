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

Supported format: **GGUF v3** (LLaMA / Qwen2 decoder-only architectures with `F32`, `F16`, `Q8_0`, or `Q4_0` tensors).
