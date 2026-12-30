<p align="center">
  <img src="docs/logo-hero.png" alt="FerroLlama — LLAMA.CPP IN RUST" width="594" />
</p>

# FerroLlama

Focused, zero-dependency Rust + CUDA inference engine for GGUF models, featuring an interactive CLI (`ollama`-style), an OpenAI-compatible HTTP server (compatible with OpenClaw), and an x86_64 AVX2 CPU fallback.

## Features

1. **GGUF mmap loader** (`src/mmap.rs`, `src/gguf.rs`, `src/quant.rs`):
   - Zero-copy read-only memory mapping (`CreateFileMappingW`/`MapViewOfFile` on Windows, `mmap` on Unix).
   - GGUF v3 header, metadata KV, and tensor descriptor parser.
   - `F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_K`, and `Q6_K` block layouts matching `ggml-common.h`.
2. **Tokenizer + sampler** (`src/tokenizer.rs`, `src/sampler.rs`):
   - Reads `tokenizer.ggml.tokens`, `tokenizer.ggml.scores`, `tokenizer.ggml.merges`, and BOS/EOS IDs directly from GGUF metadata.
   - Temperature, Top-K, Top-P, Min-P, and xorshift64 sampling.
3. **Transformer forward pass + KV cache** (`src/model.rs`):
   - Decoder-only LLaMA / Qwen2 / Spark2.5 architectures: RMSNorm, full & partial RoPE, Grouped-Query Attention (GQA), Sliding Window Attention (SWA), per-head attention gate (`attn_gate`), fused `attn_qkv` or separate `attn_q`/`k`/`v`, SwiGLU MLP, and F16 KV cache.
   - Layer-level `--ngl` split plan for hybrid RAM/VRAM offloading (useful on 4 GB VRAM GPUs like RTX 3050).
4. **CUDA kernels + x86_64 AVX2 CPU fallback** (`cuda/kernels.cu`, `src/backend/`):
   - Focused CUDA kernels (`rmsnorm_f32`, `rope_f32`, `matvec_q4_0_f32`, `matvec_q8_0_f32`, `matvec_f16_f32`, `silu_mul_f32`, `add_residual_f32`, `kv_cache_update_f16`, `flash_decode_gqa_f32`).
   - Runtime-detected x86_64 AVX2 + FMA CPU fallback that builds and runs without `nvcc`.
5. **Interactive CLI & OpenAI-compatible HTTP server** (`src/main.rs`, `src/server.rs`):
   - Multi-turn `>>> ` interactive REPL with `/clear`, `/help`, and `/exit`.
   - Zero-dependency HTTP server (`--serve <port>`) exposing `GET /v1/models`, `GET /health`, and `POST /v1/chat/completions` (streaming SSE and non-streaming JSON).

---

## Requirements & Installation

### Common
- **Rust toolchain** (1.75+ recommended) via [rustup](https://rustup.rs/).
- A **GGUF v3** model placed in `models/` (see **Supported & Unsupported Models** below).

---

## Supported & Unsupported Models

### Supported
- **Container:** GGUF v3
- **Quantizations / Tensor Types:** `F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_K` (e.g. `Q4_K_M` / `Q4_K_S`), and `Q6_K`
- **Architectures:**
  - `llama` (LLaMA / LLaMA 2 / LLaMA 3 / TinyLlama / SmolLM)
  - `qwen2` (Qwen2 / Qwen2.5)
  - `spark2_5` (e.g. `Spark-X2.6-4B-Q4_K_M.gguf` — fused `attn_qkv.weight`, `attn_gate.weight`, partial RoPE, and sliding window attention)

### Not Supported
- **Other Quantizations:** `Q2_K`, `Q3_K_*`, `Q5_K_*`, `Q4_1`, `Q5_0`, `Q5_1`, and `IQ*` / `TQ*` formats (e.g. `IQ4_XS`, `IQ3_M`).
- **Other Architectures:** Mixture-of-Experts (MoE) models, encoder-decoder / BERT models, Mamba / SSM hybrids, and vision/multimodal projectors (`mmproj`).
- **Note on CUDA vs CPU:** `Q4_K`, `Q6_K`, and `BF16` run on the CPU AVX2/scalar path; CUDA kernels target `F16`, `Q4_0`, and `Q8_0`.

### Windows
- **Visual Studio 2022** (or **Build Tools for Visual Studio 2022**) with the **Desktop development with C++** workload:
  - MSVC v143 C++ x64/x86 build tools (`cl.exe`, `link.exe`, `lib.exe`)
  - Windows 10/11 SDK (`kernel32.lib`)
- **Optional — NVIDIA CUDA Toolkit** (for GPU acceleration):
  - Required only when building with `--features cuda`.
  - If using the CUDA installer on Windows and **Nsight Visual Studio Edition** fails, choose **Custom (Advanced)** and uncheck `Nsight Visual Studio Edition` — only **`nvcc`**, **`CUDART`** (Runtime + Development), and **`CRT Development`** are needed (~1–2 GB installed; keep ~10–15 GB free on `C:` for installer staging).
  - Default GPU target in `build.rs` is `sm_86` (Ampere, e.g. RTX 3050). Override before building if needed:
    ```powershell
    $env:CUDA_ARCH = "sm_89" # e.g. Ada Lovelace (RTX 40-series)
    ```

### Linux / macOS
- Standard C/C++ build tools (`cc`, `ar`).
- Optional CUDA Toolkit (`nvcc` in `PATH` or `CUDA_PATH` set).

---

## Quick Start (Windows)

1. Place your `.gguf` file(s) inside `models\`.
2. Run the launcher script:
   ```powershell
   .\run-model.ps1
   ```
   On the first run (or whenever source files change), `run-model.ps1` automatically initializes MSVC if `nvcc` is found, builds `target\release\ferrollama.exe`, and then lets you pick a model and launch either the **Interactive CLI** or the **HTTP Server**. Subsequent runs skip compilation and launch the `.exe` directly.

   Pass `-Rebuild` to force a clean rebuild:
   ```powershell
   .\run-model.ps1 -Rebuild
   ```

---

## Usage

Once built, you can run the compiled binary directly without `cargo`:

### 1. Interactive CLI (default when `-p` is omitted)
```powershell
.\target\release\ferrollama.exe -m models\lslm1-Q8_0.gguf --ngl 20
```
Commands inside the `>>> ` prompt:
- `/clear` (or `/reset`): clear KV cache and start a fresh conversation
- `/help`: show available commands
- `/exit` (or `/quit`): exit

### 2. One-Shot Prompt
```powershell
.\target\release\ferrollama.exe -m models\lslm1-Q8_0.gguf -p "Explain Rust ownership in two sentences." -n 128 --ngl 20
```

### 3. OpenAI-Compatible HTTP Server (OpenClaw / API Clients)
Start the server:
```powershell
.\target\release\ferrollama.exe -m models\lslm1-Q8_0.gguf --ngl 20 --serve 8080
```
Available endpoints on `http://127.0.0.1:8080`:
- `GET /health`
- `GET /v1/models`
- `POST /v1/chat/completions` (supports `stream: true` and `stream: false`)
- `POST /v1/completions`

Example `openclaw.json` provider configuration:
```json
{
  "models": {
    "providers": {
      "custom-openai": {
        "baseUrl": "http://127.0.0.1:8080/v1",
        "api": "openai-completions",
        "auth": "none",
        "models": [
          {
            "id": "lslm1-Q8_0",
            "input": ["text"]
          }
        ]
      }
    }
  },
  "agents": {
    "defaults": {
      "primaryModel": "custom-openai/lslm1-Q8_0"
    }
  }
}
```

---

## CLI Options

| Flag | Description | Default |
| --- | --- | --- |
| `-m`, `--model <path>` | Path to `.gguf` model file (required) | — |
| `-p`, `--prompt <text>` | Run one-shot generation on `<text>` | — |
| `-i`, `--interactive` | Force interactive REPL mode | On when `-p` and `--serve` are omitted |
| `--serve <port>` | Start OpenAI-compatible HTTP server on `127.0.0.1:<port>` | — |
| `-n`, `--n-predict <usize>` | Max tokens to generate per turn/request | `256` |
| `--ngl <usize>` | Number of transformer layers to offload to GPU | `0` |
| `--ctx <usize>` | Context window override | `min(train_ctx, 4096)` |
| `--temp <f32>` | Sampling temperature | `0.8` |
| `--top-k <usize>` | Top-K sampling cutoff | `40` |
| `--top-p <f32>` | Nucleus sampling threshold | `0.95` |
| `--min-p <f32>` | Min-P sampling threshold | `0.05` |
| `--seed <u64>` | RNG seed | `42` |

---

## Build & Test

```powershell
# Run unit tests
cargo test

# Build CPU-only release binary (AVX2 + FMA fallback)
cargo build --release

# Build with CUDA support (requires nvcc + MSVC on Windows)
cargo build --release --features cuda
```
