<p align="center">
  <img src="docs/logo-hero.png" alt="FerroLlama — LLAMA.CPP IN RUST" width="594" />
</p>

# FerroLlama

Focused, zero-dependency **Rust + CUDA** local LLM inference engine and **Tauri v2 Windows desktop app** (`LLAMA.CPP IN RUST`) for GGUF models—featuring a GPU-resident CUDA forward pass, Intel/AMD x86_64 CPU + System RAM fallback, an interactive CLI (`ollama`-style), an OpenAI-compatible HTTP server, and an MCP (Model Context Protocol) endpoint.

## Features

1. **GGUF mmap loader** (`src/mmap.rs`, `src/gguf.rs`, `src/quant.rs`):
   - Zero-copy read-only memory mapping (`CreateFileMappingW`/`MapViewOfFile` on Windows, `mmap` on Unix).
   - GGUF v3 header, metadata KV, and tensor descriptor parser.
   - `F32`, `F16`, `BF16`, `Q8_0`, `Q4_0`, `Q4_K`, and `Q6_K` block layouts matching `ggml-common.h`.
2. **Tokenizer + sampler** (`src/tokenizer.rs`, `src/sampler.rs`):
   - Reads `tokenizer.ggml.tokens`, `tokenizer.ggml.scores`, `tokenizer.ggml.merges`, and BOS/EOS IDs directly from GGUF metadata.
   - Temperature, Top-K, Top-P, Min-P, repeat penalty, and xorshift64 sampling.
3. **GPU-Resident Transformer & Hybrid Offload** (`src/model.rs`):
   - Decoder-only LLaMA / Qwen2 / Spark2.5 architectures: RMSNorm, full & partial RoPE, Grouped-Query Attention (GQA), Sliding Window Attention (SWA), per-head attention gate (`attn_gate`), fused `attn_qkv` or separate `attn_q`/`k`/`v`, SwiGLU/GeLU MLP, and F16 KV cache.
   - Full GPU-resident forward pass on CUDA (`d_x`, `d_kv_cache`, `rmsnorm`, `rope`, `flash_decode_gqa`, `silu_mul`, `add_residual`) plus layer-level `--ngl` split for hybrid VRAM/System RAM offloading.
4. **Multi-Arch NVIDIA CUDA + Universal x86_64 CPU Fallback** (`cuda/kernels.cu`, `src/backend/`):
   - CUDA kernels for `F32`, `F16`, `BF16`, `Q4_0`, `Q8_0`, `Q4_K`, and `Q6_K` compiled into a multi-architecture fatbin (`sm_75`, `sm_86`, `sm_89`, `sm_120` + `compute_120` PTX) supporting **NVIDIA RTX 20, 30, 40, and 50 series** GPUs.
   - Runtime-detected **Intel/AMD x86_64 AVX2 + FMA** CPU backend with automatic `cpu-scalar` fallback—runs out-of-the-box on PCs without an NVIDIA GPU.
5. **Desktop GUI (`ferrollama-desktop`) & NSIS Installer** (`src-tauri/`, `ui/`):
   - Zero-npm Vanilla HTML/CSS/JS Tauri v2 desktop app packaged as a standard Windows installer (`FerroLlama_0.1.0_x64-setup.exe`).
   - Pre-flight hardware & disk checks, automatic NVIDIA GPU vs. System RAM + CPU detection, model compatibility badges when browsing `.gguf` files, VRAM overflow offload prompt (Hybrid vs. Full RAM/CPU), system tray controls, single-instance lock, and persistent `%APPDATA%\ferrollama\config.json` settings.
6. **CLI, OpenAI HTTP Server & MCP Endpoint** (`src/main.rs`, `src/server.rs`):
   - Multi-turn `>>> ` interactive REPL with `/clear`, `/help`, and `/exit`.
   - Zero-dependency HTTP server (`--serve <port>`) exposing `GET /`, `GET /health`, `GET /v1/models`, `POST /v1/chat/completions` (SSE streaming & JSON), `POST /v1/completions`, and `POST /mcp` (plus `--mcp` stdio mode).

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
- **Note on Hardware Support:**
  - **NVIDIA GPUs (CUDA):** Supports **RTX 20, 30, 40, and 50 series** (`sm_75`, `sm_86`, `sm_89`, `sm_120`). CUDA 13.5 dropped `sm_61` (GTX 10-series Pascal), which automatically runs on System RAM + CPU unless built with CUDA 12.x (`CUDA_ARCH=sm_61`).
  - **CPU-Only / Intel & AMD:** Runs on any x86_64 CPU via AVX2+FMA or scalar fallback with zero CUDA requirement at runtime.

### Windows (Building from Source)
- **Visual Studio 2022** (or **Build Tools for Visual Studio 2022**) with the **Desktop development with C++** workload:
  - MSVC v143 C++ x64/x86 build tools (`cl.exe`, `link.exe`, `lib.exe`)
  - Windows 10/11 SDK (`kernel32.lib`)
- **Optional — NVIDIA CUDA Toolkit** (for GPU acceleration):
  - Required only when building with `--features cuda`.
  - If using the CUDA installer on Windows and **Nsight Visual Studio Edition** fails, choose **Custom (Advanced)** and uncheck `Nsight Visual Studio Edition` — only **`nvcc`**, **`CUDART`** (Runtime + Development), and **`CRT Development`** are needed (~1–2 GB installed; keep ~10–15 GB free on `C:` for installer staging).
  - Default `build.rs` compiles a multi-arch fatbin (`sm_75`, `sm_86`, `sm_89`, `sm_120`, `compute_120`). Override to a single architecture if needed:
    ```powershell
    $env:CUDA_ARCH = "sm_89" # e.g. Ada Lovelace (RTX 40-series)
    ```
- **Optional — Tauri CLI** (only for building the desktop `.exe` / NSIS installer):
  ```powershell
  cargo install tauri-cli --version "^2.0"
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
Start the server (use `--ctx 8192` or higher for OpenClaw skills with multi-tool schemas):
```powershell
.\target\release\ferrollama.exe -m models\lslm1-Q8_0.gguf --ngl 20 --ctx 8192 --serve 8080
```
Available endpoints on `http://127.0.0.1:8080` (localhost-only with `Host` & origin allowlist protection):
- `GET /` — Built-in MCP & HTTP tester (`assets/mcp.html`)
- `GET /health`
- `GET /v1/models`
- `POST /v1/chat/completions` (supports `stream: true`/`false`, OpenAI `tools`, `tool_choice`, `tool_calls`, `tool_call_id`, and `finish_reason: "tool_calls"`)
- `POST /v1/completions`
- `POST /mcp` (MCP JSON-RPC endpoint)

#### Connecting OpenClaw
1. Start FerroLlama via the Desktop App or CLI (`--serve 8080 --ctx 8192`).
2. Configure `openclaw.json` to point at `http://127.0.0.1:8080/v1`:
   - **What works:** Multi-turn chat, SSE streaming, OpenAI `tools` / `tool_choice` definitions, `<tool_call>` extraction with `finish_reason: "tool_calls"`, and `tool` result messages with `tool_call_id`.
   - **Model note:** Tool-calling reliability depends on using a GGUF model trained for `<tool_call>` / ChatML function calling (such as Qwen2.5-Instruct or similar).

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
# Run workspace unit tests (with CUDA)
cargo test --workspace --features cuda

# Build CPU-only release CLI binary (AVX2 + FMA fallback)
cargo build --release

# Build CLI binary with CUDA support (requires nvcc + MSVC on Windows)
cargo build --release --features cuda

# Build Windows Desktop App & NSIS Installer (target\release\bundle\nsis\FerroLlama_0.1.0_x64-setup.exe)
Set-Location src-tauri
cargo tauri build -- --features cuda
```
