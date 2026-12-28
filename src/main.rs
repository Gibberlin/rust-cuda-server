mod setup_gui;

use std::env;
use std::fs;
use std::io::{self, BufRead, Write};
use std::path::PathBuf;
use std::process;

use llama_rs_cuda::backend::cpu_avx2::CpuAvx2Backend;
use llama_rs_cuda::backend::cuda::is_cuda_compiled;
use llama_rs_cuda::backend::Backend;
use llama_rs_cuda::gguf::GgufFile;
use llama_rs_cuda::model::{KvCache, Transformer};
use llama_rs_cuda::sampler::{Sampler, SamplerConfig};
use llama_rs_cuda::tokenizer::Tokenizer;
use llama_rs_cuda::{server, tokenizer};

struct CliArgs {
    model_path: String,
    prompt: Option<String>,
    interactive: bool,
    serve_port: Option<u16>,
    mcp_stdio: bool,
    max_tokens: usize,
    n_ctx: Option<usize>,
    n_gpu_layers: usize,
    sampler: SamplerConfig,
}

fn find_gguf_models() -> Vec<PathBuf> {
    let mut found = Vec::new();
    for dir in ["models", "../models"] {
        if let Ok(entries) = fs::read_dir(dir) {
            for entry in entries.flatten() {
                let path = entry.path();
                if path.is_file()
                    && path.extension().and_then(|e| e.to_str()).map(|e| e.eq_ignore_ascii_case("gguf")).unwrap_or(false)
                {
                    found.push(path);
                }
            }
        }
        if !found.is_empty() {
            break;
        }
    }
    found.sort();
    found
}

fn select_model_interactively() -> Result<String, String> {
    let models = find_gguf_models();
    if models.is_empty() {
        return Err("No .gguf models found in models\\ (or ..\\models\\). Pass -m <model.gguf> or place a .gguf file in models\\.".to_string());
    }
    if models.len() == 1 {
        let chosen = models[0].to_string_lossy().into_owned();
        eprintln!("Using model: {chosen}");
        return Ok(chosen);
    }

    eprintln!("Available models:");
    for (idx, path) in models.iter().enumerate() {
        eprintln!("  [{}] {}", idx + 1, path.display());
    }
    loop {
        eprint!("Select a model [1-{}] (default: 1): ", models.len());
        let _ = io::stderr().flush();
        let mut line = String::new();
        if io::stdin().read_line(&mut line).map_err(|e| e.to_string())? == 0 {
            return Err("aborted".to_string());
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            return Ok(models[0].to_string_lossy().into_owned());
        }
        if let Ok(n) = trimmed.parse::<usize>() {
            if (1..=models.len()).contains(&n) {
                return Ok(models[n - 1].to_string_lossy().into_owned());
            }
        }
        eprintln!("Invalid selection.");
    }
}

#[derive(Default)]
struct SavedConfig {
    model_path: Option<String>,
    serve_port: Option<u16>,
    port: Option<u16>,
    max_tokens: Option<usize>,
    n_ctx: Option<usize>,
    n_gpu_layers: Option<usize>,
    temp: Option<f32>,
}

fn load_saved_config() -> SavedConfig {
    let mut candidates = Vec::new();
    if let Ok(exe) = env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("config.json"));
        }
    }
    candidates.push(PathBuf::from("config.json"));

    for path in candidates {
        let Ok(raw) = fs::read_to_string(&path) else {
            continue;
        };
        let Ok(val) = server::parse_json(&raw) else {
            continue;
        };
        let Some(obj) = val.as_object() else {
            continue;
        };
        let mode = obj.get("mode").and_then(server::JsonValue::as_str).unwrap_or("interactive");
        let port = obj.get("port").and_then(server::JsonValue::as_f64).map(|p| p as u16);
        let serve_port = if mode.eq_ignore_ascii_case("server") {
            Some(port.unwrap_or(8080))
        } else {
            None
        };
        return SavedConfig {
            model_path: obj.get("model_path").and_then(server::JsonValue::as_str).map(str::to_string),
            serve_port,
            port,
            max_tokens: obj.get("max_tokens").and_then(server::JsonValue::as_f64).map(|v| (v.max(1.0)) as usize),
            n_ctx: obj.get("n_ctx").and_then(server::JsonValue::as_f64).filter(|&v| v > 0.0).map(|v| v as usize),
            n_gpu_layers: obj.get("n_gpu_layers").and_then(server::JsonValue::as_f64).map(|v| (v.max(0.0)) as usize),
            temp: obj.get("temp").and_then(server::JsonValue::as_f64).map(|v| v as f32),
        };
    }
    SavedConfig::default()
}

fn default_config_path() -> PathBuf {
    if let Ok(exe) = env::current_exe() {
        if let Some(dir) = exe.parent() {
            return dir.join("config.json");
        }
    }
    PathBuf::from("config.json")
}

fn parse_args() -> Result<CliArgs, String> {
    let args: Vec<String> = env::args().collect();
    if args.iter().any(|a| a == "-h" || a == "--help") {
        return Err(
            "Usage: llama-rs-cuda [--setup] [-m <model.gguf>] [-p <prompt>] [-i|--interactive] [--serve <port>] [--mcp] [--foreground] [-n <max_tokens>] [--temp <f32>] [--top-k <usize>] [--top-p <f32>] [--min-p <f32>] [--ngl <usize>] [--ctx <usize>] [--seed <u64>]"
                .to_string(),
        );
    }

    let force_setup = args.iter().any(|a| a == "--setup");
    let headless_worker = args.iter().any(|a| a == "--headless-worker");
    let foreground = args.iter().any(|a| a == "--foreground") || headless_worker;
    let config_path = default_config_path();
    let has_model_flag = args.iter().any(|a| a == "-m" || a == "--model");

    if force_setup || (!has_model_flag && !config_path.exists() && !PathBuf::from("config.json").exists()) {
        if !setup_gui::run_setup_gui(&config_path)? {
            process::exit(0);
        }
    }

    let saved = load_saved_config();
    let mut model_path = saved.model_path;
    let mut prompt = None;
    let mut interactive = false;
    let mut serve_port = if has_model_flag { None } else { saved.serve_port };
    let mut explicit_serve = false;
    let mut mcp_stdio = false;
    let saved_port = saved.port.unwrap_or(8080);
    let mut max_tokens = saved.max_tokens.unwrap_or(256);
    let mut n_ctx = saved.n_ctx;
    let mut n_gpu_layers = saved.n_gpu_layers.unwrap_or_else(|| if is_cuda_compiled() { 99 } else { 0 });
    let mut sampler = SamplerConfig::default();
    if let Some(t) = saved.temp {
        sampler.temp = t;
    }

    let mut i = 1;
    while i < args.len() {
        let flag = args[i].as_str();
        let next = |idx: usize| -> Result<&str, String> {
            args.get(idx + 1)
                .map(|s| s.as_str())
                .ok_or_else(|| format!("missing value for {flag}"))
        };
        match flag {
            "--setup" | "--foreground" | "--headless-worker" => {
                i += 1;
            }
            "-m" | "--model" => {
                model_path = Some(next(i)?.to_string());
                i += 2;
            }
            "-p" | "--prompt" => {
                prompt = Some(next(i)?.to_string());
                i += 2;
            }
            "-i" | "--interactive" => {
                interactive = true;
                i += 1;
            }
            "--serve" => {
                serve_port = Some(next(i)?.parse().map_err(|_| "invalid --serve port")?);
                explicit_serve = true;
                i += 2;
            }
            "--mcp" => {
                mcp_stdio = true;
                i += 1;
            }
            "-n" | "--n-predict" => {
                max_tokens = next(i)?.parse().map_err(|_| "invalid -n")?;
                i += 2;
            }
            "--ctx" => {
                n_ctx = Some(next(i)?.parse().map_err(|_| "invalid --ctx")?);
                i += 2;
            }
            "--ngl" => {
                n_gpu_layers = next(i)?.parse().map_err(|_| "invalid --ngl")?;
                i += 2;
            }
            "--temp" => {
                sampler.temp = next(i)?.parse().map_err(|_| "invalid --temp")?;
                i += 2;
            }
            "--top-k" => {
                sampler.top_k = next(i)?.parse().map_err(|_| "invalid --top-k")?;
                i += 2;
            }
            "--top-p" => {
                sampler.top_p = next(i)?.parse().map_err(|_| "invalid --top-p")?;
                i += 2;
            }
            "--min-p" => {
                sampler.min_p = next(i)?.parse().map_err(|_| "invalid --min-p")?;
                i += 2;
            }
            "--seed" => {
                sampler.seed = next(i)?.parse().map_err(|_| "invalid --seed")?;
                i += 2;
            }
            other => return Err(format!("unknown argument: {other}")),
        }
    }

    let model_path = match model_path {
        Some(p) => p,
        None => select_model_interactively()?,
    };

    if !headless_worker && !explicit_serve && !interactive && !mcp_stdio && prompt.is_none() && !has_model_flag {
        eprintln!("Model: {model_path} (ngl={n_gpu_layers})");
        eprintln!("Select mode:");
        eprintln!("  [1] Interactive CLI Chat");
        eprintln!("  [2] MCP + OpenAI Server (http://127.0.0.1:{saved_port})");
        eprint!("Choice [1-2] (default: 1): ");
        let _ = io::stderr().flush();
        let mut choice = String::new();
        let _ = io::stdin().read_line(&mut choice);
        match choice.trim() {
            "2" => {
                serve_port = Some(saved_port);
                explicit_serve = true;
            }
            _ => {
                serve_port = None;
                interactive = true;
            }
        }
    }

    if let (Some(port), false, false) = (serve_port, explicit_serve, foreground) {
        if let Ok(exe) = env::current_exe() {
            let log_dir = exe.parent().map(PathBuf::from).unwrap_or_else(|| PathBuf::from("."));
            if let Err(e) = setup_gui::spawn_headless(&exe, &["--headless-worker"], &log_dir) {
                return Err(format!("failed to start headless server: {e}"));
            }
            eprintln!("Started llama-rs-cuda headlessly on http://127.0.0.1:{port} (logs: server.log)");
            process::exit(0);
        }
    }

    let interactive = interactive || (prompt.is_none() && serve_port.is_none() && !mcp_stdio);
    Ok(CliArgs {
        model_path,
        prompt,
        interactive,
        serve_port,
        mcp_stdio,
        max_tokens,
        n_ctx,
        n_gpu_layers,
        sampler,
    })
}

fn generate_turn(
    model: &Transformer,
    tokenizer: &Tokenizer,
    backend: &dyn Backend,
    kv: &mut KvCache,
    sampler: &mut Sampler,
    prompt: &str,
    max_tokens: usize,
    pos: &mut usize,
) {
    let formatted = tokenizer.format_chat_turn(prompt, *pos == 0);
    let tokens = tokenizer.encode(&formatted, *pos == 0);
    if tokens.is_empty() {
        return;
    }

    let mut logits = Vec::new();
    for &tok in &tokens {
        if *pos >= model.cfg.n_ctx {
            break;
        }
        logits = model.forward_token(backend, kv, tok, *pos);
        *pos += 1;
    }

    if logits.is_empty() {
        return;
    }

    let mut stdout = io::stdout();
    let mut decoder = tokenizer::StreamDecoder::new();
    for _ in 0..max_tokens {
        if *pos >= model.cfg.n_ctx {
            break;
        }
        let next_tok = sampler.sample(&logits);
        if Some(next_tok) == tokenizer.eos_id {
            break;
        }
        let piece = decoder.push(tokenizer, next_tok);
        if !piece.is_empty() {
            print!("{piece}");
            let _ = stdout.flush();
        }
        logits = model.forward_token(backend, kv, next_tok, *pos);
        *pos += 1;
    }
    let tail = decoder.finish();
    if !tail.is_empty() {
        print!("{tail}");
    }
    println!();
}

fn main() {
    let cli = match parse_args() {
        Ok(c) => c,
        Err(msg) => {
            eprintln!("{msg}");
            process::exit(1);
        }
    };

    let gguf = GgufFile::open(&cli.model_path).unwrap_or_else(|e| {
        eprintln!("failed to open {}: {e}", cli.model_path);
        process::exit(1);
    });
    let tokenizer = Tokenizer::from_gguf(&gguf).unwrap_or_else(|e| {
        eprintln!("failed to load tokenizer: {e}");
        process::exit(1);
    });
    let model = Transformer::from_gguf(&gguf, cli.n_ctx, cli.n_gpu_layers).unwrap_or_else(|e| {
        eprintln!("failed to load model: {e}");
        process::exit(1);
    });

    let backend = CpuAvx2Backend::new();
    let backend_label = if model.gpu_layers_loaded > 0 {
        format!("cuda+{}", backend.name())
    } else {
        backend.name().to_string()
    };
    eprintln!(
        "loaded arch={} layers={} gpu_layers={} output_gpu={} embd={} head={}/{} vocab={} ctx={} backend={} cuda_compiled={}",
        model.cfg.arch,
        model.cfg.n_layers,
        model.gpu_layers_loaded,
        model.output.gpu.is_some(),
        model.cfg.n_embd,
        model.cfg.n_head,
        model.cfg.n_head_kv,
        model.cfg.n_vocab,
        model.cfg.n_ctx,
        backend_label,
        is_cuda_compiled(),
    );

    if cli.mcp_stdio {
        let srv_cfg = server::ServerConfig {
            port: 0,
            model_id: server::model_id_from_path(&cli.model_path),
            default_max_tokens: cli.max_tokens,
            sampler: cli.sampler,
        };
        if let Err(e) = server::serve_mcp_stdio(&model, &tokenizer, &backend, &srv_cfg) {
            eprintln!("mcp error: {e}");
            process::exit(1);
        }
        return;
    }

    if let Some(port) = cli.serve_port {
        let srv_cfg = server::ServerConfig {
            port,
            model_id: server::model_id_from_path(&cli.model_path),
            default_max_tokens: cli.max_tokens,
            sampler: cli.sampler,
        };
        if let Err(e) = server::serve(&model, &tokenizer, &backend, &srv_cfg) {
            eprintln!("server error: {e}");
            process::exit(1);
        }
        return;
    }

    let kv_dim = model.cfg.n_head_kv * model.cfg.head_dim;
    let mut kv = KvCache::new(model.cfg.n_layers, model.cfg.n_ctx, kv_dim);
    let mut sampler = Sampler::new(cli.sampler);
    let mut pos = 0usize;

    if let Some(ref prompt) = cli.prompt {
        generate_turn(
            &model,
            &tokenizer,
            &backend,
            &mut kv,
            &mut sampler,
            prompt,
            cli.max_tokens,
            &mut pos,
        );
    }

    if !cli.interactive {
        return;
    }

    eprintln!("Interactive mode. Commands: /clear (reset context), /help, /exit");
    let stdin = io::stdin();
    let mut stdout = io::stdout();
    let mut line = String::new();

    loop {
        print!(">>> ");
        let _ = stdout.flush();
        line.clear();
        match stdin.lock().read_line(&mut line) {
            Ok(0) => break,
            Ok(_) => {}
            Err(e) => {
                eprintln!("stdin error: {e}");
                break;
            }
        }

        let input = line.trim();
        if input.is_empty() {
            continue;
        }
        match input {
            "/exit" | "/quit" => break,
            "/clear" | "/reset" => {
                kv = KvCache::new(model.cfg.n_layers, model.cfg.n_ctx, kv_dim);
                pos = 0;
                eprintln!("[context cleared]");
                continue;
            }
            "/help" => {
                eprintln!("Commands: /clear (reset conversation), /exit (quit)");
                continue;
            }
            _ => {}
        }

        if pos >= model.cfg.n_ctx {
            eprintln!("[context full — type /clear to reset]");
            continue;
        }

        generate_turn(
            &model,
            &tokenizer,
            &backend,
            &mut kv,
            &mut sampler,
            input,
            cli.max_tokens,
            &mut pos,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use llama_rs_cuda::quant::{
        dequantize_row_q4_0, dequantize_row_q4_k, dequantize_row_q6_k, dequantize_row_q8_0,
        f16_to_f32, f32_to_f16,
    };

    #[test]
    fn f16_roundtrip_basic() {
        for &v in &[0.0f32, 1.0, -1.0, 0.5, 3.5, -42.25] {
            let h = f32_to_f16(v);
            let back = f16_to_f32(h);
            assert!((v - back).abs() < 1e-2, "v={v} back={back}");
        }
    }

    #[test]
    fn q4_0_dequant_matches_layout() {
        let mut raw = [0u8; 18];
        let d = f32_to_f16(0.5);
        raw[0..2].copy_from_slice(&d.to_le_bytes());
        // nibble 8 -> 0, nibble 10 -> +2, nibble 6 -> -2
        raw[2] = (10 << 4) | 6;
        for b in &mut raw[3..18] {
            *b = (8 << 4) | 8;
        }
        let mut out = [0.0f32; 32];
        dequantize_row_q4_0(&raw, &mut out);
        assert!((out[0] - (-1.0)).abs() < 1e-4);
        assert!((out[16] - 1.0).abs() < 1e-4);
        assert!((out[1] - 0.0).abs() < 1e-4);
    }

    #[test]
    fn q8_0_dequant_matches_layout() {
        let mut raw = [0u8; 34];
        let d = f32_to_f16(0.25);
        raw[0..2].copy_from_slice(&d.to_le_bytes());
        raw[2] = 4u8;
        raw[3] = (-8i8) as u8;
        let mut out = [0.0f32; 32];
        dequantize_row_q8_0(&raw, &mut out);
        assert!((out[0] - 1.0).abs() < 1e-4);
        assert!((out[1] - (-2.0)).abs() < 1e-4);
    }

    #[test]
    fn q4_k_and_q6_k_dequant_basic() {
        let mut q4k = [0u8; 144];
        q4k[0..2].copy_from_slice(&f32_to_f16(1.0).to_le_bytes());
        q4k[2..4].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
        q4k[4] = 2; // sc1 = 2
        q4k[8] = 1; // m1 = 1
        q4k[16] = (4 << 4) | 3; // lo=3, hi=4
        let mut out = [0.0f32; 256];
        dequantize_row_q4_k(&q4k, &mut out);
        // out[0] = 1.0 * 2 * 3 - 0.5 * 1 = 5.5
        assert!((out[0] - 5.5).abs() < 1e-3);

        let mut q6k = [0u8; 210];
        q6k[208..210].copy_from_slice(&f32_to_f16(0.5).to_le_bytes());
        q6k[192] = 2u8; // scale[0] = 2
        q6k[0] = 0x05; // low nibble 5, qh=0 => q1 = 5 - 32 = -27
        let mut out6 = [0.0f32; 256];
        dequantize_row_q6_k(&q6k, &mut out6);
        // out6[0] = 0.5 * 2 * (-27) = -27.0
        assert!((out6[0] - (-27.0)).abs() < 1e-3);
    }

    #[test]
    fn sampler_greedy_picks_max() {
        let mut s = Sampler::new(SamplerConfig {
            temp: 0.0,
            ..Default::default()
        });
        assert_eq!(s.sample(&[-1.0, 3.5, 2.0, 0.0]), 1);
    }

    #[test]
    fn cpu_backend_rmsnorm_and_silu() {
        let backend = CpuAvx2Backend::new();
        let x = [3.0f32, 4.0];
        let w = [1.0f32, 2.0];
        let mut out = [0.0f32; 2];
        backend.rmsnorm(&x, &w, 0.0, &mut out);
        let rms = ((9.0f32 + 16.0) / 2.0).sqrt();
        assert!((out[0] - (3.0 / rms)).abs() < 1e-5);
        assert!((out[1] - (8.0 / rms)).abs() < 1e-5);

        let mut gate = [0.0f32, 2.0];
        let up = [5.0f32, 3.0];
        backend.silu_mul_inplace(&mut gate, &up);
        assert!((gate[0] - 0.0).abs() < 1e-5);
        let expected = (2.0f32 / (1.0 + (-2.0f32).exp())) * 3.0;
        assert!((gate[1] - expected).abs() < 1e-5);
    }

    #[test]
    fn bpe_pretokenize_matches_spark() {
        let chunks = tokenizer::bpe_pretokenize("  hello, there! 2026\r\n");
        assert_eq!(chunks, vec![" ", " hello", ",", " there", "!", " ", "202", "6", "\r", "\n"]);
    }
}
