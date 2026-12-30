use std::env;
use std::fs;
use std::path::PathBuf;

use ferrollama::backend::cuda::query_cuda_device;
use ferrollama::sampler::SamplerConfig;
use serde::{Deserialize, Serialize};

fn default_offload_mode() -> String {
    "gpu".to_string()
}

#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct AppSettings {
    pub model_path: String,
    pub port: u16,
    pub auto_start_server: bool,
    #[serde(default = "default_offload_mode")]
    pub offload_mode: String,
    pub n_gpu_layers: usize,
    pub n_ctx: usize,
    pub max_tokens: usize,
    pub temp: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub repeat_penalty: f32,
    pub seed: u64,
    pub minimize_to_tray: bool,
    pub launch_on_startup: bool,
}

impl Default for AppSettings {
    fn default() -> Self {
        let has_nvidia = query_cuda_device().is_some();
        Self {
            model_path: String::new(),
            port: 8080,
            auto_start_server: false,
            offload_mode: if has_nvidia {
                "gpu".to_string()
            } else {
                "cpu".to_string()
            },
            n_gpu_layers: if has_nvidia { 99 } else { 0 },
            n_ctx: 2048,
            max_tokens: 256,
            temp: 0.7,
            top_k: 40,
            top_p: 0.9,
            min_p: 0.05,
            repeat_penalty: 1.1,
            seed: 0x9E37_79B9_7F4A_7C15,
            minimize_to_tray: true,
            launch_on_startup: false,
        }
    }
}

impl AppSettings {
    pub fn to_sampler_config(&self) -> SamplerConfig {
        SamplerConfig {
            temp: self.temp,
            top_k: self.top_k,
            top_p: self.top_p,
            min_p: self.min_p,
            repeat_penalty: self.repeat_penalty,
            repeat_last_n: 64,
            seed: self.seed,
        }
    }
}

pub fn config_file_path() -> PathBuf {
    let base = env::var_os("APPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    base.join("ferrollama").join("config.json")
}

fn legacy_config_file_path() -> PathBuf {
    let base = env::var_os("APPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    base.join("llama-rs-cuda").join("config.json")
}

pub fn load_settings() -> AppSettings {
    let path = config_file_path();
    let raw = fs::read_to_string(&path)
        .or_else(|_| fs::read_to_string(legacy_config_file_path()))
        .ok();
    let mut settings = raw
        .and_then(|s| serde_json::from_str::<AppSettings>(s.trim_start_matches('\u{feff}')).ok())
        .unwrap_or_default();
    let has_nvidia = query_cuda_device().is_some();
    if !has_nvidia {
        settings.offload_mode = "cpu".to_string();
        settings.n_gpu_layers = 0;
    } else if settings.offload_mode == "gpu" && settings.n_gpu_layers == 0 {
        settings.n_gpu_layers = 99;
    }
    settings
}

pub fn save_settings(settings: &AppSettings) -> Result<(), String> {
    let path = config_file_path();
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(|e| format!("failed to create config dir: {e}"))?;
    }
    let json = serde_json::to_string_pretty(settings)
        .map_err(|e| format!("failed to serialize settings: {e}"))?;
    fs::write(&path, json).map_err(|e| format!("failed to write config.json: {e}"))
}
