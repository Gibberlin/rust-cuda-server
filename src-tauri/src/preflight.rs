use std::path::Path;

use llama_rs_cuda::backend::cpu_avx2::CpuAvx2Backend;
use llama_rs_cuda::backend::cuda::{is_cuda_compiled, query_cuda_device};
use llama_rs_cuda::backend::Backend;
use llama_rs_cuda::gguf::GgufFile;
use serde::Serialize;

#[derive(Debug, Clone, Serialize)]
pub struct PreflightCheck {
    pub name: String,
    pub passed: bool,
    pub required: bool,
    pub detail: String,
    pub fix_hint: Option<String>,
}

#[derive(Debug, Clone, Serialize)]
pub struct PreflightReport {
    pub all_required_passed: bool,
    pub cuda_compiled: bool,
    pub cuda_available: bool,
    pub gpu_name: Option<String>,
    pub vram_total_mb: usize,
    pub vram_free_mb: usize,
    pub avx2_available: bool,
    pub free_disk_gb: f64,
    pub checks: Vec<PreflightCheck>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelValidationInfo {
    pub valid: bool,
    pub arch: String,
    pub tensor_count: usize,
    pub message: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct VramFitReport {
    pub fits_completely: bool,
    pub cuda_available: bool,
    pub gpu_name: String,
    pub vram_total_mb: usize,
    pub vram_free_mb: usize,
    pub model_vram_mb: usize,
    pub total_layers: usize,
    pub fit_layers: usize,
    pub offload_to_ram_mb: usize,
}

pub fn estimate_model_vram_fit(model_path: &str) -> Result<VramFitReport, String> {
    let p = Path::new(model_path);
    let gguf = GgufFile::open(p).map_err(|e| format!("failed to open model: {e}"))?;
    let arch = gguf.arch().to_string();
    let n_layers = gguf
        .metadata
        .get(&format!("{arch}.block_count"))
        .and_then(|v| v.as_usize())
        .unwrap_or(0);

    let output_bytes: usize = gguf
        .tensors
        .get("output.weight")
        .or_else(|| gguf.tensors.get("token_embd.weight"))
        .map(|t| t.n_bytes)
        .unwrap_or(0);

    let mut layer_bytes = vec![0usize; n_layers];
    for (name, info) in &gguf.tensors {
        if let Some(rest) = name.strip_prefix("blk.") {
            if let Some((idx_str, _)) = rest.split_once('.') {
                if let Ok(idx) = idx_str.parse::<usize>() {
                    if idx < n_layers {
                        layer_bytes[idx] += info.n_bytes;
                    }
                }
            }
        }
    }

    let total_layers_bytes: usize = layer_bytes.iter().sum();
    let total_weights_bytes = total_layers_bytes + output_bytes;
    let headroom_mb = 128usize;
    let model_vram_mb = (total_weights_bytes / (1024 * 1024)) + headroom_mb;

    let Some(gpu) = query_cuda_device() else {
        return Ok(VramFitReport {
            fits_completely: false,
            cuda_available: false,
            gpu_name: "None".into(),
            vram_total_mb: 0,
            vram_free_mb: 0,
            model_vram_mb,
            total_layers: n_layers,
            fit_layers: 0,
            offload_to_ram_mb: total_weights_bytes / (1024 * 1024),
        });
    };

    let budget_bytes = gpu.free_vram_mb.saturating_sub(headroom_mb) * 1024 * 1024;
    let fits_completely = total_weights_bytes <= budget_bytes;

    let mut used = 0usize;
    let mut fit_layers = 0usize;
    if fits_completely {
        fit_layers = n_layers;
    } else {
        for &lb in &layer_bytes {
            if used + lb <= budget_bytes {
                used += lb;
                fit_layers += 1;
            } else {
                break;
            }
        }
    }

    let gpu_used_bytes = if fits_completely { total_weights_bytes } else { used };
    let offload_to_ram_mb = total_weights_bytes.saturating_sub(gpu_used_bytes) / (1024 * 1024);

    Ok(VramFitReport {
        fits_completely,
        cuda_available: true,
        gpu_name: gpu.name,
        vram_total_mb: gpu.total_vram_mb,
        vram_free_mb: gpu.free_vram_mb,
        model_vram_mb,
        total_layers: n_layers,
        fit_layers,
        offload_to_ram_mb,
    })
}

pub fn run_preflight_checks(min_disk_gb: f64, model_path: Option<&str>) -> PreflightReport {
    let mut checks = Vec::new();
    let cuda_compiled = is_cuda_compiled();
    let gpu_info = query_cuda_device();
    let cuda_available = gpu_info.is_some();

    let (gpu_name, vram_total_mb, vram_free_mb) = match &gpu_info {
        Some(info) => (Some(info.name.clone()), info.total_vram_mb, info.free_vram_mb),
        None => (None, 0, 0),
    };

    if cuda_compiled {
        checks.push(PreflightCheck {
            name: "NVIDIA CUDA GPU & Runtime".into(),
            passed: cuda_available,
            required: false,
            detail: match &gpu_info {
                Some(g) => format!("{} ({} MB free / {} MB total VRAM)", g.name, g.free_vram_mb, g.total_vram_mb),
                None => "CUDA binary compiled, but no compatible NVIDIA GPU/driver detected".into(),
            },
            fix_hint: if cuda_available {
                None
            } else {
                Some("Install/update the NVIDIA GeForce/RTX driver or set GPU Layers to 0 for CPU mode.".into())
            },
        });
    } else {
        checks.push(PreflightCheck {
            name: "NVIDIA CUDA Support".into(),
            passed: true,
            required: false,
            detail: "Built in CPU-only mode (build with --features cuda for RTX GPU acceleration)".into(),
            fix_hint: None,
        });
    }

    let cpu_backend = CpuAvx2Backend::new();
    let avx2_available = cpu_backend.name().contains("avx2");
    checks.push(PreflightCheck {
        name: "x86_64 CPU Backend".into(),
        passed: true,
        required: true,
        detail: format!("Detected backend: {}", cpu_backend.name()),
        fix_hint: None,
    });

    let check_path = model_path
        .filter(|s| !s.trim().is_empty())
        .map(Path::new)
        .and_then(|p| p.parent())
        .filter(|p| p.exists())
        .unwrap_or_else(|| Path::new("."));

    let free_disk_gb = query_free_disk_gb(check_path).unwrap_or(0.0);
    let disk_ok = free_disk_gb >= min_disk_gb;
    checks.push(PreflightCheck {
        name: "Available Disk Space".into(),
        passed: disk_ok,
        required: true,
        detail: format!("{free_disk_gb:.2} GB free (minimum {min_disk_gb:.1} GB)"),
        fix_hint: if disk_ok {
            None
        } else {
            Some(format!("Free up at least {min_disk_gb:.1} GB of disk space on the model/app drive."))
        },
    });

    if let Some(mp) = model_path.filter(|s| !s.trim().is_empty()) {
        let m_res = validate_model(mp);
        checks.push(PreflightCheck {
            name: "GGUF Model File".into(),
            passed: m_res.valid,
            required: false,
            detail: m_res.message,
            fix_hint: if m_res.valid {
                None
            } else {
                Some("Select a valid GGUF v3 model (llama, qwen2, or spark2_5; F32/F16/BF16/Q8_0/Q4_0/Q4_K/Q6_K).".into())
            },
        });
    }

    let all_required_passed = checks.iter().filter(|c| c.required).all(|c| c.passed);

    PreflightReport {
        all_required_passed,
        cuda_compiled,
        cuda_available,
        gpu_name,
        vram_total_mb,
        vram_free_mb,
        avx2_available,
        free_disk_gb,
        checks,
    }
}

pub fn validate_model(path: &str) -> ModelValidationInfo {
    let p = Path::new(path);
    if !p.exists() {
        return ModelValidationInfo {
            valid: false,
            arch: String::new(),
            tensor_count: 0,
            message: format!("Model file not found: {path}"),
        };
    }

    match GgufFile::open(p) {
        Ok(gguf) => {
            let arch = gguf.arch().to_string();
            let supported_arch = matches!(arch.as_str(), "llama" | "qwen2" | "spark2_5");
            if !supported_arch {
                return ModelValidationInfo {
                    valid: false,
                    arch: arch.clone(),
                    tensor_count: gguf.tensors.len(),
                    message: format!("Unsupported GGUF architecture '{arch}' (supported: llama, qwen2, spark2_5)"),
                };
            }
            ModelValidationInfo {
                valid: true,
                arch: arch.clone(),
                tensor_count: gguf.tensors.len(),
                message: format!("Valid GGUF v{} ({arch}, {} tensors)", gguf.version, gguf.tensors.len()),
            }
        }
        Err(e) => ModelValidationInfo {
            valid: false,
            arch: String::new(),
            tensor_count: 0,
            message: format!("{e}"),
        },
    }
}

#[cfg(windows)]
fn query_free_disk_gb(path: &Path) -> Option<f64> {
    use std::os::windows::ffi::OsStrExt;
    #[link(name = "kernel32")]
    extern "system" {
        fn GetDiskFreeSpaceExW(
            lp_directory_name: *const u16,
            lp_free_bytes_available_to_caller: *mut u64,
            lp_total_number_of_bytes: *mut u64,
            lp_total_number_of_free_bytes: *mut u64,
        ) -> i32;
    }

    let wide: Vec<u16> = path
        .as_os_str()
        .encode_wide()
        .chain(std::iter::once(0))
        .collect();
    let mut avail: u64 = 0;
    let mut total: u64 = 0;
    let mut free: u64 = 0;
    let ok = unsafe { GetDiskFreeSpaceExW(wide.as_ptr(), &mut avail, &mut total, &mut free) };
    if ok != 0 {
        Some((avail as f64) / (1024.0 * 1024.0 * 1024.0))
    } else {
        None
    }
}

#[cfg(not(windows))]
fn query_free_disk_gb(_path: &Path) -> Option<f64> {
    Some(100.0)
}
