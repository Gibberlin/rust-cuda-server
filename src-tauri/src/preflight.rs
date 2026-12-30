use std::path::Path;

use ferrollama::backend::cpu_avx2::CpuAvx2Backend;
use ferrollama::backend::cuda::{is_cuda_compiled, query_cuda_device};
use ferrollama::backend::Backend;
use ferrollama::gguf::GgufFile;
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
    pub system_ram_free_mb: usize,
    pub system_ram_total_mb: usize,
    pub free_disk_gb: f64,
    pub checks: Vec<PreflightCheck>,
}

#[derive(Debug, Clone, Serialize)]
pub struct ModelValidationInfo {
    pub valid: bool,
    pub arch: String,
    pub tensor_count: usize,
    pub model_size_mb: usize,
    pub fits_cpu_ram: bool,
    pub ram_free_mb: usize,
    pub ram_total_mb: usize,
    pub cuda_available: bool,
    pub gpu_name: Option<String>,
    pub fits_full_gpu: bool,
    pub fit_gpu_layers: usize,
    pub total_layers: usize,
    pub message: String,
    pub compatibility_summary: String,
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
            name: "NVIDIA Dedicated GPU (CUDA)".into(),
            passed: cuda_available,
            required: false,
            detail: match &gpu_info {
                Some(g) => format!("{} ({} MB free / {} MB total VRAM)", g.name, g.free_vram_mb, g.total_vram_mb),
                None => "No NVIDIA CUDA GPU detected — running in System RAM + CPU mode".into(),
            },
            fix_hint: if cuda_available {
                None
            } else {
                Some("NVIDIA RTX 20/30/40/50 GPU is optional. Your CPU + System RAM will run models automatically.".into())
            },
        });
    } else {
        checks.push(PreflightCheck {
            name: "NVIDIA Dedicated GPU (CUDA)".into(),
            passed: true,
            required: false,
            detail: "Built in CPU-only mode".into(),
            fix_hint: None,
        });
    }

    let (system_ram_free_mb, system_ram_total_mb) = query_system_ram_mb().unwrap_or((0, 0));
    if system_ram_total_mb > 0 {
        checks.push(PreflightCheck {
            name: "System Memory (RAM)".into(),
            passed: system_ram_free_mb >= 1024,
            required: false,
            detail: format!(
                "{:.1} GB free / {:.1} GB total",
                system_ram_free_mb as f64 / 1024.0,
                system_ram_total_mb as f64 / 1024.0
            ),
            fix_hint: if system_ram_free_mb >= 1024 {
                None
            } else {
                Some("Close unused applications to free up System RAM for model loading.".into())
            },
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
        system_ram_free_mb,
        system_ram_total_mb,
        free_disk_gb,
        checks,
    }
}

pub fn validate_model(path: &str) -> ModelValidationInfo {
    let p = Path::new(path);
    let (ram_free_mb, ram_total_mb) = query_system_ram_mb().unwrap_or((0, 0));
    let gpu_info = query_cuda_device();
    let cuda_available = gpu_info.is_some();
    let gpu_name = gpu_info.as_ref().map(|g| g.name.clone());

    if !p.exists() {
        return ModelValidationInfo {
            valid: false,
            arch: String::new(),
            tensor_count: 0,
            model_size_mb: 0,
            fits_cpu_ram: false,
            ram_free_mb,
            ram_total_mb,
            cuda_available,
            gpu_name,
            fits_full_gpu: false,
            fit_gpu_layers: 0,
            total_layers: 0,
            message: format!("Model file not found: {path}"),
            compatibility_summary: String::new(),
        };
    }

    let file_size_mb = std::fs::metadata(p)
        .map(|m| (m.len() / (1024 * 1024)) as usize)
        .unwrap_or(0);

    match GgufFile::open(p) {
        Ok(gguf) => {
            let arch = gguf.arch().to_string();
            let supported_arch = matches!(
                arch.as_str(),
                "llama"
                    | "qwen2"
                    | "qwen3"
                    | "spark2_5"
                    | "gemma"
                    | "gemma2"
                    | "gemma3"
                    | "phi3"
                    | "mistral"
                    | "starcoder2"
                    | "granite"
                    | "olmo2"
            );
            if !supported_arch {
                return ModelValidationInfo {
                    valid: false,
                    arch: arch.clone(),
                    tensor_count: gguf.tensors.len(),
                    model_size_mb: file_size_mb,
                    fits_cpu_ram: false,
                    ram_free_mb,
                    ram_total_mb,
                    cuda_available,
                    gpu_name,
                    fits_full_gpu: false,
                    fit_gpu_layers: 0,
                    total_layers: 0,
                    message: format!("Unsupported GGUF architecture '{arch}'"),
                    compatibility_summary: String::new(),
                };
            }

            let fit = estimate_model_vram_fit(path).ok();
            let (fits_full_gpu, fit_gpu_layers, total_layers) = match &fit {
                Some(f) => (f.fits_completely, f.fit_layers, f.total_layers),
                None => (false, 0, 0),
            };
            let fits_cpu_ram = ram_free_mb == 0 || file_size_mb + 256 <= ram_free_mb;

            let gpu_text = if !cuda_available {
                "No NVIDIA GPU (runs on System RAM + CPU)".to_string()
            } else if fits_full_gpu {
                format!("Full NVIDIA GPU Offload ({fit_gpu_layers}/{total_layers} layers in VRAM)")
            } else if fit_gpu_layers > 0 {
                format!("Partial GPU + RAM Hybrid ({fit_gpu_layers}/{total_layers} layers in VRAM)")
            } else {
                "Too large for VRAM (runs on System RAM + CPU)".to_string()
            };
            let ram_text = if fits_cpu_ram {
                format!("System RAM + CPU Ready ({file_size_mb} MB / {ram_free_mb} MB free RAM)")
            } else {
                format!("Low System RAM ({file_size_mb} MB needed, {ram_free_mb} MB free)")
            };

            ModelValidationInfo {
                valid: true,
                arch: arch.clone(),
                tensor_count: gguf.tensors.len(),
                model_size_mb: file_size_mb,
                fits_cpu_ram,
                ram_free_mb,
                ram_total_mb,
                cuda_available,
                gpu_name,
                fits_full_gpu,
                fit_gpu_layers,
                total_layers,
                message: format!("Valid GGUF v{} ({arch}, {} tensors, {file_size_mb} MB)", gguf.version, gguf.tensors.len()),
                compatibility_summary: format!("{gpu_text} • {ram_text}"),
            }
        }
        Err(e) => ModelValidationInfo {
            valid: false,
            arch: String::new(),
            tensor_count: 0,
            model_size_mb: file_size_mb,
            fits_cpu_ram: false,
            ram_free_mb,
            ram_total_mb,
            cuda_available,
            gpu_name,
            fits_full_gpu: false,
            fit_gpu_layers: 0,
            total_layers: 0,
            message: format!("{e}"),
            compatibility_summary: String::new(),
        },
    }
}

#[cfg(windows)]
fn query_system_ram_mb() -> Option<(usize, usize)> {
    #[repr(C)]
    struct MemoryStatusEx {
        dw_length: u32,
        dw_memory_load: u32,
        ull_total_phys: u64,
        ull_avail_phys: u64,
        ull_total_page_file: u64,
        ull_avail_page_file: u64,
        ull_total_virtual: u64,
        ull_avail_virtual: u64,
        ull_avail_extended_virtual: u64,
    }
    #[link(name = "kernel32")]
    extern "system" {
        fn GlobalMemoryStatusEx(lp_buffer: *mut MemoryStatusEx) -> i32;
    }

    let mut st = MemoryStatusEx {
        dw_length: std::mem::size_of::<MemoryStatusEx>() as u32,
        dw_memory_load: 0,
        ull_total_phys: 0,
        ull_avail_phys: 0,
        ull_total_page_file: 0,
        ull_avail_page_file: 0,
        ull_total_virtual: 0,
        ull_avail_virtual: 0,
        ull_avail_extended_virtual: 0,
    };
    let ok = unsafe { GlobalMemoryStatusEx(&mut st) };
    if ok != 0 {
        Some((
            (st.ull_avail_phys / (1024 * 1024)) as usize,
            (st.ull_total_phys / (1024 * 1024)) as usize,
        ))
    } else {
        None
    }
}

#[cfg(not(windows))]
fn query_system_ram_mb() -> Option<(usize, usize)> {
    Some((8192, 16384))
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
