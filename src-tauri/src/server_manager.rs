use std::collections::VecDeque;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::{self, JoinHandle};
use std::time::{Duration, Instant};

use ferrollama::backend::cpu_avx2::CpuAvx2Backend;
use ferrollama::backend::cuda::query_cuda_device;
use ferrollama::backend::Backend;
use ferrollama::gguf::GgufFile;
use ferrollama::model::Transformer;
use ferrollama::server::{self, ServerConfig};
use ferrollama::tokenizer::Tokenizer;
use serde::Serialize;

use crate::config::AppSettings;
use crate::preflight::{estimate_model_vram_fit, VramFitReport};

#[derive(Debug, Clone, Serialize)]
#[serde(tag = "kind")]
pub enum StartServerOutcome {
    Started { status: ServerStatus },
    NeedsOffload { vram: VramFitReport },
}

#[derive(Debug, Clone, Serialize, Default)]
pub struct ServerStatus {
    pub running: bool,
    pub port: u16,
    pub model_id: String,
    pub arch: String,
    pub layers: usize,
    pub gpu_layers: usize,
    pub output_gpu: bool,
    pub backend: String,
    pub gpu_name: Option<String>,
    pub vram_used_mb: usize,
    pub vram_total_mb: usize,
    pub last_error: Option<String>,
}

struct RunningServer {
    shutdown: Arc<AtomicBool>,
    handle: Option<JoinHandle<()>>,
}

#[derive(Clone)]
pub struct ServerManager {
    inner: Arc<Mutex<Option<RunningServer>>>,
    active_shutdown: Arc<Mutex<Option<Arc<AtomicBool>>>>,
    status: Arc<Mutex<ServerStatus>>,
    logs: Arc<Mutex<VecDeque<String>>>,
    vram_cache: Arc<Mutex<(Instant, Option<(String, usize, usize)>)>>,
}

impl ServerManager {
    pub fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(None)),
            active_shutdown: Arc::new(Mutex::new(None)),
            status: Arc::new(Mutex::new(ServerStatus::default())),
            logs: Arc::new(Mutex::new(VecDeque::with_capacity(200))),
            vram_cache: Arc::new(Mutex::new((
                Instant::now() - Duration::from_secs(60),
                None,
            ))),
        }
    }

    pub fn push_log(&self, line: &str) {
        let mut logs = self.logs.lock().unwrap_or_else(|e| e.into_inner());
        if logs.len() >= 200 {
            logs.pop_front();
        }
        logs.push_back(line.to_string());
    }

    pub fn get_logs(&self) -> Vec<String> {
        self.logs.lock().unwrap_or_else(|e| e.into_inner()).iter().cloned().collect()
    }

    pub fn get_status(&self) -> ServerStatus {
        let mut st = self.status.lock().unwrap_or_else(|e| e.into_inner()).clone();
        let mut cache = self.vram_cache.lock().unwrap_or_else(|e| e.into_inner());
        if cache.0.elapsed() >= Duration::from_secs(5) {
            cache.1 = query_cuda_device().map(|g| {
                (
                    g.name,
                    g.total_vram_mb.saturating_sub(g.free_vram_mb),
                    g.total_vram_mb,
                )
            });
            cache.0 = Instant::now();
        }
        if let Some((ref name, used, total)) = cache.1 {
            st.gpu_name = Some(name.clone());
            st.vram_used_mb = used;
            st.vram_total_mb = total;
        }
        st
    }

    pub fn start_with_choice(
        &self,
        settings: &AppSettings,
        offload_choice: Option<&str>,
    ) -> Result<StartServerOutcome, String> {
        if settings.model_path.trim().is_empty() {
            return Err("No GGUF model path configured. Select a model in Settings first.".into());
        }

        let effective_ngl = match offload_choice {
            Some("cpu") => 0,
            Some("hybrid") => {
                let fit = estimate_model_vram_fit(&settings.model_path)?;
                self.push_log(&format!(
                    "Hybrid offload selected: {} / {} layers on {}, rest in System RAM/CPU",
                    fit.fit_layers, fit.total_layers, fit.gpu_name
                ));
                fit.fit_layers
            }
            Some("force_gpu") => settings.n_gpu_layers.max(1),
            _ => {
                if settings.offload_mode == "cpu" {
                    0
                } else if settings.offload_mode == "hybrid" {
                    settings.n_gpu_layers
                } else {
                    let fit = estimate_model_vram_fit(&settings.model_path)?;
                    if fit.cuda_available && !fit.fits_completely {
                        self.push_log(&format!(
                            "Model needs ~{} MB VRAM, but {} only has {} MB free. Prompting user for RAM/CPU offload.",
                            fit.model_vram_mb, fit.gpu_name, fit.vram_free_mb
                        ));
                        return Ok(StartServerOutcome::NeedsOffload { vram: fit });
                    }
                    if fit.cuda_available {
                        settings.n_gpu_layers.max(99)
                    } else {
                        settings.n_gpu_layers
                    }
                }
            }
        };

        let status = self.start_with_ngl(settings, effective_ngl)?;
        Ok(StartServerOutcome::Started { status })
    }

    pub fn start_with_ngl(
        &self,
        settings: &AppSettings,
        n_gpu_layers: usize,
    ) -> Result<ServerStatus, String> {
        if settings.model_path.trim().is_empty() {
            return Err("No GGUF model path configured. Select a model in Settings first.".into());
        }
        self.stop();

        let model_path = settings.model_path.clone();
        let port = settings.port;
        let n_ctx = Some(settings.n_ctx);
        let max_tokens = settings.max_tokens;
        let sampler = settings.to_sampler_config();

        self.push_log(&format!("Loading model: {model_path}"));

        let shutdown = Arc::new(AtomicBool::new(false));
        *self.active_shutdown.lock().unwrap_or_else(|e| e.into_inner()) = Some(Arc::clone(&shutdown));
        let shutdown_bg = Arc::clone(&shutdown);
        let status_bg = Arc::clone(&self.status);
        let logs_bg = Arc::clone(&self.logs);
        let (tx, rx) = std::sync::mpsc::sync_channel::<Result<ServerStatus, String>>(1);

        let handle = thread::spawn(move || {
            let log_fn = |msg: &str| {
                let mut logs = logs_bg.lock().unwrap_or_else(|e| e.into_inner());
                if logs.len() >= 200 {
                    logs.pop_front();
                }
                logs.push_back(msg.to_string());
            };

            let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let gguf = match GgufFile::open(&model_path) {
                    Ok(g) => g,
                    Err(e) => {
                        let _ = tx.send(Err(format!("failed to open model: {e}")));
                        return;
                    }
                };
                let tokenizer = match Tokenizer::from_gguf(&gguf) {
                    Ok(t) => t,
                    Err(e) => {
                        let _ = tx.send(Err(format!("tokenizer error: {e}")));
                        return;
                    }
                };
                let model = match Transformer::from_gguf(&gguf, n_ctx, n_gpu_layers) {
                    Ok(m) => m,
                    Err(e) => {
                        let _ = tx.send(Err(format!("model load error: {e}")));
                        return;
                    }
                };

                let backend = CpuAvx2Backend::new();
                let backend_label = if model.gpu_layers_loaded > 0 {
                    format!("cuda+{}", backend.name())
                } else {
                    backend.name().to_string()
                };
                let model_id = server::model_id_from_path(&model_path);

                let initial_status = ServerStatus {
                    running: true,
                    port,
                    model_id: model_id.clone(),
                    arch: model.cfg.arch.clone(),
                    layers: model.cfg.n_layers,
                    gpu_layers: model.gpu_layers_loaded,
                    output_gpu: model.output.gpu.is_some(),
                    backend: backend_label,
                    gpu_name: None,
                    vram_used_mb: 0,
                    vram_total_mb: 0,
                    last_error: None,
                };
                *status_bg.lock().unwrap_or_else(|e| e.into_inner()) = initial_status.clone();
                log_fn(&format!(
                    "Loaded arch={} layers={} gpu_layers={} output_gpu={} backend={}",
                    initial_status.arch,
                    initial_status.layers,
                    initial_status.gpu_layers,
                    initial_status.output_gpu,
                    initial_status.backend
                ));
                let _ = tx.send(Ok(initial_status));

                let srv_cfg = ServerConfig {
                    port,
                    model_id,
                    default_max_tokens: max_tokens,
                    sampler,
                };
                if let Err(e) = server::serve_with_shutdown(
                    &model,
                    &tokenizer,
                    &backend,
                    &srv_cfg,
                    &shutdown_bg,
                    &log_fn,
                ) {
                    log_fn(&format!("server error: {e}"));
                    let mut st = status_bg.lock().unwrap_or_else(|e| e.into_inner());
                    st.last_error = Some(e.to_string());
                }
            }));

            if res.is_err() {
                let msg = "Inference thread recovered from an internal error.".to_string();
                log_fn(&msg);
                let _ = tx.send(Err(msg.clone()));
                let mut st = status_bg.lock().unwrap_or_else(|e| e.into_inner());
                st.last_error = Some(msg);
            }
            let mut st = status_bg.lock().unwrap_or_else(|e| e.into_inner());
            st.running = false;
        });

        let initial_status = rx
            .recv()
            .map_err(|_| "model loader thread exited unexpectedly".to_string())??;

        *self.inner.lock().unwrap_or_else(|e| e.into_inner()) = Some(RunningServer {
            shutdown,
            handle: Some(handle),
        });

        Ok(initial_status)
    }

    pub fn stop(&self) {
        if let Some(flag) = self.active_shutdown.lock().unwrap_or_else(|e| e.into_inner()).take() {
            flag.store(true, Ordering::SeqCst);
        }
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        if let Some(mut srv) = guard.take() {
            srv.shutdown.store(true, Ordering::SeqCst);
            if let Some(h) = srv.handle.take() {
                let _ = h.join();
            }
            self.push_log("Server stopped and VRAM/mmap released.");
        }
        let mut st = self.status.lock().unwrap_or_else(|e| e.into_inner());
        st.running = false;
    }
}
