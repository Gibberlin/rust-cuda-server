const { invoke } = window.__TAURI__.core;
const { listen } = window.__TAURI__.event;

const $ = (id) => document.getElementById(id);

let currentSettings = null;
let currentStatus = null;
let lastLogsText = "";
let isStreamingChat = false;
let activeChatAbort = null;
const chatHistory = [];

function switchView(name) {
  document.querySelectorAll(".view").forEach((v) => v.classList.remove("active"));
  document.querySelectorAll(".nav-btn").forEach((b) => b.classList.remove("active"));
  $(`view-${name}`).classList.add("active");
  const btn = document.querySelector(`.nav-btn[data-view="${name}"]`);
  if (btn) btn.classList.add("active");
}

document.querySelectorAll(".nav-btn").forEach((btn) => {
  btn.addEventListener("click", () => switchView(btn.dataset.view));
});

async function refreshPreflight() {
  const report = await invoke("run_preflight", { modelPath: null });
  const hw = report.gpu_name
    ? `${report.gpu_name} (${report.vram_total_mb} MB VRAM)`
    : `Intel/AMD CPU + ${(report.system_ram_free_mb / 1024).toFixed(1)} GB free RAM`;
  $("sidebarHw").textContent = `${hw}\nDisk free: ${report.free_disk_gb.toFixed(1)} GB`;

  const modeSelect = $("setOffloadMode");
  const gpuOpt = modeSelect.querySelector('option[value="gpu"]');
  const hybridOpt = modeSelect.querySelector('option[value="hybrid"]');
  if (gpuOpt && hybridOpt) {
    gpuOpt.disabled = !report.cuda_available;
    hybridOpt.disabled = !report.cuda_available;
    gpuOpt.textContent = report.cuda_available
      ? "NVIDIA Dedicated GPU (Default)"
      : "NVIDIA Dedicated GPU (Not detected)";
    hybridOpt.textContent = report.cuda_available
      ? "Hybrid (NVIDIA GPU + RAM/CPU)"
      : "Hybrid (No NVIDIA GPU)";
    if (!report.cuda_available) {
      modeSelect.value = "cpu";
      $("setNgl").value = 0;
    }
  }

  const list = $("checksList");
  list.innerHTML = "";
  for (const c of report.checks) {
    const card = document.createElement("div");
    card.className = "check-card";
    const badgeClass = c.passed ? "pass" : c.required ? "fail" : "warn";
    const badgeText = c.passed ? "PASS" : c.required ? "FAIL" : "WARN";
    card.innerHTML = `
      <div>
        <div class="check-title">${c.name}</div>
        <div class="check-detail">${c.detail}</div>
        ${c.fix_hint ? `<div class="check-hint">Fix: ${c.fix_hint}</div>` : ""}
      </div>
      <span class="badge ${badgeClass}">${badgeText}</span>
    `;
    list.appendChild(card);
  }

  if (!report.all_required_passed) {
    $("preflightTitle").textContent = "Requirements Not Met";
    $("preflightAlert").classList.remove("hidden");
    switchView("preflight");
  } else {
    $("preflightTitle").textContent = "System Requirements Check";
    $("preflightAlert").classList.add("hidden");
  }
  return report;
}

async function refreshStatusAndLogs() {
  if (isStreamingChat) return;
  const [st, logs] = await Promise.all([invoke("get_status"), invoke("get_logs")]);
  currentStatus = st;

  const running = st.running;
  $("sidebarDot").className = `dot ${running ? "running" : "stopped"}`;
  $("sidebarStatusText").textContent = running ? `Running :${st.port}` : "Server Stopped";
  $("cardStatus").textContent = running ? `Running (:${st.port})` : "Stopped";
  $("cardBackend").textContent = st.backend || "—";
  $("cardGpuLayers").textContent = st.layers
    ? `${st.gpu_layers}/${st.layers}${st.output_gpu ? " + LM Head" : ""}${
        st.gpu_name && st.vram_total_mb ? `\n${st.vram_used_mb} / ${st.vram_total_mb} MB VRAM` : ""
      }`
    : "—";
  $("cardEndpoints").textContent = running
    ? `http://127.0.0.1:${st.port}/v1/chat/completions\nhttp://127.0.0.1:${st.port}/mcp`
    : "—";
  $("dashModelLabel").textContent = st.model_id
    ? `${st.model_id} (${st.arch})`
    : currentSettings?.model_path || "No model selected — configure in Settings";

  $("btnStart").disabled = running;
  $("btnStop").disabled = !running;
  $("btnRestart").disabled = !running;

  if (st.last_error) {
    $("dashError").textContent = st.last_error;
    $("dashError").classList.remove("hidden");
  } else {
    $("dashError").classList.add("hidden");
  }

  const joinedLogs = logs.join("\n");
  if (joinedLogs !== lastLogsText) {
    lastLogsText = joinedLogs;
    const box = $("logsBox");
    box.textContent = joinedLogs;
    box.scrollTop = box.scrollHeight;
  }
}

async function loadSettingsIntoForm() {
  const s = await invoke("get_settings");
  currentSettings = s;
  $("setModelPath").value = s.model_path || "";
  $("setPort").value = s.port;
  $("setCtx").value = s.n_ctx;
  $("setOffloadMode").value = s.offload_mode || "gpu";
  $("setNgl").value = s.n_gpu_layers;
  $("setAutoStart").checked = s.auto_start_server;
  $("setMinTray").checked = s.minimize_to_tray;
  $("setAutostartOs").checked = s.launch_on_startup;
  $("setMaxTokens").value = s.max_tokens;
  $("setTemp").value = s.temp;
  $("setTopK").value = s.top_k;
  $("setTopP").value = s.top_p;
  $("setMinP").value = s.min_p;
  $("setRepeatPenalty").value = s.repeat_penalty;
  $("setSeed").value = s.seed;

  if (s.model_path) {
    await validateModelField(s.model_path);
  }
}

async function validateModelField(path) {
  const el = $("modelValidation");
  const compat = $("modelCompatBox");
  if (!path.trim()) {
    el.textContent = "";
    el.className = "hint";
    compat.classList.add("hidden");
    compat.innerHTML = "";
    return;
  }
  const res = await invoke("check_model", { path });
  el.textContent = res.message;
  el.className = `hint ${res.valid ? "ok" : "err"}`;

  if (!res.valid) {
    compat.classList.add("hidden");
    compat.innerHTML = "";
    return;
  }

  const gpuBadge = !res.cuda_available
    ? `<span class="badge warn">CPU Only</span>`
    : res.fits_full_gpu
      ? `<span class="badge pass">Full GPU (${res.fit_gpu_layers}/${res.total_layers})</span>`
      : res.fit_gpu_layers > 0
        ? `<span class="badge warn">Hybrid (${res.fit_gpu_layers}/${res.total_layers} GPU)</span>`
        : `<span class="badge warn">CPU + RAM</span>`;

  const ramBadge = res.fits_cpu_ram
    ? `<span class="badge pass">RAM Ready</span>`
    : `<span class="badge fail">Low RAM</span>`;

  compat.innerHTML = `
    <div class="compat-row">
      <span><strong>NVIDIA GPU:</strong> ${res.cuda_available ? (res.gpu_name || "CUDA GPU") : "Not detected"}</span>
      ${gpuBadge}
    </div>
    <div class="compat-row">
      <span><strong>System RAM + CPU:</strong> ${res.model_size_mb} MB model / ${res.ram_free_mb} MB free</span>
      ${ramBadge}
    </div>
  `;
  compat.classList.remove("hidden");
}

function collectSettingsFromForm() {
  const mode = $("setOffloadMode").value || "gpu";
  let ngl = Number($("setNgl").value);
  if (mode === "cpu") ngl = 0;
  else if (mode === "gpu" && (!ngl || ngl <= 0)) ngl = 99;
  return {
    model_path: $("setModelPath").value.trim(),
    port: Number($("setPort").value) || 8080,
    auto_start_server: $("setAutoStart").checked,
    offload_mode: mode,
    n_gpu_layers: ngl,
    n_ctx: Number($("setCtx").value) || 2048,
    max_tokens: Number($("setMaxTokens").value) || 256,
    temp: Number($("setTemp").value),
    top_k: Number($("setTopK").value),
    top_p: Number($("setTopP").value),
    min_p: Number($("setMinP").value),
    repeat_penalty: Number($("setRepeatPenalty").value),
    seed: Number($("setSeed").value),
    minimize_to_tray: $("setMinTray").checked,
    launch_on_startup: $("setAutostartOs").checked,
  };
}

function showSettingsAlert(text, ok = true) {
  const el = $("settingsMsg");
  el.textContent = text;
  el.className = `alert ${ok ? "ok" : "error"}`;
}

$("btnRecheck").addEventListener("click", refreshPreflight);

$("btnBrowseModel").addEventListener("click", async () => {
  const picked = await invoke("pick_model_file");
  if (picked) {
    $("setModelPath").value = picked;
    await validateModelField(picked);
  }
});

$("setModelPath").addEventListener("change", (e) => validateModelField(e.target.value));
$("setOffloadMode").addEventListener("change", (e) => {
  if (e.target.value === "cpu") {
    $("setNgl").value = 0;
  } else if (e.target.value === "gpu" && Number($("setNgl").value) === 0) {
    $("setNgl").value = 99;
  }
});

function showVramModal(vram) {
  $("vramModalStats").innerHTML = `
    <div><strong>Dedicated GPU:</strong> ${vram.gpu_name}</div>
    <div><strong>Free VRAM:</strong> ${vram.vram_free_mb} MB / ${vram.vram_total_mb} MB</div>
    <div><strong>Model VRAM Needed:</strong> ~${vram.model_vram_mb} MB (${vram.total_layers} layers)</div>
    <div><strong>Max GPU Fit:</strong> ${vram.fit_layers} / ${vram.total_layers} layers on GPU (~${vram.offload_to_ram_mb} MB to System RAM/CPU)</div>
  `;
  $("btnOffloadHybrid").disabled = vram.fit_layers <= 0;
  $("btnOffloadHybrid").textContent =
    vram.fit_layers > 0
      ? `Offload Excess to RAM / CPU (${vram.fit_layers}/${vram.total_layers} on GPU)`
      : "Hybrid Offload Unavailable (0 layers fit in VRAM)";
  $("vramModal").classList.remove("hidden");
}

function hideVramModal() {
  $("vramModal").classList.add("hidden");
}

async function startOrRestartWithChoice(cmd, offloadChoice = null) {
  const res = await invoke(cmd, { offloadChoice });
  if (res && res.kind === "NeedsOffload") {
    showVramModal(res.vram);
    return false;
  }
  return true;
}

$("btnOffloadHybrid").addEventListener("click", async () => {
  hideVramModal();
  try {
    $("btnStart").disabled = true;
    await startOrRestartWithChoice("start_server", "hybrid");
    await refreshStatusAndLogs();
  } catch (err) {
    $("dashError").textContent = String(err);
    $("dashError").classList.remove("hidden");
    $("btnStart").disabled = false;
  }
});

$("btnOffloadCpu").addEventListener("click", async () => {
  hideVramModal();
  try {
    $("btnStart").disabled = true;
    await startOrRestartWithChoice("start_server", "cpu");
    await refreshStatusAndLogs();
  } catch (err) {
    $("dashError").textContent = String(err);
    $("dashError").classList.remove("hidden");
    $("btnStart").disabled = false;
  }
});

$("btnOffloadCancel").addEventListener("click", () => {
  hideVramModal();
  $("btnStart").disabled = false;
});

$("btnSaveSettings").addEventListener("click", async () => {
  try {
    currentSettings = await invoke("save_app_settings", { settings: collectSettingsFromForm() });
    showSettingsAlert("Settings saved to config.json.", true);
    await refreshPreflight();
    await refreshStatusAndLogs();
  } catch (err) {
    showSettingsAlert(String(err), false);
  }
});

$("btnSaveRestart").addEventListener("click", async () => {
  if (activeChatAbort) activeChatAbort.abort();
  try {
    currentSettings = await invoke("save_app_settings", { settings: collectSettingsFromForm() });
    const started = await startOrRestartWithChoice("restart_server");
    showSettingsAlert(
      started ? "Settings saved and server restarted." : "Settings saved. Choose VRAM offload option to start.",
      true
    );
    await refreshStatusAndLogs();
    if (started) switchView("dashboard");
  } catch (err) {
    showSettingsAlert(String(err), false);
  }
});

$("btnStart").addEventListener("click", async () => {
  try {
    $("btnStart").disabled = true;
    const started = await startOrRestartWithChoice("start_server");
    await refreshStatusAndLogs();
    if (!started) $("btnStart").disabled = false;
  } catch (err) {
    $("dashError").textContent = String(err);
    $("dashError").classList.remove("hidden");
    $("btnStart").disabled = false;
  }
});

$("btnStop").addEventListener("click", async () => {
  if (activeChatAbort) activeChatAbort.abort();
  $("btnStop").disabled = true;
  $("btnRestart").disabled = true;
  await invoke("stop_server");
  await refreshStatusAndLogs();
});

$("btnRestart").addEventListener("click", async () => {
  if (activeChatAbort) activeChatAbort.abort();
  $("btnStop").disabled = true;
  $("btnRestart").disabled = true;
  await startOrRestartWithChoice("restart_server");
  await refreshStatusAndLogs();
});

$("btnCopyOpenClaw").addEventListener("click", async () => {
  const port = currentStatus?.port || currentSettings?.port || 8080;
  const modelId = currentStatus?.model_id || "local-model";
  const cfg = {
    models: {
      providers: {
        ferrollama: {
          baseUrl: `http://127.0.0.1:${port}/v1`,
          api: "openai-completions",
          auth: "none",
          models: [{ id: modelId, input: ["text"] }],
        },
      },
    },
    agents: {
      defaults: {
        primaryModel: `ferrollama/${modelId}`,
      },
    },
  };
  try {
    await navigator.clipboard.writeText(JSON.stringify(cfg, null, 2));
    const btn = $("btnCopyOpenClaw");
    const prev = btn.textContent;
    btn.textContent = "Copied!";
    setTimeout(() => { btn.textContent = prev; }, 1600);
  } catch (err) {
    $("dashError").textContent = `Clipboard error: ${err}`;
    $("dashError").classList.remove("hidden");
  }
});

function appendChat(role, text) {
  const el = document.createElement("div");
  el.className = `msg ${role}`;
  el.textContent = text;
  $("chatMessages").appendChild(el);
  $("chatMessages").scrollTop = $("chatMessages").scrollHeight;
  return el;
}

async function sendTestChat() {
  const text = $("chatInput").value.trim();
  if (!text) return;
  if (!currentStatus?.running) {
    appendChat("bot", "Start the server first before sending a chat prompt.");
    return;
  }

  $("chatInput").value = "";
  appendChat("user", text);
  const botEl = appendChat("bot", "...");
  chatHistory.push({ role: "user", content: text });

  isStreamingChat = true;
  if (activeChatAbort) activeChatAbort.abort();
  activeChatAbort = new AbortController();
  try {
    const res = await fetch(`http://127.0.0.1:${currentStatus.port}/v1/chat/completions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      signal: activeChatAbort.signal,
      body: JSON.stringify({
        model: currentStatus.model_id || "local-model",
        messages: chatHistory,
        stream: true,
      }),
    });
    if (!res.ok) throw new Error(`HTTP ${res.status}`);

    botEl.textContent = "";
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    const container = $("chatMessages");
    let buf = "";
    let full = "";
    let rafPending = false;
    const scheduleRender = () => {
      if (rafPending) return;
      rafPending = true;
      requestAnimationFrame(() => {
        rafPending = false;
        botEl.textContent = full;
        container.scrollTop = container.scrollHeight;
      });
    };

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buf += decoder.decode(value, { stream: true });
      const lines = buf.split("\n");
      buf = lines.pop();
      for (const line of lines) {
        const trimmed = line.trim();
        if (!trimmed.startsWith("data:")) continue;
        const data = trimmed.slice(5).trim();
        if (data === "[DONE]") continue;
        try {
          const chunk = JSON.parse(data);
          const delta = chunk.choices?.[0]?.delta?.content;
          if (delta) {
            full += delta;
            scheduleRender();
          }
        } catch {}
      }
    }
    botEl.textContent = full;
    container.scrollTop = container.scrollHeight;
    chatHistory.push({ role: "assistant", content: full });
  } catch (err) {
    if (err.name === "AbortError") {
      botEl.textContent = (botEl.textContent === "..." ? "" : botEl.textContent + "\n") + "[Stopped by user]";
    } else {
      botEl.textContent = `Error: ${err.message}`;
    }
  } finally {
    activeChatAbort = null;
    isStreamingChat = false;
  }
}

$("btnSendChat").addEventListener("click", sendTestChat);
$("chatInput").addEventListener("keydown", (e) => {
  if (e.key === "Enter") sendTestChat();
});
$("btnClearChat").addEventListener("click", () => {
  chatHistory.length = 0;
  $("chatMessages").innerHTML = "";
});

(async function init() {
  await loadSettingsIntoForm();
  await refreshPreflight();
  await refreshStatusAndLogs();
  setInterval(refreshStatusAndLogs, 1500);
  if (listen) {
    listen("navigate", (e) => switchView(e.payload));
    listen("vram-offload-needed", (e) => showVramModal(e.payload));
  }
})();
