const { invoke } = window.__TAURI__.core;
const { listen } = window.__TAURI__.event;

const $ = (id) => document.getElementById(id);

let currentSettings = null;
let currentStatus = null;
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
    : "CPU AVX2 mode";
  $("sidebarHw").textContent = `${hw}\nDisk free: ${report.free_disk_gb.toFixed(1)} GB`;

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
  const [st, logs] = await Promise.all([invoke("get_status"), invoke("get_logs")]);
  currentStatus = st;

  const running = st.running;
  $("sidebarDot").className = `dot ${running ? "running" : "stopped"}`;
  $("sidebarStatusText").textContent = running ? `Running :${st.port}` : "Server Stopped";
  $("cardStatus").textContent = running ? `Running (:${st.port})` : "Stopped";
  $("cardBackend").textContent = st.backend || "—";
  $("cardGpuLayers").textContent = st.layers
    ? `${st.gpu_layers}/${st.layers}${st.output_gpu ? " + LM Head" : ""}`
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

  const box = $("logsBox");
  box.textContent = logs.join("\n");
  box.scrollTop = box.scrollHeight;
}

async function loadSettingsIntoForm() {
  const s = await invoke("get_settings");
  currentSettings = s;
  $("setModelPath").value = s.model_path || "";
  $("setPort").value = s.port;
  $("setCtx").value = s.n_ctx;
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
  if (!path.trim()) {
    el.textContent = "";
    el.className = "hint";
    return;
  }
  const res = await invoke("check_model", { path });
  el.textContent = res.message;
  el.className = `hint ${res.valid ? "ok" : "err"}`;
}

function collectSettingsFromForm() {
  return {
    model_path: $("setModelPath").value.trim(),
    port: Number($("setPort").value) || 8080,
    auto_start_server: $("setAutoStart").checked,
    n_gpu_layers: Number($("setNgl").value) || 0,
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
  try {
    currentSettings = await invoke("save_app_settings", { settings: collectSettingsFromForm() });
    await invoke("restart_server");
    showSettingsAlert("Settings saved and server restarted.", true);
    await refreshStatusAndLogs();
    switchView("dashboard");
  } catch (err) {
    showSettingsAlert(String(err), false);
  }
});

$("btnStart").addEventListener("click", async () => {
  try {
    $("btnStart").disabled = true;
    await invoke("start_server");
    await refreshStatusAndLogs();
  } catch (err) {
    $("dashError").textContent = String(err);
    $("dashError").classList.remove("hidden");
    $("btnStart").disabled = false;
  }
});

$("btnStop").addEventListener("click", async () => {
  await invoke("stop_server");
  await refreshStatusAndLogs();
});

$("btnRestart").addEventListener("click", async () => {
  await invoke("restart_server");
  await refreshStatusAndLogs();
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

  try {
    const res = await fetch(`http://127.0.0.1:${currentStatus.port}/v1/chat/completions`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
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
    let buf = "";
    let full = "";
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
          full += chunk.choices?.[0]?.delta?.content || "";
          botEl.textContent = full;
          $("chatMessages").scrollTop = $("chatMessages").scrollHeight;
        } catch {}
      }
    }
    chatHistory.push({ role: "assistant", content: full });
  } catch (err) {
    botEl.textContent = `Error: ${err.message}`;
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
  }
})();
