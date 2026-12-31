use std::io::{BufRead, BufReader, ErrorKind, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Mutex;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::backend::Backend;
use crate::model::{KvCache, Transformer};
use crate::sampler::{Sampler, SamplerConfig};
use crate::tokenizer::{ChatMessage, ChatToolCall, StreamDecoder, Tokenizer, ToolDef};

const MAX_HEADER_BYTES: usize = 16 * 1024;
const MAX_HEADERS: usize = 64;
const MAX_BODY_BYTES: usize = 2 * 1024 * 1024;

pub struct ServerConfig {
    pub port: u16,
    pub model_id: String,
    pub default_max_tokens: usize,
    pub sampler: SamplerConfig,
}

pub fn model_id_from_path(path: &str) -> String {
    Path::new(path)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("local-model")
        .to_string()
}

pub fn serve(
    model: &Transformer,
    tokenizer: &Tokenizer,
    backend: &(dyn Backend + Sync),
    cfg: &ServerConfig,
) -> std::io::Result<()> {
    let never_stop = AtomicBool::new(false);
    serve_with_shutdown(model, tokenizer, backend, cfg, &never_stop, &|msg| eprintln!("{msg}"))
}

pub fn serve_with_shutdown(
    model: &Transformer,
    tokenizer: &Tokenizer,
    backend: &(dyn Backend + Sync),
    cfg: &ServerConfig,
    shutdown: &AtomicBool,
    on_log: &(dyn Fn(&str) + Sync),
) -> std::io::Result<()> {
    let addr = format!("127.0.0.1:{}", cfg.port);
    let listener = TcpListener::bind(&addr)?;
    listener.set_nonblocking(true)?;
    on_log(&format!("Server listening on http://{addr}"));
    on_log(&format!("  MCP  http://{addr}/mcp"));
    on_log(&format!("  API  http://{addr}/v1/chat/completions"));
    on_log(&format!("  GET  http://{addr}/v1/models"));

    let inference_lock = Mutex::new(());
    let mut req_counter: u64 = 0;
    std::thread::scope(|scope| {
        while !shutdown.load(Ordering::Relaxed) {
            match listener.accept() {
                Ok((mut stream, _)) => {
                    let _ = stream.set_nonblocking(false);
                    req_counter += 1;
                    let req_id = req_counter;
                    let lock_ref = &inference_lock;
                    scope.spawn(move || {
                        if let Err(e) = handle_connection(
                            &mut stream,
                            model,
                            tokenizer,
                            backend,
                            cfg,
                            req_id,
                            shutdown,
                            lock_ref,
                        ) {
                            on_log(&format!("request error: {e}"));
                        }
                    });
                }
                Err(e) if e.kind() == ErrorKind::WouldBlock => {
                    std::thread::sleep(Duration::from_millis(5));
                }
                Err(e) => on_log(&format!("accept error: {e}")),
            }
        }
    });
    on_log("Server stopped.");
    Ok(())
}

fn acquire_inference_guard<'a>(
    lock: &'a Mutex<()>,
    shutdown: &AtomicBool,
) -> Option<std::sync::MutexGuard<'a, ()>> {
    loop {
        if shutdown.load(Ordering::Relaxed) {
            return None;
        }
        match lock.try_lock() {
            Ok(g) => return Some(g),
            Err(std::sync::TryLockError::Poisoned(e)) => return Some(e.into_inner()),
            Err(std::sync::TryLockError::WouldBlock) => {
                std::thread::sleep(Duration::from_millis(10));
            }
        }
    }
}

fn is_allowed_host(host: &str, port: u16) -> bool {
    let h = host.trim();
    h.eq_ignore_ascii_case(&format!("127.0.0.1:{port}"))
        || h.eq_ignore_ascii_case(&format!("localhost:{port}"))
        || (port == 80 && (h.eq_ignore_ascii_case("127.0.0.1") || h.eq_ignore_ascii_case("localhost")))
}

fn is_allowed_origin(origin: &str, port: u16) -> bool {
    let o = origin.trim().trim_end_matches('/');
    o.eq_ignore_ascii_case(&format!("http://127.0.0.1:{port}"))
        || o.eq_ignore_ascii_case(&format!("http://localhost:{port}"))
        || o.eq_ignore_ascii_case("http://tauri.localhost")
        || o.eq_ignore_ascii_case("https://tauri.localhost")
        || o.eq_ignore_ascii_case("tauri://localhost")
}

fn handle_connection(
    stream: &mut TcpStream,
    model: &Transformer,
    tokenizer: &Tokenizer,
    backend: &dyn Backend,
    cfg: &ServerConfig,
    req_id: u64,
    shutdown: &AtomicBool,
    inference_lock: &Mutex<()>,
) -> std::io::Result<()> {
    let _ = stream.set_nodelay(true);
    let _ = stream.set_read_timeout(Some(Duration::from_secs(10)));
    let _ = stream.set_write_timeout(Some(Duration::from_secs(30)));

    let req_data = match read_http_request(stream) {
        Ok(Some(r)) => r,
        Ok(None) => return Ok(()),
        Err(e) if e.kind() == ErrorKind::InvalidData => {
            return write_response(stream, "413 Payload Too Large", "application/json", r#"{"error":"request too large"}"#, None);
        }
        Err(e) => return Err(e),
    };

    if !req_data.host.as_deref().map_or(false, |h| is_allowed_host(h, cfg.port)) {
        return write_response(stream, "403 Forbidden", "application/json", r#"{"error":"invalid Host header"}"#, None);
    }

    let allowed_origin = match req_data.origin.as_deref() {
        Some(orig) if is_allowed_origin(orig, cfg.port) => Some(orig.trim().trim_end_matches('/').to_string()),
        Some(_) => {
            return write_response(stream, "403 Forbidden", "application/json", r#"{"error":"origin not allowed"}"#, None);
        }
        None => None,
    };
    let origin_ref = allowed_origin.as_deref();

    if req_data.method == "OPTIONS" {
        return write_response(stream, "204 No Content", "text/plain", "", origin_ref);
    }

    let path_only = req_data.path.split('?').next().unwrap_or(&req_data.path);

    match (req_data.method.as_str(), path_only) {
        ("GET", "/") | ("GET", "/index.html") => {
            write_response(stream, "200 OK", "text/html; charset=utf-8", include_str!("../assets/mcp.html"), origin_ref)
        }
        ("GET", "/health") => write_response(stream, "200 OK", "application/json", r#"{"status":"ok"}"#, origin_ref),
        ("GET", "/props") => {
            let escaped = json_escape(&cfg.model_id);
            let resp = format!(
                r#"{{"default_generation_settings":{{"n_ctx":{}}},"total_slots":1,"model_alias":"{escaped}","arch":"{}"}}"#,
                model.cfg.n_ctx,
                json_escape(&model.cfg.arch)
            );
            write_response(stream, "200 OK", "application/json", &resp, origin_ref)
        }
        ("GET", "/slots") => {
            let resp = format!(r#"[{{"id":0,"is_processing":false,"n_ctx":{}}}]"#, model.cfg.n_ctx);
            write_response(stream, "200 OK", "application/json", &resp, origin_ref)
        }
        ("GET", "/v1/models") | ("GET", "/models") => {
            let escaped = json_escape(&cfg.model_id);
            let resp = format!(
                r#"{{"object":"list","data":[{{"id":"{escaped}","object":"model","owned_by":"local"}}]}}"#
            );
            write_response(stream, "200 OK", "application/json", &resp, origin_ref)
        }
        ("POST", "/mcp") => {
            let Some(_guard) = acquire_inference_guard(inference_lock, shutdown) else {
                return write_response(
                    stream,
                    "503 Service Unavailable",
                    "application/json",
                    r#"{"error":{"message":"server stopping or restarting","type":"server_aborted"}}"#,
                    origin_ref,
                );
            };
            match handle_mcp_json(&req_data.body, model, tokenizer, backend, cfg) {
                Some(resp) => write_response(stream, "200 OK", "application/json", &resp, origin_ref),
                None => write_response(stream, "202 Accepted", "application/json", "{}", origin_ref),
            }
        }
        ("POST", "/v1/chat/completions") | ("POST", "/v1/completions") => {
            let req = match parse_chat_request(&req_data.body, cfg, tokenizer) {
                Ok(r) => r,
                Err(msg) => {
                    let err_json = format!(r#"{{"error":{{"message":"{}","type":"invalid_request_error"}}}}"#, json_escape(&msg));
                    return write_response(stream, "400 Bad Request", "application/json", &err_json, origin_ref);
                }
            };
            let Some(_guard) = acquire_inference_guard(inference_lock, shutdown) else {
                return write_response(
                    stream,
                    "503 Service Unavailable",
                    "application/json",
                    r#"{"error":{"message":"server stopping or restarting","type":"server_aborted"}}"#,
                    origin_ref,
                );
            };
            run_completion(stream, model, tokenizer, backend, cfg, &req, req_id, origin_ref, shutdown)
        }
        _ => write_response(
            stream,
            "404 Not Found",
            "application/json",
            r#"{"error":{"message":"not found","type":"not_found"}}"#,
            origin_ref,
        ),
    }
}

pub fn serve_mcp_stdio(
    model: &Transformer,
    tokenizer: &Tokenizer,
    backend: &dyn Backend,
    cfg: &ServerConfig,
) -> std::io::Result<()> {
    let stdin = std::io::stdin();
    let mut stdout = std::io::stdout();
    let mut line = String::new();
    loop {
        line.clear();
        if stdin.lock().read_line(&mut line)? == 0 {
            break;
        }
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Some(resp) = handle_mcp_json(trimmed, model, tokenizer, backend, cfg) {
            writeln!(stdout, "{resp}")?;
            stdout.flush()?;
        }
    }
    Ok(())
}

fn handle_mcp_json(
    body: &str,
    model: &Transformer,
    tokenizer: &Tokenizer,
    backend: &dyn Backend,
    cfg: &ServerConfig,
) -> Option<String> {
    let root = match parse_json(body) {
        Ok(v) => v,
        Err(e) => {
            return Some(format!(
                r#"{{"jsonrpc":"2.0","id":null,"error":{{"code":-32700,"message":"{}"}}}}"#,
                json_escape(&e)
            ));
        }
    };
    let obj = root.as_object()?;
    let method = obj.get("method").and_then(JsonValue::as_str).unwrap_or("");
    let id_json = match obj.get("id") {
        Some(JsonValue::Number(n)) => format!("{}", *n as i64),
        Some(JsonValue::String(s)) => format!("\"{}\"", json_escape(s)),
        _ => return None, // notification
    };

    match method {
        "initialize" => Some(format!(
            r#"{{"jsonrpc":"2.0","id":{id_json},"result":{{"protocolVersion":"2024-11-05","capabilities":{{"tools":{{}}}},"serverInfo":{{"name":"ferrollama","version":"0.1.0"}}}}}}"#
        )),
        "tools/list" => Some(format!(
            r#"{{"jsonrpc":"2.0","id":{id_json},"result":{{"tools":[{{"name":"generate","description":"Generate text with the loaded local GGUF LLM ({})","inputSchema":{{"type":"object","properties":{{"prompt":{{"type":"string"}},"max_tokens":{{"type":"integer"}}}}, "required":["prompt"]}}}}]}}}}"#,
            json_escape(&cfg.model_id)
        )),
        "tools/call" => {
            let params = obj.get("params").and_then(JsonValue::as_object);
            let args = params.and_then(|p| p.get("arguments")).and_then(JsonValue::as_object);
            let prompt = args
                .and_then(|a| a.get("prompt"))
                .and_then(JsonValue::as_str)
                .unwrap_or("");
            let max_tokens = args
                .and_then(|a| a.get("max_tokens"))
                .and_then(JsonValue::as_f64)
                .map(|v| (v.max(1.0)) as usize)
                .unwrap_or(cfg.default_max_tokens);

            let formatted = tokenizer.format_chat_turn(prompt, true);
            let prompt_tokens = tokenizer.encode(&formatted, true);
            let kv_dim = model.cfg.n_head_kv * model.cfg.head_dim;
            let mut kv = KvCache::new(model.cfg.n_layers, model.cfg.n_ctx, kv_dim);
            let mut sampler = Sampler::new(cfg.sampler);
            let mut pos = 0usize;
            let mut logits = Vec::new();
            for &tok in &prompt_tokens {
                if pos >= model.cfg.n_ctx {
                    break;
                }
                logits = model.forward_token(backend, &mut kv, tok, pos);
                pos += 1;
            }
            let mut out = String::new();
            let mut decoder = StreamDecoder::new();
            if !logits.is_empty() {
                for _ in 0..max_tokens {
                    if pos >= model.cfg.n_ctx {
                        break;
                    }
                    let next_tok = sampler.sample(&logits);
                    if Some(next_tok) == tokenizer.eos_id {
                        break;
                    }
                    out.push_str(&decoder.push(tokenizer, next_tok));
                    logits = model.forward_token(backend, &mut kv, next_tok, pos);
                    pos += 1;
                }
            }
            out.push_str(&decoder.finish());
            Some(format!(
                r#"{{"jsonrpc":"2.0","id":{id_json},"result":{{"content":[{{"type":"text","text":"{}"}}]}}}}"#,
                json_escape(&out)
            ))
        }
        _ => Some(format!(
            r#"{{"jsonrpc":"2.0","id":{id_json},"error":{{"code":-32601,"message":"Method not found"}}}}"#
        )),
    }
}

struct ChatRequest {
    prompt: String,
    max_tokens: usize,
    stream: bool,
    sampler: SamplerConfig,
    tools: Vec<ToolDef>,
    tool_choice: Option<String>,
}

fn parse_chat_request(body: &str, cfg: &ServerConfig, tokenizer: &Tokenizer) -> Result<ChatRequest, String> {
    let root = parse_json(body)?;
    let obj = root.as_object().ok_or("request body must be a JSON object")?;

    let mut sampler = cfg.sampler;
    if let Some(t) = obj.get("temperature").and_then(JsonValue::as_f64) {
        sampler.temp = t as f32;
    }
    if let Some(tp) = obj.get("top_p").and_then(JsonValue::as_f64) {
        sampler.top_p = tp as f32;
    }
    if let Some(tk) = obj.get("top_k").and_then(JsonValue::as_f64) {
        sampler.top_k = (tk.max(0.0)) as usize;
    }

    let max_tokens = obj
        .get("max_tokens")
        .or_else(|| obj.get("max_completion_tokens"))
        .and_then(JsonValue::as_f64)
        .map(|v| (v.max(1.0)) as usize)
        .unwrap_or(cfg.default_max_tokens);

    let stream = obj
        .get("stream")
        .and_then(JsonValue::as_bool)
        .unwrap_or(false);

    let tools = extract_tools(obj.get("tools"));
    let tool_choice = extract_tool_choice(obj.get("tool_choice"));

    let prompt = if let Some(msgs) = obj.get("messages").and_then(JsonValue::as_array) {
        let messages = extract_messages(msgs)?;
        tokenizer.format_chat_messages_with_tools(&messages, &tools, tool_choice.as_deref())
    } else if let Some(p) = obj.get("prompt").and_then(JsonValue::as_str) {
        p.to_string()
    } else {
        return Err("missing `messages` or `prompt`".to_string());
    };

    Ok(ChatRequest {
        prompt,
        max_tokens,
        stream,
        sampler,
        tools,
        tool_choice,
    })
}

fn extract_tools(val: Option<&JsonValue>) -> Vec<ToolDef> {
    let Some(arr) = val.and_then(JsonValue::as_array) else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for item in arr {
        let Some(obj) = item.as_object() else { continue };
        let fn_obj = obj.get("function").and_then(JsonValue::as_object).unwrap_or(obj);
        let Some(name) = fn_obj.get("name").and_then(JsonValue::as_str) else {
            continue;
        };
        let description = fn_obj
            .get("description")
            .and_then(JsonValue::as_str)
            .unwrap_or("")
            .to_string();
        let parameters_json = fn_obj
            .get("parameters")
            .map(JsonValue::to_json_string)
            .unwrap_or_else(|| "{}".to_string());
        out.push(ToolDef {
            name: name.to_string(),
            description,
            parameters_json,
        });
    }
    out
}

fn extract_tool_choice(val: Option<&JsonValue>) -> Option<String> {
    let val = val?;
    if let Some(s) = val.as_str() {
        return Some(s.to_string());
    }
    val.as_object()?
        .get("function")?
        .as_object()?
        .get("name")?
        .as_str()
        .map(|s| s.to_string())
}

fn extract_messages(msgs: &[JsonValue]) -> Result<Vec<ChatMessage>, String> {
    if msgs.is_empty() {
        return Err("`messages` array is empty".to_string());
    }
    let mut out = Vec::with_capacity(msgs.len());
    for msg in msgs {
        let map = msg.as_object().ok_or("each message must be an object")?;
        let role = map.get("role").and_then(JsonValue::as_str).unwrap_or("user").to_string();
        let content = extract_content(map.get("content")).unwrap_or_default();
        let tool_call_id = map
            .get("tool_call_id")
            .and_then(JsonValue::as_str)
            .map(|s| s.to_string());

        let mut tool_calls = Vec::new();
        if let Some(tc_arr) = map.get("tool_calls").and_then(JsonValue::as_array) {
            for (idx, tc) in tc_arr.iter().enumerate() {
                let Some(tc_obj) = tc.as_object() else { continue };
                let id = tc_obj
                    .get("id")
                    .and_then(JsonValue::as_str)
                    .map(|s| s.to_string())
                    .unwrap_or_else(|| format!("call_hist_{idx}"));
                let fn_obj = tc_obj.get("function").and_then(JsonValue::as_object).unwrap_or(tc_obj);
                let Some(name) = fn_obj.get("name").and_then(JsonValue::as_str) else {
                    continue;
                };
                let arguments_json = match fn_obj.get("arguments") {
                    Some(JsonValue::String(s)) => s.clone(),
                    Some(v) => v.to_json_string(),
                    None => "{}".to_string(),
                };
                tool_calls.push(ChatToolCall {
                    id,
                    name: name.to_string(),
                    arguments_json,
                });
            }
        }

        out.push(ChatMessage {
            role,
            content,
            tool_calls,
            tool_call_id,
        });
    }
    Ok(out)
}

fn extract_content(val: Option<&JsonValue>) -> Option<String> {
    let val = val?;
    if let Some(s) = val.as_str() {
        return Some(s.to_string());
    }
    if let Some(arr) = val.as_array() {
        let mut combined = String::new();
        for part in arr {
            if let Some(text) = part.as_object().and_then(|o| o.get("text")).and_then(JsonValue::as_str) {
                combined.push_str(text);
            }
        }
        return Some(combined);
    }
    None
}

fn extract_valid_tool_calls(text: &str, tools: &[ToolDef], req_id: u64) -> (String, Vec<ChatToolCall>) {
    if tools.is_empty() {
        return (text.to_string(), Vec::new());
    }
    let mut calls = Vec::new();
    let mut clean = String::with_capacity(text.len());
    let mut rest = text;
    let mut idx = 0usize;

    while let Some(start) = rest.find("<tool_call>") {
        clean.push_str(&rest[..start]);
        let after_tag = &rest[start + "<tool_call>".len()..];
        let Some(end) = after_tag.find("</tool_call>") else {
            clean.push_str(&rest[start..]);
            rest = "";
            break;
        };
        let inner = after_tag[..end].trim();
        let mut matched = false;
        if let Ok(JsonValue::Object(entries)) = parse_json(inner) {
            let obj = JsonObjectRef(&entries);
            if let Some(name) = obj.get("name").and_then(JsonValue::as_str) {
                if tools.iter().any(|t| t.name == name) {
                    let args_str = match obj.get("arguments") {
                        Some(JsonValue::String(s)) => {
                            if parse_json(s).is_ok() { s.clone() } else { "{}".to_string() }
                        }
                        Some(v) => v.to_json_string(),
                        None => "{}".to_string(),
                    };
                    calls.push(ChatToolCall {
                        id: format!("call_{req_id}_{idx}"),
                        name: name.to_string(),
                        arguments_json: args_str,
                    });
                    idx += 1;
                    matched = true;
                }
            }
        }
        if !matched {
            clean.push_str(&rest[start..start + "<tool_call>".len() + end + "</tool_call>".len()]);
        }
        rest = &after_tag[end + "</tool_call>".len()..];
    }
    clean.push_str(rest);
    (clean.trim().to_string(), calls)
}

fn format_tool_calls_json(calls: &[ChatToolCall]) -> String {
    let mut out = String::from("[");
    for (i, c) in calls.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&format!(
            "{{\"id\":\"{}\",\"type\":\"function\",\"function\":{{\"name\":\"{}\",\"arguments\":\"{}\"}}}}",
            json_escape(&c.id),
            json_escape(&c.name),
            json_escape(&c.arguments_json)
        ));
    }
    out.push(']');
    out
}

fn run_completion(
    stream: &mut TcpStream,
    model: &Transformer,
    tokenizer: &Tokenizer,
    backend: &dyn Backend,
    cfg: &ServerConfig,
    req: &ChatRequest,
    req_id: u64,
    allowed_origin: Option<&str>,
    shutdown: &AtomicBool,
) -> std::io::Result<()> {
    let prompt_tokens = tokenizer.encode(&req.prompt, true);
    let kv_dim = model.cfg.n_head_kv * model.cfg.head_dim;
    let mut kv = if model.uses_gpu_workspace() {
        KvCache::new(0, 0, 0)
    } else {
        KvCache::new(model.cfg.n_layers, model.cfg.n_ctx, kv_dim)
    };
    let mut sampler = Sampler::new(req.sampler);

    let mut pos = 0usize;
    let mut logits = Vec::new();
    let total_prompt = prompt_tokens.len();
    for (idx, &tok) in prompt_tokens.iter().enumerate() {
        if shutdown.load(Ordering::Relaxed) {
            return write_response(
                stream,
                "503 Service Unavailable",
                "application/json",
                r#"{"error":{"message":"server stopping or restarting","type":"server_aborted"}}"#,
                allowed_origin,
            );
        }
        if pos >= model.cfg.n_ctx {
            break;
        }
        let need_logits = (idx + 1 == total_prompt) || (pos + 1 >= model.cfg.n_ctx);
        logits = model.forward_token_with_logits(backend, &mut kv, tok, pos, need_logits);
        pos += 1;
    }

    let created = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0);
    let id = format!("chatcmpl-{req_id}");
    let model_esc = json_escape(&cfg.model_id);

    let tools_active = !req.tools.is_empty() && req.tool_choice.as_deref() != Some("none");

    if req.stream {
        let mut sse_hdr = String::from(
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nConnection: close\r\n",
        );
        if let Some(orig) = allowed_origin {
            sse_hdr.push_str(&format!("Access-Control-Allow-Origin: {orig}\r\nVary: Origin\r\n"));
        }
        sse_hdr.push_str("\r\n");
        stream.write_all(sse_hdr.as_bytes())?;

        let mut finish_reason = "length";
        let mut decoder = StreamDecoder::new();
        let mut full_generated = String::new();
        let mut buffering_tool = false;
        if !logits.is_empty() {
            for _ in 0..req.max_tokens {
                if shutdown.load(Ordering::Relaxed) {
                    finish_reason = "stop";
                    break;
                }
                if pos >= model.cfg.n_ctx {
                    break;
                }
                let next_tok = sampler.sample(&logits);
                if Some(next_tok) == tokenizer.eos_id {
                    finish_reason = "stop";
                    break;
                }
                let piece = decoder.push(tokenizer, next_tok);
                if !piece.is_empty() {
                    full_generated.push_str(&piece);
                    if tools_active && !buffering_tool && full_generated.contains("<tool_call>") {
                        buffering_tool = true;
                    }
                    if !buffering_tool {
                        let chunk = format!(
                            "data: {{\"id\":\"{id}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{model_esc}\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{}\"}},\"finish_reason\":null}}]}}\n\n",
                            json_escape(&piece)
                        );
                        stream.write_all(chunk.as_bytes())?;
                        stream.flush()?;
                    }
                }

                logits = model.forward_token(backend, &mut kv, next_tok, pos);
                pos += 1;
            }
        }
        let tail = decoder.finish();
        if !tail.is_empty() {
            full_generated.push_str(&tail);
            if !buffering_tool {
                let chunk = format!(
                    "data: {{\"id\":\"{id}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{model_esc}\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{}\"}},\"finish_reason\":null}}]}}\n\n",
                    json_escape(&tail)
                );
                stream.write_all(chunk.as_bytes())?;
            }
        }

        if tools_active {
            let (_, tool_calls) = extract_valid_tool_calls(&full_generated, &req.tools, req_id);
            if !tool_calls.is_empty() {
                finish_reason = "tool_calls";
                for (i, c) in tool_calls.iter().enumerate() {
                    let tc_chunk = format!(
                        "data: {{\"id\":\"{id}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{model_esc}\",\"choices\":[{{\"index\":0,\"delta\":{{\"tool_calls\":[{{\"index\":{i},\"id\":\"{}\",\"type\":\"function\",\"function\":{{\"name\":\"{}\",\"arguments\":\"{}\"}}}}]}},\"finish_reason\":null}}]}}\n\n",
                        json_escape(&c.id),
                        json_escape(&c.name),
                        json_escape(&c.arguments_json)
                    );
                    stream.write_all(tc_chunk.as_bytes())?;
                }
            }
        }

        let end_chunk = format!(
            "data: {{\"id\":\"{id}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{model_esc}\",\"choices\":[{{\"index\":0,\"delta\":{{}},\"finish_reason\":\"{finish_reason}\"}}]}}\n\ndata: [DONE]\n\n"
        );
        stream.write_all(end_chunk.as_bytes())?;
        return stream.flush();
    }

    let mut generated = String::new();
    let mut completion_tokens = 0usize;
    let mut finish_reason = "length";
    let mut decoder = StreamDecoder::new();
    if !logits.is_empty() {
        for _ in 0..req.max_tokens {
            if shutdown.load(Ordering::Relaxed) {
                finish_reason = "stop";
                break;
            }
            if pos >= model.cfg.n_ctx {
                break;
            }
            let next_tok = sampler.sample(&logits);
            if Some(next_tok) == tokenizer.eos_id {
                finish_reason = "stop";
                break;
            }
            generated.push_str(&decoder.push(tokenizer, next_tok));
            completion_tokens += 1;
            logits = model.forward_token(backend, &mut kv, next_tok, pos);
            pos += 1;
        }
    }
    generated.push_str(&decoder.finish());

    let prompt_count = prompt_tokens.len();
    let total_tokens = prompt_count + completion_tokens;
    let (clean_text, tool_calls) = if tools_active {
        extract_valid_tool_calls(&generated, &req.tools, req_id)
    } else {
        (generated, Vec::new())
    };

    let resp = if !tool_calls.is_empty() {
        let content_json = if clean_text.is_empty() {
            "null".to_string()
        } else {
            format!("\"{}\"", json_escape(&clean_text))
        };
        let tc_json = format_tool_calls_json(&tool_calls);
        format!(
            "{{\"id\":\"{id}\",\"object\":\"chat.completion\",\"created\":{created},\"model\":\"{model_esc}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":{content_json},\"tool_calls\":{tc_json}}},\"finish_reason\":\"tool_calls\"}}],\"usage\":{{\"prompt_tokens\":{prompt_count},\"completion_tokens\":{completion_tokens},\"total_tokens\":{total_tokens}}}}}"
        )
    } else {
        format!(
            "{{\"id\":\"{id}\",\"object\":\"chat.completion\",\"created\":{created},\"model\":\"{model_esc}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"{}\"}},\"finish_reason\":\"{finish_reason}\"}}],\"usage\":{{\"prompt_tokens\":{prompt_count},\"completion_tokens\":{completion_tokens},\"total_tokens\":{total_tokens}}}}}",
            json_escape(&clean_text)
        )
    };
    write_response(stream, "200 OK", "application/json", &resp, allowed_origin)
}

struct RawHttpRequest {
    method: String,
    path: String,
    host: Option<String>,
    origin: Option<String>,
    body: String,
}

fn read_http_request(stream: &mut TcpStream) -> std::io::Result<Option<RawHttpRequest>> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut request_line = String::new();
    if reader.read_line(&mut request_line)? == 0 {
        return Ok(None);
    }
    if request_line.len() > MAX_HEADER_BYTES {
        return Err(std::io::Error::new(ErrorKind::InvalidData, "request line too large"));
    }
    let mut parts = request_line.trim_end().split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let path = parts.next().unwrap_or("/").to_string();

    let mut content_length = 0usize;
    let mut host: Option<String> = None;
    let mut origin: Option<String> = None;
    let mut header_bytes = request_line.len();
    let mut header_count = 0usize;
    loop {
        let mut header = String::new();
        if reader.read_line(&mut header)? == 0 {
            break;
        }
        header_bytes += header.len();
        header_count += 1;
        if header_bytes > MAX_HEADER_BYTES || header_count > MAX_HEADERS {
            return Err(std::io::Error::new(ErrorKind::InvalidData, "headers too large"));
        }
        let trimmed = header.trim_end();
        if trimmed.is_empty() {
            break;
        }
        if let Some((name, val)) = trimmed.split_once(':') {
            let n = name.trim();
            let v = val.trim();
            if n.eq_ignore_ascii_case("content-length") {
                content_length = v.parse().unwrap_or(0);
                if content_length > MAX_BODY_BYTES {
                    return Err(std::io::Error::new(ErrorKind::InvalidData, "body too large"));
                }
            } else if n.eq_ignore_ascii_case("host") {
                host = Some(v.to_string());
            } else if n.eq_ignore_ascii_case("origin") {
                origin = Some(v.to_string());
            }
        }
    }

    let mut body_bytes = vec![0u8; content_length];
    if content_length > 0 {
        reader.read_exact(&mut body_bytes)?;
    }
    let body = String::from_utf8_lossy(&body_bytes).into_owned();
    Ok(Some(RawHttpRequest {
        method,
        path,
        host,
        origin,
        body,
    }))
}

fn write_response(
    stream: &mut TcpStream,
    status: &str,
    content_type: &str,
    body: &str,
    allowed_origin: Option<&str>,
) -> std::io::Result<()> {
    let cors = match allowed_origin {
        Some(orig) => format!("Access-Control-Allow-Origin: {orig}\r\nVary: Origin\r\n"),
        None => String::new(),
    };
    let header = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\n{cors}Access-Control-Allow-Headers: Content-Type, Authorization\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nConnection: close\r\n\r\n",
        body.len()
    );
    stream.write_all(header.as_bytes())?;
    stream.write_all(body.as_bytes())?;
    stream.flush()
}

fn json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push_str(&format!("\\u{:04x}", c as u32)),
            c => out.push(c),
        }
    }
    out
}

#[derive(Debug, Clone)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(Vec<(String, JsonValue)>),
}

impl JsonValue {
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            Self::Bool(b) => Some(*b),
            _ => None,
        }
    }
    pub fn as_f64(&self) -> Option<f64> {
        match self {
            Self::Number(n) => Some(*n),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }
    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            Self::Array(a) => Some(a.as_slice()),
            _ => None,
        }
    }
    pub fn as_object(&self) -> Option<JsonObjectRef<'_>> {
        match self {
            Self::Object(entries) => Some(JsonObjectRef(entries)),
            _ => None,
        }
    }
    pub fn to_json_string(&self) -> String {
        match self {
            Self::Null => "null".to_string(),
            Self::Bool(b) => if *b { "true" } else { "false" }.to_string(),
            Self::Number(n) => {
                if n.fract() == 0.0 && *n >= (i64::MIN as f64) && *n <= (i64::MAX as f64) {
                    format!("{}", *n as i64)
                } else {
                    format!("{n}")
                }
            }
            Self::String(s) => format!("\"{}\"", json_escape(s)),
            Self::Array(arr) => {
                let items: Vec<String> = arr.iter().map(JsonValue::to_json_string).collect();
                format!("[{}]", items.join(","))
            }
            Self::Object(entries) => {
                let items: Vec<String> = entries
                    .iter()
                    .map(|(k, v)| format!("\"{}\":{}", json_escape(k), v.to_json_string()))
                    .collect();
                format!("{{{}}}", items.join(","))
            }
        }
    }
}

#[derive(Clone, Copy)]
pub struct JsonObjectRef<'a>(&'a [(String, JsonValue)]);

impl<'a> JsonObjectRef<'a> {
    pub fn get(&self, key: &str) -> Option<&'a JsonValue> {
        self.0.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }
}

pub fn parse_json(input: &str) -> Result<JsonValue, String> {
    let input = input.trim_start_matches('\u{feff}');
    let bytes = input.as_bytes();
    let mut pos = 0;
    let val = parse_value(bytes, &mut pos)?;
    skip_ws(bytes, &mut pos);
    if pos != bytes.len() {
        return Err("trailing characters after JSON".to_string());
    }
    Ok(val)
}

fn skip_ws(bytes: &[u8], pos: &mut usize) {
    while *pos < bytes.len() && bytes[*pos].is_ascii_whitespace() {
        *pos += 1;
    }
}

fn parse_value(bytes: &[u8], pos: &mut usize) -> Result<JsonValue, String> {
    skip_ws(bytes, pos);
    if *pos >= bytes.len() {
        return Err("unexpected end of JSON".to_string());
    }
    match bytes[*pos] {
        b'{' => parse_object(bytes, pos),
        b'[' => parse_array(bytes, pos),
        b'"' => parse_string(bytes, pos).map(JsonValue::String),
        b't' if bytes[*pos..].starts_with(b"true") => {
            *pos += 4;
            Ok(JsonValue::Bool(true))
        }
        b'f' if bytes[*pos..].starts_with(b"false") => {
            *pos += 5;
            Ok(JsonValue::Bool(false))
        }
        b'n' if bytes[*pos..].starts_with(b"null") => {
            *pos += 4;
            Ok(JsonValue::Null)
        }
        b'-' | b'0'..=b'9' => parse_number(bytes, pos),
        other => Err(format!("unexpected byte '{}' in JSON", other as char)),
    }
}

fn parse_object(bytes: &[u8], pos: &mut usize) -> Result<JsonValue, String> {
    *pos += 1;
    let mut entries = Vec::new();
    skip_ws(bytes, pos);
    if *pos < bytes.len() && bytes[*pos] == b'}' {
        *pos += 1;
        return Ok(JsonValue::Object(entries));
    }
    loop {
        skip_ws(bytes, pos);
        if *pos >= bytes.len() || bytes[*pos] != b'"' {
            return Err("expected string key in JSON object".to_string());
        }
        let key = parse_string(bytes, pos)?;
        skip_ws(bytes, pos);
        if *pos >= bytes.len() || bytes[*pos] != b':' {
            return Err("expected ':' in JSON object".to_string());
        }
        *pos += 1;
        let val = parse_value(bytes, pos)?;
        entries.push((key, val));
        skip_ws(bytes, pos);
        if *pos >= bytes.len() {
            return Err("unterminated JSON object".to_string());
        }
        match bytes[*pos] {
            b',' => *pos += 1,
            b'}' => {
                *pos += 1;
                return Ok(JsonValue::Object(entries));
            }
            _ => return Err("expected ',' or '}' in JSON object".to_string()),
        }
    }
}

fn parse_array(bytes: &[u8], pos: &mut usize) -> Result<JsonValue, String> {
    *pos += 1;
    let mut items = Vec::new();
    skip_ws(bytes, pos);
    if *pos < bytes.len() && bytes[*pos] == b']' {
        *pos += 1;
        return Ok(JsonValue::Array(items));
    }
    loop {
        items.push(parse_value(bytes, pos)?);
        skip_ws(bytes, pos);
        if *pos >= bytes.len() {
            return Err("unterminated JSON array".to_string());
        }
        match bytes[*pos] {
            b',' => *pos += 1,
            b']' => {
                *pos += 1;
                return Ok(JsonValue::Array(items));
            }
            _ => return Err("expected ',' or ']' in JSON array".to_string()),
        }
    }
}

fn parse_string(bytes: &[u8], pos: &mut usize) -> Result<String, String> {
    *pos += 1; // opening quote
    let mut out = String::new();
    while *pos < bytes.len() {
        let b = bytes[*pos];
        if b == b'"' {
            *pos += 1;
            return Ok(out);
        }
        if b == b'\\' {
            *pos += 1;
            if *pos >= bytes.len() {
                return Err("unterminated escape".to_string());
            }
            match bytes[*pos] {
                b'"' => out.push('"'),
                b'\\' => out.push('\\'),
                b'/' => out.push('/'),
                b'n' => out.push('\n'),
                b'r' => out.push('\r'),
                b't' => out.push('\t'),
                b'b' => out.push('\x08'),
                b'f' => out.push('\x0c'),
                b'u' => {
                    if *pos + 4 >= bytes.len() {
                        return Err("invalid unicode escape".to_string());
                    }
                    let hex = std::str::from_utf8(&bytes[*pos + 1..*pos + 5])
                        .map_err(|_| "invalid unicode escape".to_string())?;
                    let code = u32::from_str_radix(hex, 16)
                        .map_err(|_| "invalid unicode escape".to_string())?;
                    if let Some(c) = char::from_u32(code) {
                        out.push(c);
                    }
                    *pos += 4;
                }
                other => return Err(format!("invalid escape \\{}", other as char)),
            }
            *pos += 1;
            continue;
        }
        let s = std::str::from_utf8(&bytes[*pos..]).map_err(|_| "invalid UTF-8".to_string())?;
        let ch = s.chars().next().ok_or("unexpected end of string")?;
        out.push(ch);
        *pos += ch.len_utf8();
    }
    Err("unterminated JSON string".to_string())
}

fn parse_number(bytes: &[u8], pos: &mut usize) -> Result<JsonValue, String> {
    let start = *pos;
    if bytes[*pos] == b'-' {
        *pos += 1;
    }
    while *pos < bytes.len() && matches!(bytes[*pos], b'0'..=b'9' | b'.' | b'e' | b'E' | b'+' | b'-') {
        *pos += 1;
    }
    let slice = std::str::from_utf8(&bytes[start..*pos]).map_err(|_| "invalid number".to_string())?;
    let num: f64 = slice.parse().map_err(|_| format!("invalid number: {slice}"))?;
    Ok(JsonValue::Number(num))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_openai_chat_payload() {
        let body = r#"{
            "model": "lslm1-Q8_0",
            "messages": [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "Hello \"world\"\nLine 2"},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Tokyo\"}"}}]},
                {"role": "tool", "tool_call_id": "call_1", "content": "22C sunny"}
            ],
            "tools": [
                {"type": "function", "function": {"name": "get_weather", "description": "Get weather", "parameters": {"type": "object"}}}
            ],
            "tool_choice": "auto",
            "max_tokens": 128,
            "temperature": 0.7,
            "stream": true
        }"#;
        let cfg = ServerConfig {
            port: 8080,
            model_id: "lslm1-Q8_0".to_string(),
            default_max_tokens: 256,
            sampler: SamplerConfig::default(),
        };
        let root = parse_json(body).expect("valid json");
        let obj = root.as_object().expect("object");
        let msgs = obj.get("messages").and_then(JsonValue::as_array).expect("messages");
        let parsed = extract_messages(msgs).expect("messages");
        assert_eq!(parsed.len(), 4);
        assert_eq!(parsed[0].role, "system");
        assert_eq!(parsed[1].content, "Hello \"world\"\nLine 2");
        assert_eq!(parsed[2].tool_calls.len(), 1);
        assert_eq!(parsed[2].tool_calls[0].name, "get_weather");
        assert_eq!(parsed[3].tool_call_id.as_deref(), Some("call_1"));

        let tools = extract_tools(obj.get("tools"));
        assert_eq!(tools.len(), 1);
        assert_eq!(tools[0].name, "get_weather");
        assert_eq!(extract_tool_choice(obj.get("tool_choice")).as_deref(), Some("auto"));
        let _ = cfg;
    }

    #[test]
    fn detect_and_validate_tool_calls() {
        let tools = vec![ToolDef {
            name: "read_file".into(),
            description: "Read a file".into(),
            parameters_json: "{}".into(),
        }];
        let output = "Thinking...\n<tool_call>\n{\"name\":\"read_file\",\"arguments\":{\"path\":\"README.md\"}}\n</tool_call>";
        let (clean, calls) = extract_valid_tool_calls(output, &tools, 7);
        assert_eq!(clean, "Thinking...");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].id, "call_7_0");
        assert_eq!(calls[0].name, "read_file");
        assert_eq!(calls[0].arguments_json, "{\"path\":\"README.md\"}");

        let bad = "<tool_call>{\"name\":\"unknown_tool\",\"arguments\":{}}</tool_call>";
        let (_, bad_calls) = extract_valid_tool_calls(bad, &tools, 8);
        assert!(bad_calls.is_empty());
    }

    #[test]
    fn host_and_origin_allowlist() {
        assert!(is_allowed_host("127.0.0.1:8080", 8080));
        assert!(is_allowed_host("localhost:8080", 8080));
        assert!(!is_allowed_host("evil.com:8080", 8080));
        assert!(!is_allowed_host("127.0.0.1:9999", 8080));

        assert!(is_allowed_origin("http://127.0.0.1:8080", 8080));
        assert!(is_allowed_origin("http://tauri.localhost", 8080));
        assert!(!is_allowed_origin("https://evil.example", 8080));
    }
}
