use std::io::{BufRead, BufReader, ErrorKind, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use crate::backend::Backend;
use crate::model::{KvCache, Transformer};
use crate::sampler::{Sampler, SamplerConfig};
use crate::tokenizer::{StreamDecoder, Tokenizer};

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
    backend: &dyn Backend,
    cfg: &ServerConfig,
) -> std::io::Result<()> {
    let never_stop = AtomicBool::new(false);
    serve_with_shutdown(model, tokenizer, backend, cfg, &never_stop, &|msg| eprintln!("{msg}"))
}

pub fn serve_with_shutdown(
    model: &Transformer,
    tokenizer: &Tokenizer,
    backend: &dyn Backend,
    cfg: &ServerConfig,
    shutdown: &AtomicBool,
    on_log: &dyn Fn(&str),
) -> std::io::Result<()> {
    let addr = format!("127.0.0.1:{}", cfg.port);
    let listener = TcpListener::bind(&addr)?;
    listener.set_nonblocking(true)?;
    on_log(&format!("Server listening on http://{addr}"));
    on_log(&format!("  MCP  http://{addr}/mcp"));
    on_log(&format!("  API  http://{addr}/v1/chat/completions"));
    on_log(&format!("  GET  http://{addr}/v1/models"));

    let mut req_counter: u64 = 0;
    while !shutdown.load(Ordering::Relaxed) {
        match listener.accept() {
            Ok((mut stream, _)) => {
                let _ = stream.set_nonblocking(false);
                req_counter += 1;
                if let Err(e) = handle_connection(&mut stream, model, tokenizer, backend, cfg, req_counter) {
                    on_log(&format!("request error: {e}"));
                }
            }
            Err(e) if e.kind() == ErrorKind::WouldBlock => {
                std::thread::sleep(Duration::from_millis(5));
            }
            Err(e) => on_log(&format!("accept error: {e}")),
        }
    }
    on_log("Server stopped.");
    Ok(())
}

fn handle_connection(
    stream: &mut TcpStream,
    model: &Transformer,
    tokenizer: &Tokenizer,
    backend: &dyn Backend,
    cfg: &ServerConfig,
    req_id: u64,
) -> std::io::Result<()> {
    let _ = stream.set_nodelay(true);
    let Some((method, path, body)) = read_http_request(stream)? else {
        return Ok(());
    };

    if method == "OPTIONS" {
        return write_response(stream, "204 No Content", "text/plain", "");
    }

    let path_only = path.split('?').next().unwrap_or(&path);

    match (method.as_str(), path_only) {
        ("GET", "/") | ("GET", "/index.html") => {
            write_response(stream, "200 OK", "text/html; charset=utf-8", include_str!("../mcp tester/index.html"))
        }
        ("GET", "/health") => write_response(stream, "200 OK", "application/json", r#"{"status":"ok"}"#),
        ("GET", "/v1/models") => {
            let escaped = json_escape(&cfg.model_id);
            let resp = format!(
                r#"{{"object":"list","data":[{{"id":"{escaped}","object":"model","owned_by":"local"}}]}}"#
            );
            write_response(stream, "200 OK", "application/json", &resp)
        }
        ("POST", "/mcp") => handle_mcp_http(stream, model, tokenizer, backend, cfg, &body),
        ("POST", "/v1/chat/completions") | ("POST", "/v1/completions") => {
            let req = match parse_chat_request(&body, cfg, tokenizer) {
                Ok(r) => r,
                Err(msg) => {
                    let err_json = format!(r#"{{"error":{{"message":"{}","type":"invalid_request_error"}}}}"#, json_escape(&msg));
                    return write_response(stream, "400 Bad Request", "application/json", &err_json);
                }
            };
            run_completion(stream, model, tokenizer, backend, cfg, &req, req_id)
        }
        _ => write_response(
            stream,
            "404 Not Found",
            "application/json",
            r#"{"error":{"message":"not found","type":"not_found"}}"#,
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

fn handle_mcp_http(
    stream: &mut TcpStream,
    model: &Transformer,
    tokenizer: &Tokenizer,
    backend: &dyn Backend,
    cfg: &ServerConfig,
    body: &str,
) -> std::io::Result<()> {
    match handle_mcp_json(body, model, tokenizer, backend, cfg) {
        Some(resp) => write_response(stream, "200 OK", "application/json", &resp),
        None => write_response(stream, "202 Accepted", "application/json", "{}"),
    }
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

    let prompt = if let Some(msgs) = obj.get("messages").and_then(JsonValue::as_array) {
        let pairs = extract_message_pairs(msgs)?;
        let refs: Vec<(&str, &str)> = pairs.iter().map(|(r, c)| (r.as_str(), c.as_str())).collect();
        tokenizer.format_chat_messages(&refs)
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
    })
}

fn extract_message_pairs(msgs: &[JsonValue]) -> Result<Vec<(String, String)>, String> {
    if msgs.is_empty() {
        return Err("`messages` array is empty".to_string());
    }
    let mut pairs = Vec::with_capacity(msgs.len());
    for msg in msgs {
        let map = msg.as_object().ok_or("each message must be an object")?;
        let role = map.get("role").and_then(JsonValue::as_str).unwrap_or("user").to_string();
        let content = extract_content(map.get("content")).unwrap_or_default();
        pairs.push((role, content));
    }
    Ok(pairs)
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

fn run_completion(
    stream: &mut TcpStream,
    model: &Transformer,
    tokenizer: &Tokenizer,
    backend: &dyn Backend,
    cfg: &ServerConfig,
    req: &ChatRequest,
    req_id: u64,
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

    if req.stream {
        stream.write_all(
            b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n",
        )?;

        let mut finish_reason = "length";
        let mut decoder = StreamDecoder::new();
        if !logits.is_empty() {
            for _ in 0..req.max_tokens {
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
                    let chunk = format!(
                        "data: {{\"id\":\"{id}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{model_esc}\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{}\"}},\"finish_reason\":null}}]}}\n\n",
                        json_escape(&piece)
                    );
                    stream.write_all(chunk.as_bytes())?;
                    stream.flush()?;
                }

                logits = model.forward_token(backend, &mut kv, next_tok, pos);
                pos += 1;
            }
        }
        let tail = decoder.finish();
        if !tail.is_empty() {
            let chunk = format!(
                "data: {{\"id\":\"{id}\",\"object\":\"chat.completion.chunk\",\"created\":{created},\"model\":\"{model_esc}\",\"choices\":[{{\"index\":0,\"delta\":{{\"content\":\"{}\"}},\"finish_reason\":null}}]}}\n\n",
                json_escape(&tail)
            );
            stream.write_all(chunk.as_bytes())?;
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
    let resp = format!(
        "{{\"id\":\"{id}\",\"object\":\"chat.completion\",\"created\":{created},\"model\":\"{model_esc}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"{}\"}},\"finish_reason\":\"{finish_reason}\"}}],\"usage\":{{\"prompt_tokens\":{prompt_count},\"completion_tokens\":{completion_tokens},\"total_tokens\":{total_tokens}}}}}",
        json_escape(&generated)
    );
    write_response(stream, "200 OK", "application/json", &resp)
}

fn read_http_request(stream: &mut TcpStream) -> std::io::Result<Option<(String, String, String)>> {
    let mut reader = BufReader::new(stream.try_clone()?);
    let mut request_line = String::new();
    if reader.read_line(&mut request_line)? == 0 {
        return Ok(None);
    }
    let mut parts = request_line.trim_end().split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let path = parts.next().unwrap_or("/").to_string();

    let mut content_length = 0usize;
    loop {
        let mut header = String::new();
        if reader.read_line(&mut header)? == 0 {
            break;
        }
        let trimmed = header.trim_end();
        if trimmed.is_empty() {
            break;
        }
        if let Some((name, val)) = trimmed.split_once(':') {
            if name.trim().eq_ignore_ascii_case("content-length") {
                content_length = val.trim().parse().unwrap_or(0);
            }
        }
    }

    let mut body_bytes = vec![0u8; content_length];
    if content_length > 0 {
        reader.read_exact(&mut body_bytes)?;
    }
    let body = String::from_utf8_lossy(&body_bytes).into_owned();
    Ok(Some((method, path, body)))
}

fn write_response(stream: &mut TcpStream, status: &str, content_type: &str, body: &str) -> std::io::Result<()> {
    let header = format!(
        "HTTP/1.1 {status}\r\nContent-Type: {content_type}\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nConnection: close\r\n\r\n",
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
                {"role": "user", "content": "Hello \"world\"\nLine 2"}
            ],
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
        let pairs = extract_message_pairs(msgs).expect("pairs");
        assert_eq!(pairs.len(), 2);
        assert_eq!(pairs[0].0, "system");
        assert_eq!(pairs[1].0, "user");
        assert_eq!(pairs[1].1, "Hello \"world\"\nLine 2");
        assert_eq!(obj.get("max_tokens").and_then(JsonValue::as_f64), Some(128.0));
        assert_eq!(obj.get("stream").and_then(JsonValue::as_bool), Some(true));
        let _ = cfg;
    }
}
