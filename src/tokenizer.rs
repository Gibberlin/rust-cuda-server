use std::collections::HashMap;

use crate::gguf::{GgufError, GgufFile};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChatTemplate {
    Raw,
    Spark,
    ChatMl,
    Llama3,
}

pub struct Tokenizer {
    vocab: Vec<String>,
    token_to_id: HashMap<String, u32>,
    scores: Vec<f32>,
    merges: HashMap<(String, String), usize>,
    special_tokens: Vec<(String, u32)>,
    pub bos_id: Option<u32>,
    pub eos_id: Option<u32>,
    pub add_bos_default: bool,
    pub chat_template: ChatTemplate,
    is_bpe: bool,
}

impl Tokenizer {
    pub fn from_gguf(gguf: &GgufFile) -> Result<Self, GgufError> {
        let tokens_val = gguf
            .metadata
            .get("tokenizer.ggml.tokens")
            .and_then(|v| v.as_array())
            .ok_or_else(|| GgufError("missing tokenizer.ggml.tokens".into()))?;

        let mut vocab = Vec::with_capacity(tokens_val.len());
        let mut token_to_id = HashMap::with_capacity(tokens_val.len());
        for (i, val) in tokens_val.iter().enumerate() {
            let s = val.as_str().unwrap_or("").to_string();
            token_to_id.insert(s.clone(), i as u32);
            vocab.push(s);
        }

        let scores = gguf
            .metadata
            .get("tokenizer.ggml.scores")
            .and_then(|v| v.as_array())
            .map(|arr| arr.iter().map(|v| v.as_f32().unwrap_or(0.0)).collect())
            .unwrap_or_else(|| vec![0.0; vocab.len()]);

        let mut merges = HashMap::new();
        if let Some(arr) = gguf.metadata.get("tokenizer.ggml.merges").and_then(|v| v.as_array()) {
            for (rank, item) in arr.iter().enumerate() {
                if let Some(line) = item.as_str() {
                    if let Some((a, b)) = line.split_once(' ') {
                        merges.insert((a.to_string(), b.to_string()), rank);
                    }
                }
            }
        }

        let model_kind = gguf
            .metadata
            .get("tokenizer.ggml.model")
            .and_then(|v| v.as_str())
            .unwrap_or("llama");
        let is_bpe = model_kind == "gpt2" || !merges.is_empty();

        let bos_id = gguf.metadata.get("tokenizer.ggml.bos_token_id").and_then(|v| v.as_u32());
        let eos_id = gguf.metadata.get("tokenizer.ggml.eos_token_id").and_then(|v| v.as_u32());
        let add_bos_default = gguf
            .metadata
            .get("tokenizer.ggml.add_bos_token")
            .and_then(|v| v.as_bool())
            .unwrap_or(true);

        let token_types = gguf
            .metadata
            .get("tokenizer.ggml.token_type")
            .and_then(|v| v.as_array());
        let mut special_tokens = Vec::new();
        for (i, tok) in vocab.iter().enumerate() {
            let is_ctrl = token_types
                .and_then(|arr| arr.get(i))
                .and_then(|v| v.as_u32())
                .map_or(false, |t| t == 3 || t == 4);
            let looks_special = (tok.starts_with("<|") && tok.ends_with("|>"))
                || (tok.starts_with("<｜") && tok.ends_with("｜>"))
                || tok == "<think>"
                || tok == "</think>";
            if (is_ctrl || looks_special) && !tok.is_empty() {
                special_tokens.push((tok.clone(), i as u32));
            }
        }
        special_tokens.sort_by(|a, b| b.0.len().cmp(&a.0.len()));

        let tmpl_str = gguf
            .metadata
            .get("tokenizer.chat_template")
            .and_then(|v| v.as_str())
            .unwrap_or("");
        let chat_template = if tmpl_str.contains("<|User|>") && tmpl_str.contains("<|Bot|>") {
            ChatTemplate::Spark
        } else if tmpl_str.contains("<|im_start|>") {
            ChatTemplate::ChatMl
        } else if tmpl_str.contains("<|start_header_id|>") {
            ChatTemplate::Llama3
        } else {
            ChatTemplate::Raw
        };

        Ok(Self {
            vocab,
            token_to_id,
            scores,
            merges,
            special_tokens,
            bos_id,
            eos_id,
            add_bos_default,
            chat_template,
            is_bpe,
        })
    }

    pub fn format_chat_turn(&self, user_msg: &str, is_first_turn: bool) -> String {
        match self.chat_template {
            ChatTemplate::Spark => {
                if is_first_turn {
                    format!(
                        "<｜start▁of▁sentence｜><|System|>\nyou are a helpful assistant.<｜end▁of▁sentence｜><｜start▁of▁sentence｜><|User|>{user_msg}<｜end▁of▁sentence｜><｜start▁of▁sentence｜><|Bot|></think>"
                    )
                } else {
                    format!(
                        "<｜end▁of▁sentence｜><｜start▁of▁sentence｜><|User|>{user_msg}<｜end▁of▁sentence｜><｜start▁of▁sentence｜><|Bot|></think>"
                    )
                }
            }
            ChatTemplate::ChatMl => {
                format!("<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n")
            }
            ChatTemplate::Llama3 => {
                format!("<|start_header_id|>user<|end_header_id|>\n\n{user_msg}<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n")
            }
            ChatTemplate::Raw => user_msg.to_string(),
        }
    }

    pub fn format_chat_messages(&self, msgs: &[(&str, &str)]) -> String {
        match self.chat_template {
            ChatTemplate::Spark => {
                let mut sys = "you are a helpful assistant.";
                if let Some(&(role, content)) = msgs.first() {
                    if role == "system" && !content.is_empty() {
                        sys = content;
                    }
                }
                let mut out = format!("<｜start▁of▁sentence｜><|System|>\n{sys}<｜end▁of▁sentence｜>");
                for (idx, &(role, content)) in msgs.iter().enumerate() {
                    match role {
                        "system" if idx == 0 => {}
                        "system" => {
                            out.push_str(&format!("<｜start▁of▁sentence｜><|System|>\n{content}<｜end▁of▁sentence｜>"));
                        }
                        "assistant" => {
                            out.push_str(&format!("<｜start▁of▁sentence｜><|Bot|></think>{content}<｜end▁of▁sentence｜>"));
                        }
                        _ => {
                            out.push_str(&format!("<｜start▁of▁sentence｜><|User|>{content}<｜end▁of▁sentence｜>"));
                        }
                    }
                }
                out.push_str("<｜start▁of▁sentence｜><|Bot|></think>");
                out
            }
            ChatTemplate::ChatMl => {
                let mut out = String::new();
                for &(role, content) in msgs {
                    out.push_str(&format!("<|im_start|>{role}\n{content}<|im_end|>\n"));
                }
                out.push_str("<|im_start|>assistant\n");
                out
            }
            ChatTemplate::Llama3 => {
                let mut out = String::new();
                for &(role, content) in msgs {
                    out.push_str(&format!("<|start_header_id|>{role}<|end_header_id|>\n\n{content}<|eot_id|>"));
                }
                out.push_str("<|start_header_id|>assistant<|end_header_id|>\n\n");
                out
            }
            ChatTemplate::Raw => {
                if msgs.len() == 1 {
                    return msgs[0].1.to_string();
                }
                let mut out = String::new();
                for &(role, content) in msgs {
                    out.push_str(role);
                    out.push_str(": ");
                    out.push_str(content);
                    out.push('\n');
                }
                out.push_str("assistant:");
                out
            }
        }
    }

    pub fn encode(&self, text: &str, add_bos: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if add_bos && self.add_bos_default {
            if let Some(bos) = self.bos_id {
                out.push(bos);
            }
        }
        if text.is_empty() {
            return out;
        }

        let mut rest = text;
        while !rest.is_empty() {
            let mut earliest: Option<(usize, usize, u32)> = None;
            for (tok, id) in &self.special_tokens {
                if let Some(pos) = rest.find(tok.as_str()) {
                    let better = match earliest {
                        None => true,
                        Some((best_pos, best_len, _)) => {
                            pos < best_pos || (pos == best_pos && tok.len() > best_len)
                        }
                    };
                    if better {
                        earliest = Some((pos, tok.len(), *id));
                    }
                }
            }
            match earliest {
                Some((pos, len, id)) => {
                    if pos > 0 {
                        self.encode_plain(&rest[..pos], &mut out);
                    }
                    out.push(id);
                    rest = &rest[pos + len..];
                }
                None => {
                    self.encode_plain(rest, &mut out);
                    break;
                }
            }
        }
        out
    }

    fn encode_plain(&self, text: &str, out: &mut Vec<u32>) {
        if self.is_bpe {
            for chunk in bpe_pretokenize(text) {
                self.encode_bpe_chunk(&chunk, out);
            }
            return;
        }

        // SentencePiece prepends space-marker '▁' and replaces spaces.
        let normalized = format!("▁{}", text.replace(' ', "▁"));
        let mut symbols: Vec<String> = normalized.chars().map(|c| c.to_string()).collect();

        loop {
            let mut best_rank: Option<(usize, usize)> = None;
            let mut best_score = f32::NEG_INFINITY;

            for i in 0..symbols.len().saturating_sub(1) {
                let merged = format!("{}{}", symbols[i], symbols[i + 1]);
                if let Some(&id) = self.token_to_id.get(&merged) {
                    let score = self.scores.get(id as usize).copied().unwrap_or(0.0);
                    if score > best_score {
                        best_score = score;
                        best_rank = Some((i, 0));
                    }
                }
            }

            let Some((idx, _)) = best_rank else { break };
            let merged = format!("{}{}", symbols[idx], symbols[idx + 1]);
            symbols[idx] = merged;
            symbols.remove(idx + 1);
        }

        self.push_symbols(&symbols, out);
    }

    fn encode_bpe_chunk(&self, chunk: &str, out: &mut Vec<u32>) {
        let normalized = encode_gpt2_bytes(chunk);
        let mut symbols: Vec<String> = normalized.chars().map(|c| c.to_string()).collect();

        loop {
            let mut best_rank: Option<(usize, usize)> = None;
            for i in 0..symbols.len().saturating_sub(1) {
                if let Some(&rank) = self.merges.get(&(symbols[i].clone(), symbols[i + 1].clone())) {
                    if best_rank.map_or(true, |(_, r)| rank < r) {
                        best_rank = Some((i, rank));
                    }
                }
            }
            let Some((idx, _)) = best_rank else { break };
            let merged = format!("{}{}", symbols[idx], symbols[idx + 1]);
            symbols[idx] = merged;
            symbols.remove(idx + 1);
        }

        self.push_symbols(&symbols, out);
    }

    fn push_symbols(&self, symbols: &[String], out: &mut Vec<u32>) {
        for sym in symbols {
            if let Some(&id) = self.token_to_id.get(sym) {
                out.push(id);
            } else {
                for b in sym.as_bytes() {
                    let hex = format!("<0x{b:02X}>");
                    if let Some(&id) = self.token_to_id.get(&hex) {
                        out.push(id);
                    }
                }
            }
        }
    }

    pub fn decode_token_bytes(&self, id: u32) -> Vec<u8> {
        let Some(piece) = self.vocab.get(id as usize) else {
            return Vec::new();
        };
        if piece.starts_with("<0x") && piece.ends_with('>') && piece.len() == 6 {
            if let Ok(byte) = u8::from_str_radix(&piece[3..5], 16) {
                return vec![byte];
            }
        }
        if self.is_bpe {
            decode_gpt2_raw_bytes(piece)
        } else {
            piece.replace('▁', " ").into_bytes()
        }
    }

    pub fn decode_token(&self, id: u32) -> String {
        String::from_utf8_lossy(&self.decode_token_bytes(id)).into_owned()
    }
}

pub struct StreamDecoder {
    pending: Vec<u8>,
}

impl StreamDecoder {
    pub fn new() -> Self {
        Self { pending: Vec::new() }
    }

    pub fn push(&mut self, tokenizer: &Tokenizer, id: u32) -> String {
        self.pending.extend_from_slice(&tokenizer.decode_token_bytes(id));
        let mut out = String::new();
        loop {
            match std::str::from_utf8(&self.pending) {
                Ok(valid) => {
                    out.push_str(valid);
                    self.pending.clear();
                    break;
                }
                Err(err) => {
                    let valid_up_to = err.valid_up_to();
                    if valid_up_to > 0 {
                        let valid = std::str::from_utf8(&self.pending[..valid_up_to]).unwrap();
                        out.push_str(valid);
                        self.pending.drain(..valid_up_to);
                    }
                    if let Some(err_len) = err.error_len() {
                        out.push('\u{FFFD}');
                        self.pending.drain(..err_len);
                    } else {
                        // Incomplete UTF-8 sequence at end; wait for next token.
                        break;
                    }
                }
            }
        }
        out
    }

    pub fn finish(&mut self) -> String {
        if self.pending.is_empty() {
            return String::new();
        }
        let s = String::from_utf8_lossy(&self.pending).into_owned();
        self.pending.clear();
        s
    }
}

fn gpt2_byte_to_char(b: u8) -> char {
    match b {
        b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF => b as char,
        _ => {
            let mut offset = 0u32;
            for x in 0..b {
                if !matches!(x, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF) {
                    offset += 1;
                }
            }
            char::from_u32(256 + offset).unwrap_or('?')
        }
    }
}

fn gpt2_char_to_byte(c: char) -> Option<u8> {
    let code = c as u32;
    if code <= 0xFF && matches!(code as u8, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF) {
        return Some(code as u8);
    }
    if (256..324).contains(&code) {
        let target = code - 256;
        let mut offset = 0u32;
        for b in 0u8..=255 {
            if !matches!(b, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF) {
                if offset == target {
                    return Some(b);
                }
                offset += 1;
            }
        }
    }
    None
}

fn encode_gpt2_bytes(text: &str) -> String {
    text.as_bytes().iter().map(|&b| gpt2_byte_to_char(b)).collect()
}

fn is_cjk_or_kana(c: char) -> bool {
    matches!(c as u32, 0x4E00..=0x9FA5 | 0x3040..=0x309F | 0x30A0..=0x30FF)
}

fn is_ascii_punct_or_sym(c: char) -> bool {
    matches!(
        c,
        '!' | '"' | '#' | '$' | '%' | '&' | '\'' | '(' | ')' | '*' | '+' | ',' | '-' | '.' | '/'
            | ':' | ';' | '<' | '=' | '>' | '?' | '@' | '[' | '\\' | ']' | '^' | '_' | '`' | '{'
            | '|' | '}' | '~'
    )
}

fn is_punct_or_sym(c: char) -> bool {
    is_ascii_punct_or_sym(c)
        || matches!(
            c as u32,
            0x2000..=0x206F | 0x3000..=0x303F | 0xFF01..=0xFF0F | 0xFF1A..=0xFF20 | 0xFF3B..=0xFF40 | 0xFF5B..=0xFF65
        )
}

pub(crate) fn bpe_pretokenize(text: &str) -> Vec<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut chunks = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        // 1. \p{N}{1,3}
        if c.is_numeric() {
            let mut chunk = String::new();
            let mut count = 0;
            while i < chars.len() && chars[i].is_numeric() && count < 3 {
                chunk.push(chars[i]);
                i += 1;
                count += 1;
            }
            chunks.push(chunk);
            continue;
        }
        // 2. [一-龥぀-ゟ゠-ヿ]+
        if is_cjk_or_kana(c) {
            let mut chunk = String::new();
            while i < chars.len() && is_cjk_or_kana(chars[i]) {
                chunk.push(chars[i]);
                i += 1;
            }
            chunks.push(chunk);
            continue;
        }
        // 3. [\r\n]
        if c == '\r' || c == '\n' {
            chunks.push(c.to_string());
            i += 1;
            continue;
        }
        // 4. [!"#$%&'()*+,\-./:;<=>?@\[\\\]^_`{|}~][A-Za-z]+
        if is_ascii_punct_or_sym(c) && i + 1 < chars.len() && chars[i + 1].is_ascii_alphabetic() {
            let mut chunk = String::new();
            chunk.push(c);
            i += 1;
            while i < chars.len() && chars[i].is_ascii_alphabetic() {
                chunk.push(chars[i]);
                i += 1;
            }
            chunks.push(chunk);
            continue;
        }
        // 5. [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
        if !c.is_alphabetic()
            && !is_punct_or_sym(c)
            && i + 1 < chars.len()
            && chars[i + 1].is_alphabetic()
            && !is_cjk_or_kana(chars[i + 1])
        {
            let mut chunk = String::new();
            chunk.push(c);
            i += 1;
            while i < chars.len() && chars[i].is_alphabetic() && !is_cjk_or_kana(chars[i]) {
                chunk.push(chars[i]);
                i += 1;
            }
            chunks.push(chunk);
            continue;
        }
        if c.is_alphabetic() {
            let mut chunk = String::new();
            while i < chars.len() && chars[i].is_alphabetic() && !is_cjk_or_kana(chars[i]) {
                chunk.push(chars[i]);
                i += 1;
            }
            chunks.push(chunk);
            continue;
        }
        // 6.  ?[\p{P}\p{S}]+
        if c == ' ' && i + 1 < chars.len() && is_punct_or_sym(chars[i + 1]) {
            let mut chunk = String::new();
            chunk.push(' ');
            i += 1;
            while i < chars.len() && is_punct_or_sym(chars[i]) {
                chunk.push(chars[i]);
                i += 1;
            }
            chunks.push(chunk);
            continue;
        }
        if is_punct_or_sym(c) {
            let mut chunk = String::new();
            while i < chars.len() && is_punct_or_sym(chars[i]) {
                chunk.push(chars[i]);
                i += 1;
            }
            chunks.push(chunk);
            continue;
        }
        // 7. \s+(?!\S)|\s+ — keep the last space before a non-space if it can attach to the next token
        if c.is_whitespace() {
            let mut chunk = String::new();
            while i < chars.len() && chars[i].is_whitespace() && chars[i] != '\r' && chars[i] != '\n' {
                // Leave a single ' ' if the next char is a letter or punct so rule 5/6 attaches it.
                if chars[i] == ' '
                    && i + 1 < chars.len()
                    && ((chars[i + 1].is_alphabetic() && !is_cjk_or_kana(chars[i + 1]))
                        || is_punct_or_sym(chars[i + 1]))
                {
                    break;
                }
                chunk.push(chars[i]);
                i += 1;
            }
            if !chunk.is_empty() {
                chunks.push(chunk);
                continue;
            }
        }
        chunks.push(c.to_string());
        i += 1;
    }
    chunks
}

fn decode_gpt2_raw_bytes(piece: &str) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(piece.len());
    for ch in piece.chars() {
        if let Some(b) = gpt2_char_to_byte(ch) {
            bytes.push(b);
        } else {
            let mut buf = [0u8; 4];
            bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
        }
    }
    bytes
}
