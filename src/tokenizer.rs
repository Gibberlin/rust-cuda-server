use std::collections::HashMap;

use crate::gguf::{GgufError, GgufFile};

pub struct Tokenizer {
    vocab: Vec<String>,
    token_to_id: HashMap<String, u32>,
    scores: Vec<f32>,
    merges: HashMap<(String, String), usize>,
    pub bos_id: Option<u32>,
    pub eos_id: Option<u32>,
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

        Ok(Self {
            vocab,
            token_to_id,
            scores,
            merges,
            bos_id,
            eos_id,
            is_bpe,
        })
    }

    pub fn encode(&self, text: &str, add_bos: bool) -> Vec<u32> {
        let mut out = Vec::new();
        if add_bos {
            if let Some(bos) = self.bos_id {
                out.push(bos);
            }
        }
        if text.is_empty() {
            return out;
        }

        // SentencePiece prepends space-marker '▁' and replaces spaces.
        let normalized = if self.is_bpe {
            encode_gpt2_bytes(text)
        } else {
            format!("▁{}", text.replace(' ', "▁"))
        };

        let mut symbols: Vec<String> = normalized
            .chars()
            .map(|c| c.to_string())
            .collect();

        loop {
            let mut best_rank: Option<(usize, usize)> = None;
            let mut best_score = f32::NEG_INFINITY;

            for i in 0..symbols.len().saturating_sub(1) {
                if self.is_bpe {
                    if let Some(&rank) = self.merges.get(&(symbols[i].clone(), symbols[i + 1].clone())) {
                        if best_rank.map_or(true, |(_, r)| rank < r) {
                            best_rank = Some((i, rank));
                        }
                    }
                } else {
                    let merged = format!("{}{}", symbols[i], symbols[i + 1]);
                    if let Some(&id) = self.token_to_id.get(&merged) {
                        let score = self.scores.get(id as usize).copied().unwrap_or(0.0);
                        if score > best_score {
                            best_score = score;
                            best_rank = Some((i, 0));
                        }
                    }
                }
            }

            let Some((idx, _)) = best_rank else { break };
            let merged = format!("{}{}", symbols[idx], symbols[idx + 1]);
            symbols[idx] = merged;
            symbols.remove(idx + 1);
        }

        for sym in symbols {
            if let Some(&id) = self.token_to_id.get(&sym) {
                out.push(id);
            } else {
                // Byte-fallback <0xXX> for unknown UTF-8 sequences.
                for b in sym.as_bytes() {
                    let hex = format!("<0x{b:02X}>");
                    if let Some(&id) = self.token_to_id.get(&hex) {
                        out.push(id);
                    }
                }
            }
        }
        out
    }

    pub fn decode_token(&self, id: u32) -> String {
        let Some(piece) = self.vocab.get(id as usize) else {
            return String::new();
        };
        if piece.starts_with("<0x") && piece.ends_with('>') && piece.len() == 6 {
            if let Ok(byte) = u8::from_str_radix(&piece[3..5], 16) {
                return String::from_utf8_lossy(&[byte]).into_owned();
            }
        }
        if self.is_bpe {
            decode_gpt2_bytes(piece)
        } else {
            piece.replace('▁', " ")
        }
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

fn decode_gpt2_bytes(piece: &str) -> String {
    let mut bytes = Vec::with_capacity(piece.len());
    for ch in piece.chars() {
        if let Some(b) = gpt2_char_to_byte(ch) {
            bytes.push(b);
        } else {
            let mut buf = [0u8; 4];
            bytes.extend_from_slice(ch.encode_utf8(&mut buf).as_bytes());
        }
    }
    String::from_utf8_lossy(&bytes).into_owned()
}
