use std::collections::VecDeque;

#[derive(Debug, Clone, Copy)]
pub struct SamplerConfig {
    pub temp: f32,
    pub top_k: usize,
    pub top_p: f32,
    pub min_p: f32,
    pub repeat_penalty: f32,
    pub repeat_last_n: usize,
    pub seed: u64,
}

impl Default for SamplerConfig {
    fn default() -> Self {
        Self {
            temp: 0.7,
            top_k: 40,
            top_p: 0.9,
            min_p: 0.05,
            repeat_penalty: 1.1,
            repeat_last_n: 64,
            seed: 0x9E37_79B9_7F4A_7C15,
        }
    }
}

pub struct Sampler {
    cfg: SamplerConfig,
    rng_state: u64,
    recent: VecDeque<u32>,
}

impl Sampler {
    pub fn new(cfg: SamplerConfig) -> Self {
        let seed = if cfg.seed == 0 { 0x9E37_79B9_7F4A_7C15 } else { cfg.seed };
        Self {
            cfg,
            rng_state: seed,
            recent: VecDeque::with_capacity(cfg.repeat_last_n + 1),
        }
    }

    #[inline]
    fn next_f32(&mut self) -> f32 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng_state = x;
        ((x >> 40) as f32) / ((1u64 << 24) as f32)
    }

    pub fn sample(&mut self, logits: &[f32]) -> u32 {
        let mut adjusted;
        let logits = if self.cfg.repeat_penalty > 1.0 && !self.recent.is_empty() {
            adjusted = logits.to_vec();
            for &tok in &self.recent {
                if let Some(v) = adjusted.get_mut(tok as usize) {
                    if *v > 0.0 {
                        *v /= self.cfg.repeat_penalty;
                    } else {
                        *v *= self.cfg.repeat_penalty;
                    }
                }
            }
            &adjusted
        } else {
            logits
        };

        let picked = if self.cfg.temp <= 0.0 {
            argmax(logits)
        } else {
            self.sample_stochastic(logits)
        };

        if self.cfg.repeat_last_n > 0 {
            if self.recent.len() >= self.cfg.repeat_last_n {
                self.recent.pop_front();
            }
            self.recent.push_back(picked);
        }
        picked
    }

    fn sample_stochastic(&mut self, logits: &[f32]) -> u32 {

        let mut candidates: Vec<(u32, f32)> = logits
            .iter()
            .enumerate()
            .map(|(i, &v)| (i as u32, v))
            .collect();

        if self.cfg.top_k > 0 && self.cfg.top_k < candidates.len() {
            let k = self.cfg.top_k;
            candidates.select_nth_unstable_by(k, |a, b| b.1.total_cmp(&a.1));
            candidates.truncate(k);
        }
        candidates.sort_unstable_by(|a, b| b.1.total_cmp(&a.1));

        let max_logit = candidates[0].1;
        let inv_temp = 1.0 / self.cfg.temp;

        let mut sum = 0.0f32;
        for item in &mut candidates {
            let p = ((item.1 - max_logit) * inv_temp).exp();
            item.1 = p;
            sum += p;
        }
        for item in &mut candidates {
            item.1 /= sum;
        }

        if self.cfg.min_p > 0.0 {
            let threshold = candidates[0].1 * self.cfg.min_p;
            candidates.retain(|&(_, p)| p >= threshold);
        }

        if self.cfg.top_p < 1.0 && candidates.len() > 1 {
            let mut cum = 0.0f32;
            let mut keep = candidates.len();
            for (i, &(_, p)) in candidates.iter().enumerate() {
                cum += p;
                if cum >= self.cfg.top_p {
                    keep = i + 1;
                    break;
                }
            }
            candidates.truncate(keep.max(1));
        }

        let total: f32 = candidates.iter().map(|&(_, p)| p).sum();
        let r = self.next_f32() * total;
        let mut acc = 0.0f32;
        for &(id, p) in &candidates {
            acc += p;
            if acc >= r {
                return id;
            }
        }
        candidates[0].0
    }
}

fn argmax(logits: &[f32]) -> u32 {
    let mut best_id = 0u32;
    let mut best_val = f32::NEG_INFINITY;
    for (i, &v) in logits.iter().enumerate() {
        if v > best_val {
            best_val = v;
            best_id = i as u32;
        }
    }
    best_id
}
