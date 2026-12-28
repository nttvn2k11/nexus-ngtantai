use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, Default)]
pub struct Profile {
    pub threads: Option<i32>,
    pub max_batch: Option<i32>,
    pub attn_tile: Option<usize>,
    pub row_tile: Option<usize>,
    pub pair_row_tile: Option<usize>,
    pub pairs_tile_tokens: Option<usize>,
}

const LARGE_EXPERT_THRESHOLD: i64 = 120_000_000;

fn env_override(name: &str) -> Option<String> {
    std::env::var(name).ok().filter(|v| !v.is_empty())
}

fn env_usize(name: &str) -> Option<usize> {
    env_override(name).and_then(|v| v.trim().parse::<usize>().ok())
}

fn env_i32(name: &str) -> Option<i32> {
    env_override(name).and_then(|v| v.trim().parse::<i32>().ok())
}

fn large_expert_profile() -> Profile {
    Profile {
        threads: None,
        max_batch: Some(256),
        attn_tile: Some(4),
        row_tile: Some(1),
        pair_row_tile: Some(1),
        pairs_tile_tokens: Some(16),
    }
}

pub fn resolve(moe_ffn: i32, hidden: i32, n_experts: i32) -> Profile {
    static CACHE: OnceLock<Profile> = OnceLock::new();
    *CACHE.get_or_init(|| {
        let expert = moe_ffn as i64 * hidden as i64;
        let mut p = if n_experts > 0 && expert >= LARGE_EXPERT_THRESHOLD {
            large_expert_profile()
        } else {
            Profile::default()
        };
        if let Some(v) = env_i32("NEXUS_PROFILE_THREADS") {
            p.threads = Some(v);
        }
        if let Some(v) = env_i32("NEXUS_PROFILE_MAX_BATCH") {
            p.max_batch = Some(v);
        }
        if let Some(v) = env_usize("NEXUS_ATTN_TQ") {
            p.attn_tile = Some(v);
        }
        if let Some(v) = env_usize("NEXUS_ROW_TILE") {
            p.row_tile = Some(v);
        }
        if let Some(v) = env_usize("NEXUS_PAIR_ROW_TILE") {
            p.pair_row_tile = Some(v);
        }
        if let Some(v) = env_usize("NEXUS_PAIRS_TILE_TOKENS") {
            p.pairs_tile_tokens = Some(v);
        }
        p
    })
}

pub fn apply(p: &Profile) {
    let set = |name: &str, val: String| {
        if env_override(name).is_none() {
            std::env::set_var(name, val);
        }
    };
    if let Some(v) = p.attn_tile {
        set("NEXUS_ATTN_TQ", v.to_string());
    }
    if let Some(v) = p.row_tile {
        set("NEXUS_ROW_TILE", v.to_string());
    }
    if let Some(v) = p.pair_row_tile {
        set("NEXUS_PAIR_ROW_TILE", v.to_string());
    }
    if let Some(v) = p.pairs_tile_tokens {
        set("NEXUS_PAIRS_TILE_TOKENS", v.to_string());
    }
    crate::core::simd::reload_config();
}