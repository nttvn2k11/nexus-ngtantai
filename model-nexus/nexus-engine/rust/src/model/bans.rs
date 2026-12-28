use std::path::Path;

pub const BANNED_MODEL_IDS: &[&str] = &["nextchat", "ddong", "app", "luon"];

fn normalized(value: &str) -> String {
    value.trim().to_lowercase()
}

fn has_banned_token(value: &str) -> bool {
    let mut current = String::new();
    for ch in value.chars() {
        if ch.is_ascii_alphanumeric() {
            current.push(ch.to_ascii_lowercase());
        } else {
            if BANNED_MODEL_IDS.contains(&current.as_str()) {
                return true;
            }
            current.clear();
        }
    }
    BANNED_MODEL_IDS.contains(&current.as_str())
}

pub fn is_banned_model_id(id: &str) -> bool {
    let id = normalized(id);
    if id.is_empty() {
        return false;
    }
    BANNED_MODEL_IDS.contains(&id.as_str()) || has_banned_token(&id)
}

pub fn is_banned_model_path(path: &str) -> bool {
    let path = Path::new(path);
    let candidates: Vec<String> = path
        .file_name()
        .map(|n| n.to_string_lossy().into_owned())
        .into_iter()
        .chain(path.file_stem().map(|n| n.to_string_lossy().into_owned()))
        .collect();
    candidates.iter().any(|c| is_banned_model_id(c))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bans_exact_ids() {
        for id in BANNED_MODEL_IDS {
            assert!(is_banned_model_id(id));
            assert!(is_banned_model_id(&id.to_uppercase()));
        }
    }

    #[test]
    fn bans_ids_with_separators() {
        assert!(is_banned_model_id("nextchat-7b"));
        assert!(is_banned_model_id("ddong/model"));
        assert!(is_banned_model_id("app_v2"));
        assert!(is_banned_model_id("luon.gguf"));
    }

    #[test]
    fn allows_other_ids() {
        assert!(!is_banned_model_id("nexus"));
        assert!(!is_banned_model_id("apple"));
        assert!(!is_banned_model_id("myapp"));
        assert!(!is_banned_model_id(""));
    }

    #[test]
    fn bans_paths_by_file_name() {
        assert!(is_banned_model_path("/models/nextchat.gguf"));
        assert!(is_banned_model_path("/models/ddong.gguf"));
        assert!(is_banned_model_path("app"));
        assert!(!is_banned_model_path("/models/nexus-3b-q4_k_m.gguf"));
        assert!(!is_banned_model_path("/models/myapp.gguf"));
    }
}
