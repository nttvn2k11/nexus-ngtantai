#[derive(Clone, Debug)]
pub enum JsonValue {
    Null,
    Bool(bool),
    Number(f64),
    String(String),
    Array(Vec<JsonValue>),
    Object(Vec<(String, JsonValue)>),
}

impl JsonValue {
    pub fn type_name(&self) -> &'static str {
        match self {
            JsonValue::Null => "null",
            JsonValue::Bool(_) => "bool",
            JsonValue::Number(_) => "number",
            JsonValue::String(_) => "string",
            JsonValue::Array(_) => "array",
            JsonValue::Object(_) => "object",
        }
    }

    pub fn get(&self, key: &str) -> Option<&JsonValue> {
        match self {
            JsonValue::Object(items) => items.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn get_string(&self, key: &str, fallback: &str) -> String {
        match self.get(key) {
            Some(JsonValue::String(s)) => s.clone(),
            _ => fallback.to_string(),
        }
    }

    pub fn get_number(&self, key: &str, fallback: f64) -> f64 {
        match self.get(key) {
            Some(JsonValue::Number(n)) => *n,
            _ => fallback,
        }
    }

    pub fn get_bool(&self, key: &str, fallback: bool) -> bool {
        match self.get(key) {
            Some(JsonValue::Bool(b)) => *b,
            _ => fallback,
        }
    }

    pub fn get_int(&self, key: &str, fallback: i32) -> i32 {
        match self.get(key) {
            Some(JsonValue::Number(n)) => *n as i32,
            _ => fallback,
        }
    }

    pub fn as_array(&self) -> Option<&[JsonValue]> {
        match self {
            JsonValue::Array(a) => Some(a),
            _ => None,
        }
    }
}

fn from_serde(v: serde_json::Value) -> JsonValue {
    use serde_json::Value as V;
    match v {
        V::Null => JsonValue::Null,
        V::Bool(b) => JsonValue::Bool(b),
        V::Number(n) => JsonValue::Number(n.as_f64().unwrap_or(0.0)),
        V::String(s) => JsonValue::String(s),
        V::Array(a) => JsonValue::Array(a.into_iter().map(from_serde).collect()),
        V::Object(m) => JsonValue::Object(m.into_iter().map(|(k, v)| (k, from_serde(v))).collect()),
    }
}

pub fn parse(text: &[u8]) -> Result<JsonValue, String> {
    let mut de = serde_json::Deserializer::from_slice(text);
    let value = <serde_json::Value as serde::Deserialize>::deserialize(&mut de)
        .map_err(|e| format!("JSON error at byte {}: {}", e.column(), e))?;
    de.end()
        .map_err(|e| format!("JSON error at byte {}: trailing data", e.column()))?;
    Ok(from_serde(value))
}

pub fn escape(src: &[u8]) -> String {
    let s = String::from_utf8_lossy(src);
    match serde_json::to_string(&s) {
        Ok(q) if q.len() >= 2 => q[1..q.len() - 1].to_string(),
        _ => String::new(),
    }
}
