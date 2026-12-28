use crate::api::json::{escape, parse, JsonValue};
use crate::error::{NxError, NxResult};
use crate::model::engine::{AttentionTrace, Engine, EngineConfig};
use crate::model::model::Model;
use crate::model::sampler::{sampler_defaults, SamplerParams};
use crate::model::tokenizer::{
    Tokenizer, NX_TOKEN_ENDOFTEXT, NX_TOKEN_IM_END, NX_TOKEN_IM_START,
};
use std::io::{Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::mpsc::{self, Receiver, Sender};
use std::sync::{Arc, Mutex};
use std::time::Duration;

const NEXUS_MAX_REQUEST: usize = 64 * 1024 * 1024;
const NEXUS_MAX_STOPS: usize = 4;
const NEXUS_VN_SYSTEM: &str = "Bạn là một người Việt Nam.";

const NEXUS_WEBUI: &str = include_str!("webui.html");

pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub context: i32,
    pub threads: i32,
    pub max_batch: i32,
    pub lanes: i32,
    pub model_name: String,
    pub verbose: bool,
    pub thermal_mode: crate::platform::ThermalMode,
    pub max_temp_c: f32,
}

enum Msg {
    Token(i32),
    Done,
    Err(String),
}

struct Job {
    ids: Vec<i32>,
    question: String,
    max_tokens: i32,
    params: SamplerParams,
    tx: Sender<Msg>,
}

struct TraceJob {
    ids: Vec<i32>,
    question: String,
    tx: Sender<Result<String, String>>,
}

enum SchedItem {
    Complete(Job),
    Trace(TraceJob),
}

struct DisplayTok {
    text: String,
    role: &'static str,
    first_id: i32,
    raw_indices: Vec<usize>,
}

fn serialize_trace_json(
    seq: u64,
    question_hint: &str,
    tr: &AttentionTrace,
    tok: &Tokenizer,
) -> String {
    use std::fmt::Write as _;

    let t_raw = tr.tokens.len();
    if t_raw == 0 {
        return "{\"has_trace\":false}".to_string();
    }

    let mut raw_roles: Vec<&'static str> = vec!["user"; t_raw];
    let mut section: &'static str = "user";
    let mut expect_role_word = false;
    let mut expect_role_nl = false;
    for (i, &id) in tr.tokens.iter().enumerate() {
        if id == NX_TOKEN_IM_START {
            raw_roles[i] = "control";
            expect_role_word = true;
            expect_role_nl = false;
            continue;
        }
        if id == NX_TOKEN_IM_END || id == NX_TOKEN_ENDOFTEXT {
            raw_roles[i] = "control";
            expect_role_word = false;
            expect_role_nl = false;
            continue;
        }
        let b = tok.decode_bytes(&[id]);
        if expect_role_word {
            let s = String::from_utf8_lossy(&b);
            let trimmed = s.trim();
            section = match trimmed {
                "system" => "system",
                "user" => "user",
                "assistant" => "assistant",
                _ => "user",
            };
            raw_roles[i] = "control";
            expect_role_word = false;
            expect_role_nl = !s.ends_with('\n');
            continue;
        }
        if expect_role_nl && b == b"\n" {
            raw_roles[i] = "control";
            expect_role_nl = false;
            continue;
        }
        if b == b"\n" && i > 0 && tr.tokens[i - 1] == NX_TOKEN_IM_END {
            raw_roles[i] = "control";
            continue;
        }
        raw_roles[i] = section;
    }

    let mut groups: Vec<DisplayTok> = Vec::with_capacity(t_raw);
    let mut i = 0usize;
    while i < t_raw {
        let id = tr.tokens[i];
        let role = raw_roles[i];
        if id == NX_TOKEN_IM_START {
            groups.push(DisplayTok {
                text: "<bắt đầu>".to_string(),
                role: "control",
                first_id: id,
                raw_indices: vec![i],
            });
            i += 1;
            continue;
        }
        if id == NX_TOKEN_IM_END || id == NX_TOKEN_ENDOFTEXT {
            groups.push(DisplayTok {
                text: "<kết thúc>".to_string(),
                role: "control",
                first_id: id,
                raw_indices: vec![i],
            });
            i += 1;
            continue;
        }
        let mut raw_indices = vec![i];
        let mut acc = tok.decode_bytes(&[id]);
        let mut j = i + 1;
        while std::str::from_utf8(&acc).is_err() && j < t_raw && raw_roles[j] == role {
            acc.extend_from_slice(&tok.decode_bytes(&[tr.tokens[j]]));
            raw_indices.push(j);
            j += 1;
        }
        let mut text = String::from_utf8_lossy(&acc).into_owned();
        if role == "control" {
            let trimmed = text.trim();
            text = if trimmed.is_empty() {
                "↵".to_string()
            } else {
                trimmed.to_string()
            };
        }
        groups.push(DisplayTok {
            text,
            role,
            first_id: id,
            raw_indices,
        });
        i = j;
    }

    if let Some(last) = groups.last_mut() {
        if last.role == "control" && section == "assistant" {
            last.role = "trigger";
            last.text = "→ AI trả lời".to_string();
        }
    }

    let g_len = groups.len();
    let question = if !question_hint.trim().is_empty() {
        question_hint.trim().to_string()
    } else {
        let mut q = String::new();
        for g in &groups {
            if g.role == "user" {
                q.push_str(&g.text);
            }
        }
        q.trim().to_string()
    };

    let n_layers = tr.n_layers;
    let n_heads = tr.n_heads;
    let inv_h = if n_heads > 0 {
        1.0 / (n_heads as f32)
    } else {
        0.0
    };

    let mut out = String::with_capacity(n_layers * (g_len * g_len * 2 + n_heads * g_len * 3) + 4096);
    let _ = write!(
        out,
        "{{\"has_trace\":true,\"seq\":{},\"question\":\"{}\",\"trace_ms\":{:.1},\"raw_token_count\":{},\"n_layers\":{},\"n_heads\":{},\"tokens\":[",
        seq,
        escape(question.as_bytes()),
        tr.trace_ms,
        t_raw,
        n_layers,
        n_heads,
    );
    for (gi, g) in groups.iter().enumerate() {
        if gi > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"index\":{},\"id\":{},\"text\":\"{}\",\"role\":\"{}\"}}",
            gi,
            g.first_id,
            escape(g.text.as_bytes()),
            g.role,
        );
    }
    out.push_str("],\"next_predictions\":[");
    for (pi, &(tid, prob)) in tr.top_next.iter().enumerate() {
        if pi > 0 {
            out.push(',');
        }
        let piece = if tid == NX_TOKEN_IM_END || tid == NX_TOKEN_ENDOFTEXT {
            "<kết thúc>".to_string()
        } else {
            let b = tok.decode_bytes(&[tid]);
            let s = String::from_utf8_lossy(&b).into_owned();
            if s == "\n" {
                "↵ (xuống dòng)".to_string()
            } else {
                s
            }
        };
        let _ = write!(
            out,
            "{{\"id\":{},\"text\":\"{}\",\"prob_pct\":{:.2}}}",
            tid,
            escape(piece.as_bytes()),
            prob * 100.0,
        );
    }
    out.push_str("],\"layers\":[");

    let layer_stride = n_heads * t_raw * t_raw;
    let head_stride = t_raw * t_raw;
    let last_group = &groups[g_len - 1];
    let log_g = (g_len.max(2) as f32).ln();

    for li in 0..n_layers {
        if li > 0 {
            out.push(',');
        }
        let lbase = li * layer_stride;
        let _ = write!(
            out,
            "{{\"layer\":{},\"is_moe\":{},\"attn_norm\":{:.3},\"resid_norm\":{:.3},\"moe_weights\":[",
            li,
            tr.layer_is_moe.get(li).copied().unwrap_or(false),
            tr.layer_attn_norm.get(li).copied().unwrap_or(0.0),
            tr.layer_resid_norm.get(li).copied().unwrap_or(0.0),
        );
        if let Some(mw) = tr.layer_moe_w.get(li) {
            for (ei, &v) in mw.iter().enumerate() {
                if ei > 0 {
                    out.push(',');
                }
                let _ = write!(out, "{:.4}", v);
            }
        }
        out.push_str("],\"avg_matrix\":[");

        let mut first_cell = true;
        for qi in 0..g_len {
            let q_raws = &groups[qi].raw_indices;
            let inv_q = 1.0 / (q_raws.len().max(1) as f32);
            let mut row_vals = vec![0.0f32; qi + 1];
            let mut row_sum = 0.0f32;
            for ki in 0..=qi {
                let k_raws = &groups[ki].raw_indices;
                let mut acc = 0.0f32;
                for &qr in q_raws {
                    for h in 0..n_heads {
                        let rbase = lbase + h * head_stride + qr * t_raw;
                        for &kr in k_raws {
                            if kr <= qr {
                                acc += tr.weights[rbase + kr];
                            }
                        }
                    }
                }
                let v = acc * inv_h * inv_q;
                row_vals[ki] = v;
                row_sum += v;
            }
            let norm = if row_sum > 1e-6 { 1000.0 / row_sum } else { 0.0 };
            for ki in 0..=qi {
                if !first_cell {
                    out.push(',');
                }
                first_cell = false;
                let pm = (row_vals[ki] * norm).round().clamp(0.0, 1000.0) as u16;
                let _ = write!(out, "{}", pm);
            }
        }

        out.push_str("],\"last_heads\":[");
        let mut head_focus = vec![0.0f32; n_heads];
        let last_raw = *last_group.raw_indices.last().unwrap_or(&(t_raw - 1));
        for h in 0..n_heads {
            if h > 0 {
                out.push(',');
            }
            out.push('[');
            let rbase = lbase + h * head_stride + last_raw * t_raw;
            let mut h_vals = vec![0.0f32; g_len];
            let mut h_sum = 0.0f32;
            for ki in 0..g_len {
                let mut acc = 0.0f32;
                for &kr in &groups[ki].raw_indices {
                    if kr <= last_raw {
                        acc += tr.weights[rbase + kr];
                    }
                }
                h_vals[ki] = acc;
                h_sum += acc;
            }
            let inv_s = if h_sum > 1e-6 { 1.0 / h_sum } else { 0.0 };
            let mut ent = 0.0f32;
            for ki in 0..g_len {
                if ki > 0 {
                    out.push(',');
                }
                let p = h_vals[ki] * inv_s;
                if p > 1e-7 {
                    ent -= p * p.ln();
                }
                let pm = (p * 1000.0).round().clamp(0.0, 1000.0) as u16;
                let _ = write!(out, "{}", pm);
            }
            out.push(']');
            head_focus[h] = (1.0 - (ent / log_g)).clamp(0.0, 1.0);
        }
        out.push_str("],\"head_focus\":[");
        for h in 0..n_heads {
            if h > 0 {
                out.push(',');
            }
            let _ = write!(out, "{:.3}", head_focus[h]);
        }
        out.push_str("]}");
    }
    out.push_str("]}");
    out
}

fn serve_single(eng: &mut Engine, job: Job) -> String {
    let Job {
        ids,
        question,
        max_tokens,
        params,
        tx,
    } = job;
    let mut out = vec![0i32; max_tokens.max(1) as usize];
    let mut sink = |t: i32| tx.send(Msg::Token(t)).is_err();
    match eng.generate(&ids, max_tokens, &params, &mut out, Some(&mut sink)) {
        Ok(_) => {
            let _ = tx.send(Msg::Done);
        }
        Err(e) => {
            let _ = tx.send(Msg::Err(e.msg));
        }
    }
    question
}

fn serve_pair(eng: &mut Engine, a: Job, b: Job) {
    let (ta, tb) = (a.tx.clone(), b.tx.clone());
    let pa = a.ids.clone();
    let pb = b.ids.clone();
    let (ma, mb) = (a.max_tokens.max(1), b.max_tokens.max(1));
    let mut oa = vec![0i32; ma as usize];
    let mut ob = vec![0i32; mb as usize];
    let mut ca = |t: i32| ta.send(Msg::Token(t)).is_err();
    let mut cb = |t: i32| tb.send(Msg::Token(t)).is_err();
    let rc = eng.generate_pair(
        &pa,
        &pb,
        ma,
        mb,
        &a.params,
        &b.params,
        &mut oa,
        &mut ob,
        Some(&mut ca),
        Some(&mut cb),
    );
    match rc {
        Ok(_) => {
            let _ = ta.send(Msg::Done);
            let _ = tb.send(Msg::Done);
        }
        Err(e) => {
            let _ = ta.send(Msg::Err(e.msg.clone()));
            let _ = tb.send(Msg::Err(e.msg));
        }
    }
}

fn scheduler(
    mut eng: Engine,
    lanes: i32,
    verbose: bool,
    rx: Receiver<SchedItem>,
    tok: Arc<Tokenizer>,
    lens_json: Arc<Mutex<String>>,
    trace_json: Arc<Mutex<String>>,
) {
    let trace_seq = Arc::new(AtomicU64::new(0));
    let active_q = Arc::new(Mutex::new(String::new()));
    {
        let tj_out = trace_json.clone();
        let t_tok = tok.clone();
        let t_seq = trace_seq.clone();
        let t_q = active_q.clone();
        eng.set_trace_sink(Some(Box::new(move |tr: &AttentionTrace| {
            let seq = t_seq.fetch_add(1, Ordering::SeqCst) + 1;
            let qhint = t_q.lock().map(|g| g.clone()).unwrap_or_default();
            let json = serialize_trace_json(seq, &qhint, tr, &t_tok);
            if let Ok(mut g) = tj_out.lock() {
                *g = json;
            }
        })));
    }

    let width = if lanes > 1 { 2 } else { 1 };
    let mut q: Vec<Job> = Vec::with_capacity(2);
    loop {
        let first = match rx.recv() {
            Ok(item) => item,
            Err(_) => break,
        };
        match first {
            SchedItem::Trace(tj) => {
                match eng.trace_prompt(&tj.ids) {
                    Ok(tr) => {
                        let seq = trace_seq.fetch_add(1, Ordering::SeqCst) + 1;
                        let json = serialize_trace_json(seq, &tj.question, tr, &tok);
                        if let Ok(mut g) = trace_json.lock() {
                            *g = json.clone();
                        }
                        if let Ok(mut g) = lens_json.lock() {
                            *g = eng.lens_snapshot_json();
                        }
                        let _ = tj.tx.send(Ok(json));
                    }
                    Err(e) => {
                        let _ = tj.tx.send(Err(e.msg));
                    }
                }
                continue;
            }
            SchedItem::Complete(j) => q.push(j),
        }
        let mut deferred_trace: Option<TraceJob> = None;
        if width > 1 && q.len() < 2 {
            let deadline = std::time::Instant::now() + std::time::Duration::from_millis(3);
            while q.len() < 2 && std::time::Instant::now() < deadline {
                match rx.try_recv() {
                    Ok(SchedItem::Complete(j)) => q.push(j),
                    Ok(SchedItem::Trace(tj)) => {
                        deferred_trace = Some(tj);
                        break;
                    }
                    Err(_) => std::thread::sleep(std::time::Duration::from_micros(200)),
                }
            }
        }
        if q.len() == 2 {
            let b = q.pop().unwrap();
            let a = q.pop().unwrap();
            if verbose {
                eprintln!("[nexus] batch: 2 lanes");
            }
            serve_pair(&mut eng, a, b);
            if let Ok(mut g) = lens_json.lock() {
                *g = eng.lens_snapshot_json();
            }
        } else if let Some(a) = q.pop() {
            if verbose {
                eprintln!("[nexus] batch: 1 lane");
            }
            if let Ok(mut g) = active_q.lock() {
                *g = a.question.clone();
            }
            let _ = serve_single(&mut eng, a);
            if let Ok(mut g) = lens_json.lock() {
                *g = eng.lens_snapshot_json();
            }
        }
        if let Some(tj) = deferred_trace {
            match eng.trace_prompt(&tj.ids) {
                Ok(tr) => {
                    let seq = trace_seq.fetch_add(1, Ordering::SeqCst) + 1;
                    let json = serialize_trace_json(seq, &tj.question, tr, &tok);
                    if let Ok(mut g) = trace_json.lock() {
                        *g = json.clone();
                    }
                    if let Ok(mut g) = lens_json.lock() {
                        *g = eng.lens_snapshot_json();
                    }
                    let _ = tj.tx.send(Ok(json));
                }
                Err(e) => {
                    let _ = tj.tx.send(Err(e.msg));
                }
            }
        }
    }
}

struct ServerState {
    jobs: Mutex<Sender<SchedItem>>,
    lens_json: Arc<Mutex<String>>,
    trace_json: Arc<Mutex<String>>,
    ctx: i32,
    kv_bytes: usize,
    lanes: i32,
    tok: Arc<Tokenizer>,
    model_name: String,
    verbose: bool,
    seq: AtomicU64,
}

fn now_secs() -> i64 {
    std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map(|d| d.as_secs() as i64)
        .unwrap_or(0)
}

fn send_response_extra(
    stream: &mut TcpStream,
    code: u16,
    reason: &str,
    ctype: &str,
    extra_headers: &str,
    body: &[u8],
) {
    let header = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, HEAD, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\n{}Connection: close\r\n\r\n",
        code,
        reason,
        ctype,
        body.len(),
        extra_headers
    );
    let _ = stream.write_all(header.as_bytes());
    if !body.is_empty() {
        let _ = stream.write_all(body);
    }
    let _ = stream.flush();
}

fn send_response(stream: &mut TcpStream, code: u16, reason: &str, ctype: &str, body: &[u8]) {
    send_response_extra(stream, code, reason, ctype, "", body);
}

fn send_head_response(
    stream: &mut TcpStream,
    code: u16,
    reason: &str,
    ctype: &str,
    extra_headers: &str,
    content_len: usize,
) {
    let header = format!(
        "HTTP/1.1 {} {}\r\nContent-Type: {}\r\nContent-Length: {}\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, HEAD, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\n{}Connection: close\r\n\r\n",
        code,
        reason,
        ctype,
        content_len,
        extra_headers
    );
    let _ = stream.write_all(header.as_bytes());
    let _ = stream.flush();
}

fn send_json_error(stream: &mut TcpStream, code: u16, reason: &str, msg: &str) {
    let esc = escape(msg.as_bytes());
    let body = format!(
        "{{\"error\":{{\"message\":\"{}\",\"type\":\"invalid_request_error\"}}}}",
        esc
    );
    send_response(stream, code, reason, "application/json", body.as_bytes());
}

fn find_subsequence(haystack: &[u8], needle: &[u8]) -> Option<usize> {
    if needle.is_empty() || haystack.len() < needle.len() {
        return None;
    }
    haystack.windows(needle.len()).position(|w| w == needle)
}

enum ReadRequest {
    Ok {
        buf: Vec<u8>,
        header_end: usize,
        content_len: usize,
    },
    EmptyEof,
    Invalid,
}

fn read_request(stream: &mut TcpStream) -> ReadRequest {
    let _ = stream.set_read_timeout(Some(Duration::from_secs(30)));
    let mut buf: Vec<u8> = Vec::with_capacity(65536);
    let mut tmp = [0u8; 65536];
    let mut header_end = 0usize;
    let mut content_len = 0usize;
    let mut have_header = false;
    loop {
        let r = match stream.read(&mut tmp) {
            Ok(n) => n,
            Err(_) => {
                let _ = stream.set_read_timeout(None);
                return if buf.is_empty() {
                    ReadRequest::EmptyEof
                } else {
                    ReadRequest::Invalid
                };
            }
        };
        if r == 0 {
            let _ = stream.set_read_timeout(None);
            return if buf.is_empty() {
                ReadRequest::EmptyEof
            } else {
                ReadRequest::Invalid
            };
        }
        buf.extend_from_slice(&tmp[..r]);
        if buf.len() > NEXUS_MAX_REQUEST {
            let _ = stream.set_read_timeout(None);
            return ReadRequest::Invalid;
        }
        if !have_header {
            if let Some(p) = find_subsequence(&buf, b"\r\n\r\n") {
                header_end = p + 4;
                have_header = true;
                let header = String::from_utf8_lossy(&buf[..header_end]).to_ascii_lowercase();
                for line in header.split("\r\n") {
                    if let Some(rest) = line.strip_prefix("content-length:") {
                        content_len = rest.trim().parse::<usize>().unwrap_or(0);
                    }
                }
                if content_len > NEXUS_MAX_REQUEST || header_end + content_len > NEXUS_MAX_REQUEST {
                    let _ = stream.set_read_timeout(None);
                    return ReadRequest::Invalid;
                }
            }
        }
        if have_header && buf.len() >= header_end + content_len {
            let _ = stream.set_read_timeout(None);
            return ReadRequest::Ok {
                buf,
                header_end,
                content_len,
            };
        }
    }
}

fn parse_request_line(buf: &[u8]) -> (String, String) {
    let end = buf
        .iter()
        .position(|&b| b == b'\r' || b == b'\n')
        .unwrap_or(buf.len());
    let line = String::from_utf8_lossy(&buf[..end]);
    let mut it = line.split_whitespace();
    let method = it.next().unwrap_or("").to_string();
    let raw_target = it.next().unwrap_or("");
    let path = raw_target.split('?').next().unwrap_or("").to_string();
    (method, path)
}

fn complete_utf8(s: &[u8]) -> usize {
    let len = s.len();
    let mut i = len;
    let mut back = 0usize;
    while i > 0 && back < 4 {
        let c = s[i - 1];
        if (c & 0xC0) == 0x80 {
            i -= 1;
            back += 1;
            continue;
        }
        if c < 0x80 {
            return len - back;
        }
        let need = if (c & 0xE0) == 0xC0 {
            2
        } else if (c & 0xF0) == 0xE0 {
            3
        } else if (c & 0xF8) == 0xF0 {
            4
        } else {
            return len - back;
        };
        if 1 + back < need {
            return len - back - 1;
        }
        return len;
    }
    len
}

fn build_chat_prompt(messages: &[JsonValue]) -> Option<String> {
    if messages.is_empty() {
        return None;
    }
    let mut b = String::new();
    let has_system = messages
        .iter()
        .any(|m| m.get_string("role", "") == "system");
    if !has_system {
        b.push_str("<|im_start|>system\n");
        b.push_str(NEXUS_VN_SYSTEM);
        b.push_str("<|im_end|>\n");
    }
    for msg in messages {
        let role = msg.get_string("role", "user");
        let content = match msg.get("content") {
            Some(JsonValue::String(s)) => s.clone(),
            Some(JsonValue::Array(parts)) => {
                let mut joined = String::new();
                for part in parts {
                    if part.get_string("type", "") == "text" {
                        if let Some(JsonValue::String(t)) = part.get("text") {
                            joined.push_str(t);
                        }
                    } else {
                        return None;
                    }
                }
                joined
            }
            _ => String::new(),
        };
        b.push_str("<|im_start|>");
        b.push_str(&role);
        b.push('\n');
        b.push_str(&content);
        b.push_str("<|im_end|>\n");
    }
    b.push_str("<|im_start|>assistant\n");
    Some(b)
}

fn tokenize_text(tok: &Tokenizer, text: &str) -> Vec<i32> {
    tok.encode(text.as_bytes(), true)
}

fn parse_params(root: &JsonValue) -> (SamplerParams, i32, Vec<String>, bool) {
    let mut sp = sampler_defaults();
    sp.temperature = root.get_number("temperature", 0.0) as f32;
    sp.top_p = root.get_number("top_p", 1.0) as f32;
    sp.min_p = root.get_number("min_p", 0.0) as f32;
    sp.top_k = root.get_int("top_k", 0);
    sp.repetition_penalty = root.get_number("repetition_penalty", 1.0) as f32;
    sp.seed = root.get_number("seed", 0.0).max(0.0) as u64;
    sp.min_tokens = root.get_int("min_tokens", 0);
    sp.eos_bias = root.get_number("eos_bias", 0.0) as f32;
    sp.newline_bias = root.get_number("newline_bias", 0.0) as f32;
    let mut max_tokens = root.get_int("max_tokens", crate::model::engine::NEXUS_MAX_CONTEXT);
    if max_tokens <= 0 {
        max_tokens = crate::model::engine::NEXUS_MAX_CONTEXT;
    }
    let mut stops: Vec<String> = Vec::new();
    match root.get("stop") {
        Some(JsonValue::String(s)) => {
            if !s.is_empty() {
                stops.push(s.clone());
            }
        }
        Some(JsonValue::Array(a)) => {
            for it in a {
                if let JsonValue::String(s) = it {
                    if !s.is_empty() && stops.len() < NEXUS_MAX_STOPS {
                        stops.push(s.clone());
                    }
                }
            }
        }
        _ => {}
    }
    let include_usage = root
        .get("stream_options")
        .map(|o| o.get_bool("include_usage", false))
        .unwrap_or(false);
    (sp, max_tokens, stops, include_usage)
}

fn safe_stream_end(full: &[u8], emitted: usize, max_stop_len: usize, stop_hit: bool) -> usize {
    if stop_hit {
        return full.len();
    }
    let hold = max_stop_len.saturating_sub(1);
    let mut safe = full.len().saturating_sub(hold);
    if safe <= emitted {
        return emitted;
    }
    if safe < full.len() {
        while safe > emitted && (full[safe] & 0xC0) == 0x80 {
            safe -= 1;
        }
        safe = emitted + complete_utf8(&full[emitted..safe]);
    }
    safe
}

fn peer_gone(stream: &mut TcpStream) -> bool {
    if stream.set_nonblocking(true).is_err() {
        return false;
    }
    let mut probe = [0u8; 1];
    let r = stream.peek(&mut probe);
    let _ = stream.set_nonblocking(false);
    match r {
        Ok(0) => true,
        Err(ref e) if e.kind() == std::io::ErrorKind::WouldBlock => false,
        Err(_) => true,
        Ok(_) => false,
    }
}

fn build_sse(
    model_name: &str,
    id: &str,
    created: i64,
    chat: bool,
    text: &[u8],
    finish_reason: Option<&str>,
    usage: Option<(usize, usize)>,
) -> String {
    let esc_model = escape(model_name.as_bytes());
    let esc = escape(text);
    let fr = match finish_reason {
        Some(r) => format!("\"{}\"", r),
        None => "null".to_string(),
    };
    let usage_json = match usage {
        Some((p, c)) => format!(
            ",\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}",
            p,
            c,
            p + c
        ),
        None => String::new(),
    };
    if chat {
        let delta = if finish_reason.is_some() && text.is_empty() {
            "{}".to_string()
        } else {
            format!("{{\"content\":\"{}\"}}", esc)
        };
        format!(
            "data: {{\"id\":\"{}\",\"object\":\"chat.completion.chunk\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"delta\":{},\"finish_reason\":{}}}]{}}}\n\n",
            id, created, esc_model, delta, fr, usage_json
        )
    } else {
        format!(
            "data: {{\"id\":\"{}\",\"object\":\"text_completion\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"text\":\"{}\",\"finish_reason\":{}}}]{}}}\n\n",
            id, created, esc_model, esc, fr, usage_json
        )
    }
}

struct GenState {
    ids: Vec<i32>,
    full: Vec<u8>,
    emitted: usize,
    decoded_valid: usize,
    stop_hit: bool,
    client_gone: bool,
}

fn handle_completion(
    state: &Arc<ServerState>,
    stream: &mut TcpStream,
    root: &JsonValue,
    chat: bool,
    stream_mode: bool,
) {
    let model = root.get_string("model", "");
    if crate::model::bans::is_banned_model_id(&model) {
        send_json_error(stream, 403, "Forbidden", "model is banned by policy");
        return;
    }
    let prompt: String = if chat {
        let messages = match root.get("messages").and_then(|m| m.as_array()) {
            Some(m) => m,
            None => {
                send_json_error(stream, 400, "Bad Request", "messages must be an array");
                return;
            }
        };
        match build_chat_prompt(messages) {
            Some(p) => p,
            None => {
                send_json_error(stream, 400, "Bad Request", "unsupported message content");
                return;
            }
        }
    } else {
        match root.get("prompt") {
            Some(JsonValue::String(s)) => s.clone(),
            _ => {
                send_json_error(stream, 400, "Bad Request", "prompt must be a string");
                return;
            }
        }
    };

    let mut last_user_question = String::new();
    if chat {
        if let Some(msgs) = root.get("messages").and_then(|m| m.as_array()) {
            for m in msgs.iter().rev() {
                if m.get_string("role", "") == "user" {
                    let txt = match m.get("content") {
                        Some(JsonValue::String(s)) => s.clone(),
                        Some(JsonValue::Array(parts)) => {
                            let mut joined = String::new();
                            for part in parts {
                                if part.get_string("type", "") == "text" {
                                    if let Some(JsonValue::String(t)) = part.get("text") {
                                        joined.push_str(t);
                                    }
                                }
                            }
                            joined
                        }
                        _ => String::new(),
                    };
                    if !txt.trim().is_empty() {
                        last_user_question = txt.trim().to_string();
                        break;
                    }
                }
            }
        }
    } else if let Some(JsonValue::String(s)) = root.get("prompt") {
        last_user_question = s.trim().to_string();
    }

    let prompt_ids = tokenize_text(&state.tok, &prompt);
    let n_ids = prompt_ids.len();
    if n_ids == 0 {
        send_json_error(stream, 400, "Bad Request", "failed to tokenize prompt");
        return;
    }
    let ctx = state.ctx;
    if n_ids as i32 >= ctx {
        send_json_error(
            stream,
            400,
            "Bad Request",
            "prompt exceeds the configured context window",
        );
        return;
    }
    let (mut sp, mut max_tokens, stops, include_usage) = parse_params(root);
    if sp.seed == 0 && sp.temperature > 0.0 {
        let nanos = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(1);
        let seq_mix = state.seq.load(Ordering::Relaxed).wrapping_mul(0x9E37_79B9_7F4A_7C15);
        sp.seed = (nanos ^ seq_mix) | 1;
    }
    if max_tokens > ctx - n_ids as i32 {
        max_tokens = ctx - n_ids as i32;
    }
    if max_tokens <= 0 {
        send_json_error(
            stream,
            400,
            "Bad Request",
            "no room for completion in context window",
        );
        return;
    }

    let max_stop_len = stops.iter().map(|s| s.len()).max().unwrap_or(0);
    let mut g = GenState {
        ids: Vec::with_capacity(max_tokens.min(4096) as usize),
        full: Vec::new(),
        emitted: 0,
        decoded_valid: 0,
        stop_hit: false,
        client_gone: false,
    };

    let id = {
        let n = state.seq.fetch_add(1, Ordering::Relaxed) + 1;
        format!("{}-{}", if chat { "chatcmpl" } else { "cmpl" }, n)
    };
    let created = now_secs();

    if stream_mode {
        let hdr = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream; charset=utf-8\r\nCache-Control: no-cache\r\nX-Accel-Buffering: no\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Methods: GET, POST, HEAD, OPTIONS\r\nAccess-Control-Allow-Headers: Content-Type, Authorization\r\nConnection: close\r\n\r\n";
        if stream.write_all(hdr.as_bytes()).is_err() {
            return;
        }
        let _ = stream.flush();
    }

    let gen_result = {
        let tok = &state.tok;
        let model_name = &state.model_name;
        let stop_list = &stops;
        let cb = |token: i32, g: &mut GenState, stream: &mut TcpStream| -> bool {
            if g.ids.len() >= max_tokens as usize {
                return true;
            }
            if !g.client_gone && peer_gone(stream) {
                g.client_gone = true;
            }
            if g.client_gone {
                return true;
            }
            if crate::model::tokenizer::is_special_id(token) {
                return token == NX_TOKEN_IM_END || token == NX_TOKEN_ENDOFTEXT;
            }
            g.ids.push(token);
            let dec = tok.decode_bytes(&g.ids);
            let upto = complete_utf8(&dec);
            if upto > g.decoded_valid {
                g.full.extend_from_slice(&dec[g.decoded_valid..upto]);
                g.decoded_valid = upto;
            }
            for s in stop_list {
                if let Some(sp) = find_subsequence(&g.full, s.as_bytes()) {
                    g.stop_hit = true;
                    g.full.truncate(sp);
                    break;
                }
            }
            if stream_mode {
                let safe = safe_stream_end(&g.full, g.emitted, max_stop_len, g.stop_hit);
                if safe > g.emitted {
                    let chunk = g.full[g.emitted..safe].to_vec();
                    let payload = build_sse(model_name, &id, created, chat, &chunk, None, None);
                    if stream.write_all(payload.as_bytes()).is_err() {
                        g.client_gone = true;
                    }
                    let _ = stream.flush();
                    g.emitted = safe;
                }
                if g.client_gone {
                    return true;
                }
            }
            g.stop_hit
        };
        let (tx, rx) = mpsc::channel::<Msg>();
        let job = Job {
            ids: prompt_ids,
            question: last_user_question,
            max_tokens,
            params: sp,
            tx,
        };
        if state
            .jobs
            .lock()
            .unwrap()
            .send(SchedItem::Complete(job))
            .is_err()
        {
            if stream_mode {
                let msg = "data: {\"error\":{\"message\":\"inference scheduler unavailable\",\"type\":\"server_error\"}}\n\n";
                let _ = stream.write_all(msg.as_bytes());
                let _ = stream.flush();
            } else {
                send_json_error(
                    stream,
                    503,
                    "Service Unavailable",
                    "inference scheduler unavailable",
                );
            }
            return;
        }
        let mut failure: Option<String> = None;
        for msg in rx.iter() {
            match msg {
                Msg::Token(t) => {
                    if cb(t, &mut g, stream) {
                        break;
                    }
                }
                Msg::Done => break,
                Msg::Err(e) => {
                    failure = Some(e);
                    break;
                }
            }
        }
        match failure {
            Some(e) => Err(NxError::new(-1, e)),
            None => Ok(g.ids.len()),
        }
    };

    let generated = match gen_result {
        Ok(n) => n,
        Err(e) => {
            if stream_mode {
                let esc_err = escape(e.msg.as_bytes());
                let msg = format!(
                    "data: {{\"error\":{{\"message\":\"{}\",\"type\":\"server_error\"}}}}\n\n",
                    esc_err
                );
                let _ = stream.write_all(msg.as_bytes());
                let _ = stream.flush();
            } else {
                send_json_error(stream, 500, "Internal Server Error", &e.msg);
            }
            return;
        }
    };

    let finish_reason = if g.stop_hit || generated < max_tokens as usize {
        "stop"
    } else {
        "length"
    };

    if stream_mode {
        if !g.client_gone && !g.stop_hit && g.full.len() > g.emitted {
            let chunk = g.full[g.emitted..].to_vec();
            let payload = build_sse(&state.model_name, &id, created, chat, &chunk, None, None);
            let _ = stream.write_all(payload.as_bytes());
            g.emitted = g.full.len();
        }
        if !g.client_gone {
            let usage = if include_usage {
                Some((n_ids, generated))
            } else {
                None
            };
            let payload = build_sse(
                &state.model_name,
                &id,
                created,
                chat,
                b"",
                Some(finish_reason),
                usage,
            );
            let _ = stream.write_all(payload.as_bytes());
            let _ = stream.write_all(b"data: [DONE]\n\n");
            let _ = stream.flush();
        }
    } else {
        let esc = escape(&g.full);
        let esc_model = escape(state.model_name.as_bytes());
        let body = if chat {
            format!(
                "{{\"id\":\"{}\",\"object\":\"chat.completion\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"message\":{{\"role\":\"assistant\",\"content\":\"{}\"}},\"finish_reason\":\"{}\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}",
                id, created, esc_model, esc, finish_reason, n_ids, generated, n_ids + generated
            )
        } else {
            format!(
                "{{\"id\":\"{}\",\"object\":\"text_completion\",\"created\":{},\"model\":\"{}\",\"choices\":[{{\"index\":0,\"text\":\"{}\",\"finish_reason\":\"{}\"}}],\"usage\":{{\"prompt_tokens\":{},\"completion_tokens\":{},\"total_tokens\":{}}}}}",
                id, created, esc_model, esc, finish_reason, n_ids, generated, n_ids + generated
            )
        };
        send_response(stream, 200, "OK", "application/json", body.as_bytes());
    }

    if state.verbose {
        eprintln!(
            "[nexus] {} prompt={} generated={}",
            if chat { "chat" } else { "completion" },
            n_ids,
            generated
        );
    }
}

fn handle_lens_trace(state: &Arc<ServerState>, stream: &mut TcpStream, root: &JsonValue) {
    let question = {
        let q = root.get_string("question", "");
        if !q.trim().is_empty() {
            q.trim().to_string()
        } else {
            root.get_string("prompt", "").trim().to_string()
        }
    };
    if question.is_empty() {
        send_json_error(
            stream,
            400,
            "Bad Request",
            "question must be a non-empty string",
        );
        return;
    }
    let system_prompt = match root.get("system") {
        Some(JsonValue::String(s)) => s.trim().to_string(),
        _ => NEXUS_VN_SYSTEM.to_string(),
    };
    let raw = root.get_bool("raw", false);
    let formatted = if raw {
        question.clone()
    } else if system_prompt.is_empty() {
        format!(
            "<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
            question
        )
    } else {
        format!(
            "<|im_start|>system\n{}<|im_end|>\n<|im_start|>user\n{}<|im_end|>\n<|im_start|>assistant\n",
            system_prompt, question
        )
    };
    let mut ids = tokenize_text(&state.tok, &formatted);
    if ids.is_empty() {
        send_json_error(stream, 400, "Bad Request", "failed to tokenize question");
        return;
    }
    if ids.len() > crate::model::engine::MAX_TRACE_TOKENS {
        ids.truncate(crate::model::engine::MAX_TRACE_TOKENS);
    }
    let (tx, rx) = mpsc::channel::<Result<String, String>>();
    let tj = TraceJob {
        ids,
        question,
        tx,
    };
    if state
        .jobs
        .lock()
        .unwrap()
        .send(SchedItem::Trace(tj))
        .is_err()
    {
        send_json_error(
            stream,
            503,
            "Service Unavailable",
            "inference scheduler unavailable",
        );
        return;
    }
    match rx.recv() {
        Ok(Ok(body)) => send_response_extra(
            stream,
            200,
            "OK",
            "application/json",
            "Cache-Control: no-store\r\n",
            body.as_bytes(),
        ),
        Ok(Err(e)) => send_json_error(stream, 500, "Internal Server Error", &e),
        Err(_) => send_json_error(
            stream,
            500,
            "Internal Server Error",
            "trace job canceled",
        ),
    }
}

fn handle_tokenize(state: &Arc<ServerState>, stream: &mut TcpStream, root: &JsonValue) {
    let text = match root.get("text") {
        Some(JsonValue::String(s)) => s.clone(),
        _ => {
            send_json_error(stream, 400, "Bad Request", "text is required");
            return;
        }
    };
    let ids = tokenize_text(&state.tok, &text);
    let mut body = String::from("{\"tokens\":[");
    for (i, id) in ids.iter().enumerate() {
        if i > 0 {
            body.push(',');
        }
        body.push_str(&id.to_string());
    }
    body.push_str(&format!("],\"count\":{}}}", ids.len()));
    send_response(stream, 200, "OK", "application/json", body.as_bytes());
}

fn handle_connection(state: Arc<ServerState>, mut stream: TcpStream) {
    let _ = stream.set_nodelay(true);
    let (buf, header_len, content_len) = match read_request(&mut stream) {
        ReadRequest::Ok {
            buf,
            header_end,
            content_len,
        } => (buf, header_end, content_len),
        ReadRequest::EmptyEof => return,
        ReadRequest::Invalid => {
            send_json_error(
                &mut stream,
                400,
                "Bad Request",
                "malformed or oversized HTTP request",
            );
            return;
        }
    };
    let body_slice = &buf[header_len..header_len + content_len];
    let (method, path) = parse_request_line(&buf);
    let esc_model = escape(state.model_name.as_bytes());

    if method == "GET" && (path == "/" || path == "/index.html" || path == "/chat") {
        send_response_extra(
            &mut stream,
            200,
            "OK",
            "text/html; charset=utf-8",
            "Cache-Control: no-cache\r\n",
            NEXUS_WEBUI.as_bytes(),
        );
    } else if method == "HEAD" && (path == "/" || path == "/index.html" || path == "/chat") {
        send_head_response(
            &mut stream,
            200,
            "OK",
            "text/html; charset=utf-8",
            "Cache-Control: no-cache\r\n",
            NEXUS_WEBUI.len(),
        );
    } else if method == "GET" && path == "/favicon.ico" {
        send_response(&mut stream, 204, "No Content", "text/plain", b"");
    } else if (method == "GET" || method == "HEAD") && (path == "/health" || path == "/v1/health") {
        let body = format!(
            "{{\"status\":\"ok\",\"model\":\"{}\",\"context\":{},\"kv_bytes\":{},\"lanes\":{}}}",
            esc_model, state.ctx, state.kv_bytes, state.lanes
        );
        if method == "HEAD" {
            send_head_response(&mut stream, 200, "OK", "application/json", "", body.len());
        } else {
            send_response(&mut stream, 200, "OK", "application/json", body.as_bytes());
        }
    } else if (method == "GET" || method == "HEAD") && (path == "/v1/lens" || path == "/lens") {
        let body = state
            .lens_json
            .lock()
            .map(|g| g.clone())
            .unwrap_or_else(|_| "{}".to_string());
        if method == "HEAD" {
            send_head_response(
                &mut stream,
                200,
                "OK",
                "application/json",
                "Cache-Control: no-store\r\n",
                body.len(),
            );
        } else {
            send_response_extra(
                &mut stream,
                200,
                "OK",
                "application/json",
                "Cache-Control: no-store\r\n",
                body.as_bytes(),
            );
        }
    } else if (method == "GET" || method == "HEAD")
        && (path == "/v1/lens/trace" || path == "/lens/trace")
    {
        let body = state
            .trace_json
            .lock()
            .map(|g| g.clone())
            .unwrap_or_else(|_| "{\"has_trace\":false}".to_string());
        if method == "HEAD" {
            send_head_response(
                &mut stream,
                200,
                "OK",
                "application/json",
                "Cache-Control: no-store\r\n",
                body.len(),
            );
        } else {
            send_response_extra(
                &mut stream,
                200,
                "OK",
                "application/json",
                "Cache-Control: no-store\r\n",
                body.as_bytes(),
            );
        }
    } else if method == "POST" && (path == "/v1/lens/trace" || path == "/lens/trace") {
        match parse(body_slice) {
            Ok(root) => handle_lens_trace(&state, &mut stream, &root),
            Err(e) => send_json_error(&mut stream, 400, "Bad Request", &e),
        }
    } else if method == "GET" && (path == "/v1/models" || path == "/models") {
        let body = format!(
            "{{\"object\":\"list\",\"data\":[{{\"id\":\"{}\",\"object\":\"model\",\"created\":{},\"owned_by\":\"nexus\"}}]}}",
            esc_model,
            now_secs()
        );
        send_response(&mut stream, 200, "OK", "application/json", body.as_bytes());
    } else if method == "GET" && path.starts_with("/v1/models/") {
        let body = format!(
            "{{\"id\":\"{}\",\"object\":\"model\",\"created\":{},\"owned_by\":\"nexus\"}}",
            esc_model,
            now_secs()
        );
        send_response(&mut stream, 200, "OK", "application/json", body.as_bytes());
    } else if method == "POST" && (path == "/v1/chat/completions" || path == "/chat/completions") {
        match parse(body_slice) {
            Ok(root) => {
                let streaming = root.get_bool("stream", false);
                handle_completion(&state, &mut stream, &root, true, streaming)
            }
            Err(e) => send_json_error(&mut stream, 400, "Bad Request", &e),
        }
    } else if method == "POST" && (path == "/v1/completions" || path == "/completions") {
        match parse(body_slice) {
            Ok(root) => {
                let streaming = root.get_bool("stream", false);
                handle_completion(&state, &mut stream, &root, false, streaming)
            }
            Err(e) => send_json_error(&mut stream, 400, "Bad Request", &e),
        }
    } else if method == "POST" && path == "/v1/tokenize" {
        match parse(body_slice) {
            Ok(root) => handle_tokenize(&state, &mut stream, &root),
            Err(e) => send_json_error(&mut stream, 400, "Bad Request", &e),
        }
    } else if method == "OPTIONS" {
        send_response(&mut stream, 204, "No Content", "text/plain", b"");
    } else {
        send_json_error(&mut stream, 404, "Not Found", "unknown route");
    }
}

pub fn run(model: Model, cfg: &ServerConfig) -> NxResult<()> {
    let model_name = if cfg.model_name.is_empty() {
        "nexus".to_string()
    } else {
        cfg.model_name.clone()
    };
    let tok = Arc::new(Tokenizer::from_gguf(&model.gguf)?);
    let lanes = if cfg.lanes > 1 { 2 } else { 1 };
    let ecfg = EngineConfig {
        context: cfg.context,
        threads: cfg.threads,
        max_batch: cfg.max_batch,
        lanes,
        thermal_mode: cfg.thermal_mode,
        max_temp_c: cfg.max_temp_c,
        ..Default::default()
    };
    let engine = Engine::create(model, &ecfg)?;
    let ctx = engine.context();
    let kv_bytes = engine.kv_bytes();
    let lens_json = Arc::new(Mutex::new(engine.lens_snapshot_json()));
    let trace_json = Arc::new(Mutex::new("{\"has_trace\":false}".to_string()));
    let lens_sched = lens_json.clone();
    let trace_sched = trace_json.clone();
    let tok_sched = tok.clone();
    let (tx, rx) = mpsc::channel::<SchedItem>();
    let verbose = cfg.verbose;
    std::thread::Builder::new()
        .name("nexus-sched".to_string())
        .spawn(move || {
            scheduler(
                engine,
                lanes,
                verbose,
                rx,
                tok_sched,
                lens_sched,
                trace_sched,
            )
        })
        .map_err(|e| NxError::io(format!("spawn scheduler: {}", e)))?;
    let state = Arc::new(ServerState {
        jobs: Mutex::new(tx),
        lens_json,
        trace_json,
        ctx,
        kv_bytes,
        lanes,
        tok,
        model_name: model_name.clone(),
        verbose: cfg.verbose,
        seq: AtomicU64::new(0),
    });

    let listener = TcpListener::bind((cfg.host.as_str(), cfg.port))
        .map_err(|e| NxError::io(format!("bind {}:{}: {}", cfg.host, cfg.port, e)))?;
    eprintln!(
        "[nexus] listening on http://{}:{} model={} ctx={} threads={} lanes={}",
        cfg.host,
        cfg.port,
        model_name,
        state.ctx,
        if cfg.threads > 0 { cfg.threads } else { 8 },
        state.lanes
    );
    for conn in listener.incoming() {
        match conn {
            Ok(stream) => {
                let st = state.clone();
                std::thread::spawn(move || handle_connection(st, stream));
            }
            Err(e) => {
                eprintln!("[nexus] accept: {}", e);
                break;
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn no_hidden_stop_or_penalties_by_default() {
        let omitted = parse(br#"{"messages":[]}"#).unwrap();
        let (sp, max_tok, stops_default, _) = parse_params(&omitted);
        assert!(stops_default.is_empty(), "no hidden default stop sequences");
        assert_eq!(sp.repetition_penalty, 1.0);
        assert_eq!(sp.top_p, 1.0);
        assert_eq!(sp.min_p, 0.0);
        assert_eq!(sp.top_k, 0);
        assert_eq!(max_tok, crate::model::engine::NEXUS_MAX_CONTEXT);

        let empty = parse(br#"{"messages":[],"stop":[]}"#).unwrap();
        let (_, _, stops_empty, _) = parse_params(&empty);
        assert!(stops_empty.is_empty());

        let custom = parse(br#"{"messages":[],"stop":["END",""]}"#).unwrap();
        let (_, _, stops_custom, _) = parse_params(&custom);
        assert_eq!(stops_custom, vec!["END".to_string()]);

        let with_usage = parse(br#"{"stream_options":{"include_usage":true}}"#).unwrap();
        let (_, _, _, inc_usage) = parse_params(&with_usage);
        assert!(inc_usage);
    }

    #[test]
    fn safe_stream_end_preserves_vietnamese_utf8() {
        let text = "Thủ đô của Việt Nam là Hà Nội — tiếng Việt ế ộ ử 🎉 xong!";
        let bytes = text.as_bytes();
        for max_stop_len in [0usize, 1, 2, 3, 5, 8] {
            let mut full: Vec<u8> = Vec::new();
            let mut emitted = 0usize;
            let mut rebuilt = String::new();
            for (idx, ch) in text.char_indices() {
                let end = idx + ch.len_utf8();
                full.extend_from_slice(&bytes[idx..end]);
                let safe = safe_stream_end(&full, emitted, max_stop_len, false);
                assert!(safe >= emitted && safe <= full.len());
                if safe > emitted {
                    let chunk = std::str::from_utf8(&full[emitted..safe])
                        .expect("streamed chunk must always be valid UTF-8");
                    rebuilt.push_str(chunk);
                    emitted = safe;
                }
            }
            if full.len() > emitted {
                let tail = std::str::from_utf8(&full[emitted..])
                    .expect("final tail must be valid UTF-8");
                rebuilt.push_str(tail);
            }
            assert_eq!(rebuilt, text, "mismatch for max_stop_len={}", max_stop_len);
        }
    }

    #[test]
    fn parse_request_line_strips_query_and_crlf() {
        assert_eq!(
            parse_request_line(b"GET /?v=123 HTTP/1.1\r\nHost: localhost\r\n\r\n"),
            ("GET".to_string(), "/".to_string())
        );
        assert_eq!(
            parse_request_line(b"GET /health?t=99 HTTP/1.1\r\n"),
            ("GET".to_string(), "/health".to_string())
        );
    }

    #[test]
    fn build_chat_prompt_has_no_hidden_system_prompt() {
        let root = parse(
            r#"{"messages":[{"role":"user","content":[{"type":"text","text":"Xin "},{"type":"text","text":"chào"}]}]}"#.as_bytes(),
        )
        .unwrap();
        let msgs = root.get("messages").unwrap().as_array().unwrap();
        let prompt = build_chat_prompt(msgs).expect("text parts should succeed");
        assert_eq!(
            prompt,
            format!(
                "<|im_start|>system\n{}<|im_end|>\n<|im_start|>user\nXin chào<|im_end|>\n<|im_start|>assistant\n",
                NEXUS_VN_SYSTEM
            )
        );
    }
}
