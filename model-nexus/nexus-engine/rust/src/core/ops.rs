use crate::core::dtype::DType;
use crate::core::kernels;
use crate::core::quant::{row_dot, row_dot_multi};
use crate::core::simd;
use crate::core::tensor::{tensor_row_size, Tensor};
use crate::error::nx_min;
use crate::platform::Pool;
use smallvec::SmallVec;

fn i16_gemv_enabled() -> bool {
    use std::sync::OnceLock;
    static OK: OnceLock<bool> = OnceLock::new();
    *OK.get_or_init(|| {
        !matches!(std::env::var("NEXUS_I16_GEMV"), Ok(v) if v == "0")
    })
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Q8Kind {
    Q8K,
    Q8_0,
}

fn q4_0_q8_enabled() -> bool {
    use std::sync::OnceLock;
    static OK: OnceLock<bool> = OnceLock::new();
    *OK.get_or_init(|| matches!(std::env::var("NEXUS_Q4_0_Q8"), Ok(v) if v == "1"))
}

#[inline]
fn q8_kind_for(t: DType, cols: usize) -> Option<Q8Kind> {
    if !i16_gemv_enabled() || !simd::has_q8_kernel(t) {
        return None;
    }
    match t {
        DType::Q4K | DType::Q5K if cols > 0 && cols % 256 == 0 => Some(Q8Kind::Q8K),
        DType::Q4_0 if q4_0_q8_enabled() && cols > 0 && cols % 32 == 0 => Some(Q8Kind::Q8_0),
        DType::Q8_0 if cols > 0 && cols % 32 == 0 => Some(Q8Kind::Q8_0),
        _ => None,
    }
}

#[inline]
pub fn can_quantize_padded(t: DType, padded_cols: usize) -> bool {
    if matches!(q8_kind_for(t, padded_cols), Some(Q8Kind::Q8_0)) {
        return true;
    }
    t == DType::Q4_0 && i16_gemv_enabled() && simd::avx2_ok() && padded_cols > 0 && padded_cols % 32 == 0
}

#[inline]
fn use_shared_i16_q4_0(t: DType, n_tokens: usize, cols: usize) -> bool {
    if t != DType::Q4_0 || !i16_gemv_enabled() || !simd::fast_ok() || cols == 0 || cols % 32 != 0 {
        return false;
    }
    n_tokens == 1 || use_pairs_tile(t, n_tokens)
}

struct GemmF32Config {
    enabled: bool,
    q4_0_min: usize,
    q4_k_min: usize,
}

fn gemm_f32_cfg() -> &'static GemmF32Config {
    use std::sync::OnceLock;
    static CFG: OnceLock<GemmF32Config> = OnceLock::new();
    CFG.get_or_init(|| {
        let enabled = !matches!(std::env::var("NEXUS_GEMM_F32"), Ok(v) if v.trim() == "0");
        let quant_default = if simd::avx2_ok() { 0 } else { 8 };
        let q4_0_min = std::env::var("NEXUS_GEMM_Q4_0_MIN")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(quant_default);
        let q4_k_min = std::env::var("NEXUS_GEMM_Q4_K_MIN")
            .ok()
            .and_then(|v| v.trim().parse::<usize>().ok())
            .unwrap_or(quant_default);
        GemmF32Config {
            enabled,
            q4_0_min,
            q4_k_min,
        }
    })
}

#[inline]
fn use_gemm_f32(t: DType, n_tokens: usize, cols: usize) -> bool {
    if cols == 0 || n_tokens < 4 {
        return false;
    }
    let cfg = gemm_f32_cfg();
    if !cfg.enabled {
        return false;
    }
    match t {
        DType::F32 => n_tokens >= 4,
        DType::F16 | DType::BF16 => n_tokens >= 8,
        DType::Q4_0 => cfg.q4_0_min > 0 && n_tokens >= cfg.q4_0_min && cols % 32 == 0,
        DType::Q4K | DType::Q5K => cfg.q4_k_min > 0 && n_tokens >= cfg.q4_k_min && cols % 256 == 0,
        DType::Q8_0 => cfg.q4_k_min > 0 && n_tokens >= cfg.q4_k_min && cols % 32 == 0,
        _ => false,
    }
}

#[inline]
pub unsafe fn sgemm_f32(
    m: usize,
    n: usize,
    k: usize,
    dst: *mut f32,
    dst_cs: isize,
    dst_rs: isize,
    accumulate: bool,
    lhs: *const f32,
    lhs_cs: isize,
    lhs_rs: isize,
    rhs: *const f32,
    rhs_cs: isize,
    rhs_rs: isize,
) {
    if m == 0 || n == 0 || k == 0 {
        return;
    }
    let gemm_fn = gemm_f32::gemm::f32::get_gemm_fn();
    gemm_fn(
        m,
        n,
        k,
        dst,
        dst_cs,
        dst_rs,
        accumulate,
        lhs,
        lhs_cs,
        lhs_rs,
        rhs,
        rhs_cs,
        rhs_rs,
        if accumulate { 1.0 } else { 0.0 },
        1.0,
        false,
        false,
        false,
        gemm_common::Parallelism::None,
    );
}

#[inline]
fn q8_row_stride_bytes(kind: Q8Kind, cols: usize) -> usize {
    let raw = match kind {
        Q8Kind::Q8K => (cols / 256) * std::mem::size_of::<simd::BlockQ8KAct>(),
        Q8Kind::Q8_0 => (cols / 32) * std::mem::size_of::<simd::BlockQ8_0Act>(),
    };
    (raw + 63) & !63
}

#[repr(C, align(64))]
#[derive(Clone, Copy)]
struct Aligned64([u8; 64]);

const Q8_QUANT_SPLIT_MIN_FLOATS: usize = 65_536;

#[derive(Clone, Copy)]
struct Q8QuantTask {
    x: *const f32,
    n_tokens: usize,
    native_cols: usize,
    cols: usize,
    kind: Q8Kind,
    x_stride_bytes: usize,
    dst_offset: usize,
}

struct Q8QuantBatchArgs {
    tasks: *const Q8QuantTask,
    n_tasks: usize,
    total_tokens: usize,
    arena_base: *mut u8,
}

#[inline]
unsafe fn quantize_one_token_q8(task: &Q8QuantTask, t: usize, dst: *mut u8) {
    let src = task.x.add(t * task.native_cols);
    match task.kind {
        Q8Kind::Q8K => {
            simd::quantize_q8_k(src, dst as *mut simd::BlockQ8KAct, task.cols);
        }
        Q8Kind::Q8_0 => {
            simd::quantize_q8_0_padded(
                src,
                task.native_cols,
                task.cols,
                dst as *mut simd::BlockQ8_0Act,
            );
        }
    }
}

unsafe fn quantize_q8_batch_worker(ptr: *const u8, tid: usize, nthreads: usize) {
    let a = &*(ptr as *const Q8QuantBatchArgs);
    let per = (a.total_tokens + nthreads - 1) / nthreads;
    let start = tid * per;
    let end = nx_min(a.total_tokens, start + per);
    if start >= end {
        return;
    }
    let mut g = 0usize;
    for i in 0..a.n_tasks {
        if g >= end {
            break;
        }
        let task = &*a.tasks.add(i);
        let nt = task.n_tokens;
        let lo = start.saturating_sub(g).min(nt);
        let hi = end.saturating_sub(g).min(nt);
        if lo < hi {
            let task_dst = a.arena_base.add(task.dst_offset);
            for t in lo..hi {
                quantize_one_token_q8(task, t, task_dst.add(t * task.x_stride_bytes));
            }
        }
        g += nt;
    }
}

unsafe fn run_q8_quant_tasks(tasks: &[Q8QuantTask], arena_base: *mut u8, pool: &Option<Pool>) {
    let mut total_tokens = 0usize;
    let mut total_floats = 0usize;
    for t in tasks {
        total_tokens += t.n_tokens;
        total_floats += t.n_tokens * t.native_cols;
    }
    if total_tokens == 0 {
        return;
    }
    if let Some(p) = pool {
        if p.threads() > 1 && total_tokens >= 8 && total_floats >= Q8_QUANT_SPLIT_MIN_FLOATS {
            let args = Q8QuantBatchArgs {
                tasks: tasks.as_ptr(),
                n_tasks: tasks.len(),
                total_tokens,
                arena_base,
            };
            p.parallel(
                quantize_q8_batch_worker,
                &args as *const Q8QuantBatchArgs as *const u8,
            );
            return;
        }
    }
    for task in tasks {
        let task_dst = arena_base.add(task.dst_offset);
        for t in 0..task.n_tokens {
            quantize_one_token_q8(task, t, task_dst.add(t * task.x_stride_bytes));
        }
    }
}

#[inline]
fn ensure_arena_bytes(buf: &mut Vec<Aligned64>, bytes: usize) -> *mut u8 {
    let n_chunks = (bytes + 63) / 64;
    if buf.len() < n_chunks {
        buf.resize(n_chunks, Aligned64([0u8; 64]));
    }
    buf.as_mut_ptr() as *mut u8
}

#[inline]
fn row_slice_aligned(total_rows: usize, tid: usize, nthreads: usize) -> (usize, usize) {
    let raw = (total_rows + nthreads - 1) / nthreads;
    let chunk = if total_rows >= nthreads * 8 {
        (raw + 7) & !7
    } else {
        raw
    };
    let start = (tid * chunk).min(total_rows);
    let end = (start + chunk).min(total_rows);
    (start, end)
}

#[inline]
fn use_i16_gemv(t: DType) -> bool {
    i16_gemv_enabled()
        && matches!(t, DType::Q4_0 | DType::Q8_0 | DType::Q4K | DType::Q5K)
        && simd::fast_ok()
}

thread_local! {
    static I16_XQ: std::cell::RefCell<Vec<i16>> = std::cell::RefCell::new(Vec::new());
    static I16_SX: std::cell::RefCell<Vec<f32>> = std::cell::RefCell::new(Vec::new());
    static I16_XP: std::cell::RefCell<Vec<i16>> = std::cell::RefCell::new(Vec::new());
    static Q8_ARENA: std::cell::RefCell<Vec<Aligned64>> = std::cell::RefCell::new(Vec::new());
    static GEMM_PANEL: std::cell::RefCell<Vec<Aligned64>> = std::cell::RefCell::new(Vec::new());
    static SHARED_I16_XQ: std::cell::RefCell<Vec<i16>> = std::cell::RefCell::new(Vec::new());
    static SHARED_I16_SX: std::cell::RefCell<Vec<f32>> = std::cell::RefCell::new(Vec::new());
    static SHARED_I16_XP: std::cell::RefCell<Vec<i16>> = std::cell::RefCell::new(Vec::new());
}

#[derive(Clone, Copy)]
struct I16QuantTask {
    x: *const f32,
    n_tokens: usize,
    native_cols: usize,
    cols: usize,
    xq_off: usize,
    sx_off: usize,
    xp_off: usize,
    pack_pairs: bool,
}

struct I16QuantBatchArgs {
    tasks: *const I16QuantTask,
    n_tasks: usize,
    total_units: usize,
    xq_base: *mut i16,
    sx_base: *mut f32,
    xp_base: *mut i16,
}

#[inline]
unsafe fn quantize_one_token_i16_padded(
    src: *const f32,
    native_cols: usize,
    cols: usize,
    dst: *mut i16,
) -> f32 {
    let sc = kernels::quantize_i16(src, dst, native_cols);
    if native_cols < cols {
        std::ptr::write_bytes(dst.add(native_cols), 0, cols - native_cols);
    }
    sc
}

#[inline]
unsafe fn run_one_i16_unit(task: &I16QuantTask, u: usize, xq_base: *mut i16, sx_base: *mut f32, xp_base: *mut i16) {
    if task.pack_pairs {
        let t0 = 2 * u;
        let t1 = t0 + 1;
        let xq0 = xq_base.add(task.xq_off + t0 * task.cols);
        *sx_base.add(task.sx_off + t0) = quantize_one_token_i16_padded(
            task.x.add(t0 * task.native_cols),
            task.native_cols,
            task.cols,
            xq0,
        );
        if t1 < task.n_tokens {
            let xq1 = xq_base.add(task.xq_off + t1 * task.cols);
            *sx_base.add(task.sx_off + t1) = quantize_one_token_i16_padded(
                task.x.add(t1 * task.native_cols),
                task.native_cols,
                task.cols,
                xq1,
            );
            kernels::pack_pairs_i16(xq0, 2, task.cols, xp_base.add(task.xp_off + u * task.cols * 2));
        }
    } else {
        let t = u;
        let xq = xq_base.add(task.xq_off + t * task.cols);
        *sx_base.add(task.sx_off + t) = quantize_one_token_i16_padded(
            task.x.add(t * task.native_cols),
            task.native_cols,
            task.cols,
            xq,
        );
    }
}

unsafe fn quantize_i16_batch_worker(ptr: *const u8, tid: usize, nthreads: usize) {
    let a = &*(ptr as *const I16QuantBatchArgs);
    let per = (a.total_units + nthreads - 1) / nthreads;
    let start = tid * per;
    let end = nx_min(a.total_units, start + per);
    if start >= end {
        return;
    }
    let mut g = 0usize;
    for i in 0..a.n_tasks {
        if g >= end {
            break;
        }
        let task = &*a.tasks.add(i);
        let units = if task.pack_pairs {
            (task.n_tokens + 1) / 2
        } else {
            task.n_tokens
        };
        let lo = start.saturating_sub(g).min(units);
        let hi = end.saturating_sub(g).min(units);
        for u in lo..hi {
            run_one_i16_unit(task, u, a.xq_base, a.sx_base, a.xp_base);
        }
        g += units;
    }
}

unsafe fn run_i16_quant_tasks(
    tasks: &[I16QuantTask],
    xq_base: *mut i16,
    sx_base: *mut f32,
    xp_base: *mut i16,
    pool: &Option<Pool>,
) {
    let mut total_units = 0usize;
    let mut total_floats = 0usize;
    for t in tasks {
        total_units += if t.pack_pairs {
            (t.n_tokens + 1) / 2
        } else {
            t.n_tokens
        };
        total_floats += t.n_tokens * t.native_cols;
    }
    if total_units == 0 {
        return;
    }
    if let Some(p) = pool {
        if p.threads() > 1 && total_units >= 8 && total_floats >= Q8_QUANT_SPLIT_MIN_FLOATS {
            let args = I16QuantBatchArgs {
                tasks: tasks.as_ptr(),
                n_tasks: tasks.len(),
                total_units,
                xq_base,
                sx_base,
                xp_base,
            };
            p.parallel(
                quantize_i16_batch_worker,
                &args as *const I16QuantBatchArgs as *const u8,
            );
            return;
        }
    }
    for task in tasks {
        let units = if task.pack_pairs {
            (task.n_tokens + 1) / 2
        } else {
            task.n_tokens
        };
        for u in 0..units {
            run_one_i16_unit(task, u, xq_base, sx_base, xp_base);
        }
    }
}

unsafe fn quantize_x_i16(x: *const f32, n_tokens: usize, cols: usize) -> (*const i16, *const f32) {
    let total = n_tokens * cols;
    I16_XQ.with(|c| {
        let mut b = c.borrow_mut();
        if b.len() < total {
            b.resize(total, 0);
        }
        let xq = b.as_mut_ptr();
        I16_SX.with(|c2| {
            let mut s = c2.borrow_mut();
            if s.len() < n_tokens {
                s.resize(n_tokens, 0.0);
            }
            let sx = s.as_mut_ptr();
            for t in 0..n_tokens {
                *sx.add(t) = kernels::quantize_i16(x.add(t * cols), xq.add(t * cols), cols);
            }
            (xq as *const i16, sx as *const f32)
        })
    })
}

unsafe fn quantize_x_pairs(
    x: *const f32,
    n_tokens: usize,
    cols: usize,
) -> (*const i16, *const f32, *const i16) {
    let (xq, sx) = quantize_x_i16(x, n_tokens, cols);
    let total = (n_tokens / 2) * cols * 2;
    I16_XP.with(|c| {
        let mut b = c.borrow_mut();
        if b.len() < total {
            b.resize(total, 0);
        }
        let xp = b.as_mut_ptr();
        kernels::pack_pairs_i16(xq, n_tokens, cols, xp);
        (xq, sx, xp as *const i16)
    })
}

fn pairs_tile_tokens() -> usize {
    use std::sync::OnceLock;
    static TILE: OnceLock<usize> = OnceLock::new();
    *TILE.get_or_init(|| match std::env::var("NEXUS_PAIRS_TILE_TOKENS") {
        Ok(v) => match v.parse::<usize>() {
            Ok(n) if n >= 2 && n <= 32 && n % 2 == 0 => n,
            _ => 16,
        },
        Err(_) => 16,
    })
}

#[inline]
fn pairs_tile_tokens_flat() -> usize {
    pairs_tile_tokens()
}

fn pairs_tile_blocks_per_chunk() -> usize {
    use std::sync::OnceLock;
    static BLOCKS: OnceLock<usize> = OnceLock::new();
    *BLOCKS.get_or_init(|| match std::env::var("NEXUS_PAIRS_COL_CHUNK") {
        Ok(v) => match v.parse::<usize>() {
            Ok(b) if b >= 8 => b,
            _ => usize::MAX,
        },
        Err(_) => usize::MAX,
    })
}

#[inline]
fn use_pairs_tile(t: DType, n_tokens: usize) -> bool {
    n_tokens >= 2 && simd::pairs_kernel_ok(t)
}

unsafe fn rows_pairs_i16(
    w: &Tensor,
    xq: *const i16,
    sx: *const f32,
    xp: *const i16,
    n_tokens: usize,
    lo: usize,
    hi: usize,
    cols: usize,
    row_bytes: usize,
    y: *mut f32,
    y_stride: usize,
    accumulate: bool,
) -> bool {
    if hi <= lo || !use_pairs_tile(w.type_, n_tokens) {
        return false;
    }
    let nblocks = cols / 32;
    let max_blocks = pairs_tile_blocks_per_chunk();
    let mut b0 = 0usize;
    while b0 < nblocks {
        let nb = nx_min(max_blocks, nblocks - b0);
        let off = b0 * 32;
        let ncols = nb * 32;
        let mut t = 0usize;
        while t < n_tokens {
            let nt = nx_min(pairs_tile_tokens_flat(), n_tokens - t);
            let np = nt / 2;
            let last = t + 2 * np;
            let odd = (nt & 1) == 1;
            let xp_tile = xp.add((t / 2) * cols * 2 + off * 2);
            let acc = accumulate || b0 > 0;
            if np == 1 && !odd {
                let blk = w
                    .data
                    .add(lo * row_bytes + (off / 32) * w.type_.type_size() as usize);
                if simd::quant_pairs_rows_i16(
                    w.type_,
                    blk,
                    row_bytes,
                    xp_tile,
                    cols * 2,
                    sx.add(t),
                    hi - lo,
                    ncols,
                    y.add(t * y_stride + lo),
                    y_stride,
                    acc,
                ) {
                    t += nt;
                    continue;
                }
            }
            let mut r = lo;
            while r < hi {
                let row = w.data.add(r * row_bytes + (off / 32) * w.type_.type_size() as usize);
                if np > 0 {
                    simd::quant_pairs_i16(
                        w.type_,
                        row,
                        xp_tile,
                        cols * 2,
                        xq.add(t * cols + off),
                        sx.add(t),
                        np,
                        ncols,
                        y.add(t * y_stride + r),
                        y_stride,
                        acc,
                    );
                }
                if odd {
                    simd::quant_rows_i16(
                        w.type_,
                        row,
                        xq.add(last * cols + off),
                        *sx.add(last),
                        1,
                        ncols,
                        y.add(last * y_stride + r),
                        acc,
                    );
                }
                r += 1;
            }
            t += nt;
        }
        b0 += nb;
    }
    true
}

unsafe fn rows_pairs_i16_fresh(
    w: &Tensor,
    x: *const f32,
    n_tokens: usize,
    lo: usize,
    hi: usize,
    cols: usize,
    row_bytes: usize,
    y: *mut f32,
    y_stride: usize,
) -> bool {
    if hi <= lo || !use_pairs_tile(w.type_, n_tokens) {
        return false;
    }
    let (xq, sx, xp) = quantize_x_pairs(x, n_tokens, cols);
    rows_pairs_i16(
        w,
        xq,
        sx,
        xp,
        n_tokens,
        lo,
        hi,
        cols,
        row_bytes,
        y,
        y_stride,
        false,
    )
}
#[inline]
pub unsafe fn vec_dot(a: *const f32, b: *const f32, n: usize) -> f32 {
    kernels::dot_f32(a, b, n)
}
#[inline]
pub unsafe fn vec_add(dst: *mut f32, src: *const f32, n: usize) {
    kernels::vec_add(dst, src, n);
}
#[inline]
pub unsafe fn vec_scale(dst: *mut f32, scale: f32, n: usize) {
    kernels::vec_scale(dst, scale, n);
}
#[inline]
pub unsafe fn vec_copy(dst: *mut f32, src: *const f32, n: usize) {
    std::ptr::copy_nonoverlapping(src, dst, n);
}

pub unsafe fn rmsnorm(out: *mut f32, x: *const f32, weight: *const f32, n: usize, eps: f32) {
    let sum = kernels::dot_f32(x, x, n);
    let scale = 1.0f32 / (sum / n as f32 + eps).sqrt();
    kernels::rmsnorm_apply(out, x, weight, scale, n);
}

pub unsafe fn rmsnorm_add(
    out: *mut f32,
    x: *mut f32,
    residual: *const f32,
    weight: *const f32,
    n: usize,
    eps: f32,
) {
    let mut sum = 0.0f32;
    for i in 0..n {
        let v = *x.add(i) + *residual.add(i);
        *x.add(i) = v;
        sum += v * v;
    }
    let scale = 1.0f32 / (sum / n as f32 + eps).sqrt();
    kernels::rmsnorm_apply(out, x, weight, scale, n);
}

pub unsafe fn silu_inplace(x: *mut f32, n: usize) {
    kernels::silu(x, n);
}

#[inline]
pub unsafe fn softmax_inplace(x: *mut f32, n: usize) {
    kernels::softmax(x, n);
}

#[inline]
pub unsafe fn rope_precompute(
    cos_out: *mut f32,
    sin_out: *mut f32,
    head_dim: usize,
    position: usize,
    theta: f32,
) {
    simd::rope_precompute(cos_out, sin_out, head_dim, position, theta);
}

pub fn rope_inv_freq(head_dim: usize, theta: f32) -> Vec<f32> {
    let half = head_dim / 2;
    let mut inv = vec![0.0f32; half];
    unsafe { simd::rope_inv_freq(inv.as_mut_ptr(), head_dim, theta) };
    inv
}

#[inline]
pub unsafe fn rope_precompute_cached(
    cos_out: *mut f32,
    sin_out: *mut f32,
    inv_freq: &[f32],
    position: usize,
) {
    simd::rope_precompute_cached(cos_out, sin_out, inv_freq.as_ptr(), inv_freq.len(), position);
}

#[inline]
pub unsafe fn rope_apply(vec: *mut f32, head_dim: usize, cos_tab: *const f32, sin_tab: *const f32) {
    kernels::rope_apply(vec, head_dim, cos_tab, sin_tab);
}

pub unsafe fn rope(vec: *mut f32, head_dim: usize, position: usize, theta: f32) {
    let half = head_dim / 2;
    let mut cos_tab = [0.0f32; 256];
    let mut sin_tab = [0.0f32; 256];
    if half > cos_tab.len() {
        return;
    }
    rope_precompute(
        cos_tab.as_mut_ptr(),
        sin_tab.as_mut_ptr(),
        head_dim,
        position,
        theta,
    );
    rope_apply(vec, head_dim, cos_tab.as_ptr(), sin_tab.as_ptr());
}

#[derive(Clone, Copy)]
pub struct MatmulJob {
    pub w: Tensor,
    pub x: *const f32,
    pub n_tokens: usize,
    pub y: *mut f32,
    pub bias: *const f32,
}

struct MatmulArgs {
    w: Tensor,
    x: *const f32,
    n_tokens: usize,
    y: *mut f32,
    rows: usize,
    cols: usize,
}

unsafe fn matmul_worker(ptr: *const u8, tid: usize, nthreads: usize) {
    let a = &*(ptr as *const MatmulArgs);
    let chunk = (a.rows + nthreads - 1) / nthreads;
    let start = tid * chunk;
    let end = nx_min(a.rows, start + chunk);
    let row_bytes = tensor_row_size(&a.w);
    if start < end && a.n_tokens == 1 && use_i16_gemv(a.w.type_) {
        let (xq, sx) = quantize_x_i16(a.x, 1, a.cols);
        simd::quant_rows_i16(
            a.w.type_,
            a.w.data.add(start * row_bytes),
            xq,
            *sx,
            end - start,
            a.cols,
            a.y.add(start),
            false,
        );
        return;
    }
    if rows_pairs_i16_fresh(
        &a.w,
        a.x,
        a.n_tokens,
        start,
        end,
        a.cols,
        row_bytes,
        a.y,
        a.rows,
    ) {
        return;
    }
    for r in start..end {
        let row = a.w.data.add(r * row_bytes);
        #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
        {
            let ahead_r = r + 3;
            if ahead_r < a.rows {
                let ahead = a.w.data.add(ahead_r * row_bytes) as *const i8;
                std::arch::x86_64::_mm_prefetch(ahead, std::arch::x86_64::_MM_HINT_T0);
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            let ahead_r = r + 3;
            if ahead_r < a.rows {
                let ahead = a.w.data.add(ahead_r * row_bytes);
                simd::prefetch(ahead);
            }
        }
        row_dot_multi(a.w.type_, row, a.x, a.n_tokens, a.cols, a.y.add(r), a.rows);
    }
}

const PAR_TMP_TOKENS: usize = 64;

const MATMUL_SPLIT_MIN_MACS: u64 = 500_000;

struct MatmulQ8Args {
    w: Tensor,
    xq: *const u8,
    x_stride_bytes: usize,
    n_tokens: usize,
    y: *mut f32,
    bias: *const f32,
    rows: usize,
    cols: usize,
    accumulate: bool,
}

unsafe fn matmul_q8_worker(ptr: *const u8, tid: usize, nthreads: usize) {
    let a = &*(ptr as *const MatmulQ8Args);
    let (start, end) = row_slice_aligned(a.rows, tid, nthreads);
    if start >= end {
        return;
    }
    let row_bytes = tensor_row_size(&a.w);
    let src = a.w.data.add(start * row_bytes);
    let bias = if a.bias.is_null() {
        std::ptr::null()
    } else {
        a.bias.add(start)
    };
    if a.n_tokens == 1 {
        simd::quant_rows_q8(
            a.w.type_,
            src,
            row_bytes,
            a.xq,
            end - start,
            a.cols,
            a.y.add(start),
            bias,
            a.accumulate,
        );
    } else {
        simd::quant_gemm_q8(
            a.w.type_,
            src,
            row_bytes,
            a.xq,
            a.x_stride_bytes,
            a.n_tokens,
            end - start,
            a.cols,
            a.y.add(start),
            a.rows,
            bias,
            a.accumulate,
        );
    }
}

unsafe fn run_matmul_q8(
    w: &Tensor,
    x: *const f32,
    native_cols: usize,
    bias: *const f32,
    n_tokens: usize,
    y: *mut f32,
    accumulate: bool,
    kind: Q8Kind,
    pool: &Option<Pool>,
) {
    let rows = w.dims[1] as usize;
    let cols = w.dims[0] as usize;
    if rows == 0 || n_tokens == 0 {
        return;
    }
    let x_stride_bytes = q8_row_stride_bytes(kind, cols);
    let total_bytes = n_tokens * x_stride_bytes;
    let macs = rows as u64 * cols as u64 * n_tokens as u64;
    Q8_ARENA.with(|cell| {
        let mut buf = cell.borrow_mut();
        let arena_base = ensure_arena_bytes(&mut buf, total_bytes);
        let task = [Q8QuantTask {
            x,
            n_tokens,
            native_cols,
            cols,
            kind,
            x_stride_bytes,
            dst_offset: 0,
        }];
        run_q8_quant_tasks(&task, arena_base, pool);
        let args = MatmulQ8Args {
            w: *w,
            xq: arena_base as *const u8,
            x_stride_bytes,
            n_tokens,
            y,
            bias,
            rows,
            cols,
            accumulate,
        };
        let ptr = &args as *const MatmulQ8Args as *const u8;
        match pool {
            Some(p) if p.threads() > 1 && macs >= MATMUL_SPLIT_MIN_MACS => {
                p.parallel(matmul_q8_worker, ptr)
            }
            _ => matmul_q8_worker(ptr, 0, 1),
        }
    });
}

struct MatmulI16SharedArgs {
    w: Tensor,
    xq: *const i16,
    sx: *const f32,
    xp: *const i16,
    n_tokens: usize,
    y: *mut f32,
    bias: *const f32,
    rows: usize,
    cols: usize,
    accumulate: bool,
}

unsafe fn matmul_i16_shared_worker(ptr: *const u8, tid: usize, nthreads: usize) {
    let a = &*(ptr as *const MatmulI16SharedArgs);
    let (start, end) = row_slice_aligned(a.rows, tid, nthreads);
    if start >= end {
        return;
    }
    let row_bytes = tensor_row_size(&a.w);
    if a.n_tokens == 1 {
        simd::quant_rows_i16(
            a.w.type_,
            a.w.data.add(start * row_bytes),
            a.xq,
            *a.sx,
            end - start,
            a.cols,
            a.y.add(start),
            a.accumulate,
        );
    } else {
        let ok = rows_pairs_i16(
            &a.w,
            a.xq,
            a.sx,
            a.xp,
            a.n_tokens,
            start,
            end,
            a.cols,
            row_bytes,
            a.y,
            a.rows,
            a.accumulate,
        );
        debug_assert!(ok);
    }
    if !a.bias.is_null() {
        for t in 0..a.n_tokens {
            kernels::vec_add(a.y.add(t * a.rows + start), a.bias.add(start), end - start);
        }
    }
}

unsafe fn run_matmul_i16_shared(
    w: &Tensor,
    x: *const f32,
    native_cols: usize,
    bias: *const f32,
    n_tokens: usize,
    y: *mut f32,
    accumulate: bool,
    pool: &Option<Pool>,
) {
    let rows = w.dims[1] as usize;
    let cols = w.dims[0] as usize;
    if rows == 0 || n_tokens == 0 {
        return;
    }
    let pack_pairs = n_tokens >= 2;
    let xq_len = n_tokens * cols;
    let xp_len = if pack_pairs { (n_tokens / 2) * cols * 2 } else { 0 };
    let macs = rows as u64 * cols as u64 * n_tokens as u64;
    SHARED_I16_XQ.with(|cxq| {
        let mut bxq = cxq.borrow_mut();
        if bxq.len() < xq_len {
            bxq.resize(xq_len, 0);
        }
        SHARED_I16_SX.with(|csx| {
            let mut bsx = csx.borrow_mut();
            if bsx.len() < n_tokens {
                bsx.resize(n_tokens, 0.0);
            }
            SHARED_I16_XP.with(|cxp| {
                let mut bxp = cxp.borrow_mut();
                if bxp.len() < xp_len {
                    bxp.resize(xp_len, 0);
                }
                let task = [I16QuantTask {
                    x,
                    n_tokens,
                    native_cols,
                    cols,
                    xq_off: 0,
                    sx_off: 0,
                    xp_off: 0,
                    pack_pairs,
                }];
                run_i16_quant_tasks(
                    &task,
                    bxq.as_mut_ptr(),
                    bsx.as_mut_ptr(),
                    bxp.as_mut_ptr(),
                    pool,
                );
                let args = MatmulI16SharedArgs {
                    w: *w,
                    xq: bxq.as_ptr(),
                    sx: bsx.as_ptr(),
                    xp: bxp.as_ptr(),
                    n_tokens,
                    y,
                    bias,
                    rows,
                    cols,
                    accumulate,
                };
                let ptr = &args as *const MatmulI16SharedArgs as *const u8;
                match pool {
                    Some(p) if p.threads() > 1 && macs >= MATMUL_SPLIT_MIN_MACS => {
                        p.parallel(matmul_i16_shared_worker, ptr)
                    }
                    _ => matmul_i16_shared_worker(ptr, 0, 1),
                }
            });
        });
    });
}

struct MatmulGemmF32Args {
    w: Tensor,
    x: *const f32,
    native_cols: usize,
    n_tokens: usize,
    y: *mut f32,
    bias: *const f32,
    rows: usize,
    cols: usize,
    accumulate: bool,
}

unsafe fn run_gemm_f32_rows(
    w: &Tensor,
    x: *const f32,
    native_cols: usize,
    n_tokens: usize,
    lo: usize,
    hi: usize,
    cols: usize,
    row_bytes: usize,
    y: *mut f32,
    y_stride: usize,
    bias: *const f32,
    accumulate: bool,
) {
    let n_rows = hi - lo;
    if n_rows == 0 || n_tokens == 0 {
        return;
    }
    if w.type_ == DType::F32 {
        let w_ptr = w.data.add(lo * row_bytes) as *const f32;
        sgemm_f32(
            n_rows,
            n_tokens,
            native_cols,
            y.add(lo),
            y_stride as isize,
            1,
            accumulate,
            w_ptr,
            1,
            cols as isize,
            x,
            native_cols as isize,
            1,
        );
    } else {
        let panel_rows = if cols > 4096 { 16 } else { 48 };
        let need_bytes = panel_rows.min(n_rows) * cols * std::mem::size_of::<f32>();
        GEMM_PANEL.with(|cell| {
            let mut buf = cell.borrow_mut();
            let panel = ensure_arena_bytes(&mut buf, need_bytes) as *mut f32;
            let mut r = lo;
            while r < hi {
                let mr = (hi - r).min(panel_rows);
                for i in 0..mr {
                    crate::core::quant::dequantize_row(
                        w.type_,
                        w.data.add((r + i) * row_bytes),
                        panel.add(i * cols),
                        cols,
                    );
                }
                sgemm_f32(
                    mr,
                    n_tokens,
                    native_cols,
                    y.add(r),
                    y_stride as isize,
                    1,
                    accumulate,
                    panel,
                    1,
                    cols as isize,
                    x,
                    native_cols as isize,
                    1,
                );
                r += mr;
            }
        });
    }
    if !bias.is_null() {
        for t in 0..n_tokens {
            kernels::vec_add(y.add(t * y_stride + lo), bias.add(lo), n_rows);
        }
    }
}

unsafe fn matmul_gemm_f32_worker(ptr: *const u8, tid: usize, nthreads: usize) {
    let a = &*(ptr as *const MatmulGemmF32Args);
    let (start, end) = row_slice_aligned(a.rows, tid, nthreads);
    if start >= end {
        return;
    }
    let row_bytes = tensor_row_size(&a.w);
    run_gemm_f32_rows(
        &a.w,
        a.x,
        a.native_cols,
        a.n_tokens,
        start,
        end,
        a.cols,
        row_bytes,
        a.y,
        a.rows,
        a.bias,
        a.accumulate,
    );
}

unsafe fn run_matmul_gemm_f32(
    w: &Tensor,
    x: *const f32,
    native_cols: usize,
    bias: *const f32,
    n_tokens: usize,
    y: *mut f32,
    accumulate: bool,
    pool: &Option<Pool>,
) {
    let rows = w.dims[1] as usize;
    let cols = w.dims[0] as usize;
    if rows == 0 || n_tokens == 0 {
        return;
    }
    let macs = rows as u64 * native_cols as u64 * n_tokens as u64;
    let args = MatmulGemmF32Args {
        w: *w,
        x,
        native_cols,
        n_tokens,
        y,
        bias,
        rows,
        cols,
        accumulate,
    };
    let ptr = &args as *const MatmulGemmF32Args as *const u8;
    match pool {
        Some(p) if p.threads() > 1 && macs >= MATMUL_SPLIT_MIN_MACS => {
            p.parallel(matmul_gemm_f32_worker, ptr)
        }
        _ => matmul_gemm_f32_worker(ptr, 0, 1),
    }
}

pub unsafe fn matmul(w: &Tensor, x: *const f32, n_tokens: usize, y: *mut f32, pool: &Option<Pool>) {
    let rows = w.dims[1] as usize;
    let cols = w.dims[0] as usize;
    if use_gemm_f32(w.type_, n_tokens, cols) {
        run_matmul_gemm_f32(w, x, cols, std::ptr::null(), n_tokens, y, false, pool);
        return;
    }
    if let Some(kind) = q8_kind_for(w.type_, cols) {
        run_matmul_q8(w, x, cols, std::ptr::null(), n_tokens, y, false, kind, pool);
        return;
    }
    if use_shared_i16_q4_0(w.type_, n_tokens, cols) {
        run_matmul_i16_shared(w, x, cols, std::ptr::null(), n_tokens, y, false, pool);
        return;
    }
    let macs = rows as u64 * cols as u64 * n_tokens as u64;
    let args = MatmulArgs {
        w: *w,
        x,
        n_tokens,
        y,
        rows,
        cols,
    };
    let ptr = &args as *const MatmulArgs as *const u8;
    match pool {
        Some(p) if p.threads() > 1 && macs >= MATMUL_SPLIT_MIN_MACS => {
            p.parallel(matmul_worker, ptr)
        }
        _ => matmul_worker(ptr, 0, 1),
    }
}

pub unsafe fn matmul_padded(
    w: &Tensor,
    x: *const f32,
    native_cols: usize,
    n_tokens: usize,
    y: *mut f32,
    pool: &Option<Pool>,
) {
    let cols = w.dims[0] as usize;
    if use_gemm_f32(w.type_, n_tokens, cols) {
        run_matmul_gemm_f32(w, x, native_cols, std::ptr::null(), n_tokens, y, false, pool);
        return;
    }
    if let Some(kind) = q8_kind_for(w.type_, cols) {
        debug_assert!(native_cols == cols || kind == Q8Kind::Q8_0);
        run_matmul_q8(
            w,
            x,
            native_cols,
            std::ptr::null(),
            n_tokens,
            y,
            false,
            kind,
            pool,
        );
        return;
    }
    if use_shared_i16_q4_0(w.type_, n_tokens, cols) {
        run_matmul_i16_shared(w, x, native_cols, std::ptr::null(), n_tokens, y, false, pool);
        return;
    }
    debug_assert_eq!(native_cols, cols);
    matmul(w, x, n_tokens, y, pool);
}

pub unsafe fn matmul_add_bias(
    w: &Tensor,
    x: *const f32,
    bias: *const f32,
    n_tokens: usize,
    y: *mut f32,
    pool: &Option<Pool>,
) {
    let rows = w.dims[1] as usize;
    let cols = w.dims[0] as usize;
    if use_gemm_f32(w.type_, n_tokens, cols) {
        run_matmul_gemm_f32(w, x, cols, bias, n_tokens, y, false, pool);
        return;
    }
    if let Some(kind) = q8_kind_for(w.type_, cols) {
        run_matmul_q8(w, x, cols, bias, n_tokens, y, false, kind, pool);
        return;
    }
    if use_shared_i16_q4_0(w.type_, n_tokens, cols) {
        run_matmul_i16_shared(w, x, cols, bias, n_tokens, y, false, pool);
        return;
    }
    matmul(w, x, n_tokens, y, pool);
    if bias.is_null() {
        return;
    }
    for t in 0..n_tokens {
        kernels::vec_add(y.add(t * rows), bias, rows);
    }
}

#[derive(Clone, Copy)]
enum BatchActKind {
    None,
    GemmF32 { native_cols: usize },
    Q8 { xq_offset: usize, x_stride_bytes: usize },
    I16 { xq_off: usize, sx_off: usize, xp_off: usize, pack_pairs: bool },
}

struct BatchArgs {
    jobs: *const MatmulJob,
    acts: *const BatchActKind,
    q8_base: *const u8,
    i16_xq_base: *const i16,
    i16_sx_base: *const f32,
    i16_xp_base: *const i16,
    n_jobs: usize,
    total_rows: usize,
}

unsafe fn matmul_batch_worker(ptr: *const u8, tid: usize, nthreads: usize) {
    let a = &*(ptr as *const BatchArgs);
    let (start, end) = row_slice_aligned(a.total_rows, tid, nthreads);
    if start >= end {
        return;
    }
    let mut g = 0usize;
    let mut qx_cache: (*const f32, usize, *const i16, f32) =
        (std::ptr::null(), 0, std::ptr::null(), 0.0);
    let mut qp_cache: (*const f32, usize, usize, *const i16, *const f32, *const i16) = (
        std::ptr::null(),
        0,
        0,
        std::ptr::null(),
        std::ptr::null(),
        std::ptr::null(),
    );
    for j in 0..a.n_jobs {
        if g >= end {
            break;
        }
        let job = &*a.jobs.add(j);
        let rows = job.w.dims[1] as usize;
        let cols = job.w.dims[0] as usize;
        let row_bytes = tensor_row_size(&job.w);
        let lo = start.saturating_sub(g).min(rows);
        let hi = end.saturating_sub(g).min(rows);
        if lo < hi {
            let act = if a.acts.is_null() {
                BatchActKind::None
            } else {
                *a.acts.add(j)
            };
            match act {
                BatchActKind::GemmF32 { native_cols } => {
                    run_gemm_f32_rows(
                        &job.w,
                        job.x,
                        native_cols,
                        job.n_tokens,
                        lo,
                        hi,
                        cols,
                        row_bytes,
                        job.y,
                        rows,
                        job.bias,
                        false,
                    );
                }
                BatchActKind::Q8 {
                    xq_offset,
                    x_stride_bytes,
                } => {
                    let xq = a.q8_base.add(xq_offset);
                    let bias = if job.bias.is_null() {
                        std::ptr::null()
                    } else {
                        job.bias.add(lo)
                    };
                    if job.n_tokens == 1 {
                        simd::quant_rows_q8(
                            job.w.type_,
                            job.w.data.add(lo * row_bytes),
                            row_bytes,
                            xq,
                            hi - lo,
                            cols,
                            job.y.add(lo),
                            bias,
                            false,
                        );
                    } else {
                        simd::quant_gemm_q8(
                            job.w.type_,
                            job.w.data.add(lo * row_bytes),
                            row_bytes,
                            xq,
                            x_stride_bytes,
                            job.n_tokens,
                            hi - lo,
                            cols,
                            job.y.add(lo),
                            rows,
                            bias,
                            false,
                        );
                    }
                }
                BatchActKind::I16 {
                    xq_off,
                    sx_off,
                    xp_off,
                    pack_pairs,
                } => {
                    let xq = a.i16_xq_base.add(xq_off);
                    let sx = a.i16_sx_base.add(sx_off);
                    if !pack_pairs {
                        simd::quant_rows_i16(
                            job.w.type_,
                            job.w.data.add(lo * row_bytes),
                            xq,
                            *sx,
                            hi - lo,
                            cols,
                            job.y.add(lo),
                            false,
                        );
                    } else {
                        let xp = a.i16_xp_base.add(xp_off);
                        let ok = rows_pairs_i16(
                            &job.w,
                            xq,
                            sx,
                            xp,
                            job.n_tokens,
                            lo,
                            hi,
                            cols,
                            row_bytes,
                            job.y,
                            rows,
                            false,
                        );
                        debug_assert!(ok);
                    }
                    if !job.bias.is_null() {
                        for t in 0..job.n_tokens {
                            kernels::vec_add(
                                job.y.add(t * rows + lo),
                                job.bias.add(lo),
                                hi - lo,
                            );
                        }
                    }
                }
                BatchActKind::None => {
                    if job.n_tokens == 1 && use_i16_gemv(job.w.type_) {
                        let scale = if qx_cache.0 == job.x && qx_cache.1 == cols {
                            qx_cache.3
                        } else {
                            let (xq, sx) = quantize_x_i16(job.x, 1, cols);
                            let s = *sx;
                            qx_cache = (job.x, cols, xq, s);
                            s
                        };
                        simd::quant_rows_i16(
                            job.w.type_,
                            job.w.data.add(lo * row_bytes),
                            qx_cache.2,
                            scale,
                            hi - lo,
                            cols,
                            job.y.add(lo),
                            false,
                        );
                    } else if use_pairs_tile(job.w.type_, job.n_tokens) {
                        if qp_cache.0 != job.x
                            || qp_cache.1 != job.n_tokens
                            || qp_cache.2 != cols
                        {
                            let (xq, sx, xp) = quantize_x_pairs(job.x, job.n_tokens, cols);
                            qp_cache = (job.x, job.n_tokens, cols, xq, sx, xp);
                        }
                        if !rows_pairs_i16(
                            &job.w,
                            qp_cache.3,
                            qp_cache.4,
                            qp_cache.5,
                            job.n_tokens,
                            lo,
                            hi,
                            cols,
                            row_bytes,
                            job.y,
                            rows,
                            false,
                        ) {
                            unreachable!("pairs kernel rejected a supported dtype");
                        }
                    } else {
                        for r in lo..hi {
                            let row = job.w.data.add(r * row_bytes);
                            #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
                            {
                                let ahead_r = r + 3;
                                if ahead_r < rows {
                                    let ahead = job.w.data.add(ahead_r * row_bytes) as *const i8;
                                    std::arch::x86_64::_mm_prefetch(
                                        ahead,
                                        std::arch::x86_64::_MM_HINT_T0,
                                    );
                                }
                            }
                            #[cfg(target_arch = "aarch64")]
                            {
                                let ahead_r = r + 3;
                                if ahead_r < rows {
                                    let ahead = job.w.data.add(ahead_r * row_bytes);
                                    simd::prefetch(ahead);
                                }
                            }
                            row_dot_multi(
                                job.w.type_,
                                row,
                                job.x,
                                job.n_tokens,
                                cols,
                                job.y.add(r),
                                rows,
                            );
                        }
                    }
                    if !job.bias.is_null() {
                        for t in 0..job.n_tokens {
                            kernels::vec_add(
                                job.y.add(t * rows + lo),
                                job.bias.add(lo),
                                hi - lo,
                            );
                        }
                    }
                }
            }
        }
        g += rows;
    }
}

unsafe fn matmul_batch_impl(
    jobs: &[MatmulJob],
    forced_native_cols: Option<usize>,
    pool: &Option<Pool>,
) {
    if jobs.is_empty() {
        return;
    }
    let mut total = 0usize;
    let mut macs = 0u64;
    let mut acts: SmallVec<[BatchActKind; 32]> = SmallVec::with_capacity(jobs.len());
    let mut q8_tasks: SmallVec<[Q8QuantTask; 16]> = SmallVec::new();
    let mut i16_tasks: SmallVec<[I16QuantTask; 16]> = SmallVec::new();
    let mut arena_bytes = 0usize;
    let mut i16_xq_total = 0usize;
    let mut i16_sx_total = 0usize;
    let mut i16_xp_total = 0usize;

    for j in jobs {
        let rows = j.w.dims[1] as usize;
        let cols = j.w.dims[0] as usize;
        total += rows;
        macs += rows as u64 * cols as u64 * j.n_tokens as u64;
        let native_cols = forced_native_cols.unwrap_or(cols);
        if j.n_tokens > 0 {
            if use_gemm_f32(j.w.type_, j.n_tokens, cols) {
                acts.push(BatchActKind::GemmF32 { native_cols });
                continue;
            }
            if let Some(kind) = q8_kind_for(j.w.type_, cols) {
                if native_cols == cols || kind == Q8Kind::Q8_0 {
                    let existing = q8_tasks.iter().find(|t| {
                        t.x == j.x
                            && t.n_tokens == j.n_tokens
                            && t.native_cols == native_cols
                            && t.cols == cols
                            && t.kind == kind
                    });
                    let act = if let Some(t) = existing {
                        BatchActKind::Q8 {
                            xq_offset: t.dst_offset,
                            x_stride_bytes: t.x_stride_bytes,
                        }
                    } else {
                        let stride = q8_row_stride_bytes(kind, cols);
                        let offset = arena_bytes;
                        arena_bytes += j.n_tokens * stride;
                        q8_tasks.push(Q8QuantTask {
                            x: j.x,
                            n_tokens: j.n_tokens,
                            native_cols,
                            cols,
                            kind,
                            x_stride_bytes: stride,
                            dst_offset: offset,
                        });
                        BatchActKind::Q8 {
                            xq_offset: offset,
                            x_stride_bytes: stride,
                        }
                    };
                    acts.push(act);
                    continue;
                }
            }
            if use_shared_i16_q4_0(j.w.type_, j.n_tokens, cols) {
                let pack_pairs = j.n_tokens >= 2;
                let existing = i16_tasks.iter().find(|t| {
                    t.x == j.x
                        && t.n_tokens == j.n_tokens
                        && t.native_cols == native_cols
                        && t.cols == cols
                        && t.pack_pairs == pack_pairs
                });
                let act = if let Some(t) = existing {
                    BatchActKind::I16 {
                        xq_off: t.xq_off,
                        sx_off: t.sx_off,
                        xp_off: t.xp_off,
                        pack_pairs,
                    }
                } else {
                    let xq_off = i16_xq_total;
                    let sx_off = i16_sx_total;
                    let xp_off = i16_xp_total;
                    i16_xq_total += j.n_tokens * cols;
                    i16_sx_total += j.n_tokens;
                    if pack_pairs {
                        i16_xp_total += (j.n_tokens / 2) * cols * 2;
                    }
                    i16_tasks.push(I16QuantTask {
                        x: j.x,
                        n_tokens: j.n_tokens,
                        native_cols,
                        cols,
                        xq_off,
                        sx_off,
                        xp_off,
                        pack_pairs,
                    });
                    BatchActKind::I16 {
                        xq_off,
                        sx_off,
                        xp_off,
                        pack_pairs,
                    }
                };
                acts.push(act);
                continue;
            }
        }
        acts.push(BatchActKind::None);
    }

    let dispatch_batch = |q8_base: *const u8,
                          i16_xq_base: *const i16,
                          i16_sx_base: *const f32,
                          i16_xp_base: *const i16,
                          acts_ptr: *const BatchActKind| {
        let args = BatchArgs {
            jobs: jobs.as_ptr(),
            acts: acts_ptr,
            q8_base,
            i16_xq_base,
            i16_sx_base,
            i16_xp_base,
            n_jobs: jobs.len(),
            total_rows: total,
        };
        let ptr = &args as *const BatchArgs as *const u8;
        match pool {
            Some(p) if p.threads() > 1 && macs >= MATMUL_SPLIT_MIN_MACS => {
                p.parallel(matmul_batch_worker, ptr)
            }
            _ => matmul_batch_worker(ptr, 0, 1),
        }
    };

    match (q8_tasks.is_empty(), i16_tasks.is_empty()) {
        (true, true) => {
            dispatch_batch(
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                std::ptr::null(),
                acts.as_ptr(),
            );
        }
        (false, true) => {
            Q8_ARENA.with(|cq8| {
                let mut bq8 = cq8.borrow_mut();
                let p = ensure_arena_bytes(&mut bq8, arena_bytes);
                run_q8_quant_tasks(&q8_tasks, p, pool);
                dispatch_batch(
                    p as *const u8,
                    std::ptr::null(),
                    std::ptr::null(),
                    std::ptr::null(),
                    acts.as_ptr(),
                );
            });
        }
        (true, false) => {
            SHARED_I16_XQ.with(|cxq| {
                let mut bxq = cxq.borrow_mut();
                if bxq.len() < i16_xq_total {
                    bxq.resize(i16_xq_total, 0);
                }
                SHARED_I16_SX.with(|csx| {
                    let mut bsx = csx.borrow_mut();
                    if bsx.len() < i16_sx_total {
                        bsx.resize(i16_sx_total, 0.0);
                    }
                    SHARED_I16_XP.with(|cxp| {
                        let mut bxp = cxp.borrow_mut();
                        if bxp.len() < i16_xp_total {
                            bxp.resize(i16_xp_total, 0);
                        }
                        run_i16_quant_tasks(
                            &i16_tasks,
                            bxq.as_mut_ptr(),
                            bsx.as_mut_ptr(),
                            bxp.as_mut_ptr(),
                            pool,
                        );
                        dispatch_batch(
                            std::ptr::null(),
                            bxq.as_ptr(),
                            bsx.as_ptr(),
                            bxp.as_ptr(),
                            acts.as_ptr(),
                        );
                    });
                });
            });
        }
        (false, false) => {
            Q8_ARENA.with(|cq8| {
                let mut bq8 = cq8.borrow_mut();
                let p = ensure_arena_bytes(&mut bq8, arena_bytes);
                run_q8_quant_tasks(&q8_tasks, p, pool);
                SHARED_I16_XQ.with(|cxq| {
                    let mut bxq = cxq.borrow_mut();
                    if bxq.len() < i16_xq_total {
                        bxq.resize(i16_xq_total, 0);
                    }
                    SHARED_I16_SX.with(|csx| {
                        let mut bsx = csx.borrow_mut();
                        if bsx.len() < i16_sx_total {
                            bsx.resize(i16_sx_total, 0.0);
                        }
                        SHARED_I16_XP.with(|cxp| {
                            let mut bxp = cxp.borrow_mut();
                            if bxp.len() < i16_xp_total {
                                bxp.resize(i16_xp_total, 0);
                            }
                            run_i16_quant_tasks(
                                &i16_tasks,
                                bxq.as_mut_ptr(),
                                bsx.as_mut_ptr(),
                                bxp.as_mut_ptr(),
                                pool,
                            );
                            dispatch_batch(
                                p as *const u8,
                                bxq.as_ptr(),
                                bsx.as_ptr(),
                                bxp.as_ptr(),
                                acts.as_ptr(),
                            );
                        });
                    });
                });
            });
        }
    }
}

pub unsafe fn matmul_batch(jobs: &[MatmulJob], pool: &Option<Pool>) {
    matmul_batch_impl(jobs, None, pool);
}

pub unsafe fn matmul_batch_padded(jobs: &[MatmulJob], native_cols: usize, pool: &Option<Pool>) {
    matmul_batch_impl(jobs, Some(native_cols), pool);
}

struct MatmulAccumArgs {
    w: Tensor,
    x: *const f32,
    y: *mut f32,
    bias: *const f32,
    n_tokens: usize,
    rows: usize,
    cols: usize,
}

unsafe fn matmul_accum_worker(ptr: *const u8, tid: usize, nthreads: usize) {
    let a = &*(ptr as *const MatmulAccumArgs);
    let chunk = (a.rows + nthreads - 1) / nthreads;
    let start = tid * chunk;
    let end = nx_min(a.rows, start + chunk);
    let row_bytes = tensor_row_size(&a.w);
    if start < end && a.n_tokens == 1 && use_i16_gemv(a.w.type_) {
        let (xq, sx) = quantize_x_i16(a.x, 1, a.cols);
        simd::quant_rows_i16(
            a.w.type_,
            a.w.data.add(start * row_bytes),
            xq,
            *sx,
            end - start,
            a.cols,
            a.y.add(start),
            true,
        );
        if !a.bias.is_null() {
            for r in start..end {
                *a.y.add(r) += *a.bias.add(r);
            }
        }
        return;
    }
    if start < end && use_pairs_tile(a.w.type_, a.n_tokens) {
        let (xq, sx, xp) = quantize_x_pairs(a.x, a.n_tokens, a.cols);
        if rows_pairs_i16(
            &a.w,
            xq,
            sx,
            xp,
            a.n_tokens,
            start,
            end,
            a.cols,
            row_bytes,
            a.y,
            a.rows,
            true,
        ) {
            if !a.bias.is_null() {
                for r in start..end {
                    let b = *a.bias.add(r);
                    for t in 0..a.n_tokens {
                        *a.y.add(t * a.rows + r) += b;
                    }
                }
            }
            return;
        }
    }
    let mut tmp = [0.0f32; PAR_TMP_TOKENS];
    for r in start..end {
        let row = a.w.data.add(r * row_bytes);
        #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
        {
            let ahead_r = r + 3;
            if ahead_r < a.rows {
                let ahead = a.w.data.add(ahead_r * row_bytes) as *const i8;
                std::arch::x86_64::_mm_prefetch(ahead, std::arch::x86_64::_MM_HINT_T0);
            }
        }
        #[cfg(target_arch = "aarch64")]
        {
            let ahead_r = r + 3;
            if ahead_r < a.rows {
                let ahead = a.w.data.add(ahead_r * row_bytes);
                simd::prefetch(ahead);
            }
        }
        let bias_val = if a.bias.is_null() {
            0.0
        } else {
            *a.bias.add(r)
        };
        if a.n_tokens <= PAR_TMP_TOKENS {
            row_dot_multi(
                a.w.type_,
                row,
                a.x,
                a.n_tokens,
                a.cols,
                tmp.as_mut_ptr(),
                1,
            );
            for t in 0..a.n_tokens {
                *a.y.add(t * a.rows + r) += tmp[t] + bias_val;
            }
        } else {
            for t in 0..a.n_tokens {
                let dot = row_dot(a.w.type_, row, a.x.add(t * a.cols), a.cols) + bias_val;
                *a.y.add(t * a.rows + r) += dot;
            }
        }
    }
}

pub unsafe fn matmul_accumulate(
    w: &Tensor,
    x: *const f32,
    n_tokens: usize,
    y: *mut f32,
    pool: &Option<Pool>,
) {
    let rows = w.dims[1] as usize;
    let cols = w.dims[0] as usize;
    if use_gemm_f32(w.type_, n_tokens, cols) {
        run_matmul_gemm_f32(w, x, cols, std::ptr::null(), n_tokens, y, true, pool);
        return;
    }
    if let Some(kind) = q8_kind_for(w.type_, cols) {
        run_matmul_q8(w, x, cols, std::ptr::null(), n_tokens, y, true, kind, pool);
        return;
    }
    if use_shared_i16_q4_0(w.type_, n_tokens, cols) {
        run_matmul_i16_shared(w, x, cols, std::ptr::null(), n_tokens, y, true, pool);
        return;
    }
    let macs = rows as u64 * cols as u64 * n_tokens as u64;
    let args = MatmulAccumArgs {
        w: *w,
        x,
        y,
        bias: std::ptr::null(),
        n_tokens,
        rows,
        cols,
    };
    let ptr = &args as *const MatmulAccumArgs as *const u8;
    match pool {
        Some(p) if p.threads() > 1 && macs >= MATMUL_SPLIT_MIN_MACS => {
            p.parallel(matmul_accum_worker, ptr)
        }
        _ => matmul_accum_worker(ptr, 0, 1),
    }
}

pub unsafe fn matmul_accumulate_padded(
    w: &Tensor,
    x: *const f32,
    native_cols: usize,
    n_tokens: usize,
    y: *mut f32,
    pool: &Option<Pool>,
) {
    let cols = w.dims[0] as usize;
    if use_gemm_f32(w.type_, n_tokens, cols) {
        run_matmul_gemm_f32(w, x, native_cols, std::ptr::null(), n_tokens, y, true, pool);
        return;
    }
    if let Some(kind) = q8_kind_for(w.type_, cols) {
        debug_assert!(native_cols == cols || kind == Q8Kind::Q8_0);
        run_matmul_q8(
            w,
            x,
            native_cols,
            std::ptr::null(),
            n_tokens,
            y,
            true,
            kind,
            pool,
        );
        return;
    }
    if use_shared_i16_q4_0(w.type_, n_tokens, cols) {
        run_matmul_i16_shared(w, x, native_cols, std::ptr::null(), n_tokens, y, true, pool);
        return;
    }
    debug_assert_eq!(native_cols, cols);
    matmul_accumulate(w, x, n_tokens, y, pool);
}

pub unsafe fn matmul_accumulate_bias(
    w: &Tensor,
    x: *const f32,
    bias: *const f32,
    n_tokens: usize,
    y: *mut f32,
    pool: &Option<Pool>,
) {
    let rows = w.dims[1] as usize;
    let cols = w.dims[0] as usize;
    if use_gemm_f32(w.type_, n_tokens, cols) {
        run_matmul_gemm_f32(w, x, cols, bias, n_tokens, y, true, pool);
        return;
    }
    if let Some(kind) = q8_kind_for(w.type_, cols) {
        run_matmul_q8(w, x, cols, bias, n_tokens, y, true, kind, pool);
        return;
    }
    if use_shared_i16_q4_0(w.type_, n_tokens, cols) {
        run_matmul_i16_shared(w, x, cols, bias, n_tokens, y, true, pool);
        return;
    }
    let macs = rows as u64 * cols as u64 * n_tokens as u64;
    let args = MatmulAccumArgs {
        w: *w,
        x,
        y,
        bias,
        n_tokens,
        rows,
        cols,
    };
    let ptr = &args as *const MatmulAccumArgs as *const u8;
    match pool {
        Some(p) if p.threads() > 1 && macs >= MATMUL_SPLIT_MIN_MACS => {
            p.parallel(matmul_accum_worker, ptr)
        }
        _ => matmul_accum_worker(ptr, 0, 1),
    }
}
