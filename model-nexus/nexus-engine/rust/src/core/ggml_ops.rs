use std::ffi::{c_char, c_int, c_void, CStr};
use std::ptr;
use std::sync::OnceLock;

use ahash::RandomState;
use hashbrown::HashMap;
use smallvec::SmallVec;

use crate::core::dtype::DType;
use crate::core::kernels;
use crate::core::ops::MatmulJob;
use crate::core::tensor::{tensor_row_size, Tensor};
use crate::model::model::Model;
use crate::platform::{available_memory_bytes, page_size, time_now, Pool};

#[repr(C)]
#[derive(Clone, Copy)]
struct GgmlInitParams {
    mem_size: usize,
    mem_buffer: *mut c_void,
    no_alloc: bool,
}

type FnLogCb = unsafe extern "C" fn(c_int, *const c_char, *mut c_void);
type FnLogSet = unsafe extern "C" fn(FnLogCb, *mut c_void);
type FnLoadAll = unsafe extern "C" fn();
type FnRegByName = unsafe extern "C" fn(*const c_char) -> *mut c_void;
type FnDevByType = unsafe extern "C" fn(c_int) -> *mut c_void;
type FnDevInit = unsafe extern "C" fn(*mut c_void, *const c_char) -> *mut c_void;
type FnDevName = unsafe extern "C" fn(*mut c_void) -> *const c_char;
type FnDevDesc = unsafe extern "C" fn(*mut c_void) -> *const c_char;
type FnGetProc = unsafe extern "C" fn(*mut c_void, *const c_char) -> *mut c_void;
type FnSetNThreads = unsafe extern "C" fn(*mut c_void, c_int);
type FnExtraBufts = unsafe extern "C" fn(*mut c_void) -> *mut *mut c_void;
type FnBuftName = unsafe extern "C" fn(*mut c_void) -> *const c_char;
type FnCpuBuft = unsafe extern "C" fn() -> *mut c_void;
type FnBuftAllocBuf = unsafe extern "C" fn(*mut c_void, usize) -> *mut c_void;
type FnInit = unsafe extern "C" fn(GgmlInitParams) -> *mut c_void;
type FnFree = unsafe extern "C" fn(*mut c_void);
type FnNewTensor2d = unsafe extern "C" fn(*mut c_void, c_int, i64, i64) -> *mut c_void;
type FnMulMat = unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void) -> *mut c_void;
type FnNewGraph = unsafe extern "C" fn(*mut c_void) -> *mut c_void;
type FnNewGraphCustom = unsafe extern "C" fn(*mut c_void, usize, bool) -> *mut c_void;
type FnBuildFwd = unsafe extern "C" fn(*mut c_void, *mut c_void);
type FnAllocCtxBuft = unsafe extern "C" fn(*mut c_void, *mut c_void) -> *mut c_void;
type FnBufFree = unsafe extern "C" fn(*mut c_void);
type FnBufGetBase = unsafe extern "C" fn(*mut c_void) -> *mut c_void;
type FnBackendFree = unsafe extern "C" fn(*mut c_void);
type FnGraphCompute = unsafe extern "C" fn(*mut c_void, *mut c_void) -> c_int;
type FnTensorSet = unsafe extern "C" fn(*mut c_void, *const c_void, usize, usize);
type FnNbytes = unsafe extern "C" fn(*const c_void) -> usize;
type FnCpuBufFromPtr = unsafe extern "C" fn(*mut c_void, usize) -> *mut c_void;
type FnTensorAlloc = unsafe extern "C" fn(*mut c_void, *mut c_void, *mut c_void) -> c_int;

unsafe extern "C" fn quiet_ggml_log(_level: c_int, _text: *const c_char, _user: *mut c_void) {}

struct GgmlApi {
    _hbase: *mut c_void,
    _hggml: *mut c_void,
    cpu_dev: *mut c_void,
    repack_buft: *mut c_void,
    cpu_buft: *mut c_void,
    set_n_threads: Option<FnSetNThreads>,
    dev_init: FnDevInit,
    init: FnInit,
    free: FnFree,
    new_tensor_2d: FnNewTensor2d,
    mul_mat: FnMulMat,
    new_graph: FnNewGraph,
    new_graph_custom: Option<FnNewGraphCustom>,
    build_fwd: FnBuildFwd,
    alloc_ctx_buft: FnAllocCtxBuft,
    buft_alloc_buf: FnBuftAllocBuf,
    buf_free: FnBufFree,
    buf_get_base: FnBufGetBase,
    backend_free: FnBackendFree,
    graph_compute: FnGraphCompute,
    tensor_set: FnTensorSet,
    nbytes: FnNbytes,
    cpu_buf_from_ptr: FnCpuBufFromPtr,
    tensor_alloc: FnTensorAlloc,
    desc: String,
}

unsafe impl Send for GgmlApi {}
unsafe impl Sync for GgmlApi {}

#[cfg(unix)]
unsafe fn load_sym<T: Copy>(handle: *mut c_void, name: &[u8]) -> Option<T> {
    let p = libc::dlsym(handle, name.as_ptr() as *const c_char);
    if p.is_null() {
        None
    } else {
        Some(std::mem::transmute_copy::<*mut c_void, T>(&p))
    }
}

#[cfg(unix)]
fn init_ggml_api() -> Option<GgmlApi> {
    unsafe {
        let base_names: [&[u8]; 2] = [b"libggml-base.so.0\0", b"libggml-base.so\0"];
        let ggml_names: [&[u8]; 2] = [b"libggml.so.0\0", b"libggml.so\0"];
        let mut hbase = ptr::null_mut();
        for n in &base_names {
            hbase = libc::dlopen(n.as_ptr() as *const c_char, libc::RTLD_NOW | libc::RTLD_GLOBAL);
            if !hbase.is_null() {
                break;
            }
        }
        if hbase.is_null() {
            return None;
        }
        let mut hggml = ptr::null_mut();
        for n in &ggml_names {
            hggml = libc::dlopen(n.as_ptr() as *const c_char, libc::RTLD_NOW | libc::RTLD_GLOBAL);
            if !hggml.is_null() {
                break;
            }
        }
        if hggml.is_null() {
            libc::dlclose(hbase);
            return None;
        }

        if let Some(log_set) = load_sym::<FnLogSet>(hbase, b"ggml_log_set\0") {
            log_set(quiet_ggml_log, ptr::null_mut());
        }

        let load_all: FnLoadAll = load_sym(hggml, b"ggml_backend_load_all\0")?;
        let reg_by_name: FnRegByName = load_sym(hggml, b"ggml_backend_reg_by_name\0")?;
        let dev_by_type: FnDevByType = load_sym(hggml, b"ggml_backend_dev_by_type\0")?;
        let dev_init: FnDevInit = load_sym(hbase, b"ggml_backend_dev_init\0")?;
        let dev_name: Option<FnDevName> = load_sym(hbase, b"ggml_backend_dev_name\0");
        let dev_desc: Option<FnDevDesc> = load_sym(hbase, b"ggml_backend_dev_description\0");
        let get_proc: FnGetProc = load_sym(hbase, b"ggml_backend_reg_get_proc_address\0")?;
        let buft_name: Option<FnBuftName> = load_sym(hbase, b"ggml_backend_buft_name\0");
        let cpu_buft_fn: FnCpuBuft = load_sym(hbase, b"ggml_backend_cpu_buffer_type\0")?;
        let buft_alloc_buf: FnBuftAllocBuf = load_sym(hbase, b"ggml_backend_buft_alloc_buffer\0")?;
        let init: FnInit = load_sym(hbase, b"ggml_init\0")?;
        let free: FnFree = load_sym(hbase, b"ggml_free\0")?;
        let new_tensor_2d: FnNewTensor2d = load_sym(hbase, b"ggml_new_tensor_2d\0")?;
        let mul_mat: FnMulMat = load_sym(hbase, b"ggml_mul_mat\0")?;
        let new_graph: FnNewGraph = load_sym(hbase, b"ggml_new_graph\0")?;
        let new_graph_custom: Option<FnNewGraphCustom> =
            load_sym(hbase, b"ggml_new_graph_custom\0");
        let build_fwd: FnBuildFwd = load_sym(hbase, b"ggml_build_forward_expand\0")?;
        let alloc_ctx_buft: FnAllocCtxBuft =
            load_sym(hbase, b"ggml_backend_alloc_ctx_tensors_from_buft\0")?;
        let buf_free: FnBufFree = load_sym(hbase, b"ggml_backend_buffer_free\0")?;
        let buf_get_base: FnBufGetBase = load_sym(hbase, b"ggml_backend_buffer_get_base\0")?;
        let backend_free: FnBackendFree = load_sym(hbase, b"ggml_backend_free\0")?;
        let graph_compute: FnGraphCompute = load_sym(hbase, b"ggml_backend_graph_compute\0")?;
        let tensor_set: FnTensorSet = load_sym(hbase, b"ggml_backend_tensor_set\0")?;
        let nbytes: FnNbytes = load_sym(hbase, b"ggml_nbytes\0")?;
        let cpu_buf_from_ptr: FnCpuBufFromPtr =
            load_sym(hbase, b"ggml_backend_cpu_buffer_from_ptr\0")?;
        let tensor_alloc: FnTensorAlloc = load_sym(hbase, b"ggml_backend_tensor_alloc\0")?;

        load_all();
        let cpu_dev = dev_by_type(0);
        let cpu_reg = reg_by_name(b"CPU\0".as_ptr() as *const c_char);
        if cpu_dev.is_null() || cpu_reg.is_null() {
            return None;
        }
        let cpu_buft = cpu_buft_fn();
        if cpu_buft.is_null() {
            return None;
        }

        let set_nt_ptr = get_proc(cpu_reg, b"ggml_backend_set_n_threads\0".as_ptr() as *const c_char);
        let set_n_threads = if set_nt_ptr.is_null() {
            None
        } else {
            Some(std::mem::transmute_copy::<*mut c_void, FnSetNThreads>(&set_nt_ptr))
        };

        let mut repack_buft = ptr::null_mut();
        let extra_ptr = get_proc(
            cpu_reg,
            b"ggml_backend_dev_get_extra_bufts\0".as_ptr() as *const c_char,
        );
        if !extra_ptr.is_null() {
            let get_extra: FnExtraBufts = std::mem::transmute_copy(&extra_ptr);
            let bufts = get_extra(cpu_dev);
            if !bufts.is_null() {
                let mut i = 0usize;
                while !(*bufts.add(i)).is_null() {
                    let bt = *bufts.add(i);
                    let is_repack = buft_name
                        .map(|f| {
                            let p = f(bt);
                            !p.is_null() && CStr::from_ptr(p).to_string_lossy().contains("REPACK")
                        })
                        .unwrap_or(i == 0);
                    if is_repack {
                        repack_buft = bt;
                        break;
                    }
                    i += 1;
                }
            }
        }

        let desc = match (dev_name, dev_desc) {
            (Some(nf), Some(df)) => {
                let n = CStr::from_ptr(nf(cpu_dev)).to_string_lossy();
                let d = CStr::from_ptr(df(cpu_dev)).to_string_lossy();
                format!("{} ({})", n, d)
            }
            _ => "CPU".to_string(),
        };

        Some(GgmlApi {
            _hbase: hbase,
            _hggml: hggml,
            cpu_dev,
            repack_buft,
            cpu_buft,
            set_n_threads,
            dev_init,
            init,
            free,
            new_tensor_2d,
            mul_mat,
            new_graph,
            new_graph_custom,
            build_fwd,
            alloc_ctx_buft,
            buft_alloc_buf,
            buf_free,
            buf_get_base,
            backend_free,
            graph_compute,
            tensor_set,
            nbytes,
            cpu_buf_from_ptr,
            tensor_alloc,
            desc,
        })
    }
}

#[cfg(not(unix))]
fn init_ggml_api() -> Option<GgmlApi> {
    None
}

fn ggml_api() -> Option<&'static GgmlApi> {
    static API: OnceLock<Option<GgmlApi>> = OnceLock::new();
    API.get_or_init(init_ggml_api).as_ref()
}

pub fn is_enabled() -> bool {
    if matches!(std::env::var("NEXUS_GGML"), Ok(v) if v.trim() == "0") {
        return false;
    }
    ggml_api().is_some()
}

#[inline]
fn to_ggml_type(t: DType) -> Option<c_int> {
    match t {
        DType::F32
        | DType::F16
        | DType::BF16
        | DType::Q4_0
        | DType::Q4_1
        | DType::Q5_0
        | DType::Q5_1
        | DType::Q8_0
        | DType::Q8_1
        | DType::Q2K
        | DType::Q3K
        | DType::Q4K
        | DType::Q5K
        | DType::Q6K
        | DType::Q8K => Some(t as c_int),
        DType::Q4_0T | DType::Q8_0T => None,
    }
}

#[inline]
fn supports_repack(t: DType, cols: usize) -> bool {
    let block = t.type_block() as usize;
    if block == 0 || cols == 0 || cols % block != 0 {
        return false;
    }
    matches!(
        t,
        DType::Q4_0 | DType::Q8_0 | DType::Q2K | DType::Q4K | DType::Q5K | DType::Q6K
    )
}

#[inline]
fn align_up(v: usize, align: usize) -> usize {
    (v + align - 1) & !(align - 1)
}

type WeightKey = (usize, usize, usize, u32);

#[derive(Clone, Copy)]
struct WeightEntry {
    tensor: *mut c_void,
    rows: usize,
    rows_padded: usize,
    cols: usize,
    repacked: bool,
}

#[derive(Clone, Copy)]
struct SendPtr(*mut c_void);
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}

#[derive(Clone, Copy)]
struct SendConstPtr(*const u8);
unsafe impl Send for SendConstPtr {}
unsafe impl Sync for SendConstPtr {}

pub struct GgmlBackend {
    api: &'static GgmlApi,
    backend: *mut c_void,
    repack_ctx: *mut c_void,
    repack_buf: *mut c_void,
    plain_ctx: *mut c_void,
    mmap_buf: *mut c_void,
    extra_bufs: Vec<*mut c_void>,
    weights: HashMap<WeightKey, WeightEntry, RandomState>,
    gmem: Vec<u8>,
    x_buf: *mut c_void,
    x_cap: usize,
    y_buf: *mut c_void,
    y_cap: usize,
    last_nthreads: usize,
    repack_active: bool,
}

unsafe impl Send for GgmlBackend {}

impl GgmlBackend {
    pub fn new(nthreads: usize) -> Option<Self> {
        let api = ggml_api()?;
        let backend = unsafe { (api.dev_init)(api.cpu_dev, ptr::null()) };
        if backend.is_null() {
            return None;
        }
        let nt = nthreads.max(1);
        if let Some(set_nt) = api.set_n_threads {
            unsafe { set_nt(backend, nt as c_int) };
        }
        Some(GgmlBackend {
            api,
            backend,
            repack_ctx: ptr::null_mut(),
            repack_buf: ptr::null_mut(),
            plain_ctx: ptr::null_mut(),
            mmap_buf: ptr::null_mut(),
            extra_bufs: Vec::new(),
            weights: HashMap::with_hasher(RandomState::with_seeds(11, 22, 33, 44)),
            gmem: vec![0u8; 128 * 1024],
            x_buf: ptr::null_mut(),
            x_cap: 0,
            y_buf: ptr::null_mut(),
            y_cap: 0,
            last_nthreads: nt,
            repack_active: false,
        })
    }

    pub fn is_repacked(&self) -> bool {
        self.repack_active
    }

    pub fn for_model(m: &Model, nthreads: usize) -> Option<Self> {
        let mut g = Self::new(nthreads)?;
        let api = g.api;
        let nt = nthreads.max(1);

        struct Spec {
            w: Tensor,
            cols: usize,
            rows: usize,
            row_bytes: usize,
            allow_repack: bool,
        }
        let mut specs: Vec<Spec> = Vec::with_capacity(512);
        let mut seen: HashMap<WeightKey, (), RandomState> =
            HashMap::with_hasher(RandomState::with_seeds(5, 6, 7, 8));

        let mut push_tensor = |mut w: Tensor, forced_cols: Option<usize>, allow_repack: bool| {
            if w.data.is_null() {
                return;
            }
            if let Some(c) = forced_cols {
                w.dims[0] = c as u64;
            }
            let cols = w.dims[0] as usize;
            let rows = w.dims[1] as usize;
            if cols == 0 || rows == 0 || to_ggml_type(w.type_).is_none() {
                return;
            }
            let block = w.type_.type_block() as usize;
            if block == 0 || cols % block != 0 {
                return;
            }
            let key: WeightKey = (w.data as usize, cols, rows, w.type_ as u32);
            if seen.contains_key(&key) {
                return;
            }
            seen.insert(key, ());
            let row_bytes = tensor_row_size(&w);
            specs.push(Spec {
                w,
                cols,
                rows,
                row_bytes,
                allow_repack,
            });
        };

        for l in &m.layers {
            push_tensor(*m.tensor(l.wq), None, true);
            push_tensor(*m.tensor(l.wk), None, true);
            push_tensor(*m.tensor(l.wv), None, true);
            push_tensor(*m.tensor(l.wo), None, true);
            if !l.is_moe {
                push_tensor(*m.tensor(l.gate), None, true);
                push_tensor(*m.tensor(l.up), None, true);
                let fc = if m.ffn_pad != m.ffn {
                    Some(m.ffn_pad as usize)
                } else {
                    None
                };
                push_tensor(*m.tensor(l.down), fc, true);
            } else {
                let mfc = if m.moe_ffn_pad != m.moe_ffn {
                    Some(m.moe_ffn_pad as usize)
                } else {
                    None
                };
                for &idx in &l.expert_gate {
                    push_tensor(*m.tensor(idx), None, true);
                }
                for &idx in &l.expert_up {
                    push_tensor(*m.tensor(idx), None, true);
                }
                for &idx in &l.expert_down {
                    push_tensor(*m.tensor(idx), mfc, true);
                }
            }
        }
        push_tensor(*m.tensor(m.lm_head), None, false);
        drop(push_tensor);

        let repack_env = std::env::var("NEXUS_GGML_REPACK").ok();
        let repack_bytes: usize = specs
            .iter()
            .filter(|s| s.allow_repack && supports_repack(s.w.type_, s.cols))
            .map(|s| align_up(s.rows, 8) * s.row_bytes)
            .sum();
        let want_repack = !api.repack_buft.is_null()
            && repack_bytes > 0
            && matches!(repack_env.as_deref().map(str::trim), Some("1"))
            && available_memory_bytes()
                .map(|avail| avail >= repack_bytes as u64 + 1536 * 1024 * 1024)
                .unwrap_or(false);

        if !want_repack {
            for l in &m.layers {
                if !l.is_moe {
                    continue;
                }
                let n_ex = l.expert_gate.len().min(l.expert_up.len());
                for ex in 0..n_ex {
                    let eg = *m.tensor(l.expert_gate[ex]);
                    let eu = *m.tensor(l.expert_up[ex]);
                    if eg.data.is_null()
                        || eu.data.is_null()
                        || eg.type_ != eu.type_
                        || eg.dims[0] != eu.dims[0]
                    {
                        continue;
                    }
                    let cols = eg.dims[0] as usize;
                    let r0 = eg.dims[1] as usize;
                    let r1 = eu.dims[1] as usize;
                    let block = eg.type_.type_block() as usize;
                    if cols == 0
                        || r0 == 0
                        || r1 == 0
                        || block == 0
                        || cols % block != 0
                        || to_ggml_type(eg.type_).is_none()
                        || (r0 % 4 == 0 && r0 + r1 > 8192)
                    {
                        continue;
                    }
                    let rb = tensor_row_size(&eg);
                    if (eu.data as usize) == (eg.data as usize).wrapping_add(r0 * rb) {
                        let rows = r0 + r1;
                        let key: WeightKey = (eg.data as usize, cols, rows, eg.type_ as u32);
                        if !seen.contains_key(&key) {
                            seen.insert(key, ());
                            let mut fused = eg;
                            fused.dims[1] = rows as u64;
                            specs.push(Spec {
                                w: fused,
                                cols,
                                rows,
                                row_bytes: rb,
                                allow_repack: false,
                            });
                        }
                    }
                }
            }
        }

        let mut n_repack = 0usize;
        let mut n_plain = 0usize;
        for s in &specs {
            if want_repack && s.allow_repack && supports_repack(s.w.type_, s.cols) {
                n_repack += 1;
            } else {
                n_plain += 1;
            }
        }

        let mmap_base = m.gguf.map.as_ptr() as usize;
        let mmap_len = m.gguf.map.len();
        let mmap_end = mmap_base + mmap_len;
        let in_mmap = |p: *const u8, len: usize| -> bool {
            let a = p as usize;
            a >= mmap_base && a.saturating_add(len) <= mmap_end && (a & 31) == 0
        };

        unsafe {
            if n_repack > 0 {
                g.repack_ctx = (api.init)(GgmlInitParams {
                    mem_size: (n_repack + 8) * 1024,
                    mem_buffer: ptr::null_mut(),
                    no_alloc: true,
                });
            }
            if n_plain > 0 {
                g.plain_ctx = (api.init)(GgmlInitParams {
                    mem_size: (n_plain + 8) * 1024,
                    mem_buffer: ptr::null_mut(),
                    no_alloc: true,
                });
                if (mmap_base & 31) == 0 && mmap_len > 0 {
                    g.mmap_buf = (api.cpu_buf_from_ptr)(mmap_base as *mut c_void, mmap_len);
                }
            }

            struct PackTask {
                tensor: SendPtr,
                src: SendConstPtr,
                rows: usize,
                rows_padded: usize,
                row_bytes: usize,
            }
            let mut pack_tasks: Vec<PackTask> = Vec::with_capacity(n_repack);

            for s in &specs {
                let gtype = to_ggml_type(s.w.type_).unwrap();
                let key: WeightKey = (s.w.data as usize, s.cols, s.rows, s.w.type_ as u32);
                if want_repack
                    && s.allow_repack
                    && supports_repack(s.w.type_, s.cols)
                    && !g.repack_ctx.is_null()
                {
                    let rows_padded = align_up(s.rows, 8);
                    let gt = (api.new_tensor_2d)(
                        g.repack_ctx,
                        gtype,
                        s.cols as i64,
                        rows_padded as i64,
                    );
                    if !gt.is_null() {
                        g.weights.insert(
                            key,
                            WeightEntry {
                                tensor: gt,
                                rows: s.rows,
                                rows_padded,
                                cols: s.cols,
                                repacked: true,
                            },
                        );
                        pack_tasks.push(PackTask {
                            tensor: SendPtr(gt),
                            src: SendConstPtr(s.w.data),
                            rows: s.rows,
                            rows_padded,
                            row_bytes: s.row_bytes,
                        });
                    }
                } else if !g.plain_ctx.is_null() {
                    let bytes = s.rows * s.row_bytes;
                    if !g.mmap_buf.is_null() && in_mmap(s.w.data, bytes) {
                        let gt = (api.new_tensor_2d)(
                            g.plain_ctx,
                            gtype,
                            s.cols as i64,
                            s.rows as i64,
                        );
                        if !gt.is_null()
                            && (api.tensor_alloc)(g.mmap_buf, gt, s.w.data as *mut c_void) == 0
                        {
                            g.weights.insert(
                                key,
                                WeightEntry {
                                    tensor: gt,
                                    rows: s.rows,
                                    rows_padded: s.rows,
                                    cols: s.cols,
                                    repacked: false,
                                },
                            );
                        }
                    }
                }
            }

            if !pack_tasks.is_empty() && !g.repack_ctx.is_null() {
                let t0 = time_now();
                g.repack_buf = (api.alloc_ctx_buft)(g.repack_ctx, api.repack_buft);
                if g.repack_buf.is_null() {
                    g.weights.retain(|_, v| !v.repacked);
                } else {
                    let workers = nt.min(pack_tasks.len()).max(1);
                    let tensor_set = api.tensor_set;
                    let ps = page_size().max(4096);
                    let lm_w = m.tensor(m.lm_head);
                    let lm_lo = lm_w.data as usize;
                    let lm_hi = lm_lo + (lm_w.dims[1] as usize) * tensor_row_size(lm_w);
                    let emb_w = m.tensor(m.embed);
                    let emb_lo = emb_w.data as usize;
                    let emb_hi = emb_lo + (emb_w.dims[1] as usize) * tensor_row_size(emb_w);
                    std::thread::scope(|scope| {
                        let chunk = (pack_tasks.len() + workers - 1) / workers;
                        for slice in pack_tasks.chunks(chunk) {
                            scope.spawn(move || {
                                let mut pad_tmp: Vec<u8> = Vec::new();
                                for task in slice {
                                    let orig_bytes = task.rows * task.row_bytes;
                                    let pad_bytes = task.rows_padded * task.row_bytes;
                                    if task.rows_padded == task.rows {
                                        tensor_set(
                                            task.tensor.0,
                                            task.src.0 as *const c_void,
                                            0,
                                            orig_bytes,
                                        );
                                    } else {
                                        if pad_tmp.len() < pad_bytes {
                                            pad_tmp.resize(pad_bytes, 0);
                                        }
                                        ptr::copy_nonoverlapping(
                                            task.src.0,
                                            pad_tmp.as_mut_ptr(),
                                            orig_bytes,
                                        );
                                        ptr::write_bytes(
                                            pad_tmp.as_mut_ptr().add(orig_bytes),
                                            0,
                                            pad_bytes - orig_bytes,
                                        );
                                        tensor_set(
                                            task.tensor.0,
                                            pad_tmp.as_ptr() as *const c_void,
                                            0,
                                            pad_bytes,
                                        );
                                    }
                                    #[cfg(target_os = "linux")]
                                    {
                                        let orig_lo = task.src.0 as usize;
                                        let orig_hi = orig_lo + orig_bytes;
                                        if orig_lo >= mmap_base && orig_hi <= mmap_end {
                                            let p_lo = align_up(orig_lo, ps);
                                            let p_hi = orig_hi & !(ps - 1);
                                            if p_hi > p_lo
                                                && !(p_lo < lm_hi && p_hi > lm_lo)
                                                && !(p_lo < emb_hi && p_hi > emb_lo)
                                            {
                                                let _ = libc::madvise(
                                                    p_lo as *mut c_void,
                                                    p_hi - p_lo,
                                                    libc::MADV_DONTNEED,
                                                );
                                            }
                                        }
                                    }
                                }
                            });
                        }
                    });
                    g.repack_active = true;

                    #[cfg(target_os = "linux")]
                    {
                        if lm_lo >= mmap_base && lm_hi <= mmap_end && lm_hi > lm_lo {
                            let p_lo = lm_lo & !(ps - 1);
                            let p_len = align_up(lm_hi, ps).min(mmap_end) - p_lo;
                            let _ = libc::madvise(
                                p_lo as *mut c_void,
                                p_len,
                                libc::MADV_WILLNEED,
                            );
                        }
                    }

                    let dt = time_now() - t0;
                    crate::log_info!(
                        "ggml backend active: {} | repack=CPU_REPACK ({}/{} tensors, {:.0} MiB in {:.2}s)",
                        api.desc,
                        pack_tasks.len(),
                        g.weights.len(),
                        repack_bytes as f64 / (1024.0 * 1024.0),
                        dt
                    );
                }
            }
            if !g.repack_active {
                crate::log_info!(
                    "ggml backend active: {} | repack=off ({} zero-copy tensors)",
                    api.desc,
                    g.weights.len()
                );
            }
        }

        Some(g)
    }

    #[inline]
    unsafe fn sync_threads(&mut self, pool: &Option<Pool>) {
        let nt = pool.as_ref().map(|p| p.active_threads()).unwrap_or(1).max(1);
        if nt != self.last_nthreads {
            if let Some(set_nt) = self.api.set_n_threads {
                set_nt(self.backend, nt as c_int);
            }
            self.last_nthreads = nt;
        }
    }

    #[inline]
    unsafe fn ensure_x_buf(&mut self, bytes: usize) -> *mut u8 {
        if bytes == 0 {
            return ptr::null_mut();
        }
        if bytes > self.x_cap {
            if !self.x_buf.is_null() {
                (self.api.buf_free)(self.x_buf);
            }
            let new_cap = align_up(bytes.max(bytes * 3 / 2), 4096);
            self.x_buf = (self.api.buft_alloc_buf)(self.api.cpu_buft, new_cap);
            self.x_cap = if self.x_buf.is_null() { 0 } else { new_cap };
        }
        if self.x_buf.is_null() {
            ptr::null_mut()
        } else {
            (self.api.buf_get_base)(self.x_buf) as *mut u8
        }
    }

    #[inline]
    unsafe fn ensure_y_buf(&mut self, bytes: usize) -> *mut u8 {
        if bytes == 0 {
            return ptr::null_mut();
        }
        if bytes > self.y_cap {
            if !self.y_buf.is_null() {
                (self.api.buf_free)(self.y_buf);
            }
            let new_cap = align_up(bytes.max(bytes * 3 / 2), 4096);
            self.y_buf = (self.api.buft_alloc_buf)(self.api.cpu_buft, new_cap);
            self.y_cap = if self.y_buf.is_null() { 0 } else { new_cap };
        }
        if self.y_buf.is_null() {
            ptr::null_mut()
        } else {
            (self.api.buf_get_base)(self.y_buf) as *mut u8
        }
    }

    unsafe fn lookup_or_register(&mut self, w: &Tensor) -> Option<WeightEntry> {
        let cols = w.dims[0] as usize;
        let rows = w.dims[1] as usize;
        let key: WeightKey = (w.data as usize, cols, rows, w.type_ as u32);
        if let Some(&e) = self.weights.get(&key) {
            return Some(e);
        }
        let gtype = to_ggml_type(w.type_)?;
        let block = w.type_.type_block() as usize;
        if cols == 0 || rows == 0 || block == 0 || cols % block != 0 || w.data.is_null() {
            return None;
        }
        if self.plain_ctx.is_null() {
            self.plain_ctx = (self.api.init)(GgmlInitParams {
                mem_size: 256 * 1024,
                mem_buffer: ptr::null_mut(),
                no_alloc: true,
            });
            if self.plain_ctx.is_null() {
                return None;
            }
        }
        let row_bytes = tensor_row_size(w);
        let bytes = rows * row_bytes;
        let gt = (self.api.new_tensor_2d)(self.plain_ctx, gtype, cols as i64, rows as i64);
        if gt.is_null() {
            return None;
        }
        let buf = if (w.data as usize) & 31 == 0 {
            let b = (self.api.cpu_buf_from_ptr)(w.data as *mut c_void, bytes);
            if b.is_null() || (self.api.tensor_alloc)(b, gt, w.data as *mut c_void) != 0 {
                if !b.is_null() {
                    (self.api.buf_free)(b);
                }
                return None;
            }
            b
        } else {
            let b = (self.api.buft_alloc_buf)(self.api.cpu_buft, align_up(bytes, 64));
            if b.is_null() {
                return None;
            }
            let base = (self.api.buf_get_base)(b);
            if (self.api.tensor_alloc)(b, gt, base) != 0 {
                (self.api.buf_free)(b);
                return None;
            }
            (self.api.tensor_set)(gt, w.data as *const c_void, 0, bytes);
            b
        };
        self.extra_bufs.push(buf);
        let entry = WeightEntry {
            tensor: gt,
            rows,
            rows_padded: rows,
            cols,
            repacked: false,
        };
        self.weights.insert(key, entry);
        Some(entry)
    }

    pub unsafe fn matmul_impl(
        &mut self,
        w: &Tensor,
        x: *const f32,
        native_cols: usize,
        bias: *const f32,
        n_tokens: usize,
        y: *mut f32,
        accumulate: bool,
        pool: &Option<Pool>,
    ) -> bool {
        if n_tokens == 0 {
            return true;
        }
        let job = [MatmulJob {
            w: *w,
            x,
            n_tokens,
            y,
            bias,
        }];
        self.matmul_batch_impl(&job, Some(native_cols), accumulate, pool)
    }

    pub unsafe fn matmul_batch_impl(
        &mut self,
        jobs: &[MatmulJob],
        forced_native_cols: Option<usize>,
        accumulate: bool,
        pool: &Option<Pool>,
    ) -> bool {
        if jobs.is_empty() {
            return true;
        }
        let mut entries: SmallVec<[WeightEntry; 16]> = SmallVec::with_capacity(jobs.len());
        for j in jobs {
            if j.n_tokens == 0 {
                return false;
            }
            match self.lookup_or_register(&j.w) {
                Some(e) => entries.push(e),
                None => return false,
            }
        }

        self.sync_threads(pool);

        #[derive(Clone, Copy)]
        struct XPlan {
            src: *const f32,
            native_cols: usize,
            cols: usize,
            n_tokens: usize,
            direct: bool,
            scratch_off: usize,
        }
        struct NodePlan {
            entry: WeightEntry,
            x_idx: usize,
            n_tokens: usize,
            j0: usize,
            j1: Option<usize>,
            y_direct: bool,
            y_scratch_off: usize,
        }

        let mut x_plans: SmallVec<[XPlan; 16]> = SmallVec::new();
        let mut x_scratch_bytes = 0usize;
        let mut nodes: SmallVec<[NodePlan; 16]> = SmallVec::with_capacity(jobs.len());
        let mut y_scratch_bytes = 0usize;

        let mut plan_x = |src: *const f32, native_cols: usize, cols: usize, n_tokens: usize| -> usize {
            if let Some(pos) = x_plans.iter().position(|p| {
                p.src == src
                    && p.native_cols == native_cols
                    && p.cols == cols
                    && p.n_tokens == n_tokens
            }) {
                return pos;
            }
            let direct = ((src as usize) & 31 == 0) && native_cols == cols;
            let off = if direct {
                0
            } else {
                let o = align_up(x_scratch_bytes, 64);
                x_scratch_bytes = o + n_tokens * cols * std::mem::size_of::<f32>();
                o
            };
            let idx = x_plans.len();
            x_plans.push(XPlan {
                src,
                native_cols,
                cols,
                n_tokens,
                direct,
                scratch_off: off,
            });
            idx
        };

        let mut i = 0usize;
        while i < jobs.len() {
            let j = &jobs[i];
            let e = entries[i];
            let native_cols = forced_native_cols.unwrap_or(e.cols);
            let x_idx = plan_x(j.x, native_cols, e.cols, j.n_tokens);

            let mut fused_entry: Option<WeightEntry> = None;
            if !accumulate && i + 1 < jobs.len() {
                let j2 = &jobs[i + 1];
                let e2 = entries[i + 1];
                if !e.repacked
                    && !e2.repacked
                    && j.x == j2.x
                    && j.n_tokens == j2.n_tokens
                    && j.w.type_ == j2.w.type_
                    && e.cols == e2.cols
                    && (e.rows % 4 != 0 || e.rows + e2.rows <= 8192)
                {
                    let rb = tensor_row_size(&j.w);
                    if (j2.w.data as usize) == (j.w.data as usize).wrapping_add(e.rows * rb) {
                        let mut fw = j.w;
                        fw.dims[1] = (e.rows + e2.rows) as u64;
                        fused_entry = self.lookup_or_register(&fw);
                    }
                }
            }

            if let Some(fe) = fused_entry {
                let j2 = &jobs[i + 1];
                let y_direct = j.n_tokens == 1
                    && ((j.y as usize) & 31 == 0)
                    && (j2.y as usize) == (j.y as usize).wrapping_add(e.rows * std::mem::size_of::<f32>());
                let y_off = if y_direct {
                    0
                } else {
                    let o = align_up(y_scratch_bytes, 64);
                    y_scratch_bytes = o + j.n_tokens * fe.rows_padded * std::mem::size_of::<f32>();
                    o
                };
                nodes.push(NodePlan {
                    entry: fe,
                    x_idx,
                    n_tokens: j.n_tokens,
                    j0: i,
                    j1: Some(i + 1),
                    y_direct,
                    y_scratch_off: y_off,
                });
                i += 2;
            } else {
                let y_direct = ((j.y as usize) & 31 == 0) && e.rows_padded == e.rows && !accumulate;
                let y_off = if y_direct {
                    0
                } else {
                    let o = align_up(y_scratch_bytes, 64);
                    y_scratch_bytes = o + j.n_tokens * e.rows_padded * std::mem::size_of::<f32>();
                    o
                };
                nodes.push(NodePlan {
                    entry: e,
                    x_idx,
                    n_tokens: j.n_tokens,
                    j0: i,
                    j1: None,
                    y_direct,
                    y_scratch_off: y_off,
                });
                i += 1;
            }
        }

        let x_scratch_base = self.ensure_x_buf(x_scratch_bytes);
        if x_scratch_bytes > 0 && x_scratch_base.is_null() {
            return false;
        }
        let y_scratch_base = self.ensure_y_buf(y_scratch_bytes);
        if y_scratch_bytes > 0 && y_scratch_base.is_null() {
            return false;
        }

        for xp in &x_plans {
            if !xp.direct {
                let dst = x_scratch_base.add(xp.scratch_off) as *mut f32;
                if xp.native_cols == xp.cols {
                    ptr::copy_nonoverlapping(xp.src, dst, xp.n_tokens * xp.cols);
                } else {
                    let pad = xp.cols - xp.native_cols;
                    for t in 0..xp.n_tokens {
                        let d = dst.add(t * xp.cols);
                        ptr::copy_nonoverlapping(xp.src.add(t * xp.native_cols), d, xp.native_cols);
                        ptr::write_bytes(d.add(xp.native_cols), 0, pad);
                    }
                }
            }
        }

        let api = self.api;
        let ctx = (api.init)(GgmlInitParams {
            mem_size: self.gmem.len(),
            mem_buffer: self.gmem.as_mut_ptr() as *mut c_void,
            no_alloc: true,
        });
        if ctx.is_null() {
            return false;
        }

        let mut temp_bufs: SmallVec<[*mut c_void; 16]> = SmallVec::new();
        let mut x_tensors: SmallVec<[*mut c_void; 16]> = SmallVec::with_capacity(x_plans.len());
        let mut ok = true;

        for xp in &x_plans {
            let xt = (api.new_tensor_2d)(ctx, DType::F32 as c_int, xp.cols as i64, xp.n_tokens as i64);
            if xt.is_null() {
                ok = false;
                break;
            }
            if xp.direct {
                let bytes = xp.n_tokens * xp.cols * std::mem::size_of::<f32>();
                let b = (api.cpu_buf_from_ptr)(xp.src as *mut c_void, bytes);
                if b.is_null() || (api.tensor_alloc)(b, xt, xp.src as *mut c_void) != 0 {
                    if !b.is_null() {
                        (api.buf_free)(b);
                    }
                    ok = false;
                    break;
                }
                temp_bufs.push(b);
            } else {
                let addr = x_scratch_base.add(xp.scratch_off) as *mut c_void;
                if (api.tensor_alloc)(self.x_buf, xt, addr) != 0 {
                    ok = false;
                    break;
                }
            }
            x_tensors.push(xt);
        }

        if ok {
            let max_nodes = (nodes.len() * 4 + 8).max(32);
            let gf = match api.new_graph_custom {
                Some(f) => f(ctx, max_nodes, false),
                None => (api.new_graph)(ctx),
            };
            if gf.is_null() {
                ok = false;
            } else {
                for node in &nodes {
                    let e = node.entry;
                    let xt = x_tensors[node.x_idx];
                    let yt = (api.mul_mat)(ctx, e.tensor, xt);
                    if yt.is_null() {
                        ok = false;
                        break;
                    }
                    if node.y_direct {
                        let y_ptr = jobs[node.j0].y;
                        let bytes = node.n_tokens * e.rows * std::mem::size_of::<f32>();
                        let b = (api.cpu_buf_from_ptr)(y_ptr as *mut c_void, bytes);
                        if b.is_null() || (api.tensor_alloc)(b, yt, y_ptr as *mut c_void) != 0 {
                            if !b.is_null() {
                                (api.buf_free)(b);
                            }
                            ok = false;
                            break;
                        }
                        temp_bufs.push(b);
                    } else {
                        let addr = y_scratch_base.add(node.y_scratch_off) as *mut c_void;
                        if (api.tensor_alloc)(self.y_buf, yt, addr) != 0 {
                            ok = false;
                            break;
                        }
                    }
                    (api.build_fwd)(gf, yt);
                }

                if ok {
                    let rc = (api.graph_compute)(self.backend, gf);
                    if rc != 0 {
                        ok = false;
                    }
                }
            }
        }

        for b in temp_bufs {
            (api.buf_free)(b);
        }
        (api.free)(ctx);

        if !ok {
            return false;
        }

        for node in &nodes {
            if let Some(j1_idx) = node.j1 {
                let j0 = &jobs[node.j0];
                let j1 = &jobs[j1_idx];
                let r0 = entries[node.j0].rows;
                let r1 = entries[j1_idx].rows;
                let rtot = r0 + r1;
                if !node.y_direct {
                    let src = y_scratch_base.add(node.y_scratch_off) as *const f32;
                    for t in 0..node.n_tokens {
                        let row = src.add(t * rtot);
                        ptr::copy_nonoverlapping(row, j0.y.add(t * r0), r0);
                        ptr::copy_nonoverlapping(row.add(r0), j1.y.add(t * r1), r1);
                    }
                }
                if !j0.bias.is_null() {
                    for t in 0..node.n_tokens {
                        kernels::vec_add(j0.y.add(t * r0), j0.bias, r0);
                    }
                }
                if !j1.bias.is_null() {
                    for t in 0..node.n_tokens {
                        kernels::vec_add(j1.y.add(t * r1), j1.bias, r1);
                    }
                }
            } else {
                let j = &jobs[node.j0];
                let e = node.entry;
                if !node.y_direct {
                    let src = y_scratch_base.add(node.y_scratch_off) as *const f32;
                    if accumulate {
                        for t in 0..j.n_tokens {
                            kernels::vec_add(
                                j.y.add(t * e.rows),
                                src.add(t * e.rows_padded),
                                e.rows,
                            );
                        }
                    } else if e.rows_padded == e.rows {
                        ptr::copy_nonoverlapping(src, j.y, j.n_tokens * e.rows);
                    } else {
                        for t in 0..j.n_tokens {
                            ptr::copy_nonoverlapping(
                                src.add(t * e.rows_padded),
                                j.y.add(t * e.rows),
                                e.rows,
                            );
                        }
                    }
                }
                if !j.bias.is_null() {
                    for t in 0..j.n_tokens {
                        kernels::vec_add(j.y.add(t * e.rows), j.bias, e.rows);
                    }
                }
            }
        }

        let _ = api.nbytes;
        true
    }
}

impl Drop for GgmlBackend {
    fn drop(&mut self) {
        unsafe {
            let api = self.api;
            if !self.x_buf.is_null() {
                (api.buf_free)(self.x_buf);
            }
            if !self.y_buf.is_null() {
                (api.buf_free)(self.y_buf);
            }
            if !self.repack_buf.is_null() {
                (api.buf_free)(self.repack_buf);
            }
            if !self.mmap_buf.is_null() {
                (api.buf_free)(self.mmap_buf);
            }
            for b in self.extra_bufs.drain(..) {
                if !b.is_null() {
                    (api.buf_free)(b);
                }
            }
            if !self.repack_ctx.is_null() {
                (api.free)(self.repack_ctx);
            }
            if !self.plain_ctx.is_null() {
                (api.free)(self.plain_ctx);
            }
            if !self.backend.is_null() {
                (api.backend_free)(self.backend);
            }
        }
    }
}
