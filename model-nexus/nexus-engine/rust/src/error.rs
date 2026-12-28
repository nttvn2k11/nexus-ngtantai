use std::sync::atomic::{AtomicU8, Ordering};

pub const NX_VERSION: &str = "0.1.0";
pub const NX_NAME: &str = "NEXUS";
pub const NX_GGUF_MAGIC: u32 = 0x46554747;
pub const NX_MAX_DIMS: usize = 8;
pub const NX_MAX_LAYERS: usize = 256;
pub const NX_MAX_EXPERTS: usize = 32;

pub const NX_OK: i32 = 0;
pub const NX_ERR: i32 = -1;
pub const NX_ERR_INVAL: i32 = -2;
pub const NX_ERR_NOMEM: i32 = -3;
pub const NX_ERR_IO: i32 = -4;
pub const NX_ERR_FORMAT: i32 = -5;
pub const NX_ERR_UNSUPPORTED: i32 = -6;

#[inline]
pub fn nx_min(a: usize, b: usize) -> usize {
    if a < b {
        a
    } else {
        b
    }
}
#[inline]
pub fn nx_min_i(a: i32, b: i32) -> i32 {
    if a < b {
        a
    } else {
        b
    }
}
#[inline]
pub fn nx_max_i(a: i32, b: i32) -> i32 {
    if a > b {
        a
    } else {
        b
    }
}

#[derive(Debug, Clone)]
pub struct NxError {
    pub code: i32,
    pub msg: String,
}

impl NxError {
    pub fn new(code: i32, msg: impl Into<String>) -> NxError {
        NxError {
            code,
            msg: msg.into(),
        }
    }
    pub fn format(msg: impl Into<String>) -> NxError {
        NxError::new(NX_ERR_FORMAT, msg)
    }
    pub fn inval(msg: impl Into<String>) -> NxError {
        NxError::new(NX_ERR_INVAL, msg)
    }
    pub fn nomem(msg: impl Into<String>) -> NxError {
        NxError::new(NX_ERR_NOMEM, msg)
    }
    pub fn io(msg: impl Into<String>) -> NxError {
        NxError::new(NX_ERR_IO, msg)
    }
}

pub type NxResult<T> = Result<T, NxError>;

#[derive(Copy, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum LogLevel {
    Debug = 0,
    Info = 1,
    Warn = 2,
    Error = 3,
}

impl LogLevel {
    fn name(self) -> &'static str {
        match self {
            LogLevel::Debug => "DEBUG",
            LogLevel::Info => "INFO",
            LogLevel::Warn => "WARN",
            LogLevel::Error => "ERROR",
        }
    }
    fn from_usize(v: usize) -> LogLevel {
        match v {
            0 => LogLevel::Debug,
            1 => LogLevel::Info,
            2 => LogLevel::Warn,
            _ => LogLevel::Error,
        }
    }
}

static LOG_LEVEL: AtomicU8 = AtomicU8::new(LogLevel::Info as u8);

pub fn log_set_level(level: LogLevel) {
    LOG_LEVEL.store(level as u8, Ordering::Relaxed);
}

pub fn log_get_level() -> LogLevel {
    LogLevel::from_usize(LOG_LEVEL.load(Ordering::Relaxed) as usize)
}

pub fn log(level: LogLevel, msg: &str) {
    if (level as u8) < LOG_LEVEL.load(Ordering::Relaxed) {
        return;
    }
    eprintln!("[nexus {}] {}", level.name(), msg);
}

#[macro_export]
macro_rules! log_debug {
    ($($arg:tt)*) => { $crate::error::log($crate::error::LogLevel::Debug, &format!($($arg)*)) };
}
#[macro_export]
macro_rules! log_info {
    ($($arg:tt)*) => { $crate::error::log($crate::error::LogLevel::Info, &format!($($arg)*)) };
}
#[macro_export]
macro_rules! log_warn {
    ($($arg:tt)*) => { $crate::error::log($crate::error::LogLevel::Warn, &format!($($arg)*)) };
}
#[macro_export]
macro_rules! log_error {
    ($($arg:tt)*) => { $crate::error::log($crate::error::LogLevel::Error, &format!($($arg)*)) };
}
