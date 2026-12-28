use crate::error::NxError;
use memmap2::{Advice, MmapOptions};
use std::fs::File;
use std::sync::OnceLock;
use std::time::Instant;

pub struct Mmap {
    map: memmap2::Mmap,
}

impl Mmap {
    pub fn open(path: &str) -> Result<Mmap, NxError> {
        let file = File::open(path).map_err(|e| NxError::io(format!("open {}: {}", path, e)))?;
        let len = file
            .metadata()
            .map_err(|_| NxError::io(format!("fstat {} failed", path)))?
            .len() as usize;
        if len == 0 {
            return Err(NxError::io(format!("fstat {} failed", path)));
        }
        let map = unsafe { MmapOptions::new().len(len).map(&file) }
            .map_err(|e| NxError::io(format!("mmap {} failed: {}", path, e)))?;

        let mobile = mobile_profile();
        #[cfg(target_os = "linux")]
        if std::env::var_os("NEXUS_NO_HUGEPAGE").is_none() && !mobile {
            let _ = map.advise(Advice::HugePage);
        }

        let no_mlock = std::env::var_os("NEXUS_NO_MLOCK").is_some();
        let force_mlock = std::env::var_os("NEXUS_MLOCK").is_some();
        // On Android/Termux a 2 GiB mlock pins pages the LMK cannot reclaim and
        // is a common cause of kill/swap thrash. File-backed weights are already
        // reclaimable, so leave them out of mlock unless the user asks for it.
        let mlock_blocked = mobile && !force_mlock;
        if !no_mlock && !mlock_blocked {
            let len = map.len() as u64;
            let rlim = mlock_limit_bytes();
            let avail = available_memory_bytes();
            let fits_rlim = len <= rlim;
            let fits_ram = avail.map(|a| len + MLOCK_RESERVE <= a).unwrap_or(true);
            if force_mlock || (fits_rlim && fits_ram) {
                if map.lock().is_ok() {
                    crate::log_info!(
                        "mlocked {:.0} MiB of weights (limit {:.0} MiB, avail {})",
                        len as f64 / (1024.0 * 1024.0),
                        rlim as f64 / (1024.0 * 1024.0),
                        avail.map(|a| format!("{:.0} MiB", a as f64 / (1024.0 * 1024.0)))
                            .unwrap_or_else(|| "unknown".into())
                    );
                } else {
                    crate::log_info!(
                        "mlock failed for {:.0} MiB (limit {:.0} MiB); weights stay in page cache",
                        len as f64 / (1024.0 * 1024.0),
                        rlim as f64 / (1024.0 * 1024.0)
                    );
                }
            } else {
                crate::log_info!(
                    "mlock skipped: {:.0} MiB weights, limit {:.0} MiB, avail {} (raise `ulimit -l` to pin)",
                    len as f64 / (1024.0 * 1024.0),
                    rlim as f64 / (1024.0 * 1024.0),
                    avail.map(|a| format!("{:.0} MiB", a as f64 / (1024.0 * 1024.0)))
                        .unwrap_or_else(|| "unknown".into())
                );
            }
        } else if mlock_blocked {
            crate::log_info!(
                "mlock skipped on mobile profile (set NEXUS_MLOCK=1 to pin weights)"
            );
        }
        Ok(Mmap { map })
    }

    pub fn populate_read(&self) -> bool {
        #[cfg(target_os = "linux")]
        {
            self.map.advise(Advice::PopulateRead).is_ok()
        }
        #[cfg(not(target_os = "linux"))]
        {
            false
        }
    }

    pub fn will_need(&self) {
        let _ = self.map.advise(Advice::WillNeed);
    }

    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.map.as_ptr()
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.map.len()
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.map.is_empty()
    }
}

const MLOCK_RESERVE: u64 = 512 * 1024 * 1024;

fn mlock_limit_bytes() -> u64 {
    #[cfg(target_os = "linux")]
    {
        let mut rl: libc::rlimit = unsafe { std::mem::zeroed() };
        let rc = unsafe { libc::getrlimit(libc::RLIMIT_MEMLOCK, &mut rl) };
        if rc == 0 {
            if rl.rlim_cur == libc::RLIM_INFINITY {
                return u64::MAX;
            }
            return rl.rlim_cur as u64;
        }
    }
    u64::MAX
}

pub fn available_memory_bytes() -> Option<u64> {
    let s = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in s.lines() {
        if let Some(rest) = line.strip_prefix("MemAvailable:") {
            let kb: u64 = rest.trim().split_whitespace().next()?.parse().ok()?;
            return Some(kb * 1024);
        }
    }
    None
}

pub fn total_memory_bytes() -> Option<u64> {
    let s = std::fs::read_to_string("/proc/meminfo").ok()?;
    for line in s.lines() {
        if let Some(rest) = line.strip_prefix("MemTotal:") {
            let kb: u64 = rest.trim().split_whitespace().next()?.parse().ok()?;
            return Some(kb * 1024);
        }
    }
    None
}

pub fn mobile_profile() -> bool {
    static MOBILE: OnceLock<bool> = OnceLock::new();
    *MOBILE.get_or_init(|| {
        if let Ok(v) = std::env::var("NEXUS_MOBILE") {
            match v.trim().to_ascii_lowercase().as_str() {
                "1" | "true" | "yes" | "on" => return true,
                "0" | "false" | "no" | "off" => return false,
                _ => {}
            }
        }
        if cfg!(target_os = "android") {
            return true;
        }
        if std::env::var_os("TERMUX_VERSION").is_some() {
            return true;
        }
        if let Ok(p) = std::env::var("PREFIX") {
            if p.contains("com.termux") {
                return true;
            }
        }
        std::path::Path::new("/system/build.prop").exists()
    })
}

pub fn big_cpu_ids() -> Vec<usize> {
    let ncpu = logical_cores().max(1) as usize;
    #[cfg(target_os = "linux")]
    {
        let mut caps: Vec<Option<u64>> = Vec::with_capacity(ncpu);
        let mut any = false;
        for cpu in 0..ncpu {
            let parsed = std::fs::read_to_string(format!(
                "/sys/devices/system/cpu/cpu{}/cpu_capacity",
                cpu
            ))
            .ok()
            .and_then(|s| s.trim().parse::<u64>().ok())
            .or_else(|| {
                std::fs::read_to_string(format!(
                    "/sys/devices/system/cpu/cpu{}/cpufreq/scaling_max_freq",
                    cpu
                ))
                .ok()
                .and_then(|s| s.trim().parse::<u64>().ok())
            });
            any |= parsed.is_some();
            caps.push(parsed);
        }
        if any {
            let max_cap = caps.iter().flatten().copied().max().unwrap_or(0);
            let rel_cut = max_cap * 3 / 5;
            let big: Vec<usize> = caps
                .iter()
                .enumerate()
                .filter(|(_, c)| c.map(|v| v >= rel_cut).unwrap_or(false))
                .map(|(i, _)| i)
                .collect();
            let uniform = caps.iter().all(|c| c.is_some())
                && caps.iter().flatten().all(|v| *v == max_cap);
            if !big.is_empty() && !uniform {
                return big;
            }
        }
    }
    (0..physical_cores().max(1) as usize).collect()
}

pub fn big_cores() -> usize {
    big_cpu_ids().len().max(1)
}

pub fn page_size() -> usize {
    let ps = unsafe { libc::sysconf(libc::_SC_PAGESIZE) };
    if ps > 0 {
        ps as usize
    } else {
        4096
    }
}

static T0: OnceLock<Instant> = OnceLock::new();

pub fn time_now() -> f64 {
    let t0 = T0.get_or_init(Instant::now);
    t0.elapsed().as_secs_f64()
}

#[derive(Clone, Debug, Default)]
pub struct CpuInfo {
    pub brand: String,
    pub logical_cores: i32,
    pub sse42: bool,
    pub avx: bool,
    pub avx2: bool,
    pub avx512f: bool,
    pub fma: bool,
    pub neon: bool,
}

pub fn physical_cores() -> i32 {
    let n = num_cpus::get_physical();
    if n == 0 {
        1
    } else {
        n as i32
    }
}

pub fn logical_cores() -> i32 {
    let n = num_cpus::get();
    if n == 0 {
        1
    } else {
        n as i32
    }
}

pub fn cpu_detect() -> CpuInfo {
    let mut info = CpuInfo::default();
    info.logical_cores = logical_cores();
    if let Ok(s) = std::fs::read_to_string("/proc/cpuinfo") {
        for line in s.lines() {
            if let Some(rest) = line.strip_prefix("model name") {
                if let Some((_, v)) = rest.split_once(':') {
                    info.brand = v.trim().to_string();
                }
                break;
            }
        }
    }
    if info.brand.is_empty() {
        info.brand = "unknown CPU".to_string();
    }
    #[cfg(any(target_arch = "x86_64", target_arch = "x86"))]
    {
        info.sse42 = std::arch::is_x86_feature_detected!("sse4.2");
        info.avx = std::arch::is_x86_feature_detected!("avx");
        info.avx2 = std::arch::is_x86_feature_detected!("avx2");
        info.avx512f = std::arch::is_x86_feature_detected!("avx512f");
        info.fma = std::arch::is_x86_feature_detected!("fma");
    }
    #[cfg(target_arch = "aarch64")]
    {
        info.neon = true;
    }
    info
}

pub fn cpu_print(info: &CpuInfo) {
    crate::log_info!(
        "cpu: {} | cores={} | sse4.2={} avx={} avx2={} avx512f={} fma={} neon={}",
        info.brand,
        info.logical_cores,
        info.sse42 as i32,
        info.avx as i32,
        info.avx2 as i32,
        info.avx512f as i32,
        info.fma as i32,
        info.neon as i32
    );
}

pub fn minor_faults() -> u64 {
    let mut ru: libc::rusage = unsafe { std::mem::zeroed() };
    let rc = unsafe { libc::getrusage(libc::RUSAGE_SELF, &mut ru) };
    if rc != 0 {
        return 0;
    }
    ru.ru_minflt.max(0) as u64
}

pub fn basename(path: &str) -> &str {
    match path.rfind('/') {
        Some(i) => &path[i + 1..],
        None => path,
    }
}

pub unsafe fn prefault(data: *const u8, size: usize) {
    let page = page_size();
    let mut off = 0;
    while off < size {
        std::ptr::read_volatile(data.add(off));
        off += page;
    }
}

pub fn physical_cpu_ids() -> Vec<usize> {
    let ncpu = logical_cores().max(1) as usize;
    #[cfg(target_os = "linux")]
    {
        let mut seen_cores: Vec<(usize, usize)> = Vec::with_capacity(ncpu);
        let mut primary: Vec<usize> = Vec::with_capacity(ncpu);
        let mut siblings: Vec<usize> = Vec::with_capacity(ncpu);
        for cpu in 0..ncpu {
            let pkg = std::fs::read_to_string(format!(
                "/sys/devices/system/cpu/cpu{}/topology/physical_package_id",
                cpu
            ))
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(0);
            let core = std::fs::read_to_string(format!(
                "/sys/devices/system/cpu/cpu{}/topology/core_id",
                cpu
            ))
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok());
            if let Some(cid) = core {
                let key = (pkg, cid);
                if seen_cores.contains(&key) {
                    siblings.push(cpu);
                } else {
                    seen_cores.push(key);
                    primary.push(cpu);
                }
            } else {
                primary.push(cpu);
            }
        }
        if !primary.is_empty() {
            primary.extend(siblings);
            return primary;
        }
    }
    (0..ncpu).collect()
}

pub fn pin_thread_to_cpu(cpu: usize) {
    #[cfg(target_os = "linux")]
    {
        let ncpu = logical_cores().max(1) as usize;
        let mut set: libc::cpu_set_t = unsafe { std::mem::zeroed() };
        unsafe {
            libc::CPU_ZERO(&mut set);
            libc::CPU_SET(cpu % ncpu, &mut set);
            libc::sched_setaffinity(0, std::mem::size_of::<libc::cpu_set_t>(), &set);
        }
    }
    #[cfg(not(target_os = "linux"))]
    {
        let _ = cpu;
    }
}
