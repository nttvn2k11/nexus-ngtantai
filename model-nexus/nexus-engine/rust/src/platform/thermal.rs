use crate::platform::{time_now, Pool};
use std::time::Duration;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ThermalMode {
    Off,
    Auto,
    Cool,
    Quiet,
}

impl Default for ThermalMode {
    fn default() -> Self {
        ThermalMode::Auto
    }
}

impl ThermalMode {
    pub fn parse(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "off" | "0" | "none" | "max" => Some(ThermalMode::Off),
            "auto" | "balanced" | "default" => Some(ThermalMode::Auto),
            "cool" | "eco" | "1" => Some(ThermalMode::Cool),
            "quiet" | "silent" | "ultra-cool" => Some(ThermalMode::Quiet),
            _ => None,
        }
    }

    pub fn as_str(self) -> &'static str {
        match self {
            ThermalMode::Off => "off",
            ThermalMode::Auto => "auto",
            ThermalMode::Cool => "cool",
            ThermalMode::Quiet => "quiet",
        }
    }
}

struct ThermalSensor {
    #[cfg(target_os = "linux")]
    file: Option<std::fs::File>,
    name: &'static str,
}

impl ThermalSensor {
    fn open() -> Self {
        #[cfg(target_os = "linux")]
        {
            if let Some((f, name)) = discover_linux_sensor() {
                return ThermalSensor {
                    file: Some(f),
                    name,
                };
            }
            ThermalSensor {
                file: None,
                name: "none",
            }
        }
        #[cfg(not(target_os = "linux"))]
        {
            ThermalSensor { name: "none" }
        }
    }

    #[inline]
    fn available(&self) -> bool {
        #[cfg(target_os = "linux")]
        {
            self.file.is_some()
        }
        #[cfg(not(target_os = "linux"))]
        {
            false
        }
    }

    #[inline]
    fn name(&self) -> &'static str {
        self.name
    }

    fn read_c(&self) -> Option<f32> {
        #[cfg(target_os = "linux")]
        {
            use std::os::unix::io::AsRawFd;
            let f = self.file.as_ref()?;
            let mut buf = [0u8; 32];
            let n = unsafe {
                libc::pread(
                    f.as_raw_fd(),
                    buf.as_mut_ptr() as *mut libc::c_void,
                    buf.len(),
                    0,
                )
            };
            if n <= 0 {
                return None;
            }
            parse_millidegrees(&buf[..n as usize])
        }
        #[cfg(not(target_os = "linux"))]
        {
            None
        }
    }
}

#[inline]
fn parse_millidegrees(raw: &[u8]) -> Option<f32> {
    let s = std::str::from_utf8(raw).ok()?.trim();
    let v: i64 = s.parse().ok()?;
    if v <= 0 || v > 200_000 {
        return None;
    }
    Some(v as f32 * 0.001)
}

#[cfg(target_os = "linux")]
fn discover_linux_sensor() -> Option<(std::fs::File, &'static str)> {
    let mut best: Option<(u8, String, &'static str)> = None;

    if let Ok(entries) = std::fs::read_dir("/sys/class/thermal") {
        for entry in entries.flatten() {
            let p = entry.path();
            let fname = entry.file_name();
            let fname = fname.to_string_lossy();
            if !fname.starts_with("thermal_zone") {
                continue;
            }
            let typ = match std::fs::read_to_string(p.join("type")) {
                Ok(s) => s.trim().to_string(),
                Err(_) => continue,
            };
            let (prio, label): (u8, &'static str) = match typ.as_str() {
                "x86_pkg_temp" => (1, "x86_pkg_temp"),
                "cpu-thermal" | "cpu_thermal" | "soc-thermal" | "soc_thermal" => (2, "cpu-thermal"),
                "TCPU" | "B0D4" => (4, "tcpu"),
                "acpitz" => (6, "acpitz"),
                _ => continue,
            };
            let temp_path = p.join("temp");
            if let Ok(raw) = std::fs::read(&temp_path) {
                if parse_millidegrees(&raw).is_some() {
                    if best.as_ref().map(|b| prio < b.0).unwrap_or(true) {
                        best = Some((prio, temp_path.to_string_lossy().into_owned(), label));
                    }
                }
            }
        }
    }

    if let Ok(entries) = std::fs::read_dir("/sys/class/hwmon") {
        for entry in entries.flatten() {
            let p = entry.path();
            let name = match std::fs::read_to_string(p.join("name")) {
                Ok(s) => s.trim().to_string(),
                Err(_) => continue,
            };
            let (prio, label): (u8, &'static str) = match name.as_str() {
                "coretemp" => (2, "coretemp"),
                "k10temp" | "zenpower" => (1, "k10temp"),
                "thinkpad" => (5, "thinkpad"),
                _ => continue,
            };
            let temp_path = p.join("temp1_input");
            if let Ok(raw) = std::fs::read(&temp_path) {
                if parse_millidegrees(&raw).is_some() {
                    if best.as_ref().map(|b| prio < b.0).unwrap_or(true) {
                        best = Some((prio, temp_path.to_string_lossy().into_owned(), label));
                    }
                }
            }
        }
    }

    let (_, path, label) = best?;
    let file = std::fs::File::open(path).ok()?;
    Some((file, label))
}

const POLL_INTERVAL_S: f64 = 0.12;

pub struct ThermalGovernor {
    sensor: ThermalSensor,
    mode: ThermalMode,
    soft_c: f32,
    target_c: f32,
    max_threads: usize,
    initial_threads: usize,
    min_threads: usize,
    active_threads: usize,
    base_spin_iters: u32,
    cur_spin_iters: u32,
    pause_ms: f32,
    last_poll_s: f64,
    last_temp_c: Option<f32>,
    peak_temp_c: Option<f32>,
    total_pause_s: f64,
    active: bool,
}

impl ThermalGovernor {
    pub fn new(
        req_mode: ThermalMode,
        req_max_temp_c: f32,
        max_threads: usize,
        phys_cores: usize,
        base_spin_iters: u32,
    ) -> Self {
        let max_threads = max_threads.max(1);
        let phys = phys_cores.max(1);

        let env_mode = std::env::var("NEXUS_THERMAL")
            .ok()
            .and_then(|v| ThermalMode::parse(&v));
        let mode = if req_mode != ThermalMode::Auto {
            req_mode
        } else {
            env_mode.unwrap_or(ThermalMode::Auto)
        };

        let env_max_temp = std::env::var("NEXUS_MAX_TEMP")
            .ok()
            .and_then(|v| v.trim().parse::<f32>().ok())
            .filter(|&t| t >= 40.0 && t <= 105.0)
            .unwrap_or(0.0);
        let override_c = if req_max_temp_c >= 40.0 && req_max_temp_c <= 105.0 {
            req_max_temp_c
        } else {
            env_max_temp
        };

        let (mut soft_c, mut target_c, mut initial_threads, mut min_threads, mut init_spin) =
            match mode {
                ThermalMode::Off => (0.0, 0.0, max_threads, max_threads, base_spin_iters),
                ThermalMode::Auto => (
                    76.0,
                    82.0,
                    max_threads,
                    max_threads.min(2),
                    base_spin_iters,
                ),
                ThermalMode::Cool => (
                    64.0,
                    69.0,
                    max_threads.min(phys.saturating_sub(1).max(2)),
                    max_threads.min(2),
                    0,
                ),
                ThermalMode::Quiet => (56.0, 61.0, max_threads.min(2), 1, 0),
            };

        let mut active = mode != ThermalMode::Off;
        if override_c > 0.0 {
            target_c = override_c;
            soft_c = (override_c - 5.0).max(40.0);
            active = true;
            if override_c <= 75.0 {
                init_spin = 0;
                initial_threads = initial_threads.min(phys.saturating_sub(1).max(2));
            }
            if override_c <= 65.0 {
                initial_threads = initial_threads.min(2);
                min_threads = 1;
            }
        }

        let sensor = ThermalSensor::open();
        let initial_temp = sensor.read_c();

        ThermalGovernor {
            sensor,
            mode,
            soft_c,
            target_c,
            max_threads,
            initial_threads,
            min_threads: min_threads.min(initial_threads),
            active_threads: initial_threads,
            base_spin_iters: init_spin,
            cur_spin_iters: init_spin,
            pause_ms: 0.0,
            last_poll_s: 0.0,
            last_temp_c: initial_temp,
            peak_temp_c: initial_temp,
            total_pause_s: 0.0,
            active,
        }
    }

    pub fn apply_to_pool(&self, pool: &Option<Pool>) {
        if let Some(p) = pool.as_ref() {
            p.set_active_threads(self.active_threads);
            p.set_spin_iters(self.cur_spin_iters);
        }
    }

    pub fn mode(&self) -> ThermalMode {
        self.mode
    }

    pub fn sensor_name(&self) -> &'static str {
        self.sensor.name()
    }

    pub fn target_c(&self) -> f32 {
        self.target_c
    }

    pub fn active_threads(&self) -> usize {
        self.active_threads
    }

    pub fn last_temp_c(&self) -> Option<f32> {
        self.last_temp_c
    }

    pub fn peak_temp_c(&self) -> Option<f32> {
        self.peak_temp_c
    }

    pub fn total_pause_s(&self) -> f64 {
        self.total_pause_s
    }

    pub fn reset_stats(&mut self) {
        let cur = self.sensor.read_c();
        self.last_temp_c = cur;
        self.peak_temp_c = cur;
        self.total_pause_s = 0.0;
        self.last_poll_s = time_now();
    }

    pub fn sample_now(&mut self) {
        if let Some(t) = self.sensor.read_c() {
            self.last_temp_c = Some(t);
            self.peak_temp_c = Some(self.peak_temp_c.map(|p| p.max(t)).unwrap_or(t));
        }
    }

    fn update_control(&mut self, temp_c: f32) {
        self.last_temp_c = Some(temp_c);
        self.peak_temp_c = Some(self.peak_temp_c.map(|p| p.max(temp_c)).unwrap_or(temp_c));
        if !self.active {
            return;
        }
        if temp_c >= self.target_c {
            self.cur_spin_iters = 0;
            if self.active_threads > self.min_threads {
                self.active_threads -= 1;
            }
            let over = temp_c - self.target_c;
            let bump = 2.0 + over * 2.5;
            self.pause_ms = (self.pause_ms + bump).min(45.0);
        } else if temp_c >= self.soft_c {
            self.cur_spin_iters = 0;
            let mid_threads = self
                .initial_threads
                .saturating_sub(1)
                .max(self.min_threads);
            if self.active_threads > mid_threads {
                self.active_threads = mid_threads;
            }
            let span = (self.target_c - self.soft_c).max(1.0);
            let frac = (temp_c - self.soft_c) / span;
            let want = frac * 8.0;
            self.pause_ms = self.pause_ms * 0.65 + want * 0.35;
        } else if temp_c <= self.soft_c - 3.0 {
            self.pause_ms *= 0.5;
            if self.pause_ms < 0.5 {
                self.pause_ms = 0.0;
            }
            if self.active_threads < self.initial_threads {
                self.active_threads += 1;
            }
            if self.pause_ms == 0.0 && self.active_threads == self.initial_threads {
                self.cur_spin_iters = self.base_spin_iters;
            }
        }
    }

    #[inline]
    pub fn tick(&mut self, pool: &Option<Pool>) {
        if !self.sensor.available() {
            return;
        }
        let now = time_now();
        if now - self.last_poll_s >= POLL_INTERVAL_S {
            self.last_poll_s = now;
            if let Some(temp_c) = self.sensor.read_c() {
                let prev_threads = self.active_threads;
                let prev_spin = self.cur_spin_iters;
                self.update_control(temp_c);
                if self.active {
                    if let Some(p) = pool.as_ref() {
                        if self.active_threads != prev_threads {
                            p.set_active_threads(self.active_threads.min(self.max_threads));
                        }
                        if self.cur_spin_iters != prev_spin {
                            p.set_spin_iters(self.cur_spin_iters);
                        }
                    }
                }
            }
        }
        if self.active && self.pause_ms >= 1.0 {
            let us = (self.pause_ms * 1000.0) as u64;
            let t0 = time_now();
            std::thread::sleep(Duration::from_micros(us));
            self.total_pause_s += time_now() - t0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parse_modes() {
        assert_eq!(ThermalMode::parse("off"), Some(ThermalMode::Off));
        assert_eq!(ThermalMode::parse("auto"), Some(ThermalMode::Auto));
        assert_eq!(ThermalMode::parse("cool"), Some(ThermalMode::Cool));
        assert_eq!(ThermalMode::parse("quiet"), Some(ThermalMode::Quiet));
        assert_eq!(ThermalMode::parse("invalid"), None);
    }

    #[test]
    fn parse_sysfs_millidegrees() {
        assert_eq!(parse_millidegrees(b"76500\n"), Some(76.5));
        assert_eq!(parse_millidegrees(b"0\n"), None);
        assert_eq!(parse_millidegrees(b"bad"), None);
    }

    #[test]
    fn closed_loop_steps_down_and_recovers() {
        let mut g = ThermalGovernor::new(ThermalMode::Cool, 0.0, 4, 4, 512);
        assert_eq!(g.active_threads(), 3);
        assert_eq!(g.cur_spin_iters, 0);
        g.update_control(72.0);
        assert_eq!(g.active_threads(), 2);
        assert!(g.pause_ms >= 5.0);
        for _ in 0..8 {
            g.update_control(55.0);
        }
        assert_eq!(g.active_threads(), 3);
        assert_eq!(g.pause_ms, 0.0);
    }
}
