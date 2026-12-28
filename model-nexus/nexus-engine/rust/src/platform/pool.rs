use crossbeam_utils::CachePadded;
use parking_lot::{Condvar, Mutex};
use rayon::ThreadPool;
use std::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, AtomicUsize, Ordering};
use std::sync::{Arc, OnceLock};
use std::thread::{self, JoinHandle};

pub type JobFn = unsafe fn(*const u8, usize, usize);

struct WorkerSlot {
    gen: CachePadded<AtomicU64>,
    parked: CachePadded<AtomicBool>,
    mu: Mutex<()>,
    cv: Condvar,
}

impl WorkerSlot {
    fn new() -> Self {
        WorkerSlot {
            gen: CachePadded::new(AtomicU64::new(0)),
            parked: CachePadded::new(AtomicBool::new(false)),
            mu: Mutex::new(()),
            cv: Condvar::new(),
        }
    }
}

struct SharedState {
    job: AtomicUsize,
    arg: AtomicUsize,
    cur_nthreads: AtomicUsize,
    active_threads: AtomicUsize,
    spin_iters: AtomicU32,
    remaining: CachePadded<AtomicUsize>,
    slots: Vec<WorkerSlot>,
}

fn default_spin_iters(nthreads: usize) -> u32 {
    if let Ok(v) = std::env::var("NEXUS_POOL_SPIN") {
        if let Ok(parsed) = v.trim().parse::<u32>() {
            return parsed;
        }
    }
    if crate::platform::mobile_profile() {
        return 0;
    }
    let phys = crate::platform::physical_cores().max(1) as usize;
    if nthreads <= phys {
        512
    } else {
        32
    }
}

fn worker_loop(shared: Arc<SharedState>, tid: usize, pin_cpu: Option<usize>) {
    if let Some(cpu) = pin_cpu {
        crate::platform::pin_thread_to_cpu(cpu);
    }
    let slot = &shared.slots[tid - 1];
    let mut my_gen = 0u64;

    loop {
        let mut cur = slot.gen.load(Ordering::Acquire);
        if cur == my_gen {
            let spin = shared.spin_iters.load(Ordering::Relaxed);
            for _ in 0..spin {
                std::hint::spin_loop();
                cur = slot.gen.load(Ordering::Acquire);
                if cur != my_gen {
                    break;
                }
            }
        }
        if cur == my_gen {
            let mut guard = slot.mu.lock();
            slot.parked.store(true, Ordering::SeqCst);
            cur = slot.gen.load(Ordering::SeqCst);
            while cur == my_gen {
                slot.cv.wait(&mut guard);
                cur = slot.gen.load(Ordering::Acquire);
            }
            slot.parked.store(false, Ordering::Relaxed);
            drop(guard);
        }
        if cur == u64::MAX {
            return;
        }
        my_gen = cur;
        let job_raw = shared.job.load(Ordering::Relaxed);
        let arg = shared.arg.load(Ordering::Relaxed) as *const u8;
        let n = shared.cur_nthreads.load(Ordering::Relaxed);
        unsafe {
            let job: JobFn = std::mem::transmute(job_raw);
            job(arg, tid, n);
        }
        shared.remaining.fetch_sub(1, Ordering::Release);
    }
}

pub struct Pool {
    shared: Arc<SharedState>,
    workers: Vec<JoinHandle<()>>,
    dispatch_lock: CachePadded<AtomicBool>,
    dispatches: CachePadded<AtomicU64>,
    rayon_pool: OnceLock<ThreadPool>,
    nthreads: usize,
    base_spin_iters: u32,
}

impl Pool {
    pub fn create(nthreads: i32) -> Result<Pool, i32> {
        let nthreads = if nthreads < 1 { 1 } else { nthreads as usize };
        let pin = std::env::var_os("NEXUS_PIN").is_some();
        let cpu_order = if pin {
            crate::platform::physical_cpu_ids()
        } else {
            Vec::new()
        };
        if pin && !cpu_order.is_empty() {
            crate::platform::pin_thread_to_cpu(cpu_order[0]);
        }
        let base_spin = default_spin_iters(nthreads);
        let mut slots = Vec::with_capacity(nthreads.saturating_sub(1));
        for _ in 1..nthreads {
            slots.push(WorkerSlot::new());
        }
        let shared = Arc::new(SharedState {
            job: AtomicUsize::new(0),
            arg: AtomicUsize::new(0),
            cur_nthreads: AtomicUsize::new(nthreads),
            active_threads: AtomicUsize::new(nthreads),
            spin_iters: AtomicU32::new(base_spin),
            remaining: CachePadded::new(AtomicUsize::new(0)),
            slots,
        });
        let mut workers = Vec::with_capacity(nthreads.saturating_sub(1));
        for tid in 1..nthreads {
            let s = Arc::clone(&shared);
            let pin_cpu = if pin && !cpu_order.is_empty() {
                Some(cpu_order[tid % cpu_order.len()])
            } else {
                None
            };
            let h = thread::Builder::new()
                .name(format!("nexus-worker-{}", tid))
                .spawn(move || worker_loop(s, tid, pin_cpu))
                .map_err(|_| crate::error::NX_ERR_NOMEM)?;
            workers.push(h);
        }
        Ok(Pool {
            shared,
            workers,
            dispatch_lock: CachePadded::new(AtomicBool::new(false)),
            dispatches: CachePadded::new(AtomicU64::new(0)),
            rayon_pool: OnceLock::new(),
            nthreads,
            base_spin_iters: base_spin,
        })
    }

    pub fn threads(&self) -> usize {
        self.nthreads
    }

    pub fn active_threads(&self) -> usize {
        self.shared.active_threads.load(Ordering::Relaxed)
    }

    pub fn set_active_threads(&self, k: usize) {
        let clamped = k.clamp(1, self.nthreads);
        self.shared.active_threads.store(clamped, Ordering::Relaxed);
    }

    pub fn base_spin_iters(&self) -> u32 {
        self.base_spin_iters
    }

    pub fn set_spin_iters(&self, iters: u32) {
        self.shared.spin_iters.store(iters, Ordering::Relaxed);
    }

    pub fn dispatch_count(&self) -> u64 {
        self.dispatches.load(Ordering::Relaxed)
    }

    pub unsafe fn parallel(&self, job: JobFn, arg: *const u8) {
        let k = self
            .shared
            .active_threads
            .load(Ordering::Relaxed)
            .clamp(1, self.nthreads);
        if k <= 1 {
            job(arg, 0, 1);
            return;
        }
        while self
            .dispatch_lock
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            std::hint::spin_loop();
        }
        self.dispatches.fetch_add(1, Ordering::Relaxed);
        self.shared.job.store(job as usize, Ordering::Relaxed);
        self.shared.arg.store(arg as usize, Ordering::Relaxed);
        self.shared.cur_nthreads.store(k, Ordering::Relaxed);
        self.shared.remaining.store(k - 1, Ordering::Relaxed);

        for slot in &self.shared.slots[..k - 1] {
            slot.gen.fetch_add(1, Ordering::SeqCst);
            if slot.parked.load(Ordering::SeqCst) {
                let _g = slot.mu.lock();
                slot.cv.notify_one();
            }
        }

        job(arg, 0, k);

        let wait_spin = self.shared.spin_iters.load(Ordering::Relaxed).min(512);
        let mut spins = 0u32;
        while self.shared.remaining.load(Ordering::Acquire) != 0 {
            if spins < wait_spin {
                std::hint::spin_loop();
                spins += 1;
            } else {
                thread::yield_now();
            }
        }
        self.dispatch_lock.store(false, Ordering::Release);
    }

    pub fn install<R: Send, F: FnOnce() -> R + Send>(&self, f: F) -> R {
        let rp = self.rayon_pool.get_or_init(|| {
            rayon::ThreadPoolBuilder::new()
                .num_threads(self.nthreads.saturating_sub(1).max(1))
                .thread_name(|i| format!("nexus-rayon-{}", i + 1))
                .build()
                .expect("rayon thread pool")
        });
        rp.install(f)
    }
}

impl Drop for Pool {
    fn drop(&mut self) {
        if self.workers.is_empty() {
            return;
        }
        for slot in &self.shared.slots {
            let _g = slot.mu.lock();
            slot.gen.store(u64::MAX, Ordering::SeqCst);
            slot.cv.notify_one();
        }
        for h in self.workers.drain(..) {
            let _ = h.join();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::AtomicI32;

    unsafe fn bump(ptr: *const u8, tid: usize, nthreads: usize) {
        let counter = &*(ptr as *const AtomicI32);
        assert!(tid < nthreads);
        counter.fetch_add(1, Ordering::Relaxed);
    }

    #[test]
    fn dispatch_visits_every_thread() {
        let pool = Pool::create(4).unwrap();
        let counter = AtomicI32::new(0);
        unsafe { pool.parallel(bump, &counter as *const AtomicI32 as *const u8) };
        assert_eq!(counter.load(Ordering::Relaxed), 4);
        assert_eq!(pool.dispatch_count(), 1);
    }

    #[test]
    fn active_thread_cap_and_zero_spin() {
        let pool = Pool::create(4).unwrap();
        pool.set_spin_iters(0);
        pool.set_active_threads(2);
        let counter = AtomicI32::new(0);
        unsafe { pool.parallel(bump, &counter as *const AtomicI32 as *const u8) };
        assert_eq!(counter.load(Ordering::Relaxed), 2);
        pool.set_active_threads(1);
        unsafe { pool.parallel(bump, &counter as *const AtomicI32 as *const u8) };
        assert_eq!(counter.load(Ordering::Relaxed), 3);
        pool.set_active_threads(4);
        unsafe { pool.parallel(bump, &counter as *const AtomicI32 as *const u8) };
        assert_eq!(counter.load(Ordering::Relaxed), 7);
    }

    #[test]
    fn single_thread_pool_runs_inline() {
        let pool = Pool::create(1).unwrap();
        let counter = AtomicI32::new(0);
        unsafe { pool.parallel(bump, &counter as *const AtomicI32 as *const u8) };
        assert_eq!(counter.load(Ordering::Relaxed), 1);
        assert_eq!(pool.dispatch_count(), 0);
    }

    #[test]
    fn install_runs_closure() {
        let pool = Pool::create(3).unwrap();
        assert_eq!(pool.install(|| 6 * 7), 42);
    }
}
