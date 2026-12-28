use nexus::core::dtype::DType;
use nexus::core::ops::{self, MatmulJob};
use nexus::core::tensor::{Tensor, tensor_row_size};
use nexus::platform::{time_now, Pool};

fn main() {
    let a: Vec<String> = std::env::args().skip(1).collect();
    let threads: i32 = a.first().and_then(|s| s.parse().ok()).unwrap_or(8);
    let jobs: usize = a.get(1).and_then(|s| s.parse().ok()).unwrap_or(8);
    let rows: usize = a.get(2).and_then(|s| s.parse().ok()).unwrap_or(2338);
    let cols: usize = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(2560);
    let nt: usize = a.get(4).and_then(|s| s.parse().ok()).unwrap_or(16);
    let reps: usize = a.get(5).and_then(|s| s.parse().ok()).unwrap_or(5);

    let mut w0 = Tensor::empty();
    w0.type_ = DType::Q4_0;
    w0.ndims = 2;
    w0.dims[0] = cols as u64;
    w0.dims[1] = rows as u64;
    let row_bytes = tensor_row_size(&w0);
    let span = row_bytes * rows;

    let cold = a.iter().any(|s| s == "cold");
    let cold_reps = if cold {
        let total = (span * jobs) as f64;
        let cap = (1.2e9 / total).floor() as usize;
        reps.min(cap.max(1))
    } else {
        1
    };

    let mut anon: Vec<Vec<u8>> = Vec::new();
    let mut map: Option<memmap2::Mmap> = None;
    let mut source = "anon".to_string();
    if let Some(rest) = a.get(6).and_then(|s| s.strip_prefix("file=")) {
        let (path, off_mib) = match rest.rsplit_once('@') {
            Some((p, o)) => (p, o.parse::<usize>().unwrap_or(0)),
            None => (rest, 0),
        };
        let file = std::fs::File::open(path).expect("open model");
        let m = unsafe { memmap2::Mmap::map(&file) }.expect("mmap");
        let _ = m.advise(memmap2::Advice::HugePage);
        let _ = m.advise(memmap2::Advice::WillNeed);
        let off = off_mib * 1024 * 1024;
        assert!(off + jobs * span <= m.len(), "window past end of file");
        source = format!("file {} +{} MiB", path, off_mib);
        map = Some(m);
    } else {
        let mut state = 0x1234_5678u64;
        for _ in 0..jobs * cold_reps {
            let mut bytes = vec![0u8; span];
            for b in bytes.iter_mut() {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                *b = (state >> 33) as u8;
            }
            for r in 0..rows {
                for c in 0..cols / 32 {
                    let p = r * row_bytes + c * 18;
                    bytes[p] = 0x00;
                    bytes[p + 1] = 0x3C;
                }
            }
            anon.push(bytes);
        }
    }

    let tensor_at = |rep: usize| -> Vec<Tensor> {
        (0..jobs)
            .map(|j| {
                let mut w = w0;
                w.data = match (&map, anon.get(rep * jobs + j)) {
                    (Some(m), _) => unsafe { m.as_ptr().add(j * span) },
                    (None, Some(b)) => b.as_ptr(),
                    (None, None) => std::ptr::null(),
                };
                w
            })
            .collect()
    };
    let tensors = tensor_at(0);
    let _ = &tensors;

    let mut x = vec![0.0f32; nt * cols];
    for (i, v) in x.iter_mut().enumerate() {
        *v = (((i * 37) % 101) as f32 / 101.0 - 0.5) * 2.0;
    }
    let mut y = vec![0.0f32; nt * rows];
    let pool = Pool::create(threads).ok();

    let total_bytes = (span * jobs) as f64;
    let macs = (rows as f64) * (cols as f64) * (nt as f64) * (jobs as f64);
    let mut best = f64::MAX;
    let mut times: Vec<f64> = Vec::with_capacity(reps);
    for rep in 0..reps {
        let tensors = if cold { tensor_at(rep % cold_reps) } else { tensor_at(0) };
        y.iter_mut().for_each(|v| *v = 0.0);
        let job_list: Vec<MatmulJob> = tensors
            .iter()
            .map(|w| MatmulJob {
                w: *w,
                x: x.as_ptr(),
                n_tokens: nt,
                y: y.as_mut_ptr(),
                bias: std::ptr::null(),
            })
            .collect();
        let t0 = time_now();
        unsafe { ops::matmul_batch(&job_list, &pool) };
        let dt = time_now() - t0;
        times.push(dt);
        if dt < best {
            best = dt;
        }
    }
    times.sort_by(|a, b| a.partial_cmp(b).unwrap());
    let median = times[times.len() / 2];
    let worst = *times.last().unwrap();
    println!(
        "jobs={} rows={} cols={} nt={} threads={} src={}{} best={:.4}s med={:.4}s worst={:.4}s -> best {:.2} GB/s ({:.1} GMAC/s), med {:.2} GB/s  y0={:.4}",
        jobs,
        rows,
        cols,
        nt,
        threads,
        source,
        if cold { format!(" cold({} reps)", cold_reps.min(reps)) } else { String::new() },
        best,
        median,
        worst,
        total_bytes / best / 1e9,
        macs / best / 1e9,
        total_bytes / median / 1e9,
        y[0]
    );
}