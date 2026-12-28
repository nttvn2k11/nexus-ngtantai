use ahash::RandomState;
use hashbrown::HashMap;

const NX_NGRAM_MAXPOS: usize = 4;

#[derive(Clone, Copy, Default)]
struct Entry {
    pos: [u32; NX_NGRAM_MAXPOS],
    npos: u8,
}

pub struct Ngram {
    min_n: usize,
    max_n: usize,
    max_entries: usize,
    entries: HashMap<(u64, u8), Entry, RandomState>,
}

#[inline]
fn hash(ids: &[i32], n: usize, size: usize) -> u64 {
    let mut h = 1469598103934665603u64 ^ (size as u32 as u64);
    for i in 0..size {
        h ^= ids[n + i] as u32 as u64;
        h = h.wrapping_mul(1099511628211);
    }
    h
}

impl Ngram {
    pub fn create(min_ngram: i32, max_ngram: i32, max_entries: i32) -> Result<Ngram, i32> {
        let min_n = if min_ngram < 1 { 1 } else { min_ngram as usize };
        let max_n = if max_ngram < min_n as i32 {
            min_n
        } else {
            max_ngram as usize
        };
        let max_entries = if max_entries < 1 {
            1
        } else {
            max_entries as usize
        };
        let init_cap = max_entries.min(256);
        Ok(Ngram {
            min_n,
            max_n,
            max_entries,
            entries: HashMap::with_capacity_and_hasher(init_cap, RandomState::with_seeds(1, 2, 3, 4)),
        })
    }

    pub fn reset(&mut self) {
        self.entries.clear();
    }

    pub fn observe(&mut self, ids: &[i32], start: i32) {
        let n_ids = ids.len() as i32;
        if n_ids <= 0 {
            return;
        }
        let mut start = start;
        if start < self.min_n as i32 {
            start = self.min_n as i32;
        }
        if start > n_ids {
            return;
        }
        let mut end = start;
        while end <= n_ids {
            let mut size = self.min_n;
            while size <= self.max_n {
                if (end as usize) < size {
                    size += 1;
                    continue;
                }
                let k = (hash(ids, (end - size as i32) as usize, size), size as u8);
                let entry = if let Some(e) = self.entries.get_mut(&k) {
                    Some(e)
                } else if self.entries.len() < self.max_entries {
                    Some(self.entries.entry(k).or_default())
                } else {
                    None
                };
                if let Some(e) = entry {
                    if e.npos == 0 || e.pos[(e.npos - 1) as usize] != end as u32 {
                        let np = e.npos as usize;
                        if np < NX_NGRAM_MAXPOS {
                            e.pos[np] = end as u32;
                            e.npos += 1;
                        } else {
                            for j in 1..NX_NGRAM_MAXPOS {
                                e.pos[j - 1] = e.pos[j];
                            }
                            e.pos[NX_NGRAM_MAXPOS - 1] = end as u32;
                        }
                    }
                }
                size += 1;
            }
            end += 1;
        }
    }

    pub fn propose(&self, ids: &[i32], limit: i32, out: &mut [i32]) -> i32 {
        let n_ids = ids.len() as i32;
        if limit <= 0 || n_ids <= 0 || out.is_empty() {
            return 0;
        }
        let longest = if n_ids < self.max_n as i32 {
            n_ids
        } else {
            self.max_n as i32
        };
        let mut size = longest;
        while size >= self.min_n as i32 {
            if n_ids >= size {
                let k = (hash(ids, (n_ids - size) as usize, size as usize), size as u8);
                if let Some(e) = self.entries.get(&k) {
                    let mut best_end = u32::MAX;
                    let mut best_cont = 0u32;
                    for j in 0..e.npos as usize {
                        let end = e.pos[j];
                        if end as i32 >= n_ids {
                            continue;
                        }
                        if (end as i64 - size as i64) < 0 {
                            continue;
                        }
                        let off = (end - size as u32) as usize;
                        let cur = (n_ids - size) as usize;
                        if ids[off..off + size as usize] != ids[cur..cur + size as usize] {
                            continue;
                        }
                        let cont = (n_ids - end as i32) as u32;
                        if cont > best_cont {
                            best_cont = cont;
                            best_end = end;
                        }
                    }
                    if best_end != u32::MAX {
                        let avail = (n_ids - best_end as i32) as usize;
                        let take = if avail < limit as usize {
                            avail
                        } else {
                            limit as usize
                        };
                        out[..take]
                            .copy_from_slice(&ids[best_end as usize..best_end as usize + take]);
                        return take as i32;
                    }
                }
            }
            size -= 1;
        }
        0
    }
}
