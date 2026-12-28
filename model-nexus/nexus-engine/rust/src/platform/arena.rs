use crate::error::{NX_ERR_INVAL, NX_ERR_NOMEM, NX_OK};

pub struct Arena {
    buf: Vec<u8>,
    used: usize,
}

impl Arena {
    pub fn new(cap: usize) -> Result<Arena, i32> {
        if cap == 0 {
            return Err(NX_ERR_INVAL);
        }
        Ok(Arena {
            buf: vec![0u8; cap],
            used: 0,
        })
    }

    pub fn alloc(&mut self, size: usize, align: usize) -> *mut u8 {
        if size == 0 {
            return std::ptr::null_mut();
        }
        let align = if align == 0 {
            std::mem::size_of::<usize>()
        } else {
            align
        };
        if self.used > self.buf.len() {
            return std::ptr::null_mut();
        }
        let off = (self.used + align - 1) & !(align - 1);
        if off > self.buf.len() || size > self.buf.len() - off {
            return std::ptr::null_mut();
        }
        self.used = off + size;
        unsafe { self.buf.as_mut_ptr().add(off) }
    }

    pub fn calloc(&mut self, count: usize, size: usize, align: usize) -> *mut u8 {
        let total = match count.checked_mul(size) {
            Some(t) => t,
            None => return std::ptr::null_mut(),
        };
        let p = self.alloc(total, align);
        if !p.is_null() {
            unsafe { std::ptr::write_bytes(p, 0, total) };
        }
        p
    }

    pub fn reset(&mut self) {
        self.used = 0;
    }

    pub fn used(&self) -> usize {
        self.used
    }

    pub fn free(&mut self) {
        self.buf.clear();
        self.buf.shrink_to_fit();
        self.used = 0;
    }

    pub fn base(&self) -> *const u8 {
        self.buf.as_ptr()
    }
}

pub fn arena_init(a: &mut Option<Arena>, cap: usize) -> i32 {
    match Arena::new(cap) {
        Ok(ar) => {
            *a = Some(ar);
            NX_OK
        }
        Err(e) => e,
    }
}

#[allow(dead_code)]
fn _unused(_: i32) {
    let _ = NX_ERR_NOMEM;
}
