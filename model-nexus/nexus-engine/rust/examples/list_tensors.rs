use nexus::gguf::gguf::Gguf;

fn main() {
    let path = std::env::args().nth(1).expect("model path");
    let g = Gguf::open(&path).expect("gguf");
    println!("tensors={}", g.tensors.len());
    let mut seen: std::collections::BTreeMap<(Vec<u64>, u32), usize> =
        std::collections::BTreeMap::new();
    for t in g.tensors.iter() {
        let dims: Vec<u64> = t.dims[..t.ndims as usize].to_vec();
        *seen.entry((dims, t.type_)).or_insert(0usize) += 1;
    }
    for ((dims, ty), n) in seen {
        println!("x{:<4} dims={:?} type={}", n, dims, ty);
    }
}