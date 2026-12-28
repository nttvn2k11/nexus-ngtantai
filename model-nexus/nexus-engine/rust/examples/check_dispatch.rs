use nexus::core::dtype::DType;
use nexus::core::simd;

fn main() {
    println!("nx_core: avx2_ok={}", simd::avx2_ok());
    for (name, t) in [
        ("Q4_0", DType::Q4_0),
        ("Q8_0", DType::Q8_0),
        ("Q4_K", DType::Q4K),
        ("Q5_K", DType::Q5K),
        ("F16", DType::F16),
        ("BF16", DType::BF16),
    ] {
        println!(
            "  {:<5} single={} multi={} pairs={}",
            name,
            simd::has_quant_kernel(t),
            simd::has_quant_multi_kernel(t),
            simd::pairs_kernel_ok(t)
        );
    }
}
