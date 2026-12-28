use std::path::{Path, PathBuf};

const PORTABLE_SOURCES: &[&str] = &[
    "src/nx_core.c",
    "src/nx_fp16.c",
    "src/nx_scalar.c",
    "src/nx_quant_generic.c",
    "src/nx_dispatch.c",
];

const ISA_SOURCES: &[&str] = &["src/nx_avx2_vec.c", "src/nx_avx2_quant.c"];

const NEON_SOURCES: &[&str] = &["src/nx_neon_vec.c", "src/nx_neon_quant.c"];

fn main() {
    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").expect("CARGO_MANIFEST_DIR"));
    let c_dir = manifest_dir.join("..").join("c");
    let include = c_dir.join("include");
    let src_dir = c_dir.join("src");

    if !include.join("nx_core.h").exists() {
        panic!(
            "nx_core sources not found at {} - the C library must live in ../c",
            c_dir.display()
        );
    }

    let target_arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let is_x86 = matches!(target_arch.as_str(), "x86_64" | "x86");
    let is_aarch64 = target_arch == "aarch64";
    let host = std::env::var("HOST").unwrap_or_default();
    let target = std::env::var("TARGET").unwrap_or_default();
    let native_build = !host.is_empty() && host == target;

    println!("cargo:rerun-if-changed=../c/include/nx_core.h");
    println!("cargo:rerun-if-changed=../c/src/nx_internal.h");
    for f in PORTABLE_SOURCES.iter().chain(ISA_SOURCES.iter()).chain(NEON_SOURCES.iter()) {
        println!("cargo:rerun-if-changed=../c/{}", f);
    }
    println!("cargo:rerun-if-env-changed=CC");
    println!("cargo:rerun-if-env-changed=CFLAGS");

    let mut build = cc::Build::new();
    build
        .std("c99")
        .include(&include)
        .include(&src_dir)
        .warnings(true)
        .extra_warnings(true)
        .flag_if_supported("-fvisibility=hidden")
        .flag_if_supported("-Wno-unused-parameter")
        .opt_level(3);

    if native_build {
        build.flag_if_supported("-mtune=native");
    }

    for f in PORTABLE_SOURCES {
        build.file(c_dir.join(f));
    }
    if is_x86 {
        for f in ISA_SOURCES {
            build.file(c_dir.join(f));
        }
    } else if is_aarch64 {
        for f in NEON_SOURCES {
            build.file(c_dir.join(f));
        }
    } else {
        println!(
            "cargo:warning=nx_core: no SIMD translation units for target arch {} (scalar path)",
            target_arch
        );
    }

    build.compile("nx_core");

    println!("cargo:rustc-link-lib=m");

    if std::env::var_os("NEXUS_BUILD_VERBOSE").is_some() {
        println!("cargo:warning=nx_core built from {}", display(&c_dir));
    }
}

fn display(p: &Path) -> String {
    p.display().to_string()
}
