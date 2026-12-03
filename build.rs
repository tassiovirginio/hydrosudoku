//! Emits `cfg(triad_engine)` when the target provides a SIMD backend for the
//! box-major triad engine (`src/simd_x86.rs` on x86_64+AVX2, `src/simd_neon.rs`
//! on aarch64).

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rustc-check-cfg=cfg(triad_engine)");

    let arch = std::env::var("CARGO_CFG_TARGET_ARCH").unwrap_or_default();
    let features = std::env::var("CARGO_CFG_TARGET_FEATURE").unwrap_or_default();
    let has = |f: &str| features.split(',').any(|x| x == f);

    let supported = (arch == "x86_64" && has("avx2")) || arch == "aarch64";
    if supported {
        println!("cargo::rustc-cfg=triad_engine");
    }
}
