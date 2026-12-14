//! Emits `cfg(loongarch_simd)` when the LSX/LASX kernels can be compiled.
//!
//! The `core::arch::loongarch64` intrinsics are stable since Rust 1.101. Older
//! compilers still build the crate for LoongArch, using the scalar kernels.

use std::process::Command;

/// First stable release with `core::arch::loongarch64`.
const LOONGARCH_SIMD_MINOR: u32 = 101;

fn rustc_minor() -> Option<u32> {
    let out = Command::new(std::env::var_os("RUSTC")?).arg("--version").output().ok()?;
    // "rustc 1.101.0-beta.6 (6e31388c6 2026-12-12)"
    let version = String::from_utf8(out.stdout).ok()?;
    version.split_whitespace().nth(1)?.split('.').nth(1)?.parse().ok()
}

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    println!("cargo::rustc-check-cfg=cfg(loongarch_simd)");

    let is_loongarch64 = std::env::var("CARGO_CFG_TARGET_ARCH").is_ok_and(|a| a == "loongarch64");
    if is_loongarch64 && rustc_minor().is_some_and(|m| m >= LOONGARCH_SIMD_MINOR) {
        println!("cargo::rustc-cfg=loongarch_simd");
    }
}
