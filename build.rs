//! On macOS, link clang's runtime library (compiler-rt).
//!
//! The ONNX Runtime binaries that ort downloads for macOS include the CoreML
//! provider, which uses `@available` checks compiled to calls to
//! `__isPlatformVersionAtLeast`. That function lives in clang's
//! `libclang_rt.osx.a`, which rustc does not link, so linking fails with an
//! undefined `___isPlatformVersionAtLeast` symbol unless we add it here.

use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=build.rs");

    if std::env::var("CARGO_CFG_TARGET_OS").as_deref() != Ok("macos") {
        return;
    }

    let output = Command::new("clang").arg("--print-runtime-dir").output();
    match output {
        Ok(out) if out.status.success() => {
            let dir = String::from_utf8_lossy(&out.stdout).trim().to_string();
            println!("cargo:rustc-link-search=native={dir}");
            println!("cargo:rustc-link-lib=static=clang_rt.osx");
        }
        _ => println!(
            "cargo:warning=could not find clang's runtime directory; \
             linking may fail with an undefined ___isPlatformVersionAtLeast"
        ),
    }
}
