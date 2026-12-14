use std::path::PathBuf;

fn main() {
    let manifest_dir = PathBuf::from(std::env::var("CARGO_MANIFEST_DIR").unwrap());
    let include_dir = manifest_dir.join("include");
    let src_mm = manifest_dir.join("csrc/quench.mm");
    let hdr_h = include_dir.join("quench.h");

    println!("cargo:rerun-if-changed={}", src_mm.display());
    println!("cargo:rerun-if-changed={}", hdr_h.display());

    let mut build = cc::Build::new();
    build
        .cpp(true)
        .compiler("clang++")
        .file(&src_mm)
        .include(&include_dir)
        .flag("-std=c++20")
        .flag("-fobjc-arc")
        .flag("-Wall")
        .flag("-Wextra")
        .flag("-Werror")
        .flag("-O3")
        .compile("quench_metal4");

    println!("cargo:rustc-link-lib=framework=Metal");
    println!("cargo:rustc-link-lib=framework=Foundation");
}
