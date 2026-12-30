use std::env;
use std::fs;
use std::path::PathBuf;

fn main() {
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-changed=icons/icon.ico");
    println!("cargo:rerun-if-changed=icons/icon.png");
    println!("cargo:rerun-if-changed=tauri.conf.json");

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let resources_dir = manifest_dir.join("resources");
    let _ = fs::create_dir_all(&resources_dir);

    if env::var_os("CARGO_FEATURE_CUDA").is_some() || env::var_os("CUDA_PATH").is_some() {
        if let Ok(cuda_path) = env::var("CUDA_PATH") {
            let cuda_root = PathBuf::from(cuda_path);
            for sub in ["bin", "bin/x64"] {
                let bin_dir = cuda_root.join(sub);
                if let Ok(entries) = fs::read_dir(&bin_dir) {
                    for entry in entries.flatten() {
                        let name = entry.file_name();
                        let s = name.to_string_lossy();
                        if s.starts_with("cudart64_") && s.ends_with(".dll") {
                            let dst = resources_dir.join(&*s);
                            let _ = fs::copy(entry.path(), &dst);
                        }
                    }
                }
            }
        }
    }

    tauri_build::build();
}
