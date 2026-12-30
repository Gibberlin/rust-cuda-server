use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=cuda/kernels.cu");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");

    let cuda_feature = env::var_os("CARGO_FEATURE_CUDA").is_some();
    let nvcc = find_nvcc();

    match (cuda_feature, nvcc) {
        (true, None) => {
            panic!("`cuda` feature enabled, but `nvcc` was not found in PATH or CUDA_PATH");
        }
        (_, Some(nvcc_path)) => {
            let out_dir = PathBuf::from(env::var("OUT_DIR").expect("OUT_DIR not set"));
            let obj_path = out_dir.join("kernels.obj");
            let lib_path = out_dir.join(if cfg!(target_os = "windows") {
                "llama_cuda_kernels.lib"
            } else {
                "libllama_cuda_kernels.a"
            });

            // Compile for NVIDIA RTX 20/30/40/50-series by default; override with CUDA_ARCH if needed.
            let mut cmd = Command::new(&nvcc_path);
            cmd.args(["-O3", "--use_fast_math"]);
            if let Ok(arch) = env::var("CUDA_ARCH") {
                cmd.args(["-arch", &arch]);
            } else {
                cmd.args([
                    "-gencode=arch=compute_75,code=sm_75",
                    "-gencode=arch=compute_86,code=sm_86",
                    "-gencode=arch=compute_89,code=sm_89",
                    "-gencode=arch=compute_120,code=sm_120",
                    "-gencode=arch=compute_120,code=compute_120",
                ]);
            }
            let status = cmd
                .args(["-c", "cuda/kernels.cu", "-o"])
                .arg(&obj_path)
                .status()
                .expect("failed to invoke nvcc");

            if !status.success() {
                panic!("nvcc failed to compile cuda/kernels.cu");
            }

            if cfg!(target_os = "windows") {
                let status = Command::new("lib")
                    .arg(format!("/OUT:{}", lib_path.display()))
                    .arg(&obj_path)
                    .status()
                    .expect("failed to invoke MSVC lib.exe");
                if !status.success() {
                    panic!("lib.exe failed to archive CUDA object");
                }
            } else {
                let status = Command::new("ar")
                    .args(["rcs"])
                    .arg(&lib_path)
                    .arg(&obj_path)
                    .status()
                    .expect("failed to invoke ar");
                if !status.success() {
                    panic!("ar failed to archive CUDA object");
                }
            }

            println!("cargo:rustc-link-search=native={}", out_dir.display());
            println!("cargo:rustc-link-lib=static=llama_cuda_kernels");

            if let Ok(cuda_path) = env::var("CUDA_PATH") {
                let lib_dir = if cfg!(target_os = "windows") {
                    Path::new(&cuda_path).join("lib").join("x64")
                } else {
                    Path::new(&cuda_path).join("lib64")
                };
                println!("cargo:rustc-link-search=native={}", lib_dir.display());
            }
            println!("cargo:rustc-link-lib=cudart");
            println!("cargo:rustc-cfg=has_cuda");
        }
        (false, None) => {
            println!("cargo:warning=CUDA toolkit (nvcc) not detected; building with x86 AVX2 CPU fallback only.");
        }
    }
}

fn find_nvcc() -> Option<PathBuf> {
    if let Ok(cuda_path) = env::var("CUDA_PATH") {
        let candidate = Path::new(&cuda_path)
            .join("bin")
            .join(if cfg!(target_os = "windows") { "nvcc.exe" } else { "nvcc" });
        if candidate.exists() {
            return Some(candidate);
        }
    }

    let name = if cfg!(target_os = "windows") { "nvcc.exe" } else { "nvcc" };
    if let Ok(paths) = env::var("PATH") {
        for dir in env::split_paths(&paths) {
            let candidate = dir.join(name);
            if candidate.exists() {
                return Some(candidate);
            }
        }
    }
    None
}
