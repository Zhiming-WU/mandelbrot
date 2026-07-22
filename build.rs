use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    println!("cargo:rerun-if-changed=src/mandelbrot.cu");

    let manifest_dir = env::var("CARGO_MANIFEST_DIR").expect("Failed to get CARGO_MANIFEST_DIR");
    let project_root = PathBuf::from(manifest_dir);

    let input_path = project_root.join("src").join("mandelbrot.cu");
    /*let output_path = project_root.join("mandelbrot.cubin");

    let status = Command::new("nvcc")
        .arg("-ptx")
        .arg("-arch=sm_89")
        .arg(&input_path)
        .arg("-o")
        .arg(&output_path)
        .status()
        .expect(
            "Failed to run nvcc. Make sure that the CUDA Toolkit is properly installed and set up.",
        );

    if !status.success() {
        panic!("nvcc failed for ptx. Check the code in src/mandelbrot.cu.");
    }*/

    let output_path = project_root.join("mandelbrot.ptx");
    let status = Command::new("nvcc")
        .arg("-ptx")
        .arg("-arch=sm_89")
        .arg(&input_path)
        .arg("-o")
        .arg(&output_path)
        .status()
        .expect(
            "Failed to run nvcc. Make sure that the CUDA Toolkit is properly installed and set up.",
        );

    if !status.success() {
        panic!("nvcc failed for cubin. Check the code in src/mandelbrot.cu.");
    }
}
