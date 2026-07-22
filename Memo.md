# Steps to do it

## 1. Install cargo-oxide
`cargo install --git https://github.com/NVlabs/cuda-oxide cargo-oxide`

## 2. Fix the toolchain
Copy rust-toolchain.toml from https://github.com/NVlabs/cuda-oxide/blob/main/rust-toolchain.toml to local manifest directory.

## 3. Add dependencies
```toml
[dependencies]
cuda-core = { git = "https://github.com/NVlabs/cuda-oxide" }
cuda-device = { git = "https://github.com/NVlabs/cuda-oxide" }
```