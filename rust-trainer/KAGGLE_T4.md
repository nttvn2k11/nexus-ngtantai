# Tối ưu `nexus-rust-trainer` trên GPU T4 (Kaggle)

Tesla T4 trên Kaggle dùng kiến trúc **Turing (SM 7.5, 16GB VRAM)**, mạnh nhất ở **FP16 Tensor Cores (~65 TFLOPS)** và không hỗ trợ TF32 gốc (Ampere SM 8.0+).

## 1. Biến môi trường trong notebook Kaggle
```bash
export CUDA_COMPUTE_CAP=75
export CUDARC_CUDA_VERSION=12010
export RAYON_NUM_THREADS=4
```

## 2. Cấu hình đề xuất
Xem [configs/kaggle_t4.toml](configs/kaggle_t4.toml):
- `precision = "fp16"` (bật Tensor Cores trên T4).
- `tf32 = false` (T4 không có TF32 phần cứng).
- `seq_len = 512`, `micro_batch_size = 8`, `grad_accum_steps = 4` (vừa 16GB VRAM).

## 3. Build với backend GPU (khi có mạng trên Kaggle)
Trong `Cargo.toml`, bật backend CUDA của `burn` hoặc `candle`:
- **Burn CUDA**:
  ```toml
  burn = { version = "0.16.1", default-features = false, features = ["std", "cuda", "autodiff"] }
  ```
- **Candle CUDA**:
  ```toml
  candle-core = { version = "0.8.4", features = ["cuda", "cudnn"] }
  ```

Build & chạy:
```bash
cargo build --release --features cuda
./target/release/nexus-train-rs --preset small --seq-len 512 --steps 1000
```

## 4. Lưu ý tối ưu trên T4
- **Batch size & sequence length**: ưu tiên bội số của `8` hoặc `16` để Tensor Cores đạt hiệu suất cao nhất.
- **Giảm overhead copy CPU↔GPU**: giữ toàn bộ weights, optimizer moments (`m`, `v`), và scratch buffers trên VRAM.
- **Gradient accumulation**: tăng `grad_accum_steps` thay vì tăng `micro_batch_size` nếu gặp OOM.
- **CPU fallback**: nếu chưa bật CUDA, dùng bản hiện tại (`matrixmultiply` + `rayon` + `lto = "fat"`).
