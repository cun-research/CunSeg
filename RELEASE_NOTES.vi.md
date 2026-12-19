# CunSeg v1.0.0

Bản phát hành công khai đầu tiên của CunSeg: tách từ tiếng Việt offline bằng model ONNX nhỏ (balanced / lite / nano + FP32 `max`) và engine luật native khớp RDRsegmenter tuyệt đối.

## File

| File | Profile | Dung lượng | SHA-256 |
|---|---|---:|---|
| `cun-seg.onnx` | balanced INT8 (default) | 2.09 MB | `714011ea0dfaff3f…` |
| `cun-seg-lite.onnx` | lite INT8 | 1.16 MB | `4c068d1391e90342…` |
| `cun-seg-nano.onnx` | nano INT8 | 0.68 MB | `fd1e97f954204fa8…` |
| `cun-seg-max.onnx` | max FP32 | 7.98 MB | xem `SHA256SUMS` |
| `cun-seg.bin` | luật native | — | xem `SHA256SUMS` |

## Chất lượng

Word-F1 balanced: silver-test 0.9992, 12 bài văn khó (chữ thường) 0.9985, Wikipedia held-out 0.9916, web ngoài miền 0.9936.

| Hệ thống | UD-VTB gold | UD-TueCL gold | UDD gold92 |
|---|---:|---:|---:|
| CunSeg balanced (INT8) | 0.9673 | 0.9027 | 0.8239 |
| CunSeg native | 0.9822 | 0.9042 | 0.8571 |
| PyVi | 0.9743 | 0.9174 | 0.8074 |
| Underthesea | 0.9570 | 0.8994 | 0.7647 |
| Stanza | 0.9361 | 0.8673 | 0.7500 |

Mọi bộ test đều held-out; bảng đầy đủ trong `docs/BENCHMARKS.md`, `manifest.json` và `metrics.json` (HF).

Giấy phép: Apache-2.0 (code + trọng số) — xem LICENSE / MODEL_LICENSE.md / NOTICE.md.
