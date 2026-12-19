# CunSeg v1.0.0

First public release of CunSeg: offline Vietnamese word segmentation as small ONNX models (balanced / lite / nano + FP32 `max`) and a rule-based native engine with exact RDRsegmenter parity.

## Files

| File | Profile | Size | SHA-256 |
|---|---|---:|---|
| `cun-seg.onnx` | balanced INT8 (default) | 2.09 MB | `714011ea0dfaff3f…` |
| `cun-seg-lite.onnx` | lite INT8 | 1.16 MB | `4c068d1391e90342…` |
| `cun-seg-nano.onnx` | nano INT8 | 0.68 MB | `fd1e97f954204fa8…` |
| `cun-seg-max.onnx` | max FP32 | 7.98 MB | see `SHA256SUMS` |
| `cun-seg.bin` | native rules | — | see `SHA256SUMS` |

## Quality

Balanced word-F1: silver-test 0.9992, 12 hard essays (lowercase) 0.9985, held-out Wikipedia 0.9916, out-of-domain web 0.9936.

| System | UD-VTB gold | UD-TueCL gold | UDD gold92 |
|---|---:|---:|---:|
| CunSeg balanced (INT8) | 0.9673 | 0.9027 | 0.8239 |
| CunSeg native | 0.9822 | 0.9042 | 0.8571 |
| PyVi | 0.9743 | 0.9174 | 0.8074 |
| Underthesea | 0.9570 | 0.8994 | 0.7647 |
| Stanza | 0.9361 | 0.8673 | 0.7500 |

All test sets are held out; full tables in `docs/BENCHMARKS.md`, `manifest.json` and `metrics.json` (HF).

License: Apache-2.0 (code + weights) — see LICENSE / MODEL_LICENSE.md / NOTICE.md.
