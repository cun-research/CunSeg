# Platform support

The product is the ONNX model set in `models/` (+ `cun-seg.bin`, the native
rule engine). Any ONNX Runtime binding for a platform can run it by
implementing the featurization in `docs/ONNX_CONTRACT.md` (reference:
`src/cunseg/features.py`; ports: `examples/{node,java,csharp,rust}`). End-to-end
guide for GitHub + Hugging Face downloads and every runtime below:
`docs/INTEGRATION.md`.

| Platform | Status | How |
|---|---|---|
| Python (onnxruntime) | **Verified** | `pip install .` wrapper, or use onnxruntime directly; `profile="balanced"/"lite"/"nano"/"max"` selects the artifact+vocab pair |
| Node.js (onnxruntime-node) | **Verified** | `examples/node/example.mjs`; dependency-free parity check `node check_featurize.mjs` vs `tests/golden.json` and `examples/fixture.json` |
| Electron | Experimental | Same onnxruntime-node path in the main process |
| Browser / WebAssembly (onnxruntime-web) | Example, not browser-verified | `examples/browser/index.html` (serves featurize.mjs from the node example) |
| Tauri 2 / Rust (native) | **Verified (native engine)** | `native-core/` Rust binary over `cun-seg.bin`; golden parity test in `tests/test_public_api.py` |
| Rust (ONNX, `ort` crate) | **Verified** | `examples/rust`: featurization, decoding and parity harness (Linux x64 with the `load-dynamic` feature of `ort`; the ONNX call also on Windows x64) |
| C# (.NET) | **Verified** | `examples/csharp`: featurization, decoding and parity harness (.NET 8, Linux x64) |
| React Native | Planned | onnxruntime-reactnative + contract featurization in JS/TS |
| C / C++ | Experimental | ONNX Runtime C++ API + contract featurization |
| Java (ONNX Runtime Java) | **Verified** | `examples/java`: featurization, decoding and parity harness (JDK 17, Linux x64; BouncyCastle blake2b-8) |
| Go | Documented path | onnxruntime-go/wasm + contract featurization |

Only rows marked **Verified** were executed end-to-end during release QA.
Everything else is a documented integration path, not a tested claim.

Model relocation: copy a profile's ONNX **and its paired vocab file**
(`vocab.json` for balanced/max, `vocab-lite.json` for lite, `vocab-nano.json` for nano — see
`manifest.json`) to any directory (app assets, resources, embedded bytes
where the runtime supports loading from memory) and point your loader at
them. No path is baked into the model; the manifest lists relative
filenames and SHA-256 checksums.
