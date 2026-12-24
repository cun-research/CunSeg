# Node.js example — Verified

`example.mjs` runs the shipped ONNX model with onnxruntime-node;
`featurize.mjs` is the complete contract featurization in dependency-free
plain JS (NFC, syllable splitting with the exact LEAD/TRAIL punctuation
sets, 6-dim features, vendored blake2b-8 OOV hashing, 512-chunking,
batch=1 execution, B/I decoding, output step). `blake2b.mjs` exists because Node's
`crypto` blake2b512 cannot be truncated to the contract's 8-byte digest
(digest length is part of the BLAKE2 parameter block).

```bash
cd examples/node
npm install onnxruntime-node
node example.mjs                                          # balanced INT8 (cun-seg.onnx + vocab.json)
node example.mjs cun-seg-lite.onnx vocab-lite.json        # lite INT8
node example.mjs cun-seg-nano.onnx vocab-nano.json        # nano INT8
node example.mjs cun-seg-max.onnx vocab.json              # balanced FP32
node check_featurize.mjs   # no ONNX needed: JS featurization vs tests/golden.json (exit 0 = parity)
```

Copy `featurize.mjs` + `blake2b.mjs` + the profile's ONNX/vocab pair into
your own project; nothing else is required. Model files are resolved from
`../../models/` relative to this folder (adjust `modelDir` when copying).
Browser/WASM consumers: see `../browser/index.html` (reuses the same
`featurize.mjs`). Full multi-platform guide: `../../docs/INTEGRATION.md`.
