# CunSeg integration guide (GitHub + Hugging Face, all platforms)

One model set, three channels, identical bytes:

| Channel | What you get | Get it |
|---|---|---|
| GitHub Release `v1.2.0` | `cun-seg-v1.2.0.zip`: full repo (Python wrapper, Node example, native Rust core, docs, models) | <https://github.com/cun-research/CunSeg/releases> |
| Hugging Face `cun-research/CunSeg` | model files only (+ licenses, card, checksums) | <https://huggingface.co/cun-research/CunSeg> |
| PyPI-style (`pip install .` from the GitHub tree/zip) | Python package with models bundled at build time | `pip install .` in the extracted zip |

Always verify downloads against `SHA256SUMS` / `manifest.json` in the channel
you used. All channels carry the *same* `v1.2.0` artifacts; pin by checksum
if you need bit-stable reproducibility.

## The artifact set (every channel, same layout)

```
cun-seg.onnx          balanced INT8-static ONNX (recommended, "gốc")
cun-seg-max.onnx      balanced FP32 ONNX (identical architecture, no quantization)
cun-seg-lite.onnx     lite INT8-static ONNX (nén vừa, smaller architecture)
cun-seg-nano.onnx     nano INT8-static ONNX (nén nhỏ nhất, edge)
cun-seg.bin           native rule engine (RDRsegmenter port, teacher-exact)
vocab.json            balanced/fp32 vocabulary -> pairs with cun-seg.onnx, cun-seg-max.onnx
vocab-lite.json       lite vocabulary          -> pairs ONLY with cun-seg-lite.onnx
vocab-nano.json       nano vocabulary          -> pairs ONLY with cun-seg-nano.onnx
config.json / config-lite.json / config-nano.json / manifest.json
```

**Vocab pairing is part of the contract.** Balanced uses 4096 hash buckets,
lite uses its own hash space with its own syllable table. Feeding
`vocab.json` to the lite graph silently corrupts OOV syllable ids
(out-of-embedding-range buckets). Each profile declares its vocab file in `manifest.json`; the
Python wrapper resolves it automatically (see below).

## Python

### Option A — wrapper (recommended)

```python
from cunseg import Segmenter

m = Segmenter()                                    # auto: native if cun-seg.bin present
m = Segmenter(mode="neural")                       # balanced INT8
m = Segmenter(mode="neural", profile="lite")       # lite INT8 + vocab-lite.json
m = Segmenter(mode="neural", profile="max")        # balanced FP32
m = Segmenter(model_dir="path/to/models")          # any copied models/ directory
m = Segmenter(model_path="path/to/cun-seg-lite.onnx")     # vocab resolved next to the file

print(m.segment("hà nội là thủ đô của việt nam"))
print(m.segment_words("Học sinh đi học bằng xe đạp."))
print([vars(s) for s in m.segment_offsets("Học sinh đi học.")])
print(m.segment_batch(["xe đạp mới", "sách giáo khoa"]))
m.close()
```

`pip install .` bundles the models into the wheel (single source in
`models/` at repo root; `setup.py` copies at build time). No-arg
`Segmenter()` then finds them. Environment override:
`CUNSEG_MODEL_DIR=/path/to/models`.

### Option B — ONNX Runtime directly (any language)

Implement `docs/ONNX_CONTRACT.md`:
NFC → whitespace tokens → syllables (URLs, e-mails and handles stay whole, punctuation
at the edges and between syllables is split off) → chunks → model view → per-syllable
features → tensors → argmax → forced-B decoding → output
step that splits punctuation marks. Implementations to copy:
`src/cunseg/features.py` (Python, the reference), `examples/node/featurize.mjs`,
`examples/java/Featurize.java`, `examples/csharp/Featurize.cs`,
`examples/rust/src/featurize.rs`. Each has a parity check against `examples/fixture.json`.
Rules that matter in practice:

- INT8 files are statically quantized (fixed scales): batching is safe.
- Chunk at 512 syllables, preferring breaks after `.`/`?`/`!` once a chunk
  has ≥16 syllables.
- `feats` is 6-dim for every shipped artifact (read the input shape from
  your session if you embed your own graph).

### From Hugging Face with Python

```python
from huggingface_hub import snapshot_download
d = snapshot_download("cun-research/CunSeg")   # or: hf download cun-research/CunSeg
from cunseg import Segmenter
m = Segmenter(model_dir=d, mode="neural")
```

## Node.js / Electron (verified)

```bash
cd examples/node
npm install onnxruntime-node
node example.mjs                                            # balanced
node example.mjs cun-seg-lite.onnx vocab-lite.json    # nén vừa (lite)
node check_featurize.mjs   # dependency-free parity vs tests/golden.json (exit 0 = match)
```

`featurize.mjs` is the whole contract in plain JS (NFC, split, blake2b OOV
hash — vendored in `blake2b.mjs`, because Node's `crypto` blake2b512 cannot
produce the 8-byte digest the contract requires — features, chunking,
decoding). Copy it into your project together with the two model files; no
other files are needed. For Electron, run the same code in the main process
(`onnxruntime-node` is a native addon; the renderer should call it over IPC).

## Browser / WebAssembly (example provided, not yet verified in a browser)

`examples/browser/index.html` loads `onnxruntime-web` from CDN and reuses
`examples/node/featurize.mjs` (serve the repo root statically, e.g.
`python3 -m http.server`). Notes: `ort-wasm-simd-threaded.wasm` must be
served same-origin for multithreading; keep chunking identical.
Status in `docs/PLATFORMS.md` is marked accordingly — this path is a
documented integration route, not a tested claim.

## Rust

Two options:

1. **Native engine — shipped.** `native-core/` contains a standalone Rust
   binary reading `cun-seg.bin` (`bin/cun-seg-linux-x86_64` prebuilt for
   Linux x86-64; build others with `cargo build --release` in that dir).
   Byte-identical output to the Python native engine on `tests/golden.json`
   (see `tests/test_public_api.py::test_rust_core_golden_parity`). No ONNX
   Runtime needed; ideal for CLIs and services that want teacher-exact
   tokenization.
2. **Neural ONNX via the `ort` crate.** Featurize per the contract
   (blake2b with 8-byte digest; do not truncate blake2b512), then run inputs
   `syll_ids/char_ids/char_mask/feats/mask` → `logits`, argmax + forced-B decode + output step.
   `examples/rust/src/featurize.rs` has all of it except the session; `main.rs` next to it runs the model.

## C / C++

Link ONNX Runtime C/C++ API, implement the contract featurization (NFC via
ICU or equivalent; blake2b-8 via libb2 or a vendored implementation; the
exact character sets and rules are in `docs/ONNX_CONTRACT.md`;
`examples/rust/src/featurize.rs` shows them without regular expressions).
Contract traps are identical everywhere: 512-chunking,
profile-vocab pairing.

## Java / JVM

Use ONNX Runtime Java (`com.microsoft.onnxruntime:onnxruntime`) with the
the contract featurization in `examples/java/Featurize.java` (`MessageDigest`
does **not** offer blake2b, so it uses BouncyCastle `Blake2bDigest(64)` for the
8-byte output). The native engine alternative: `cun-seg.bin` is also
consumable... (the Python/Rust ports are the shipped native runtimes;
a JVM port is not shipped — use ONNX Java for neural, or call the Rust
binary as a subprocess for teacher-exact native behavior).

## Go

`github.com/microsoft/onnxruntime` (cgo) or a WASM runtime; featurize per
contract (`golang.org/x/text/unicode/norm` for NFC, `lukechampine.com/blake2b`
with custom output size). Same contract traps apply.

## Docker / server deployment

Copy a models directory into your image and run any of the runtimes above
behind your API. There is no server in this repo by design: the artifact is
~2 MB (balanced INT8) / ~1 MB (lite) and runs in-process on CPU with
no network, JVM, or GPU. If you wrap it in HTTP, keep the wrapper stateless
per request and reuse one `Segmenter`/session per process (sessions are
not guaranteed thread-safe across all runtimes).

## Relocating the model

Copy the profile's ONNX + its vocab file (+ `manifest.json` if you want
checksums) anywhere — app assets, embedded bytes (ORT loads from memory in
most bindings), read-only bundle. No absolute path is baked into the graph
or the wrapper. Point your loader at the file; the Python wrapper resolves
`vocab-lite.json` automatically for `cun-seg-lite.onnx`.

## Versioning note

Checksums in `manifest.json` / `SHA256SUMS` are the source of truth for the
files you hold. Consumers that need immutable bits should mirror the files and
pin SHA-256.
