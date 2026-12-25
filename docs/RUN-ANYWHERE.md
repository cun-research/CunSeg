# CunSeg — run anywhere

One artifact set, two engines:
- **Neural ONNX** (`cun-seg*.onnx`, opset 17, standard ops, no custom operators). Runs in any ONNX Runtime
  binding; this guide is mostly about it.
- **Native** (`cun-seg.bin`): a port of the RDRsegmenter rules, giving the same output as the teacher. It is the default for the Python wrapper
  (`mode="auto"`) and the `cunseg` CLI. A Rust binary lives in `native-core/` (GitHub release zip).

ONNX steps, the same everywhere: split, chunk and featurize ([`ONNX_CONTRACT.md`](ONNX_CONTRACT.md)) → run → argmax → forced-B decode → words joined with `_` → output step.

## 1. Platform × runtime matrix

✅ verified in release QA (Python/Node end-to-end; Rust/C#/Java via the `examples/*` parity harnesses) · 📄 documented, not CI-verified · — not available

| Runtime | Windows | macOS | Linux x64 / arm64 | Android | iOS | Browser |
|---|---|---|---|---|---|---|
| Python `onnxruntime` + `cunseg` wrapper | 📄 | 📄 | ✅ / 📄 | — | — | — |
| Node `onnxruntime-node` (`examples/node`) | 📄 | 📄 | ✅ / 📄 | — | — | — |
| Browser `onnxruntime-web` (`examples/browser`) | — | — | — | — | — | 📄 example, not browser-verified |
| Rust `ort` (neural) | ✅ | 📄 | ✅ / 📄 | 📄 | 📄 | — |
| Rust native (`native-core/`, no ORT) | 📄 `cargo build` | 📄 `cargo build` | ✅ prebuilt / 📄 | — | — | — |
| C# `Microsoft.ML.OnnxRuntime` | 📄 | 📄 | ✅ / 📄 | 📄 (.NET MAUI) | 📄 (.NET MAUI) | — |
| Java `ai.onnxruntime` | 📄 | 📄 | ✅ / 📄 | 📄 (`onnxruntime-android`) | — | — |
| C/C++ ORT API | 📄 | 📄 | 📄 | 📄 | 📄 | — |

Electron: use the Node path in the main process; the renderer calls it over IPC. React Native is planned (`PLATFORMS.md`).

## 2. Artifacts: vocab pairing is part of the contract

| File | Profile | Precision | ≈Size | Paired vocab | Hash buckets |
|---|---|---|---:|---|---:|
| `cun-seg.onnx` | balanced (**default**) | INT8 static (QDQ) | 2.1 MB | `vocab.json` | 4096 |
| `cun-seg-lite.onnx` | lite | INT8 static (QDQ) | 1.1 MB | `vocab-lite.json` | 1024 |
| `cun-seg-nano.onnx` | nano (edge) | INT8 static (QDQ) | 0.66 MB | `vocab-nano.json` | 512 |
| `cun-seg-max.onnx` | balanced | FP32 | 8 MB | `vocab.json` | 4096 |
| `cun-seg.bin` | native rules | — | 0.17 MB | — | — |

A wrong vocab **does not raise an error**: it silently corrupts the OOV ids. Exact bytes and SHA-256: `models/manifest.json`.
Older docs call the FP32 file `cun-seg-fp32.onnx`; the wrapper accepts `profile="fp32"` as an alias of `max`.

## 3. Download the models (Hugging Face `cun-research/CunSeg`)

```bash
pip install -U huggingface_hub
hf download cun-research/CunSeg --local-dir models           # older hub: huggingface-cli download ...
python -c "from huggingface_hub import snapshot_download as d; print(d('cun-research/CunSeg', local_dir='models'))"
git lfs install                                              # git route (needs git-lfs)
git clone https://huggingface.co/cun-research/CunSeg cunseg-hf
```
curl on macOS / Linux:
```bash
mkdir -p models && for f in cun-seg.onnx cun-seg-lite.onnx cun-seg-nano.onnx cun-seg.bin \
    vocab.json vocab-lite.json vocab-nano.json manifest.json; do
  curl -fL -o "models/$f" "https://huggingface.co/cun-research/CunSeg/resolve/main/$f"; done
sha256sum models/*.onnx models/*.bin       # macOS: shasum -a 256 ... -> compare with manifest.json
```
curl on Windows (PowerShell). Use `curl.exe`, not the PowerShell `curl` alias:
```powershell
New-Item -ItemType Directory -Force models | Out-Null
foreach ($f in "cun-seg.onnx","cun-seg-lite.onnx","cun-seg-nano.onnx","cun-seg.bin",
               "vocab.json","vocab-lite.json","vocab-nano.json","manifest.json") {
  curl.exe -fL -o "models\$f" "https://huggingface.co/cun-research/CunSeg/resolve/main/$f" }
Get-FileHash models\*.onnx -Algorithm SHA256
```
If you need bit-stable files, pin them by SHA-256 (`SHA256SUMS`, `manifest.json`).

## 4. Python (reference, verified)

macOS / Linux (bash):
```bash
git clone https://github.com/cun-research/CunSeg && cd CunSeg
python3 -m venv .venv && . .venv/bin/activate          # Python >= 3.10
pip install -U pip && pip install .                    # pulls numpy + onnxruntime>=1.17
echo "hà nội là thủ đô của việt nam" | python -m cunseg   # CLI = auto mode -> native engine
python examples/python/example.py                      # native + neural profiles
```
Windows (PowerShell 5.1 or 7):
```powershell
git clone https://github.com/cun-research/CunSeg; cd CunSeg
py -3 -m venv .venv                                    # or: python -m venv .venv
.\.venv\Scripts\python -m pip install -U pip; .\.venv\Scripts\python -m pip install .
$env:PYTHONUTF8 = "1"                                  # UTF-8 stdin/stdout for Python
$OutputEncoding = [Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
"hà nội là thủ đô của việt nam" | .\.venv\Scripts\python -m cunseg
.\.venv\Scripts\python examples\python\example.py
```
API:
```python
from cunseg import Segmenter
with Segmenter(mode="neural", threads=1) as m:                      # balanced INT8 ONNX
    print(m.segment("hà nội là thủ đô của việt nam"))
    print(m.segment_words("Học sinh đi học bằng xe đạp."))
    print([vars(s) for s in m.segment_offsets("Học sinh đi học.")])
nano = Segmenter(model_dir="models", mode="neural", profile="nano", threads=1)  # balanced|lite|nano|max
exact = Segmenter(mode="native")                                    # same output as the RDR teacher
```
`pip install .` bundles every profile; from a checkout or an HF snapshot pass `model_dir=`. The wrapper picks the paired vocab itself.
You can also set `CUNSEG_MODEL_DIR`. An explicit path or profile that doesn't resolve raises an error; it never silently falls back.

## 5. Node.js (verified)

```bash
cd examples/node && npm install                       # onnxruntime-node ^1.20 (Node 18+ LTS)
node example.mjs                                      # balanced: cun-seg.onnx + vocab.json
node example.mjs cun-seg-lite.onnx vocab-lite.json    # always pass the paired vocab
node example.mjs cun-seg-nano.onnx vocab-nano.json
node check_featurize.mjs                              # vs tests/golden.json and examples/fixture.json, exit 0 = parity
```
```powershell
cd examples\node; npm install
node example.mjs
node example.mjs cun-seg-lite.onnx vocab-lite.json
node check_featurize.mjs
```
`featurize.mjs` plus `blake2b.mjs` is the whole contract in plain JS (Node `crypto` can't produce the 8-byte BLAKE2b digest).
To embed it, copy those two files with the ONNX/vocab pair; model files load from `../../models/`.

## 6. Browser (`onnxruntime-web`, example provided, not browser-verified)

```bash
python3 -m http.server 8000      # from the repo root (Windows: py -3 -m http.server 8000)
# open http://localhost:8000/examples/browser/
```
The page loads `onnxruntime-web@1.20.0` from jsDelivr and reuses `examples/node/featurize.mjs`. For more than one thread,
serve `ort-wasm-simd-threaded.wasm` from the same origin (`wasmPaths`) with COOP/COEP; otherwise it runs on 1 thread.

## 7. Contract in one screen (Rust / C# / Java / C++)

| Input | dtype | shape | content |
|---|---|---|---|
| `syll_ids` | int64 | [B,T] | 0 = pad · vocab id of the lowercased syllable · OOV hash id |
| `char_ids` | int64 | [B,T,16] | `vocab.chars` ids of the lowercased syllable, ≤16 chars, 0 = pad/unknown |
| `char_mask` | float32 | [B,T,16] | 1 for real char positions |
| `feats` | float32 | [B,T,**6**] | has_digit, has_non_alnum, is_titlecase, is_upper, mixed_alnum, hyphenated (syllable of the model view) |
| `mask` | float32 | [B,T,1] | 1 = real syllable, 0 = pad |

- **Output:** `logits` float32 [B,T,2]. Column 0 = B (begins a word), column 1 = I (continues it).
- **`feats` width:** 6 for every shipped file; read it from the session's input shape if you embed another graph.
- **Syllables:** NFC → split on whitespace → in each token, URLs, e-mails, domains, file names and @handles stay whole →
  the leading LEAD-set run and the trailing TRAIL-set run **each become their own syllable**, except that a `%` after a digit
  and a `.` after a listed abbreviation stay attached (`12,5%`, `TP.`) → marks between syllables are cut (`đi,về`, `đẹp.Mai`,
  `và/hoặc`, `quá❤️`). A number stays with its unit (`20.000đ`). Exact sets and rules in `ONNX_CONTRACT.md`, step 3
  (changed in v1.2.0). Punctuation is kept, unlike CunCAPU.
- **Model view (new in v1.2.0):** a chunk in Title Every Word, rAnDoM or ALL CAPS spelling goes to the model in lowercase; the output keeps the surface.
- **Lookup (changed in v1.2.0):** zero-width characters are dropped, and `quáaaa` is looked up as `quá` when only that is in the vocabulary.
- **OOV id:** `1 + len(vocab.syll) + u64_le(blake2b(utf8(lower), digest_size=8)) % hash_buckets`. The modulo is unsigned, and `hash_buckets` comes from the **paired** vocab.
- **Chunks:** at most 512 syllables. Once a chunk has at least 16 syllables, prefer breaking after a `.`/`?`/`!` syllable.
  A line break (`\n`) always starts a new chunk and forces B, unless the next line starts with a lowercase letter (new in v1.1.0).
- **Decode:** argmax, then force B on the first syllable, on punctuation-only syllables, on the syllable right after
  one or after an attached `%`/`.` syllable, and on both sides of a syllable with `://` (no exceptions since v1.2.0).
  Words are maximal B→I… runs joined with `_`, keeping the original surface.
- **Output step (new in v1.1.0):** punctuation-only words are split into single marks (`),` → `)` `,`; `...` stays whole) and trailing `…` and `'`
  are taken off words. Exact pattern in `ONNX_CONTRACT.md`, code in `outputWords` of `featurize.mjs`.
- **Empty or whitespace-only input:** return empty output and don't call the model.

Each harness reads the texts in `examples/fixture.json` (written by the Python reference, `python examples/make_fixture.py`), runs its own port of the contract and the shipped model, and must reproduce every syllable, model input, argmax, word and BLAKE2b OOV id (exit 0). The ports are `examples/rust/src/featurize.rs`, `examples/csharp/Featurize.cs` and `examples/java/Featurize.java`. The snippets below show the session, tensor and output code.

Rust (verified: `examples/rust`, `cargo run --release`; ONNX call on Windows 11 x64 / MSVC, port and call on Linux x64 with `features = ["load-dynamic"]` and `ORT_DYLIB_PATH`. On Linux the default `download-binaries` build also needs `pkg-config` + `libssl-dev`):
```rust
// Cargo.toml: ort = "=2.0.0-rc.10", blake2 = "0.10", unicode-normalization = "0.1", unicode-properties = "0.1"
use ort::{session::Session, value::Tensor};
use blake2::{Blake2bVar, digest::{Update, VariableOutput}};
fn oov_id(lower: &str, n_vocab: u64, buckets: u64) -> i64 {
    let mut h = Blake2bVar::new(8).unwrap(); h.update(lower.as_bytes());
    let mut d = [0u8; 8]; h.finalize_variable(&mut d).unwrap();
    (1 + n_vocab + u64::from_le_bytes(d) % buckets) as i64
}
let mut s = Session::builder()?.with_intra_threads(1)?.commit_from_file("models/cun-seg.onnx")?;
let t = syll_ids.len();                                           // one chunk, t <= 512
let out = s.run(ort::inputs![
    "syll_ids"  => Tensor::from_array(([1, t], syll_ids))?,       // Vec<i64>
    "char_ids"  => Tensor::from_array(([1, t, 16], char_ids))?,   // Vec<i64>
    "char_mask" => Tensor::from_array(([1, t, 16], char_mask))?,  // Vec<f32>
    "feats"     => Tensor::from_array(([1, t, 6], feats))?,       // Vec<f32>
    "mask"      => Tensor::from_array(([1, t, 1], mask))?,        // Vec<f32>
])?;
let (_, logits) = out["logits"].try_extract_tensor::<f32>()?;    // flat 1*t*2
let inside: Vec<bool> = (0..t).map(|i| logits[2 * i + 1] > logits[2 * i]).collect();
```
C# (verified: `examples/csharp`, `dotnet run -c Release`, .NET 8, Linux x64):
```csharp
// dotnet add package Microsoft.ML.OnnxRuntime ; BLAKE2b-8: dotnet add package SauceControl.Blake2Fast (Blake2Fast.Blake2b.ComputeHash(8, bytes))
using System.Linq; using Microsoft.ML.OnnxRuntime; using Microsoft.ML.OnnxRuntime.Tensors;
using var s = new InferenceSession("models/cun-seg.onnx", new SessionOptions { IntraOpNumThreads = 1 });
int T = syllIds.Length;                                           // one chunk, T <= 512
var feed = new List<NamedOnnxValue> {
  NamedOnnxValue.CreateFromTensor("syll_ids",  new DenseTensor<long>(syllIds,   new[] {1, T})),
  NamedOnnxValue.CreateFromTensor("char_ids",  new DenseTensor<long>(charIds,   new[] {1, T, 16})),
  NamedOnnxValue.CreateFromTensor("char_mask", new DenseTensor<float>(charMask, new[] {1, T, 16})),
  NamedOnnxValue.CreateFromTensor("feats",     new DenseTensor<float>(feats,    new[] {1, T, 6})),
  NamedOnnxValue.CreateFromTensor("mask",      new DenseTensor<float>(mask,     new[] {1, T, 1})) };
using var res = s.Run(feed);
var logits = res.First(r => r.Name == "logits").AsTensor<float>();   // [1,T,2]; I if logits[0,t,1] > logits[0,t,0]
// feats dim: s.InputMetadata["feats"].Dimensions[2] ; OOV: ReadUInt64LittleEndian(digest) % (ulong)buckets
```
Java (verified: `examples/java/run.sh`, JDK 17, Linux x64):
```java
// Maven com.microsoft.onnxruntime:onnxruntime (Android: onnxruntime-android); BouncyCastle Blake2bDigest(64)
OrtEnvironment env = OrtEnvironment.getEnvironment();
OrtSession.SessionOptions so = new OrtSession.SessionOptions(); so.setIntraOpNumThreads(1);
try (OrtSession s = env.createSession("models/cun-seg.onnx", so)) {
  long T = syllIds.length;                                        // one chunk, T <= 512
  Map<String, OnnxTensor> feed = Map.of(
    "syll_ids",  OnnxTensor.createTensor(env, LongBuffer.wrap(syllIds),   new long[]{1, T}),
    "char_ids",  OnnxTensor.createTensor(env, LongBuffer.wrap(charIds),   new long[]{1, T, 16}),
    "char_mask", OnnxTensor.createTensor(env, FloatBuffer.wrap(charMask), new long[]{1, T, 16}),
    "feats",     OnnxTensor.createTensor(env, FloatBuffer.wrap(feats),    new long[]{1, T, 6}),
    "mask",      OnnxTensor.createTensor(env, FloatBuffer.wrap(mask),     new long[]{1, T, 1}));
  try (OrtSession.Result r = s.run(feed)) {                       // close feed tensors afterwards
    float[][][] logits = (float[][][]) r.get("logits").get().getValue();   // [1][T][2]
  }
}
// OOV: 8-byte digest LE -> Long.remainderUnsigned(v, hashBuckets); NFC: Normalizer.normalize(s, Normalizer.Form.NFC)
```
C/C++: ORT C/C++ API with the same tensors; NFC via ICU, BLAKE2b-8 via libb2 ([`INTEGRATION.md`](INTEGRATION.md)).

## 8. Performance tuning

CPU, 1 thread, full Python `segment()` call, p50 per short sentence (README has long-text throughput).

| Model | p50 ms / sentence | Silver-test word F1 |
|---|---:|---:|
| `cun-seg.onnx` (balanced) | ~0.65 | 0.9990 |
| `cun-seg-lite.onnx` | ~0.49 | 0.9991 |
| `cun-seg-nano.onnx` | ~0.42 | 0.9981 |

- **Threads:** use 1 intra-op thread per session (`Segmenter(threads=1)`, the default since v1.1.0; 0 = ONNX Runtime default; `SetIntraOpNumThreads(1)`, `with_intra_threads(1)`,
  `setIntraOpNumThreads(1)`). For more throughput, add processes or workers, one session each. Sessions are not guaranteed
  thread-safe in every binding.
- **Profile:** balanced is the default. `lite` is about half the size with almost the same F1. `nano` is the smallest and fastest, for edge devices.
  `max` (FP32) is for reference. Use `mode="native"` when you need the teacher's exact (VnCoreNLP-compatible) tokens.
- **Static INT8 = batch-safe:** fixed QDQ activation scales mean batched and batch=1 runs give identical labels.
  Pad with `syll_ids=0` and `mask=0`. Since v1.1.0 the reference sorts chunks by length and runs up to 8 per call (about 15% faster).
- **Warm-up:** create the session once at startup and run one dummy call (e.g. `"xin chào"`) before serving. Reuse it; never create a session per request.
- **Browser:** WASM stays single-threaded without COOP/COEP. Prefer lite or nano for page weight.

## 9. Parity checklist (`tests/golden.json`)

Each case is `{text, syllables, labels, words, words_native, spans}`, generated from the shipped artifacts at release time.
- [ ] `syllables`: your splitter matches (JS: `node examples/node/check_featurize.mjs`, exit 0).
- [ ] Decoder: `labels` (raw argmax) plus line starts and the output step give `words`, no model needed (same Node check).
- [ ] Neural port on the **balanced** profile: `words` and `spans` match.
- [ ] Native port (`cun-seg.bin`): `words_native` matches.
- [ ] Lite/nano ports: compare against the Python wrapper on the same `profile` (golden `words` come from balanced).
- [ ] Vocab pairing: lite uses `vocab-lite.json` (1024 buckets), nano uses `vocab-nano.json` (512).
- [ ] `feats` width comes from the session (6); the forced-B rules, the 512 / `.?!`≥16 chunk rule and the line-break rule are implemented.
- [ ] NFD input (e.g. typed on macOS) segments the same as NFC.

Reference suite: `pip install pytest && pytest tests -q`.

## 10. Troubleshooting

- OOV-heavy text is wrong only on lite or nano → the vocab pairing is wrong.
- The `feats` run fails with `Expected: N` → the graph's feature width differs; slice `feats` to the session's width.
- Words differ at chunk seams on long text → your chunk rule differs from the reference.
- Neural output differs from VnCoreNLP on names or OOV words → this is expected; use `mode="native"` for exact parity.
