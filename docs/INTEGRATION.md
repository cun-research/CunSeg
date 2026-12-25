# Use CunSeg

One library in Rust (`rust/`) does all of the work: it splits the text, runs the model and joins the words. It needs no
ONNX Runtime, no Java and no network. Everything below is the same code and gives the same words.

| You have | Take | From |
|---|---|---|
| Python 3.10+, Linux x86-64 or Windows x64 | the wheel, models included | [release](https://github.com/cun-research/CunSeg/releases) |
| Windows x64, no Python | `cunseg-<version>-windows-x64.zip`: `cunseg.exe`, `cunseg.dll`, `cunseg.h`, models | release |
| Android ARM64 | `cunseg-<version>-android-arm64.zip`: `libcunseg.so`, the program `cunseg`, `cunseg.h`, models | release |
| Browser, Node.js, Electron | `cunseg.wasm` and `examples/web/cunseg.mjs` | release, this repository |
| Rust | the crate in `rust/` | this repository |
| Another platform | `cargo build --release` in `rust/`, or run the ONNX file yourself | this repository |

Only the models: [Hugging Face](https://huggingface.co/cun-research/CunSeg), `hf download cun-research/CunSeg --local-dir models`.

## Models

| File | Profile | Its vocabulary |
|---|---|---|
| `cun-seg.onnx` | balanced (default) | `vocab.json` |
| `cun-seg-max.onnx` | max | `vocab.json` |
| `cun-seg-lite.onnx` | lite | `vocab-lite.json` |
| `cun-seg-nano.onnx` | nano | `vocab-nano.json` |
| `cun-seg.bin` | native: rules instead of a network | none |

Keep a model and its vocabulary in one folder and never mix those of two releases or profiles. Sizes and SHA-256:
`manifest.json`. A model that is asked for and not found is an error, another one never takes its place.

## Python

```bash
pip install cunseg-<version>-cp310-abi3-<platform>.whl     # or `pip install .` here, which needs Rust
```

```python
from cunseg import Segmenter

m = Segmenter()                    # balanced; profile="lite", "nano", "max"
m.segment("Học sinh đi học.")      # 'Học_sinh đi học .'
m.segment_words("Học sinh đi học.")
m.segment_offsets("Học sinh đi học.")          # words with their place in the text
Segmenter(threads=0).segment_batch(texts)      # on all of the processor
Segmenter(model_dir="models", profile="lite")  # your own folder; also $CUNSEG_MODEL_DIR
Segmenter(mode="native")                       # the rules: the words of RDRsegmenter / VnCoreNLP
```

Threads may share one `Segmenter`.

## Command line

`cunseg` comes with the wheel and with the Windows and Android packages. The program looks for the folder `models` beside itself.

```bash
echo "Học sinh đi học." | cunseg
cunseg --profile lite --threads 0 in.txt > out.txt         # one line in, one line out
cunseg --json in.txt                                       # or --offsets; `cunseg --help` lists the rest
```

Files are UTF-8. In an old Windows console run `chcp 65001` first. On Android the program runs in Termux or `adb shell`,
from a folder that allows programs (`$HOME` in Termux, `/data/local/tmp` with adb).

## C, C++ and every language that can call C

`cunseg.h` has five functions; link `cunseg.dll` or `libcunseg.so`.

```c
cunseg *m = cunseg_load("models");             /* NULL: no such model */
char *words = cunseg_segment(m, "Học sinh đi học.");
puts(words);
cunseg_free_text(words);
cunseg_free(m);
```

One `cunseg` belongs to one thread at a time; load one per thread. `cunseg_from_bytes` takes the contents of the files, for
apps that keep them inside of their package.

- **C#**: `examples/csharp/Segmenter.cs`, with `cunseg.dll` beside your program.
- **Java, Kotlin, Android**: `examples/java/Segmenter.java` with [JNA](https://github.com/java-native-access/jna). In an
  Android app put `libcunseg.so` in `src/main/jniLibs/arm64-v8a/`, use `net.java.dev.jna:jna:<version>@aar`, and copy the
  models from the assets to `getFilesDir()`.

## Browser, Node.js, Electron

```js
import { load } from './cunseg.mjs';
const segment = await load(wasm, onnx, vocab);     // contents of cunseg.wasm, cun-seg.onnx, vocab.json
segment('Học sinh đi học.');
```

`examples/web/index.html` is a page, `examples/web/example.mjs` a Node program. The model runs in the page itself: no
server sees the text. For long texts put it in a Web Worker.

## Rust

```toml
cunseg = { git = "https://github.com/cun-research/CunSeg", tag = "v<version>" }
```

```rust
let mut m = cunseg::Segmenter::load("models")?;    // clone() for another thread: it shares the model
println!("{}", m.segment("Học sinh đi học.")?);
```

## The ONNX file in your own runtime

The files are plain ONNX (opset 17) and run in ONNX Runtime. What goes in and what to do with the result:
[ONNX_CONTRACT.md](ONNX_CONTRACT.md). `tests/golden.json` has texts with the right output to compare with.

## What was tried

Linux x86-64: wheel, program, C, C#, Java and Node.js examples. Windows x64: tests, wheel and program on every release.
Android ARM64: program and library on a phone. The web module: in Node.js on Linux and Android; the example page was not opened in a browser. Everything else should work and was not tried.
