# CunSeg — Vietnamese word segmentation (ONNX + native rule engine)

Lightweight Vietnamese word segmentation, VnCoreNLP/RDRsegmenter-compatible,
offline-first. Two engines, one artifact set:

- **Native** (`cun-seg.bin`, default in the Python wrapper): rule port of the
  Apache-2.0 RDRsegmenter — **exact teacher parity by construction** on every
  measured corpus. Use it when token-ID compatibility matters.
- **Neural ONNX**: syllable embedding + char multi-kernel CNN + dilated TCN
  (7 blocks, dilations 1–64, receptive field ±127 syllables), B/I tagging,
  distilled from the same Apache-2.0 teacher.

[Model on Hugging Face](https://huggingface.co/cun-research/CunSeg) · [Tiếng Việt](README.vi.md) · [Integration guide (all platforms)](docs/INTEGRATION.md) · [Run anywhere (Win/macOS/Linux/Android/iOS/Web)](docs/RUN-ANYWHERE.md)

<!-- RESULTS:START -->
### Results (word-F1, frozen test sets, never trained on)

| Test set | balanced | lite | nano |
|---|---:|---:|---:|
| silver_test (teacher held-out) | 0.9990 | 0.9991 | 0.9981 |
| hard12_lower (12 essays, lowercase) | 0.9979 | 0.9979 | 0.9960 |
| wiki_test (Wikipedia, held-out articles) | 0.9900 | 0.9894 | 0.9871 |
| web_test (**web, out-of-domain** (FineWeb-2 test split)) | 0.9925 | 0.9917 | 0.9882 |
| oov (sentences with out-of-vocabulary syllables) | 0.9977 | 0.9986 | 0.9986 |
| UD-VTB gold | 0.9736 | 0.9752 | 0.9730 |
| UD-TueCL gold | 0.9037 | 0.9011 | 0.9021 |
| UDD gold92 | 0.8395 | 0.8333 | 0.8286 |

Against PyVi, Underthesea and Stanza on the same data: see the comparison table below.

Against VnCoreNLP / RDRsegmenter on 63 hand-annotated sentences (gold63):

| Backend | word-F1 | exact | warm ms/sentence | cold start |
|---|---:|---:|---:|---:|
| VnCoreNLP (Java, GPL) | 0.8422 | 0.413 | 0.254 | 20.92 s |
| RDRsegmenter (Java, Apache-2.0) | 0.8422 | 0.413 | 0.421 | — |
| CunSeg native (`cun-seg.bin`) | 0.8422 | 0.429 | — | — |
| CunSeg balanced INT8 (`cun-seg.onnx`) | 0.8419 | 0.444 | 0.831 | 0.183 s |

CPU speed, 1 thread, full `segment()` call:

| Profile | short sentence p50 | long text |
|---|---:|---:|
| balanced | 0.65 ms | 40,876 syllables/s |
| lite | 0.49 ms | 56,487 syllables/s |
| nano | 0.42 ms | 64,410 syllables/s |

Unusual inputs (reference = the native engine on the same transformed text), word-F1:

| Group | balanced | lite | nano |
|---|---:|---:|---:|
| nfd_input | 1.0000 | 0.9991 | 0.9973 |
| random_case | 0.8470 | 0.8438 | 0.8346 |
| upper_all | 0.9963 | 0.9975 | 0.9958 |
| title_every | 0.9140 | 0.9326 | 0.9029 |
| no_diacritics | 0.9991 | 0.9985 | 0.9982 |
| no_space_punct | 0.9939 | 0.9914 | 0.9897 |
| elongated_chat | 0.9963 | 0.9974 | 0.9940 |
| line_broken | 0.9810 | 0.9788 | 0.9774 |
| dialogue_dash | 0.9983 | 0.9992 | 0.9983 |
| markdown_code | 0.9017 | 0.9026 | 0.9026 |
| numbers | 1.0000 | 1.0000 | 1.0000 |
| address_phone | 0.9992 | 0.9992 | 0.9992 |
| codeswitch | 1.0000 | 0.9994 | 0.9988 |
| emoji_social | 0.9983 | 0.9993 | 0.9984 |

Training: distilled from the native (RDR, teacher-exact) engine on ~1.2M real Wikipedia/web sentences plus transformed variants (random case, markdown, numbers, addresses, missing spaces). INT8 files are statically quantized (QDQ): batched runs give the same labels as batch=1.
<!-- RESULTS:END -->

## Cún Research

Small, offline-first Vietnamese NLP models: distillation from strong teachers
into lightweight ONNX students, reproducible training, no server required.

## Artifact set (identical in GitHub Release zip and on Hugging Face)

| File | Profile | Paired vocab |
|---|---|---|
| `cun-seg.onnx` | balanced INT8-static (**recommended**, "gốc") | `vocab.json` |
| `cun-seg-max.onnx` | balanced FP32 | `vocab.json` |
| `cun-seg-lite.onnx` | lite INT8-static (nén vừa, smaller arch) | `vocab-lite.json` |
| `cun-seg-nano.onnx` | nano INT8-static (nén nhỏ nhất, edge) | `vocab-nano.json` |
| `cun-seg.bin` | native RDR-compatible rules | — |

Vocab pairing is contractual (each profile has its own hash space);
`manifest.json` declares it with SHA-256 checksums. The Python wrapper
enforces it via `profile=`.

## Installation & quick start (Python)

```bash
pip install .          # from this repo or the GitHub Release zip; models bundle into the wheel
```

```python
from cunseg import Segmenter

m = Segmenter()                                   # auto: native engine (teacher-exact)
print(m.segment("hà nội là thủ đô của việt nam"))

n = Segmenter(mode="neural")                      # balanced INT8 ONNX
c = Segmenter(mode="neural", profile="lite")       # nén vừa
z = Segmenter(mode="neural", profile="nano")       # nén nhỏ nhất
print(n.segment("Học sinh đi học bằng xe đạp."))
print([vars(s) for s in n.segment_offsets("Học sinh đi học.")])
```

Non-Python runtimes (Node.js **verified**, browser/WASM example, Rust
native binary **verified**, C++/Java/Go documented paths): see
[docs/INTEGRATION.md](docs/INTEGRATION.md) and the language-neutral
[docs/ONNX_CONTRACT.md](docs/ONNX_CONTRACT.md). From Hugging Face:
`snapshot_download("cun-research/CunSeg")` then point any runtime at the
downloaded directory.

## Benchmark (frozen held-out suites)

<!-- METRICS:START -->
| Artifact | Size | Silver-test F1 | Hard-12 (lower) F1 | Long-join F1 | Variant F1 |
|---|---:|---:|---:|---:|---:|
| balanced (default, recommended) | 2.09 MB | 0.9992 | 0.9985 | 0.9989 | 0.9994 |
| lite | 1.16 MB | 0.9991 | 0.9979 | 0.9989 | 0.9987 |
| nano | 0.68 MB | 0.9981 | 0.996 | 0.9979 | 0.9974 |
<!-- METRICS:END -->

<!-- MODELS:START -->
| System | VTB Gold | TueCL Gold | UDD gold92 | UDD silver* |
|---|---:|---:|---:|---:|
| CunSeg native (teacher-exact) | 0.9822 | 0.9042 | 0.8571 | 0.9722 |
| PyVi | 0.9743 | 0.9174 | 0.8074 | 0.9563 |
| CunSeg -lite FP32 | 0.9684 | 0.9019 | 0.8273 | 0.9675 |
| CunSeg -max FP32 | 0.9678 | 0.9035 | 0.8242 | 0.9691 |
| CunSeg -lite INT8 | 0.9676 | 0.9024 | 0.8236 | 0.9677 |
| CunSeg balanced INT8 (default) | 0.9673 | 0.9027 | 0.8239 | 0.9689 |
| CunSeg -nano INT8 | 0.9638 | 0.8997 | 0.8215 | 0.9664 |
| Dictionary max-match | 0.9611 | 0.9119 | 0.8099 | 0.9440 |
| Underthesea | 0.9570 | 0.8994 | 0.7647 | 1.0000 |
| Stanza (tokenize) | 0.9361 | 0.8673 | 0.7500 | 0.7935 |
| Whitespace | 0.7525 | 0.6967 | 0.5874 | 0.5572 |

* UDD silver labels were produced by the Underthesea pipeline: its 1.0 is reference agreement, not accuracy.
<!-- MODELS:END -->

<!-- COMPARE:START -->
Per-suite detail (word-F1 / exact). gold63 = 63 hand-annotated sentences, held out;
native = the bundled rule engine (it defines the silver references, hence 1.0).

| Suite | n | balanced | max | lite | nano | native |
|---|---:|---|---|---|---|---|
| silver_test | 9568 | 0.9992 / 0.991 | 0.9992 / 0.991 | 0.9991 / 0.990 | 0.9981 / 0.980 | 1.0000 / 1.000 |
| silver_dev | 9703 | 0.9992 / 0.991 | 0.9992 / 0.991 | 0.9988 / 0.987 | 0.9979 / 0.977 | 1.0000 / 1.000 |
| gold63 | 63 | 0.8371 / 0.429 | 0.8371 / 0.429 | 0.8339 / 0.413 | 0.8371 / 0.413 | 0.8422 / 0.429 |
| hard12_orig | 202 | 0.9985 / 0.973 | 0.9985 / 0.973 | 0.9985 / 0.973 | 0.9957 / 0.930 | 1.0000 / 1.000 |
| hard12_lower | 202 | 0.9985 / 0.973 | 0.9984 / 0.973 | 0.9979 / 0.962 | 0.9960 / 0.941 | 1.0000 / 1.000 |
| long_join | 300 | 0.9989 / 0.930 | 0.9990 / 0.937 | 0.9989 / 0.927 | 0.9979 / 0.870 | 1.0000 / 1.000 |
| variant | 757 | 0.9994 / 0.991 | 0.9994 / 0.991 | 0.9987 / 0.982 | 0.9974 / 0.966 | 1.0000 / 1.000 |
| lower_silver | 3000 | 0.9992 / 0.991 | 0.9991 / 0.990 | 0.9992 / 0.991 | 0.9982 / 0.980 | 1.0000 / 1.000 |
| upper_silver | 1000 | 0.9984 / 0.982 | 0.9985 / 0.984 | 0.9977 / 0.976 | 0.9956 / 0.958 | 1.0000 / 1.000 |
| oov | — | 0.9977 / 0.967 | 0.9977 / 0.967 | 0.9986 / 0.981 | 0.9986 / 0.981 | — |
| punct_digit | 2833 | 0.9992 / 0.989 | 0.9992 / 0.989 | 0.9992 / 0.990 | 0.9980 / 0.974 | 1.0000 / 1.000 |
| wiki_test | 3013 | 0.9916 / 0.903 | 0.9918 / 0.904 | 0.9896 / 0.880 | 0.9873 / 0.857 | 0.9961 / 0.965 |
| wiki_lower | 3013 | 0.9940 / 0.923 | 0.9942 / 0.927 | 0.9911 / 0.890 | 0.9884 / 0.863 | 1.0000 / 1.000 |
| web_test | 3000 | 0.9936 / 0.917 | 0.9937 / 0.917 | 0.9918 / 0.899 | 0.9884 / 0.859 | 0.9988 / 0.985 |
| web_lower | 3000 | 0.9948 / 0.932 | 0.9949 / 0.933 | 0.9934 / 0.916 | 0.9901 / 0.876 | 1.0000 / 1.000 |
<!-- COMPARE:END -->

Methodology: silver-test = 9,568 held-out sentences with teacher (RDR)
labels; hard-12 = 12 essays, lowercased (CunLM condition), reference =
native engine on the same variant; long-join = held-out sentences joined
into 100–140-syllable paragraphs; variant = spelling-variant subset
(hoá/hóa, khoẻ/khỏe, kĩ/kỹ…); gold63 = 63 hand-annotated sentences, never
used for training. Full JSON + latency in
`docs/BENCHMARK-SUITE.md` (research repo) / `metrics.json` (HF).

## Project structure

```
models/            ONNX artifacts (balanced/max/lite/nano) + vocabs + manifest + native .bin
src/               optional Python SDK (wheel bundles models/ at build time)
examples/          node/ (verified + parity check), python/, browser/
native-core/       Rust binary for the native engine
docs/              ONNX contract, INTEGRATION guide, BENCHMARKS, SHOWCASE, PLATFORMS, model card
tests/             conformance: golden vectors (neural + native), API, Rust parity
```

## Known limitations

Neural mode is not bit-exact vs the teacher (OOV/proper names are the main
residual errors); max chunk 512 syllables (longer input is chunked at
sentence boundaries); no spelling correction beyond the teacher
normalizer; segmentation follows VnCoreNLP/VLSP conventions.

## Roadmap

- Confidence calibration per boundary class.
- Paragraph-level distillation from fresh text.
- Further compression without quality regression (INT4 needs graph surgery).

## License

Apache-2.0 for code and weights. Teacher: RDRsegmenter (Apache-2.0);
VnCoreNLP (GPL-3.0) was a comparison reference only and is not bundled.
See `LICENSE`, `MODEL_LICENSE.md`, `NOTICE.md`.

## Citation / links

If you use CunSeg, please cite it and the teacher it distils:

```bibtex
@misc{cunseg2026,
  title        = {CunSeg: portable Vietnamese word segmentation (ONNX + native RDR-compatible engine)},
  author       = {{C{\'u}n Research}},
  year         = {2026},
  howpublished = {GitHub: https://github.com/cun-research/CunSeg; Hugging Face: https://huggingface.co/cun-research/CunSeg}
}

@inproceedings{nguyen2018rdrsegmenter,
  title     = {A Fast and Accurate Vietnamese Word Segmenter},
  author    = {Nguyen, Dat Quoc and Nguyen, Dai Quoc and Pham, Dang Duc and Nguyen, Son Bao and Phung, Dinh},
  booktitle = {Proceedings of LREC 2018},
  pages     = {2582--2587},
  year      = {2018},
  note      = {RDRsegmenter, Apache-2.0 --- the teacher of the neural model}
}
```

Benchmark datasets (not redistributed here; attribute them in your own work):
UD Vietnamese-VTB and UD Vietnamese-TueCL (CC BY-SA 4.0,
<https://github.com/UniversalDependencies>), UDD-1
(<https://huggingface.co/datasets/undertheseanlp/UDD-1>). When comparing with
VnCoreNLP, cite Nguyen et al., *VnCoreNLP: A Vietnamese NLP Toolkit*, NAACL 2018
demo, as well.

GitHub: <https://github.com/cun-research/CunSeg> ·
Hugging Face: <https://huggingface.co/cun-research/CunSeg>
