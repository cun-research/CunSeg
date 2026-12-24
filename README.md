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
| silver_test (teacher held-out) | 0.9997 | 0.9989 | 0.9987 |
| hard12_lower (12 essays, lowercase) | 0.9995 | 0.9981 | 0.9976 |
| wiki_test (Wikipedia, held-out articles) | 0.9942 | 0.9920 | 0.9910 |
| web_test (web, out of domain, FineWeb-2 test split) | 0.9950 | 0.9936 | 0.9928 |
| oov (sentences with out-of-vocabulary syllables) | 0.9995 | 0.9974 | 0.9979 |
| UD-VTB gold | 0.9810 | 0.9806 | 0.9800 |
| UD-TueCL gold | 0.9023 | 0.9023 | 0.9029 |
| UDD gold92 | 0.8544 | 0.8494 | 0.8389 |

Against PyVi, Underthesea and Stanza on the same data: see the table below; strengths, weaknesses, speed and limitations: [docs/COMPARISON.md](docs/COMPARISON.md).

Against VnCoreNLP / RDRsegmenter on 63 hand-annotated sentences (gold63):

| Backend | word-F1 | exact | warm ms/sentence | cold start |
|---|---:|---:|---:|---:|
| VnCoreNLP (Java, GPL) | 0.8422 | 0.413 | 0.254 | 20.92 s |
| RDRsegmenter (Java, Apache-2.0) | 0.8422 | 0.413 | 0.421 | — |
| CunSeg native (`cun-seg.bin`) | 0.8422 | 0.429 | 1.033 | 0.03 s |
| CunSeg balanced INT8 (`cun-seg.onnx`) | 0.8422 | 0.429 | 0.440 | 0.17 s |

The two Java rows were measured once for v1.0.0 with the earlier scorer. They were not measured again.

CPU speed, 1 thread:

| Profile | sentence, median | long text |
|---|---:|---:|
| balanced | 0.44 ms | 81,422 syllables/s |
| lite | 0.35 ms | 106,429 syllables/s |
| nano | 0.32 ms | 120,511 syllables/s |

Unusual inputs (reference = the native engine on the same transformed text), word-F1:

| Group | balanced | lite | nano |
|---|---:|---:|---:|
| nfd_input | 0.9991 | 0.9982 | 0.9991 |
| random_case | 0.9927 | 0.9891 | 0.9868 |
| upper_all | 0.9996 | 0.9975 | 0.9949 |
| title_every | 0.9655 | 0.9170 | 0.9232 |
| no_diacritics | 0.9996 | 0.9991 | 0.9993 |
| no_space_punct | 0.9630 | 0.9635 | 0.9600 |
| elongated_chat | 1.0000 | 0.9957 | 0.9931 |
| line_broken | 0.9815 | 0.9791 | 0.9764 |
| dialogue_dash | 1.0000 | 0.9992 | 0.9992 |
| markdown_code | 0.8525 | 0.8500 | 0.8517 |
| numbers | 0.9996 | 0.9996 | 0.9996 |
| address_phone | 1.0000 | 0.9992 | 0.9992 |
| codeswitch | 1.0000 | 0.9994 | 0.9994 |
| emoji_social | 0.9996 | 0.9985 | 0.9982 |

Training: distilled from the native (RDR, teacher-exact) engine on about 9 million rows: Vietnamese Wikipedia and FineWeb-2 web sentences plus transformed variants (random case, markdown, numbers, addresses, missing spaces). No test sentence is in the training data. INT8 files are statically quantized (QDQ): batched runs give the same labels as batch=1.
<!-- RESULTS:END -->

<!-- VERSIONS:START -->
## v1.0.0 and v1.1.0

| Word F1 | balanced v1.0.0 | balanced v1.1.0 | lite v1.0.0 | lite v1.1.0 | nano v1.0.0 | nano v1.1.0 |
|---|---:|---:|---:|---:|---:|---:|
| UD-VTB (human labels) | 0.9763 | 0.9810 | 0.9752 | 0.9806 | 0.9730 | 0.9800 |
| UD-TueCL (human labels) | 0.9029 | 0.9023 | 0.9012 | 0.9023 | 0.9022 | 0.9029 |
| UDD gold92 (human labels) | 0.8388 | 0.8544 | 0.8333 | 0.8494 | 0.8287 | 0.8389 |
| Wikipedia | 0.9825 | 0.9942 | 0.9806 | 0.9920 | 0.9785 | 0.9910 |
| Web | 0.9874 | 0.9950 | 0.9854 | 0.9936 | 0.9823 | 0.9928 |
| 12 essays, lowercase | 0.9932 | 0.9995 | 0.9926 | 0.9981 | 0.9903 | 0.9976 |
| Random letter case | 0.9924 | 0.9927 | 0.9589 | 0.9891 | 0.9456 | 0.9868 |
| Markdown and code | 0.7221 | 0.8525 | 0.7230 | 0.8500 | 0.7210 | 0.8517 |
| File size (MB) | 2.09 | 2.35 | 1.16 | 1.17 | 0.68 | 0.69 |
| Sentence, median time (ms) | 0.42 | 0.44 | 0.38 | 0.35 | 0.34 | 0.32 |
| Long text (syllables per second) | 79,947 | 81,422 | 90,384 | 106,429 | 102,314 | 120,511 |

The v1.0.0 and v1.1.0 columns were measured on the same machine, on the same texts, with the same scorer and the same reference labels. Each version runs its own models and its own code. A number that got worse is shown as it is.

The scorer changed after the v1.0.0 README was written. It now compares the character positions of each word, and a sentence that cannot be aligned counts as wrong (before, it was skipped). The reference labels of wiki_test and web_test were made again by the native engine on the exact text that is scored. v1.0.0 was measured again with this scorer, so the v1.0.0 numbers here differ from the v1.0.0 README.

All test sets, all profiles, and the list of the 67 numbers that got worse: [docs/COMPARISON.md](docs/COMPARISON.md).
<!-- VERSIONS:END -->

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
| balanced (default, recommended) | 2.35 MB | 0.9997 | 0.9995 | 0.9995 | 0.9995 |
| lite | 1.17 MB | 0.9989 | 0.9981 | 0.9986 | 0.9988 |
| nano | 0.69 MB | 0.9987 | 0.9976 | 0.9984 | 0.9986 |
<!-- METRICS:END -->

<!-- MODELS:START -->
| System | VTB Gold | TueCL Gold | UDD gold92 | UDD silver* |
|---|---:|---:|---:|---:|
| CunSeg native (`cun-seg.bin`) | 0.9822 | 0.9023 | 0.8575 | 0.9715 |
| CunSeg max FP32 | 0.9815 | 0.9023 | 0.8558 | 0.9716 |
| CunSeg balanced INT8 (default) | 0.9810 | 0.9023 | 0.8544 | 0.9716 |
| CunSeg lite INT8 | 0.9806 | 0.9023 | 0.8494 | 0.9713 |
| CunSeg nano INT8 | 0.9800 | 0.9029 | 0.8389 | 0.9709 |
| PyVi | 0.9743 | 0.9093 | 0.8094 | 0.9476 |
| Dictionary max-match | 0.9611 | 0.9119 | 0.8076 | 0.9434 |
| Underthesea | 0.9553 | 0.8994 | 0.7647 | 1.0000 |
| Stanza (tokenize) | 0.8830 | 0.8444 | 0.6918 | 0.8376 |
| Whitespace | 0.7525 | 0.6612 | 0.5874 | 0.5575 |

\* UDD silver labels were produced by the Underthesea pipeline: its 1.0 is reference agreement, not accuracy.
<!-- MODELS:END -->

<!-- COMPARE:START -->
Per-suite detail (word-F1 / exact). gold63 = 63 hand-annotated sentences, held out;
native = the bundled rule engine (it defines the silver references, hence 1.0).

| Suite | n | balanced | max | lite | nano | native |
|---|---:|---|---|---|---|---|
| silver_test | 9568 | 0.9997 / 0.996 | 0.9997 / 0.996 | 0.9989 / 0.988 | 0.9987 / 0.985 | 1.0000 / 1.000 |
| silver_dev | 9703 | 0.9996 / 0.996 | 0.9997 / 0.996 | 0.9989 / 0.987 | 0.9984 / 0.982 | 1.0000 / 1.000 |
| gold63 | 63 | 0.8422 / 0.429 | 0.8422 / 0.429 | 0.8406 / 0.429 | 0.8374 / 0.413 | 0.8422 / 0.429 |
| variant | 757 | 0.9995 / 0.993 | 0.9995 / 0.993 | 0.9988 / 0.983 | 0.9986 / 0.980 | 1.0000 / 1.000 |
| punct_digit | 2833 | 0.9995 / 0.993 | 0.9995 / 0.993 | 0.9988 / 0.985 | 0.9985 / 0.980 | 1.0000 / 1.000 |
| long_join | 300 | 0.9995 / 0.970 | 0.9995 / 0.970 | 0.9986 / 0.917 | 0.9984 / 0.903 | 1.0000 / 1.000 |
| lower_silver | 3000 | 0.9998 / 0.997 | 0.9998 / 0.997 | 0.9990 / 0.988 | 0.9987 / 0.986 | 1.0000 / 1.000 |
| upper_silver | 1000 | 0.9993 / 0.992 | 0.9992 / 0.991 | 0.9981 / 0.979 | 0.9982 / 0.980 | 1.0000 / 1.000 |
| wiki_test | 3013 | 0.9942 / 0.938 | 0.9942 / 0.938 | 0.9920 / 0.909 | 0.9910 / 0.895 | 1.0000 / 1.000 |
| wiki_lower | 3013 | 0.9945 / 0.940 | 0.9945 / 0.940 | 0.9915 / 0.898 | 0.9898 / 0.877 | 1.0000 / 1.000 |
| web_test | 3000 | 0.9950 / 0.945 | 0.9949 / 0.944 | 0.9936 / 0.927 | 0.9928 / 0.916 | 1.0000 / 1.000 |
| web_lower | 3000 | 0.9953 / 0.951 | 0.9953 / 0.950 | 0.9934 / 0.925 | 0.9924 / 0.915 | 1.0000 / 1.000 |
| hard12_orig | 202 | 0.9995 / 0.990 | 0.9995 / 0.990 | 0.9984 / 0.970 | 0.9979 / 0.965 | 1.0000 / 1.000 |
| hard12_lower | 202 | 0.9995 / 0.990 | 0.9995 / 0.990 | 0.9981 / 0.965 | 0.9976 / 0.960 | 1.0000 / 1.000 |
| oov | — | 0.9995 / 0.993 | 0.9995 / 0.993 | 0.9974 / 0.964 | 0.9979 / 0.975 | — |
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
