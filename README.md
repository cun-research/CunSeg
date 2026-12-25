# CunSeg — Vietnamese word segmentation (ONNX + native rule engine)

Lightweight Vietnamese word segmentation, VnCoreNLP/RDRsegmenter-compatible,
offline-first. Two engines, one artifact set:

- **Native** (`cun-seg.bin`, default in the Python wrapper): rule port of the
  Apache-2.0 RDRsegmenter — the same words as the Java teacher on all 8,946
  held-out sentences. Use it when token-ID compatibility matters. It did not
  change in v1.2.0.
- **Neural ONNX**: syllable embedding + char multi-kernel CNN + dilated TCN
  (7 blocks, dilations 1–64, receptive field ±127 syllables), B/I tagging,
  distilled from the same Apache-2.0 teacher. **The improvements of v1.2.0 are in
  this engine: select it with `Segmenter(mode="neural")`.** Use it for text typed
  without diacritics, titles, chat, and punctuation without a space.

[Model on Hugging Face](https://huggingface.co/cun-research/CunSeg) · [Tiếng Việt](README.vi.md) · [Integration guide (all platforms)](docs/INTEGRATION.md) · [Run anywhere (Win/macOS/Linux/Android/iOS/Web)](docs/RUN-ANYWHERE.md)

<!-- RESULTS:START -->
### Results (word-F1, frozen test sets, never trained on)

| Test set | balanced | lite | nano |
|---|---:|---:|---:|
| silver_test (teacher held-out) | 0.9959 | 0.9955 | 0.9949 |
| hard12_lower (12 essays, lowercase) | 0.9952 | 0.9938 | 0.9922 |
| wiki_test (Wikipedia, held-out articles) | 0.9943 | 0.9935 | 0.9927 |
| web_test (web, out of domain, FineWeb-2 test split) | 0.9955 | 0.9949 | 0.9940 |
| oov (sentences with out-of-vocabulary syllables) | 0.9963 | 0.9952 | 0.9950 |
| UD-VTB gold | 0.9830 | 0.9826 | 0.9821 |
| UD-TueCL gold | 0.9046 | 0.9045 | 0.9046 |
| UDD gold92 | 0.8523 | 0.8537 | 0.8506 |

Against PyVi, Underthesea and Stanza on the same data: see the table below; strengths, weaknesses, speed and limitations: [docs/COMPARISON.md](docs/COMPARISON.md).

Against VnCoreNLP / RDRsegmenter on 63 hand-annotated sentences (gold63):

| Backend | word-F1 | exact | warm ms/sentence | cold start |
|---|---:|---:|---:|---:|
| VnCoreNLP (Java, GPL) | 0.8422 | 0.413 | 0.254 | 20.92 s |
| RDRsegmenter (Java, Apache-2.0) | 0.8422 | 0.413 | 0.421 | — |
| CunSeg native (`cun-seg.bin`) | 0.8422 | 0.429 | 1.038 | 0.04 s |
| CunSeg balanced INT8 (`cun-seg.onnx`) | 0.8457 | 0.444 | 0.437 | 0.17 s |

The two Java rows were measured once for v1.0.0 with the earlier scorer. They were not measured again.

CPU speed, 1 thread:

| Profile | sentence, median | long text |
|---|---:|---:|
| balanced | 0.44 ms | 83,623 syllables/s |
| lite | 0.34 ms | 111,136 syllables/s |
| nano | 0.31 ms | 124,676 syllables/s |

Unusual input and other domains (human labels, kept when the sentence is damaged; teencode: labels of the clean sentence), word-F1:

| Group | balanced | lite | nano |
|---|---:|---:|---:|
| as written | 0.9832 | 0.9826 | 0.9821 |
| typed without diacritics | 0.9645 | 0.9573 | 0.9544 |
| Title Case Every Word | 0.9761 | 0.9747 | 0.9772 |
| HEADLINE or Title Case lines | 0.9746 | 0.9733 | 0.9757 |
| ALL CAPS | 0.9808 | 0.9790 | 0.9792 |
| random letter case | 0.9802 | 0.9783 | 0.9784 |
| no space after punctuation | 0.9726 | 0.9724 | 0.9708 |
| elongated words (`đẹppp`) | 0.9828 | 0.9823 | 0.9815 |
| wrapped lines | 0.9814 | 0.9810 | 0.9805 |
| URLs and e-mail addresses | 0.9856 | 0.9846 | 0.9851 |
| document numbers and codes | 0.9851 | 0.9830 | 0.9836 |
| Markdown | 0.9870 | 0.9864 | 0.9869 |
| chat spelling (teencode) | 0.9674 | 0.9588 | 0.9525 |
| 9 other domains, native and v1.1.0 agree (reference checked by AI) | 0.9889 | 0.9865 | 0.9901 |
| 9 other domains, native and v1.1.0 differ (reference checked by AI) | 0.9440 | 0.9473 | 0.9508 |

Training: distilled from the native engine (RDR) on 10.7 million rows (305 million syllables) of Vietnamese Wikipedia and FineWeb-2 web text, with variants (lowercase, titles, no diacritics, chat spelling, misspellings, markdown, missing spaces) that keep the labels of the clean sentence. Rows that share eight syllables in a row with a test set were removed. INT8 files are statically quantized (QDQ): batched runs give the same labels as batch=1.
<!-- RESULTS:END -->

<!-- VERSIONS:START -->
## v1.1.0 and v1.2.0

| Word F1 | balanced v1.1.0 | balanced v1.2.0 | lite v1.1.0 | lite v1.2.0 | nano v1.1.0 | nano v1.2.0 |
|---|---:|---:|---:|---:|---:|---:|
| UD-VTB (human labels) | 0.9810 | 0.9830 | 0.9806 | 0.9826 | 0.9800 | 0.9821 |
| UD-TueCL (human labels) | 0.9023 | 0.9046 | 0.9023 | 0.9045 | 0.9029 | 0.9046 |
| UDD gold92 (human labels) | 0.8544 | 0.8523 | 0.8494 | 0.8537 | 0.8389 | 0.8506 |
| Wikipedia | 0.9942 | 0.9943 | 0.9920 | 0.9935 | 0.9910 | 0.9927 |
| Web | 0.9950 | 0.9955 | 0.9936 | 0.9949 | 0.9928 | 0.9940 |
| 12 essays, lowercase | 0.9995 | 0.9952 | 0.9981 | 0.9938 | 0.9976 | 0.9922 |
| UD-VTB typed without diacritics | 0.7745 | 0.9645 | 0.7745 | 0.9573 | 0.7741 | 0.9544 |
| UD-VTB in Title Case | 0.5783 | 0.9761 | 0.5710 | 0.9747 | 0.5717 | 0.9772 |
| UD-VTB, no space after punctuation | 0.7903 | 0.9726 | 0.7902 | 0.9724 | 0.7888 | 0.9708 |
| Chat spelling (teencode) | 0.6997 | 0.9674 | 0.6990 | 0.9588 | 0.6998 | 0.9525 |
| 9 other domains, native and v1.1.0 agree (reference checked by AI) | 0.9897 | 0.9889 | 0.9901 | 0.9865 | 0.9901 | 0.9901 |
| 9 other domains, native and v1.1.0 differ (reference checked by AI) | 0.8877 | 0.9440 | 0.8962 | 0.9473 | 0.8986 | 0.9508 |
| File size (MB) | 2.35 | 2.35 | 1.17 | 1.17 | 0.69 | 0.69 |
| Sentence, median time (ms) | 0.45 | 0.44 | 0.35 | 0.34 | 0.32 | 0.31 |
| Long text (syllables per second) | 80,620 | 83,623 | 106,886 | 111,136 | 121,544 | 124,676 |

The v1.1.0 and v1.2.0 columns were measured on the same machine, on the same texts, with the same scorer and the same reference labels. Each version runs its own models and its own code. A number that got worse is shown as it is.

- New sets with the right answer for damaged text: `vtb/...` (sentences segmented by people, changed in 17 ways), `synth/...` and `ood/...` (text from outside the training domains). Both versions were measured on them with the same scorer.
- In the `extreme/...` sets and in `lower_silver`, `upper_silver`, `wiki_lower` and `web_lower` the reference is the output of the native engine on the changed text, which is wrong for text without diacritics or with capitals. v1.2.0 gives the segmentation of the clean text there and therefore scores lower on them. Compare the versions on `vtb/...` and `synth/...`.
- `silver_test` goes from 0.9997 to 0.9959. The reference is RDRsegmenter, which splits `người ta`, `vì sao`, `ra sao` and `cô ta`. With these four pairs joined in the reference, the balanced model has 0.9991.

All test sets, all profiles, and the list of the 408 numbers that got worse: [docs/COMPARISON.md](docs/COMPARISON.md).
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
| balanced (default, recommended) | 2.35 MB | 0.9959 | 0.9952 | 0.9953 | 0.9972 |
| lite | 1.17 MB | 0.9955 | 0.9938 | 0.9951 | 0.9968 |
| nano | 0.69 MB | 0.9949 | 0.9922 | 0.9945 | 0.9959 |
<!-- METRICS:END -->

<!-- MODELS:START -->
| System | VTB Gold | TueCL Gold | UDD gold92 | UDD silver* |
|---|---:|---:|---:|---:|
| CunSeg balanced INT8 (default) | 0.9830 | 0.9046 | 0.8523 | 0.9715 |
| CunSeg max FP32 | 0.9828 | 0.9046 | 0.8537 | 0.9716 |
| CunSeg lite INT8 | 0.9826 | 0.9045 | 0.8537 | 0.9714 |
| CunSeg native (`cun-seg.bin`) | 0.9822 | 0.9023 | 0.8575 | 0.9715 |
| CunSeg nano INT8 | 0.9821 | 0.9046 | 0.8506 | 0.9720 |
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
| silver_test | 9568 | 0.9959 / 0.955 | 0.9959 / 0.955 | 0.9955 / 0.951 | 0.9949 / 0.944 | 1.0000 / 1.000 |
| silver_dev | 9703 | 0.9955 / 0.952 | 0.9956 / 0.952 | 0.9951 / 0.947 | 0.9945 / 0.942 | 1.0000 / 1.000 |
| gold63 | 63 | 0.8457 / 0.444 | 0.8422 / 0.429 | 0.8409 / 0.429 | 0.8374 / 0.413 | 0.8422 / 0.429 |
| variant | 757 | 0.9972 / 0.966 | 0.9973 / 0.966 | 0.9968 / 0.958 | 0.9959 / 0.946 | 1.0000 / 1.000 |
| punct_digit | 2833 | 0.9974 / 0.968 | 0.9975 / 0.968 | 0.9971 / 0.963 | 0.9963 / 0.954 | 1.0000 / 1.000 |
| long_join | 300 | 0.9953 / 0.753 | 0.9954 / 0.757 | 0.9951 / 0.750 | 0.9945 / 0.703 | 1.0000 / 1.000 |
| lower_silver | 3000 | 0.9955 / 0.949 | 0.9956 / 0.950 | 0.9951 / 0.946 | 0.9943 / 0.937 | 1.0000 / 1.000 |
| upper_silver | 1000 | 0.9907 / 0.903 | 0.9908 / 0.903 | 0.9904 / 0.900 | 0.9898 / 0.895 | 1.0000 / 1.000 |
| wiki_test | 3013 | 0.9943 / 0.936 | 0.9942 / 0.935 | 0.9935 / 0.924 | 0.9927 / 0.915 | 1.0000 / 1.000 |
| wiki_lower | 3013 | 0.9644 / 0.734 | 0.9643 / 0.732 | 0.9635 / 0.727 | 0.9632 / 0.725 | 1.0000 / 1.000 |
| web_test | 3000 | 0.9955 / 0.946 | 0.9955 / 0.946 | 0.9949 / 0.938 | 0.9940 / 0.926 | 1.0000 / 1.000 |
| web_lower | 3000 | 0.9874 / 0.862 | 0.9874 / 0.861 | 0.9869 / 0.858 | 0.9856 / 0.848 | 1.0000 / 1.000 |
| hard12_orig | 202 | 0.9987 / 0.980 | 0.9987 / 0.980 | 0.9979 / 0.965 | 0.9971 / 0.960 | 1.0000 / 1.000 |
| hard12_lower | 202 | 0.9952 / 0.946 | 0.9953 / 0.946 | 0.9938 / 0.926 | 0.9922 / 0.906 | 1.0000 / 1.000 |
| oov | — | 0.9963 / 0.951 | 0.9960 / 0.947 | 0.9952 / 0.943 | 0.9950 / 0.939 | — |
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
sentence boundaries); text without diacritics is ambiguous and stays below
text with diacritics; no spelling correction beyond the teacher normalizer; segmentation follows VnCoreNLP/VLSP conventions.

## Roadmap

- Confidence calibration per boundary class.
- Paragraph-level distillation from fresh text.
- Further compression without quality regression (INT4 needs graph surgery).

## License and author

Author: **Nguyễn Trung Nhẫn** ([nhannt201](https://github.com/nhannt201), Cún Research).

Use is free of charge, also for commercial purposes. If others can see or use what you make with CunSeg (a product, service, repository, model, dataset or paper), you must declare it: name CunSeg, its author and the link, and say whether you changed it. One line is enough:

> This product uses CunSeg by Nguyễn Trung Nhẫn (Cún Research),
> https://github.com/cun-research/CunSeg

These are the terms of the **Apache License 2.0 with Attribution Condition** in `LICENSE`, for code and
weights. Versions up to 1.1.0 keep the plain Apache License 2.0. Teacher:
RDRsegmenter (Apache-2.0); VnCoreNLP (GPL-3.0) was a comparison reference only
and is not bundled. See also `MODEL_LICENSE.md` and `NOTICE.md`.

## Citation / links

Please cite CunSeg and the teacher it distils. `CITATION.cff` holds the same data for GitHub and reference managers.

```bibtex
@misc{cunseg2026,
  title        = {CunSeg: portable Vietnamese word segmentation (ONNX + native RDR-compatible engine)},
  author       = {Nguyễn, Trung Nhẫn and {Cún Research}},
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
