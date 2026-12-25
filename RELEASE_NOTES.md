# CunSeg v1.2.1

CunSeg v1.2.1 has the same models and the same code as v1.2.0; only the documents, `metrics.json` and the version number changed. Compared with v1.1.0, both improve text typed without diacritics, titles and ALL CAPS, missing spaces after punctuation, chat spelling, and text from domains that are not in the training data. Author: Nguyễn Trung Nhẫn ([nhannt201](https://github.com/nhannt201)), Cún Research.

## What changed

- **These improvements are in the neural models: use `Segmenter(mode="neural")` or the ONNX files.** `Segmenter()` still starts the native engine, which gives the same words as in v1.1.0.
- New balanced, lite, nano and max models. File names and vocabulary pairing are the same as in v1.1.0, but use the models only with the v1.2.0 code or a port of the v1.2.0 contract.
- Text typed without diacritics, chat spelling (teencode), titles, random letter case and misspelled words are now training data with the labels of the clean sentence. In v1.1.0 such rows had the output of the rule engine on the damaged text, which is often wrong.
- Punctuation between syllables is split without a space (`đẹp.Mai`, `và/hoặc`). URLs, e-mail addresses, @handles, file names, abbreviations (`TP.HCM`) and document numbers (`15/2020/NĐ-CP`) stay whole.
- Title Case, ALL CAPS and mixed-case sentences are shown to the model in lowercase. The output keeps the original spelling and the offsets.
- Zero-width characters no longer break words, and a stretched word (`đẹpppp`) is read as the word itself.
- The models join `người ta`, `vì sao`, `ra sao` and `cô ta`, as human annotators do. The native engine keeps the output of RDRsegmenter there.
- The examples for Node, Java, C# and Rust now hold the complete text processing, and all of them were compared with Python on more than 30,000 texts.
- **The license changed** from Apache-2.0 to Apache-2.0 with Attribution Condition: commercial use is allowed, and public use must be declared with the name, the author and the link. v1.1.0 and older stay under plain Apache-2.0.

## v1.1.0 and v1.2.1

| Word F1 | balanced v1.1.0 | balanced v1.2.1 | lite v1.1.0 | lite v1.2.1 | nano v1.1.0 | nano v1.2.1 |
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
| Sentence, median time (ms) | 0.45 | 0.43 | 0.35 | 0.34 | 0.32 | 0.31 |
| Long text (syllables per second) | 81,124 | 82,862 | 106,787 | 110,503 | 120,550 | 126,311 |

The v1.1.0 and v1.2.1 columns were measured on the same machine, on the same texts, with the same scorer and the same reference labels. Each version runs its own models and its own code. A number that got worse is shown as it is.

- New sets with the right answer for damaged text: `vtb/...` (sentences segmented by people, changed in 17 ways), `synth/...` and `ood/...` (text from outside the training domains). Both versions were measured on them with the same scorer.
- In the `extreme/...` sets and in `lower_silver`, `upper_silver`, `wiki_lower` and `web_lower` the reference is the output of the native engine on the changed text, which is wrong for text without diacritics or with capitals. This version gives the segmentation of the clean text there and therefore scores lower on them. Compare the versions on `vtb/...` and `synth/...`.
- `silver_test` goes from 0.9997 to 0.9959. The reference is RDRsegmenter, which splits `người ta`, `vì sao`, `ra sao` and `cô ta`. With these four pairs joined in the reference, the balanced model has 0.9991.

407 numbers got worse compared with v1.1.0. The first ones:

- silver_test, balanced, word F1: 0.9997 → 0.9959
- silver_test, balanced, exact sentences: 0.9960 → 0.9546
- silver_test, max, word F1: 0.9997 → 0.9959
- silver_test, max, exact sentences: 0.9963 → 0.9550
- silver_test, lite, word F1: 0.9989 → 0.9955
- silver_test, lite, exact sentences: 0.9877 → 0.9511
- silver_test, nano, word F1: 0.9987 → 0.9949
- silver_test, nano, exact sentences: 0.9851 → 0.9442
- silver_dev, balanced, word F1: 0.9996 → 0.9955
- silver_dev, balanced, exact sentences: 0.9958 → 0.9518

Full tables: `docs/COMPARISON.md` and `docs/BENCHMARKS.md`.

## Files

| File | Profile | Size | SHA-256 |
|---|---|---:|---|
| `cun-seg.onnx` | balanced | 2.35 MB | `e42cb91d06d8d1e3…` |
| `cun-seg-max.onnx` | max | 9.03 MB | `99d76a37957f33f7…` |
| `cun-seg-lite.onnx` | lite | 1.17 MB | `a8db6eed0bd0ef97…` |
| `cun-seg-nano.onnx` | nano | 0.69 MB | `4886530ebb9565df…` |
| `cun-seg.bin` | native | 0.17 MB | `17c4a8d814536990…` |

## Other tools (v1.2.1, word F1)

| System | UD-VTB gold | UD-TueCL gold | UDD gold92 |
|---|---:|---:|---:|
| CunSeg balanced INT8 (default) | 0.9830 | 0.9046 | 0.8523 |
| CunSeg native (`cun-seg.bin`) | 0.9822 | 0.9023 | 0.8575 |
| PyVi | 0.9743 | 0.9093 | 0.8094 |
| Underthesea | 0.9553 | 0.8994 | 0.7647 |
| Stanza (tokenize) | 0.8830 | 0.8444 | 0.6918 |

All test sets are held out. License: Apache-2.0 with Attribution Condition (code and weights): commercial use is allowed, public use must name CunSeg, its author Nguyễn Trung Nhẫn (Cún Research) and the link. See LICENSE, MODEL_LICENSE.md and NOTICE.md.
