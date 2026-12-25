# CunSeg v1.3.0

CunSeg v1.3.0 has new models and a new program to run them. The models are better on text typed without diacritics, titles and capitals without diacritics, chat spelling and missing spaces. The program is written in Rust, needs no other library, and runs on Windows, Android, in the browser and in Python. Author: Nguyễn Trung Nhẫn ([nhannt201](https://github.com/nhannt201)), Cún Research.

## What changed

- **`Segmenter()` now starts the balanced neural model.** Until v1.2.1 it started the rules of RDRsegmenter. If you need exactly the words of RDRsegmenter or VnCoreNLP, for example for the token IDs of a language model, use `Segmenter(mode="native")`, or `--mode native` on the command line.
- **Everything that runs the models is now one library in Rust.** New downloads: `cunseg-1.3.0-windows-x64.zip` (`cunseg.exe`, `cunseg.dll`), `cunseg-1.3.0-android-arm64.zip` (`libcunseg.so` and a program for Termux or adb), `cunseg.wasm` for browsers and Node.js, and Python wheels for Linux x86-64 and Windows x64. ONNX Runtime, NumPy and Java are not needed any more. How to use each: `docs/INTEGRATION.md`.
- New models for all profiles. `max` was the FP32 copy of balanced; it is now a larger network with INT8 weights.
- The networks see damaged text in every pass of the training, each time in another way: without diacritics (also in titles and capitals), chat spelling, changed capitals. New training rows hold words that can be split in two ways and sentences with human labels.
- An initial keeps its dot when a name follows: `H. Nam` gives `H.` `Nam`.
- The hand-written ports for Node.js, C#, Java and Rust are gone. The examples for these languages now call the library, so they always give the same words.
- **Removed from the Python package:** the options `providers` and `decode_words`, the modules `cunseg.infer`, `cunseg.features` and `cunseg.native`. `Segmenter`, `segment`, `segment_words`, `segment_offsets`, `segment_batch`, `split_syllables` and the command `cunseg` stay. A Python string with half of a surrogate pair now raises `UnicodeEncodeError`; earlier versions accepted it.

## v1.2.1 and v1.3.0

| Word F1 | balanced v1.2.1 | balanced v1.3.0 | max v1.2.1 | max v1.3.0 | lite v1.2.1 | lite v1.3.0 | nano v1.2.1 | nano v1.3.0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| UD-VTB (human labels) | 0.9830 | 0.9830 | 0.9828 | 0.9836 | 0.9826 | 0.9827 | 0.9821 | 0.9815 |
| UD-TueCL (human labels) | 0.9046 | 0.9046 | 0.9046 | 0.9041 | 0.9045 | 0.9054 | 0.9046 | 0.9049 |
| UDD gold92 (human labels) | 0.8523 | 0.8562 | 0.8537 | 0.8536 | 0.8537 | 0.8429 | 0.8506 | 0.8503 |
| Wikipedia | 0.9943 | 0.9933 | 0.9942 | 0.9935 | 0.9935 | 0.9926 | 0.9927 | 0.9914 |
| Web | 0.9955 | 0.9944 | 0.9955 | 0.9949 | 0.9949 | 0.9940 | 0.9940 | 0.9933 |
| 12 essays, lowercase | 0.9952 | 0.9934 | 0.9953 | 0.9926 | 0.9938 | 0.9924 | 0.9922 | 0.9897 |
| UD-VTB typed without diacritics | 0.9645 | 0.9761 | 0.9640 | 0.9781 | 0.9573 | 0.9715 | 0.9544 | 0.9700 |
| UD-VTB in Title Case | 0.9761 | 0.9793 | 0.9770 | 0.9800 | 0.9747 | 0.9789 | 0.9772 | 0.9780 |
| UD-VTB, no space after punctuation | 0.9726 | 0.9733 | 0.9718 | 0.9738 | 0.9724 | 0.9727 | 0.9708 | 0.9744 |
| Chat spelling (teencode) | 0.9674 | 0.9817 | 0.9662 | 0.9838 | 0.9588 | 0.9788 | 0.9525 | 0.9752 |
| 9 other domains, native and v1.1.0 agree (reference checked by AI) | 0.9889 | 0.9877 | 0.9889 | 0.9877 | 0.9865 | 0.9865 | 0.9901 | 0.9877 |
| 9 other domains, native and v1.1.0 differ (reference checked by AI) | 0.9440 | 0.9505 | 0.9454 | 0.9518 | 0.9473 | 0.9497 | 0.9508 | 0.9439 |
| Hard set: title typed without diacritics (`Tieu De Khong Dau`) | 0.7931 | 0.9544 | 0.7945 | 0.9624 | 0.8057 | 0.9423 | 0.7444 | 0.9486 |
| Hard set: capitals without diacritics | 0.9489 | 0.9543 | 0.9489 | 0.9548 | 0.9346 | 0.9502 | 0.9315 | 0.9493 |
| Hard set: chat spelling, no space after punctuation | 0.9725 | 0.9740 | 0.9722 | 0.9749 | 0.9706 | 0.9709 | 0.9684 | 0.9697 |
| Hard set: real comments with chat spelling | 0.9785 | 0.9761 | 0.9785 | 0.9681 | 0.9833 | 0.9737 | 0.9832 | 0.9687 |
| Hard set: rare words | 0.9666 | 0.9737 | 0.9701 | 0.9737 | 0.9737 | 0.9665 | 0.9664 | 0.9701 |
| Hard set: names of people | 0.9837 | 0.9868 | 0.9837 | 0.9868 | 0.9837 | 0.9838 | 0.9807 | 0.9868 |
| Hard set: letters that can be split in two ways, real sentences | 0.9476 | 0.9568 | 0.9476 | 0.9568 | 0.9577 | 0.9558 | 0.9485 | 0.9577 |
| Hard set: letters that can be split in two ways, written for this test | 0.9143 | 0.9187 | 0.9143 | 0.9275 | 0.9070 | 0.9292 | 0.9067 | 0.9305 |
| Hard set: **mean** | 0.9630 | 0.9734 | 0.9635 | 0.9739 | 0.9633 | 0.9726 | 0.9583 | 0.9726 |
| File size (MB) | 2.35 | 2.35 | 9.03 | 4.08 | 1.17 | 1.17 | 0.69 | 0.69 |
| Sentence, median time (ms) | 0.46 | 0.20 | 0.96 | 0.34 | 0.38 | 0.15 | 0.37 | 0.10 |
| Long text (syllables per second) | 76,206 | 168,239 | 32,606 | 90,179 | 96,383 | 239,435 | 107,733 | 416,101 |

The v1.2.1 and v1.3.0 columns were measured on the same machine, on the same texts, with the same scorer and the same reference labels. Each version runs its own models and its own code. A number that got worse is shown as it is.

- `hard/...` is new: 18 kinds of difficult sentences, see "The hard set" in `docs/COMPARISON.md`. Both versions were measured on it.
- In `extreme/...`, `lower_silver`, `upper_silver`, `wiki_lower` and `web_lower` the reference is the output of the rule engine on the changed text, which is often wrong for text without diacritics or with capitals. A lower number there can be a better segmentation. Compare the versions on `hard/...`, `vtb/...` and `synth/...`.
- The speed of v1.2.1 is that of its Python package with ONNX Runtime, the speed of v1.3.0 that of its Python package with the Rust library. The processor (Intel Core i5-14400F) has AVX-VNNI. On processors without it the INT8 models are about 2 to 3 times slower than in the table.

379 numbers got worse compared with v1.2.1. The first ones:

- silver_test, balanced, word F1: 0.9959 → 0.9955
- silver_test, balanced, exact sentences: 0.9546 → 0.9499
- silver_test, max, word F1: 0.9959 → 0.9955
- silver_test, max, exact sentences: 0.9550 → 0.9509
- silver_test, lite, word F1: 0.9955 → 0.9952
- silver_test, lite, exact sentences: 0.9511 → 0.9467
- silver_test, nano, word F1: 0.9949 → 0.9945
- silver_test, nano, exact sentences: 0.9442 → 0.9402
- silver_dev, balanced, word F1: 0.9955 → 0.9951
- silver_dev, balanced, exact sentences: 0.9518 → 0.9474

Full tables: `docs/COMPARISON.md` and `docs/BENCHMARKS.md`.

## Files

| File | Profile | Size | SHA-256 |
|---|---|---:|---|
| `cun-seg.onnx` | balanced | 2.35 MB | `581472abd9299859…` |
| `cun-seg-max.onnx` | max | 4.08 MB | `52420d2b03878958…` |
| `cun-seg-lite.onnx` | lite | 1.17 MB | `095e9ffb0f187628…` |
| `cun-seg-nano.onnx` | nano | 0.69 MB | `b07a8533fed1a972…` |
| `cun-seg.bin` | native | 0.17 MB | `17c4a8d814536990…` |

## Other tools (v1.3.0, word F1)

| System | UD-VTB gold | UD-TueCL gold | UDD gold92 |
|---|---:|---:|---:|
| CunSeg balanced INT8 (default) | 0.9830 | 0.9046 | 0.8562 |
| CunSeg max INT8 | 0.9836 | 0.9041 | 0.8536 |
| CunSeg native (`cun-seg.bin`) | 0.9822 | 0.9023 | 0.8575 |
| PyVi | 0.9743 | 0.9093 | 0.8094 |
| Underthesea | 0.9553 | 0.8994 | 0.7647 |
| Stanza (tokenize) | 0.8830 | 0.8444 | 0.6918 |

All test sets are held out. License: Apache-2.0 with Attribution Condition (code and weights): commercial use is allowed, public use must name CunSeg, its author Nguyễn Trung Nhẫn (Cún Research) and the link. See LICENSE, MODEL_LICENSE.md and NOTICE.md.
