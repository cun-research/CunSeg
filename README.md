# CunSeg: Vietnamese word segmentation

`hà nội là thủ đô của việt nam` → `hà_nội là thủ_đô của việt_nam`

Small models that run offline on a CPU. They also split text that is typed without diacritics, in capitals or Title Case,
in chat spelling, or without a space after punctuation.

From v1.3.0 one library in Rust does all of the work: Windows program and DLL, Android library, WebAssembly for the
browser, and a Python package. It needs no ONNX Runtime, no NumPy, no Java and no network.

[Model on Hugging Face](https://huggingface.co/cun-research/CunSeg) · [Tiếng Việt](README.vi.md) · [Use it on every platform](docs/INTEGRATION.md) · [Downloads](https://github.com/cun-research/CunSeg/releases)

## Quick start

Windows, no Python (`cunseg-<version>-windows-x64.zip` from the release):

```bat
chcp 65001
echo Học sinh đi học bằng xe đạp. | cunseg.exe
cunseg.exe in.txt > out.txt
```

Python 3.10 or newer, Linux x86-64 and Windows x64 (wheel from the release, models included):

```python
from cunseg import Segmenter

m = Segmenter()                       # balanced; profile="max", "lite", "nano"
m.segment("Học sinh đi học bằng xe đạp.")          # 'Học_sinh đi học bằng xe_đạp .'
m.segment_offsets("Học sinh đi học.")              # words with their place in the text
Segmenter(threads=0).segment_batch(texts)          # on all of the processor
Segmenter(mode="native")                           # the rules: exactly the words of RDRsegmenter / VnCoreNLP
```

Android, browser, Node.js, C, C++, C#, Java, Rust: [docs/INTEGRATION.md](docs/INTEGRATION.md).

## Models

| File | Profile | Its vocabulary |
|---|---|---|
| `cun-seg.onnx` | balanced, INT8 (**default**) | `vocab.json` |
| `cun-seg-max.onnx` | max, INT8: a larger network, best quality | `vocab.json` |
| `cun-seg-lite.onnx` | lite, INT8 | `vocab-lite.json` |
| `cun-seg-nano.onnx` | nano, INT8: the smallest | `vocab-nano.json` |
| `cun-seg.bin` | native: the rules of RDRsegmenter, no network | none |

Keep a model and its vocabulary together and do not mix files of two releases. `manifest.json` has the SHA-256 of each file.
The files are plain ONNX, so other runtimes can run them: [docs/ONNX_CONTRACT.md](docs/ONNX_CONTRACT.md).

**Moving from v1.2:** `Segmenter()` now starts the balanced neural model. Until v1.2.1 it started the rules;
`Segmenter(mode="native")` still does. `max` was the FP32 copy of balanced and is now a larger INT8 network.
The options `providers` and `decode_words`, and the modules `cunseg.infer`, `cunseg.features` and `cunseg.native`, are gone.

<!-- VERSIONS:START -->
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

All test sets, all profiles, and the list of the 379 numbers that got worse: [docs/COMPARISON.md](docs/COMPARISON.md).
<!-- VERSIONS:END -->

<!-- RESULTS:START -->
### Results (word-F1, frozen test sets, never trained on)

| Test set | balanced | max | lite | nano |
|---|---:|---:|---:|---:|
| silver_test (teacher held-out) | 0.9955 | 0.9955 | 0.9952 | 0.9945 |
| hard12_lower (12 essays, lowercase) | 0.9934 | 0.9926 | 0.9924 | 0.9897 |
| wiki_test (Wikipedia, held-out articles) | 0.9933 | 0.9935 | 0.9926 | 0.9914 |
| web_test (web, out of domain, FineWeb-2 test split) | 0.9944 | 0.9949 | 0.9940 | 0.9933 |
| oov (sentences with out-of-vocabulary syllables) | 0.9934 | 0.9952 | 0.9944 | 0.9939 |
| UD-VTB gold | 0.9830 | 0.9836 | 0.9827 | 0.9815 |
| UD-TueCL gold | 0.9046 | 0.9041 | 0.9054 | 0.9049 |
| UDD gold92 | 0.8562 | 0.8536 | 0.8429 | 0.8503 |

Against PyVi, Underthesea and Stanza on the same data: see the table below; strengths, weaknesses, speed and limitations: [docs/COMPARISON.md](docs/COMPARISON.md).

Against VnCoreNLP / RDRsegmenter on 63 hand-annotated sentences (gold63):

| Backend | word-F1 | exact | warm ms/sentence | cold start |
|---|---:|---:|---:|---:|
| VnCoreNLP (Java, GPL) | 0.8422 | 0.413 | 0.254 | 20.92 s |
| RDRsegmenter (Java, Apache-2.0) | 0.8422 | 0.413 | 0.421 | — |
| CunSeg native (`cun-seg.bin`) | 0.8422 | 0.429 | 0.054 | 0.02 s |
| CunSeg balanced INT8 (`cun-seg.onnx`) | 0.8457 | 0.444 | 0.198 | 0.01 s |

The two Java rows were measured once for v1.0.0 with the earlier scorer. They were not measured again.

CPU speed, 1 thread:

| Profile | sentence, median | long text |
|---|---:|---:|
| balanced | 0.20 ms | 168,239 syllables/s |
| max | 0.34 ms | 90,179 syllables/s |
| lite | 0.15 ms | 239,435 syllables/s |
| nano | 0.10 ms | 416,101 syllables/s |

Unusual input and other domains (human labels, kept when the sentence is damaged; teencode: labels of the clean sentence), word-F1:

| Group | balanced | max | lite | nano |
|---|---:|---:|---:|---:|
| as written | 0.9831 | 0.9836 | 0.9826 | 0.9815 |
| typed without diacritics | 0.9761 | 0.9781 | 0.9715 | 0.9700 |
| Title Case Every Word | 0.9793 | 0.9800 | 0.9789 | 0.9780 |
| HEADLINE or Title Case lines | 0.9784 | 0.9792 | 0.9773 | 0.9764 |
| ALL CAPS | 0.9806 | 0.9813 | 0.9794 | 0.9789 |
| random letter case | 0.9799 | 0.9804 | 0.9790 | 0.9785 |
| no space after punctuation | 0.9733 | 0.9738 | 0.9727 | 0.9744 |
| elongated words (`đẹppp`) | 0.9825 | 0.9832 | 0.9823 | 0.9809 |
| wrapped lines | 0.9817 | 0.9819 | 0.9810 | 0.9799 |
| URLs and e-mail addresses | 0.9852 | 0.9860 | 0.9847 | 0.9841 |
| document numbers and codes | 0.9847 | 0.9846 | 0.9834 | 0.9835 |
| Markdown | 0.9874 | 0.9861 | 0.9870 | 0.9863 |
| chat spelling (teencode) | 0.9817 | 0.9838 | 0.9788 | 0.9752 |
| 9 other domains, native and v1.1.0 agree (reference checked by AI) | 0.9877 | 0.9877 | 0.9865 | 0.9877 |
| 9 other domains, native and v1.1.0 differ (reference checked by AI) | 0.9505 | 0.9518 | 0.9497 | 0.9439 |

Training: distilled from the rule engine (RDRsegmenter) on 10.7 million rows (305 million syllables) of Vietnamese Wikipedia and FineWeb-2 web text, with 1,350 sentences that people segmented (train part of UD Vietnamese-VTB). In about 52,000 more rows, strings that can be one word or two are labelled by the words around them; about 1,300 of these sentences were written by a language model (Qwen3.5-9B, Apache-2.0). Damaged variants keep the labels of the clean sentence. Rows that share eight syllables in a row with a test set were removed. INT8 files are statically quantized (QDQ): batched runs give the same labels as batch=1.
<!-- RESULTS:END -->

<!-- METRICS:START -->
| Artifact | Size | Silver-test F1 | Hard-12 (lower) F1 | Long-join F1 | Variant F1 |
|---|---:|---:|---:|---:|---:|
| balanced (default, recommended) | 2.35 MB | 0.9955 | 0.9934 | 0.9952 | 0.9966 |
| max (larger network, best quality) | 4.08 MB | 0.9955 | 0.9926 | 0.9949 | 0.9969 |
| lite | 1.17 MB | 0.9952 | 0.9924 | 0.9942 | 0.9968 |
| nano | 0.69 MB | 0.9945 | 0.9897 | 0.9943 | 0.9953 |
<!-- METRICS:END -->

## Other tools

<!-- MODELS:START -->
| System | VTB Gold | TueCL Gold | UDD gold92 | UDD silver* |
|---|---:|---:|---:|---:|
| CunSeg max INT8 | 0.9836 | 0.9041 | 0.8536 | 0.9717 |
| CunSeg balanced INT8 (default) | 0.9830 | 0.9046 | 0.8562 | 0.9715 |
| CunSeg lite INT8 | 0.9827 | 0.9054 | 0.8429 | 0.9710 |
| CunSeg native (`cun-seg.bin`) | 0.9822 | 0.9023 | 0.8575 | 0.9715 |
| CunSeg nano INT8 | 0.9815 | 0.9049 | 0.8503 | 0.9720 |
| PyVi | 0.9743 | 0.9093 | 0.8094 | 0.9476 |
| Dictionary max-match | 0.9611 | 0.9119 | 0.8076 | 0.9434 |
| Underthesea | 0.9553 | 0.8994 | 0.7647 | 1.0000 |
| Stanza (tokenize) | 0.8830 | 0.8444 | 0.6918 | 0.8376 |
| Whitespace | 0.7525 | 0.6612 | 0.5874 | 0.5575 |

\* UDD silver labels were produced by the Underthesea pipeline: its 1.0 is reference agreement, not accuracy.
<!-- MODELS:END -->

## Every frozen test set

<!-- COMPARE:START -->
Per-suite detail (word-F1 / exact). gold63 = 63 hand-annotated sentences, held out;
native = the bundled rule engine (it defines the silver references, hence 1.0).

| Suite | n | balanced | max | lite | nano | native |
|---|---:|---|---|---|---|---|
| silver_test | 9568 | 0.9955 / 0.950 | 0.9955 / 0.951 | 0.9952 / 0.947 | 0.9945 / 0.940 | 1.0000 / 1.000 |
| silver_dev | 9703 | 0.9951 / 0.947 | 0.9953 / 0.949 | 0.9949 / 0.944 | 0.9944 / 0.940 | 1.0000 / 1.000 |
| gold63 | 63 | 0.8457 / 0.444 | 0.8387 / 0.429 | 0.8409 / 0.429 | 0.8409 / 0.429 | 0.8422 / 0.429 |
| variant | 757 | 0.9966 / 0.956 | 0.9969 / 0.960 | 0.9968 / 0.959 | 0.9953 / 0.939 | 1.0000 / 1.000 |
| punct_digit | 2833 | 0.9970 / 0.962 | 0.9972 / 0.964 | 0.9968 / 0.959 | 0.9958 / 0.947 | 1.0000 / 1.000 |
| long_join | 300 | 0.9952 / 0.740 | 0.9949 / 0.743 | 0.9942 / 0.707 | 0.9943 / 0.703 | 1.0000 / 1.000 |
| lower_silver | 3000 | 0.9950 / 0.945 | 0.9949 / 0.943 | 0.9947 / 0.941 | 0.9940 / 0.935 | 1.0000 / 1.000 |
| upper_silver | 1000 | 0.9901 / 0.895 | 0.9902 / 0.898 | 0.9901 / 0.897 | 0.9899 / 0.894 | 1.0000 / 1.000 |
| wiki_test | 3013 | 0.9933 / 0.923 | 0.9935 / 0.926 | 0.9926 / 0.913 | 0.9914 / 0.900 | 1.0000 / 1.000 |
| wiki_lower | 3013 | 0.9520 / 0.624 | 0.9494 / 0.604 | 0.9521 / 0.619 | 0.9496 / 0.603 | 1.0000 / 1.000 |
| web_test | 3000 | 0.9944 / 0.933 | 0.9949 / 0.939 | 0.9940 / 0.927 | 0.9933 / 0.918 | 1.0000 / 1.000 |
| web_lower | 3000 | 0.9812 / 0.800 | 0.9806 / 0.795 | 0.9813 / 0.799 | 0.9792 / 0.785 | 1.0000 / 1.000 |
| hard12_orig | 202 | 0.9992 / 0.990 | 0.9987 / 0.980 | 0.9979 / 0.965 | 0.9976 / 0.960 | 1.0000 / 1.000 |
| hard12_lower | 202 | 0.9934 / 0.916 | 0.9926 / 0.901 | 0.9924 / 0.901 | 0.9897 / 0.881 | 1.0000 / 1.000 |
| oov | — | 0.9934 / 0.920 | 0.9952 / 0.938 | 0.9944 / 0.934 | 0.9939 / 0.930 | — |
<!-- COMPARE:END -->

silver_test: 9,568 held-out sentences with the labels of RDRsegmenter. hard12: 12 essays; the reference is the rule engine on the
same text. long_join: held-out sentences joined into paragraphs of 100 to 140 syllables. variant: spelling variants (hoá/hóa,
khoẻ/khỏe, kĩ/kỹ). gold63: 63 sentences marked by hand. All numbers as JSON: `metrics.json` on Hugging Face.

## Folders

```
models/     the models, their vocabularies, manifest.json
rust/       the library, the program, C header; rust/core runs the network
src/        the Python package, a thin layer over rust/
examples/   Python, web and Node.js, C#, Java
docs/       integration, ONNX contract, benchmarks, comparison, model card
tests/      texts with the right output, tests of the Python package
```

## Known limits

- The same letters can be split in two ways by meaning (`bàn là`: the iron, or "the table is"). These places, rare words and names of people are most of the errors.
- Text without diacritics is ambiguous and stays below text with diacritics.
- Segmentation follows VnCoreNLP / VLSP. Spelling is not corrected.
- Input longer than 512 syllables is cut at the end of a sentence.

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
  title        = {CunSeg: Vietnamese word segmentation with small neural models},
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
