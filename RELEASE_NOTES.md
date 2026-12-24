# CunSeg v1.1.0

CunSeg v1.1.0 has new models and a corrected runtime. v1.0.0 stays available under its own tag.

## What changed

- New balanced, lite, nano and max models, trained on about eight times more data with extra sentences for rare compounds. Lite and nano now use the same faster blocks as balanced. File names and vocabulary pairing are the same as in v1.0.0.
- A new line in the text is now a hard word boundary, except when the next line starts with a lowercase letter (a sentence that was wrapped).
- Neural mode now writes punctuation marks one by one, like the native engine.
- The native engine treats every Unicode space (for example the no-break space from web pages and Word) as a normal space.
- Character offsets of the native engine are correct for words whose spelling was normalized (hoá/hóa).
- Long texts and `segment_batch` run in batches. The default is now 1 CPU thread; pass `threads=0` to use all cores.
- When both `model_path` and `model_dir` are given, `model_path` decides the model file (before, it was ignored).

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

67 numbers got worse compared with v1.0.0. The first ones:

- silver_test, lite, word F1: 0.9991 → 0.9989
- silver_test, lite, exact sentences: 0.9898 → 0.9877
- punct_digit, lite, word F1: 0.9992 → 0.9988
- punct_digit, lite, exact sentences: 0.9898 → 0.9845
- long_join, lite, word F1: 0.9989 → 0.9986
- long_join, lite, exact sentences: 0.9267 → 0.9167
- lower_silver, lite, word F1: 0.9992 → 0.9990
- lower_silver, lite, exact sentences: 0.9907 → 0.9883
- ud_tuecl_test, balanced, word F1: 0.9029 → 0.9023
- ud_tuecl_test, max, word F1: 0.9037 → 0.9023

Full tables: `docs/COMPARISON.md` and `docs/BENCHMARKS.md`.

## Files

| File | Profile | Size | SHA-256 |
|---|---|---:|---|
| `cun-seg.onnx` | balanced | 2.35 MB | `35a43e8803723d27…` |
| `cun-seg-max.onnx` | max | 9.03 MB | `dd55a4adf78991a8…` |
| `cun-seg-lite.onnx` | lite | 1.17 MB | `68c4f62bb624f235…` |
| `cun-seg-nano.onnx` | nano | 0.69 MB | `b33bf22556a25360…` |
| `cun-seg.bin` | native | 0.17 MB | `17c4a8d814536990…` |

## Other tools (v1.1.0, word F1)

| System | UD-VTB gold | UD-TueCL gold | UDD gold92 |
|---|---:|---:|---:|
| CunSeg balanced INT8 (default) | 0.9810 | 0.9023 | 0.8544 |
| CunSeg native (`cun-seg.bin`) | 0.9822 | 0.9023 | 0.8575 |
| PyVi | 0.9743 | 0.9093 | 0.8094 |
| Underthesea | 0.9553 | 0.8994 | 0.7647 |
| Stanza (tokenize) | 0.8830 | 0.8444 | 0.6918 |

All test sets are held out. License: Apache-2.0 (code + weights), see LICENSE, MODEL_LICENSE.md and NOTICE.md.
