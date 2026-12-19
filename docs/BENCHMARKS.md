# CunSeg v1.0.0 - detailed benchmark record

Every number below was measured on **held-out** data (never in the training data).
Measurement code lives in the research repository (not distributed).

## Artifacts

| Profile | File | Size (MB) | SHA-256 (first 16) | Params | Vocab | Hash buckets | Feat dim |
|---|---|---:|---|---:|---:|---:|---:|
| balanced (default) | `cun-seg.onnx` | 2.09 | `714011ea0dfaff3f...` | 1994378 | 5,497 | 4096 | 6 |
| lite | `cun-seg-lite.onnx` | 1.16 | `4c068d1391e90342...` | None | 8,000 | 1024 | 6 |
| nano | `cun-seg-nano.onnx` | 0.68 | `fd1e97f954204fa8...` | None | 6,000 | 512 | 6 |
| max (FP32) | `cun-seg-max.onnx` | 7.98 | `76a868d66262a7a0...` | 1994378 | 5,497 | 4096 | 6 |
| native | `cun-seg.bin` | 0.17 | `17c4a8d814536990...` | - | - | - | - |

## Frozen suite (word P/R/F1, exact = sentence with identical word boundaries)

| Suite | n (native ref) | native(teacher-parity) | balanced | max | lite | nano |
|---|---:|---|---|---|---|---|
| silver_test | 9568 | 1.0000/1.0000/1.0000 (1.000) | 0.9992/0.9991/0.9992 (0.991) | 0.9992/0.9992/0.9992 (0.991) | 0.9990/0.9991/0.9991 (0.990) | 0.9981/0.9982/0.9981 (0.980) |
| silver_dev | 9703 | 1.0000/1.0000/1.0000 (1.000) | 0.9992/0.9991/0.9992 (0.991) | 0.9992/0.9991/0.9992 (0.991) | 0.9988/0.9988/0.9988 (0.987) | 0.9979/0.9979/0.9979 (0.977) |
| gold63 | 63 | 0.8713/0.8151/0.8422 (0.429) | 0.8701/0.8065/0.8371 (0.429) | 0.8701/0.8065/0.8371 (0.429) | 0.8657/0.8043/0.8339 (0.413) | 0.8701/0.8065/0.8371 (0.413) |
| hard12_orig | 202 | 1.0000/1.0000/1.0000 (1.000) | 0.9986/0.9984/0.9985 (0.973) | 0.9986/0.9984/0.9985 (0.973) | 0.9984/0.9986/0.9985 (0.973) | 0.9953/0.9961/0.9957 (0.930) |
| hard12_lower | 202 | 1.0000/1.0000/1.0000 (1.000) | 0.9986/0.9984/0.9985 (0.973) | 0.9984/0.9984/0.9984 (0.973) | 0.9980/0.9978/0.9979 (0.962) | 0.9961/0.9959/0.9960 (0.941) |
| long_join | 300 | 1.0000/1.0000/1.0000 (1.000) | 0.9989/0.9990/0.9989 (0.930) | 0.9990/0.9991/0.9990 (0.937) | 0.9989/0.9989/0.9989 (0.927) | 0.9980/0.9978/0.9979 (0.870) |
| variant | 757 | 1.0000/1.0000/1.0000 (1.000) | 0.9993/0.9995/0.9994 (0.991) | 0.9993/0.9994/0.9994 (0.991) | 0.9987/0.9988/0.9987 (0.982) | 0.9972/0.9976/0.9974 (0.966) |
| lower_silver | 3000 | 1.0000/1.0000/1.0000 (1.000) | 0.9993/0.9991/0.9992 (0.991) | 0.9992/0.9990/0.9991 (0.990) | 0.9991/0.9992/0.9992 (0.991) | 0.9981/0.9982/0.9982 (0.980) |
| upper_silver | 1000 | 1.0000/1.0000/1.0000 (1.000) | 0.9982/0.9985/0.9984 (0.982) | 0.9985/0.9986/0.9985 (0.984) | 0.9975/0.9979/0.9977 (0.976) | 0.9952/0.9960/0.9956 (0.958) |
| punct_digit | 2833 | 1.0000/1.0000/1.0000 (1.000) | 0.9993/0.9991/0.9992 (0.989) | 0.9993/0.9992/0.9992 (0.989) | 0.9992/0.9993/0.9992 (0.990) | 0.9980/0.9981/0.9980 (0.974) |
| oov (per-candidate vocab) | - | — | 0.9977 (0.967, n=30) | 0.9977 (0.967, n=30) | 0.9986 (0.981, n=53) | 0.9986 (0.981, n=107) |

## Latency (1 thread, CPU, hard12_lower repeated 30x)

- **balanced**: cold start (session load) 0.061s; warm p50 0.437 ms/sentence, p95 0.716 ms, mean 0.447 ms.
- **max**: cold start (session load) 0.01s; warm p50 1.069 ms/sentence, p95 1.704 ms, mean 1.053 ms.
- **lite**: cold start (session load) 0.018s; warm p50 0.522 ms/sentence, p95 0.862 ms, mean 0.532 ms.
- **nano**: cold start (session load) 0.017s; warm p50 0.434 ms/sentence, p95 0.71 ms, mean 0.443 ms.

## Extreme-hard suite (student vs native teacher, ref = native on the same text)

| Group | n | Word F1 | Exact boundary | Align fail |
|---|---:|---:|---:|---:|
| no_diacritics | 400 | 0.9996 | 0.995 | 0 |
| upper_all | 200 | 0.9992 | 0.99 | 0 |
| title_every | 200 | 0.9572 | 0.785 | 0 |
| long200 | 80 | 0.9988 | 0.8625 | 0 |
| quotes_nested | 135 | 1.0000 | 1.0 | 0 |
| codeswitch | 135 | 1.0000 | 1.0 | 0 |
| punct_storm | 135 | 0.9937 | 0.9111 | 0 |
| numbers | 100 | 1.0000 | 1.0 | 0 |
| abbrev_list | 100 | 1.0000 | 1.0 | 0 |
| chat_teencode | 200 | 1.0000 | 1.0 | 0 |
| url_email | 150 | 0.9990 | 0.98 | 0 |
| emoji_social | 150 | 0.9987 | 0.98 | 0 |
| numbers_as_words | 150 | 1.0000 | 1.0 | 0 |
| markdown_code | 50 | 0.9990 | 0.98 | 0 |
| legal_citation | 49 | 1.0000 | 1.0 | 0 |
| address_phone | 50 | 0.9992 | 0.98 | 0 |
| mixed_script | 50 | 1.0000 | 1.0 | 0 |
| all_caps_title | 150 | 0.9994 | 0.9933 | 0 |
| nfd_input | 100 | 1.0000 | 1.0 | 0 |
| no_space_punct | 100 | 0.9950 | 0.94 | 0 |
| random_case | 100 | 0.9924 | 0.92 | 0 |
| elongated_chat | 100 | 0.9991 | 0.99 | 0 |
| line_broken | 100 | 0.9889 | 0.87 | 0 |
| dialogue_dash | 50 | 1.0000 | 1.0 | 0 |
| _composite_mean_f1 | None | 0.9966 | None | None |
## Independent comparison with other models (public data, same raw input)

Gold = human annotation (UD treebanks, UDD gold file); Silver = UDD-1 automatic labels,
reported as reference agreement (its generator scores 1.0 there), never as accuracy.

| System | ud_vtb_test (gold) | ud_tuecl_test (gold) | udd1_gold92 (gold) | udd1_test (silver) |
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

Full per-model/per-suite tables in `internal/benchmarks/reports/`; methodology in
`docs/INTEGRATION.md` is for deployment, measurement lives in the research repo.

## Verification shipped with this release

- `pytest tests/` - golden vectors (neural + native), profile pairing, Rust native parity.
- `node examples/node/check_featurize.mjs` - JS/Python featurization parity (no ORT needed).
- Clean-room install + CLI + raw onnxruntime + NFD probe.
- Leakage audit of the public tree.
- Compare downloaded files against `SHA256SUMS` / `manifest.json`.
