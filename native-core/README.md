# CunSeg native core (Rust)

A portable, memory-safe implementation of the CunSeg native
RDR-compatible segmentation engine — the same algorithm as the Python
reference in `src/cunseg/native.py`, sharing the same `cun-seg.bin` asset.

## Build

```bash
cargo build --release   # requires a stable Rust toolchain
# binary: target/release/cunseg-native-core
```

A prebuilt Linux x86-64 binary is included at `bin/cun-seg-linux-x86_64`
(stripped, ~2.3 MB). Other platforms: build from source.

## Use

```bash
cunseg-native-core <cun-seg.bin> <input.txt> <output.txt>
# one output line per input line: segmented words joined by space,
# syllables within a word joined by "_"
```

## Verification

- Exact agreement with the Apache-2.0 Java RDRsegmenter on 100,000
  held-out Vietnamese sentences (20,000-sentence runs during development,
  then the full 100,000): **100,000/100,000 exact** (`segmentRawString`
  semantics), and identical gold-set metrics to the Python port.
- Throughput on this corpus: ~0.13 ms/sentence end-to-end (file mode),
  vs ~0.85 ms/sentence for the Python port (first pass) and ~0.19 ms/sentence
  amortized for the Java reference including JVM startup. Cold start is one
  process launch (asset load included in the batch timing).

License: Apache-2.0 (same as the rest of this repository). The rule and
dictionary assets in `cun-seg.bin` derive from RDRsegmenter (Apache-2.0,
Nguyen et al., LREC 2018); see `../NOTICE.md`.
