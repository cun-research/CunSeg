# CunSeg model card

- **Version**: v1.2.0
- **Author**: Nguyễn Trung Nhẫn ([nhannt201](https://github.com/nhannt201)), Cún Research.
- **License**: Apache-2.0 with Attribution Condition, code and weights.
  Commercial use is allowed; public use must name CunSeg, its author and the
  link (LICENSE, MODEL_LICENSE.md, CITATION.cff).
- **Task**: Vietnamese word segmentation.
- **Language**: Vietnamese (NFC Unicode plus the RDRsegmenter tone-placement
  normalizer, applied by the native engine and available as an option in
  neural mode via `normalize_surface=True`).
- **Engines (artifacts in `models/`, identical on GitHub and Hugging Face)**:
  - **Native compatibility engine (default)** — faithful port of the
    Apache-2.0 RDRsegmenter (tokenizer, initial segmentation, rule tree,
    dictionaries) shipped as `cun-seg.bin` (168 KB gzip JSON). Measured
    **exact** agreement with the Java reference: 8,946/8,946 held-out
    sentences, 44/44 challenge-category inputs, and 3,000/3,000 CunLM
    token-ID lines. It did not change in v1.2.0. A Rust runtime for the
    same asset ships in `native-core/` with golden parity.
  - **Neural enhanced engine** — syllable embedding + char multi-kernel CNN
    (k=2,3,4) + dilated TCN (7 blocks, dilations 1–64; receptive field
    ±127 syllables), B/I tagging, ONNX opset 17, 6-dim syllable features.
    Profiles: balanced INT8 (`cun-seg.onnx`, recommended), max = the same
    model in FP32 (`cun-seg-max.onnx`), lite INT8 (`cun-seg-lite.onnx`) and
    nano INT8 (`cun-seg-nano.onnx`), which are smaller architectures.
    Vocabularies are profile-specific (`vocab.json`, `vocab-lite.json`,
    `vocab-nano.json`); `manifest.json` declares sizes, params and
    SHA-256 for every file, and this build's frozen-suite scores are in
    `manifest.json` / `metrics.json` (HF) — gold63 (63 hand-annotated
    sentences) is held out and never used for training. The scores of this
    version next to the previous version: `docs/COMPARISON.md`.
- **Teachers/sources**: native engine is a port of RDRsegmenter (Apache-2.0,
  Nguyen et al., LREC 2018); neural engine was trained on labels from that
  same Apache-2.0 implementation, with case/variant augmentation
  (label-preserving) and leakage exclusion against every evaluation suite.
  VnCoreNLP (GPL-3.0) was a comparison reference only — no GPL code or
  assets are included. See NOTICE.md / MODEL_LICENSE.md.
- **Intended use**: tokenization/preprocessing for Vietnamese NLP pipelines,
  including word-level LLM tokenizers that expect VnCoreNLP-style words.
  Use the native engine wherever token-ID compatibility matters.
  Multi-platform integration: `docs/INTEGRATION.md`.
- **Out of scope**: sentence splitting beyond the reference tokenizer's
  behavior, spelling correction beyond the reference normalizer, language ID.
- **Limitations**: neural mode is not bit-exact vs the teacher (OOV/proper
  names are its main residual errors); chunking at 512 syllables is part
  of the contract (see ONNX_CONTRACT.md);
  segmentation conventions follow VnCoreNLP/VLSP style, which differs from
  some intuitive hand segmentations.
