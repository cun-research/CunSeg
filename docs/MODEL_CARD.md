# CunSeg model card

- **Version**: v1.3.0
- **Author**: Nguyễn Trung Nhẫn ([nhannt201](https://github.com/nhannt201)), Cún Research.
- **License**: Apache-2.0 with Attribution Condition, code and weights.
  Commercial use is allowed; public use must name CunSeg, its author and the
  link (LICENSE, MODEL_LICENSE.md, CITATION.cff).
- **Task**: Vietnamese word segmentation.
- **Language**: Vietnamese (NFC Unicode). The native engine writes tone marks
  in the RDRsegmenter way (`hoá`); the neural models do so on request
  (`normalize_surface=True`).
- **Engines (artifacts in `models/`, identical on GitHub and Hugging Face)**:
  - **Native compatibility engine** (`mode="native"`, the default until v1.2.1) — faithful port of the
    Apache-2.0 RDRsegmenter (tokenizer, initial segmentation, rule tree,
    dictionaries) shipped as `cun-seg.bin` (168 KB gzip JSON). Measured
    **exact** agreement with the Java reference: 8,946/8,946 held-out
    sentences, 44/44 challenge-category inputs, and 3,000/3,000
    token-ID lines.
  - **Neural models (default)** — syllable embedding + char multi-kernel CNN
    (k=2,3,4) + dilated TCN (7 blocks, dilations 1–64; receptive field
    ±127 syllables), B/I tagging, ONNX opset 17, 6-dim syllable features.
    Profiles, all INT8: balanced (`cun-seg.onnx`, recommended), max
    (`cun-seg-max.onnx`, a larger network), lite (`cun-seg-lite.onnx`) and
    nano (`cun-seg-nano.onnx`), which are smaller ones.
    Vocabularies are profile-specific (`vocab.json`, `vocab-lite.json`,
    `vocab-nano.json`); `manifest.json` declares sizes, params and
    SHA-256 for every file, and this build's frozen-suite scores are in
    `manifest.json` / `metrics.json` (HF) — gold63 (63 hand-annotated
    sentences) is held out and never used for training. The scores of this
    version next to the previous version: `docs/COMPARISON.md`.
- **Teachers/sources**: native engine is a port of RDRsegmenter (Apache-2.0,
  Nguyen et al., LREC 2018); neural engine was trained on labels from that
  same Apache-2.0 implementation and on 1,350 sentences with human labels
  (train part of UD Vietnamese-VTB, CC BY-SA 4.0), plus about 52,000 rows in which
  strings that can be one word or two are labelled by their context, with case/variant augmentation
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
