# Model license: CunSeg weights (all ONNX profiles, `cun-seg.bin` and vocab files in `models/`)

Author: **Nguyễn Trung Nhẫn** ([nhannt201](https://github.com/nhannt201)), Cún Research.

The model weights are licensed under the **Apache License 2.0 with
Attribution Condition**, the same terms as the code (full text in LICENSE):

- Commercial use is allowed, free of charge.
- Use in anything you make available to others must be declared: name CunSeg,
  its author and the link. This also holds for commercial products and for
  models that you convert, fine-tune or distill from these weights.

> This product uses CunSeg by Nguyễn Trung Nhẫn (Cún Research),
> https://github.com/cun-research/CunSeg

Weights of v1.1.0 and older stay under the plain Apache License 2.0 that was
published with them.

## Attribution to others

- Teacher during development: **RDRsegmenter** by Nguyen et al., "A Fast and
  Accurate Vietnamese Word Segmenter", LREC 2018 (arXiv:1709.06307),
  https://github.com/datquocnguyen/RDRsegmenter, Apache License 2.0,
  Copyright (C) 2017-2019 Dat Quoc Nguyen. `cun-seg.bin` holds its rules and
  dictionary in another file format. For that material the Apache License 2.0
  of RDRsegmenter applies.
- VnCoreNLP (GPL-3.0, https://github.com/vncorenlp/VnCoreNLP) was used only
  as a comparison reference during early experiments. No GPL code, jar, rules
  or model files are included in this repository, and no part of the shipped
  weights depends on GPL-licensed components.
- Training text: FineWeb-2 by Hugging Face (ODC-By 1.0),
  https://huggingface.co/datasets/HuggingFaceFW/fineweb-2, and Vietnamese
  Wikipedia contributors (CC BY-SA 4.0). About 1,300 sentences were written by
  a language model, Qwen3.5-9B (Apache-2.0). The text itself is not redistributed.
- Human word boundaries: 1,350 training sentences of **UD Vietnamese-VTB**
  (CC BY-SA 4.0), https://github.com/UniversalDependencies/UD_Vietnamese-VTB,
  see NOTICE.md. The sentences are not redistributed.

## Changes made

The weights are independently implemented student models (syllable embedding,
character CNN with several kernel sizes, dilated TCN) trained on labels that
the Apache-2.0 teacher produced locally, and on a small part with the labels of
human annotators (UD Vietnamese-VTB). For a few words and for text with
unusual capitals, spelling or missing diacritics, the labels were corrected
or carried over from the clean sentence. In about 52,000 rows, strings that can
be one word or two (`bàn là`) have labels that follow from the words around them. Parameter counts are in
`models/manifest.json`.
