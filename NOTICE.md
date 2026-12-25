# Attribution and licensing

CunSeg. Copyright 2026 **Nguyễn Trung Nhẫn**
([nhannt201](https://github.com/nhannt201)), Cún Research.

## If you use CunSeg

You may use it for any purpose, also commercially. If others can see or use
what you make with it, declare the use, for example with this line:

> This product uses CunSeg by Nguyễn Trung Nhẫn (Cún Research),
> https://github.com/cun-research/CunSeg

This is a condition of the license, see LICENSE. For papers, use CITATION.cff.

## Code and model weights: Apache-2.0 with Attribution Condition

The code in `rust/`, `src/` and `examples/` and the files in `models/`
are under the terms in LICENSE. See also MODEL_LICENSE.md.

## Upstream references (teacher)

- RDRsegmenter by Nguyen et al., LREC 2018 (arXiv:1709.06307),
  https://github.com/datquocnguyen/RDRsegmenter, Apache-2.0,
  Copyright (C) 2017-2019 Dat Quoc Nguyen. The weights were trained from
  labels generated locally by this Apache-2.0 implementation, and
  `models/cun-seg.bin` holds its rules and dictionary in another file format.
- VnCoreNLP (GPL-3.0, https://github.com/vncorenlp/VnCoreNLP) was used only
  as a comparison reference during early experiments. No VnCoreNLP code, jar,
  rules or model files are included in this repository or its releases.
- UD Vietnamese-VTB (CC BY-SA 4.0), contributors Nguyễn Thị Lương, Hà Mỹ Linh,
  Lê Hồng Phương and Nguyễn Thị Minh Huyền,
  https://github.com/UniversalDependencies/UD_Vietnamese-VTB, a conversion of
  the VLSP treebank (Nguyen et al., "Building a Large Syntactically-Annotated
  Corpus of Vietnamese", LAW 2009). 1,350 sentences of its train part, with the
  word boundaries of its annotators, are in the training data. The documents
  up to v1.2.1 did not say so. Its test part was never used for training.
- Training text: FineWeb-2 (ODC-By 1.0) and Vietnamese Wikipedia (CC BY-SA
  4.0), and since v1.3.0 about 1,300 sentences written by Qwen3.5-9B
  (Apache-2.0). Not redistributed.
- Libraries inside of the programs, wheels and `.wasm` file: Rust crates under
  the MIT, BSD, Zlib and Unicode licenses, listed in `rust/THIRD_PARTY.md`.

## What is not in this repository

Training code, datasets and teacher assets are not part of this public
distribution and are not required to run inference. This repository does not
claim that training can be reproduced from public sources alone. Runtime
behavior is specified by docs/ONNX_CONTRACT.md and tests/golden.json.
