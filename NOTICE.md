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

The code in `src/`, `native-core/` and `examples/` and the files in `models/`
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
- Training text: FineWeb-2 (ODC-By 1.0) and Vietnamese Wikipedia (CC BY-SA
  4.0). Not redistributed.
- Runtime: ONNX Runtime (MIT), NumPy (BSD). Not vendored.

## What is not in this repository

Training code, datasets and teacher assets are not part of this public
distribution and are not required to run inference. This repository does not
claim that training can be reproduced from public sources alone. Runtime
behavior is specified by docs/ONNX_CONTRACT.md and tests/golden.json.
