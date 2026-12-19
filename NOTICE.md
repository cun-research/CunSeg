# Attribution and licensing

## Code and model weights — Apache-2.0
The Python wrapper in `src/` and the model weights in `models/` are
Apache-2.0 (see LICENSE and MODEL_LICENSE.md), Copyright 2026 cun-research
contributors.

## Upstream references (teacher; not bundled)
- RDRsegmenter — Nguyen et al., LREC 2018 (arXiv:1709.06307),
  https://github.com/datquocnguyen/RDRsegmenter — Apache-2.0,
  Copyright (C) 2017-2019 Dat Quoc Nguyen. The shipped weights were trained
  from labels generated locally by this Apache-2.0 implementation.
- VnCoreNLP (GPL-3.0, https://github.com/vncorenlp/VnCoreNLP) was used only
  as a comparison reference during early experiments. No VnCoreNLP code,
  jar, rules or model files are included in this repository or its releases,
  and the shipped artifact lineage does not depend on GPL components.
  (An earlier experimental checkpoint trained via VnCoreNLP was not shipped.)
- Runtime: ONNX Runtime (MIT), NumPy (BSD). Not vendored.

## What is NOT in this repository
Training code, datasets and teacher assets are not part of this public
distribution and are not required to run inference. This repository does
not claim training reproducibility from public sources alone; runtime
behavior is specified by docs/ONNX_CONTRACT.md and tests/golden.json.
