"""Write examples/fixture.json: exact model inputs + expected argmax for the Rust / C# / Java
parity harnesses (examples/rust, examples/csharp, examples/java). Re-run after changing models/.

  python examples/make_fixture.py
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

import onnxruntime as ort  # noqa: E402

from cunseg.features import Vocab, encode_batch, nfc, split_syllables  # noqa: E402

MODEL = "models/cun-seg.onnx"
TEXTS = ["Học sinh đi học bằng xe đạp ở Hà Nội.",
         "Theo báo cáo, doanh thu tăng 12,5% tại TP. Hồ Chí Minh.",
         "**quan trọng**: kubernetes và docker là hai công cụ phổ biến"]


def main() -> int:
    vocab = Vocab.load(ROOT / "models" / "vocab.json")
    sess = ort.InferenceSession(str(ROOT / MODEL), providers=["CPUExecutionProvider"])
    outs = [o.name for o in sess.get_outputs()]
    names = ("syll_ids", "char_ids", "char_mask", "feats", "mask")
    cases = []
    for text in TEXTS:
        text = nfc(text)
        sylls = split_syllables(text)
        feed = dict(zip(names, encode_batch([sylls], vocab, 6), strict=True))
        res = sess.run(outs, feed)
        cases.append({"text": text, "T": len(sylls), **{k: v.reshape(-1).tolist() for k, v in feed.items()},
                      "argmax": {n: r[0].argmax(-1).tolist() for n, r in zip(outs, res, strict=True)}})
    oov = [{"lower": w, "n_vocab": len(vocab.syll), "buckets": vocab.hash_buckets, "id": vocab.syll_id(w)}
           for w in ("zxqwv", "kubernetes", "ờmmmm") if w not in vocab.syll]
    fx = {"model": MODEL, "feat_dim": int(feed["feats"].shape[-1]), "char_len": vocab.max_chars,
          "outputs": outs, "cases": cases, "oov": oov}
    (ROOT / "examples" / "fixture.json").write_text(json.dumps(fx, ensure_ascii=False), encoding="utf-8")
    print(f"fixture: {len(cases)} cases, {len(oov)} OOV probes, outputs {outs}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
