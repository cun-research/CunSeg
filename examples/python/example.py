"""Verified example: Python via the optional wrapper (profiles included).

No-arg Segmenter() finds the shipped models (repo models/ in a checkout,
bundled package copy after `pip install .`). `profile=` selects the
artifact + its paired vocab file (balanced/fp32 -> vocab.json,
compact -> vocab-compact.json); `mode="neural"` forces ONNX instead of
the default native engine.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from cunseg import Segmenter

# Default: native engine when cun-seg.bin is present (teacher-exact).
seg = Segmenter()
print("auto   :", seg.segment("Tôi đang nghiên cứu trí tuệ nhân tạo ở Hà Nội."))
print("words  :", seg.segment_words("Học sinh đi học bằng xe đạp."))
print("offsets:", [(s.text, s.start, s.end) for s in seg.segment_offsets("Học sinh đi học.")])
print("batch  :", seg.segment_batch(["xe đạp mới", "sách giáo khoa"]))
seg.close()

for profile in ("balanced", "compact", "fp32"):
    s = Segmenter(mode="neural", profile=profile)
    info = s.model_info()
    print(f"{profile:9s}:", s.segment("Học sinh đi học bằng xe đạp ở trường đại học."),
          f"[{info['bytes']/1024:.0f} KiB, feat_dim={info['feat_dim']}]")
    s.close()
