"""pip install cunseg-*.whl (release file), then: python example.py"""
from cunseg import Segmenter

with Segmenter() as seg:
    print(seg.segment("Tôi đang nghiên cứu trí tuệ nhân tạo ở Hà Nội."))
    print(seg.segment_words("Học sinh đi học bằng xe đạp."))
    print(seg.segment_offsets("Học sinh đi học."))
    print(seg.segment_batch(["xe đạp mới", "sách giáo khoa"]))

for options in ({"profile": "max"}, {"profile": "lite"}, {"profile": "nano"}, {"mode": "native"}):
    with Segmenter(**options) as seg:
        print(options, seg.segment("Học sinh đi học bằng xe đạp ở trường đại học."), seg.model_info()["bytes"], "bytes")
