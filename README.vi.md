# CunSeg — Tách từ tiếng Việt (ONNX + engine rule native)

Tách từ tiếng Việt nhẹ, tương thích VnCoreNLP/RDRsegmenter, chạy offline.
Hai engine, một bộ artifact:

- **Native** (`cun-seg.bin`, mặc định trong wrapper Python): port rule của
  RDRsegmenter Apache-2.0 — **khớp teacher tuyệt đối theo cấu trúc** trên mọi
  corpus đã đo. Dùng khi cần tương thích token-ID chính xác.
- **Neural ONNX**: embedding âm tiết + char-CNN đa kernel + dilated TCN
  (7 khối, dilation 1–64, trường tiếp nhận ±127 âm tiết), gán nhãn B/I,
  distill từ chính teacher Apache-2.0 đó.

[English](README.md) · [Model trên Hugging Face](https://huggingface.co/cun-research/CunSeg) · [Guide tích hợp (mọi nền tảng)](docs/INTEGRATION.md) · [Chạy mọi nền tảng](docs/RUN-ANYWHERE.md)

<!-- RESULTS:START -->
### Kết quả (word-F1, bộ test đóng băng, không train trên test)

| Bộ test | balanced | lite | nano |
|---|---:|---:|---:|
| silver_test (teacher held-out) | 0.9990 | 0.9991 | 0.9981 |
| hard12_lower (12 bài văn, chữ thường) | 0.9979 | 0.9979 | 0.9960 |
| wiki_test (Wikipedia, bài held-out) | 0.9900 | 0.9894 | 0.9871 |
| web_test (**web, ngoài miền** (FineWeb-2 test)) | 0.9925 | 0.9917 | 0.9882 |
| oov (câu có âm tiết ngoài từ vựng) | 0.9977 | 0.9986 | 0.9986 |
| UD-VTB gold | 0.9736 | 0.9752 | 0.9730 |
| UD-TueCL gold | 0.9037 | 0.9011 | 0.9021 |
| UDD gold92 | 0.8395 | 0.8333 | 0.8286 |

So với PyVi, Underthesea, Stanza trên cùng dữ liệu: bảng bên dưới.

So với VnCoreNLP / RDRsegmenter trên 63 câu gán nhãn tay (gold63):

| Backend | word-F1 | exact | warm ms/câu | cold start |
|---|---:|---:|---:|---:|
| VnCoreNLP (Java, GPL) | 0.8422 | 0.413 | 0.254 | 20.92 s |
| RDRsegmenter (Java, Apache-2.0) | 0.8422 | 0.413 | 0.421 | — |
| CunSeg native (`cun-seg.bin`) | 0.8422 | 0.429 | — | — |
| CunSeg balanced INT8 (`cun-seg.onnx`) | 0.8419 | 0.444 | 0.831 | 0.183 s |

Tốc độ CPU 1 luồng (toàn bộ `segment()`):

| Profile | câu ngắn p50 | văn bản dài |
|---|---:|---:|
| balanced | 0.65 ms | 40,876 âm tiết/s |
| lite | 0.49 ms | 56,487 âm tiết/s |
| nano | 0.42 ms | 64,410 âm tiết/s |

Ca lạ (tham chiếu = engine native trên chính văn bản đã biến dạng), word-F1:

| Nhóm | balanced | lite | nano |
|---|---:|---:|---:|
| nfd_input | 1.0000 | 0.9991 | 0.9973 |
| random_case | 0.8470 | 0.8438 | 0.8346 |
| upper_all | 0.9963 | 0.9975 | 0.9958 |
| title_every | 0.9140 | 0.9326 | 0.9029 |
| no_diacritics | 0.9991 | 0.9985 | 0.9982 |
| no_space_punct | 0.9939 | 0.9914 | 0.9897 |
| elongated_chat | 0.9963 | 0.9974 | 0.9940 |
| line_broken | 0.9810 | 0.9788 | 0.9774 |
| dialogue_dash | 0.9983 | 0.9992 | 0.9983 |
| markdown_code | 0.9017 | 0.9026 | 0.9026 |
| numbers | 1.0000 | 1.0000 | 1.0000 |
| address_phone | 0.9992 | 0.9992 | 0.9992 |
| codeswitch | 1.0000 | 0.9994 | 0.9988 |
| emoji_social | 0.9983 | 0.9993 | 0.9984 |

Huấn luyện: distill từ engine native (RDR, teacher-exact) trên ~1,2 triệu câu Wikipedia/web thật và các biến thể (rAnDoM case, markdown, số, địa chỉ, thiếu khoảng trắng). File INT8 lượng tử tĩnh (QDQ): chạy batch cho kết quả y hệt batch=1.
<!-- RESULTS:END -->

## Cún Research

Các mô hình NLP tiếng Việt nhỏ, offline-first: distill từ teacher mạnh sang
student ONNX gọn nhẹ, training tái lập được, không cần server.

## Bộ artifact (giống hệt trong zip GitHub Release và trên Hugging Face)

| File | Profile | Vocab đi kèm |
|---|---|---|
| `cun-seg.onnx` | balanced INT8-static (**khuyên dùng**, bản gốc) | `vocab.json` |
| `cun-seg-max.onnx` | balanced FP32 | `vocab.json` |
| `cun-seg-lite.onnx` | lite INT8-static (nén vừa, kiến trúc nhỏ hơn) | `vocab-lite.json` |
| `cun-seg-nano.onnx` | nano INT8-static (nén nhỏ nhất, cho edge) | `vocab-nano.json` |
| `cun-seg.bin` | rule native tương thích RDR | — |

Cặp vocab là hợp đồng (mỗi profile có không gian hash riêng);
`manifest.json` khai báo kèm SHA-256. Wrapper Python ép đúng cặp này qua
`profile=`.

## Cài đặt & dùng nhanh (Python)

```bash
pip install .          # từ repo này hoặc zip GitHub Release; models được đóng vào wheel lúc build
```

```python
from cunseg import Segmenter

m = Segmenter()                                   # auto: native (khớp teacher tuyệt đối)
print(m.segment("hà nội là thủ đô của việt nam"))

n = Segmenter(mode="neural")                      # balanced INT8 ONNX
c = Segmenter(mode="neural", profile="lite")       # nén vừa
z = Segmenter(mode="neural", profile="nano")       # nén nhỏ nhất
print(n.segment("Học sinh đi học bằng xe đạp."))
print([vars(s) for s in n.segment_offsets("Học sinh đi học.")])
```

Runtime phi-Python (Node.js **đã kiểm chứng**, ví dụ browser/WASM, binary
Rust native **đã kiểm chứng**, đường C++/Java/Go có tài liệu): xem
[docs/INTEGRATION.md](docs/INTEGRATION.md) và hợp đồng trung lập ngôn ngữ
[docs/ONNX_CONTRACT.md](docs/ONNX_CONTRACT.md). Từ Hugging Face:
`snapshot_download("cun-research/CunSeg")` rồi trỏ runtime bất kỳ vào thư
mục đã tải.

## Benchmark (bộ suite đóng băng, held-out)

<!-- METRICS:START -->
| Artifact | Kích thước | Silver-test F1 | Hard-12 (lower) F1 | Long-join F1 | Variant F1 |
|---|---:|---:|---:|---:|---:|
| cân bằng (mặc định, khuyến nghị) | 2.09 MB | 0.9992 | 0.9985 | 0.9989 | 0.9994 |
| lite (nhẹ hơn) | 1.16 MB | 0.9991 | 0.9979 | 0.9989 | 0.9987 |
| nano (nhẹ nhất) | 0.68 MB | 0.9981 | 0.996 | 0.9979 | 0.9974 |
<!-- METRICS:END -->

<!-- MODELS:START -->
| Hệ thống | VTB Gold | TueCL Gold | UDD gold92 | UDD silver* |
|---|---:|---:|---:|---:|
| CunSeg native (teacher-exact) | 0.9822 | 0.9042 | 0.8571 | 0.9722 |
| PyVi | 0.9743 | 0.9174 | 0.8074 | 0.9563 |
| CunSeg -lite FP32 | 0.9684 | 0.9019 | 0.8273 | 0.9675 |
| CunSeg -max FP32 | 0.9678 | 0.9035 | 0.8242 | 0.9691 |
| CunSeg -lite INT8 | 0.9676 | 0.9024 | 0.8236 | 0.9677 |
| CunSeg balanced INT8 (default) | 0.9673 | 0.9027 | 0.8239 | 0.9689 |
| CunSeg -nano INT8 | 0.9638 | 0.8997 | 0.8215 | 0.9664 |
| Dictionary max-match | 0.9611 | 0.9119 | 0.8099 | 0.9440 |
| Underthesea | 0.9570 | 0.8994 | 0.7647 | 1.0000 |
| Stanza (tokenize) | 0.9361 | 0.8673 | 0.7500 | 0.7935 |
| Whitespace | 0.7525 | 0.6967 | 0.5874 | 0.5572 |

* Nhãn silver UDD-1 do pipeline Underthesea sinh: 1.0 là khớp tham chiếu, không phải độ chính xác.
<!-- MODELS:END -->

<!-- COMPARE:START -->
Per-suite detail (word-F1 / exact). gold63 = 63 hand-annotated sentences, held out;
native = the bundled rule engine (it defines the silver references, hence 1.0).

| Suite | n | balanced | max | lite | nano | native |
|---|---:|---|---|---|---|---|
| silver_test | 9568 | 0.9992 / 0.991 | 0.9992 / 0.991 | 0.9991 / 0.990 | 0.9981 / 0.980 | 1.0000 / 1.000 |
| silver_dev | 9703 | 0.9992 / 0.991 | 0.9992 / 0.991 | 0.9988 / 0.987 | 0.9979 / 0.977 | 1.0000 / 1.000 |
| gold63 | 63 | 0.8371 / 0.429 | 0.8371 / 0.429 | 0.8339 / 0.413 | 0.8371 / 0.413 | 0.8422 / 0.429 |
| hard12_orig | 202 | 0.9985 / 0.973 | 0.9985 / 0.973 | 0.9985 / 0.973 | 0.9957 / 0.930 | 1.0000 / 1.000 |
| hard12_lower | 202 | 0.9985 / 0.973 | 0.9984 / 0.973 | 0.9979 / 0.962 | 0.9960 / 0.941 | 1.0000 / 1.000 |
| long_join | 300 | 0.9989 / 0.930 | 0.9990 / 0.937 | 0.9989 / 0.927 | 0.9979 / 0.870 | 1.0000 / 1.000 |
| variant | 757 | 0.9994 / 0.991 | 0.9994 / 0.991 | 0.9987 / 0.982 | 0.9974 / 0.966 | 1.0000 / 1.000 |
| lower_silver | 3000 | 0.9992 / 0.991 | 0.9991 / 0.990 | 0.9992 / 0.991 | 0.9982 / 0.980 | 1.0000 / 1.000 |
| upper_silver | 1000 | 0.9984 / 0.982 | 0.9985 / 0.984 | 0.9977 / 0.976 | 0.9956 / 0.958 | 1.0000 / 1.000 |
| oov | — | 0.9977 / 0.967 | 0.9977 / 0.967 | 0.9986 / 0.981 | 0.9986 / 0.981 | — |
| punct_digit | 2833 | 0.9992 / 0.989 | 0.9992 / 0.989 | 0.9992 / 0.990 | 0.9980 / 0.974 | 1.0000 / 1.000 |
| wiki_test | 3013 | 0.9916 / 0.903 | 0.9918 / 0.904 | 0.9896 / 0.880 | 0.9873 / 0.857 | 0.9961 / 0.965 |
| wiki_lower | 3013 | 0.9940 / 0.923 | 0.9942 / 0.927 | 0.9911 / 0.890 | 0.9884 / 0.863 | 1.0000 / 1.000 |
| web_test | 3000 | 0.9936 / 0.917 | 0.9937 / 0.917 | 0.9918 / 0.899 | 0.9884 / 0.859 | 0.9988 / 0.985 |
| web_lower | 3000 | 0.9948 / 0.932 | 0.9949 / 0.933 | 0.9934 / 0.916 | 0.9901 / 0.876 | 1.0000 / 1.000 |
<!-- COMPARE:END -->

Phương pháp: silver-test = 9.568 câu held-out với nhãn teacher (RDR);
hard-12 = 12 bài văn, hạ thường (điều kiện CunLM), ref = native trên đúng
biến thể; long-join = câu held-out nối thành đoạn 100–140 âm tiết;
variant = subset biến thể chính tả (hoá/hóa, khoẻ/khỏe, kĩ/kỹ…); gold63 =
63 câu gán nhãn tay, không bao giờ dùng để train. JSON đầy đủ +
latency nằm ở `docs/BENCHMARK-SUITE.md` (repo research) / `metrics.json` (HF).

## Cấu trúc project

```
models/            artifact ONNX (balanced/max/lite/nano) + vocab + manifest + native .bin
src/               SDK Python tuỳ chọn (wheel tự đóng gói models/ lúc build)
examples/          node/ (đã kiểm chứng + parity check), python/, browser/
native-core/       binary Rust cho native engine
docs/              hợp đồng ONNX, guide INTEGRATION, BENCHMARKS, SHOWCASE, PLATFORMS, model card
tests/             conformance: golden (neural + native), API, Rust parity
```

## Hạn chế đã biết

Neural không bit-exact với teacher (lỗi tồn dư chủ yếu ở OOV/tên riêng);
chunk tối đa 512 âm tiết (đoạn dài hơn được cắt theo biên câu); không sửa
chính tả ngoài bộ chuẩn hoá của teacher; quy ước tách từ theo VnCoreNLP/VLSP.

## Roadmap

- Hiệu chuẩn confidence theo lớp biên.
- Distill cấp đoạn từ văn bản mới.
- Nén thêm mà không giảm chất lượng (INT4 cần phẫu thuật graph).

## License

Apache-2.0 cho cả code và weights. Teacher: RDRsegmenter (Apache-2.0);
VnCoreNLP (GPL-3.0) chỉ là tham chiếu đối sánh khi phát triển, không đóng
gói trong sản phẩm. Xem `LICENSE`, `MODEL_LICENSE.md`, `NOTICE.md`.

## Trích dẫn / liên kết

Nếu bạn dùng CunSeg, hãy trích dẫn nó và teacher mà nó distill:

```bibtex
@misc{cunseg2026,
  title        = {CunSeg: portable Vietnamese word segmentation (ONNX + native RDR-compatible engine)},
  author       = {{C{\'u}n Research}},
  year         = {2026},
  howpublished = {GitHub: https://github.com/cun-research/CunSeg; Hugging Face: https://huggingface.co/cun-research/CunSeg}
}

@inproceedings{nguyen2018rdrsegmenter,
  title     = {A Fast and Accurate Vietnamese Word Segmenter},
  author    = {Nguyen, Dat Quoc and Nguyen, Dai Quoc and Pham, Dang Duc and Nguyen, Son Bao and Phung, Dinh},
  booktitle = {Proceedings of LREC 2018},
  pages     = {2582--2587},
  year      = {2018},
  note      = {RDRsegmenter, Apache-2.0 --- teacher của model neural}
}
```

Dataset dùng để benchmark (không phân phối lại ở đây; nhớ ghi nguồn khi công bố
số liệu của bạn): UD Vietnamese-VTB và UD Vietnamese-TueCL (CC BY-SA 4.0,
<https://github.com/UniversalDependencies>), UDD-1
(<https://huggingface.co/datasets/undertheseanlp/UDD-1>). Khi so sánh với
VnCoreNLP nhớ trích thêm Nguyen et al., *VnCoreNLP: A Vietnamese NLP Toolkit*,
NAACL 2018 demo.

GitHub: <https://github.com/cun-research/CunSeg> ·
Hugging Face: <https://huggingface.co/cun-research/CunSeg>
