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
| silver_test (teacher held-out) | 0.9997 | 0.9989 | 0.9987 |
| hard12_lower (12 bài văn, chữ thường) | 0.9995 | 0.9981 | 0.9976 |
| wiki_test (Wikipedia, bài held-out) | 0.9942 | 0.9920 | 0.9910 |
| web_test (web, ngoài miền, FineWeb-2 test) | 0.9950 | 0.9936 | 0.9928 |
| oov (câu có âm tiết ngoài từ vựng) | 0.9995 | 0.9974 | 0.9979 |
| UD-VTB gold | 0.9810 | 0.9806 | 0.9800 |
| UD-TueCL gold | 0.9023 | 0.9023 | 0.9029 |
| UDD gold92 | 0.8544 | 0.8494 | 0.8389 |

So với PyVi, Underthesea, Stanza trên cùng dữ liệu: bảng bên dưới; hơn/kém, tốc độ, hạn chế: [docs/COMPARISON.vi.md](docs/COMPARISON.vi.md).

So với VnCoreNLP / RDRsegmenter trên 63 câu gán nhãn tay (gold63):

| Backend | word-F1 | exact | warm ms/câu | cold start |
|---|---:|---:|---:|---:|
| VnCoreNLP (Java, GPL) | 0.8422 | 0.413 | 0.254 | 20.92 s |
| RDRsegmenter (Java, Apache-2.0) | 0.8422 | 0.413 | 0.421 | — |
| CunSeg native (`cun-seg.bin`) | 0.8422 | 0.429 | 1.033 | 0.03 s |
| CunSeg balanced INT8 (`cun-seg.onnx`) | 0.8422 | 0.429 | 0.440 | 0.17 s |

Hai dòng Java đo một lần cho v1.0.0 bằng bộ chấm cũ, không đo lại ở bản này.

Tốc độ CPU 1 luồng:

| Profile | câu, thời gian giữa | văn bản dài |
|---|---:|---:|
| balanced | 0.44 ms | 81,422 âm tiết/s |
| lite | 0.35 ms | 106,429 âm tiết/s |
| nano | 0.32 ms | 120,511 âm tiết/s |

Ca lạ (tham chiếu = engine native trên chính văn bản đã biến dạng), word-F1:

| Nhóm | balanced | lite | nano |
|---|---:|---:|---:|
| nfd_input | 0.9991 | 0.9982 | 0.9991 |
| random_case | 0.9927 | 0.9891 | 0.9868 |
| upper_all | 0.9996 | 0.9975 | 0.9949 |
| title_every | 0.9655 | 0.9170 | 0.9232 |
| no_diacritics | 0.9996 | 0.9991 | 0.9993 |
| no_space_punct | 0.9630 | 0.9635 | 0.9600 |
| elongated_chat | 1.0000 | 0.9957 | 0.9931 |
| line_broken | 0.9815 | 0.9791 | 0.9764 |
| dialogue_dash | 1.0000 | 0.9992 | 0.9992 |
| markdown_code | 0.8525 | 0.8500 | 0.8517 |
| numbers | 0.9996 | 0.9996 | 0.9996 |
| address_phone | 1.0000 | 0.9992 | 0.9992 |
| codeswitch | 1.0000 | 0.9994 | 0.9994 |
| emoji_social | 0.9996 | 0.9985 | 0.9982 |

Huấn luyện: distill từ engine native (RDR, teacher-exact) trên khoảng 9 triệu hàng: câu Wikipedia tiếng Việt và câu web FineWeb-2 cùng các biến thể (rAnDoM case, markdown, số, địa chỉ, thiếu khoảng trắng). Không có câu test nào trong dữ liệu train. File INT8 lượng tử tĩnh (QDQ): chạy batch cho kết quả y hệt batch=1.
<!-- RESULTS:END -->

<!-- VERSIONS:START -->
## v1.0.0 và v1.1.0

| Word F1 | balanced v1.0.0 | balanced v1.1.0 | lite v1.0.0 | lite v1.1.0 | nano v1.0.0 | nano v1.1.0 |
|---|---:|---:|---:|---:|---:|---:|
| UD-VTB (nhãn tay) | 0.9763 | 0.9810 | 0.9752 | 0.9806 | 0.9730 | 0.9800 |
| UD-TueCL (nhãn tay) | 0.9029 | 0.9023 | 0.9012 | 0.9023 | 0.9022 | 0.9029 |
| UDD gold92 (nhãn tay) | 0.8388 | 0.8544 | 0.8333 | 0.8494 | 0.8287 | 0.8389 |
| Wikipedia | 0.9825 | 0.9942 | 0.9806 | 0.9920 | 0.9785 | 0.9910 |
| Web | 0.9874 | 0.9950 | 0.9854 | 0.9936 | 0.9823 | 0.9928 |
| 12 bài văn, chữ thường | 0.9932 | 0.9995 | 0.9926 | 0.9981 | 0.9903 | 0.9976 |
| Chữ hoa thường lẫn lộn | 0.9924 | 0.9927 | 0.9589 | 0.9891 | 0.9456 | 0.9868 |
| Markdown và code | 0.7221 | 0.8525 | 0.7230 | 0.8500 | 0.7210 | 0.8517 |
| Dung lượng file (MB) | 2.09 | 2.35 | 1.16 | 1.17 | 0.68 | 0.69 |
| Câu, thời gian giữa (ms) | 0.42 | 0.44 | 0.38 | 0.35 | 0.34 | 0.32 |
| Văn bản dài (âm tiết/giây) | 79,947 | 81,422 | 90,384 | 106,429 | 102,314 | 120,511 |

Hai cột v1.0.0 và v1.1.0 được đo trên cùng một máy, cùng văn bản, cùng bộ chấm và cùng nhãn tham chiếu. Mỗi phiên bản chạy bằng model và code của chính nó. Số nào kém đi vẫn ghi nguyên như đo được.

Cách chấm đã thay đổi so với README của v1.0.0. Bộ chấm mới so vị trí ký tự của từng từ và tính câu không căn khớp được là sai (trước đây bỏ qua câu đó). Nhãn tham chiếu của wiki_test và web_test được engine native tạo lại trên đúng đoạn văn được chấm. Bản v1.0.0 đã được đo lại bằng bộ chấm này, nên các số v1.0.0 ở đây khác với README của v1.0.0.

Bảng đầy đủ (mọi bộ test, mọi profile) và danh sách 67 số kém đi: [docs/COMPARISON.vi.md](docs/COMPARISON.vi.md).
<!-- VERSIONS:END -->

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
| cân bằng (mặc định, khuyến nghị) | 2.35 MB | 0.9997 | 0.9995 | 0.9995 | 0.9995 |
| lite (nhẹ hơn) | 1.17 MB | 0.9989 | 0.9981 | 0.9986 | 0.9988 |
| nano (nhẹ nhất) | 0.69 MB | 0.9987 | 0.9976 | 0.9984 | 0.9986 |
<!-- METRICS:END -->

<!-- MODELS:START -->
| Hệ thống | VTB Gold | TueCL Gold | UDD gold92 | UDD silver* |
|---|---:|---:|---:|---:|
| CunSeg native (`cun-seg.bin`) | 0.9822 | 0.9023 | 0.8575 | 0.9715 |
| CunSeg max FP32 | 0.9815 | 0.9023 | 0.8558 | 0.9716 |
| CunSeg balanced INT8 (default) | 0.9810 | 0.9023 | 0.8544 | 0.9716 |
| CunSeg lite INT8 | 0.9806 | 0.9023 | 0.8494 | 0.9713 |
| CunSeg nano INT8 | 0.9800 | 0.9029 | 0.8389 | 0.9709 |
| PyVi | 0.9743 | 0.9093 | 0.8094 | 0.9476 |
| Dictionary max-match | 0.9611 | 0.9119 | 0.8076 | 0.9434 |
| Underthesea | 0.9553 | 0.8994 | 0.7647 | 1.0000 |
| Stanza (tokenize) | 0.8830 | 0.8444 | 0.6918 | 0.8376 |
| Whitespace | 0.7525 | 0.6612 | 0.5874 | 0.5575 |

\* Nhãn silver UDD-1 do pipeline Underthesea sinh: 1.0 là khớp tham chiếu, không phải độ chính xác.
<!-- MODELS:END -->

<!-- COMPARE:START -->
Chi tiết từng bộ (word-F1 / exact). gold63 = 63 câu gán nhãn tay, không dùng để train;
native = engine luật đi kèm (nó tạo nhãn silver, nên bằng 1.0).

| Suite | n | balanced | max | lite | nano | native |
|---|---:|---|---|---|---|---|
| silver_test | 9568 | 0.9997 / 0.996 | 0.9997 / 0.996 | 0.9989 / 0.988 | 0.9987 / 0.985 | 1.0000 / 1.000 |
| silver_dev | 9703 | 0.9996 / 0.996 | 0.9997 / 0.996 | 0.9989 / 0.987 | 0.9984 / 0.982 | 1.0000 / 1.000 |
| gold63 | 63 | 0.8422 / 0.429 | 0.8422 / 0.429 | 0.8406 / 0.429 | 0.8374 / 0.413 | 0.8422 / 0.429 |
| variant | 757 | 0.9995 / 0.993 | 0.9995 / 0.993 | 0.9988 / 0.983 | 0.9986 / 0.980 | 1.0000 / 1.000 |
| punct_digit | 2833 | 0.9995 / 0.993 | 0.9995 / 0.993 | 0.9988 / 0.985 | 0.9985 / 0.980 | 1.0000 / 1.000 |
| long_join | 300 | 0.9995 / 0.970 | 0.9995 / 0.970 | 0.9986 / 0.917 | 0.9984 / 0.903 | 1.0000 / 1.000 |
| lower_silver | 3000 | 0.9998 / 0.997 | 0.9998 / 0.997 | 0.9990 / 0.988 | 0.9987 / 0.986 | 1.0000 / 1.000 |
| upper_silver | 1000 | 0.9993 / 0.992 | 0.9992 / 0.991 | 0.9981 / 0.979 | 0.9982 / 0.980 | 1.0000 / 1.000 |
| wiki_test | 3013 | 0.9942 / 0.938 | 0.9942 / 0.938 | 0.9920 / 0.909 | 0.9910 / 0.895 | 1.0000 / 1.000 |
| wiki_lower | 3013 | 0.9945 / 0.940 | 0.9945 / 0.940 | 0.9915 / 0.898 | 0.9898 / 0.877 | 1.0000 / 1.000 |
| web_test | 3000 | 0.9950 / 0.945 | 0.9949 / 0.944 | 0.9936 / 0.927 | 0.9928 / 0.916 | 1.0000 / 1.000 |
| web_lower | 3000 | 0.9953 / 0.951 | 0.9953 / 0.950 | 0.9934 / 0.925 | 0.9924 / 0.915 | 1.0000 / 1.000 |
| hard12_orig | 202 | 0.9995 / 0.990 | 0.9995 / 0.990 | 0.9984 / 0.970 | 0.9979 / 0.965 | 1.0000 / 1.000 |
| hard12_lower | 202 | 0.9995 / 0.990 | 0.9995 / 0.990 | 0.9981 / 0.965 | 0.9976 / 0.960 | 1.0000 / 1.000 |
| oov | — | 0.9995 / 0.993 | 0.9995 / 0.993 | 0.9974 / 0.964 | 0.9979 / 0.975 | — |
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
