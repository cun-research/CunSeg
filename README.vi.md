# CunSeg — Tách từ tiếng Việt (ONNX + engine rule native)

Tách từ tiếng Việt nhẹ, tương thích VnCoreNLP/RDRsegmenter, chạy offline.
Hai engine, một bộ artifact:

- **Native** (`cun-seg.bin`, mặc định trong wrapper Python): port rule của
  RDRsegmenter Apache-2.0 — cho cùng kết quả với teacher Java trên cả 8.946
  câu held-out. Dùng khi cần tương thích token-ID chính xác. Engine này không đổi ở v1.2.0.
- **Neural ONNX**: embedding âm tiết + char-CNN đa kernel + dilated TCN
  (7 khối, dilation 1–64, trường tiếp nhận ±127 âm tiết), gán nhãn B/I,
  distill từ chính teacher Apache-2.0 đó. **Các cải tiến của v1.2.0 nằm ở engine này,
  bật bằng `Segmenter(mode="neural")`.** Nên dùng cho văn bản không dấu, tiêu đề, chat
  và dấu câu viết liền không có dấu cách.

[English](README.md) · [Model trên Hugging Face](https://huggingface.co/cun-research/CunSeg) · [Guide tích hợp (mọi nền tảng)](docs/INTEGRATION.md) · [Chạy mọi nền tảng](docs/RUN-ANYWHERE.md)

<!-- RESULTS:START -->
### Kết quả (word-F1, bộ test đóng băng, không train trên test)

| Bộ test | balanced | lite | nano |
|---|---:|---:|---:|
| silver_test (teacher held-out) | 0.9959 | 0.9955 | 0.9949 |
| hard12_lower (12 bài văn, chữ thường) | 0.9952 | 0.9938 | 0.9922 |
| wiki_test (Wikipedia, bài held-out) | 0.9943 | 0.9935 | 0.9927 |
| web_test (web, ngoài miền, FineWeb-2 test) | 0.9955 | 0.9949 | 0.9940 |
| oov (câu có âm tiết ngoài từ vựng) | 0.9963 | 0.9952 | 0.9950 |
| UD-VTB gold | 0.9830 | 0.9826 | 0.9821 |
| UD-TueCL gold | 0.9046 | 0.9045 | 0.9046 |
| UDD gold92 | 0.8523 | 0.8537 | 0.8506 |

So với PyVi, Underthesea, Stanza trên cùng dữ liệu: bảng bên dưới; hơn/kém, tốc độ, hạn chế: [docs/COMPARISON.vi.md](docs/COMPARISON.vi.md).

So với VnCoreNLP / RDRsegmenter trên 63 câu gán nhãn tay (gold63):

| Backend | word-F1 | exact | warm ms/câu | cold start |
|---|---:|---:|---:|---:|
| VnCoreNLP (Java, GPL) | 0.8422 | 0.413 | 0.254 | 20.92 s |
| RDRsegmenter (Java, Apache-2.0) | 0.8422 | 0.413 | 0.421 | — |
| CunSeg native (`cun-seg.bin`) | 0.8422 | 0.429 | 1.038 | 0.04 s |
| CunSeg balanced INT8 (`cun-seg.onnx`) | 0.8457 | 0.444 | 0.437 | 0.17 s |

Hai dòng Java đo một lần cho v1.0.0 bằng bộ chấm cũ, không đo lại ở bản này.

Tốc độ CPU 1 luồng:

| Profile | câu, thời gian giữa | văn bản dài |
|---|---:|---:|
| balanced | 0.44 ms | 83,623 âm tiết/s |
| lite | 0.34 ms | 111,136 âm tiết/s |
| nano | 0.31 ms | 124,676 âm tiết/s |

Văn bản lạ và văn bản ngoài miền (nhãn người gán, giữ nguyên khi câu bị làm hỏng; teencode: nhãn của câu sạch), word-F1:

| Nhóm | balanced | lite | nano |
|---|---:|---:|---:|
| nguyên bản | 0.9832 | 0.9826 | 0.9821 |
| gõ không dấu | 0.9645 | 0.9573 | 0.9544 |
| Viết Hoa Mọi Từ | 0.9761 | 0.9747 | 0.9772 |
| dòng tiêu đề viết hoa | 0.9746 | 0.9733 | 0.9757 |
| VIẾT HOA TOÀN BỘ | 0.9808 | 0.9790 | 0.9792 |
| hoa thường lẫn lộn | 0.9802 | 0.9783 | 0.9784 |
| thiếu dấu cách sau dấu câu | 0.9726 | 0.9724 | 0.9708 |
| kéo dài chữ (`đẹppp`) | 0.9828 | 0.9823 | 0.9815 |
| bị ngắt dòng | 0.9814 | 0.9810 | 0.9805 |
| URL và email | 0.9856 | 0.9846 | 0.9851 |
| số hiệu văn bản và mã | 0.9851 | 0.9830 | 0.9836 |
| Markdown | 0.9870 | 0.9864 | 0.9869 |
| chat, teencode | 0.9674 | 0.9588 | 0.9525 |
| 9 miền khác, câu mà native và v1.1.0 giống nhau (đáp án do AI duyệt) | 0.9889 | 0.9865 | 0.9901 |
| 9 miền khác, câu mà native và v1.1.0 khác nhau (đáp án do AI duyệt) | 0.9440 | 0.9473 | 0.9508 |

Huấn luyện: distill từ engine native (RDR) trên 10,7 triệu hàng (305 triệu âm tiết) từ Wikipedia tiếng Việt và văn bản web FineWeb-2, kèm các biến thể (chữ thường, tiêu đề, không dấu, chat, gõ sai, markdown, thiếu khoảng trắng) mang nhãn của câu sạch. Hàng có tám âm tiết liền nhau trùng với bộ test đã bị loại. File INT8 lượng tử tĩnh (QDQ): chạy batch cho kết quả y hệt batch=1.
<!-- RESULTS:END -->

<!-- VERSIONS:START -->
## v1.1.0 và v1.2.0

| Word F1 | balanced v1.1.0 | balanced v1.2.0 | lite v1.1.0 | lite v1.2.0 | nano v1.1.0 | nano v1.2.0 |
|---|---:|---:|---:|---:|---:|---:|
| UD-VTB (nhãn tay) | 0.9810 | 0.9830 | 0.9806 | 0.9826 | 0.9800 | 0.9821 |
| UD-TueCL (nhãn tay) | 0.9023 | 0.9046 | 0.9023 | 0.9045 | 0.9029 | 0.9046 |
| UDD gold92 (nhãn tay) | 0.8544 | 0.8523 | 0.8494 | 0.8537 | 0.8389 | 0.8506 |
| Wikipedia | 0.9942 | 0.9943 | 0.9920 | 0.9935 | 0.9910 | 0.9927 |
| Web | 0.9950 | 0.9955 | 0.9936 | 0.9949 | 0.9928 | 0.9940 |
| 12 bài văn, chữ thường | 0.9995 | 0.9952 | 0.9981 | 0.9938 | 0.9976 | 0.9922 |
| UD-VTB gõ không dấu | 0.7745 | 0.9645 | 0.7745 | 0.9573 | 0.7741 | 0.9544 |
| UD-VTB Viết Hoa Mọi Từ | 0.5783 | 0.9761 | 0.5710 | 0.9747 | 0.5717 | 0.9772 |
| UD-VTB thiếu dấu cách sau dấu câu | 0.7903 | 0.9726 | 0.7902 | 0.9724 | 0.7888 | 0.9708 |
| Chat, teencode | 0.6997 | 0.9674 | 0.6990 | 0.9588 | 0.6998 | 0.9525 |
| 9 miền khác, câu mà native và v1.1.0 giống nhau (đáp án do AI duyệt) | 0.9897 | 0.9889 | 0.9901 | 0.9865 | 0.9901 | 0.9901 |
| 9 miền khác, câu mà native và v1.1.0 khác nhau (đáp án do AI duyệt) | 0.8877 | 0.9440 | 0.8962 | 0.9473 | 0.8986 | 0.9508 |
| Dung lượng file (MB) | 2.35 | 2.35 | 1.17 | 1.17 | 0.69 | 0.69 |
| Câu, thời gian giữa (ms) | 0.45 | 0.44 | 0.35 | 0.34 | 0.32 | 0.31 |
| Văn bản dài (âm tiết/giây) | 80,620 | 83,623 | 106,886 | 111,136 | 121,544 | 124,676 |

Hai cột v1.1.0 và v1.2.0 được đo trên cùng một máy, cùng văn bản, cùng bộ chấm và cùng nhãn tham chiếu. Mỗi phiên bản chạy bằng model và code của chính nó. Số nào kém đi vẫn ghi nguyên như đo được.

- Thêm bộ đo có đáp án đúng cho văn bản bị biến dạng: `vtb/...` (câu do người tách từ, biến đổi theo 17 cách), `synth/...` và `ood/...` (văn bản ngoài miền của dữ liệu train). Cả hai phiên bản được đo bằng cùng một bộ chấm.
- Ở các bộ `extreme/...`, `lower_silver`, `upper_silver`, `wiki_lower` và `web_lower`, tham chiếu là đầu ra của engine native trên chính văn bản đã biến đổi, vốn sai với văn bản không dấu hoặc viết hoa. v1.2.0 tách như trên văn bản sạch nên điểm ở các bộ này thấp hơn. Hãy so hai phiên bản trên `vtb/...` và `synth/...`.
- `silver_test` giảm từ 0,9997 xuống 0,9959. Tham chiếu là RDRsegmenter, engine này tách rời `người ta`, `vì sao`, `ra sao` và `cô ta`. Nếu ghép bốn cặp này trong tham chiếu, bản balanced đạt 0,9991.

Bảng đầy đủ (mọi bộ test, mọi profile) và danh sách 408 số kém đi: [docs/COMPARISON.vi.md](docs/COMPARISON.vi.md).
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
| cân bằng (mặc định, khuyến nghị) | 2.35 MB | 0.9959 | 0.9952 | 0.9953 | 0.9972 |
| lite (nhẹ hơn) | 1.17 MB | 0.9955 | 0.9938 | 0.9951 | 0.9968 |
| nano (nhẹ nhất) | 0.69 MB | 0.9949 | 0.9922 | 0.9945 | 0.9959 |
<!-- METRICS:END -->

<!-- MODELS:START -->
| Hệ thống | VTB Gold | TueCL Gold | UDD gold92 | UDD silver* |
|---|---:|---:|---:|---:|
| CunSeg balanced INT8 (default) | 0.9830 | 0.9046 | 0.8523 | 0.9715 |
| CunSeg max FP32 | 0.9828 | 0.9046 | 0.8537 | 0.9716 |
| CunSeg lite INT8 | 0.9826 | 0.9045 | 0.8537 | 0.9714 |
| CunSeg native (`cun-seg.bin`) | 0.9822 | 0.9023 | 0.8575 | 0.9715 |
| CunSeg nano INT8 | 0.9821 | 0.9046 | 0.8506 | 0.9720 |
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
| silver_test | 9568 | 0.9959 / 0.955 | 0.9959 / 0.955 | 0.9955 / 0.951 | 0.9949 / 0.944 | 1.0000 / 1.000 |
| silver_dev | 9703 | 0.9955 / 0.952 | 0.9956 / 0.952 | 0.9951 / 0.947 | 0.9945 / 0.942 | 1.0000 / 1.000 |
| gold63 | 63 | 0.8457 / 0.444 | 0.8422 / 0.429 | 0.8409 / 0.429 | 0.8374 / 0.413 | 0.8422 / 0.429 |
| variant | 757 | 0.9972 / 0.966 | 0.9973 / 0.966 | 0.9968 / 0.958 | 0.9959 / 0.946 | 1.0000 / 1.000 |
| punct_digit | 2833 | 0.9974 / 0.968 | 0.9975 / 0.968 | 0.9971 / 0.963 | 0.9963 / 0.954 | 1.0000 / 1.000 |
| long_join | 300 | 0.9953 / 0.753 | 0.9954 / 0.757 | 0.9951 / 0.750 | 0.9945 / 0.703 | 1.0000 / 1.000 |
| lower_silver | 3000 | 0.9955 / 0.949 | 0.9956 / 0.950 | 0.9951 / 0.946 | 0.9943 / 0.937 | 1.0000 / 1.000 |
| upper_silver | 1000 | 0.9907 / 0.903 | 0.9908 / 0.903 | 0.9904 / 0.900 | 0.9898 / 0.895 | 1.0000 / 1.000 |
| wiki_test | 3013 | 0.9943 / 0.936 | 0.9942 / 0.935 | 0.9935 / 0.924 | 0.9927 / 0.915 | 1.0000 / 1.000 |
| wiki_lower | 3013 | 0.9644 / 0.734 | 0.9643 / 0.732 | 0.9635 / 0.727 | 0.9632 / 0.725 | 1.0000 / 1.000 |
| web_test | 3000 | 0.9955 / 0.946 | 0.9955 / 0.946 | 0.9949 / 0.938 | 0.9940 / 0.926 | 1.0000 / 1.000 |
| web_lower | 3000 | 0.9874 / 0.862 | 0.9874 / 0.861 | 0.9869 / 0.858 | 0.9856 / 0.848 | 1.0000 / 1.000 |
| hard12_orig | 202 | 0.9987 / 0.980 | 0.9987 / 0.980 | 0.9979 / 0.965 | 0.9971 / 0.960 | 1.0000 / 1.000 |
| hard12_lower | 202 | 0.9952 / 0.946 | 0.9953 / 0.946 | 0.9938 / 0.926 | 0.9922 / 0.906 | 1.0000 / 1.000 |
| oov | — | 0.9963 / 0.951 | 0.9960 / 0.947 | 0.9952 / 0.943 | 0.9950 / 0.939 | — |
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
chunk tối đa 512 âm tiết (đoạn dài hơn được cắt theo biên câu); văn bản
không dấu vốn nhập nhằng nên kết quả thấp hơn văn bản có dấu; không sửa
chính tả ngoài bộ chuẩn hoá của teacher; quy ước tách từ theo VnCoreNLP/VLSP.

## Roadmap

- Hiệu chuẩn confidence theo lớp biên.
- Distill cấp đoạn từ văn bản mới.
- Nén thêm mà không giảm chất lượng (INT4 cần phẫu thuật graph).

## Giấy phép và tác giả

Tác giả: **Nguyễn Trung Nhẫn** ([nhannt201](https://github.com/nhannt201), Cún Research).

Bạn được dùng miễn phí, kể cả cho mục đích thương mại. Nếu người khác thấy hoặc dùng được thứ bạn làm ra với CunSeg (sản phẩm, dịch vụ, repo, model, dataset, bài báo), bạn phải khai báo: ghi tên CunSeg, tên tác giả, link nguồn và cho biết bạn có sửa đổi hay không. Một dòng như sau là đủ:

> This product uses CunSeg by Nguyễn Trung Nhẫn (Cún Research),
> https://github.com/cun-research/CunSeg

Đây là điều khoản của **Apache License 2.0 with Attribution Condition** trong `LICENSE`, áp dụng cho cả
code và trọng số. Các bản đến 1.1.0 vẫn theo Apache License 2.0 gốc. Teacher:
RDRsegmenter (Apache-2.0); VnCoreNLP (GPL-3.0) chỉ là tham chiếu đối sánh khi
phát triển, không đóng gói trong sản phẩm. Xem thêm `MODEL_LICENSE.md` và `NOTICE.md`.

## Trích dẫn / liên kết

Hãy trích dẫn CunSeg và teacher mà nó distill. `CITATION.cff` có cùng thông tin này cho GitHub và phần mềm quản lý tài liệu tham khảo.

```bibtex
@misc{cunseg2026,
  title        = {CunSeg: portable Vietnamese word segmentation (ONNX + native RDR-compatible engine)},
  author       = {Nguyễn, Trung Nhẫn and {Cún Research}},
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
