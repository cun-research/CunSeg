# CunSeg: tách từ tiếng Việt

`hà nội là thủ đô của việt nam` → `hà_nội là thủ_đô của việt_nam`

Các model nhỏ, chạy offline trên CPU. Model tách được cả văn bản gõ không dấu, VIẾT HOA hoặc Viết Hoa Mọi Từ, teencode,
và văn bản thiếu dấu cách sau dấu câu.

Từ v1.3.0, một thư viện Rust làm toàn bộ công việc: chương trình và DLL cho Windows, thư viện cho Android, WebAssembly cho
trình duyệt, và gói Python. Không cần ONNX Runtime, NumPy, Java hay mạng.

[Model trên Hugging Face](https://huggingface.co/cun-research/CunSeg) · [English](README.md) · [Dùng trên mọi nền tảng](docs/INTEGRATION.md) · [Tải về](https://github.com/cun-research/CunSeg/releases)

## Dùng nhanh

Windows, không cần Python (`cunseg-<version>-windows-x64.zip` ở trang release):

```bat
chcp 65001
echo Học sinh đi học bằng xe đạp. | cunseg.exe
cunseg.exe in.txt > out.txt
```

Python 3.10 trở lên, Linux x86-64 và Windows x64 (wheel ở trang release, có sẵn model):

```python
from cunseg import Segmenter

m = Segmenter()                       # balanced; profile="max", "lite", "nano"
m.segment("Học sinh đi học bằng xe đạp.")          # 'Học_sinh đi học bằng xe_đạp .'
m.segment_offsets("Học sinh đi học.")              # từ kèm vị trí trong văn bản
Segmenter(threads=0).segment_batch(texts)          # dùng hết CPU
Segmenter(mode="native")                           # bộ luật: đúng các từ của RDRsegmenter / VnCoreNLP
```

Android, trình duyệt, Node.js, C, C++, C#, Java, Rust: [docs/INTEGRATION.md](docs/INTEGRATION.md).

## Model

| File | Profile | Từ vựng đi kèm |
|---|---|---|
| `cun-seg.onnx` | balanced, INT8 (**mặc định**) | `vocab.json` |
| `cun-seg-max.onnx` | max, INT8: mạng lớn hơn, chất lượng cao nhất | `vocab.json` |
| `cun-seg-lite.onnx` | lite, INT8 | `vocab-lite.json` |
| `cun-seg-nano.onnx` | nano, INT8: nhỏ nhất | `vocab-nano.json` |
| `cun-seg.bin` | native: bộ luật của RDRsegmenter, không có mạng nơ-ron | không có |

Để model và từ vựng của nó cùng một chỗ, không ghép file của hai bản phát hành. `manifest.json` ghi SHA-256 của từng file.
File là ONNX thông thường nên runtime khác cũng chạy được: [docs/ONNX_CONTRACT.md](docs/ONNX_CONTRACT.md).

**Chuyển từ v1.2:** `Segmenter()` nay chạy model neural balanced. Đến v1.2.1 lệnh này chạy bộ luật;
`Segmenter(mode="native")` vẫn chạy bộ luật. `max` trước đây là bản FP32 của balanced, nay là một mạng INT8 lớn hơn.
Tuỳ chọn `providers`, `decode_words` và các module `cunseg.infer`, `cunseg.features`, `cunseg.native` đã bỏ.

<!-- VERSIONS:START -->
## v1.2.1 và v1.3.0

| Word F1 | balanced v1.2.1 | balanced v1.3.0 | max v1.2.1 | max v1.3.0 | lite v1.2.1 | lite v1.3.0 | nano v1.2.1 | nano v1.3.0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| UD-VTB (nhãn tay) | 0.9830 | 0.9830 | 0.9828 | 0.9836 | 0.9826 | 0.9827 | 0.9821 | 0.9815 |
| UD-TueCL (nhãn tay) | 0.9046 | 0.9046 | 0.9046 | 0.9041 | 0.9045 | 0.9054 | 0.9046 | 0.9049 |
| UDD gold92 (nhãn tay) | 0.8523 | 0.8562 | 0.8537 | 0.8536 | 0.8537 | 0.8429 | 0.8506 | 0.8503 |
| Wikipedia | 0.9943 | 0.9933 | 0.9942 | 0.9935 | 0.9935 | 0.9926 | 0.9927 | 0.9914 |
| Web | 0.9955 | 0.9944 | 0.9955 | 0.9949 | 0.9949 | 0.9940 | 0.9940 | 0.9933 |
| 12 bài văn, chữ thường | 0.9952 | 0.9934 | 0.9953 | 0.9926 | 0.9938 | 0.9924 | 0.9922 | 0.9897 |
| UD-VTB gõ không dấu | 0.9645 | 0.9761 | 0.9640 | 0.9781 | 0.9573 | 0.9715 | 0.9544 | 0.9700 |
| UD-VTB Viết Hoa Mọi Từ | 0.9761 | 0.9793 | 0.9770 | 0.9800 | 0.9747 | 0.9789 | 0.9772 | 0.9780 |
| UD-VTB thiếu dấu cách sau dấu câu | 0.9726 | 0.9733 | 0.9718 | 0.9738 | 0.9724 | 0.9727 | 0.9708 | 0.9744 |
| Chat, teencode | 0.9674 | 0.9817 | 0.9662 | 0.9838 | 0.9588 | 0.9788 | 0.9525 | 0.9752 |
| 9 miền khác, câu mà native và v1.1.0 giống nhau (đáp án do AI duyệt) | 0.9889 | 0.9877 | 0.9889 | 0.9877 | 0.9865 | 0.9865 | 0.9901 | 0.9877 |
| 9 miền khác, câu mà native và v1.1.0 khác nhau (đáp án do AI duyệt) | 0.9440 | 0.9505 | 0.9454 | 0.9518 | 0.9473 | 0.9497 | 0.9508 | 0.9439 |
| Câu khó: tiêu đề gõ không dấu (`Tieu De Khong Dau`) | 0.7931 | 0.9544 | 0.7945 | 0.9624 | 0.8057 | 0.9423 | 0.7444 | 0.9486 |
| Câu khó: viết hoa toàn bộ, không dấu | 0.9489 | 0.9543 | 0.9489 | 0.9548 | 0.9346 | 0.9502 | 0.9315 | 0.9493 |
| Câu khó: teencode, thiếu dấu cách sau dấu câu | 0.9725 | 0.9740 | 0.9722 | 0.9749 | 0.9706 | 0.9709 | 0.9684 | 0.9697 |
| Câu khó: bình luận thật có teencode | 0.9785 | 0.9761 | 0.9785 | 0.9681 | 0.9833 | 0.9737 | 0.9832 | 0.9687 |
| Câu khó: từ hiếm | 0.9666 | 0.9737 | 0.9701 | 0.9737 | 0.9737 | 0.9665 | 0.9664 | 0.9701 |
| Câu khó: tên người | 0.9837 | 0.9868 | 0.9837 | 0.9868 | 0.9837 | 0.9838 | 0.9807 | 0.9868 |
| Câu khó: chữ có hai cách tách, câu thật | 0.9476 | 0.9568 | 0.9476 | 0.9568 | 0.9577 | 0.9558 | 0.9485 | 0.9577 |
| Câu khó: chữ có hai cách tách, câu viết riêng để thử | 0.9143 | 0.9187 | 0.9143 | 0.9275 | 0.9070 | 0.9292 | 0.9067 | 0.9305 |
| Câu khó: **trung bình** | 0.9630 | 0.9734 | 0.9635 | 0.9739 | 0.9633 | 0.9726 | 0.9583 | 0.9726 |
| Dung lượng file (MB) | 2.35 | 2.35 | 9.03 | 4.08 | 1.17 | 1.17 | 0.69 | 0.69 |
| Câu, thời gian giữa (ms) | 0.46 | 0.20 | 0.96 | 0.34 | 0.38 | 0.15 | 0.37 | 0.10 |
| Văn bản dài (âm tiết/giây) | 76,206 | 168,239 | 32,606 | 90,179 | 96,383 | 239,435 | 107,733 | 416,101 |

Hai cột v1.2.1 và v1.3.0 được đo trên cùng một máy, cùng văn bản, cùng bộ chấm và cùng nhãn tham chiếu. Mỗi phiên bản chạy bằng model và code của chính nó. Số nào kém đi vẫn ghi nguyên như đo được.

- `hard/...` là bộ mới: 18 loại câu khó, xem mục "Bộ câu khó" trong `docs/COMPARISON.vi.md`. Cả hai phiên bản được đo trên bộ này.
- Ở `extreme/...`, `lower_silver`, `upper_silver`, `wiki_lower` và `web_lower`, tham chiếu là đầu ra của bộ luật trên chính văn bản đã biến đổi, vốn hay sai với văn bản không dấu hoặc viết hoa. Số thấp hơn ở đó có thể là tách đúng hơn. Hãy so hai phiên bản trên `hard/...`, `vtb/...` và `synth/...`.
- Tốc độ của v1.2.1 là của gói Python với ONNX Runtime, tốc độ của v1.3.0 là của gói Python với thư viện Rust. Bộ xử lý dùng để đo (Intel Core i5-14400F) có AVX-VNNI. Trên bộ xử lý không có AVX-VNNI, các model INT8 chậm hơn bảng khoảng 2 đến 3 lần.

Bảng đầy đủ (mọi bộ test, mọi profile) và danh sách 379 số kém đi: [docs/COMPARISON.vi.md](docs/COMPARISON.vi.md).
<!-- VERSIONS:END -->

<!-- RESULTS:START -->
### Kết quả (word-F1, bộ test đóng băng, không train trên test)

| Bộ test | balanced | max | lite | nano |
|---|---:|---:|---:|---:|
| silver_test (teacher held-out) | 0.9955 | 0.9955 | 0.9952 | 0.9945 |
| hard12_lower (12 bài văn, chữ thường) | 0.9934 | 0.9926 | 0.9924 | 0.9897 |
| wiki_test (Wikipedia, bài held-out) | 0.9933 | 0.9935 | 0.9926 | 0.9914 |
| web_test (web, ngoài miền, FineWeb-2 test) | 0.9944 | 0.9949 | 0.9940 | 0.9933 |
| oov (câu có âm tiết ngoài từ vựng) | 0.9934 | 0.9952 | 0.9944 | 0.9939 |
| UD-VTB gold | 0.9830 | 0.9836 | 0.9827 | 0.9815 |
| UD-TueCL gold | 0.9046 | 0.9041 | 0.9054 | 0.9049 |
| UDD gold92 | 0.8562 | 0.8536 | 0.8429 | 0.8503 |

So với PyVi, Underthesea, Stanza trên cùng dữ liệu: bảng bên dưới; hơn/kém, tốc độ, hạn chế: [docs/COMPARISON.vi.md](docs/COMPARISON.vi.md).

So với VnCoreNLP / RDRsegmenter trên 63 câu gán nhãn tay (gold63):

| Backend | word-F1 | exact | warm ms/câu | cold start |
|---|---:|---:|---:|---:|
| VnCoreNLP (Java, GPL) | 0.8422 | 0.413 | 0.254 | 20.92 s |
| RDRsegmenter (Java, Apache-2.0) | 0.8422 | 0.413 | 0.421 | — |
| CunSeg native (`cun-seg.bin`) | 0.8422 | 0.429 | 0.054 | 0.02 s |
| CunSeg balanced INT8 (`cun-seg.onnx`) | 0.8457 | 0.444 | 0.198 | 0.01 s |

Hai dòng Java đo một lần cho v1.0.0 bằng bộ chấm cũ, không đo lại ở bản này.

Tốc độ CPU 1 luồng:

| Profile | câu, thời gian giữa | văn bản dài |
|---|---:|---:|
| balanced | 0.20 ms | 168,239 âm tiết/s |
| max | 0.34 ms | 90,179 âm tiết/s |
| lite | 0.15 ms | 239,435 âm tiết/s |
| nano | 0.10 ms | 416,101 âm tiết/s |

Văn bản lạ và văn bản ngoài miền (nhãn người gán, giữ nguyên khi câu bị làm hỏng; teencode: nhãn của câu sạch), word-F1:

| Nhóm | balanced | max | lite | nano |
|---|---:|---:|---:|---:|
| nguyên bản | 0.9831 | 0.9836 | 0.9826 | 0.9815 |
| gõ không dấu | 0.9761 | 0.9781 | 0.9715 | 0.9700 |
| Viết Hoa Mọi Từ | 0.9793 | 0.9800 | 0.9789 | 0.9780 |
| dòng tiêu đề viết hoa | 0.9784 | 0.9792 | 0.9773 | 0.9764 |
| VIẾT HOA TOÀN BỘ | 0.9806 | 0.9813 | 0.9794 | 0.9789 |
| hoa thường lẫn lộn | 0.9799 | 0.9804 | 0.9790 | 0.9785 |
| thiếu dấu cách sau dấu câu | 0.9733 | 0.9738 | 0.9727 | 0.9744 |
| kéo dài chữ (`đẹppp`) | 0.9825 | 0.9832 | 0.9823 | 0.9809 |
| bị ngắt dòng | 0.9817 | 0.9819 | 0.9810 | 0.9799 |
| URL và email | 0.9852 | 0.9860 | 0.9847 | 0.9841 |
| số hiệu văn bản và mã | 0.9847 | 0.9846 | 0.9834 | 0.9835 |
| Markdown | 0.9874 | 0.9861 | 0.9870 | 0.9863 |
| chat, teencode | 0.9817 | 0.9838 | 0.9788 | 0.9752 |
| 9 miền khác, câu mà native và v1.1.0 giống nhau (đáp án do AI duyệt) | 0.9877 | 0.9877 | 0.9865 | 0.9877 |
| 9 miền khác, câu mà native và v1.1.0 khác nhau (đáp án do AI duyệt) | 0.9505 | 0.9518 | 0.9497 | 0.9439 |

Huấn luyện: distill từ bộ luật (RDRsegmenter) trên 10,7 triệu hàng (305 triệu âm tiết) từ Wikipedia tiếng Việt và văn bản web FineWeb-2, thêm 1.350 câu do người tách từ (phần train của UD Vietnamese-VTB). Thêm khoảng 52.000 hàng, trong đó các chuỗi có thể là một từ hoặc hai từ được gán nhãn theo ngữ cảnh; khoảng 1.300 câu trong số này do mô hình ngôn ngữ viết (Qwen3.5-9B, Apache-2.0). Biến thể bị làm hỏng mang nhãn của câu sạch. Hàng có tám âm tiết liền nhau trùng với bộ test đã bị loại. File INT8 lượng tử tĩnh (QDQ): chạy batch cho kết quả y hệt batch=1.
<!-- RESULTS:END -->

<!-- METRICS:START -->
| Artifact | Kích thước | Silver-test F1 | Hard-12 (lower) F1 | Long-join F1 | Variant F1 |
|---|---:|---:|---:|---:|---:|
| balanced (mặc định, nên dùng) | 2.35 MB | 0.9955 | 0.9934 | 0.9952 | 0.9966 |
| max (mạng lớn hơn, chất lượng cao nhất) | 4.08 MB | 0.9955 | 0.9926 | 0.9949 | 0.9969 |
| lite (nhẹ hơn) | 1.17 MB | 0.9952 | 0.9924 | 0.9942 | 0.9968 |
| nano (nhẹ nhất) | 0.69 MB | 0.9945 | 0.9897 | 0.9943 | 0.9953 |
<!-- METRICS:END -->

## Công cụ khác

<!-- MODELS:START -->
| Hệ thống | VTB Gold | TueCL Gold | UDD gold92 | UDD silver* |
|---|---:|---:|---:|---:|
| CunSeg max INT8 | 0.9836 | 0.9041 | 0.8536 | 0.9717 |
| CunSeg balanced INT8 (default) | 0.9830 | 0.9046 | 0.8562 | 0.9715 |
| CunSeg lite INT8 | 0.9827 | 0.9054 | 0.8429 | 0.9710 |
| CunSeg native (`cun-seg.bin`) | 0.9822 | 0.9023 | 0.8575 | 0.9715 |
| CunSeg nano INT8 | 0.9815 | 0.9049 | 0.8503 | 0.9720 |
| PyVi | 0.9743 | 0.9093 | 0.8094 | 0.9476 |
| Dictionary max-match | 0.9611 | 0.9119 | 0.8076 | 0.9434 |
| Underthesea | 0.9553 | 0.8994 | 0.7647 | 1.0000 |
| Stanza (tokenize) | 0.8830 | 0.8444 | 0.6918 | 0.8376 |
| Whitespace | 0.7525 | 0.6612 | 0.5874 | 0.5575 |

\* Nhãn silver UDD-1 do pipeline Underthesea sinh: 1.0 là khớp tham chiếu, không phải độ chính xác.
<!-- MODELS:END -->

## Mọi bộ test đóng băng

<!-- COMPARE:START -->
Chi tiết từng bộ (word-F1 / exact). gold63 = 63 câu gán nhãn tay, không dùng để train;
native = engine luật đi kèm (nó tạo nhãn silver, nên bằng 1.0).

| Suite | n | balanced | max | lite | nano | native |
|---|---:|---|---|---|---|---|
| silver_test | 9568 | 0.9955 / 0.950 | 0.9955 / 0.951 | 0.9952 / 0.947 | 0.9945 / 0.940 | 1.0000 / 1.000 |
| silver_dev | 9703 | 0.9951 / 0.947 | 0.9953 / 0.949 | 0.9949 / 0.944 | 0.9944 / 0.940 | 1.0000 / 1.000 |
| gold63 | 63 | 0.8457 / 0.444 | 0.8387 / 0.429 | 0.8409 / 0.429 | 0.8409 / 0.429 | 0.8422 / 0.429 |
| variant | 757 | 0.9966 / 0.956 | 0.9969 / 0.960 | 0.9968 / 0.959 | 0.9953 / 0.939 | 1.0000 / 1.000 |
| punct_digit | 2833 | 0.9970 / 0.962 | 0.9972 / 0.964 | 0.9968 / 0.959 | 0.9958 / 0.947 | 1.0000 / 1.000 |
| long_join | 300 | 0.9952 / 0.740 | 0.9949 / 0.743 | 0.9942 / 0.707 | 0.9943 / 0.703 | 1.0000 / 1.000 |
| lower_silver | 3000 | 0.9950 / 0.945 | 0.9949 / 0.943 | 0.9947 / 0.941 | 0.9940 / 0.935 | 1.0000 / 1.000 |
| upper_silver | 1000 | 0.9901 / 0.895 | 0.9902 / 0.898 | 0.9901 / 0.897 | 0.9899 / 0.894 | 1.0000 / 1.000 |
| wiki_test | 3013 | 0.9933 / 0.923 | 0.9935 / 0.926 | 0.9926 / 0.913 | 0.9914 / 0.900 | 1.0000 / 1.000 |
| wiki_lower | 3013 | 0.9520 / 0.624 | 0.9494 / 0.604 | 0.9521 / 0.619 | 0.9496 / 0.603 | 1.0000 / 1.000 |
| web_test | 3000 | 0.9944 / 0.933 | 0.9949 / 0.939 | 0.9940 / 0.927 | 0.9933 / 0.918 | 1.0000 / 1.000 |
| web_lower | 3000 | 0.9812 / 0.800 | 0.9806 / 0.795 | 0.9813 / 0.799 | 0.9792 / 0.785 | 1.0000 / 1.000 |
| hard12_orig | 202 | 0.9992 / 0.990 | 0.9987 / 0.980 | 0.9979 / 0.965 | 0.9976 / 0.960 | 1.0000 / 1.000 |
| hard12_lower | 202 | 0.9934 / 0.916 | 0.9926 / 0.901 | 0.9924 / 0.901 | 0.9897 / 0.881 | 1.0000 / 1.000 |
| oov | — | 0.9934 / 0.920 | 0.9952 / 0.938 | 0.9944 / 0.934 | 0.9939 / 0.930 | — |
<!-- COMPARE:END -->

silver_test: 9.568 câu held-out với nhãn của RDRsegmenter. hard12: 12 bài văn, đáp án là bộ luật chạy trên chính văn bản đó.
long_join: câu held-out nối thành đoạn 100 đến 140 âm tiết. variant: biến thể chính tả (hoá/hóa, khoẻ/khỏe, kĩ/kỹ). gold63: 63 câu gán
nhãn tay. Mọi số ở dạng JSON: `metrics.json` trên Hugging Face.

## Thư mục

```
models/     model, từ vựng, manifest.json
rust/       thư viện, chương trình, header C; rust/core chạy mạng nơ-ron
src/        gói Python, một lớp mỏng trên rust/
examples/   Python, web và Node.js, C#, Java
docs/       tích hợp, hợp đồng ONNX, benchmark, so sánh, model card
tests/      văn bản kèm kết quả đúng, test của gói Python
```

## Hạn chế đã biết

- Cùng một chuỗi chữ có thể tách hai cách tuỳ nghĩa (`bàn là`: đồ ủi, hoặc "cái bàn là"). Phần lớn lỗi còn lại nằm ở đây, ở từ hiếm và tên người.
- Văn bản không dấu vốn nhập nhằng nên kết quả thấp hơn văn bản có dấu.
- Quy ước tách từ theo VnCoreNLP / VLSP. Không sửa chính tả.
- Input dài hơn 512 âm tiết được cắt ở cuối câu.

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
  title        = {CunSeg: Vietnamese word segmentation with small neural models},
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
