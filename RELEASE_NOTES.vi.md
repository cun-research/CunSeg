# CunSeg v1.1.0

CunSeg v1.1.0 có model mới và sửa lỗi trong code chạy. Bản v1.0.0 vẫn còn nguyên ở tag của nó.

## Thay đổi

- Model mới cho balanced, lite, nano và max, train trên dữ liệu nhiều hơn khoảng tám lần và có thêm câu cho các từ ghép hiếm. Lite và nano giờ dùng loại block nhanh như balanced. Tên file và cách ghép vocab giữ như v1.0.0.
- Dấu xuống dòng giờ là ranh giới từ, trừ khi dòng sau bắt đầu bằng chữ thường (câu bị ngắt dòng giữa chừng).
- Chế độ neural giờ ghi từng dấu câu riêng ra, giống engine native.
- Engine native coi mọi loại khoảng trắng Unicode (ví dụ khoảng trắng không ngắt từ trang web và Word) là khoảng trắng thường.
- Vị trí ký tự của engine native đã đúng với các từ được chuẩn hoá chính tả (hoá/hóa).
- Văn bản dài và `segment_batch` chạy theo lô. Mặc định giờ là 1 luồng CPU; truyền `threads=0` để dùng mọi nhân.
- Khi truyền cả `model_path` và `model_dir`, `model_path` quyết định file model (trước đây bị bỏ qua).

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

67 số kém đi so với v1.0.0. Các số đầu tiên:

- silver_test, lite, word F1: 0.9991 → 0.9989
- silver_test, lite, câu đúng hoàn toàn: 0.9898 → 0.9877
- punct_digit, lite, word F1: 0.9992 → 0.9988
- punct_digit, lite, câu đúng hoàn toàn: 0.9898 → 0.9845
- long_join, lite, word F1: 0.9989 → 0.9986
- long_join, lite, câu đúng hoàn toàn: 0.9267 → 0.9167
- lower_silver, lite, word F1: 0.9992 → 0.9990
- lower_silver, lite, câu đúng hoàn toàn: 0.9907 → 0.9883
- ud_tuecl_test, balanced, word F1: 0.9029 → 0.9023
- ud_tuecl_test, max, word F1: 0.9037 → 0.9023

Bảng đầy đủ: `docs/COMPARISON.vi.md` và `docs/BENCHMARKS.md`.

## File

| File | Profile | Dung lượng | SHA-256 |
|---|---|---:|---|
| `cun-seg.onnx` | balanced | 2.35 MB | `35a43e8803723d27…` |
| `cun-seg-max.onnx` | max | 9.03 MB | `dd55a4adf78991a8…` |
| `cun-seg-lite.onnx` | lite | 1.17 MB | `68c4f62bb624f235…` |
| `cun-seg-nano.onnx` | nano | 0.69 MB | `b33bf22556a25360…` |
| `cun-seg.bin` | native | 0.17 MB | `17c4a8d814536990…` |

## Công cụ khác (v1.1.0, word F1)

| Hệ thống | UD-VTB gold | UD-TueCL gold | UDD gold92 |
|---|---:|---:|---:|
| CunSeg balanced INT8 (default) | 0.9810 | 0.9023 | 0.8544 |
| CunSeg native (`cun-seg.bin`) | 0.9822 | 0.9023 | 0.8575 |
| PyVi | 0.9743 | 0.9093 | 0.8094 |
| Underthesea | 0.9553 | 0.8994 | 0.7647 |
| Stanza (tokenize) | 0.8830 | 0.8444 | 0.6918 |

Mọi bộ test đều không có trong dữ liệu train. Giấy phép: Apache-2.0 (code và trọng số), xem LICENSE, MODEL_LICENSE.md và NOTICE.md.
