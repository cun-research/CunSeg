# CunSeg v1.3.0

CunSeg v1.3.0 có model mới và một chương trình mới để chạy model. Model tốt hơn trên văn bản gõ không dấu, tiêu đề và chữ hoa không dấu, teencode, và văn bản thiếu dấu cách. Chương trình viết bằng Rust, không cần thư viện nào khác, chạy trên Windows, Android, trong trình duyệt và trong Python. Tác giả: Nguyễn Trung Nhẫn ([nhannt201](https://github.com/nhannt201)), Cún Research.

## Thay đổi

- **`Segmenter()` nay chạy model neural balanced.** Đến v1.2.1 lệnh này chạy bộ luật của RDRsegmenter. Nếu cần đúng các từ của RDRsegmenter hoặc VnCoreNLP, ví dụ để khớp token ID của một mô hình ngôn ngữ, hãy dùng `Segmenter(mode="native")`, hoặc `--mode native` ở dòng lệnh.
- **Toàn bộ phần chạy model nay là một thư viện Rust.** File tải mới: `cunseg-1.3.0-windows-x64.zip` (`cunseg.exe`, `cunseg.dll`), `cunseg-1.3.0-android-arm64.zip` (`libcunseg.so` và chương trình cho Termux hoặc adb), `cunseg.wasm` cho trình duyệt và Node.js, wheel Python cho Linux x86-64 và Windows x64. Không còn cần ONNX Runtime, NumPy hay Java. Cách dùng từng loại: `docs/INTEGRATION.md`.
- Model mới cho mọi profile. `max` trước đây là bản FP32 của balanced, nay là một mạng lớn hơn với trọng số INT8.
- Khi train, mạng thấy văn bản bị làm hỏng ở mọi lượt, mỗi lượt một kiểu khác: không dấu (cả trong tiêu đề và chữ hoa), teencode, đổi chữ hoa. Dữ liệu mới có các từ tách được hai cách và câu do người gán nhãn.
- Chữ viết tắt tên giữ dấu chấm khi phía sau còn tên: `H. Nam` cho `H.` `Nam`.
- Các bản viết tay cho Node.js, C#, Java và Rust đã bỏ. Ví dụ cho các ngôn ngữ này nay gọi thư viện, nên luôn cho cùng kết quả.
- **Đã bỏ khỏi gói Python:** tuỳ chọn `providers` và `decode_words`, các module `cunseg.infer`, `cunseg.features` và `cunseg.native`. `Segmenter`, `segment`, `segment_words`, `segment_offsets`, `segment_batch`, `split_syllables` và lệnh `cunseg` vẫn còn. Chuỗi Python có nửa cặp surrogate giờ gây lỗi `UnicodeEncodeError`; các bản trước vẫn nhận.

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

379 số kém đi so với v1.2.1. Các số đầu tiên:

- silver_test, balanced, word F1: 0.9959 → 0.9955
- silver_test, balanced, câu đúng hoàn toàn: 0.9546 → 0.9499
- silver_test, max, word F1: 0.9959 → 0.9955
- silver_test, max, câu đúng hoàn toàn: 0.9550 → 0.9509
- silver_test, lite, word F1: 0.9955 → 0.9952
- silver_test, lite, câu đúng hoàn toàn: 0.9511 → 0.9467
- silver_test, nano, word F1: 0.9949 → 0.9945
- silver_test, nano, câu đúng hoàn toàn: 0.9442 → 0.9402
- silver_dev, balanced, word F1: 0.9955 → 0.9951
- silver_dev, balanced, câu đúng hoàn toàn: 0.9518 → 0.9474

Bảng đầy đủ: `docs/COMPARISON.vi.md` và `docs/BENCHMARKS.md`.

## File

| File | Profile | Dung lượng | SHA-256 |
|---|---|---:|---|
| `cun-seg.onnx` | balanced | 2.35 MB | `581472abd9299859…` |
| `cun-seg-max.onnx` | max | 4.08 MB | `52420d2b03878958…` |
| `cun-seg-lite.onnx` | lite | 1.17 MB | `095e9ffb0f187628…` |
| `cun-seg-nano.onnx` | nano | 0.69 MB | `b07a8533fed1a972…` |
| `cun-seg.bin` | native | 0.17 MB | `17c4a8d814536990…` |

## Công cụ khác (v1.3.0, word F1)

| Hệ thống | UD-VTB gold | UD-TueCL gold | UDD gold92 |
|---|---:|---:|---:|
| CunSeg balanced INT8 (default) | 0.9830 | 0.9046 | 0.8562 |
| CunSeg max INT8 | 0.9836 | 0.9041 | 0.8536 |
| CunSeg native (`cun-seg.bin`) | 0.9822 | 0.9023 | 0.8575 |
| PyVi | 0.9743 | 0.9093 | 0.8094 |
| Underthesea | 0.9553 | 0.8994 | 0.7647 |
| Stanza (tokenize) | 0.8830 | 0.8444 | 0.6918 |

Mọi bộ test đều không có trong dữ liệu train. Giấy phép: Apache-2.0 with Attribution Condition (code và trọng số): được dùng thương mại, dùng công khai phải ghi tên CunSeg, tác giả Nguyễn Trung Nhẫn (Cún Research) và link. Xem LICENSE, MODEL_LICENSE.md và NOTICE.md.
