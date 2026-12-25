# CunSeg v1.2.1

CunSeg v1.2.1 dùng cùng model và code với v1.2.0; chỉ có tài liệu, `metrics.json` và số phiên bản thay đổi. So với v1.1.0, cả hai cải thiện văn bản gõ không dấu, tiêu đề và VIẾT HOA, thiếu dấu cách sau dấu câu, chat và văn bản ngoài miền của dữ liệu train. Tác giả: Nguyễn Trung Nhẫn ([nhannt201](https://github.com/nhannt201)), Cún Research.

## Thay đổi

- **Các cải tiến dưới đây nằm ở model neural: dùng `Segmenter(mode="neural")` hoặc file ONNX.** `Segmenter()` vẫn chạy engine native, cho cùng kết quả như v1.1.0.
- Model mới cho balanced, lite, nano và max. Tên file và cách ghép vocab giữ như v1.1.0, nhưng chỉ dùng model này với code v1.2.0 hoặc bản port theo contract v1.2.0.
- Văn bản không dấu, chat (teencode), tiêu đề, hoa thường lẫn lộn và từ gõ sai nay là dữ liệu train mang nhãn của câu sạch. Ở v1.1.0, các hàng này mang kết quả của engine luật trên văn bản đã hỏng, vốn hay sai.
- Dấu câu dính giữa hai âm tiết được tách dù thiếu dấu cách (`đẹp.Mai`, `và/hoặc`). URL, email, @handle, tên file, chữ viết tắt (`TP.HCM`) và số hiệu văn bản (`15/2020/NĐ-CP`) giữ nguyên khối.
- Câu Viết Hoa Mọi Từ, VIẾT HOA TOÀN BỘ và hoa thường lẫn lộn được đưa vào model ở dạng chữ thường. Output vẫn giữ mặt chữ gốc và vị trí ký tự.
- Ký tự ẩn (zero-width) không còn làm vỡ từ, và chữ bị kéo dài (`đẹpppp`) được đọc như từ gốc.
- Model ghép `người ta`, `vì sao`, `ra sao` và `cô ta` như người gán nhãn. Engine native vẫn giữ kết quả của RDRsegmenter ở các từ này.
- Ví dụ cho Node, Java, C# và Rust nay có đủ phần xử lý văn bản, và đều đã được so với Python trên hơn 30.000 văn bản.
- **Giấy phép thay đổi** từ Apache-2.0 sang Apache-2.0 with Attribution Condition: được dùng thương mại, dùng công khai thì phải khai báo tên, tác giả và link. Bản v1.1.0 trở về trước vẫn theo Apache-2.0 gốc.

## v1.1.0 và v1.2.1

| Word F1 | balanced v1.1.0 | balanced v1.2.1 | lite v1.1.0 | lite v1.2.1 | nano v1.1.0 | nano v1.2.1 |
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
| Câu, thời gian giữa (ms) | 0.45 | 0.43 | 0.35 | 0.34 | 0.32 | 0.31 |
| Văn bản dài (âm tiết/giây) | 81,124 | 82,862 | 106,787 | 110,503 | 120,550 | 126,311 |

Hai cột v1.1.0 và v1.2.1 được đo trên cùng một máy, cùng văn bản, cùng bộ chấm và cùng nhãn tham chiếu. Mỗi phiên bản chạy bằng model và code của chính nó. Số nào kém đi vẫn ghi nguyên như đo được.

- Thêm bộ đo có đáp án đúng cho văn bản bị biến dạng: `vtb/...` (câu do người tách từ, biến đổi theo 17 cách), `synth/...` và `ood/...` (văn bản ngoài miền của dữ liệu train). Cả hai phiên bản được đo bằng cùng một bộ chấm.
- Ở các bộ `extreme/...`, `lower_silver`, `upper_silver`, `wiki_lower` và `web_lower`, tham chiếu là đầu ra của engine native trên chính văn bản đã biến đổi, vốn sai với văn bản không dấu hoặc viết hoa. Bản này tách như trên văn bản sạch nên điểm ở các bộ này thấp hơn. Hãy so hai phiên bản trên `vtb/...` và `synth/...`.
- `silver_test` giảm từ 0,9997 xuống 0,9959. Tham chiếu là RDRsegmenter, engine này tách rời `người ta`, `vì sao`, `ra sao` và `cô ta`. Nếu ghép bốn cặp này trong tham chiếu, bản balanced đạt 0,9991.

407 số kém đi so với v1.1.0. Các số đầu tiên:

- silver_test, balanced, word F1: 0.9997 → 0.9959
- silver_test, balanced, câu đúng hoàn toàn: 0.9960 → 0.9546
- silver_test, max, word F1: 0.9997 → 0.9959
- silver_test, max, câu đúng hoàn toàn: 0.9963 → 0.9550
- silver_test, lite, word F1: 0.9989 → 0.9955
- silver_test, lite, câu đúng hoàn toàn: 0.9877 → 0.9511
- silver_test, nano, word F1: 0.9987 → 0.9949
- silver_test, nano, câu đúng hoàn toàn: 0.9851 → 0.9442
- silver_dev, balanced, word F1: 0.9996 → 0.9955
- silver_dev, balanced, câu đúng hoàn toàn: 0.9958 → 0.9518

Bảng đầy đủ: `docs/COMPARISON.vi.md` và `docs/BENCHMARKS.md`.

## File

| File | Profile | Dung lượng | SHA-256 |
|---|---|---:|---|
| `cun-seg.onnx` | balanced | 2.35 MB | `e42cb91d06d8d1e3…` |
| `cun-seg-max.onnx` | max | 9.03 MB | `99d76a37957f33f7…` |
| `cun-seg-lite.onnx` | lite | 1.17 MB | `a8db6eed0bd0ef97…` |
| `cun-seg-nano.onnx` | nano | 0.69 MB | `4886530ebb9565df…` |
| `cun-seg.bin` | native | 0.17 MB | `17c4a8d814536990…` |

## Công cụ khác (v1.2.1, word F1)

| Hệ thống | UD-VTB gold | UD-TueCL gold | UDD gold92 |
|---|---:|---:|---:|
| CunSeg balanced INT8 (default) | 0.9830 | 0.9046 | 0.8523 |
| CunSeg native (`cun-seg.bin`) | 0.9822 | 0.9023 | 0.8575 |
| PyVi | 0.9743 | 0.9093 | 0.8094 |
| Underthesea | 0.9553 | 0.8994 | 0.7647 |
| Stanza (tokenize) | 0.8830 | 0.8444 | 0.6918 |

Mọi bộ test đều không có trong dữ liệu train. Giấy phép: Apache-2.0 with Attribution Condition (code và trọng số): được dùng thương mại, dùng công khai phải ghi tên CunSeg, tác giả Nguyễn Trung Nhẫn (Cún Research) và link. Xem LICENSE, MODEL_LICENSE.md và NOTICE.md.
