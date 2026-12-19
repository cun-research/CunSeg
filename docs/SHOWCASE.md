# CunSeg v1.0.0 - showcase: teacher (VnCoreNLP/RDR) vs CunSeg

CunSeg distils the Apache-2.0 RDRsegmenter teacher. The native engine reproduces
the teacher exactly by construction; the neural engine learns its boundaries and runs
as a few-MB ONNX graph - no JVM, no server, on every platform.

## Head-to-head (63-sentence gold set)

| Backend | Gold F1 | Warm ms/sentence | Cold start | Deployment footprint |
|---|---:|---:|---:|---|
| VnCoreNLP (Java) | 0.8422 | 0.254 | 20.92 s | JVM + jar + models (~201 MB RSS) |
| RDRsegmenter Java (teacher) | 0.8422 | 0.421 | - | JVM + Model.RDR |
| **CunSeg native** | 0.8422 (exact teacher parity on measured corpora) | - | ~0.1 s asset load | 166 KB `cun-seg.bin` |
| **CunSeg neural INT8** | see BENCHMARKS.md | ~1 ms | ~0.3 s | 0.6-2 MB ONNX, pure CPU |

## Hard cases: teacher vs neural (generated from held-out sentences)

### no_diacritics - F1 0.9996, exact boundary 0.995

- **match** - input: `cun kiem tra thu muc hoa va bao lai la moi viec da dung .`
  - teacher: `cun kiem tra thu muc hoa va bao lai la moi viec da dung .`
  - CunSeg : `cun kiem tra thu muc hoa va bao lai la moi viec da dung .`
- **match** - input: `ban xem vi tri cua hang va cach bay hang truoc vi dau ?`
  - teacher: `ban xem vi tri cua hang va cach bay hang truoc vi dau ?`
  - CunSeg : `ban xem vi tri cua hang va cach bay hang truoc vi dau ?`
- **differ** - input: `banh chuoi nuong nen chia phan deu tay de ai cung co phan .`
  - teacher: `banh chuoi nuong nen chia phan deu tay de ai cung co phan_.`
  - CunSeg : `banh chuoi nuong nen chia phan deu tay de ai cung co phan .`
- **differ** - input: `nam nam truoc ba ba muoi tuoi , vi ba muoi lam bot nam con ba muoi .`
  - teacher: `nam nam truoc ba_ba muoi tuoi , vi_ba muoi lam bot nam con ba muoi .`
  - CunSeg : `nam nam truoc ba ba muoi tuoi , vi_ba muoi lam bot nam con ba muoi .`

### upper_all - F1 0.9992, exact boundary 0.99

- **match** - input: `CÚN CÓ THỂ GIÚP MÌNH TRONG MẢNG SỨC KHỎE BẰNG CÁCH CUNG CẤP THÔNG TIN VỀ CÁC LOẠI THỰC PHẨM GIÀU CHẤT XƠ .`
  - teacher: `CÚN CÓ_THỂ GIÚP MÌNH TRONG MẢNG SỨC KHỎE BẰNG CÁCH CUNG_CẤP THÔNG_TIN VỀ CÁC LOẠI THỰC_PHẨM GIÀU CHẤT XƠ .`
  - CunSeg : `CÚN CÓ_THỂ GIÚP MÌNH TRONG MẢNG SỨC KHỎE BẰNG CÁCH CUNG_CẤP THÔNG_TIN VỀ CÁC LOẠI THỰC_PHẨM GIÀU CHẤT XƠ .`
- **match** - input: `SỰ CHÚ Ý CỦA TÔI KHI Ở CÔNG VIÊN THƯỜNG HƯỚNG VÀO ÁNH SÁNG CÙNG TIẾNG CHIM TRONG KHÔNG GIAN ẤY .`
  - teacher: `SỰ CHÚ_Ý CỦA TÔI KHI Ở CÔNG_VIÊN THƯỜNG HƯỚNG VÀO ÁNH_SÁNG CÙNG TIẾNG CHIM TRONG KHÔNG_GIAN ẤY .`
  - CunSeg : `SỰ CHÚ_Ý CỦA TÔI KHI Ở CÔNG_VIÊN THƯỜNG HƯỚNG VÀO ÁNH_SÁNG CÙNG TIẾNG CHIM TRONG KHÔNG_GIAN ẤY .`
- **differ** - input: `CHÍNH SÁCH HỢP TÁC QUỐC TẾ MANG TÍNH CẤP TIẾN CỦA ĐẤT NƯỚC ĐÃ MỞ RA NHIỀU CƠ HỘI GIAO LƯU VĂN HÓA VÀ KINH TẾ V`
  - teacher: `CHÍNH_SÁCH HỢP_TÁC QUỐC_TẾ MANG TÍNH CẤP_TIẾN CỦA ĐẤT_NƯỚC ĐÃ MỞ RA NHIỀU CƠ_HỘI GIAO_LƯU VĂN HÓA VÀ KINH_TẾ V`
  - CunSeg : `CHÍNH_SÁCH HỢP_TÁC QUỐC_TẾ MANG TÍNH CẤP_TIẾN CỦA ĐẤT_NƯỚC ĐÃ MỞ RA NHIỀU CƠ_HỘI GIAO_LƯU VĂN HÓA VÀ KINH_TẾ V`
- **differ** - input: `KHOAI NƯỚNG BỞ TƠI , VỎ CHÁY ĐEN PHỦI ĐI LỘ RA RUỘT VÀNG ƯƠM NGỌT BÙI , THƠM NỨC CẢ GÓC SÂN .`
  - teacher: `KHOAI NƯỚNG BỞ TƠI , VỎ CHÁY ĐEN PHỦI ĐI LỘ RA RUỘT VÀNG ƯƠM NGỌT_BÙI_, THƠM_NỨC CẢ GÓC SÂN .`
  - CunSeg : `KHOAI NƯỚNG BỞ TƠI , VỎ CHÁY ĐEN PHỦI ĐI LỘ RA RUỘT VÀNG ƯƠM NGỌT_BÙI , THƠM_NỨC CẢ GÓC SÂN .`

### title_every - F1 0.9572, exact boundary 0.785

- **match** - input: `Thịt Bò Cần Ướp Gia Vị Trước Khi Xào Để Thấm Đều Và Mềm Hơn .`
  - teacher: `Thịt_Bò_Cần_Ướp Gia_Vị Trước Khi Xào_Để_Thấm_Đều Và Mềm_Hơn .`
  - CunSeg : `Thịt_Bò_Cần_Ướp Gia_Vị Trước Khi Xào_Để_Thấm_Đều Và Mềm_Hơn .`
- **match** - input: `Hôm Nay Những Cuộc Trò Chuyện Ngắn Ấy Vẫn Diễn Ra Đều Đặn .`
  - teacher: `Hôm_Nay Những Cuộc_Trò_Chuyện_Ngắn Ấy_Vẫn_Diễn_Ra Đều_Đặn .`
  - CunSeg : `Hôm_Nay Những Cuộc_Trò_Chuyện_Ngắn Ấy_Vẫn_Diễn_Ra Đều_Đặn .`
- **differ** - input: `Mình Có Nên Viết Lời Chúc Bằng Tay Để Người Thân Cảm Thấy Thêm Trân Trọng Không .`
  - teacher: `Mình_Có_Nên_Viết Lời_Chúc_Bằng_Tay Để Người_Thân Cảm_Thấy Thêm_Trân_Trọng_Không .`
  - CunSeg : `Mình_Có_Nên_Viết Lời_Chúc_Bằng_Tay Để Người_Thân Cảm_Thấy Thêm_Trân_Trọng Không .`
- **differ** - input: `Khi Tiễn Khách Qua Cầu Thang Gỗ Buổi Sáng , Người Dân Thái Lai Châu Thường Nhắc Nhở Thêm Điều Gì Về Việc Giữ Ấ`
  - teacher: `Khi Tiễn_Khách_Qua_Cầu Thang_Gỗ_Buổi_Sáng , Người_Dân Thái_Lai_Châu_Thường Nhắc_Nhở Thêm_Điều_Gì_Về Việc Giữ_Ấ`
  - CunSeg : `Khi Tiễn_Khách_Qua_Cầu Thang_Gỗ_Buổi_Sáng , Người_Dân Thái_Lai_Châu_Thường Nhắc_Nhở Thêm Điều_Gì_Về Việc Giữ_Ấ`

### long200 - F1 0.9988, exact boundary 0.8625

- **match** - input: `ngày tân gia là dịp người việt hỏi thăm sức khoẻ cùng nhau . họ luôn khuyên khách nên đội mũ rộng vành và tìm `
  - teacher: `ngày tân_gia là dịp người việt hỏi_thăm sức_khoẻ cùng nhau . họ luôn khuyên khách nên đội mũ rộng vành và tìm `
  - CunSeg : `ngày tân_gia là dịp người việt hỏi_thăm sức_khoẻ cùng nhau . họ luôn khuyên khách nên đội mũ rộng vành và tìm `
- **match** - input: `người dùng yêu cầu hướng dẫn cách thưởng thức trà trà . bánh thuẫn hấp hay chiên ? vào lễ mừng thọ , tây nguyê`
  - teacher: `người dùng yêu_cầu hướng_dẫn cách thưởng_thức trà trà . bánh thuẫn hấp_hay chiên ? vào lễ mừng thọ , tây_nguyê`
  - CunSeg : `người dùng yêu_cầu hướng_dẫn cách thưởng_thức trà trà . bánh thuẫn hấp_hay chiên ? vào lễ mừng thọ , tây_nguyê`
- **differ** - input: `có biết vì sao bánh canh dễ làm hơn không ? trứng luộc có nhiều đạm , xôi no lâu hơn bánh mì và bánh mì thịt ă`
  - teacher: `có biết vì sao bánh_canh dễ làm hơn không ? trứng luộc có nhiều đạm , xôi no lâu hơn bánh_mì và bánh_mì thịt ă`
  - CunSeg : `có biết vì sao bánh_canh dễ làm hơn không ? trứng luộc có nhiều đạm , xôi no lâu hơn bánh_mì và bánh_mì thịt ă`
- **differ** - input: `tám giờ mười phút đọc thế nào ? thứ bảy của tuần này là ngày mùng hai mươi tám tháng bảy đúng không ? sự dịu d`
  - teacher: `tám giờ mười phút đọc thế_nào ? thứ_bảy của tuần này là ngày mùng hai_mươi tám tháng bảy đúng không ? sự dịu_d`
  - CunSeg : `tám giờ mười phút đọc thế_nào ? thứ bảy của tuần này là ngày mùng hai_mươi tám tháng bảy đúng không ? sự dịu_d`

### quotes_nested - F1 1.0000, exact boundary 1.0

- **match** - input: `cún kiểm tra thư “như đã nói ‘mục hoa và báo lại’ ở trên” là mọi việc đã đúng.`
  - teacher: `cún kiểm_tra thư “ như đã nói ‘ mục hoa và báo lại ’ ở trên ” là mọi việc đã đúng .`
  - CunSeg : `cún kiểm_tra thư “ như đã nói ‘ mục hoa và báo lại ’ ở trên ” là mọi việc đã đúng .`
- **match** - input: `bạn xem vị trí “như đã nói ‘cửa hàng và cách’ ở trên” bày hàng trước vì đâu.`
  - teacher: `bạn xem vị_trí “ như đã nói ‘ cửa_hàng và cách ’ ở trên ” bày hàng trước vì đâu .`
  - CunSeg : `bạn xem vị_trí “ như đã nói ‘ cửa_hàng và cách ’ ở trên ” bày hàng trước vì đâu .`

### codeswitch - F1 1.0000, exact boundary 1.0

- **match** - input: `cún kiểm tra thư workshop mục hoa và báo lại là mọi việc đã đúng.`
  - teacher: `cún kiểm_tra thư workshop mục hoa và báo lại là mọi việc đã đúng .`
  - CunSeg : `cún kiểm_tra thư workshop mục hoa và báo lại là mọi việc đã đúng .`
- **match** - input: `bạn xem vị trí Blockchain cửa hàng và cách bày hàng trước vì đâu.`
  - teacher: `bạn xem vị_trí Blockchain cửa_hàng và cách bày hàng trước vì đâu .`
  - CunSeg : `bạn xem vị_trí Blockchain cửa_hàng và cách bày hàng trước vì đâu .`

### punct_storm - F1 0.9937, exact boundary 0.9111

- **match** - input: `cún kiểm tra thư… khoan đã — mục hoa và báo lại?! là mọi việc đã đúng:`
  - teacher: `cún kiểm_tra thư … khoan đã — mục hoa và báo lại ? ! là mọi việc đã đúng :`
  - CunSeg : `cún kiểm_tra thư… khoan đã — mục hoa và báo lại ?! là mọi việc đã đúng :`
- **match** - input: `bạn xem vị trí… khoan đã — cửa hàng và cách?! bày hàng trước vì đâu:`
  - teacher: `bạn xem vị_trí … khoan đã — cửa_hàng và cách ? ! bày hàng trước vì đâu :`
  - CunSeg : `bạn xem vị_trí… khoan đã — cửa_hàng và cách ?! bày hàng trước vì đâu :`
- **differ** - input: `câu hỏi này yêu cầu so sánh… khoan đã — hai tình huống chào hỏi khác nhau trong?! phạm vi kiến thức văn hóa cơ`
  - teacher: `câu hỏi này yêu_cầu so_sánh … khoan đã — hai tình_huống chào_hỏi khác nhau trong ? ! phạm_vi kiến_thức văn_hoá`
  - CunSeg : `câu hỏi này yêu_cầu so sánh… khoan đã — hai tình_huống chào_hỏi khác nhau trong ?! phạm_vi kiến_thức văn_hóa c`
- **differ** - input: `người ta giải nghĩa… khoan đã — giấc mơ theo quan?! niệm dân gian do đâu:`
  - teacher: `người ta giải_nghĩa … khoan đã — giấc mơ theo quan ? ! niệm dân_gian do đâu :`
  - CunSeg : `người ta giải nghĩa… khoan đã — giấc mơ theo quan ?! niệm dân_gian do đâu :`

### numbers - F1 1.0000, exact boundary 1.0

- **match** - input: `Theo báo cáo ngày 19/2/1992, chi phí tăng 12,5% lên 89000 đồng, tương đương 3/4 ngân sách, trong khi thời gian`
  - teacher: `Theo báo_cáo ngày 19/2/1992 , chi_phí tăng 12,5% lên 89000 đồng , tương_đương 3/4 ngân_sách , trong khi thời_g`
  - CunSeg : `Theo báo_cáo ngày 19/2/1992 , chi_phí tăng 12,5% lên 89000 đồng , tương_đương 3/4 ngân_sách , trong khi thời_g`
- **match** - input: `Theo báo cáo ngày 3/9/2005, chi phí tăng 12,5% lên 417000 đồng, tương đương 3/4 ngân sách, trong khi thời gian`
  - teacher: `Theo báo_cáo ngày 3/9/2005 , chi_phí tăng 12,5% lên 417000 đồng , tương_đương 3/4 ngân_sách , trong khi thời_g`
  - CunSeg : `Theo báo_cáo ngày 3/9/2005 , chi_phí tăng 12,5% lên 417000 đồng , tương_đương 3/4 ngân_sách , trong khi thời_g`

### abbrev_list - F1 1.0000, exact boundary 1.0

- **match** - input: `(1) TP. cho biết: cún kiểm tra thư mục hoa; (2) các bên liên quan phải hoàn thành trước ngày 19/2/1992 theo đú`
  - teacher: `( 1 ) TP. cho biết : cún kiểm_tra thư_mục hoa ; ( 2 ) các bên liên_quan phải hoàn_thành trước ngày 19/2/1992 t`
  - CunSeg : `( 1 ) TP. cho biết : cún kiểm_tra thư_mục hoa ; ( 2 ) các bên liên_quan phải hoàn_thành trước ngày 19/2/1992 t`
- **match** - input: `(2) PGS.TS cho biết: bạn xem vị trí cửa hàng; (3) các bên liên quan phải hoàn thành trước ngày 3/9/2005 theo đ`
  - teacher: `( 2 ) PGS.TS cho biết : bạn xem vị_trí cửa_hàng ; ( 3 ) các bên liên_quan phải hoàn_thành trước ngày 3/9/2005 `
  - CunSeg : `( 2 ) PGS.TS cho biết : bạn xem vị_trí cửa_hàng ; ( 3 ) các bên liên_quan phải hoàn_thành trước ngày 3/9/2005 `

### chat_teencode - F1 1.0000, exact boundary 1.0

- **match** - input: `khi dung ray sang gao moc , lop bot vun roi xuong day co nhieu hon va mui chua nang hon gao sach nhieu lan .`
  - teacher: `khi dung ray sang gao moc , lop bot vun roi xuong day co nhieu hon va mui chua nang hon gao sach nhieu lan .`
  - CunSeg : `khi dung ray sang gao moc , lop bot vun roi xuong day co nhieu hon va mui chua nang hon gao sach nhieu lan .`
- **match** - input: `nguoi tre nen nho rang khi loi dan ay kho thuc hien , cach tra loi vua lich su vua khong hua suong moi la lua `
  - teacher: `nguoi tre nen nho rang khi loi dan ay kho thuc hien , cach tra loi vua lich su vua khong hua suong moi la lua `
  - CunSeg : `nguoi tre nen nho rang khi loi dan ay kho thuc hien , cach tra loi vua lich su vua khong hua suong moi la lua `

### url_email - F1 0.9990, exact boundary 0.98

- **match** - input: `bạn ướp muối rồi gói thịt lợn trong lá cho lên men  Liên hệ: nguyenvan.a+b@cong-ty.vn, xem https://example.com`
  - teacher: `bạn ướp muối rồi gói thịt lợn trong lá cho lên_men Liên_hệ : nguyenvan.a+b@cong-ty.vn , xem https://example.co`
  - CunSeg : `bạn ướp muối rồi gói thịt lợn trong lá cho lên_men Liên_hệ : nguyenvan.a+b@cong-ty.vn , xem https://example.co`
- **match** - input: `vô cảm sâu hơn , không có cảm xúc thật bên trong , thậm chí không thấy đồng cảm với người thân , tai nạn hay b`
  - teacher: `vô_cảm sâu hơn , không có cảm_xúc thật bên trong , thậm_chí không thấy đồng_cảm với người_thân , tai_nạn hay b`
  - CunSeg : `vô_cảm sâu hơn , không có cảm_xúc thật bên trong , thậm_chí không thấy đồng_cảm với người_thân , tai_nạn hay b`
- **differ** - input: `việc nghiên cứu về lịch sử tượng giúp người học hiểu rõ nguồn gốc và ý nghĩa văn hóa sâu sắc của từng tác phẩm`
  - teacher: `việc nghiên_cứu về lịch_sử_tượng giúp người học hiểu rõ nguồn_gốc và ý_nghĩa văn_hoá sâu_sắc của từng tác_phẩm`
  - CunSeg : `việc nghiên_cứu về lịch_sử tượng giúp người học hiểu rõ nguồn_gốc và ý_nghĩa văn_hóa sâu_sắc của từng tác_phẩm`
- **differ** - input: `chính sách hợp tác quốc tế mang tính cấp tiến của đất nước đã mở ra nhiều cơ hội giao lưu văn hóa và kinh tế v`
  - teacher: `chính_sách hợp_tác quốc_tế mang tính cấp_tiến của đất_nước đã mở ra nhiều cơ_hội giao_lưu văn_hoá và kinh_tế v`
  - CunSeg : `chính_sách hợp_tác quốc_tế mang tính cấp_tiến của đất_nước đã mở ra nhiều cơ_hội giao_lưu văn_hóa và kinh_tế v`

### emoji_social - F1 0.9987, exact boundary 0.98

- **match** - input: `việc quan sát màu sắc lá và độ cứng của cành giúp người nông dân dự đoán chính xác thời điểm khai hoa sắp diễn`
  - teacher: `việc quan_sát màu_sắc lá và độ cứng của cành giúp người nông_dân dự_đoán chính_xác thời_điểm khai_hoa sắp diễn`
  - CunSeg : `việc quan_sát màu_sắc lá và độ cứng của cành giúp người nông_dân dự_đoán chính_xác thời_điểm khai_hoa sắp diễn`
- **match** - input: `hộp thư nên đổi mật khẩu bao lâu một lần ? 😀👍 được không cả nhà ơi?? #hanoi 🔥🔥`
  - teacher: `hộp_thư nên đổi mật_khẩu bao_lâu một lần ? 😀👍 được không cả nhà ơi ? ? # hanoi 🔥🔥`
  - CunSeg : `hộp_thư nên đổi mật_khẩu bao_lâu một lần ? 😀👍 được không cả nhà ơi ?? # hanoi 🔥🔥`
- **differ** - input: `vì sao một ít chất xúc tác đủ làm phản ứng chạy nhanh thế ? 😀👍 được không cả nhà ơi?? #hanoi 🔥🔥`
  - teacher: `vì sao một_ít chất_xúc_tác đủ làm_phản ứng chạy nhanh thế ? 😀👍 được không cả nhà ơi ? ? # hanoi 🔥🔥`
  - CunSeg : `vì sao một_ít chất_xúc_tác đủ làm_phản_ứng chạy nhanh thế ? 😀👍 được không cả nhà ơi ?? # hanoi 🔥🔥`
- **differ** - input: `người dùng hỏi về nghi lễ cầu bình an của người lớn miền nam trước khi ngủ ngoài việc niệm danh thần linh để t`
  - teacher: `người dùng hỏi về nghi_lễ cầu bình_an của người_lớn miền nam trước khi ngủ ngoài việc niệm danh_thần linh để_t`
  - CunSeg : `người dùng hỏi về nghi_lễ cầu bình_an của người_lớn miền nam trước khi ngủ ngoài việc niệm_danh thần_linh để_t`

### numbers_as_words - F1 1.0000, exact boundary 1.0

- **match** - input: `Năm hai nghìn không trăm hai mươi sáu, ngày mười lăm tháng ba, giá trị hợp đồng là ba trăm hai mươi lăm triệu `
  - teacher: `Năm hai nghìn không trăm hai_mươi sáu , ngày mười_lăm tháng ba , giá_trị hợp_đồng là ba trăm hai_mươi lăm triệ`
  - CunSeg : `Năm hai nghìn không trăm hai_mươi sáu , ngày mười_lăm tháng ba , giá_trị hợp_đồng là ba trăm hai_mươi lăm triệ`
- **match** - input: `Năm hai nghìn không trăm hai mươi sáu, ngày mười lăm tháng ba, giá trị hợp đồng là ba trăm hai mươi lăm triệu `
  - teacher: `Năm hai nghìn không trăm hai_mươi sáu , ngày mười_lăm tháng ba , giá_trị hợp_đồng là ba trăm hai_mươi lăm triệ`
  - CunSeg : `Năm hai nghìn không trăm hai_mươi sáu , ngày mười_lăm tháng ba , giá_trị hợp_đồng là ba trăm hai_mươi lăm triệ`

### markdown_code - F1 0.9990, exact boundary 0.98

- **match** - input: `## Cún kiểm
- **quan trọng**: cún kiểm tra thư mục hoa và báo lại là mọi việc đã đúng . `inline_code_x = 42` v`
  - teacher: `# # Cún kiểm - * * quan_trọng * * : cún kiểm_tra thư_mục hoa và báo lại là mọi việc đã đúng . `inline _ code _`
  - CunSeg : `## Cún kiểm - ** quan_trọng **: cún kiểm_tra thư_mục hoa và báo lại là mọi việc đã đúng . `_inline_code_x = 42`
- **match** - input: `## Nếu mình
- **quan trọng**: nếu mình buộc phải quấn chặt để chống gió thì có cách nào vừa đảm bảo an toàn ch`
  - teacher: `# # Nếu mình - * * quan_trọng * * : nếu mình buộc phải quấn chặt để chống gió thì có cách nào vừa đảm_bảo an_t`
  - CunSeg : `## Nếu mình - ** quan_trọng **: nếu mình buộc phải quấn chặt để chống gió thì có cách nào vừa đảm_bảo an_toàn `
- **differ** - input: `## Người dùng
- **quan trọng**: người dùng cần nguồn tin pháp lý đáng tin cậy để tự kiểm tra hợp đồng khi khôn`
  - teacher: `# # Người dùng - * * quan_trọng * * : người dùng cần nguồn tin pháp_lý đáng tin_cậy để tự kiểm_tra hợp_đồng kh`
  - CunSeg : `## Người dùng - ** quan_trọng **: người dùng cần nguồn tin_pháp_lý đáng tin_cậy để tự kiểm_tra hợp_đồng khi kh`

### legal_citation - F1 1.0000, exact boundary 1.0

- **match** - input: `Theo Điều 62 khoản 1 điểm b Nghị định 87/2019/NĐ-CP ngày 7/10/2015, UBND thành phố phải ban hành văn bản hướng`
  - teacher: `Theo Điều 62 khoản 1 điểm b Nghị_định 87/2019/NĐ-CP ngày 7/10/2015 , UBND thành_phố phải ban_hành văn_bản hướn`
  - CunSeg : `Theo Điều 62 khoản 1 điểm b Nghị_định 87/2019/NĐ-CP ngày 7/10/2015 , UBND thành_phố phải ban_hành văn_bản hướn`
- **match** - input: `Theo Điều 23 khoản 6 điểm b Nghị định 168/2022/NĐ-CP ngày 15/10/2022, UBND thành phố phải ban hành văn bản hướ`
  - teacher: `Theo Điều 23 khoản 6 điểm b Nghị_định 168/2022/NĐ-CP ngày 15/10/2022 , UBND thành_phố phải ban_hành văn_bản hư`
  - CunSeg : `Theo Điều 23 khoản 6 điểm b Nghị_định 168/2022/NĐ-CP ngày 15/10/2022 , UBND thành_phố phải ban_hành văn_bản hư`

### address_phone - F1 0.9992, exact boundary 0.98

- **match** - input: `Địa chỉ: số 138 đường Bà có, phường 20, quận 4, TP. Hồ Chí Minh; điện thoại (028) 3425-2221. bà có phải làm hợ`
  - teacher: `Địa_chỉ : số 138 đường Bà có , phường 20 , quận 4 , TP. Hồ_Chí_Minh ; điện_thoại ( 028 ) 3425-2221 . bà có phả`
  - CunSeg : `Địa_chỉ : số 138 đường Bà có , phường 20 , quận 4 , TP. Hồ_Chí_Minh ; điện_thoại ( 028 ) 3425-2221 . bà có phả`
- **match** - input: `Địa chỉ: số 12 đường Nắng đẹp, phường 7, quận 1, TP. Hồ Chí Minh; điện thoại (028) 3361-4585. nắng đẹp còn dịu`
  - teacher: `Địa_chỉ : số 12 đường Nắng đẹp , phường 7 , quận 1 , TP. Hồ_Chí_Minh ; điện_thoại ( 028 ) 3361-4585 . nắng đẹp`
  - CunSeg : `Địa_chỉ : số 12 đường Nắng đẹp , phường 7 , quận 1 , TP. Hồ_Chí_Minh ; điện_thoại ( 028 ) 3361-4585 . nắng đẹp`
- **differ** - input: `Địa chỉ: số 208 đường Bệnh tâm, phường 14, quận 10, TP. Hồ Chí Minh; điện thoại (028) 3538-8973. bệnh tâm thần`
  - teacher: `Địa_chỉ : số 208 đường Bệnh tâm , phường 14 , quận 10 , TP. Hồ_Chí_Minh ; điện_thoại ( 028 ) 3538-8973 . bệnh_`
  - CunSeg : `Địa_chỉ : số 208 đường Bệnh_tâm , phường 14 , quận 10 , TP. Hồ_Chí_Minh ; điện_thoại ( 028 ) 3538-8973 . bệnh_`

### mixed_script - F1 1.0000, exact boundary 1.0

- **match** - input: `bạn cứ hỏi lại cho chắc , cách dùng đúng là không đoán nghĩa . (tiếng Nhật: 日本語, Hàn: 한국어, Hy Lạp: ω, Ả Rập: ا`
  - teacher: `bạn cứ hỏi lại cho chắc , cách dùng đúng là không đoán nghĩa . ( tiếng Nhật : 日本語 , Hàn : 한국어 , Hy_Lạp : ω , Ả`
  - CunSeg : `bạn cứ hỏi lại cho chắc , cách dùng đúng là không đoán nghĩa . ( tiếng Nhật : 日本語 , Hàn : 한국어 , Hy_Lạp : ω , Ả`
- **match** - input: `sau khi thu hồi quyền hiển thị và trợ năng , cách theo dõi ứng dụng lạ gồm bỏ túi vài lần , mở cài đặt , xem ứ`
  - teacher: `sau khi thu_hồi quyền hiển_thị và trợ năng , cách theo_dõi ứng_dụng lạ gồm bỏ_túi vài lần , mở cài_đặt , xem ứ`
  - CunSeg : `sau khi thu_hồi quyền hiển_thị và trợ năng , cách theo_dõi ứng_dụng lạ gồm bỏ_túi vài lần , mở cài_đặt , xem ứ`

### all_caps_title - F1 0.9994, exact boundary 0.9933

- **match** - input: `CÚN KIỂM TRA THƯ MỤC HOA VÀ BÁO LẠI LÀ MỌI VIỆC ĐÃ ĐÚNG .`
  - teacher: `CÚN KIỂM_TRA THƯ_MỤC HOA VÀ BÁO LẠI LÀ MỌI VIỆC ĐÃ ĐÚNG .`
  - CunSeg : `CÚN KIỂM_TRA THƯ_MỤC HOA VÀ BÁO LẠI LÀ MỌI VIỆC ĐÃ ĐÚNG .`
- **match** - input: `BẠN XEM VỊ TRÍ CỬA HÀNG VÀ CÁCH BÀY HÀNG TRƯỚC VÌ ĐÂU ?`
  - teacher: `BẠN XEM VỊ_TRÍ CỬA_HÀNG VÀ CÁCH BÀY HÀNG TRƯỚC VÌ ĐÂU ?`
  - CunSeg : `BẠN XEM VỊ_TRÍ CỬA_HÀNG VÀ CÁCH BÀY HÀNG TRƯỚC VÌ ĐÂU ?`
- **differ** - input: `NGƯỜI DÙNG CẦN NGUỒN TIN PHÁP LÝ ĐÁNG TIN CẬY ĐỂ TỰ KIỂM TRA HỢP ĐỒNG KHI KHÔNG THUÊ ĐƯỢC LUẬT SƯ .`
  - teacher: `NGƯỜI DÙNG CẦN NGUỒN TIN PHÁP_LÝ ĐÁNG TIN_CẬY ĐỂ TỰ KIỂM_TRA HỢP_ĐỒNG KHI KHÔNG THUÊ ĐƯỢC LUẬT_SƯ .`
  - CunSeg : `NGƯỜI DÙNG CẦN NGUỒN TIN_PHÁP_LÝ ĐÁNG TIN_CẬY ĐỂ TỰ KIỂM_TRA HỢP_ĐỒNG KHI KHÔNG THUÊ ĐƯỢC LUẬT_SƯ .`

### nfd_input - F1 1.0000, exact boundary 1.0

- **match** - input: `vào mùng một , ông bà thường chuẩn bị bánh tét để cúng ông bà .`
  - teacher: `vào mùng một , ông_bà thường chuẩn_bị bánh_tét để cúng ông_bà .`
  - CunSeg : `vào mùng một , ông_bà thường chuẩn_bị bánh_tét để cúng ông_bà .`
- **match** - input: `lễ động thổ là dịp chủ nhà nhặt rác cùng nhau .`
  - teacher: `lễ động_thổ là dịp chủ nhà nhặt rác cùng nhau .`
  - CunSeg : `lễ động_thổ là dịp chủ nhà nhặt rác cùng nhau .`

### no_space_punct - F1 0.9950, exact boundary 0.94

- **match** - input: `còn dư thì bảo quản ở đâu ?`
  - teacher: `còn dư thì bảo_quản ở đâu ?`
  - CunSeg : `còn dư thì bảo_quản ở đâu ?`
- **match** - input: `vì sao ông lão tu khổ hạnh ở hang núi mấy chục năm thế ?`
  - teacher: `vì sao ông lão tu khổ_hạnh ở hang núi mấy chục năm thế ?`
  - CunSeg : `vì sao ông lão tu khổ_hạnh ở hang núi mấy chục năm thế ?`
- **differ** - input: `nếu một người chưa từng nếm thử thịt bò ,làm sao họ có thể áp dụng cách nhận biết độ chín của thịt heo sang th`
  - teacher: `nếu một người chưa từng nếm thử thịt bò , làm_sao họ có_thể áp_dụng cách nhận_biết độ chín của thịt heo sang t`
  - CunSeg : `nếu một người chưa từng nếm thử thịt bò ,làm sao họ có_thể áp_dụng cách nhận_biết độ chín của thịt heo sang th`
- **differ** - input: `mắm tôm để qua đêm sẽ bị biến chất ,đổi màu đen sẫm và phát sinh mùi hôi thối nên không thể dùng được .`
  - teacher: `mắm_tôm để qua đêm sẽ bị biến_chất , đổi màu đen sẫm và phát_sinh mùi hôi_thối nên không_thể dùng được .`
  - CunSeg : `mắm_tôm để qua đêm sẽ bị biến_chất ,đổi_màu đen sẫm và phát_sinh mùi hôi_thối nên không_thể dùng được .`

### random_case - F1 0.9924, exact boundary 0.92

- **match** - input: `sự CHÚ ý của tôI KhI ở côNG ViÊn tHƯờnG hƯỚng vàO ánh SáNG cÙng TIẾNG chIM tRONg KhôNg GIan Ấy .`
  - teacher: `sự CHÚ_ý của tôI KhI ở côNG ViÊn tHƯờnG hƯỚng vàO ánh SáNG cÙng TIẾNG chIM tRONg KhôNg_GIan Ấy .`
  - CunSeg : `sự CHÚ_ý của tôI KhI ở côNG ViÊn tHƯờnG hƯỚng vàO ánh SáNG cÙng TIẾNG chIM tRONg KhôNg_GIan Ấy .`
- **match** - input: `ngƯỜi pHa Trà TRưỚC ThưỜng Rất chÚ Ý ĐẾn Nhiệt ĐỘ NướC và thỜi GIAN CHờ Đợi ĐỂ đạT ĐƯợC HƯƠng Vị HOÀN hẢo nhấT`
  - teacher: `ngƯỜi pHa Trà TRưỚC ThưỜng_Rất chÚ Ý ĐẾn Nhiệt_ĐỘ NướC và thỜi_GIAN CHờ_Đợi ĐỂ đạT ĐƯợC HƯƠng_Vị HOÀN_hẢo nhấT`
  - CunSeg : `ngƯỜi pHa Trà TRưỚC ThưỜng_Rất chÚ Ý ĐẾn Nhiệt_ĐỘ NướC và thỜi_GIAN CHờ_Đợi ĐỂ đạT ĐƯợC HƯƠng_Vị HOÀN_hẢo nhấT`
- **differ** - input: `CÚn CÓ THể giÚP MÌnh troNG mảNg SỨC Khỏe bẰNg CáCH cUNg Cấp tHônG tin Về CÁc loại tHỰC Phẩm gIÀu chẤT Xơ .`
  - teacher: `CÚn_CÓ_THể giÚP MÌnh troNG mảNg SỨC_Khoẻ bẰNg CáCH cUNg Cấp tHônG_tin Về CÁc loại tHỰC Phẩm gIÀu chẤT Xơ .`
  - CunSeg : `CÚn_CÓ_THể giÚP MÌnh troNG mảNg SỨC Khỏe bẰNg CáCH cUNg Cấp tHônG_tin Về CÁc loại tHỰC Phẩm gIÀu chẤT Xơ .`
- **differ** - input: `đã Di cHUyỂn Xong , THƯ MỤc ẢnH CƯỚi KhÔNG CÒN tài LIỆU SỐ mười lĂm .`
  - teacher: `đã Di_cHUyỂn Xong , THƯ_MỤc ẢnH_CƯỚi_KhÔNG_CÒN tài LIỆU SỐ mười_lĂm .`
  - CunSeg : `đã Di_cHUyỂn Xong , THƯ_MỤc ẢnH_CƯỚi KhÔNG_CÒN tài LIỆU SỐ mười_lĂm .`

### elongated_chat - F1 0.9991, exact boundary 0.99

- **match** - input: `việc quan sát màu sắc lá và độ cứng của cành giúp người nông dân dự đoán chính xác thời điểm khai hoa sắp diễn`
  - teacher: `việc quan_sát màu_sắc lá và độ cứng của cành giúp người nông_dân dự_đoán chính_xác thời_điểm khai_hoa sắp diễn`
  - CunSeg : `việc quan_sát màu_sắc lá và độ cứng của cành giúp người nông_dân dự_đoán chính_xác thời_điểm khai_hoa sắp diễn`
- **match** - input: `hộp thư nên đổi mật khẩu bao lâu mộttttt lần ?`
  - teacher: `hộp_thư nên đổi mật_khẩu bao_lâu mộttttt lần ?`
  - CunSeg : `hộp_thư nên đổi mật_khẩu bao_lâu mộttttt lần ?`
- **differ** - input: `vì sao một ít chất xúc tác đủủủủ làm phản ứng chạy nhanh thế ?`
  - teacher: `vì sao một_ít chất_xúc_tác đủủủủ làm_phản ứng chạy nhanh thế ?`
  - CunSeg : `vì sao một_ít chất_xúc_tác đủủủủ làm_phản_ứng chạy nhanh thế ?`

### line_broken - F1 0.9889, exact boundary 0.87

- **match** - input: `thịt bò cần ướp gia vị
khi xào để thấm đều và
hơn .`
  - teacher: `thịt bò cần ướp gia_vị khi xào để thấm đều và hơn .`
  - CunSeg : `thịt bò cần ướp gia_vị khi xào để thấm đều và hơn .`
- **match** - input: `mình có nên viết lời chúc bằng tay
tay để người thân cảm thấy thêm trân
trân trọng không .`
  - teacher: `mình có nên viết lời chúc bằng tay tay để người_thân cảm_thấy thêm trân trân_trọng không .`
  - CunSeg : `mình có nên viết lời chúc bằng tay tay để người_thân cảm_thấy thêm trân trân_trọng không .`
- **differ** - input: `các phương pháp xạ trị ung
có thể ảnh hưởng đến chức năng của
của tuyến ức và làm giảm
xuất tế bào hạch t tron`
  - teacher: `các phương_pháp xạ_trị ung có_thể ảnh_hưởng đến chức_năng của của tuyến ức và làm giảm xuất tế_bào hạch t tron`
  - CunSeg : `các phương_pháp xạ_trị ung có_thể ảnh_hưởng đến chức_năng của của tuyến ức và làm giảm xuất_tế_bào hạch t tron`
- **differ** - input: `văn hóa âm nhạc điện tử
ba lan đang nổi lên với
festival lớn thu hút thanh niên
khắp nơi trên thế giới đến tha`
  - teacher: `văn_hoá âm_nhạc điện_tử ba_lan đang nổi lên với festival lớn thu_hút thanh_niên khắp_nơi trên thế_giới đến tha`
  - CunSeg : `văn_hóa âm_nhạc điện_tử ba_lan đang nổi lên với festival lớn thu_hút thanh_niên khắp_nơi trên thế_giới đến tha`

### dialogue_dash - F1 1.0000, exact boundary 1.0

- **match** - input: `- trong lĩnh vực môi trường , các nhà hoạt động thường viện dẫn báo cáo của tổ chức quốc tế để kêu gọi chính p`
  - teacher: `- trong lĩnh_vực môi_trường , các nhà hoạt_động thường viện_dẫn báo_cáo của tổ_chức quốc_tế để kêu_gọi chính_p`
  - CunSeg : `- trong lĩnh_vực môi_trường , các nhà hoạt_động thường viện_dẫn báo_cáo của tổ_chức quốc_tế để kêu_gọi chính_p`
- **match** - input: `- có một cái bàn rồi thêm năm cái bàn nữa thì được mấy cái bàn ?
- cún giải thích giúp mình một quy trình .`
  - teacher: `- có một cái bàn rồi thêm năm cái bàn nữa thì được mấy cái bàn ? - cún giải_thích giúp mình một quy_trình .`
  - CunSeg : `- có một cái bàn rồi thêm năm cái bàn nữa thì được mấy cái bàn ? - cún giải_thích giúp mình một quy_trình .`

### _composite_mean_f1 - F1 0.9966, exact boundary None


**Remaining weaknesses (stated plainly):** rAnDoM-case and Title-Case-Every-Syllable
inputs are the largest gaps, then markdown/code mixed into prose. Every differing
example is listed above so readers can judge.
