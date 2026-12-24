# CunSeg v1.1.0 - showcase: teacher (VnCoreNLP/RDR) vs CunSeg

CunSeg distils the Apache-2.0 RDRsegmenter teacher. The native engine reproduces
the teacher exactly by construction; the neural engine learns its boundaries and runs
as a few-MB ONNX graph - no JVM, no server, on every platform.

## Head-to-head (63-sentence gold set)

| Backend | Gold F1 | Warm ms/sentence | Cold start | Deployment footprint |
|---|---:|---:|---:|---|
| VnCoreNLP (Java) | 0.8422 | 0.254 | 20.92 s | JVM + jar + models (~201 MB RSS) |
| RDRsegmenter Java (teacher) | 0.8422 | 0.421 | - | JVM + Model.RDR |
| **CunSeg native** | 0.8422 | 1.03 | 0.03 s | 166 KB `cun-seg.bin` |
| **CunSeg neural INT8 (balanced)** | 0.8422 | 0.44 | 0.17 s | 0.7-2.4 MB ONNX (nano to balanced), pure CPU |

The two Java rows were measured once for v1.0.0 with the earlier scorer. They were not measured again.

## Hard cases: teacher vs balanced model (generated from held-out sentences)

### no_diacritics - F1 0.9996, sentences with every word right 0.995

- **match** - input: `cun kiem tra thu muc hoa va bao lai la moi viec da dung .`
  - teacher: `cun kiem tra thu muc hoa va bao lai la moi viec da dung .`
  - CunSeg : `cun kiem tra thu muc hoa va bao lai la moi viec da dung .`
- **match** - input: `ban xem vi tri cua hang va cach bay hang truoc vi dau ?`
  - teacher: `ban xem vi tri cua hang va cach bay hang truoc vi dau ?`
  - CunSeg : `ban xem vi tri cua hang va cach bay hang truoc vi dau ?`
- **differ** - input: `ban da chua thu ap dung cach tro chuyen do voi gia dinh de xem phan ung cua ho ra sao trong thuc te .`
  - teacher: `ban da chua thu ap dung cach tro chuyen do voi gia dinh de xem phan ung cua ho ra sao trong thuc te .`
  - CunSeg : `ban da_chua thu ap dung cach tro chuyen do voi gia dinh de xem phan ung cua ho ra sao trong thuc te .`
- **differ** - input: `banh chuoi nuong nen chia phan deu tay de ai cung co phan .`
  - teacher: `banh chuoi nuong nen chia phan deu tay de ai cung co phan_.`
  - CunSeg : `banh chuoi nuong nen chia phan deu tay de ai cung co phan .`

### upper_all - F1 0.9996, sentences with every word right 0.995

- **match** - input: `CÚN CÓ THỂ GIÚP MÌNH TRONG MẢNG SỨC KHỎE BẰNG CÁCH CUNG CẤP THÔNG TIN VỀ CÁC LOẠI THỰC PHẨM GIÀU CHẤT XƠ .`
  - teacher: `CÚN CÓ_THỂ GIÚP MÌNH TRONG MẢNG SỨC KHỎE BẰNG CÁCH CUNG_CẤP THÔNG_TIN VỀ CÁC LOẠI THỰC_PHẨM GIÀU CHẤT XƠ .`
  - CunSeg : `CÚN CÓ_THỂ GIÚP MÌNH TRONG MẢNG SỨC KHỎE BẰNG CÁCH CUNG_CẤP THÔNG_TIN VỀ CÁC LOẠI THỰC_PHẨM GIÀU CHẤT XƠ .`
- **match** - input: `SỰ CHÚ Ý CỦA TÔI KHI Ở CÔNG VIÊN THƯỜNG HƯỚNG VÀO ÁNH SÁNG CÙNG TIẾNG CHIM TRONG KHÔNG GIAN ẤY .`
  - teacher: `SỰ CHÚ_Ý CỦA TÔI KHI Ở CÔNG_VIÊN THƯỜNG HƯỚNG VÀO ÁNH_SÁNG CÙNG TIẾNG CHIM TRONG KHÔNG_GIAN ẤY .`
  - CunSeg : `SỰ CHÚ_Ý CỦA TÔI KHI Ở CÔNG_VIÊN THƯỜNG HƯỚNG VÀO ÁNH_SÁNG CÙNG TIẾNG CHIM TRONG KHÔNG_GIAN ẤY .`
- **differ** - input: `KHOAI NƯỚNG BỞ TƠI , VỎ CHÁY ĐEN PHỦI ĐI LỘ RA RUỘT VÀNG ƯƠM NGỌT BÙI , THƠM NỨC CẢ GÓC SÂN .`
  - teacher: `KHOAI NƯỚNG BỞ TƠI , VỎ CHÁY ĐEN PHỦI ĐI LỘ RA RUỘT VÀNG ƯƠM NGỌT_BÙI_, THƠM_NỨC CẢ GÓC SÂN .`
  - CunSeg : `KHOAI NƯỚNG BỞ TƠI , VỎ CHÁY ĐEN PHỦI ĐI LỘ RA RUỘT VÀNG ƯƠM NGỌT_BÙI , THƠM_NỨC CẢ GÓC SÂN .`

### title_every - F1 0.9655, sentences with every word right 0.835

- **match** - input: `Thịt Bò Cần Ướp Gia Vị Trước Khi Xào Để Thấm Đều Và Mềm Hơn .`
  - teacher: `Thịt_Bò_Cần_Ướp Gia_Vị Trước Khi Xào_Để_Thấm_Đều Và Mềm_Hơn .`
  - CunSeg : `Thịt_Bò_Cần_Ướp Gia_Vị Trước Khi Xào_Để_Thấm_Đều Và Mềm_Hơn .`
- **match** - input: `Hôm Nay Những Cuộc Trò Chuyện Ngắn Ấy Vẫn Diễn Ra Đều Đặn .`
  - teacher: `Hôm_Nay Những Cuộc_Trò_Chuyện_Ngắn Ấy_Vẫn_Diễn_Ra Đều_Đặn .`
  - CunSeg : `Hôm_Nay Những Cuộc_Trò_Chuyện_Ngắn Ấy_Vẫn_Diễn_Ra Đều_Đặn .`
- **differ** - input: `Mình Có Nên Viết Lời Chúc Bằng Tay Để Người Thân Cảm Thấy Thêm Trân Trọng Không .`
  - teacher: `Mình_Có_Nên_Viết Lời_Chúc_Bằng_Tay Để Người_Thân Cảm_Thấy Thêm_Trân_Trọng_Không .`
  - CunSeg : `Mình_Có_Nên_Viết Lời_Chúc_Bằng_Tay Để Người_Thân Cảm_Thấy Thêm_Trân_Trọng Không .`
- **differ** - input: `Nước Dùng Phở Được Ninh Trên Lửa Nhỏ Để Xương Ra Vị Ngọt , Nước Dùng Phở Thường Được Nấu Từ Xương Bò Trong Nhi`
  - teacher: `Nước Dùng Phở Được Ninh_Trên Lửa_Nhỏ_Để_Xương Ra Vị_Ngọt , Nước Dùng Phở_Thường_Được Nấu Từ Xương_Bò_Trong_Nhi`
  - CunSeg : `Nước Dùng Phở_Được Ninh_Trên Lửa_Nhỏ_Để_Xương Ra Vị_Ngọt , Nước Dùng Phở_Thường_Được Nấu Từ_Xương_Bò_Trong_Nhi`

### long200 - F1 0.9996, sentences with every word right 0.950

- **match** - input: `ngày tân gia là dịp người việt hỏi thăm sức khoẻ cùng nhau . họ luôn khuyên khách nên đội mũ rộng vành và tìm `
  - teacher: `ngày tân_gia là dịp người việt hỏi_thăm sức_khoẻ cùng nhau . họ luôn khuyên khách nên đội mũ rộng vành và tìm `
  - CunSeg : `ngày tân_gia là dịp người việt hỏi_thăm sức_khoẻ cùng nhau . họ luôn khuyên khách nên đội mũ rộng vành và tìm `
- **match** - input: `xoài cát hòa lộc có nhiều chất gì . vì sao lập trình viên làm quen hệ đếm này khi gỡ lỗi vậy ? sau đó , báo cá`
  - teacher: `xoài_cát hoà lộc có nhiều chất gì . vì sao lập_trình_viên làm_quen hệ_đếm này khi gỡ_lỗi vậy ? sau đó , báo_cá`
  - CunSeg : `xoài_cát hòa lộc có nhiều chất gì . vì sao lập_trình_viên làm_quen hệ_đếm này khi gỡ_lỗi vậy ? sau đó , báo_cá`
- **differ** - input: `có biết vì sao bánh canh dễ làm hơn không ? trứng luộc có nhiều đạm , xôi no lâu hơn bánh mì và bánh mì thịt ă`
  - teacher: `có biết vì sao bánh_canh dễ làm hơn không ? trứng luộc có nhiều đạm , xôi no lâu hơn bánh_mì và bánh_mì thịt ă`
  - CunSeg : `có biết vì sao bánh_canh dễ làm hơn không ? trứng luộc có nhiều đạm , xôi no lâu hơn bánh_mì và bánh_mì thịt ă`
- **differ** - input: `người dùng yêu cầu hướng dẫn cách thưởng thức trà trà . bánh thuẫn hấp hay chiên ? vào lễ mừng thọ , tây nguyê`
  - teacher: `người dùng yêu_cầu hướng_dẫn cách thưởng_thức trà trà . bánh thuẫn hấp_hay chiên ? vào lễ mừng thọ , tây_nguyê`
  - CunSeg : `người dùng yêu_cầu hướng_dẫn cách thưởng_thức trà trà . bánh thuẫn hấp_hay chiên ? vào lễ mừng thọ , tây_nguyê`

### quotes_nested - F1 0.9996, sentences with every word right 0.993

- **match** - input: `cún kiểm tra thư “như đã nói ‘mục hoa và báo lại’ ở trên” là mọi việc đã đúng.`
  - teacher: `cún kiểm_tra thư “ như đã nói ‘ mục hoa và báo lại ’ ở trên ” là mọi việc đã đúng .`
  - CunSeg : `cún kiểm_tra thư “ như đã nói ‘ mục hoa và báo lại ’ ở trên ” là mọi việc đã đúng .`
- **match** - input: `bạn xem vị trí “như đã nói ‘cửa hàng và cách’ ở trên” bày hàng trước vì đâu.`
  - teacher: `bạn xem vị_trí “ như đã nói ‘ cửa_hàng và cách ’ ở trên ” bày hàng trước vì đâu .`
  - CunSeg : `bạn xem vị_trí “ như đã nói ‘ cửa_hàng và cách ’ ở trên ” bày hàng trước vì đâu .`
- **differ** - input: `bà có “như đã nói ‘phải làm hợp’ ở trên” đồng gì không.`
  - teacher: `bà có “ như đã nói ‘ phải làm hợp ’ ở trên ” đồng gì không .`
  - CunSeg : `bà có “ như đã nói ‘ phải làm hợp ’ ở trên ” đồng_gì không .`

### codeswitch - F1 1.0000, sentences with every word right 1.000

- **match** - input: `cún kiểm tra thư workshop mục hoa và báo lại là mọi việc đã đúng.`
  - teacher: `cún kiểm_tra thư workshop mục hoa và báo lại là mọi việc đã đúng .`
  - CunSeg : `cún kiểm_tra thư workshop mục hoa và báo lại là mọi việc đã đúng .`
- **match** - input: `bạn xem vị trí Blockchain cửa hàng và cách bày hàng trước vì đâu.`
  - teacher: `bạn xem vị_trí Blockchain cửa_hàng và cách bày hàng trước vì đâu .`
  - CunSeg : `bạn xem vị_trí Blockchain cửa_hàng và cách bày hàng trước vì đâu .`

### punct_storm - F1 0.9938, sentences with every word right 0.904

- **match** - input: `cún kiểm tra thư… khoan đã — mục hoa và báo lại?! là mọi việc đã đúng:`
  - teacher: `cún kiểm_tra thư … khoan đã — mục hoa và báo lại ? ! là mọi việc đã đúng :`
  - CunSeg : `cún kiểm_tra thư … khoan đã — mục hoa và báo lại ? ! là mọi việc đã đúng :`
- **match** - input: `bạn cứ hỏi lại… khoan đã — cho chắc , cách dùng?! đúng là không đoán nghĩa:`
  - teacher: `bạn cứ hỏi lại … khoan đã — cho chắc , cách dùng ? ! đúng là không đoán nghĩa :`
  - CunSeg : `bạn cứ hỏi lại … khoan đã — cho chắc , cách dùng ? ! đúng là không đoán nghĩa :`
- **differ** - input: `bạn xem vị trí… khoan đã — cửa hàng và cách?! bày hàng trước vì đâu:`
  - teacher: `bạn xem vị_trí … khoan đã — cửa_hàng và cách ? ! bày hàng trước vì đâu :`
  - CunSeg : `bạn xem vị trí … khoan đã — cửa_hàng và cách ? ! bày hàng trước vì đâu :`
- **differ** - input: `bà có… khoan đã — phải làm hợp?! đồng gì không:`
  - teacher: `bà có … khoan đã — phải làm hợp ? ! đồng gì không :`
  - CunSeg : `bà có … khoan đã — phải làm hợp ? ! đồng_gì không :`

### numbers - F1 0.9996, sentences with every word right 0.990

- **match** - input: `Theo báo cáo ngày 19/2/1992, chi phí tăng 12,5% lên 89000 đồng, tương đương 3/4 ngân sách, trong khi thời gian`
  - teacher: `Theo báo_cáo ngày 19/2/1992 , chi_phí tăng 12,5% lên 89000 đồng , tương_đương 3/4 ngân_sách , trong khi thời_g`
  - CunSeg : `Theo báo_cáo ngày 19/2/1992 , chi_phí tăng 12,5% lên 89000 đồng , tương_đương 3/4 ngân_sách , trong khi thời_g`
- **match** - input: `Theo báo cáo ngày 3/9/2005, chi phí tăng 12,5% lên 417000 đồng, tương đương 3/4 ngân sách, trong khi thời gian`
  - teacher: `Theo báo_cáo ngày 3/9/2005 , chi_phí tăng 12,5% lên 417000 đồng , tương_đương 3/4 ngân_sách , trong khi thời_g`
  - CunSeg : `Theo báo_cáo ngày 3/9/2005 , chi_phí tăng 12,5% lên 417000 đồng , tương_đương 3/4 ngân_sách , trong khi thời_g`
- **differ** - input: `Theo báo cáo ngày 26/3/2025, chi phí tăng 12,5% lên 128000 đồng, tương đương 3/4 ngân sách, trong khi thời gia`
  - teacher: `Theo báo_cáo ngày 26/3/2025 , chi_phí tăng 12,5% lên 128000 đồng , tương_đương 3/4 ngân_sách , trong khi thời_`
  - CunSeg : `Theo báo_cáo ngày 26/3/2025 , chi_phí tăng 12,5% lên 128000 đồng , tương_đương 3/4 ngân_sách , trong khi thời_`

### abbrev_list - F1 0.9910, sentences with every word right 0.870

- **match** - input: `(1) TP. cho biết: cún kiểm tra thư mục hoa; (2) các bên liên quan phải hoàn thành trước ngày 19/2/1992 theo đú`
  - teacher: `( 1 ) TP. cho biết : cún kiểm_tra thư_mục hoa ; ( 2 ) các bên liên_quan phải hoàn_thành trước ngày 19/2/1992 t`
  - CunSeg : `( 1 ) TP. cho biết : cún kiểm_tra thư_mục hoa ; ( 2 ) các bên liên_quan phải hoàn_thành trước ngày 19/2/1992 t`
- **match** - input: `(2) PGS.TS cho biết: bạn xem vị trí cửa hàng; (3) các bên liên quan phải hoàn thành trước ngày 3/9/2005 theo đ`
  - teacher: `( 2 ) PGS.TS cho biết : bạn xem vị_trí cửa_hàng ; ( 3 ) các bên liên_quan phải hoàn_thành trước ngày 3/9/2005 `
  - CunSeg : `( 2 ) PGS.TS cho biết : bạn xem vị_trí cửa_hàng ; ( 3 ) các bên liên_quan phải hoàn_thành trước ngày 3/9/2005 `
- **differ** - input: `(5) Bộ GD&ĐT cho biết: nếu mình buộc phải quấn chặt; (6) các bên liên quan phải hoàn thành trước ngày 9/8/1990`
  - teacher: `( 5 ) Bộ GD & ĐT cho biết : nếu mình buộc phải quấn chặt ; ( 6 ) các bên liên_quan phải hoàn_thành trước ngày `
  - CunSeg : `( 5 ) Bộ GD&ĐT cho biết : nếu mình buộc phải quấn chặt ; ( 6 ) các bên liên_quan phải hoàn_thành trước ngày 9/`
- **differ** - input: `(1) Bộ GD&ĐT cho biết: nếu đã xào thịt xong thì; (2) các bên liên quan phải hoàn thành trước ngày 7/7/2006 the`
  - teacher: `( 1 ) Bộ GD & ĐT cho biết : nếu đã xào thịt xong thì ; ( 2 ) các bên liên_quan phải hoàn_thành trước ngày 7/7/`
  - CunSeg : `( 1 ) Bộ GD&ĐT cho biết : nếu đã xào thịt xong thì ; ( 2 ) các bên liên_quan phải hoàn_thành trước ngày 7/7/20`

### chat_teencode - F1 1.0000, sentences with every word right 1.000

- **match** - input: `khi dung ray sang gao moc , lop bot vun roi xuong day co nhieu hon va mui chua nang hon gao sach nhieu lan .`
  - teacher: `khi dung ray sang gao moc , lop bot vun roi xuong day co nhieu hon va mui chua nang hon gao sach nhieu lan .`
  - CunSeg : `khi dung ray sang gao moc , lop bot vun roi xuong day co nhieu hon va mui chua nang hon gao sach nhieu lan .`
- **match** - input: `nguoi tre nen nho rang khi loi dan ay kho thuc hien , cach tra loi vua lich su vua khong hua suong moi la lua `
  - teacher: `nguoi tre nen nho rang khi loi dan ay kho thuc hien , cach tra loi vua lich su vua khong hua suong moi la lua `
  - CunSeg : `nguoi tre nen nho rang khi loi dan ay kho thuc hien , cach tra loi vua lich su vua khong hua suong moi la lua `

### url_email - F1 0.9340, sentences with every word right 0.000

- **differ** - input: `bạn ướp muối rồi gói thịt lợn trong lá cho lên men  Liên hệ: nguyenvan.a+b@cong-ty.vn, xem https://example.com`
  - teacher: `bạn ướp muối rồi gói thịt lợn trong lá cho lên_men Liên_hệ : nguyenvan.a+b@cong-ty.vn , xem https://example.co`
  - CunSeg : `bạn ướp muối rồi gói thịt lợn trong lá cho lên_men Liên_hệ : nguyenvan.a+b@cong-ty.vn , xem https://example.co`
- **differ** - input: `vô cảm sâu hơn , không có cảm xúc thật bên trong , thậm chí không thấy đồng cảm với người thân , tai nạn hay b`
  - teacher: `vô_cảm sâu hơn , không có cảm_xúc thật bên trong , thậm_chí không thấy đồng_cảm với người_thân , tai_nạn hay b`
  - CunSeg : `vô_cảm sâu hơn , không có cảm_xúc thật bên trong , thậm_chí không thấy đồng_cảm với người_thân , tai_nạn hay b`

### emoji_social - F1 0.9996, sentences with every word right 0.993

- **match** - input: `việc quan sát màu sắc lá và độ cứng của cành giúp người nông dân dự đoán chính xác thời điểm khai hoa sắp diễn`
  - teacher: `việc quan_sát màu_sắc lá và độ cứng của cành giúp người nông_dân dự_đoán chính_xác thời_điểm khai_hoa sắp diễn`
  - CunSeg : `việc quan_sát màu_sắc lá và độ cứng của cành giúp người nông_dân dự_đoán chính_xác thời_điểm khai_hoa sắp diễn`
- **match** - input: `hộp thư nên đổi mật khẩu bao lâu một lần ? 😀👍 được không cả nhà ơi?? #hanoi 🔥🔥`
  - teacher: `hộp_thư nên đổi mật_khẩu bao_lâu một lần ? 😀👍 được không cả nhà ơi ? ? # hanoi 🔥🔥`
  - CunSeg : `hộp_thư nên đổi mật_khẩu bao_lâu một lần ? 😀👍 được không cả nhà ơi ? ? # hanoi 🔥🔥`
- **differ** - input: `người dùng hỏi về nghi lễ cầu bình an của người lớn miền nam trước khi ngủ ngoài việc niệm danh thần linh để t`
  - teacher: `người dùng hỏi về nghi_lễ cầu bình_an của người_lớn miền nam trước khi ngủ ngoài việc niệm danh_thần linh để_t`
  - CunSeg : `người dùng hỏi về nghi_lễ cầu bình_an của người_lớn miền nam trước khi ngủ ngoài việc niệm danh_thần_linh để_t`

### numbers_as_words - F1 1.0000, sentences with every word right 1.000

- **match** - input: `Năm hai nghìn không trăm hai mươi sáu, ngày mười lăm tháng ba, giá trị hợp đồng là ba trăm hai mươi lăm triệu `
  - teacher: `Năm hai nghìn không trăm hai_mươi sáu , ngày mười_lăm tháng ba , giá_trị hợp_đồng là ba trăm hai_mươi lăm triệ`
  - CunSeg : `Năm hai nghìn không trăm hai_mươi sáu , ngày mười_lăm tháng ba , giá_trị hợp_đồng là ba trăm hai_mươi lăm triệ`
- **match** - input: `Năm hai nghìn không trăm hai mươi sáu, ngày mười lăm tháng ba, giá trị hợp đồng là ba trăm hai mươi lăm triệu `
  - teacher: `Năm hai nghìn không trăm hai_mươi sáu , ngày mười_lăm tháng ba , giá_trị hợp_đồng là ba trăm hai_mươi lăm triệ`
  - CunSeg : `Năm hai nghìn không trăm hai_mươi sáu , ngày mười_lăm tháng ba , giá_trị hợp_đồng là ba trăm hai_mươi lăm triệ`

### markdown_code - F1 0.8525, sentences with every word right 0.000

- **differ** - input: `## Cún kiểm
- **quan trọng**: cún kiểm tra thư mục hoa và báo lại là mọi việc đã đúng . `inline_code_x = 42` v`
  - teacher: `# # Cún kiểm - * * quan_trọng * * : cún kiểm_tra thư_mục hoa và báo lại là mọi việc đã đúng . `inline _ code _`
  - CunSeg : `# # Cún kiểm - * * quan_trọng * * : cún kiểm_tra thư_mục hoa và báo lại là mọi việc đã đúng . ` inline_code_x `
- **differ** - input: `## Nếu mình
- **quan trọng**: nếu mình buộc phải quấn chặt để chống gió thì có cách nào vừa đảm bảo an toàn ch`
  - teacher: `# # Nếu mình - * * quan_trọng * * : nếu mình buộc phải quấn chặt để chống gió thì có cách nào vừa đảm_bảo an_t`
  - CunSeg : `# # Nếu mình - * * quan_trọng * * : nếu mình buộc phải quấn chặt để chống gió thì có cách nào vừa đảm_bảo an_t`

### legal_citation - F1 0.9921, sentences with every word right 0.878

- **match** - input: `Theo Điều 62 khoản 1 điểm b Nghị định 87/2019/NĐ-CP ngày 7/10/2015, UBND thành phố phải ban hành văn bản hướng`
  - teacher: `Theo Điều 62 khoản 1 điểm b Nghị_định 87/2019/NĐ-CP ngày 7/10/2015 , UBND thành_phố phải ban_hành văn_bản hướn`
  - CunSeg : `Theo Điều 62 khoản 1 điểm b Nghị_định 87/2019/NĐ-CP ngày 7/10/2015 , UBND thành_phố phải ban_hành văn_bản hướn`
- **match** - input: `Theo Điều 23 khoản 6 điểm b Nghị định 168/2022/NĐ-CP ngày 15/10/2022, UBND thành phố phải ban hành văn bản hướ`
  - teacher: `Theo Điều 23 khoản 6 điểm b Nghị_định 168/2022/NĐ-CP ngày 15/10/2022 , UBND thành_phố phải ban_hành văn_bản hư`
  - CunSeg : `Theo Điều 23 khoản 6 điểm b Nghị_định 168/2022/NĐ-CP ngày 15/10/2022 , UBND thành_phố phải ban_hành văn_bản hư`
- **differ** - input: `Theo Điều 6 khoản 1 điểm b Nghị định 30/2017/NĐ-CP ngày 6/2/2018, UBND thành phố phải ban hành văn bản hướng d`
  - teacher: `Theo Điều 6 khoản 1 điểm b Nghị_định 30/2 017 / NĐ-CP ngày 6/2/2018 , UBND thành_phố phải ban_hành văn_bản hướ`
  - CunSeg : `Theo Điều 6 khoản 1 điểm b Nghị_định 30/2017/NĐ-CP ngày 6/2/2018 , UBND thành_phố phải ban_hành văn_bản hướng_`
- **differ** - input: `Theo Điều 62 khoản 3 điểm b Nghị định 45/2016/NĐ-CP ngày 7/1/2024, UBND thành phố phải ban hành văn bản hướng `
  - teacher: `Theo Điều 62 khoản 3 điểm b Nghị_định 45/2016/NĐ-CP ngày 7/1/2024 , UBND thành_phố phải ban_hành văn_bản hướng`
  - CunSeg : `Theo Điều 62 khoản 3 điểm b Nghị_định 45/2016/NĐ-CP ngày 7/1/2024 , UBND thành_phố phải ban_hành văn_bản hướng`

### address_phone - F1 1.0000, sentences with every word right 1.000

- **match** - input: `Địa chỉ: số 138 đường Bà có, phường 20, quận 4, TP. Hồ Chí Minh; điện thoại (028) 3425-2221. bà có phải làm hợ`
  - teacher: `Địa_chỉ : số 138 đường Bà có , phường 20 , quận 4 , TP. Hồ_Chí_Minh ; điện_thoại ( 028 ) 3425-2221 . bà có phả`
  - CunSeg : `Địa_chỉ : số 138 đường Bà có , phường 20 , quận 4 , TP. Hồ_Chí_Minh ; điện_thoại ( 028 ) 3425-2221 . bà có phả`
- **match** - input: `Địa chỉ: số 12 đường Nắng đẹp, phường 7, quận 1, TP. Hồ Chí Minh; điện thoại (028) 3361-4585. nắng đẹp còn dịu`
  - teacher: `Địa_chỉ : số 12 đường Nắng đẹp , phường 7 , quận 1 , TP. Hồ_Chí_Minh ; điện_thoại ( 028 ) 3361-4585 . nắng đẹp`
  - CunSeg : `Địa_chỉ : số 12 đường Nắng đẹp , phường 7 , quận 1 , TP. Hồ_Chí_Minh ; điện_thoại ( 028 ) 3361-4585 . nắng đẹp`

### mixed_script - F1 1.0000, sentences with every word right 1.000

- **match** - input: `bạn cứ hỏi lại cho chắc , cách dùng đúng là không đoán nghĩa . (tiếng Nhật: 日本語, Hàn: 한국어, Hy Lạp: ω, Ả Rập: ا`
  - teacher: `bạn cứ hỏi lại cho chắc , cách dùng đúng là không đoán nghĩa . ( tiếng Nhật : 日本語 , Hàn : 한국어 , Hy_Lạp : ω , Ả`
  - CunSeg : `bạn cứ hỏi lại cho chắc , cách dùng đúng là không đoán nghĩa . ( tiếng Nhật : 日本語 , Hàn : 한국어 , Hy_Lạp : ω , Ả`
- **match** - input: `sau khi thu hồi quyền hiển thị và trợ năng , cách theo dõi ứng dụng lạ gồm bỏ túi vài lần , mở cài đặt , xem ứ`
  - teacher: `sau khi thu_hồi quyền hiển_thị và trợ năng , cách theo_dõi ứng_dụng lạ gồm bỏ_túi vài lần , mở cài_đặt , xem ứ`
  - CunSeg : `sau khi thu_hồi quyền hiển_thị và trợ năng , cách theo_dõi ứng_dụng lạ gồm bỏ_túi vài lần , mở cài_đặt , xem ứ`

### all_caps_title - F1 0.9987, sentences with every word right 0.987

- **match** - input: `CÚN KIỂM TRA THƯ MỤC HOA VÀ BÁO LẠI LÀ MỌI VIỆC ĐÃ ĐÚNG .`
  - teacher: `CÚN KIỂM_TRA THƯ_MỤC HOA VÀ BÁO LẠI LÀ MỌI VIỆC ĐÃ ĐÚNG .`
  - CunSeg : `CÚN KIỂM_TRA THƯ_MỤC HOA VÀ BÁO LẠI LÀ MỌI VIỆC ĐÃ ĐÚNG .`
- **match** - input: `BẠN XEM VỊ TRÍ CỬA HÀNG VÀ CÁCH BÀY HÀNG TRƯỚC VÌ ĐÂU ?`
  - teacher: `BẠN XEM VỊ_TRÍ CỬA_HÀNG VÀ CÁCH BÀY HÀNG TRƯỚC VÌ ĐÂU ?`
  - CunSeg : `BẠN XEM VỊ_TRÍ CỬA_HÀNG VÀ CÁCH BÀY HÀNG TRƯỚC VÌ ĐÂU ?`
- **differ** - input: `CÂU ĐẦU SAI CHÍNH TẢ CHỖ NÀO ?`
  - teacher: `CÂU_ĐẦU SAI CHÍNH_TẢ CHỖ NÀO ?`
  - CunSeg : `CÂU_ĐẦU_SAI CHÍNH_TẢ CHỖ NÀO ?`
- **differ** - input: `KHI CÓ ĐÁM HỎI TRONG NHÀ GIÀU CỔ TRUYỀN , GIA ĐÌNH BÊN TRAI SẼ CHUẨN BỊ TRỐNG ĐẠI ĐỂ BIỂU DIỄN TRƯỚC KHI ĐƯA D`
  - teacher: `KHI CÓ ĐÁM_HỎI TRONG NHÀ GIÀU CỔ_TRUYỀN , GIA_ĐÌNH BÊN TRAI SẼ CHUẨN_BỊ TRỐNG_ĐẠI ĐỂ BIỂU_DIỄN TRƯỚC KHI ĐƯA_D`
  - CunSeg : `KHI CÓ ĐÁM_HỎI TRONG NHÀ GIÀU CỔ_TRUYỀN , GIA_ĐÌNH BÊN TRAI SẼ CHUẨN_BỊ TRỐNG_ĐẠI_ĐỂ BIỂU_DIỄN TRƯỚC KHI ĐƯA_D`

### nfd_input - F1 0.9991, sentences with every word right 0.990

- **match** - input: `vào mùng một , ông bà thường chuẩn bị bánh tét để cúng ông bà .`
  - teacher: `vào mùng một , ông_bà thường chuẩn_bị bánh_tét để cúng ông_bà .`
  - CunSeg : `vào mùng một , ông_bà thường chuẩn_bị bánh_tét để cúng ông_bà .`
- **match** - input: `lễ động thổ là dịp chủ nhà nhặt rác cùng nhau .`
  - teacher: `lễ động_thổ là dịp chủ nhà nhặt rác cùng nhau .`
  - CunSeg : `lễ động_thổ là dịp chủ nhà nhặt rác cùng nhau .`
- **differ** - input: `quy phạm luật quốc tế hình thành theo hai con đường qua thỏa thuận , tiền thân của điều ước quốc tế , và qua t`
  - teacher: `quy_phạm luật_quốc_tế hình_thành theo hai con đường qua thoả_thuận , tiền_thân của điều_ước quốc_tế , và qua t`
  - CunSeg : `quy_phạm_luật_quốc_tế hình_thành theo hai con đường qua thỏa_thuận , tiền_thân của điều_ước quốc_tế , và qua t`

### no_space_punct - F1 0.9630, sentences with every word right 0.680

- **match** - input: `còn dư thì bảo quản ở đâu ?`
  - teacher: `còn dư thì bảo_quản ở đâu ?`
  - CunSeg : `còn dư thì bảo_quản ở đâu ?`
- **match** - input: `vì sao ông lão tu khổ hạnh ở hang núi mấy chục năm thế ?`
  - teacher: `vì sao ông lão tu khổ_hạnh ở hang núi mấy chục năm thế ?`
  - CunSeg : `vì sao ông lão tu khổ_hạnh ở hang núi mấy chục năm thế ?`
- **differ** - input: `khi ở bưu điện ,bạn bè nên trả lại đồ nhặt được để giữ tình làng nghĩa xóm .`
  - teacher: `khi ở bưu_điện , bạn_bè nên trả lại đồ nhặt được để giữ tình_làng nghĩa xóm .`
  - CunSeg : `khi ở bưu_điện ,bạn bè nên trả lại đồ nhặt được để giữ tình_làng nghĩa xóm .`
- **differ** - input: `khi phần chưa rõ có thể được xác nhận bằng việc nghe lại ,cún trình bày lại điều mình đã hiểu .`
  - teacher: `khi phần chưa rõ có_thể được xác_nhận bằng việc nghe lại , cún trình_bày lại điều mình đã hiểu .`
  - CunSeg : `khi phần chưa rõ có_thể được xác_nhận bằng việc nghe lại ,cún trình_bày lại điều mình đã hiểu .`

### random_case - F1 0.9927, sentences with every word right 0.930

- **match** - input: `sự CHÚ ý của tôI KhI ở côNG ViÊn tHƯờnG hƯỚng vàO ánh SáNG cÙng TIẾNG chIM tRONg KhôNg GIan Ấy .`
  - teacher: `sự CHÚ_ý của tôI KhI ở côNG ViÊn tHƯờnG hƯỚng vàO ánh SáNG cÙng TIẾNG chIM tRONg KhôNg_GIan Ấy .`
  - CunSeg : `sự CHÚ_ý của tôI KhI ở côNG ViÊn tHƯờnG hƯỚng vàO ánh SáNG cÙng TIẾNG chIM tRONg KhôNg_GIan Ấy .`
- **match** - input: `ngƯỜi pHa Trà TRưỚC ThưỜng Rất chÚ Ý ĐẾn Nhiệt ĐỘ NướC và thỜi GIAN CHờ Đợi ĐỂ đạT ĐƯợC HƯƠng Vị HOÀN hẢo nhấT`
  - teacher: `ngƯỜi pHa Trà TRưỚC ThưỜng_Rất chÚ Ý ĐẾn Nhiệt_ĐỘ NướC và thỜi_GIAN CHờ_Đợi ĐỂ đạT ĐƯợC HƯƠng_Vị HOÀN_hẢo nhấT`
  - CunSeg : `ngƯỜi pHa Trà TRưỚC ThưỜng_Rất chÚ Ý ĐẾn Nhiệt_ĐỘ NướC và thỜi_GIAN CHờ_Đợi ĐỂ đạT ĐƯợC HƯƠng_Vị HOÀN_hẢo nhấT`
- **differ** - input: `CÚn CÓ THể giÚP MÌnh troNG mảNg SỨC Khỏe bẰNg CáCH cUNg Cấp tHônG tin Về CÁc loại tHỰC Phẩm gIÀu chẤT Xơ .`
  - teacher: `CÚn_CÓ_THể giÚP MÌnh troNG mảNg SỨC_Khoẻ bẰNg CáCH cUNg Cấp tHônG_tin Về CÁc loại tHỰC Phẩm gIÀu chẤT Xơ .`
  - CunSeg : `CÚn_CÓ_THể giÚP MÌnh troNG mảNg SỨC Khỏe bẰNg CáCH cUNg Cấp tHônG_tin Về CÁc loại tHỰC Phẩm gIÀu chẤT Xơ .`
- **differ** - input: `ChíNh SáCh Hợp táC QuỐC TẾ mAnG tÍNH cấp tiếN củA ĐẤT NƯỚc ĐÃ MỞ RA nHIều Cơ hỘi GIAO LưU VĂN Hóa Và KINH tế v`
  - teacher: `ChíNh_SáCh Hợp_táC QuỐC_TẾ mAnG tÍNH cấp_tiếN củA ĐẤT_NƯỚc ĐÃ MỞ RA nHIều Cơ_hỘi GIAO_LưU VĂN_Hoá Và KINH_tế v`
  - CunSeg : `ChíNh_SáCh Hợp_táC QuỐC_TẾ mAnG tÍNH cấp_tiếN củA ĐẤT_NƯỚc ĐÃ MỞ RA nHIều Cơ_hỘi GIAO_LưU VĂN Hóa Và KINH_tế v`

### elongated_chat - F1 1.0000, sentences with every word right 1.000

- **match** - input: `việc quan sát màu sắc lá và độ cứng của cành giúp người nông dân dự đoán chính xác thời điểm khai hoa sắp diễn`
  - teacher: `việc quan_sát màu_sắc lá và độ cứng của cành giúp người nông_dân dự_đoán chính_xác thời_điểm khai_hoa sắp diễn`
  - CunSeg : `việc quan_sát màu_sắc lá và độ cứng của cành giúp người nông_dân dự_đoán chính_xác thời_điểm khai_hoa sắp diễn`
- **match** - input: `hộp thư nên đổi mật khẩu bao lâu mộttttt lần ?`
  - teacher: `hộp_thư nên đổi mật_khẩu bao_lâu mộttttt lần ?`
  - CunSeg : `hộp_thư nên đổi mật_khẩu bao_lâu mộttttt lần ?`

### line_broken - F1 0.9815, sentences with every word right 0.800

- **match** - input: `thịt bò cần ướp gia vị
khi xào để thấm đều và
hơn .`
  - teacher: `thịt bò cần ướp gia_vị khi xào để thấm đều và hơn .`
  - CunSeg : `thịt bò cần ướp gia_vị khi xào để thấm đều và hơn .`
- **match** - input: `hôm nay những cuộc trò chuyện ngắn ấy
ấy vẫn diễn ra đều đặn .`
  - teacher: `hôm_nay những cuộc trò_chuyện ngắn ấy ấy vẫn diễn ra đều_đặn .`
  - CunSeg : `hôm_nay những cuộc trò_chuyện ngắn ấy ấy vẫn diễn ra đều_đặn .`
- **differ** - input: `mình có nên viết lời chúc bằng tay
tay để người thân cảm thấy thêm trân
trân trọng không .`
  - teacher: `mình có nên viết lời chúc bằng tay tay để người_thân cảm_thấy thêm trân trân_trọng không .`
  - CunSeg : `mình có nên viết lời chúc bằng tay tay để người_thân cảm_thấy thêm trân_trân_trọng không .`
- **differ** - input: `nước dùng phở được ninh trên lửa nhỏ
nhỏ để xương ra vị ngọt , nước
nước dùng phở thường được nấu từ xương
xươ`
  - teacher: `nước dùng phở được ninh trên lửa nhỏ nhỏ để xương ra vị ngọt , nước nước dùng phở thường được nấu từ xương xươ`
  - CunSeg : `nước dùng phở được ninh trên lửa nhỏ nhỏ để xương ra vị ngọt , nước nước dùng phở thường được nấu từ xương_xươ`

### dialogue_dash - F1 1.0000, sentences with every word right 1.000

- **match** - input: `- trong lĩnh vực môi trường , các nhà hoạt động thường viện dẫn báo cáo của tổ chức quốc tế để kêu gọi chính p`
  - teacher: `- trong lĩnh_vực môi_trường , các nhà hoạt_động thường viện_dẫn báo_cáo của tổ_chức quốc_tế để kêu_gọi chính_p`
  - CunSeg : `- trong lĩnh_vực môi_trường , các nhà hoạt_động thường viện_dẫn báo_cáo của tổ_chức quốc_tế để kêu_gọi chính_p`
- **match** - input: `- có một cái bàn rồi thêm năm cái bàn nữa thì được mấy cái bàn ?
- cún giải thích giúp mình một quy trình .`
  - teacher: `- có một cái bàn rồi thêm năm cái bàn nữa thì được mấy cái bàn ? - cún giải_thích giúp mình một quy_trình .`
  - CunSeg : `- có một cái bàn rồi thêm năm cái bàn nữa thì được mấy cái bàn ? - cún giải_thích giúp mình một quy_trình .`

**Weakest groups:** markdown_code (0.8525), url_email (0.9340), no_space_punct (0.9630), title_every (0.9655). At most two matching and two differing examples per group are shown, cut at 110 characters.
