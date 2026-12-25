# CunSeg v1.2.0 - showcase: teacher (VnCoreNLP/RDR) vs CunSeg

CunSeg distils the Apache-2.0 RDRsegmenter teacher. The native engine reproduces
the teacher exactly by construction; the neural engine learns its boundaries and runs
as a few-MB ONNX graph - no JVM, no server, on every platform.

## Head-to-head (63-sentence gold set)

| Backend | Gold F1 | Warm ms/sentence | Cold start | Deployment footprint |
|---|---:|---:|---:|---|
| VnCoreNLP (Java) | 0.8422 | 0.254 | 20.92 s | JVM + jar + models (~201 MB RSS) |
| RDRsegmenter Java (teacher) | 0.8422 | 0.421 | - | JVM + Model.RDR |
| **CunSeg native** | 0.8422 | 1.04 | 0.04 s | 166 KB `cun-seg.bin` |
| **CunSeg neural INT8 (balanced)** | 0.8457 | 0.44 | 0.17 s | 0.7-2.4 MB ONNX (nano to balanced), pure CPU |

The two Java rows were measured once for v1.0.0 with the earlier scorer. They were not measured again.

## Hard cases: teacher vs balanced model (generated from held-out sentences)

### no_diacritics - F1 0.6973, sentences with every word right 0.115

- **match** - input: `ban cu hoi lai cho chac , cach dung dung la khong doan nghia .`
  - teacher: `ban cu hoi lai cho chac , cach dung dung la khong doan nghia .`
  - CunSeg : `ban cu hoi lai cho chac , cach dung dung la khong doan nghia .`
- **match** - input: `re phai roi re trai hai buoc .`
  - teacher: `re phai roi re trai hai buoc .`
  - CunSeg : `re phai roi re trai hai buoc .`
- **differ** - input: `cun kiem tra thu muc hoa va bao lai la moi viec da dung .`
  - teacher: `cun kiem tra thu muc hoa va bao lai la moi viec da dung .`
  - CunSeg : `cun kiem_tra thu_muc hoa va bao lai la moi viec da dung .`
- **differ** - input: `ban xem vi tri cua hang va cach bay hang truoc vi dau ?`
  - teacher: `ban xem vi tri cua hang va cach bay hang truoc vi dau ?`
  - CunSeg : `ban xem vi_tri cua_hang va cach bay hang truoc vi dau ?`

### upper_all - F1 0.9879, sentences with every word right 0.870

- **match** - input: `SỰ CHÚ Ý CỦA TÔI KHI Ở CÔNG VIÊN THƯỜNG HƯỚNG VÀO ÁNH SÁNG CÙNG TIẾNG CHIM TRONG KHÔNG GIAN ẤY .`
  - teacher: `SỰ CHÚ_Ý CỦA TÔI KHI Ở CÔNG_VIÊN THƯỜNG HƯỚNG VÀO ÁNH_SÁNG CÙNG TIẾNG CHIM TRONG KHÔNG_GIAN ẤY .`
  - CunSeg : `SỰ CHÚ_Ý CỦA TÔI KHI Ở CÔNG_VIÊN THƯỜNG HƯỚNG VÀO ÁNH_SÁNG CÙNG TIẾNG CHIM TRONG KHÔNG_GIAN ẤY .`
- **match** - input: `NGƯỜI PHA TRÀ TRƯỚC THƯỜNG RẤT CHÚ Ý ĐẾN NHIỆT ĐỘ NƯỚC VÀ THỜI GIAN CHỜ ĐỢI ĐỂ ĐẠT ĐƯỢC HƯƠNG VỊ HOÀN HẢO NHẤT`
  - teacher: `NGƯỜI PHA TRÀ TRƯỚC THƯỜNG RẤT CHÚ_Ý ĐẾN NHIỆT_ĐỘ NƯỚC VÀ THỜI_GIAN CHỜ_ĐỢI ĐỂ ĐẠT ĐƯỢC HƯƠNG_VỊ HOÀN_HẢO NHẤT`
  - CunSeg : `NGƯỜI PHA TRÀ TRƯỚC THƯỜNG RẤT CHÚ_Ý ĐẾN NHIỆT_ĐỘ NƯỚC VÀ THỜI_GIAN CHỜ_ĐỢI ĐỂ ĐẠT ĐƯỢC HƯƠNG_VỊ HOÀN_HẢO NHẤT`
- **differ** - input: `CÚN CÓ THỂ GIÚP MÌNH TRONG MẢNG SỨC KHỎE BẰNG CÁCH CUNG CẤP THÔNG TIN VỀ CÁC LOẠI THỰC PHẨM GIÀU CHẤT XƠ .`
  - teacher: `CÚN CÓ_THỂ GIÚP MÌNH TRONG MẢNG SỨC KHỎE BẰNG CÁCH CUNG_CẤP THÔNG_TIN VỀ CÁC LOẠI THỰC_PHẨM GIÀU CHẤT XƠ .`
  - CunSeg : `CÚN CÓ_THỂ GIÚP MÌNH TRONG MẢNG SỨC_KHỎE BẰNG CÁCH CUNG_CẤP THÔNG_TIN VỀ CÁC LOẠI THỰC_PHẨM GIÀU CHẤT XƠ .`
- **differ** - input: `VÌ SAO TRỒNG DÀY LÀ NGUYÊN NHÂN PHỤ ?`
  - teacher: `VÌ SAO TRỒNG DÀY LÀ NGUYÊN_NHÂN PHỤ ?`
  - CunSeg : `VÌ_SAO TRỒNG DÀY LÀ NGUYÊN_NHÂN PHỤ ?`

### title_every - F1 0.4941, sentences with every word right 0.040

- **match** - input: `Vì Bốn Mươi Cộng Năm Bằng Bốn Mươi Lăm .`
  - teacher: `Vì Bốn_Mươi Cộng_Năm_Bằng_Bốn Mươi_Lăm .`
  - CunSeg : `Vì Bốn_Mươi Cộng_Năm_Bằng_Bốn Mươi_Lăm .`
- **match** - input: `Bánh Xếp Ăn Kèm Trà Nóng , Còn Bánh Cốm Ăn Kèm Trà Nóng .`
  - teacher: `Bánh_Xếp_Ăn_Kèm Trà_Nóng , Còn Bánh_Cốm Ăn_Kèm_Trà_Nóng .`
  - CunSeg : `Bánh_Xếp_Ăn_Kèm Trà_Nóng , Còn Bánh_Cốm Ăn_Kèm_Trà_Nóng .`
- **differ** - input: `Thịt Bò Cần Ướp Gia Vị Trước Khi Xào Để Thấm Đều Và Mềm Hơn .`
  - teacher: `Thịt_Bò_Cần_Ướp Gia_Vị Trước Khi Xào_Để_Thấm_Đều Và Mềm_Hơn .`
  - CunSeg : `Thịt Bò Cần Ướp Gia_Vị Trước Khi Xào Để Thấm Đều Và Mềm Hơn .`
- **differ** - input: `Mình Có Nên Viết Lời Chúc Bằng Tay Để Người Thân Cảm Thấy Thêm Trân Trọng Không .`
  - teacher: `Mình_Có_Nên_Viết Lời_Chúc_Bằng_Tay Để Người_Thân Cảm_Thấy Thêm_Trân_Trọng_Không .`
  - CunSeg : `Mình Có Nên Viết Lời Chúc Bằng Tay Để Người_Thân Cảm_Thấy Thêm Trân_Trọng Không .`

### long200 - F1 0.9950, sentences with every word right 0.562

- **match** - input: `việc đăng ký cơ sở khám bệnh , chữa bệnh ban đầu là quyền của người tham gia , không phát sinh khoản đóng mới `
  - teacher: `việc đăng_ký cơ_sở khám bệnh , chữa bệnh ban_đầu là quyền của người tham_gia , không phát_sinh khoản đóng mới `
  - CunSeg : `việc đăng_ký cơ_sở khám bệnh , chữa bệnh ban_đầu là quyền của người tham_gia , không phát_sinh khoản đóng mới `
- **match** - input: `bánh mít nướng chín nhờ được nướng đúng cách . người dân thường khuyên du khách đi bộ chậm rãi và tìm chỗ râm `
  - teacher: `bánh mít nướng chín nhờ được nướng đúng cách . người_dân thường khuyên du_khách đi bộ chậm_rãi và tìm chỗ râm `
  - CunSeg : `bánh mít nướng chín nhờ được nướng đúng cách . người_dân thường khuyên du_khách đi bộ chậm_rãi và tìm chỗ râm `
- **differ** - input: `có biết vì sao bánh canh dễ làm hơn không ? trứng luộc có nhiều đạm , xôi no lâu hơn bánh mì và bánh mì thịt ă`
  - teacher: `có biết vì sao bánh_canh dễ làm hơn không ? trứng luộc có nhiều đạm , xôi no lâu hơn bánh_mì và bánh_mì thịt ă`
  - CunSeg : `có biết vì_sao bánh_canh dễ làm hơn không ? trứng luộc có nhiều đạm , xôi no lâu hơn bánh_mì và bánh_mì thịt ă`
- **differ** - input: `ngày tân gia là dịp người việt hỏi thăm sức khoẻ cùng nhau . họ luôn khuyên khách nên đội mũ rộng vành và tìm `
  - teacher: `ngày tân_gia là dịp người việt hỏi_thăm sức_khoẻ cùng nhau . họ luôn khuyên khách nên đội mũ rộng vành và tìm `
  - CunSeg : `ngày tân_gia là dịp người việt hỏi_thăm sức_khoẻ cùng nhau . họ luôn khuyên khách nên đội mũ rộng vành và tìm `

### quotes_nested - F1 0.9970, sentences with every word right 0.948

- **match** - input: `cún kiểm tra thư “như đã nói ‘mục hoa và báo lại’ ở trên” là mọi việc đã đúng.`
  - teacher: `cún kiểm_tra thư “ như đã nói ‘ mục hoa và báo lại ’ ở trên ” là mọi việc đã đúng .`
  - CunSeg : `cún kiểm_tra thư “ như đã nói ‘ mục hoa và báo lại ’ ở trên ” là mọi việc đã đúng .`
- **match** - input: `bạn xem vị trí “như đã nói ‘cửa hàng và cách’ ở trên” bày hàng trước vì đâu.`
  - teacher: `bạn xem vị_trí “ như đã nói ‘ cửa_hàng và cách ’ ở trên ” bày hàng trước vì đâu .`
  - CunSeg : `bạn xem vị_trí “ như đã nói ‘ cửa_hàng và cách ’ ở trên ” bày hàng trước vì đâu .`
- **differ** - input: `người ta giải nghĩa “như đã nói ‘giấc mơ theo quan’ ở trên” niệm dân gian do đâu.`
  - teacher: `người ta giải_nghĩa “ như đã nói ‘ giấc mơ theo quan ’ ở trên ” niệm dân_gian do đâu .`
  - CunSeg : `người_ta giải_nghĩa “ như đã nói ‘ giấc mơ theo quan ’ ở trên ” niệm dân_gian do đâu .`
- **differ** - input: `có biết vì sao giọng “như đã nói ‘ông trầm xuống như luyến’ ở trên” tiếc đồng đội năm nào không.`
  - teacher: `có biết vì sao giọng “ như đã nói ‘ ông trầm xuống như luyến ’ ở trên ” tiếc đồng_đội năm nào không .`
  - CunSeg : `có biết vì_sao giọng “ như đã nói ‘ ông trầm xuống như luyến ’ ở trên ” tiếc đồng_đội năm nào không .`

### codeswitch - F1 0.9958, sentences with every word right 0.948

- **match** - input: `cún kiểm tra thư workshop mục hoa và báo lại là mọi việc đã đúng.`
  - teacher: `cún kiểm_tra thư workshop mục hoa và báo lại là mọi việc đã đúng .`
  - CunSeg : `cún kiểm_tra thư workshop mục hoa và báo lại là mọi việc đã đúng .`
- **match** - input: `bạn xem vị trí Blockchain cửa hàng và cách bày hàng trước vì đâu.`
  - teacher: `bạn xem vị_trí Blockchain cửa_hàng và cách bày hàng trước vì đâu .`
  - CunSeg : `bạn xem vị_trí Blockchain cửa_hàng và cách bày hàng trước vì đâu .`
- **differ** - input: `người ta giải nghĩa Feedback giấc mơ theo quan niệm dân gian do đâu.`
  - teacher: `người ta giải_nghĩa Feedback giấc mơ theo quan_niệm dân_gian do đâu .`
  - CunSeg : `người_ta giải_nghĩa Feedback giấc mơ theo quan_niệm dân_gian do đâu .`
- **differ** - input: `có biết vì sao giọng deep learning ông trầm xuống như luyến tiếc đồng đội năm nào không.`
  - teacher: `có biết vì sao giọng deep learning ông trầm xuống như luyến_tiếc đồng_đội năm nào không .`
  - CunSeg : `có biết vì_sao giọng deep learning ông trầm xuống như luyến_tiếc đồng_đội năm nào không .`

### punct_storm - F1 0.9966, sentences with every word right 0.948

- **match** - input: `cún kiểm tra thư… khoan đã — mục hoa và báo lại?! là mọi việc đã đúng:`
  - teacher: `cún kiểm_tra thư … khoan đã — mục hoa và báo lại ? ! là mọi việc đã đúng :`
  - CunSeg : `cún kiểm_tra thư … khoan đã — mục hoa và báo lại ? ! là mọi việc đã đúng :`
- **match** - input: `bạn xem vị trí… khoan đã — cửa hàng và cách?! bày hàng trước vì đâu:`
  - teacher: `bạn xem vị_trí … khoan đã — cửa_hàng và cách ? ! bày hàng trước vì đâu :`
  - CunSeg : `bạn xem vị_trí … khoan đã — cửa_hàng và cách ? ! bày hàng trước vì đâu :`
- **differ** - input: `người ta giải nghĩa… khoan đã — giấc mơ theo quan?! niệm dân gian do đâu:`
  - teacher: `người ta giải_nghĩa … khoan đã — giấc mơ theo quan ? ! niệm dân_gian do đâu :`
  - CunSeg : `người_ta giải_nghĩa … khoan đã — giấc mơ theo quan ? ! niệm dân_gian do đâu :`
- **differ** - input: `có biết vì sao giọng… khoan đã — ông trầm xuống như luyến?! tiếc đồng đội năm nào không:`
  - teacher: `có biết vì sao giọng … khoan đã — ông trầm xuống như luyến ? ! tiếc đồng_đội năm nào không :`
  - CunSeg : `có biết vì_sao giọng … khoan đã — ông trầm xuống như luyến ? ! tiếc đồng_đội năm nào không :`

### numbers - F1 0.9987, sentences with every word right 0.970

- **match** - input: `Theo báo cáo ngày 19/2/1992, chi phí tăng 12,5% lên 89000 đồng, tương đương 3/4 ngân sách, trong khi thời gian`
  - teacher: `Theo báo_cáo ngày 19/2/1992 , chi_phí tăng 12,5% lên 89000 đồng , tương_đương 3/4 ngân_sách , trong khi thời_g`
  - CunSeg : `Theo báo_cáo ngày 19/2/1992 , chi_phí tăng 12,5% lên 89000 đồng , tương_đương 3/4 ngân_sách , trong khi thời_g`
- **match** - input: `Theo báo cáo ngày 3/9/2005, chi phí tăng 12,5% lên 417000 đồng, tương đương 3/4 ngân sách, trong khi thời gian`
  - teacher: `Theo báo_cáo ngày 3/9/2005 , chi_phí tăng 12,5% lên 417000 đồng , tương_đương 3/4 ngân_sách , trong khi thời_g`
  - CunSeg : `Theo báo_cáo ngày 3/9/2005 , chi_phí tăng 12,5% lên 417000 đồng , tương_đương 3/4 ngân_sách , trong khi thời_g`
- **differ** - input: `Theo báo cáo ngày 7/7/2000, chi phí tăng 12,5% lên 751000 đồng, tương đương 3/4 ngân sách, trong khi thời gian`
  - teacher: `Theo báo_cáo ngày 7/7/2000 , chi_phí tăng 12,5% lên 751000 đồng , tương_đương 3/4 ngân_sách , trong khi thời_g`
  - CunSeg : `Theo báo_cáo ngày 7/7/2000 , chi_phí tăng 12,5% lên 751000 đồng , tương_đương 3/4 ngân_sách , trong khi thời_g`
- **differ** - input: `Theo báo cáo ngày 13/5/2024, chi phí tăng 12,5% lên 204000 đồng, tương đương 3/4 ngân sách, trong khi thời gia`
  - teacher: `Theo báo_cáo ngày 13/5/2024 , chi_phí tăng 12,5% lên 204000 đồng , tương_đương 3/4 ngân_sách , trong khi thời_`
  - CunSeg : `Theo báo_cáo ngày 13/5/2024 , chi_phí tăng 12,5% lên 204000 đồng , tương_đương 3/4 ngân_sách , trong khi thời_`

### abbrev_list - F1 0.9900, sentences with every word right 0.850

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

### chat_teencode - F1 0.6953, sentences with every word right 0.110

- **match** - input: `khi dung ray sang gao moc , lop bot vun roi xuong day co nhieu hon va mui chua nang hon gao sach nhieu lan .`
  - teacher: `khi dung ray sang gao moc , lop bot vun roi xuong day co nhieu hon va mui chua nang hon gao sach nhieu lan .`
  - CunSeg : `khi dung ray sang gao moc , lop bot vun roi xuong day co nhieu hon va mui chua nang hon gao sach nhieu lan .`
- **match** - input: `hoac viec dung chao chong dinh day se giup nhiet toa deu , tao lop vo gion vang dep hon cho mon thit nuong cua`
  - teacher: `hoac viec dung chao chong dinh day se giup nhiet toa deu , tao lop vo gion vang dep hon cho mon thit nuong cua`
  - CunSeg : `hoac viec dung chao chong dinh day se giup nhiet toa deu , tao lop vo gion vang dep hon cho mon thit nuong cua`
- **differ** - input: `nguoi tre nen nho rang khi loi dan ay kho thuc hien , cach tra loi vua lich su vua khong hua suong moi la lua `
  - teacher: `nguoi tre nen nho rang khi loi dan ay kho thuc hien , cach tra loi vua lich su vua khong hua suong moi la lua `
  - CunSeg : `nguoi tre nen nho rang khi loi dan ay kho thuc_hien , cach tra_loi vua lich_su vua khong hua suong moi la lua_`
- **differ** - input: `neu muon mang gion va ngot tu nhien ma khong can dung nuoc duong thi nen xu ly the nao khi so che nhi .`
  - teacher: `neu muon mang gion va ngot tu nhien ma khong can dung nuoc duong thi nen xu ly the nao khi so che nhi .`
  - CunSeg : `neu muon mang gion va ngot tu_nhien ma khong can dung nuoc duong thi nen xu_ly the_nao khi so_che_nhi .`

### url_email - F1 0.9319, sentences with every word right 0.000

- **differ** - input: `bạn ướp muối rồi gói thịt lợn trong lá cho lên men  Liên hệ: nguyenvan.a+b@cong-ty.vn, xem https://example.com`
  - teacher: `bạn ướp muối rồi gói thịt lợn trong lá cho lên_men Liên_hệ : nguyenvan.a+b@cong-ty.vn , xem https://example.co`
  - CunSeg : `bạn ướp muối rồi gói thịt lợn trong lá cho lên_men Liên_hệ : nguyenvan.a+b@cong-ty.vn , xem https://example.co`
- **differ** - input: `vô cảm sâu hơn , không có cảm xúc thật bên trong , thậm chí không thấy đồng cảm với người thân , tai nạn hay b`
  - teacher: `vô_cảm sâu hơn , không có cảm_xúc thật bên trong , thậm_chí không thấy đồng_cảm với người_thân , tai_nạn hay b`
  - CunSeg : `vô_cảm sâu hơn , không có cảm_xúc thật bên trong , thậm_chí không thấy đồng_cảm với người_thân , tai_nạn hay b`

### emoji_social - F1 0.9961, sentences with every word right 0.933

- **match** - input: `việc quan sát màu sắc lá và độ cứng của cành giúp người nông dân dự đoán chính xác thời điểm khai hoa sắp diễn`
  - teacher: `việc quan_sát màu_sắc lá và độ cứng của cành giúp người nông_dân dự_đoán chính_xác thời_điểm khai_hoa sắp diễn`
  - CunSeg : `việc quan_sát màu_sắc lá và độ cứng của cành giúp người nông_dân dự_đoán chính_xác thời_điểm khai_hoa sắp diễn`
- **match** - input: `hộp thư nên đổi mật khẩu bao lâu một lần ? 😀👍 được không cả nhà ơi?? #hanoi 🔥🔥`
  - teacher: `hộp_thư nên đổi mật_khẩu bao_lâu một lần ? 😀👍 được không cả nhà ơi ? ? # hanoi 🔥🔥`
  - CunSeg : `hộp_thư nên đổi mật_khẩu bao_lâu một lần ? 😀👍 được không cả nhà ơi ? ? # hanoi 🔥🔥`
- **differ** - input: `vì sao đồng đội sát cánh trong từng trận đấu ? 😀👍 được không cả nhà ơi?? #hanoi 🔥🔥`
  - teacher: `vì sao đồng_đội sát_cánh trong từng trận đấu ? 😀👍 được không cả nhà ơi ? ? # hanoi 🔥🔥`
  - CunSeg : `vì_sao đồng_đội sát_cánh trong từng trận đấu ? 😀👍 được không cả nhà ơi ? ? # hanoi 🔥🔥`
- **differ** - input: `vì sao không nên dùng thuốc khi chưa cần ? 😀👍 được không cả nhà ơi?? #hanoi 🔥🔥`
  - teacher: `vì sao không nên dùng thuốc khi chưa cần ? 😀👍 được không cả nhà ơi ? ? # hanoi 🔥🔥`
  - CunSeg : `vì_sao không nên dùng thuốc khi chưa cần ? 😀👍 được không cả nhà ơi ? ? # hanoi 🔥🔥`

### numbers_as_words - F1 0.9987, sentences with every word right 0.973

- **match** - input: `Năm hai nghìn không trăm hai mươi sáu, ngày mười lăm tháng ba, giá trị hợp đồng là ba trăm hai mươi lăm triệu `
  - teacher: `Năm hai nghìn không trăm hai_mươi sáu , ngày mười_lăm tháng ba , giá_trị hợp_đồng là ba trăm hai_mươi lăm triệ`
  - CunSeg : `Năm hai nghìn không trăm hai_mươi sáu , ngày mười_lăm tháng ba , giá_trị hợp_đồng là ba trăm hai_mươi lăm triệ`
- **match** - input: `Năm hai nghìn không trăm hai mươi sáu, ngày mười lăm tháng ba, giá trị hợp đồng là ba trăm hai mươi lăm triệu `
  - teacher: `Năm hai nghìn không trăm hai_mươi sáu , ngày mười_lăm tháng ba , giá_trị hợp_đồng là ba trăm hai_mươi lăm triệ`
  - CunSeg : `Năm hai nghìn không trăm hai_mươi sáu , ngày mười_lăm tháng ba , giá_trị hợp_đồng là ba trăm hai_mươi lăm triệ`
- **differ** - input: `Năm hai nghìn không trăm hai mươi sáu, ngày mười lăm tháng ba, giá trị hợp đồng là ba trăm hai mươi lăm triệu `
  - teacher: `Năm hai nghìn không trăm hai_mươi sáu , ngày mười_lăm tháng ba , giá_trị hợp_đồng là ba trăm hai_mươi lăm triệ`
  - CunSeg : `Năm hai nghìn không trăm hai_mươi sáu , ngày mười_lăm tháng ba , giá_trị hợp_đồng là ba trăm hai_mươi lăm triệ`
- **differ** - input: `Năm hai nghìn không trăm hai mươi sáu, ngày mười lăm tháng ba, giá trị hợp đồng là ba trăm hai mươi lăm triệu `
  - teacher: `Năm hai nghìn không trăm hai_mươi sáu , ngày mười_lăm tháng ba , giá_trị hợp_đồng là ba trăm hai_mươi lăm triệ`
  - CunSeg : `Năm hai nghìn không trăm hai_mươi sáu , ngày mười_lăm tháng ba , giá_trị hợp_đồng là ba trăm hai_mươi lăm triệ`

### markdown_code - F1 0.8929, sentences with every word right 0.000

- **differ** - input: `## Cún kiểm
- **quan trọng**: cún kiểm tra thư mục hoa và báo lại là mọi việc đã đúng . `inline_code_x = 42` v`
  - teacher: `# # Cún kiểm - * * quan_trọng * * : cún kiểm_tra thư_mục hoa và báo lại là mọi việc đã đúng . `inline _ code _`
  - CunSeg : `# # Cún kiểm - * * quan_trọng * * : cún kiểm_tra thư_mục hoa và báo lại là mọi việc đã đúng . ` inline_code_x `
- **differ** - input: `## Nếu mình
- **quan trọng**: nếu mình buộc phải quấn chặt để chống gió thì có cách nào vừa đảm bảo an toàn ch`
  - teacher: `# # Nếu mình - * * quan_trọng * * : nếu mình buộc phải quấn chặt để chống gió thì có cách nào vừa đảm_bảo an_t`
  - CunSeg : `# # Nếu mình - * * quan_trọng * * : nếu mình buộc phải quấn chặt để chống gió thì có cách nào vừa đảm_bảo an_t`

### legal_citation - F1 0.9897, sentences with every word right 0.816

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

### address_phone - F1 0.9962, sentences with every word right 0.920

- **match** - input: `Địa chỉ: số 138 đường Bà có, phường 20, quận 4, TP. Hồ Chí Minh; điện thoại (028) 3425-2221. bà có phải làm hợ`
  - teacher: `Địa_chỉ : số 138 đường Bà có , phường 20 , quận 4 , TP. Hồ_Chí_Minh ; điện_thoại ( 028 ) 3425-2221 . bà có phả`
  - CunSeg : `Địa_chỉ : số 138 đường Bà có , phường 20 , quận 4 , TP. Hồ_Chí_Minh ; điện_thoại ( 028 ) 3425-2221 . bà có phả`
- **match** - input: `Địa chỉ: số 12 đường Nắng đẹp, phường 7, quận 1, TP. Hồ Chí Minh; điện thoại (028) 3361-4585. nắng đẹp còn dịu`
  - teacher: `Địa_chỉ : số 12 đường Nắng đẹp , phường 7 , quận 1 , TP. Hồ_Chí_Minh ; điện_thoại ( 028 ) 3361-4585 . nắng đẹp`
  - CunSeg : `Địa_chỉ : số 12 đường Nắng đẹp , phường 7 , quận 1 , TP. Hồ_Chí_Minh ; điện_thoại ( 028 ) 3361-4585 . nắng đẹp`
- **differ** - input: `Địa chỉ: số 208 đường Bệnh tâm, phường 14, quận 10, TP. Hồ Chí Minh; điện thoại (028) 3538-8973. bệnh tâm thần`
  - teacher: `Địa_chỉ : số 208 đường Bệnh tâm , phường 14 , quận 10 , TP. Hồ_Chí_Minh ; điện_thoại ( 028 ) 3538-8973 . bệnh_`
  - CunSeg : `Địa_chỉ : số 208 đường Bệnh_tâm , phường 14 , quận 10 , TP. Hồ_Chí_Minh ; điện_thoại ( 028 ) 3538-8973 . bệnh_`
- **differ** - input: `Địa chỉ: số 108 đường Bớt việc, phường 12, quận 9, TP. Hồ Chí Minh; điện thoại (028) 3555-7037. bớt việc thì ư`
  - teacher: `Địa_chỉ : số 108 đường Bớt việc , phường 12 , quận 9 , TP. Hồ_Chí_Minh ; điện_thoại ( 028 ) 3555-7037 . bớt vi`
  - CunSeg : `Địa_chỉ : số 108 đường Bớt việc , phường 12 , quận 9 , TP. Hồ_Chí_Minh ; điện_thoại ( 028 ) 3555-7037 . bớt vi`

### mixed_script - F1 0.9991, sentences with every word right 0.980

- **match** - input: `bạn cứ hỏi lại cho chắc , cách dùng đúng là không đoán nghĩa . (tiếng Nhật: 日本語, Hàn: 한국어, Hy Lạp: ω, Ả Rập: ا`
  - teacher: `bạn cứ hỏi lại cho chắc , cách dùng đúng là không đoán nghĩa . ( tiếng Nhật : 日本語 , Hàn : 한국어 , Hy_Lạp : ω , Ả`
  - CunSeg : `bạn cứ hỏi lại cho chắc , cách dùng đúng là không đoán nghĩa . ( tiếng Nhật : 日本語 , Hàn : 한국어 , Hy_Lạp : ω , Ả`
- **match** - input: `sau khi thu hồi quyền hiển thị và trợ năng , cách theo dõi ứng dụng lạ gồm bỏ túi vài lần , mở cài đặt , xem ứ`
  - teacher: `sau khi thu_hồi quyền hiển_thị và trợ năng , cách theo_dõi ứng_dụng lạ gồm bỏ_túi vài lần , mở cài_đặt , xem ứ`
  - CunSeg : `sau khi thu_hồi quyền hiển_thị và trợ năng , cách theo_dõi ứng_dụng lạ gồm bỏ_túi vài lần , mở cài_đặt , xem ứ`
- **differ** - input: `có biết vì sao giọng ông trầm xuống như luyến tiếc đồng đội năm nào không ? (tiếng Nhật: 日本語, Hàn: 한국어, Hy Lạp`
  - teacher: `có biết vì sao giọng ông trầm xuống như luyến_tiếc đồng_đội năm nào không ? ( tiếng Nhật : 日本語 , Hàn : 한국어 , H`
  - CunSeg : `có biết vì_sao giọng ông trầm xuống như luyến_tiếc đồng_đội năm nào không ? ( tiếng Nhật : 日本語 , Hàn : 한국어 , H`

### all_caps_title - F1 0.9898, sentences with every word right 0.893

- **match** - input: `CÚN KIỂM TRA THƯ MỤC HOA VÀ BÁO LẠI LÀ MỌI VIỆC ĐÃ ĐÚNG .`
  - teacher: `CÚN KIỂM_TRA THƯ_MỤC HOA VÀ BÁO LẠI LÀ MỌI VIỆC ĐÃ ĐÚNG .`
  - CunSeg : `CÚN KIỂM_TRA THƯ_MỤC HOA VÀ BÁO LẠI LÀ MỌI VIỆC ĐÃ ĐÚNG .`
- **match** - input: `BẠN XEM VỊ TRÍ CỬA HÀNG VÀ CÁCH BÀY HÀNG TRƯỚC VÌ ĐÂU ?`
  - teacher: `BẠN XEM VỊ_TRÍ CỬA_HÀNG VÀ CÁCH BÀY HÀNG TRƯỚC VÌ ĐÂU ?`
  - CunSeg : `BẠN XEM VỊ_TRÍ CỬA_HÀNG VÀ CÁCH BÀY HÀNG TRƯỚC VÌ ĐÂU ?`
- **differ** - input: `CÂU HỎI NÀY YÊU CẦU SO SÁNH HAI TÌNH HUỐNG CHÀO HỎI KHÁC NHAU TRONG PHẠM VI KIẾN THỨC VĂN HÓA CƠ BẢN .`
  - teacher: `CÂU HỎI NÀY YÊU_CẦU SO_SÁNH HAI TÌNH_HUỐNG CHÀO_HỎI KHÁC NHAU TRONG PHẠM_VI KIẾN_THỨC VĂN HÓA CƠ_BẢN .`
  - CunSeg : `CÂU HỎI NÀY YÊU_CẦU SO_SÁNH HAI TÌNH_HUỐNG CHÀO_HỎI KHÁC NHAU TRONG PHẠM_VI KIẾN_THỨC VĂN_HÓA CƠ_BẢN .`
- **differ** - input: `KHI TÂM HỒN ĐƯỢC GIẢI TỎA , CON NGƯỜI SẼ DỄ DÀNG ĐÓN NHẬN NHỮNG CƠ HỘI TỐT MÀ CUỘC ĐỜI SẮP MANG LẠI .`
  - teacher: `KHI TÂM_HỒN ĐƯỢC GIẢI TỎA , CON_NGƯỜI SẼ DỄ_DÀNG ĐÓN_NHẬN NHỮNG CƠ_HỘI TỐT MÀ CUỘC_ĐỜI SẮP MANG LẠI .`
  - CunSeg : `KHI TÂM_HỒN ĐƯỢC GIẢI_TỎA , CON_NGƯỜI SẼ DỄ_DÀNG ĐÓN_NHẬN NHỮNG CƠ_HỘI TỐT MÀ CUỘC_ĐỜI SẮP MANG LẠI .`

### nfd_input - F1 0.9964, sentences with every word right 0.960

- **match** - input: `vào mùng một , ông bà thường chuẩn bị bánh tét để cúng ông bà .`
  - teacher: `vào mùng một , ông_bà thường chuẩn_bị bánh_tét để cúng ông_bà .`
  - CunSeg : `vào mùng một , ông_bà thường chuẩn_bị bánh_tét để cúng ông_bà .`
- **match** - input: `lễ động thổ là dịp chủ nhà nhặt rác cùng nhau .`
  - teacher: `lễ động_thổ là dịp chủ nhà nhặt rác cùng nhau .`
  - CunSeg : `lễ động_thổ là dịp chủ nhà nhặt rác cùng nhau .`
- **differ** - input: `một phần thưởng hoa bao gồm tiền mặt cùng với các giải thưởng khác như vàng hoặc bạc tùy thuộc vào thành tích `
  - teacher: `một phần_thưởng hoa bao_gồm tiền_mặt cùng với các giải_thưởng khác như vàng hoặc bạc tuỳ_thuộc vào thành_tích `
  - CunSeg : `một phần_thưởng_hoa bao_gồm tiền_mặt cùng với các giải_thưởng khác như vàng hoặc bạc tùy_thuộc vào thành_tích `
- **differ** - input: `quy phạm luật quốc tế hình thành theo hai con đường qua thỏa thuận , tiền thân của điều ước quốc tế , và qua t`
  - teacher: `quy_phạm luật_quốc_tế hình_thành theo hai con đường qua thoả_thuận , tiền_thân của điều_ước quốc_tế , và qua t`
  - CunSeg : `quy_phạm_luật_quốc_tế hình_thành theo hai con đường qua thỏa_thuận , tiền_thân của điều_ước quốc_tế , và qua t`

### no_space_punct - F1 0.9959, sentences with every word right 0.950

- **match** - input: `còn dư thì bảo quản ở đâu ?`
  - teacher: `còn dư thì bảo_quản ở đâu ?`
  - CunSeg : `còn dư thì bảo_quản ở đâu ?`
- **match** - input: `chất giúp bảo vệ gan khỏi các tổn thương do rượu bia hoặc độc tố môi trường gây ra thông qua cơ chế trung hòa `
  - teacher: `chất giúp bảo_vệ gan khỏi các tổn_thương do rượu_bia hoặc độc_tố môi_trường gây ra thông_qua cơ_chế trung_hoà `
  - CunSeg : `chất giúp bảo_vệ gan khỏi các tổn_thương do rượu_bia hoặc độc_tố môi_trường gây ra thông_qua cơ_chế trung_hòa `
- **differ** - input: `vì sao ông lão tu khổ hạnh ở hang núi mấy chục năm thế ?`
  - teacher: `vì sao ông lão tu khổ_hạnh ở hang núi mấy chục năm thế ?`
  - CunSeg : `vì_sao ông lão tu khổ_hạnh ở hang núi mấy chục năm thế ?`
- **differ** - input: `thời tiết ở tỉnh điện biên ảnh hưởng đến mùa màng thế nào ?`
  - teacher: `thời_tiết ở tỉnh điện_biên ảnh_hưởng đến mùa_màng thế_nào ?`
  - CunSeg : `thời_tiết ở tỉnh điện_biên_ảnh_hưởng đến mùa_màng thế_nào ?`

### random_case - F1 0.7896, sentences with every word right 0.150

- **match** - input: `nẾU mìNH cHỈ Có BỐN GIờ tHÌ saO ?`
  - teacher: `nẾU mìNH cHỈ Có BỐN GIờ tHÌ saO ?`
  - CunSeg : `nẾU mìNH cHỈ Có BỐN GIờ tHÌ saO ?`
- **match** - input: `Vì TỈnh ĐỒnG naI Có cảNG lớN , đó Là lý dO .`
  - teacher: `Vì TỈnh ĐỒnG_naI Có cảNG lớN , đó Là lý_dO .`
  - CunSeg : `Vì TỈnh ĐỒnG_naI Có cảNG lớN , đó Là lý_dO .`
- **differ** - input: `CÚn CÓ THể giÚP MÌnh troNG mảNg SỨC Khỏe bẰNg CáCH cUNg Cấp tHônG tin Về CÁc loại tHỰC Phẩm gIÀu chẤT Xơ .`
  - teacher: `CÚn_CÓ_THể giÚP MÌnh troNG mảNg SỨC_Khoẻ bẰNg CáCH cUNg Cấp tHônG_tin Về CÁc loại tHỰC Phẩm gIÀu chẤT Xơ .`
  - CunSeg : `CÚn CÓ_THể giÚP MÌnh troNG mảNg SỨC_Khỏe bẰNg CáCH cUNg_Cấp tHônG_tin Về CÁc loại tHỰC_Phẩm gIÀu chẤT Xơ .`
- **differ** - input: `sự CHÚ ý của tôI KhI ở côNG ViÊn tHƯờnG hƯỚng vàO ánh SáNG cÙng TIẾNG chIM tRONg KhôNg GIan Ấy .`
  - teacher: `sự CHÚ_ý của tôI KhI ở côNG ViÊn tHƯờnG hƯỚng vàO ánh SáNG cÙng TIẾNG chIM tRONg KhôNg_GIan Ấy .`
  - CunSeg : `sự CHÚ_ý của tôI KhI ở côNG_ViÊn tHƯờnG hƯỚng vàO ánh_SáNG cÙng TIẾNG chIM tRONg KhôNg_GIan Ấy .`

### elongated_chat - F1 0.9615, sentences with every word right 0.580

- **match** - input: `việc quan sát màu sắc lá và độ cứng của cành giúp người nông dân dự đoán chính xác thời điểm khai hoa sắp diễn`
  - teacher: `việc quan_sát màu_sắc lá và độ cứng của cành giúp người nông_dân dự_đoán chính_xác thời_điểm khai_hoa sắp diễn`
  - CunSeg : `việc quan_sát màu_sắc lá và độ cứng của cành giúp người nông_dân dự_đoán chính_xác thời_điểm khai_hoa sắp diễn`
- **match** - input: `hộp thư nên đổi mật khẩu bao lâu mộttttt lần ?`
  - teacher: `hộp_thư nên đổi mật_khẩu bao_lâu mộttttt lần ?`
  - CunSeg : `hộp_thư nên đổi mật_khẩu bao_lâu mộttttt lần ?`
- **differ** - input: `máy tính cần ghi xong nội dunggggg xuống đĩa thì bản sao lưu mới giữ đủ phần mới nhất của giấy tờ .`
  - teacher: `máy_tính cần ghi xong nội dunggggg xuống đĩa thì bản_sao lưu mới giữ đủ phần mới nhất của giấy_tờ .`
  - CunSeg : `máy_tính cần ghi xong nội_dunggggg xuống đĩa thì bản_sao lưu mới giữ đủ phần mới nhất của giấy_tờ .`
- **differ** - input: `người lớnnnnn tuổi ăn bánh giầy nên ăn ít vì đâu ?`
  - teacher: `người lớnnnnn tuổi ăn bánh_giầy nên ăn ít vì đâu ?`
  - CunSeg : `người lớnnnnn_tuổi ăn bánh_giầy nên ăn ít vì đâu ?`

### line_broken - F1 0.9766, sentences with every word right 0.750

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
- **differ** - input: `khi tiễn khách qua cầu thang gỗ buổi
buổi sáng , người dân thái lai châu
châu thường nhắc nhở thêm điều
về việ`
  - teacher: `khi tiễn khách qua cầu_thang gỗ buổi buổi sáng , người_dân thái lai_châu châu thường nhắc_nhở thêm điều về việ`
  - CunSeg : `khi tiễn khách qua cầu_thang gỗ buổi buổi sáng , người_dân thái lai_châu_châu thường nhắc_nhở thêm điều về việ`

### dialogue_dash - F1 0.9983, sentences with every word right 0.960

- **match** - input: `- trong lĩnh vực môi trường , các nhà hoạt động thường viện dẫn báo cáo của tổ chức quốc tế để kêu gọi chính p`
  - teacher: `- trong lĩnh_vực môi_trường , các nhà hoạt_động thường viện_dẫn báo_cáo của tổ_chức quốc_tế để kêu_gọi chính_p`
  - CunSeg : `- trong lĩnh_vực môi_trường , các nhà hoạt_động thường viện_dẫn báo_cáo của tổ_chức quốc_tế để kêu_gọi chính_p`
- **match** - input: `- có một cái bàn rồi thêm năm cái bàn nữa thì được mấy cái bàn ?
- cún giải thích giúp mình một quy trình .`
  - teacher: `- có một cái bàn rồi thêm năm cái bàn nữa thì được mấy cái bàn ? - cún giải_thích giúp mình một quy_trình .`
  - CunSeg : `- có một cái bàn rồi thêm năm cái bàn nữa thì được mấy cái bàn ? - cún giải_thích giúp mình một quy_trình .`
- **differ** - input: `- vì sao cửa hàng ngày càng đông khách hơn ?
- vị chua chát từ quả khế chín giúp làm giảm bớt cảm giác ngán kh`
  - teacher: `- vì sao cửa_hàng ngày_càng đông khách hơn ? - vị chua_chát từ quả khế chín giúp làm giảm bớt cảm_giác ngán kh`
  - CunSeg : `- vì_sao cửa_hàng ngày_càng đông khách hơn ? - vị chua_chát từ quả khế chín giúp làm giảm bớt cảm_giác ngán kh`
- **differ** - input: `- vì sao gộp hai nhóm lại được hai mươi mốt quả trứng ?
- khen ngợi bằng hành động cụ thể sẽ khác thế nào so v`
  - teacher: `- vì sao gộp hai nhóm lại được hai_mươi mốt quả trứng ? - khen_ngợi bằng hành_động cụ_thể sẽ khác thế_nào so v`
  - CunSeg : `- vì_sao gộp hai nhóm lại được hai_mươi mốt quả trứng ? - khen_ngợi bằng hành_động cụ_thể sẽ khác thế_nào so v`

**Weakest groups:** extreme/title_every (0.4941), extreme/chat_teencode (0.6953), extreme/no_diacritics (0.6973), extreme/random_case (0.7896). At most two matching and two differing examples per group are shown, cut at 110 characters.
