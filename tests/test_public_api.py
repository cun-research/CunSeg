"""Public CunSeg tests: featurization contract (no model needed) +
shipped-model behavior (skipped until models/ is populated by a release)."""
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from cunseg.features import (
    Vocab,
    encode_batch,
    line_starts,
    model_view,
    split_syllables,
    split_syllables_with_offsets,
)
from cunseg.infer import _chunks, decode_spans, decode_words

PUBLIC = Path(__file__).resolve().parent.parent
HAS_MODEL = (PUBLIC / "models" / "cun-seg.onnx").exists()

def test_split_matches_contract():
    assert split_syllables("Học sinh đi học, bằng xe đạp.") == \
        ["Học", "sinh", "đi", "học", ",", "bằng", "xe", "đạp", "."]

def test_offsets_reconstruct_tokens():
    text = "Học sinh đi học, bằng xe đạp."
    triples = split_syllables_with_offsets(text)
    assert [s for s, _, _ in triples] == split_syllables(text)
    for syl, a, b in triples:
        assert text[a:b] == syl

def test_decode_forces_punct_boundaries():
    assert decode_words(["xe", "đạp", ".", "đi"], [0, 1, 1, 1]) == ["xe_đạp", ".", "đi"]

def test_encode_shapes_and_oov_bucket():
    v = Vocab.from_dict({"syll": {"học": 1, "sinh": 2}, "chars": {"h": 1},
                         "hash_buckets": 64, "max_chars": 16})
    syll, chars, cmask, feats, mask = encode_batch([["học", "chưa_thấy"]], v)
    assert syll.shape == (1, 2) and syll[0, 1] >= 3  # OOV -> hash bucket region
    assert mask[0, :, 0].tolist() == [1.0, 1.0]

@pytest.mark.skipif(not HAS_MODEL, reason="models/cun-seg.onnx not populated (release pending)")
def test_shipped_model_end_to_end():
    from cunseg import Segmenter
    seg = Segmenter(model_dir=PUBLIC / "models")
    try:
        words = seg.segment_words("Học sinh đi học bằng xe đạp.")
        assert [s for w in words for s in w.split("_")] == \
            split_syllables("Học sinh đi học bằng xe đạp.")
        assert words[-1] == "."
        spans = seg.segment_offsets("Học sinh đi học.")
        assert spans[0].text == words[0] and spans[0].start == 0
        info = seg.model_info()
        assert info["bytes"] > 0 and len(info["sha256"]) == 64
        assert seg.segment_batch(["xe đạp mới"])[0] == seg.segment("xe đạp mới")
    finally:
        seg.close()

@pytest.mark.skipif(not (PUBLIC / "tests" / "golden.json").exists(),
                    reason="golden.json generated at release time")
def test_golden_vectors():
    from cunseg import Segmenter
    seg = Segmenter(model_dir=PUBLIC / "models", mode="neural")
    seg_nat = Segmenter(model_dir=PUBLIC / "models", mode="native")
    try:
        cases = json.loads((PUBLIC / "tests" / "golden.json").read_text(encoding="utf-8"))
        for case in cases:
            assert [s for s, _, _ in split_syllables_with_offsets(case["text"])] == case["syllables"]
            assert seg.segment_words(case["text"]) == case["words"], case["text"]
            if "words_native" in case:
                assert seg_nat.segment_words(case["text"]) == case["words_native"], case["text"]
    finally:
        seg.close()
        seg_nat.close()


def test_explicit_missing_model_path_is_error_not_fallback(tmp_path):
    from cunseg import Segmenter
    with pytest.raises(FileNotFoundError):
        Segmenter(model_path=str(tmp_path / "nope.onnx"))


HAS_NATIVE = (PUBLIC / "models" / "cun-seg.bin").exists()

@pytest.mark.skipif(not HAS_NATIVE, reason="models/cun-seg.bin not populated (release pending)")
def test_native_mode_shipped_asset():
    from cunseg import Segmenter
    from cunseg.native import NativeRDR
    seg = Segmenter(model_dir=PUBLIC / "models", mode="native")
    try:
        assert seg.segment("Học sinh đi học bằng xe đạp.") == "Học_sinh đi học bằng xe_đạp ."
        text = "Học sinh đi học."
        spans = seg.segment_offsets(text)
        assert all(text[sp.start:sp.end].replace(" ", "_") == sp.text for sp in spans)
        assert seg.model_info()["mode"] == "native"
    finally:
        seg.close()
    nat = NativeRDR(PUBLIC / "models" / "cun-seg.bin")
    assert nat.segment("hà nội là thủ đô của việt nam") == "hà_nội là thủ_đô của việt_nam"


@pytest.mark.skipif(not HAS_NATIVE, reason="models/cun-seg.bin not populated (release pending)")
def test_native_nfd_input_same_as_nfc():
    import unicodedata
    from cunseg.native import NativeRDR
    nat = NativeRDR(PUBLIC / "models" / "cun-seg.bin")
    text = "Học sinh đi học bằng xe đạp ở Hà Nội."
    nfd = unicodedata.normalize("NFD", text)
    assert nat.segment(nfd) == nat.segment(text) == "Học_sinh đi học bằng xe_đạp ở Hà_Nội ."
    assert [sp.text for sp in nat.segment_offsets(nfd)] == [sp.text for sp in nat.segment_offsets(text)]


def test_van_hoa_regression_default_native():
    """Case người dùng báo: văn hóa (tiếng hiện đại) phải gộp như teacher.

    Mặc định (auto) dùng native khi có cun-seg.bin; neural thuần tuỳ phiên bản
    có thể tách — regression này chốt hành vi mặc định của bản phát hành.
    """
    if not HAS_NATIVE:
        pytest.skip("models/cun-seg.bin not populated (release pending)")
    from cunseg import Segmenter
    seg = Segmenter(model_dir=PUBLIC / "models")  # auto
    try:
        assert seg.segment("cuốn sách này viết về văn hóa dân tộc việt nam") == \
            "cuốn sách này viết về văn_hoá dân_tộc việt_nam"
        assert seg.segment("cuốn sách này viết về văn hoá dân tộc việt nam") == \
            "cuốn sách này viết về văn_hoá dân_tộc việt_nam"
    finally:
        seg.close()


def test_neural_van_hoa_boundary_and_normalize_surface():
    if not HAS_MODEL:
        pytest.skip("models/cun-seg.onnx not populated (release pending)")
    from cunseg import Segmenter
    seg = Segmenter(model_dir=PUBLIC / "models", mode="neural")
    try:
        # neural v3: biên đúng (gộp), bề mặt giữ nguyên như input
        assert seg.segment("cuốn sách này viết về văn hóa dân tộc việt nam") == \
            "cuốn sách này viết về văn_hóa dân_tộc việt_nam"
    finally:
        seg.close()
    seg2 = Segmenter(model_dir=PUBLIC / "models", mode="neural", normalize_surface=True)
    try:
        assert seg2.segment("cuốn sách này viết về văn hóa dân tộc việt nam") == \
            "cuốn sách này viết về văn_hoá dân_tộc việt_nam"
    finally:
        seg2.close()


def test_native_normalizer_variants_and_long_text():
    if not HAS_NATIVE:
        pytest.skip("models/cun-seg.bin not populated (release pending)")
    from cunseg import Segmenter
    seg = Segmenter(model_dir=PUBLIC / "models", mode="native")
    try:
        assert seg.segment("sức khỏe của người dân được cải thiện") == \
            "sức_khoẻ của người_dân được cải_thiện"
        assert seg.segment("hóa học là môn học khó") == "hoá_học là môn_học khó"
        long_text = " ".join(["học sinh đi học bằng xe đạp đến trường vào buổi sáng"] * 20)
        words = seg.segment_words(long_text)
        flat = [s for w in words for s in w.split("_")]
        assert flat == long_text.split()
        assert seg.segment("") == ""
        assert seg.segment("   ") == ""
    finally:
        seg.close()


@pytest.mark.skipif(not HAS_NATIVE, reason="models/cun-seg.bin not populated (release pending)")
def test_native_golden_conformance():
    """Native phải tái tạo đúng nhãn teacher (VnCoreNLP/RDR) trên toàn bộ
    golden — kể cả các ca lấy từ corpus CunLM thật (626k mẫu; bản prepare
    bằng native và bằng teacher cho file .bin giống hệt từng byte)."""
    from cunseg.native import NativeRDR
    nat = NativeRDR(PUBLIC / "models" / "cun-seg.bin")
    cases = json.loads((PUBLIC / "tests" / "golden.json").read_text(encoding="utf-8"))
    assert cases, "golden.json rỗng"
    for case in cases:
        # schema mới: words_native tường minh; schema cũ: words chính là native
        assert nat.segment_words(case["text"]) == case.get("words_native", case["words"]), case["text"]


@pytest.mark.skipif(not HAS_NATIVE, reason="models/cun-seg.bin not populated (release pending)")
def test_rust_core_golden_parity(tmp_path):
    """Rust core (bin/ Linux x86-64 đi kèm) phải khớp nhãn teacher trên cùng
    golden — một asset, hai engine, cùng kết quả."""
    import subprocess
    import sys as _sys
    binary = PUBLIC / "native-core" / "bin" / "cun-seg-linux-x86_64"
    if not _sys.platform.startswith("linux") or not binary.exists():
        pytest.skip("Rust core binary đi kèm chỉ có bản Linux x86-64")
    cases = json.loads((PUBLIC / "tests" / "golden.json").read_text(encoding="utf-8"))
    inp, outp = tmp_path / "in.txt", tmp_path / "out.txt"
    cases = [c for c in cases if "\n" not in c["text"]]  # một dòng vào = một dòng ra
    inp.write_text("\n".join(c["text"] for c in cases) + "\n", encoding="utf-8")
    subprocess.run([str(binary), str(PUBLIC / "models" / "cun-seg.bin"),
                    str(inp), str(outp)], check=True, timeout=180)
    got = outp.read_text(encoding="utf-8").splitlines()
    assert got == [" ".join(c.get("words_native", c["words"])) for c in cases]


HAS_LITE = (PUBLIC / "models" / "cun-seg-lite.onnx").exists()
HAS_VOCAB_LITE = (PUBLIC / "models" / "vocab-lite.json").exists()

@pytest.mark.skipif(not (HAS_LITE and HAS_VOCAB_LITE), reason="lite profile chưa được đóng gói")
def test_lite_profile_uses_own_vocab():
    from cunseg import Segmenter
    text = "học sinh này đến từ trường đại học ở hà nội, hôm nay zxqwv đi học"
    seg = Segmenter(model_dir=PUBLIC / "models", mode="neural", profile="lite")
    try:
        words = seg.segment_words(text)
        assert [s for w in words for s in w.split("_")] == split_syllables(text)
        assert seg.model_info()["profile"] == "lite"
    finally:
        seg.close()
    # model_path trỏ thẳng file lite cũng phải tự tìm vocab-lite.json
    seg2 = Segmenter(model_path=PUBLIC / "models" / "cun-seg-lite.onnx", model_dir=PUBLIC / "models", mode="neural")
    try:
        assert seg2.segment_words(text) == words
    finally:
        seg2.close()

@pytest.mark.skipif(not (PUBLIC / "models" / "cun-seg-max.onnx").exists(), reason="max (fp32) chưa được đóng gói")
def test_fp32_profile_matches_int8_boundaries():
    from cunseg import Segmenter
    text = "cô ấy đang nghiên cứu văn hóa dân tộc ở trường đại học"
    a = Segmenter(model_dir=PUBLIC / "models", mode="neural", profile="balanced")
    b = Segmenter(model_dir=PUBLIC / "models", mode="neural", profile="max")
    try:
        wa, wb = a.segment_words(text), b.segment_words(text)
        # fp32 vs int8 có thể lệch tối đa ở ca biên hiếm; câu mẫu này phải khớp
        assert wa == wb, (wa, wb)
    finally:
        a.close(); b.close()
        del a, b

def test_unknown_profile_is_error():
    from cunseg import Segmenter
    with pytest.raises(ValueError):
        Segmenter(mode="neural", profile="gigantic")


@pytest.mark.skipif(not (PUBLIC / "models" / "cun-seg.onnx").exists(), reason="model chưa đóng gói")
def test_offsets_with_underscore_syllable():
    from cunseg import Segmenter
    text = "biến my_var là số nguyên"
    with Segmenter(model_dir=PUBLIC / "models", mode="neural") as s:
        spans = s.segment_offsets(text)
        assert spans and all(text[x.start:x.end].replace(" ", "_") == x.text for x in spans)
        assert any(x.text.endswith("my_var") or x.text == "my_var" for x in spans)


def test_split_keeps_percent_and_abbrev_dot_attached():
    from cunseg.features import split_syllables
    assert split_syllables("tăng 12,5%, lên") == ["tăng", "12,5%", ",", "lên"]
    assert split_syllables("TP. Hồ Chí Minh v.v. và 100%.") == ["TP.", "Hồ", "Chí", "Minh", "v.v.", "và", "100%", "."]
    assert split_syllables("**quan trọng**: `x` #tag C#") == ["**", "quan", "trọng", "**:", "`", "x", "`", "#", "tag", "C#"]
    assert decode_words(["TP.", "Hồ", "Chí"], [0, 1, 1]) == ["TP.", "Hồ_Chí"]  # sau dấu dính luôn là từ mới


def test_decode_marks_and_urls_are_never_joined():
    assert decode_words(["`", "make", "`"], [0, 1, 1]) == ["`", "make", "`"]
    assert decode_words(["**", "quan", "trọng", "**"], [0, 1, 1, 0]) == ["**", "quan_trọng", "**"]
    assert decode_words(["lớp", ")", "a"], [0, 1, 1]) == ["lớp", ")", "a"]
    assert decode_words(["xem", "https://a.vn", "nhé"], [0, 1, 1]) == ["xem", "https://a.vn", "nhé"]


@pytest.mark.parametrize("text, want", [
    # dấu dính giữa âm tiết
    ("đi,về nhớ;quên a--b chờ…rồi (a)b 5: 1,5 12:30 1–2", "đi , về nhớ ; quên a -- b chờ … rồi ( a ) b 5 : 1,5 12:30 1–2"),
    ("-chào -5 +84 cộng- **đậm**chữ", "- chào -5 +84 cộng - ** đậm * * chữ"),
    # dấu chấm hết câu, đánh số; giữ viết tắt, số, tên file
    ("đẹp.Mai 1.Mở ông.bà TP.HCM Mr.Vũ U.S.A 2.5 main.py bài.pdf", "đẹp . Mai 1 . Mở ông . bà TP.HCM Mr.Vũ U.S.A 2.5 main.py bài.pdf"),
    # gạch chéo
    ("và/hoặc TCP/IP 30%/năm km/h 24/7 A/B 15/2020/NĐ-CP 115/2015/nđ-cp", "và / hoặc TCP / IP 30% / năm km/h 24/7 A/B 15/2020/NĐ-CP 115/2015/nđ-cp"),
    # số dính đơn vị là một âm tiết
    ("50m2 5km/h 20.000đ 2tỷ 100km 1.200.000đ/tháng 50m2/người", "50m2 5km/h 20.000đ 2tỷ 100km 1.200.000đ/tháng 50m2 / người"),
    # giữ nguyên khối
    ("(https://a.vn/b_(c)?d=1). www.a.vn/x, a.b@c.com.vn; trần.văn@gmail.com, @ban.toi! github.com/a-b.", "( https://a.vn/b_(c)?d=1 ). www.a.vn/x , a.b@c.com.vn ; trần.văn@gmail.com , @ban.toi ! github.com/a-b ."),
    # emoji
    ("quá❤️❤️ ok👍🏻nha →đi", "quá ❤️❤️ ok 👍🏻 nha → đi"),
])
def test_split_glued_tokens(text, want):
    assert split_syllables(text) == want.split(" ")
    assert all(text[a:b] == s for s, a, b in split_syllables_with_offsets(text))


def test_model_view_lowercases_text_without_case_signal():
    title = "Hướng Dẫn Nấu Ăn Cho Người Mới".split()
    for sylls in (title, "hÔm nAy tRời đẹp".split(), "HÔM NAY TRỜI ĐẸP".split()):
        assert model_view(sylls) == [s.lower() for s in sylls]
    for sylls in ("Ông Nguyễn Văn Nam và bà Lan".split(), "UBND TP HCM".split(), title[:4],
                  "Tôi dịch 中文 日本語 한국어 cho Nam".split()):
        assert model_view(sylls) == sylls


def test_lookup_ignores_zero_width_and_elongation():
    v = Vocab.from_dict({"syll": {"quá": 1, "chào": 2}, "chars": {"q": 1}, "hash_buckets": 64, "max_chars": 16})
    assert v.encode_one("ch\u200bào\ufeff") == v.encode_one("chào")
    assert [v.encode_one(s)[0] for s in ("quáaaa", "Quááá", "quá")] == [1, 1, 1]
    assert v.encode_one("quáa")[0] > 2 and v.encode_one("zzzz")[0] > 2  # không có dạng gọn trong vocab: giữ nguyên


@pytest.mark.skipif(not HAS_MODEL, reason="models/cun-seg.onnx not populated (release pending)")
def test_fixture_matches_reference():
    """examples/fixture.json cũ hơn models/ hoặc src/ thì chạy lại examples/make_fixture.py."""
    from cunseg import Segmenter
    sys.path.insert(0, str(PUBLIC / "examples"))
    import make_fixture
    fx = json.loads(make_fixture.FIXTURE.read_text(encoding="utf-8"))
    with Segmenter(model_path=PUBLIC / make_fixture.MODEL, mode="neural") as seg:
        assert make_fixture.fixture(seg, make_fixture.TEXTS) == fx


def test_output_step_splits_marks_with_spans():
    text = "(học sinh… nói: 'chờ' ...), my_var? ❤️ – ×2 ____ a....!"
    triples = split_syllables_with_offsets(text)
    spans = decode_spans(triples, [0, 0, 1] + [0] * (len(triples) - 3))
    assert [w for w, _, _ in spans] == [
        "(", "học_sinh", "…", "nói", ":", "'", "chờ", "'", "...", ")", ",", "my_var", "?", "❤️", "–",
        "×2", "_", "_", "_", "_", "a", "....", "!"]
    assert all(text[a:b].replace(" ", "_") == w for w, a, b in spans)
    # từ ghép từ hai âm tiết toàn dấu: '_' nối không thành từ
    assert [w for w, _, _ in decode_spans([("`", 0, 1), (")", 1, 2)], [0, 1])] == ["`", ")"]


def test_newline_is_hard_boundary_unless_lowercase_follows():
    text = "Hà Nội\n\nHôm nay đẹp\r\ntrời\n2020"
    triples = split_syllables_with_offsets(text)
    assert line_starts(text, triples) == {2, 6}
    assert line_starts("Hà Nội là", split_syllables_with_offsets("Hà Nội là")) == set()
    assert _chunks([s for s, _, _ in triples], breaks={2, 6}) == \
        [["Hà", "Nội"], ["Hôm", "nay", "đẹp", "trời"], ["2020"]]


@pytest.mark.skipif(not HAS_MODEL, reason="models/cun-seg.onnx not populated (release pending)")
def test_neural_lines_batch_threads_and_normalized_offsets():
    from cunseg import Segmenter
    lines = ["Trường THCS Hùng Vương", "Trường Tiểu học Kim Đồng"]
    texts = ["", "Học sinh đi học…", "\n".join(lines), "xe đạp mới\nsách giáo khoa", " \n ", "Hòa bình (thủy lợi)."] * 3
    with Segmenter(model_dir=PUBLIC / "models", mode="neural") as s:
        assert s._sess.get_session_options().intra_op_num_threads == 1
        assert s.segment(texts[2]) == " ".join(s.segment(x) for x in lines)
        assert s.segment_batch(texts) == s.segment_batch(iter(texts)) == [s.segment(t) for t in texts]
    with Segmenter(model_dir=PUBLIC / "models", mode="neural", normalize_surface=True) as s:
        spans = s.segment_offsets("hòa bình khỏe mạnh")
        assert [x.text for x in spans] == s.segment_words("hòa bình khỏe mạnh") == ["hoà_bình", "khoẻ_mạnh"]
        assert [(x.start, x.end) for x in spans] == [(0, 8), (9, 18)]


@pytest.mark.skipif(not HAS_NATIVE, reason="models/cun-seg.bin not populated (release pending)")
def test_native_offsets_mixed_tone_placement_and_unicode_spaces():
    from cunseg.infer import _teacher_normalized
    from cunseg.native import NativeRDR
    nat = NativeRDR(PUBLIC / "models" / "cun-seg.bin")
    text = "Nền văn hóa Việt rất đẹp. Bảo tàng văn hoá mở cửa,\nngười khoẻ và người khỏe."
    spans = nat.segment_offsets(text)
    assert [_teacher_normalized(text[s.start:s.end].replace(" ", "_")) for s in spans] == [s.text for s in spans]
    assert [text[s.start:s.end] for s in spans if s.text == "văn_hoá"] == ["văn hóa", "văn hoá"]
    # tokenizer cắt giữa cặp 'óa'; 'xóm' phía sau không được kéo span đi
    text = "Bị xóa@user, ở xóm."
    assert [text[s.start:s.end] for s in nat.segment_offsets(text)] == ["Bị", "xó", "a@user", ",", "ở", "xóm", "."]
    # khoảng trắng Unicode = ' ', offset không đổi
    plain = "Hà Nội là thủ đô"
    for sp in "\u00a0\u3000\u2028\u202f":
        assert nat.segment_words(plain.replace(" ", sp)) == ["Hà_Nội", "là", "thủ_đô"]
        assert nat.segment_offsets(plain.replace(" ", sp)) == nat.segment_offsets(plain)


@pytest.mark.skipif(not HAS_NATIVE, reason="models/cun-seg.bin not populated (release pending)")
def test_native_tokenizer_order_is_the_java_one():
    from cunseg.native import NativeRDR
    nat = NativeRDR(PUBLIC / "models" / "cun-seg.bin")
    # đầu ra của Tokenizer bản Java; duyệt bằng set thì kết quả đổi theo PYTHONHASHSEED
    for text, tokens in {"7.000km2": "7.000 km2", "300km/s": "300k m/s", "PGS.TS.BS": "P GS.TS . BS",
                         "T.O.P.U.S.A": "T.O.P. U.S.A"}.items():
        assert nat.tokenize(text) == tokens.split(" ")


def test_token_of_zero_width_characters_does_not_change_its_neighbours():
    from cunseg import Segmenter
    with Segmenter(model_dir=PUBLIC / "models", mode="neural") as seg:
        plain = seg.segment_words("hà nội là thủ đô của việt nam")
        assert seg.segment_words("\ufeff hà nội là thủ đô của việt nam")[1:] == plain
