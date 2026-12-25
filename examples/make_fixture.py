"""Write the data of the parity checks in examples/{node,rust,csharp,java}: for each text the syllables, the exact
model inputs, the raw argmax and the final words of the Python reference. Run both commands after any change in
models/ or src/cunseg/.

  python examples/make_fixture.py            # examples/fixture.json
  python examples/make_fixture.py --golden   # tests/golden.json: new expected values for the texts it holds
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "src"))

from cunseg.features import encode_batch, line_starts, model_view, nfc, split_syllables_with_offsets  # noqa: E402
from cunseg.infer import Segmenter, _chunks  # noqa: E402

FIXTURE, GOLDEN = ROOT / "examples" / "fixture.json", ROOT / "tests" / "golden.json"
MODEL = "models/cun-seg.onnx"
INPUTS = ("syll_ids", "char_ids", "char_mask", "feats", "mask")
TEXTS = ["Học sinh đi học bằng xe đạp ở Hà Nội.",
         "Theo báo cáo, doanh thu tăng 12,5% tại TP. Hồ Chí Minh.",
         "**quan trọng**: kubernetes và docker là hai công cụ phổ biến",
         # marks between syllables
         "trời đẹp.Mai đi chơi,về muộn;nhớ nhé!cảm ơn…rồi \"chào\"bạn (ví dụ)khác a--b giờ:phút 12:30 a—b 1–2",
         "1.Mở bài 2.Thân bài ở TP.HCM, Mr.Vũ, U.S.A, v.v... ông.bà",
         "đậm**chữ** x=1 <b>đậm</b> -chào +84 -5 cộng- hết/ : :) 5: xong",
         # kept whole
         "xem https://vi.wikipedia.org/wiki/Huế_(thành_phố)?a=1. hoặc (www.vnexpress.net/tin-tuc), gửi a.b@mail.com.vn; trần.văn@gmail.com, hỏi @ban.toi!",
         "tải bao-cao.docx, main.py ở github.com/abc-x. https:// là ://sai",
         # number and unit stay together, slash
         "nhà 50m2 giá 20.000đ, chạy 5km/h, dài 100km, 1.200.000đ/tháng, 2,5tỷ, 2tỷ, 30%/năm, 50m2/người",
         "và/hoặc nam/nữ 200 đồng/tháng CT/TW TCP/IP km/h 24/7 15/2020/NĐ-CP 115/2015/nđ-cp 1/2kg",
         # emoji, zero-width characters, elongated syllables, other scripts
         "đẹp quá❤️❤️ ok👍🏻nha →đi 👨‍👩‍👧 ①② km² 𝐇à 中文 İstanbul",
         "xin\u200b chào\ufeff b\u00adạn \u200b nhé",
         "đẹp quáaaa trờiiii ơiiii vuiiii quááá hahaaa zzzz",
         # model view: Title Every Word, rAnDoM, ALL CAPS; a normal sentence with names stays, also with 中文 in it
         "Hướng Dẫn Nấu Ăn Cho Người Mới Bắt Đầu Tại Hà Nội",
         "hÔm nAy tRời đẸp qUá bạn ơi",
         "HÔM NAY TRỜI ĐẸP Ở HÀ NỘI",
         "Ông Nguyễn Văn Nam và bà Trần Thị Lan ở Hà Nội",
         "Tôi dịch 中文 日本語 한국어 cho ông Nguyễn Văn Nam ở Hà Nội",
         "Trường Tiểu học Kim Đồng\nHÔM NAY TRỜI RẤT ĐẸP\nsinh viên đi học\n2020 là năm cũ"]


def case(seg: Segmenter, text: str) -> dict:
    """The reference run of one text; tensors are the chunks one after another, batch 1, no padding."""
    assert seg.vocab is not None
    text = nfc(text)
    triples = split_syllables_with_offsets(text)
    chunks = _chunks([s for s, _, _ in triples], breaks=line_starts(text, triples)) if triples else []
    rows = [encode_batch([model_view(c)], seg.vocab, seg.feat_dim) for c in chunks]
    return {"text": text, "syllables": [s for s, _, _ in triples], "chunks": [len(c) for c in chunks],
            **{k: [int(x) for r in rows for x in r[i].reshape(-1)] for i, k in enumerate(INPUTS)},
            "labels": [x for row in seg._labels_for(chunks) for x in row], "words": seg.segment_words(text)}


def fixture(seg: Segmenter, texts: list[str]) -> dict:
    v = seg.vocab
    assert v is not None
    oov = [{"lower": w, "n_vocab": len(v.syll), "buckets": v.hash_buckets, "id": v.syll_id(w)}
           for w in ("zxqwv", "kubernetes", "ờmmmm") if w not in v.syll]
    return {"model": MODEL, "vocab": "models/vocab.json", "feat_dim": seg.feat_dim, "char_len": v.max_chars,
            "oov": oov, "cases": [case(seg, t) for t in texts]}


def golden(seg: Segmenter) -> list[dict]:
    rows = []
    with Segmenter(model_dir=ROOT / "models", mode="native") as native:
        for text in (c["text"] for c in json.loads(GOLDEN.read_text(encoding="utf-8"))):
            c = case(seg, text)
            rows.append({"text": text, "syllables": c["syllables"], "labels": c["labels"], "words": c["words"],
                         "words_native": native.segment_words(text), "spans": [vars(s) for s in seg.segment_offsets(text)]})
    return rows


def main() -> int:
    with Segmenter(model_path=ROOT / MODEL, mode="neural") as seg:
        if "--golden" in sys.argv[1:]:
            rows = golden(seg)
            GOLDEN.write_text(json.dumps(rows, ensure_ascii=False, indent=1), encoding="utf-8", newline="\n")
            print(f"golden: {len(rows)} cases")
        else:
            fx = fixture(seg, TEXTS)
            FIXTURE.write_text(json.dumps(fx, ensure_ascii=False, separators=(",", ":")), encoding="utf-8", newline="\n")
            print(f"fixture: {len(fx['cases'])} cases, {len(fx['oov'])} OOV probes")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
