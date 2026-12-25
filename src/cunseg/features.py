"""Runtime syllable/character featurization for CunSeg (numpy only).

This module is the public inference contract: any consumer (Python, Node,
Rust, C++) that feeds the ONNX model must reproduce exactly this logic.
See docs/ONNX_CONTRACT.md for the language-neutral specification.

Contract (shared by training, ONNX inference and any other ORT runtime):
  input text -> NFC -> whitespace syllables -> leading/trailing punctuation
  runs detached as their own syllables -> per-syllable features below.

ONNX inputs: syll_ids int64 [B,T], char_ids int64 [B,T,C], char_mask float32
[B,T,C], feats float32 [B,T,6] (models cũ [B,T,4] vẫn chạy qua feat_dim suy từ ONNX shape), mask float32 [B,T,1].
"""
from __future__ import annotations

import hashlib
import re
import unicodedata
from pathlib import Path

MAX_CHARS = 16
FEAT_DIM = 6  # has_digit, has_inner_punct, is_title, is_upper, mixed_alnum, hyphenated
_LEAD_PUNCT = '([{\u201c\u2018\u201e\u201a\u2039\u300c\u300e\u300a\u3010\u301d"\'`\u00ab*#'
_TRAIL_PUNCT = '.,;:?!)]}%\u201d\u2019\u203a\u300d\u300f\u300b\u3011\u301e"\u00bb*`'

def nfc(text: str) -> str:
    return unicodedata.normalize("NFC", text or "")

# Dấu dính sau số/viết tắt giữ trong âm tiết (đúng quy ước teacher RDR: "12,5%", "TP.").
ABBREV_DOT = frozenset("BT Co Corp Dr Inc Ltd MISS MR MRS MS Miss Mr Mrs Ms Ng Prof St TBT TP TT Th Tp v.v".split())


def token_edges(tok: str) -> tuple[int, int]:
    """(i, j): tok[:i] = LEAD run, tok[i:j] = core, tok[j:] = TRAIL run.
    Ngoại lệ: '%' ngay sau chữ số và '.' ngay sau viết tắt trong ABBREV_DOT thuộc core."""
    i = 0
    while i < len(tok) and tok[i] in _LEAD_PUNCT:
        i += 1
    j = len(tok)
    while j > i and tok[j - 1] in _TRAIL_PUNCT:
        j -= 1
    if i < j < len(tok) and ((tok[j] == "%" and tok[j - 1] in "0123456789") or (tok[j] == "." and tok[i:j] in ABBREV_DOT)):
        j += 1
    return i, j


def ends_glued(syl: str) -> bool:
    """Âm tiết kết thúc bằng dấu dính (12,5% / TP.): âm tiết sau luôn bắt đầu từ mới."""
    return len(syl) > 1 and syl[-1] in "%." and any(c.isalnum() for c in syl)


def is_punct_only(syl: str) -> bool:
    return bool(syl) and not any(map(str.isalnum, syl))

def split_syllables(text: str) -> list[str]:
    """Whitespace syllables with edge punctuation runs detached (each run = 1 syllable)."""
    return [s for s, _a, _b in split_syllables_with_offsets(text)]


# Token giữ nguyên khối: URL, email, tên miền, @handle (xét trước khi cắt dấu dính giữa âm tiết).
_TAIL = r"(?:[^\s<>\"`|{}“”()\[\]]|\([^\s()]*\))*(?:[\w/#=&%+~-]|\([^\s()]*\))"
_ATOM = re.compile(rf"(?:https?|ftp)://{_TAIL}|www\.{_TAIL}|[\w.+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)+"
                   rf"|(?<![\w.@-])[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[a-z]{{2,6}}\b(?:/(?:{_TAIL})?)?|(?<![\w@])@\w+(?:\.\w+)*")
_L = r"[^\W\d_]"
# Dấu dính giữa âm tiết mà luôn là ranh giới từ (docs/ONNX_CONTRACT.md bước 3).
_CUT = re.compile(
    r"\.{2,}|-{2,}|\.(?=[^\w\s])|[;!?…\"“”„«»()\[\]{}|<>=`]"
    r"|(?<!\d)[,—–*]|[,—–*](?!\d)"
    r"|(?<=\D):|^:(?=..)|(?<=\d):(?!\d)"
    rf"|^[-+](?={_L})|(?<=\w)[-/]$"
    r"|[\u2190-\u2bff\U0001f000-\U0001faff\ufe0f][\u2190-\u2bff\U0001f000-\U0001faff\ufe0f\u200d]*")
_SLASH = re.compile(r"/")
_DOT = re.compile(r"\.")


_EXT = frozenset("doc docx xls xlsx ppt pptx pdf txt csv jpg jpeg png gif zip rar mp3 mp4 html exe apk psd ai com vn net org".split())


def _runs(core: str, k: int) -> tuple[str, str]:
    """Cụm chữ cái liền trước và liền sau core[k]."""
    a = k
    while a and core[a - 1].isalpha():
        a -= 1
    b = k + 1
    while b < len(core) and core[b].isalpha():
        b += 1
    return core[a:k], core[k + 1:b]


def _sentence_dot(le: str, ri: str, head: str) -> bool:
    """Dấu chấm dính là hết câu/đánh số chứ không phải viết tắt, tên miền, tên file."""
    if len(le) > 1 and not le.isupper() and not _VOWELS.isdisjoint(le.lower()):
        if ri[:1].isupper():
            return not ri.isupper() or (len(ri) == 1 and not ri.isascii())
        return bool(ri) and not (le + ri).isascii() and ri not in _EXT
    return (not head or head.isdigit()) and len(ri) > 1 and ri.istitle()


def _cuts(core: str):
    """Các đoạn dấu câu dính bên trong core cần tách thành âm tiết riêng, theo thứ tự."""
    out = [m.span() for m in _CUT.finditer(core)]
    if "/" in core[1:-1]:
        digit = any(map(str.isdigit, core))
        for m in _SLASH.finditer(core, 1, len(core) - 1):  # và/hoặc, đồng/tháng; giữ km/h, 15/2020/NĐ-CP, 24/7
            le, ri = _runs(core, m.start())
            if core[m.end() + len(ri):m.end() + len(ri) + 1] == "-":  # 115/2015/nđ-cp
                continue
            word = (len(le) > 1 and le.islower()) or (len(ri) > 1 and ri.islower())
            if (len(le) > 1 and len(ri) > 1 and (word or not digit)) or \
                    (word and (core[m.start() - 1] in "0123456789%" or core[m.end()].isdigit())):
                out.append(m.span())
    if "." in core[:-1]:
        for m in _DOT.finditer(core, 0, len(core) - 1):  # đẹp.Mai, 1.Mở; giữ TP.HCM, Mr.Vũ, U.S.A, main.py
            if _sentence_dot(*_runs(core, m.start()), core[:m.start()]):
                out.append(m.span())
    out.sort()
    return out


_VOWELS = frozenset(c for x in "aăâeêioôơuưy" for t in ("", "\u0300", "\u0301", "\u0303", "\u0309", "\u0323")
                    for c in unicodedata.normalize("NFC", x + t))


def _edge_split(text: str, a: int, b: int, out: list[tuple[str, int, int]]) -> None:
    """Token không khoảng trắng text[a:b] (không chứa URL) -> âm tiết."""
    tok = text[a:b]
    i, j = token_edges(tok)
    j = max(i, j)
    if i:
        out.append((tok[:i], a, a + i))
    core = tok[i:j]
    if core:
        p = 0
        if not core.isalnum() and any(map(str.isalnum, core)):
            for s, e in _cuts(core):
                if s > p:
                    out.append((core[p:s], a + i + p, a + i + s))
                if e > s:
                    out.append((core[s:e], a + i + s, a + i + e))
                p = e
        if p < len(core):
            out.append((core[p:], a + i + p, a + j))
    if j < len(tok):
        out.append((tok[j:], a + j, b))


def split_syllables_with_offsets(text: str) -> list[tuple[str, int, int]]:
    """Like split_syllables but with char offsets into the NFC-normalized text.

    Returns (syllable, start, end) with end exclusive. Concatenating the spans
    reproduces every non-whitespace character of NFC(text) in order.
    """
    text = nfc(text)
    out: list[tuple[str, int, int]] = []
    for m in _TOKEN.finditer(text):
        tok, a, b = m.group(), m.start(), m.end()
        if tok.isalnum():
            out.append((tok, a, b))
            continue
        if len(tok) <= 2048 and ("." in tok or "@" in tok or "://" in tok):  # chặn regex chạy lâu với token bất thường
            p = 0
            for u in _ATOM.finditer(tok):
                if u.start() > p:
                    _edge_split(text, m.start() + p, m.start() + u.start(), out)
                out.append((u.group(), m.start() + u.start(), m.start() + u.end()))
                p = u.end()
            a += p
        if a < b:
            _edge_split(text, a, b, out)
    return out


_TOKEN = re.compile(r"\S+")

def line_starts(text: str, triples: list[tuple[str, int, int]]) -> set[int]:
    """Chỉ số âm tiết mở dòng mới (ranh giới cứng). Dòng bắt đầu bằng chữ thường
    là câu bị ngắt dòng giữa chừng: dấu xuống dòng đó chỉ là khoảng trắng."""
    text = nfc(text)
    if "\n" not in text:
        return set()
    return {i for i in range(1, len(triples))
            if "\n" in text[triples[i - 1][2]:triples[i][1]] and not triples[i][0][0].islower()}

def syllable_feats(syl: str) -> list[float]:
    """[has_digit, has_inner_punct, is_title, is_upper, mixed_alnum, hyphenated].

    mixed_alnum: có cả chữ và số (vd 'b52', 'h1n1'); hyphenated: có dấu gạch
    nối ở giữa (vd 'a-min'). Hai feature sau thêm ở bản retrain v1.0.0-2026;
    model cũ 4-feat nhận đúng 4 phần tử đầu qua encode_batch(feat_dim=4).
    """
    low = syl.lower()
    has_d = any(c.isdigit() for c in syl)
    has_a = any(c.isalpha() for c in syl)
    return [
        1.0 if has_d else 0.0,
        1.0 if any(not c.isalnum() for c in low) else 0.0,
        1.0 if syl[:1].isupper() and (syl[1:] == low[1:] or not syl.isupper()) else 0.0,
        1.0 if len(syl) > 1 and syl.isupper() else 0.0,
        1.0 if (has_d and has_a) else 0.0,
        1.0 if ("-" in syl[1:-1]) else 0.0,
    ]

# Từ chức năng hiếm khi nằm trong tên riêng (không có: từ, vì, như, do, lại -> Nam Từ Liêm, Ba Vì, Quỳnh Như).
_FUNCTION = frozenset("bị bởi cho có các cách cùng của hoặc hơn khi không là mà một những nhiều nhất này nên nếu "
                      "phải ra rất sau sẽ theo thì trong trên tại và vào về với xem đang đã được đến để ở".split())


def model_view(sylls: list[str]) -> list[str]:
    """Âm tiết đưa vào model. Câu Viết Hoa Mọi Từ hoặc hoa thường lẫn lộn thì chữ hoa không còn báo tên riêng:
    đưa bản chữ thường. Đầu ra và offset luôn dùng bề mặt gốc."""
    title = mixed = lead = upper = n = 0
    for i, s in enumerate(sylls):
        if s.isalpha():
            n += 1
            if s[1:].islower() or len(s) == 1:
                if s[0].isupper():
                    title += 1
                    lead += i > 0 and s.lower() in _FUNCTION
            elif s.isupper():
                upper += 1
            elif s != s.lower():
                mixed += 1
    if mixed >= max(3, MIXED_SHARE * n) or upper >= max(4, UPPER_SHARE * n) or (lead and n >= 5 and title >= TITLE_SHARE * n):
        return [s.lower() for s in sylls]
    return sylls


TITLE_SHARE = 0.6
MIXED_SHARE = 0.2
UPPER_SHARE = 0.8
_ZERO_WIDTH = dict.fromkeys(map(ord, "\u00ad\u200b\u200c\u200d\u2060\ufeff"))
_LONG = re.compile(r"([^\W\d_])\1{2,}")


def hash_bucket(syl_lower: str, buckets: int) -> int:
    """Stable (process-independent) hash -> [0, buckets)."""
    d = hashlib.blake2b(syl_lower.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(d, "little") % buckets

class Vocab:
    """Syllable vocab (id 0 = PAD) + fixed hash buckets for OOV; char vocab."""

    def __init__(self, syll: dict[str, int], chars: dict[str, int],
                 hash_buckets: int = 4096, max_chars: int = MAX_CHARS):
        self.syll = syll
        self.chars = chars
        self.hash_buckets = hash_buckets
        self.max_chars = max_chars
        self.syll_offset = 1 + len(syll)  # first hash-bucket id
        self.emb_size = self.syll_offset + hash_buckets
        self._cache: dict[str, tuple[int, list[int], list[float]]] = {}

    def encode_one(self, syl: str) -> tuple[int, list[int], list[float]]:
        """(syll_id, char_ids, feats) của một âm tiết, có cache (âm tiết lặp rất nhiều)."""
        hit = self._cache.get(syl)
        if hit is None:
            clean = syl if syl.isalnum() else syl.translate(_ZERO_WIDTH) or syl  # no characters at all would break the char CNN
            low = nfc(clean).lower()
            if low not in self.syll:  # quáaaa -> quá, chỉ khi dạng gọn là âm tiết đã biết
                short = _LONG.sub(r"\1", low)
                if short != low and short not in self.syll and unicodedata.normalize("NFD", short[-2:])[:1] == short[-1]:
                    short = short[:-1]  # quáa -> quá
                low = short if short in self.syll else low
            hit = (self.syll_id(low), [self.chars.get(ch, 0) for ch in low[:self.max_chars]],
                   syllable_feats(clean))
            if len(self._cache) >= 200_000:  # chặn bộ nhớ với input bất thường
                self._cache.clear()
            self._cache[syl] = hit
        return hit

    def syll_id(self, syl: str) -> int:
        low = nfc(syl).lower()
        i = self.syll.get(low)
        return i if i is not None else self.syll_offset + hash_bucket(low, self.hash_buckets)

    def to_dict(self) -> dict:
        return {"syll": self.syll, "chars": self.chars,
                "hash_buckets": self.hash_buckets, "max_chars": self.max_chars}

    @classmethod
    def from_dict(cls, d: dict) -> "Vocab":
        return cls(d["syll"], d["chars"], int(d.get("hash_buckets", 4096)),
                   int(d.get("max_chars", MAX_CHARS)))

    def save(self, path: str | Path) -> None:
        import json
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "Vocab":
        import json
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            return cls.from_dict(data)
        except (OSError, ValueError, KeyError, TypeError) as e:
            raise OSError(f"Failed to load vocab from {path}: {e}") from e

def encode_batch(seqs: list[list[str]], vocab: Vocab, feat_dim: int = FEAT_DIM):
    """Pad syllable lists -> (syll_ids, char_ids, char_mask, feats, mask) numpy arrays."""
    import numpy as np
    B = max(1, len(seqs))
    T = max(1, max((len(s) for s in seqs), default=0))
    C = vocab.max_chars
    syll_ids = np.zeros((B, T), dtype=np.int64)
    char_ids = np.zeros((B, T, C), dtype=np.int64)
    char_mask = np.zeros((B, T, C), dtype=np.float32)
    feats = np.zeros((B, T, feat_dim), dtype=np.float32)
    mask = np.zeros((B, T, 1), dtype=np.float32)
    for b, seq in enumerate(seqs):
        for t, syl in enumerate(seq):
            sid, cids, ft = vocab.encode_one(syl)
            syll_ids[b, t] = sid
            feats[b, t] = ft[:feat_dim]
            mask[b, t, 0] = 1.0
            n = len(cids)
            char_ids[b, t, :n] = cids
            char_mask[b, t, :n] = 1.0
    return syll_ids, char_ids, char_mask, feats, mask
