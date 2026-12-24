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


def split_syllables_with_offsets(text: str) -> list[tuple[str, int, int]]:
    """Like split_syllables but with char offsets into the NFC-normalized text.

    Returns (syllable, start, end) with end exclusive. Concatenating the spans
    reproduces every non-whitespace character of NFC(text) in order.
    """
    import re as _re
    text = nfc(text)
    out: list[tuple[str, int, int]] = []
    for m in _re.finditer(r"\S+", text):
        a, b = m.start(), m.end()
        i, j = token_edges(text[a:b])
        i, j = a + i, a + max(i, j)
        for s, e in ((a, i), (i, j), (j, b)):
            if e > s:
                out.append((text[s:e], s, e))
    return out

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
            low = nfc(syl).lower()
            hit = (self.syll_id(syl), [self.chars.get(ch, 0) for ch in low[:self.max_chars]],
                   syllable_feats(syl))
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
