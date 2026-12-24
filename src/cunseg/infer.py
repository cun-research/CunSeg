"""CunSeg ONNX inference (public, model-first).

The model file is the product; this wrapper is an optional convenience for
Python consumers. Any ONNX Runtime consumer that implements
docs/ONNX_CONTRACT.md (featurization in features.py) gets identical results
without this package.

Model location resolution order:
  explicit model_path/model_dir > $CUNSEG_MODEL_DIR > $CUNSEG_MODEL_PATH >
  bundled package models/ > checkout models/ (public/models) > ./models/cunseg
A model directory must contain vocab.json next to the .onnx file. The model
is relocatable: copy cun-seg.onnx + vocab.json (+ manifest.json) anywhere and
pass that path — no absolute paths are baked in.
"""
from __future__ import annotations

import hashlib
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .features import (Vocab, encode_batch, ends_glued, is_punct_only, line_starts,
                       split_syllables_with_offsets)

# Chunk ≤512 âm tiết, ưu tiên cắt sau . ? ! khi chunk đã ≥16 âm tiết
# (docs/ONNX_CONTRACT.md bước 5; Node/Rust phải cắt y hệt để khớp nhãn).
MAX_SYLL = 512
_PAD_RATIO = 1.2
# Layout models/: mỗi profile một file ONNX + vocab riêng.
#   balanced (DEFAULT, recommended, no suffix) : cun-seg.onnx      + vocab.json
#   max    (FP32, highest fidelity)             : cun-seg-max.onnx  + vocab.json
#   lite   (lighter)                           : cun-seg-lite.onnx + vocab-lite.json
#   nano   (lightest)                          : cun-seg-nano.onnx + vocab-nano.json
# Legacy aliases (medium/compact/low/tiny/fp32) map onto the current names.
_PROFILE_FILES = {"balanced": ("cun-seg.onnx", "vocab.json"),
                  "max": ("cun-seg-max.onnx", "vocab.json"),
                  "lite": ("cun-seg-lite.onnx", "vocab-lite.json"),
                  "nano": ("cun-seg-nano.onnx", "vocab-nano.json")}
_PROFILE_ALIASES = {"fp32": "max", "medium": "lite", "compact": "lite",
                    "low": "nano", "tiny": "nano"}
_MODEL_NAMES = ("cun-seg.onnx", "cun-seg-max.onnx", "cun-seg-lite.onnx",
                "cun-seg-nano.onnx", "cun-seg-fp32.onnx", "cun-seg-medium.onnx",
                "cun-seg-low.onnx", "cun-seg-compact.onnx", "cun-seg-q8.onnx",
                "seg.onnx", "model.int8.onnx", "model.onnx")

# Chuẩn hoá bề mặt kiểu teacher (RDRsegmenter NORMALIZER): hoá/hóa, khoẻ/khỏe...
_TEACHER_NORMALIZER = [("òa", "oà"), ("óa", "oá"), ("ỏa", "oả"), ("õa", "oã"), ("ọa", "oạ"),
                       ("òe", "oè"), ("óe", "oé"), ("ỏe", "oẻ"), ("õe", "oẽ"), ("ọe", "oẹ"),
                       ("ùy", "uỳ"), ("úy", "uý"), ("ủy", "uỷ"), ("ũy", "uỹ"), ("ụy", "uỵ"),
                       ("Ủy", "Uỷ")]


def _teacher_normalized(word: str) -> str:
    syls = word.split("_")
    out = []
    for syl in syls:
        for k, v in _TEACHER_NORMALIZER:
            if k in syl:
                syl = syl.replace(k, v)
        out.append(syl)
    return "_".join(out)

@dataclass(frozen=True)
class WordSpan:
    text: str   # segmented word, syllables joined with "_"
    start: int  # char offset into NFC-normalized input, inclusive
    end: int    # exclusive

def decode_words(syllables: list[str], labels: list[int]) -> list[str]:
    words: list[str] = []
    for i, (syl, lab) in enumerate(zip(syllables, labels, strict=False)):
        _prev = syllables[i - 1] if i > 0 else ""
        _glue_prev = _prev in ("`", "**")
        _glue_cur = syl in (")", "]", "}", "`", "**")
        prev_punct = i > 0 and not _glue_prev and (is_punct_only(_prev) or ends_glued(_prev))
        if i == 0 or lab == 0 or (is_punct_only(syl) and not _glue_cur) or prev_punct:
            words.append(syl)
        else:
            words[-1] = words[-1] + "_" + syl
    return words

# Dấu câu đứng riêng từng ký tự ở đầu ra; '..', '...' và cụm ký hiệu khác (emoji) giữ nguyên như native.
_MARKS = r"!-/:-@\[-`{-~\u00a1\u00ab\u00b7\u00bb\u00bf\u2010-\u2027\u2030-\u203b\u3001-\u301f"
_MARK_RE = re.compile(rf"\.{{2,}}|[{_MARKS}]|[^{_MARKS}]+")

def decode_spans(triples: list[tuple[str, int, int]], labels: list[int]) -> list[tuple[str, int, int]]:
    """decode_words + bước đầu ra (docs/ONNX_CONTRACT.md, Outputs): từ chỉ gồm dấu câu tách
    từng dấu, '…' và "'" cuối từ tách riêng. -> (từ, start, end)."""
    out: list[tuple[str, int, int]] = []
    idx = 0
    for w in decode_words([s for s, _, _ in triples], labels):
        # đếm âm tiết theo độ dài, không split("_"): âm tiết có thể chứa "_" (my_var)
        last, size = idx, len(triples[idx][0])
        while size < len(w):
            last += 1
            size += 1 + len(triples[last][0])
        if is_punct_only(w):
            for syl, a, _ in triples[idx:last + 1]:
                out += [(m.group(), a + m.start(), a + m.end()) for m in _MARK_RE.finditer(syl)]
        else:
            body = w.rstrip("…'")
            cut = triples[last][2] - (len(w) - len(body))
            out.append((body, triples[idx][1], cut))
            out += [(c, cut + k, cut + k + 1) for k, c in enumerate(w[len(body):])]
        idx = last + 1
    return out

def _chunks(sylls: list[str], limit: int = MAX_SYLL,
            breaks: set[int] | frozenset[int] = frozenset()) -> list[list[str]]:
    out, cur = [], []
    for i, syll in enumerate(sylls):
        if i in breaks and cur:
            out.append(cur)
            cur = []
        cur.append(syll)
        if len(cur) >= limit or (len(cur) >= 16 and syll in (".", "?", "!")):
            out.append(cur)
            cur = []
    if cur:
        out.append(cur)
    return out or [[]]

def _try_candidate(cand: Path, profile: str | None = None):
    if cand.is_file() and cand.suffix == ".onnx":
        vocab = _vocab_for_onnx(cand)
        return (cand, vocab) if vocab is not None else None
    if cand.is_dir():
        if profile in _PROFILE_FILES:
            fname, vname = _PROFILE_FILES[profile]
            onnx, vocab = cand / fname, cand / vname
            if onnx.exists() and vocab.exists():
                return onnx, vocab
            return None  # profile chỉ định rõ mà thiếu file = lỗi, không lặng fallback
        for name in _MODEL_NAMES:
            onnx = cand / name
            if onnx.exists():
                vocab = _vocab_for_onnx(onnx)
                if vocab is not None:
                    return onnx, vocab
    return None

def _vocab_for_onnx(onnx: Path) -> Path | None:
    """vocab đi kèm một file ONNX (ưu tiên tên riêng của profile, fallback tên cũ/chung)."""
    d = onnx.parent
    candidates: list[str] = []
    stem = onnx.stem
    if "nano" in stem or "low" in stem:
        candidates = ["vocab-nano.json", "vocab-low.json", "vocab.json"]
    elif "lite" in stem or "medium" in stem:
        candidates = ["vocab-lite.json", "vocab-medium.json", "vocab.json"]
    elif "compact" in stem:
        candidates = ["vocab-compact.json", "vocab-lite.json", "vocab.json"]
    else:
        candidates = ["vocab.json"]
    for name in candidates:
        if (d / name).exists():
            return d / name
    return None

def _resolve(model_dir=None, model_path=None, profile: str | None = None) -> tuple[Path, Path]:
    """-> (onnx_path, vocab_path), raising FileNotFoundError with guidance."""
    candidates: list[Path] = []
    explicit = bool(model_path or model_dir)
    if model_path:
        candidates.append(Path(model_path))
    if model_dir:
        candidates.append(Path(model_dir))
    if explicit:
        # An explicit path that does not resolve is an error, never a silent
        # fallback to a different model.
        for cand in candidates:
            found = _try_candidate(cand, profile)
            if found:
                return found
        raise FileNotFoundError(
            f"model_path/model_dir không tồn tại hoặc thiếu vocab.json: {candidates}")
    env_dir = os.environ.get("CUNSEG_MODEL_DIR")
    if env_dir:
        candidates.append(Path(env_dir))
    env_path = os.environ.get("CUNSEG_MODEL_PATH")
    if env_path:
        candidates.append(Path(env_path))
    here = Path(__file__).resolve().parent
    candidates += [here / "models", here.parent.parent / "models",
                   Path.cwd() / "models" / "cunseg", Path.cwd() / "models"]
    seen = set()
    for cand in candidates:
        if cand in seen:
            continue
        seen.add(cand)
        found = _try_candidate(cand, profile)
        if found:
            return found
    raise FileNotFoundError(
        f"Không tìm thấy model CunSeg (profile={profile or 'balanced'}). Truyền "
        "Segmenter(model_path='đường/dẫn/cun-seg.onnx') hoặc "
        "Segmenter(model_dir='thư mục chứa model'), hoặc đặt $CUNSEG_MODEL_DIR.")

def _resolve_native(model_dir=None, model_path=None):
    """Tìm cun-seg.bin trong cùng thứ tự ưu tiên như _resolve (ONNX)."""
    from .native import NativeRDR  # noqa: I001 (late import, tránh vòng lặp)
    candidates: list[Path] = []
    explicit = bool(model_path or model_dir)
    if model_path:
        candidates.append(Path(model_path))
    if model_dir:
        candidates.insert(0, Path(model_dir))
    if not explicit:
        if os.environ.get("CUNSEG_MODEL_DIR"):
            candidates.append(Path(os.environ["CUNSEG_MODEL_DIR"]))
        here = Path(__file__).resolve().parent
        candidates += [here / "models", here.parent.parent / "models",
                       Path.cwd() / "models" / "cunseg", Path.cwd() / "models"]
    for cand in candidates:
        if cand.is_file() and cand.name == "cun-seg.bin":
            return NativeRDR(cand)
        if cand.is_dir() and (cand / "cun-seg.bin").exists():
            return NativeRDR(cand / "cun-seg.bin")
    return None


class Segmenter:
    """Vietnamese word segmenter backed by a portable ONNX model.

    threads: intra-op threads of the ONNX session; 0 = ONNX Runtime default (all cores).
    """

    def __init__(self, model_path: str | Path | None = None,
                 model_dir: str | Path | None = None, threads: int = 1,
                 providers: list[str] | None = None, mode: str = "auto",
                 normalize_surface: bool = False, profile: str | None = None):
        profile = _PROFILE_ALIASES.get(profile or "", profile)
        if profile not in (None, "balanced", "max", "lite", "nano", "fp32"):
            raise ValueError(f"profile lạ: {profile!r} (hỗ trợ: balanced (mặc định), max, lite, nano)")
        self.profile = profile or "balanced"
        self._sess: Any = None
        self.vocab: Vocab | None = None
        self.feat_dim = 6
        if mode not in ("auto", "neural", "native"):
            raise ValueError(f"mode lạ: {mode!r} (hỗ trợ: auto, neural, native)")
        self.mode = mode
        self.normalize_surface = normalize_surface
        self._native = None
        # auto (mặc định): native RDR-compatible khi có cun-seg.bin — khớp teacher tuyệt đối;
        # nhưng nếu người dùng chọn profile neural (lite/nano/max/balanced) thì dùng ONNX.
        if mode == "native" or (mode == "auto" and profile is None):
            self._native = _resolve_native(model_dir, model_path)
            if mode == "native" and self._native is None:
                raise FileNotFoundError(
                    "Không tìm thấy cun-seg.bin (native mode). Truyền model_dir chứa "
                    "cun-seg.bin hoặc model_path trỏ thẳng tới file .bin.")
            if self._native is not None:
                self.onnx_path = self._native.asset_path
                self.model_dir = self.onnx_path.parent
                return
        self.onnx_path, vocab_path = _resolve(model_dir, model_path, profile)
        _stem = self.onnx_path.stem
        self.profile = next((k for k, (f, _) in _PROFILE_FILES.items()
                             if f == self.onnx_path.name), None) or (
            "nano" if ("nano" in _stem or "low" in _stem)
            else "lite" if ("lite" in _stem or "medium" in _stem or "compact" in _stem)
            else "max" if ("fp32" in _stem or "max" in _stem) else "balanced")
        self.model_dir = self.onnx_path.parent
        self.vocab = Vocab.load(vocab_path)
        import onnxruntime as ort
        so = ort.SessionOptions()
        if threads > 0:
            so.intra_op_num_threads = threads
        self._sess = ort.InferenceSession(
            str(self.onnx_path), so,
            providers=providers or ["CPUExecutionProvider"])
        self._in_names = [i.name for i in self._sess.get_inputs()]
        # File phát hành là INT8 static/FP32: gom batch cho nhãn giống hệt chạy lẻ. File khác
        # (vd dynamic-INT8 cũ) lấy thang đo theo cả batch nên bắt buộc batch=1.
        self._batch = 8 if self.onnx_path.name in {f for f, _ in _PROFILE_FILES.values()} else 1
        # feat_dim suy từ shape đầu vào 'feats' để wrapper chạy được cả model
        # cũ 4-feat lẫn model mới 6-feat (decode không cần đổi).
        _fi = next((i for i in self._sess.get_inputs() if i.name == "feats"), None)
        if _fi is not None and isinstance(_fi.shape[-1], int):
            self.feat_dim = int(_fi.shape[-1])
        self._closed = False

    # -- core ---------------------------------------------------------------
    def _labels_for(self, chunks: list[list[str]]) -> list[list[int]]:
        """Argmax B/I của từng chunk, gom các chunk dài gần nhau thành batch."""
        assert self.vocab is not None and self._sess is not None
        import numpy as np
        keys = ["syll_ids", "char_ids", "char_mask", "feats", "mask"]
        labels: list[list[int]] = [[]] * len(chunks)
        order = sorted(range(len(chunks)), key=lambda i: len(chunks[i]))
        k = 0
        while k < len(order):
            # chỉ gom chunk dài gần bằng nhau: phần đệm tốn hơn phần lợi của batch
            most = len(chunks[order[k]]) * _PAD_RATIO
            part = [i for i in order[k:k + self._batch] if len(chunks[i]) <= most]
            k += len(part)
            arrs = encode_batch([chunks[i] for i in part], self.vocab, feat_dim=self.feat_dim)
            feed = {n: v for n, v in zip(keys, arrs, strict=True) if n in self._in_names}
            pred = np.asarray(self._sess.run(None, feed)[0]).argmax(-1).tolist()
            for i, row in zip(part, pred, strict=True):
                labels[i] = row[:len(chunks[i])]
        return labels

    def _neural_spans(self, texts: list[str]) -> list[list[tuple[str, int, int]]]:
        rows = []
        for text in texts:
            triples = split_syllables_with_offsets(text)
            breaks = line_starts(text, triples)
            chunks = _chunks([s for s, _, _ in triples], breaks=breaks) if triples else []
            rows.append((triples, breaks, chunks))
        preds = iter(self._labels_for([c for _, _, chunks in rows for c in chunks]))
        out = []
        for triples, breaks, chunks in rows:
            labels = [x for _ in chunks for x in next(preds)]
            for i in breaks:
                labels[i] = 0
            spans = decode_spans(triples, labels)
            if self.normalize_surface:
                spans = [(_teacher_normalized(w), a, b) for w, a, b in spans]
            out.append(spans)
        return out

    def segment_words(self, text: str) -> list[str]:
        """Text -> list of words (syllables joined with '_')."""
        if self._native is not None:
            return self._native.segment_words(text)
        return [w for w, _, _ in self._neural_spans([text])[0]]

    def segment(self, text: str) -> str:
        """Text -> segmented string ('học_sinh đi học')."""
        return " ".join(self.segment_words(text))

    def segment_offsets(self, text: str) -> list[WordSpan]:
        """Text -> words with char offsets into NFC-normalized input."""
        if self._native is not None:
            return [WordSpan(text=w.text, start=w.start, end=w.end)
                    for w in self._native.segment_offsets(text)]
        return [WordSpan(*x) for x in self._neural_spans([text])[0]]

    def segment_batch(self, texts: list[str]) -> list[str]:
        if self._native is not None:
            return self._native.segment_batch(texts)
        texts = list(texts)
        return [" ".join(w for w, _, _ in spans) for k in range(0, len(texts), 256)
                for spans in self._neural_spans(texts[k:k + 256])]

    # -- introspection / lifecycle -------------------------------------------
    def model_info(self) -> dict:
        if self._native is not None:
            data = self._native.asset_path.read_bytes()
            return {"mode": "native", "model_path": str(self._native.asset_path),
                    "bytes": len(data), "sha256": hashlib.sha256(data).hexdigest(),
                    "teacher": "RDRsegmenter (Apache-2.0)",
                    "labels": ["B", "I"]}
        assert self.vocab is not None and self._sess is not None
        data = self.onnx_path.read_bytes()
        return {
            "model_path": str(self.onnx_path),
            "bytes": len(data),
            "sha256": hashlib.sha256(data).hexdigest(),
            "profile": self.profile,
            "feat_dim": self.feat_dim,
            "vocab_size": len(self.vocab.syll),
            "hash_buckets": self.vocab.hash_buckets,
            "labels": ["B", "I"],
            "inputs": [{"name": i.name, "type": i.type, "shape": i.shape}
                       for i in self._sess.get_inputs()],
            "outputs": [{"name": o.name, "type": o.type, "shape": o.shape}
                        for o in self._sess.get_outputs()],
            "providers": self._sess.get_providers(),
        }

    def close(self) -> None:
        if getattr(self, "_native", None) is not None:
            self._native = None
            return
        sess, self._sess = getattr(self, "_sess", None), None
        if sess is not None:
            del sess
        self._closed = True

    def __enter__(self) -> "Segmenter":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
