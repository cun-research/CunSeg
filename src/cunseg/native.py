"""Native RDR-compatible segmentation engine (compatibility mode).

Faithful Python port of the Apache-2.0 RDRsegmenter (Dat Quoc Nguyen et al.,
LREC 2018): same tokenizer, same initial longest-match segmentation, same
rule tree (Model.RDR) and dictionaries, loaded from the compact asset
`cun-seg.bin` (gzip JSON). Behavior is intended to reproduce the Java
reference exactly; see tests/golden.json conformance vectors.

Asset format (cun-seg.bin): gzip-compressed JSON with keys: normalizer,
abbrev, exception, patterns (Java regex strings in reference order),
eos_punctuation, short_name, dict, locations, country_l, country_s,
company, first_sent_words, middle_names, family_names, rules (tree).
"""
from __future__ import annotations

import gzip
import json
import re
import unicodedata
from collections import deque
from dataclasses import dataclass
from pathlib import Path

_WS = " \t\n\x0b\f\r"
_TRIM_CHARS = "".join(chr(i) for i in range(0x21))
_SPACE_RE = re.compile(r"[^\S\n]")


@dataclass(frozen=True)
class NativeWordSpan:
    text: str
    start: int
    end: int


def _jtrim(s: str) -> str:
    return s.strip(_TRIM_CHARS)


def _clean(text: str) -> str:
    """NFC, rồi mỗi khoảng trắng Unicode (trừ xuống dòng) -> một ' ': NBSP từ web/Word nếu
    để nguyên sẽ dính vào trong token. Đổi 1-1 nên offset giữ nguyên."""
    return _SPACE_RE.sub(" ", unicodedata.normalize("NFC", text))


def _java_order(words: list[str]) -> dict[str, None]:
    """Thứ tự duyệt HashSet của bản Java. Tokenizer lấy mục khớp đầu tiên, mà set của Python
    đổi thứ tự theo từng tiến trình: "7.000km2" lúc ra "km2", lúc ra "k m2"."""
    size = 16
    while len(words) > size * 0.75:
        size *= 2

    def slot(w: str) -> int:
        h = 0
        for c in w:
            h = (31 * h + ord(c)) & 0xFFFFFFFF
        return (h ^ h >> 16) & (size - 1)
    return dict.fromkeys(sorted(words, key=slot))


def _is_letter(ch: str) -> bool:
    return unicodedata.category(ch).startswith("L")


def _is_digit(ch: str) -> bool:
    return unicodedata.category(ch) == "Nd"


def _is_upper(ch: str) -> bool:
    return unicodedata.category(ch) == "Lu"


def _is_lower(ch: str) -> bool:
    return unicodedata.category(ch) == "Ll"


def _all_letter(s: str) -> bool:
    return all(_is_letter(c) for c in s)


def _translate_pattern(pat: str) -> str:
    """Java regex -> Python re. Handles \\p{L}, \\p{Sc}, ASCII \\d/\\w/\\s."""
    out = []
    i = 0
    in_class = False
    while i < len(pat):
        if pat.startswith("\\p{L}", i):
            out.append(r"[^\W\d_]" if not in_class else r"^\W\d_")
            i += 5
            continue
        if pat.startswith("\\p{Upper}", i):
            out.append("[A-Z\u00c0-\u00d6\u00d8-\u00de\u0391-\u03a1\u03a3-\u03ab\u0410-\u042f]" if not in_class else "A-Z\u00c0-\u00d6\u00d8-\u00de\u0391-\u03a1\u03a3-\u03ab\u0410-\u042f")
            i += 9
            continue
        if pat.startswith("\\p{Sc}", i):
            seg = "[$¢£¤¥\u00a2-\u00a5\u20a0-\u20bf]"
            out.append(seg if not in_class else "$¢£¤¥\u00a2-\u00a5\u20a0-\u20bf")
            i += 6
            continue
        c = pat[i]
        if c == "\\" and i + 1 < len(pat):
            n = pat[i + 1]
            if n == "d":
                out.append("0-9" if in_class else "[0-9]")
            elif n == "w":
                out.append("A-Za-z0-9_" if in_class else "[A-Za-z0-9_]")
            elif n == "s":
                out.append(" \t\n\x0b\f\r" if in_class else "[ \t\n\x0b\f\r]")
            else:
                out.append(c + n)
            i += 2
            continue
        if c == "[":
            in_class = True
        elif c == "]":
            in_class = False
        out.append(c)
        i += 1
    return "".join(out)


def _flatten_rules(root_data: dict):
    """Tree dict -> mảng phẳng (cond dạng sparse pairs, except/ifnot index)."""
    conds: list[tuple] = []
    excepts: list[int] = []
    ifnots: list[int] = []
    depths: list[int] = []
    conclusions: list[str] = []
    index_of: dict[int, int] = {}

    def visit(node: dict) -> int:
        idx = len(conds)
        index_of[id(node)] = idx
        cond = tuple(sorted((int(k), v) for k, v in node.get("cond", {}).items()))
        conds.append(cond)
        excepts.append(-1)
        ifnots.append(-1)
        depths.append(int(node["depth"]))
        conclusions.append(node["conclusion"])
        if node.get("except"):
            excepts[idx] = visit(node["except"])
        if node.get("ifnot"):
            ifnots[idx] = visit(node["ifnot"])
        return idx

    visit(root_data)
    return (conds, excepts, ifnots, depths, conclusions)


class NativeRDR:
    """RDRsegmenter port. Load asset path (file cun-seg.bin) or its directory."""

    def __init__(self, asset_path: str | Path):
        p = Path(asset_path)
        if p.is_dir():
            p = p / "cun-seg.bin"
        self.asset_path = p
        try:
            raw = gzip.decompress(p.read_bytes())
            asset = json.loads(raw.decode("utf-8"))
        except (OSError, ValueError) as e:
            raise OSError(f"Failed to load CunSeg native asset from {p}: {e}") from e
        self.normalizer: list[tuple[str, str]] = [tuple(x) for x in asset["normalizer"]]
        self.abbrev = _java_order(asset["abbrev"])
        self.exception = _java_order(asset["exception"])
        self.vn_dict = set(asset["dict"])
        self.locations = set(asset["locations"])
        self.country_l = set(asset["country_l"])
        self.country_s = set(asset["country_s"])
        self.company = set(asset["company"])
        self.first_sent = set(asset["first_sent_words"])
        self.middle_names = set(asset["middle_names"])
        self.family_names = set(asset["family_names"])
        self.patterns = [re.compile(_translate_pattern(x)) for x in asset["patterns"]]
        self.url_pattern = self.patterns[asset.get("url_pattern_index", 2)]
        self.month_pattern = self.patterns[asset.get("month_pattern_index", 4)]
        self.short_name = re.compile(_translate_pattern(asset["short_name"]))
        self.eos_re = re.compile(_translate_pattern(asset["eos_punctuation"]))
        if "rules_flat" in asset:
            flat = asset["rules_flat"]
            self._conds = [tuple((int(i), v) for i, v in c) for c in flat["conds"]]
            self._excepts = list(flat["excepts"])
            self._ifnots = list(flat["ifnots"])
            self._depths = list(flat["depths"])
            self._conclusions = list(flat["conclusions"])
        else:
            (self._conds, self._excepts, self._ifnots,
             self._depths, self._conclusions) = _flatten_rules(asset["rules"])
        self._fired_cache: dict[tuple, int] = {}

    # -- Tokenizer port ------------------------------------------------------
    def _has_punctuation(self, s: str) -> bool:
        return any(not (_is_letter(c) or _is_digit(c)) for c in s)

    def tokenize(self, s: str) -> list[str]:
        if s is None:
            return []
        s = _jtrim(s)
        if not s:
            return []
        temp: deque[str] = deque(re.split(r"[ \t\n\x0b\f\r]+", s))
        processed: list[int] = []
        tokens: list[str] = []

        def recursive(token: str, begin: int, end: int) -> None:
            if end < len(token):
                temp.appendleft(_jtrim(token[end:]))
            processed.append(len(temp))
            temp.appendleft(token[begin:end])
            if begin > 0:
                temp.appendleft(_jtrim(token[:begin]))

        while temp:
            token = temp.popleft()
            if processed and len(temp) == processed[-1]:
                tokens.append(token)
                processed.pop()
                continue
            if len(token) == 0:
                continue
            if len(token) == 1 or not self._has_punctuation(token):
                tokens.append(token)
                continue
            if token.endswith(","):
                processed.append(len(temp))
                temp.appendleft(",")
                temp.appendleft(_jtrim(token[:-1]))
                continue
            if token in self.abbrev:
                tokens.append(token)
                continue
            if token.endswith(".") and _is_letter(token[-2]):
                if (len(token) == 2 and _is_upper(token[-2])) or self.short_name.search(token):
                    tokens.append(token)
                    continue
                processed.append(len(temp))
                temp.appendleft(".")
                temp.appendleft(_jtrim(token[:-1]))
                continue
            if token in self.exception:
                tokens.append(token)
                continue
            hit = False
            for e in self.abbrev:
                idx = token.find(e)
                if idx < 0:
                    continue
                recursive(token, idx, idx + len(e))
                hit = True
                break
            if hit:
                continue
            for e in self.exception:
                idx = token.find(e)
                if idx < 0:
                    continue
                recursive(token, idx, idx + len(e))
                hit = True
                break
            if hit:
                continue
            if any(pat.fullmatch(token) for pat in self.patterns):
                tokens.append(token)
                continue
            matching = False
            for pat in self.patterns:
                m = pat.search(token)
                if not m:
                    continue
                if pat is self.url_pattern:
                    has_url = True
                    for ele in token.split("."):
                        if len(ele) == 1 and _is_upper(ele[0]):
                            has_url = False
                            break
                        if any(ord(c) >= 128 for c in ele):
                            has_url = False
                            break
                    if has_url:
                        recursive(token, m.start(), m.end())
                    else:
                        continue
                elif pat is self.month_pattern:
                    start = m.start()
                    has_letter = False
                    for j in range(start):
                        if _is_letter(token[j]):
                            recursive(token, m.start(), m.end())
                            has_letter = True
                            break
                    if not has_letter:
                        tokens.append(token)
                else:
                    recursive(token, m.start(), m.end())
                matching = True
                break
            if not matching:
                tokens.append(token)
        return tokens

    def join_sentences(self, tokens: list[str]) -> list[str]:
        sentences: list[str] = []
        sentence: list[str] = []

        def join_sentence(toks: list[str]) -> str:
            parts = [t for t in toks if t and t != " "]
            return " ".join(parts).strip()

        for i, tok in enumerate(tokens):
            next_tok = tokens[i + 1] if i != len(tokens) - 1 else None
            before_tok = tokens[i - 1] if i > 0 else None
            sentence.append(tok)
            if i == len(tokens) - 1:
                sentences.append(join_sentence(sentence))
                return sentences
            if i < len(tokens) - 2 and tok == ":":
                nxt2 = tokens[i + 2]
                if (next_tok and _is_digit(next_tok[0]) and nxt2 == ".") or nxt2 == ",":
                    sentences.append(join_sentence(sentence))
                    sentence = []
                    continue
            if self.eos_re.fullmatch(tok):
                if next_tok in ('"', "''"):
                    count = sum(1 for t in sentence if t in ('"', "''"))
                    if count % 2 == 1:
                        continue
                if (next_tok in ("”", "�", "'", ")", "}", "]") or not next_tok
                        or _is_lower(next_tok[0]) or next_tok == ","
                        or _is_digit(next_tok[0])):
                    continue
                if len(sentence) == 2 and tok == "." and before_tok:
                    if _is_digit(before_tok[0]) or _is_lower(before_tok[0]):
                        continue
                    if _is_upper(before_tok[0]) and len(before_tok) == 1:
                        continue
                sentences.append(join_sentence(sentence))
                sentence = []
        return sentences

    # -- Initial segmentation + RDR rules ------------------------------------
    def _initial_segmentation(self, sentence: str):
        for k, v in self.normalizer:
            if k in sentence:
                sentence = sentence.replace(k, v)
        tokens = re.split(r"[ \t\n\x0b\f\r]+", sentence)
        tokens = [t for t in tokens if t != ""] if sentence else []
        lower_tokens = [t.lower() for t in tokens]
        tags: list[list[str]] = []  # [form, tag]
        sen_len = len(tokens)
        i = 0
        while i < sen_len:
            token = tokens[i]
            if _all_letter(token):
                if _is_lower(token[0]) and i + 1 < sen_len and _is_upper(tokens[i + 1][0]):
                    tags.append([token, "B"])
                    i += 1
                    continue
                single = True
                for j in range(min(i + 4, sen_len), i + 1, -1):
                    word = " ".join(lower_tokens[i:j])
                    if word in self.vn_dict or word in self.locations or word in self.country_l:
                        tags.append([token, "B"])
                        for k in range(i + 1, j):
                            tags.append([tokens[k], "I"])
                        i = j - 1
                        single = False
                        break
                if single:
                    lower_tok = lower_tokens[i]
                    if (lower_tok in self.first_sent or _is_lower(token[0])
                            or (len(token) > 0 and token.isupper())
                            or lower_tok in self.country_s or lower_tok in self.company):
                        tags.append([token, "B"])
                        i += 1
                        continue
                    ilower = i + 1
                    while ilower < min(i + 4, sen_len):
                        ntoken = tokens[ilower]
                        if (_is_lower(ntoken[0]) or not _all_letter(ntoken)
                                or ntoken in ("LBKT", "RBKT")):
                            break
                        ilower += 1
                    if ilower > i + 1:
                        not_middle = True
                        if lower_tok in self.middle_names and i >= 1:
                            prev_t = tokens[i - 1]
                            if _is_upper(prev_t[0]) and prev_t.lower() in self.family_names:
                                tags.append([token, "I"])
                                not_middle = False
                        if not_middle:
                            tags.append([token, "B"])
                        for k in range(i + 1, ilower):
                            tags.append([tokens[k], "I"])
                        i = ilower - 1
                    else:
                        tags.append([token, "B"])
            else:
                tags.append([token, "B"])
            i += 1
        return tags

    def _object_context(self, tags, index):
        ctx: list[str | None] = ["<W>" if k % 2 == 0 else "<T>" for k in range(10)]
        size = len(tags)

        def word_tag(j):
            return tags[j][0].lower(), tags[j][1]

        if index > 1:
            ctx[4], ctx[5] = word_tag(index - 2)
        if index > 0:
            ctx[2], ctx[3] = word_tag(index - 1)
        ctx[1], ctx[0] = word_tag(index)
        if index < size - 1:
            ctx[6], ctx[7] = word_tag(index + 1)
        if index < size - 2:
            ctx[8], ctx[9] = word_tag(index + 2)
        return ctx

    def _find_fired(self, tags, index) -> int:
        ctx = tuple(self._object_context(tags, index))
        cached = self._fired_cache.get(ctx)
        if cached is not None:
            return cached
        conds, excepts, ifnots = self._conds, self._excepts, self._ifnots
        node = 0
        fired = 0
        while True:
            ok = True
            for ci, cv in conds[node]:
                if ctx[ci] != cv:
                    ok = False
                    break
            if ok:
                fired = node
                nxt = excepts[node]
                if nxt < 0:
                    break
                node = nxt
            else:
                nxt = ifnots[node]
                if nxt < 0:
                    break
                node = nxt
        if len(self._fired_cache) > 200_000:
            self._fired_cache.clear()
        self._fired_cache[ctx] = fired
        return fired

    def _segment_forms(self, sentence: str) -> list[tuple[str, bool]]:
        """-> [(form, is_begin)] theo đúng logic segmentTokenizedString."""
        line = _jtrim(sentence)
        if not line:
            return []
        tags = self._initial_segmentation(line)
        out: list[tuple[str, bool]] = []
        for i, (form, tag) in enumerate(tags):
            fired = self._find_fired(tags, i)
            if self._depths[fired] > 0:
                is_begin = self._conclusions[fired] == "B"
            else:
                is_begin = tag == "B"
            out.append((form, is_begin))
        return out

    def segment_tokenized_string(self, sentence: str) -> str:
        forms = self._segment_forms(sentence)
        sb = ""
        for form, is_begin in forms:
            sb += (" " if is_begin else "_") + form
        return _jtrim(sb)

    def segment_raw_string(self, text: str) -> str:
        return self.segment_tokenized_string(" ".join(self.tokenize(text)))

    # -- Public API (same surface as neural Segmenter) ------------------------
    def segment_words(self, text: str) -> list[str]:
        # Dựng từ chuỗi đã segment của từng câu (giữ nguyên dấu "_" đầu câu
        # khi token đầu bị gắn nhãn I, đúng như segmentTokenizedString của Java).
        # NFC trước: text NFD (macOS, PDF) làm hỏng tra từ điển (F1 = 0 khi đo).
        text = _clean(text)
        words: list[str] = []
        for line in text.split("\n"):
            if not line.strip():
                continue
            for sentence in self.join_sentences(self.tokenize(line)):
                segmented = self.segment_tokenized_string(sentence)
                if segmented:
                    words.extend(segmented.split(" "))
        return words

    def segment(self, text: str) -> str:
        return " ".join(self.segment_words(text))

    def segment_offsets(self, text: str) -> list[NativeWordSpan]:
        # Căn các form đã chuẩn hoá về text gốc theo thứ tự; token đầu câu bị
        # gắn nhãn I giữ nguyên dấu "_" đầu như bản Java (word text có thể bắt
        # đầu bằng "_", span vẫn trỏ đúng vị trí ký tự trong text gốc).
        text = _clean(text)  # offsets trỏ vào text đã NFC (như neural)
        surface = text  # bản chuẩn hoá như form (cặp k, v cùng độ dài nên vị trí không đổi)
        for k, v in self.normalizer:
            surface = surface.replace(k, v)
        grouped: list[tuple[str, list[str]]] = []
        for line in text.split("\n"):
            if not line.strip():
                continue
            for sentence in self.join_sentences(self.tokenize(line)):
                cur: list[str] = []
                prefix = ""
                for form, is_begin in self._segment_forms(sentence):
                    if is_begin or not cur:
                        if cur:
                            grouped.append((prefix, cur))
                        cur = [form]
                        prefix = "" if is_begin else "_"
                    else:
                        cur.append(form)
                if cur:
                    grouped.append((prefix, cur))
        spans: list[NativeWordSpan] = []
        cursor = 0
        for prefix, forms in grouped:
            start = end = None
            for form in forms:
                found = surface.find(form, cursor)
                # tokenizer có thể cắt giữa một cặp ("hóa@x.vn" -> "hó", "a@x.vn"): form khớp text gốc trước
                raw = text.find(form, cursor, found + len(form) - 1 if found >= 0 else len(text))
                if raw >= 0:
                    found = raw
                if found < 0:
                    found = cursor
                if start is None:
                    start = found
                end = found + len(form)
                cursor = found + len(form)
            spans.append(NativeWordSpan(
                text=prefix + "_".join(forms), start=start or 0, end=end or 0))
        return spans

    def segment_batch(self, texts: list[str]) -> list[str]:
        return [self.segment(t) for t in texts]

    def model_info(self) -> dict:
        return {"mode": "native-rdr", "teacher": "RDRsegmenter (Apache-2.0)",
                "dict_size": len(self.vn_dict)}
