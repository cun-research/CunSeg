// CunSeg featurization for Node.js — pure JS implementation of
// docs/ONNX_CONTRACT.md (reference: src/cunseg/features.py). No ONNX
// Runtime dependency, so parity can be verified with plain `node`:
//
//   node check_featurize.mjs     # compares against tests/golden.json and examples/fixture.json
//
// Feat vector (6): [has_digit, has_inner_punct, is_title, is_upper,
//                   mixed_alnum, hyphenated]
// Older 4-feat models (pre-retrain) take the first 4 values — detect via
// the ONNX input shape for "feats" in your runtime and slice accordingly
// (all shipped artifacts are 6-feat; see INTEGRATION.md).
import { hashBucket } from "./blake2b.mjs";

// Must match _LEAD_PUNCT / _TRAIL_PUNCT in src/cunseg/features.py exactly.
const LEAD = new Set([...'([{\u201c\u2018\u201e\u201a\u2039\u300c\u300e\u300a\u3010\u301d"\'`\u00ab*#']);
const TRAIL = new Set([...'.,;:?!)]}%\u201d\u2019\u203a\u300d\u300f\u300b\u3011\u301e"\u00bb*`']);
// '%' right after a digit and '.' right after one of these abbreviations stay in the core ("12,5%", "TP.").
const ABBREV_DOT = new Set("BT Co Corp Dr Inc Ltd MISS MR MRS MS Miss Mr Mrs Ms Ng Prof St TBT TP TT Th Tp v.v".split(" "));
export const FEAT_DIM = 6;
// Python str.isdigit(): decimal digits plus superscript, subscript and circled ones ("km²").
const DIGIT = /[\p{Nd}\u00b2-\u00b3\u00b9\u1369-\u1371\u19da\u2070\u2074-\u2079\u2080-\u2089\u2460-\u2468\u2474-\u247c\u2488-\u2490\u24ea\u24f5-\u24fd\u24ff\u2776-\u277e\u2780-\u2788\u278a-\u2792\u{10a40}-\u{10a43}\u{10e60}-\u{10e68}\u{11052}-\u{1105a}\u{1f100}-\u{1f10a}]/u;

const DIGIT_FIRST = new RegExp(`^${DIGIT.source}`, "u");
const DIGITS_ONLY = new RegExp(`^${DIGIT.source}*$`, "u");

const isUpper = (s) => /\p{Uppercase}/u.test(s) && !/[\p{Lowercase}\p{Lt}]/u.test(s);
const isLower = (s) => /\p{Lowercase}/u.test(s) && !/[\p{Uppercase}\p{Lt}]/u.test(s);
// Python str.istitle(): capitals only open a cased run, lowercase letters only continue one.
const isTitle = (s) => /[\p{Uppercase}\p{Lt}]/u.test(s)
  && !/(?<![\p{Uppercase}\p{Lowercase}\p{Lt}])\p{Lowercase}|(?<=[\p{Uppercase}\p{Lowercase}\p{Lt}])[\p{Uppercase}\p{Lt}]/u.test(s);
const isAscii = (s) => /^[\x00-\x7f]*$/.test(s);
const first = (s) => String.fromCodePoint(s.codePointAt(0));

// Contract step 3a: URL, email, domain/file name and @handle stay whole. Tokens hold no whitespace, so \s is not needed.
const TAIL = String.raw`(?:[^<>"\u0060|{}“”()\[\]]|\([^()]*\))*(?:[\p{L}\p{N}_/#=&%+~\-]|\([^()]*\))`;
const ATOM = new RegExp(String.raw`(?:https?|ftp)://${TAIL}|www\.${TAIL}|[\p{L}\p{N}_.+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)+`
  + String.raw`|(?<![\p{L}\p{N}_.@\-])[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[a-z]{2,6}(?![\p{L}\p{N}_])(?:/(?:${TAIL})?)?`
  + String.raw`|(?<![\p{L}\p{N}_@])@[\p{L}\p{N}_]+(?:\.[\p{L}\p{N}_]+)*`, "gu");
// Contract step 3c: marks inside the core that are always a boundary.
const CUT = new RegExp(String.raw`\.{2,}|-{2,}|\.(?=[^\p{L}\p{N}_])|[;!?…"“”„«»()\[\]{}|<>=\u0060]`
  + String.raw`|(?<!\p{Nd})[,—–*]|[,—–*](?!\p{Nd})|(?<=\P{Nd}):|^:(?=..)|(?<=\p{Nd}):(?!\p{Nd})`
  + String.raw`|^[\-+](?=[\p{L}\p{Nl}\p{No}])|(?<=[\p{L}\p{N}_])[\-/]$`
  + String.raw`|[\u2190-\u2bff\u{1f000}-\u{1faff}\ufe0f][\u2190-\u2bff\u{1f000}-\u{1faff}\ufe0f\u200d]*`, "gu");
const FILE_EXT = new Set("doc docx xls xlsx ppt pptx pdf txt csv jpg jpeg png gif zip rar mp3 mp4 html exe apk psd ai com vn net org".split(" "));
const VOWEL = /[aàáãảạăằắẵẳặâầấẫẩậeèéẽẻẹêềếễểệiìíĩỉịoòóõỏọôồốỗổộơờớỡởợuùúũủụưừứữửựyỳýỹỷỵ]/;

// "đẹp.Mai", "1.Mở": the dot ends a sentence or a list number. Not "TP.HCM", "Mr.Vũ", "U.S.A", "main.py".
function sentenceDot(left, right, head) {
  if ([...left].length > 1 && !isUpper(left) && VOWEL.test(left.toLowerCase())) {
    if (/^\p{Uppercase}/u.test(right)) return !isUpper(right) || ([...right].length === 1 && !isAscii(right));
    return right !== "" && !isAscii(left + right) && !FILE_EXT.has(right);
  }
  return DIGITS_ONLY.test(head) && [...right].length > 1 && isTitle(right);
}

// [start, end] of every mark cut out of the core, in order.
function cuts(core) {
  const out = [...core.matchAll(CUT)].map((m) => [m.index, m.index + m[0].length]);
  const hasDigit = DIGIT.test(core);
  for (const m of core.matchAll(/(?<=(\p{L}*))\/(?=(\p{L}*)(.?))/gu)) { // và/hoặc, not km/h or 15/2020/NĐ-CP
    const k = m.index, [, left, right, after] = m;
    if (k === 0 || k === core.length - 1 || after === "-") continue;
    const longL = [...left].length > 1, longR = [...right].length > 1;
    const word = (longL && isLower(left)) || (longR && isLower(right));
    if ((longL && longR && (word || !hasDigit)) || (word && (/[0-9%]/.test(core[k - 1]) || DIGIT_FIRST.test(core.slice(k + 1))))) out.push([k, k + 1]);
  }
  for (const m of core.matchAll(/(?<=(\p{L}*))\.(?=(\p{L}*))/gu)) {
    if (m.index < core.length - 1 && sentenceDot(m[1], m[2], core.slice(0, m.index))) out.push([m.index, m.index + 1]);
  }
  return out.sort((a, b) => a[0] - b[0]);
}

// A piece of a token without atoms: LEAD run, core with its cuts, TRAIL run.
function edgeSplit(tok, out) {
  let i = 0, j = tok.length;
  while (i < j && LEAD.has(tok[i])) i++;
  while (j > i && TRAIL.has(tok[j - 1])) j--;
  if (i < j && ((tok[j] === "%" && /[0-9]/.test(tok[j - 1])) || (tok[j] === "." && ABBREV_DOT.has(tok.slice(i, j))))) j++;
  const core = tok.slice(i, j);
  const parts = [tok.slice(0, i)];
  let p = 0;
  if (/[\p{L}\p{N}]/u.test(core) && /[^\p{L}\p{N}]/u.test(core)) {
    for (const [s, e] of cuts(core)) { parts.push(core.slice(p, s), core.slice(s, e)); p = e; }
  }
  parts.push(core.slice(p), tok.slice(j));
  out.push(...parts.filter(Boolean));
}

export function splitSyllables(text) {
  const out = [];
  // Python's \s: unlike JS it has U+001C-001F and U+0085 but not U+FEFF.
  for (const tok of text.normalize("NFC").split(/(?:[^\S\ufeff]|[\x1c-\x1f\x85])+/).filter(Boolean)) {
    let p = 0;
    if (/[.@]|:\/\//.test(tok) && [...tok].length <= 2048) {
      for (const m of tok.matchAll(ATOM)) {
        edgeSplit(tok.slice(p, m.index), out);
        out.push(m[0]);
        p = m.index + m[0].length;
      }
    }
    edgeSplit(tok.slice(p), out);
  }
  return out;
}

// Indexes of the syllables that open a new line: a hard boundary (contract step 5, new in v1.1.0).
// A line that starts with a lowercase letter only continues the previous one.
export function lineStarts(text) {
  const out = new Set();
  let n = 0;
  for (const line of text.split("\n")) {
    const sylls = splitSyllables(line);
    if (n && sylls.length && !/^\p{Lowercase}/u.test(sylls[0])) out.add(n);
    n += sylls.length;
  }
  return out;
}

export const isPunctOnly = (s) => s.length > 0 && ![...s].some((c) => /[\p{L}\p{N}]/u.test(c));
// "12,5%" / "TP.": the next syllable always starts a new word.
export const endsGlued = (s) => s.length > 1 && "%.".includes(s[s.length - 1]) && !isPunctOnly(s);

export function syllableFeats(s) {
  const low = s.toLowerCase();
  const hasDigit = DIGIT.test(s);
  const hasAlpha = /[\p{L}]/u.test(s);
  const upper = isUpper(s);
  const rest = (x) => x.slice(x.codePointAt(0) > 0xffff ? 2 : 1);
  return [
    hasDigit ? 1 : 0,
    [...low].some((c) => !/[\p{L}\p{N}]/u.test(c)) ? 1 : 0,
    /^\p{Uppercase}/u.test(s) && (rest(s) === rest(low) || !upper) ? 1 : 0,
    [...s].length > 1 && upper ? 1 : 0,
    hasDigit && hasAlpha ? 1 : 0,
    s.slice(1, -1).includes("-") ? 1 : 0,
  ];
}

// Chunking must match the Python wrapper (_chunks in src/cunseg/infer.py):
// break after .?! once the chunk has >=16 syllables, hard limit 512, and
// before every index in `breaks` (lineStarts).
export function chunkSyllables(sylls, limit = 512, breaks = new Set()) {
  const out = [];
  let cur = [];
  for (const [i, s] of sylls.entries()) {
    if (breaks.has(i) && cur.length) { out.push(cur); cur = []; }
    cur.push(s);
    if (cur.length >= limit || (cur.length >= 16 && (s === "." || s === "?" || s === "!"))) {
      out.push(cur); cur = [];
    }
  }
  if (cur.length) out.push(cur);
  return out.length ? out : [[]];
}

// Function words that are rare inside names.
const FUNCTION = new Set(("bị bởi cho có các cách cùng của hoặc hơn khi không là mà một những nhiều nhất này nên nếu "
  + "phải ra rất sau sẽ theo thì trong trên tại và vào về với xem đang đã được đến để ở").split(" "));

// Contract step 6: in Title Every Word, rAnDoM and ALL CAPS text capitals say nothing about names,
// so the model gets the lowercase syllables. The output keeps the original surface.
export function modelView(sylls) {
  let n = 0, title = 0, mixed = 0, lead = 0, upper = 0;
  sylls.forEach((s, i) => {
    if (!/^\p{L}+$/u.test(s)) return;
    n++;
    const rest = s.slice(first(s).length);
    if (rest === "" || isLower(rest)) {
      if (isUpper(first(s))) { title++; if (i > 0 && FUNCTION.has(s.toLowerCase())) lead++; }
    } else if (isUpper(s)) upper++;
    else if (s !== s.toLowerCase()) mixed++; // not 中文: no case
  });
  const flat = mixed >= Math.max(3, 0.2 * n) || upper >= Math.max(4, 0.8 * n) || (lead > 0 && n >= 5 && title >= 0.6 * n);
  return flat ? sylls.map((s) => s.toLowerCase()) : sylls;
}

// Contract step 4: [text for ids, text for feats]. Zero-width chars go; "quáaaa" becomes "quá" when only that is a known syllable.
function lookupForm(s, vocab) {
  const clean = s.replace(/[\u00ad\u200b-\u200d\u2060\ufeff]/g, "") || s;
  const low = clean.normalize("NFC").toLowerCase();
  if (Object.hasOwn(vocab.syll, low)) return [low, clean];
  let short = low.replace(/([\p{L}\p{Nl}\p{No}])\1{2,}/gu, "$1");
  if (short !== low && !Object.hasOwn(vocab.syll, short)) {
    const c = [...short];
    if (first(c.slice(-2).join("").normalize("NFD")) === c.at(-1)) short = c.slice(0, -1).join("");
  }
  return [Object.hasOwn(vocab.syll, short) ? short : low, clean];
}

// One chunk per row. Applies modelView itself.
export function encodeBatch(seqs, vocab, featDim = FEAT_DIM) {
  const maxChars = vocab.max_chars ?? 16;
  const T = Math.max(1, ...seqs.map((s) => s.length));
  const syll = new BigInt64Array(seqs.length * T);
  const chars = new BigInt64Array(seqs.length * T * maxChars);
  const cmask = new Float32Array(seqs.length * T * maxChars);
  const feat = new Float32Array(seqs.length * T * featDim);
  const mask = new Float32Array(seqs.length * T);
  const offset = 1 + Object.keys(vocab.syll).length;
  seqs.forEach((seq, b) => modelView(seq).forEach((s, t) => {
    const [low, clean] = lookupForm(s, vocab);
    const key = low.normalize("NFC");
    const id = Object.hasOwn(vocab.syll, key) ? vocab.syll[key] : offset + hashBucket(key, vocab.hash_buckets);
    const base = b * T + t;
    syll[base] = BigInt(id);
    syllableFeats(clean).slice(0, featDim).forEach((v, k) => { feat[base * featDim + k] = v; });
    mask[base] = 1;
    [...low].slice(0, maxChars).forEach((ch, j) => {
      chars[base * maxChars + j] = BigInt(vocab.chars[ch] ?? 0);
      cmask[base * maxChars + j] = 1;
    });
  }));
  return { syll, chars, cmask, feat, mask, T, maxChars, featDim };
}

export function decodeWords(syllables, labels) {
  const words = [];
  syllables.forEach((syl, i) => {
    const prev = syllables[i - 1] ?? "";
    if (i === 0 || labels[i] === 0 || isPunctOnly(syl) || isPunctOnly(prev) || endsGlued(prev)
      || prev.includes("://") || syl.includes("://")) words.push(syl);
    else words[words.length - 1] += "_" + syl;
  });
  return words;
}

// Must match _MARK_RE in src/cunseg/infer.py: one mark per word, dot runs and emoji stay whole.
const MARKS = String.raw`!-\/:-@\[-\u0060\{-~\u00a1\u00ab\u00b7\u00bb\u00bf\u2010-\u2027\u2030-\u203b\u3001-\u301f`;
const MARK_RE = new RegExp(String.raw`\.{2,}|[${MARKS}]|[^${MARKS}]+`, "gu");

// Final words: decodeWords + forced B at line starts + the output step (new in v1.1.0).
export function outputWords(syllables, labels, breaks = new Set()) {
  let i = 0;
  return decodeWords(syllables, labels.map((l, k) => (breaks.has(k) ? 0 : l))).flatMap((w) => {
    const first = i;
    let size = syllables[i++].length;
    while (size < w.length) size += 1 + syllables[i++].length;
    if (isPunctOnly(w)) return syllables.slice(first, i).flatMap((s) => s.match(MARK_RE));
    const body = w.replace(/[…']+$/, "");
    return [body, ...w.slice(body.length)];
  });
}
