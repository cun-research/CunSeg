// CunSeg featurization for Node.js — pure JS implementation of
// docs/ONNX_CONTRACT.md (reference: src/cunseg/features.py). No ONNX
// Runtime dependency, so parity can be verified with plain `node`:
//
//   node check_featurize.mjs     # compares against tests/golden.json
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

export function splitSyllables(text) {
  const out = [];
  // Python's \s: unlike JS it has U+001C-001F and U+0085 but not U+FEFF.
  for (const tok0 of text.normalize("NFC").split(/(?:[^\S\ufeff]|[\x1c-\x1f\x85])+/).filter(Boolean)) {
    let tok = tok0;
    let lead = "";
    while (tok.length && LEAD.has(tok[0])) { lead += tok[0]; tok = tok.slice(1); }
    let trail = "";
    while (tok.length && TRAIL.has(tok[tok.length - 1])) { trail = tok[tok.length - 1] + trail; tok = tok.slice(0, -1); }
    if (tok && trail && ((trail[0] === "%" && /[0-9]$/.test(tok)) || (trail[0] === "." && ABBREV_DOT.has(tok)))) {
      tok += trail[0]; trail = trail.slice(1);
    }
    if (lead) out.push(lead);
    if (tok) out.push(tok);
    if (trail) out.push(trail);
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
  const isUpper = /\p{Uppercase}/u.test(s) && !/[\p{Lowercase}\p{Lt}]/u.test(s);
  return [
    hasDigit ? 1 : 0,
    [...low].some((c) => !/[\p{L}\p{N}]/u.test(c)) ? 1 : 0,
    /^\p{Uppercase}/u.test(s) && (s.slice(1) === low.slice(1) || !isUpper) ? 1 : 0,
    [...s].length > 1 && isUpper ? 1 : 0,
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

export function encodeBatch(seqs, vocab, featDim = FEAT_DIM) {
  const maxChars = vocab.max_chars ?? 16;
  const T = Math.max(1, ...seqs.map((s) => s.length));
  const syll = new BigInt64Array(seqs.length * T);
  const chars = new BigInt64Array(seqs.length * T * maxChars);
  const cmask = new Float32Array(seqs.length * T * maxChars);
  const feat = new Float32Array(seqs.length * T * featDim);
  const mask = new Float32Array(seqs.length * T);
  const offset = 1 + Object.keys(vocab.syll).length;
  seqs.forEach((seq, b) => seq.forEach((s, t) => {
    const low = s.normalize("NFC").toLowerCase();
    const id = vocab.syll[low] ?? offset + hashBucket(low, vocab.hash_buckets);
    const base = b * T + t;
    syll[base] = BigInt(id);
    syllableFeats(s).slice(0, featDim).forEach((v, k) => { feat[base * featDim + k] = v; });
    mask[base] = 1;
    [...low].slice(0, maxChars).forEach((ch, j) => {
      chars[base * maxChars + j] = BigInt(vocab.chars[ch] ?? 0);
      cmask[base * maxChars + j] = 1;
    });
  }));
  return { syll, chars, cmask, feat, mask, T, maxChars, featDim };
}

// Markdown marks and closing brackets follow the model instead of the forced-B rule.
const GLUE_PREV = new Set(["`", "**"]);
const GLUE_CUR = new Set([")", "]", "}", "`", "**"]);

export function decodeWords(syllables, labels) {
  const words = [];
  syllables.forEach((syl, i) => {
    const prev = syllables[i - 1];
    const prevPunct = i > 0 && !GLUE_PREV.has(prev) && (isPunctOnly(prev) || endsGlued(prev));
    if (i === 0 || labels[i] === 0 || (isPunctOnly(syl) && !GLUE_CUR.has(syl)) || prevPunct) words.push(syl);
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
