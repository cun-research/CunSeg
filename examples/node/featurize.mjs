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

export function splitSyllables(text) {
  const out = [];
  for (const tok0 of text.normalize("NFC").split(/\s+/).filter(Boolean)) {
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

export const isPunctOnly = (s) => s.length > 0 && ![...s].some((c) => /[\p{L}\p{N}]/u.test(c));
// "12,5%" / "TP.": the next syllable always starts a new word.
export const endsGlued = (s) => s.length > 1 && "%.".includes(s[s.length - 1]) && !isPunctOnly(s);

export function syllableFeats(s) {
  const low = s.toLowerCase();
  const hasDigit = /\d/.test(s);
  const hasAlpha = /[\p{L}]/u.test(s);
  return [
    hasDigit ? 1 : 0,
    [...low].some((c) => !/[\p{L}\p{N}]/u.test(c)) ? 1 : 0,
    s.length > 0 && s[0].toUpperCase() === s[0] && (s.slice(1) === low.slice(1) || s !== s.toUpperCase()) && s[0].toLowerCase() !== s[0] ? 1 : 0,
    s.length > 1 && s === s.toUpperCase() && s !== low ? 1 : 0,
    hasDigit && hasAlpha ? 1 : 0,
    s.slice(1, -1).includes("-") ? 1 : 0,
  ];
}

// Chunking must match the Python wrapper (_chunks in src/cunseg/infer.py):
// break after .?! once the chunk has >=16 syllables, hard limit 512.
export function chunkSyllables(sylls, limit = 512) {
  const out = [];
  let cur = [];
  for (const s of sylls) {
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

export function decodeWords(syllables, labels) {
  const words = [];
  syllables.forEach((syl, i) => {
    const prevPunct = i > 0 && (isPunctOnly(syllables[i - 1]) || endsGlued(syllables[i - 1]));
    if (i === 0 || labels[i] === 0 || isPunctOnly(syl) || prevPunct) words.push(syl);
    else words[words.length - 1] += "_" + syl;
  });
  return words;
}
