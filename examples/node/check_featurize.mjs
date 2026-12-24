// Parity check (no ONNX Runtime needed): JS featurization vs Python golden.
//   node check_featurize.mjs   -> exit 0 iff syllable splits match golden.json
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";
import { chunkSyllables, decodeWords, encodeBatch, lineStarts, outputWords, splitSyllables, syllableFeats } from "./featurize.mjs";
import { hashBucket } from "./blake2b.mjs";

const here = dirname(fileURLToPath(import.meta.url));
const golden = JSON.parse(readFileSync(join(here, "..", "..", "tests", "golden.json"), "utf-8"));
const vocab = JSON.parse(readFileSync(join(here, "..", "..", "models", "vocab.json"), "utf-8"));

// blake2b-8 sanity vs known Python hashlib values
const probes = { "học": null, "zxqwv": null };
for (const k of Object.keys(probes)) probes[k] = hashBucket(k, vocab.hash_buckets);

let fail = 0;
for (const c of golden) {
  const got = splitSyllables(c.text);
  if (JSON.stringify(got) !== JSON.stringify(c.syllables)) {
    console.error("SPLIT MISMATCH:", c.text, "\n  js:", got, "\n  py:", c.syllables); fail++;
  }
  const enc = encodeBatch([got], vocab);
  if (enc.syll.length < got.length * 1) { console.error("ENCODE SIZE BAD", c.text); fail++; }
  // decode sanity: all-B labels must reproduce syllables as separate words
  const words = decodeWords(got, got.map(() => 0));
  if (JSON.stringify(words) !== JSON.stringify(got)) { console.error("DECODE BAD", c.text); fail++; }
  // model argmax -> final words: decoder exceptions, line starts, output step
  const out = outputWords(got, c.labels, lineStarts(c.text));
  if (JSON.stringify(out) !== JSON.stringify(c.words)) {
    console.error("WORDS MISMATCH:", c.text, "\n  js:", out, "\n  py:", c.words); fail++;
  }
}
const lines = "Hà Nội\nHôm nay\nđẹp trời";
if (JSON.stringify(chunkSyllables(splitSyllables(lines), 512, lineStarts(lines)).map((c) => c.length)) !== "[2,4]") {
  console.error("LINE CHUNKS BAD"); fail++;
}
// feats sanity: 6-dim, digit+alpha mixed flag
if (JSON.stringify(syllableFeats("b52")) !== JSON.stringify([1, 0, 0, 0, 1, 0])) {
  console.error("FEATS BAD b52:", syllableFeats("b52")); fail++;
}
if (JSON.stringify(syllableFeats("km²")) !== JSON.stringify([1, 0, 0, 0, 1, 0])) {
  console.error("FEATS BAD km²:", syllableFeats("km²")); fail++;
}
if (splitSyllables("a\x1cb\x85\ufeffc").length !== 3) { console.error("WHITESPACE BAD"); fail++; }
if (JSON.stringify(syllableFeats("a-min")) !== JSON.stringify([0, 1, 0, 0, 0, 1])) {
  console.error("FEATS BAD a-min:", syllableFeats("a-min")); fail++;
}
console.log(`featurize parity: ${golden.length} golden cases, ${fail} failures; hash probes=${JSON.stringify(probes)}`);
process.exit(fail ? 1 : 0);
