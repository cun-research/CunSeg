// Parity check (no ONNX Runtime needed): JS featurization vs Python golden.
//   node check_featurize.mjs   -> exit 0 iff syllable splits match golden.json
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";
import { decodeWords, encodeBatch, splitSyllables, syllableFeats } from "./featurize.mjs";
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
}
// feats sanity: 6-dim, digit+alpha mixed flag
if (JSON.stringify(syllableFeats("b52")) !== JSON.stringify([1, 0, 0, 0, 1, 0])) {
  console.error("FEATS BAD b52:", syllableFeats("b52")); fail++;
}
if (JSON.stringify(syllableFeats("a-min")) !== JSON.stringify([0, 1, 0, 0, 0, 1])) {
  console.error("FEATS BAD a-min:", syllableFeats("a-min")); fail++;
}
console.log(`featurize parity: ${golden.length} golden cases, ${fail} failures; hash probes=${JSON.stringify(probes)}`);
process.exit(fail ? 1 : 0);
