// CunSeg from Node.js with onnxruntime-node — implements docs/ONNX_CONTRACT.md.
// Run:  npm install onnxruntime-node   (in this folder), then: node example.mjs
// Optional args: node example.mjs [modelFile] [vocabFile]
//   node example.mjs                                   # balanced (recommended)
//   node example.mjs cun-seg-lite.onnx vocab-lite.json   # lite INT8 (nano: cun-seg-nano.onnx vocab-nano.json)
//   node example.mjs cun-seg-max.onnx vocab.json      # balanced FP32
import ort from "onnxruntime-node";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";
import { chunkSyllables, encodeBatch, lineStarts, outputWords, splitSyllables } from "./featurize.mjs";

const here = dirname(fileURLToPath(import.meta.url));
const modelDir = join(here, "..", "..", "models");
const modelFile = process.argv[2] ?? "cun-seg.onnx";
const vocabFile = process.argv[3] ?? (modelFile.includes("lite") ? "vocab-lite.json" : modelFile.includes("nano") ? "vocab-nano.json" : "vocab.json");
const vocab = JSON.parse(readFileSync(join(modelDir, vocabFile), "utf-8"));

const session = await ort.InferenceSession.create(join(modelDir, modelFile));
// onnxruntime-node does not expose input shapes via JS API, so probe:
// shipped artifacts are 6-feat; a graph with another width rejects the dummy
// run with "... Expected: N" — parse it and slice feats accordingly.
async function probeFeatDim() {
  const enc = encodeBatch([["học"]], vocab, 6);
  try {
    await session.run({
      syll_ids: new ort.Tensor("int64", enc.syll, [1, 1]),
      char_ids: new ort.Tensor("int64", enc.chars, [1, 1, enc.maxChars]),
      char_mask: new ort.Tensor("float32", enc.cmask, [1, 1, enc.maxChars]),
      feats: new ort.Tensor("float32", enc.feat, [1, 1, 6]),
      mask: new ort.Tensor("float32", enc.mask, [1, 1, 1]),
    });
    return 6;
  } catch (e) {
    const m = /Expected:\s*(\d+)/.exec(String(e?.message ?? e));
    return m ? Number(m[1]) : 6;
  }
}
const featDim = await probeFeatDim();

async function segment(text) {
  const sylls = splitSyllables(text);
  if (!sylls.length) return [];
  const breaks = lineStarts(text);
  const labels = [];
  for (const chunk of chunkSyllables(sylls, 512, breaks)) {
    const { syll, chars, cmask, feat, mask, T, maxChars } = encodeBatch([chunk], vocab, featDim);
    const out = await session.run({
      syll_ids: new ort.Tensor("int64", syll, [1, T]),
      char_ids: new ort.Tensor("int64", chars, [1, T, maxChars]),
      char_mask: new ort.Tensor("float32", cmask, [1, T, maxChars]),
      feats: new ort.Tensor("float32", feat, [1, T, featDim]),
      mask: new ort.Tensor("float32", mask, [1, T, 1]),
    });
    const logits = out.logits.data; // Float32Array [1, T, 2]
    for (let t = 0; t < chunk.length; t++) labels.push(logits[t * 2 + 1] > logits[t * 2] ? 1 : 0);
  }
  return outputWords(sylls, labels, breaks);
}

const samples = [
  "hà nội là thủ đô của việt nam",
  "Học sinh đi học bằng xe đạp.",
  "Tôi đang nghiên cứu trí tuệ nhân tạo ở Hà Nội.",
  "Bảo hiểm y tế hộ gia đình đóng theo mức tham chiếu năm 2026.",
];
for (const s of samples) console.log(`${s}\n  -> ${(await segment(s)).join(" ")}`);
