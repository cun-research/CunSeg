# CunSeg inference contract (language-neutral)

Any runtime that implements this document produces identical segmentations
from the same `cun-seg.onnx` + `vocab.json`. The Python module
`src/cunseg/features.py` is the reference implementation.

## Deployment format decision

Evaluated options for putting preprocessing inside the model:

- **A. Standard ONNX + a small adapter (chosen).** The graph consumes integer
  ids/masks. Text→syllable splitting, NFC, vocab lookup and the stable OOV
  hash are ~100 lines in any language and are specified below bit-exactly.
- **B. Fully self-contained graph.** Not practical with standard operators:
  ONNX has no blake2b/hash op and no dictionary string→id lookup for an
  arbitrary syllable vocabulary, so the OOV scheme cannot be expressed
  without changing the model (and re-verifying quality).
- **C. ONNX Runtime Extensions / custom ops.** Its tokenizer ops target
  BPE/WordPiece text tokenizers, not syllable+hash featurization, and would
  tie consumers to a specific runtime build. Rejected: integration cost
  outweighs saving one small adapter file.
- **D. Native rule runtime + ONNX.** Unneeded; the neural model alone
  (1.7MB int8) already replaces the JVM stack.

Conclusion: preprocessing/postprocessing are **not** embedded in the graph;
there are **no custom operators**. Total consumer footprint = ONNX Runtime
for their platform + cun-seg.onnx (~2.1MB static INT8; 0.7MB nano) + vocab.json.

## Inputs

| name | dtype | shape | meaning |
|---|---|---|---|
| syll_ids | int64 | [batch, seq] | 0=PAD; 1..N = vocab.json.syll ids; ≥N+1 = hash bucket (below) |
| char_ids | int64 | [batch, seq, 16] | chars of NFC-lowercased syllable, vocab.json.chars ids, 0=pad/unknown, truncated at 16 chars |
| char_mask | float32 | [batch, seq, 16] | 1 for real char positions |
| feats | float32 | [batch, seq, 6] | [has_digit, has_non_alnum, is_titlecase, is_upper, mixed_alnum, hyphenated] on the raw syllable (read the dim from the session input shape) |
| mask | float32 | [batch, seq, 1] | 1 for real syllables, 0 padding |

Dynamic axes: batch and seq. Fixed: char length 16.

## Text → syllables (must match exactly)

1. Unicode-normalize to **NFC**.
2. Split on whitespace runs.
3. Per whitespace token: detach the leading run of chars in the LEAD set
   and the trailing run of chars in the TRAIL set, each as one syllable;
   the remainder is one syllable. The exact sets (copy these, do not
   paraphrase — curly quotes and CJK brackets are included):
   LEAD = `([{“‘„‚‹「『《【〝"'` + "`" + `«*#`
   TRAIL = `.,;:?!)]}%”’›」』》】〞"»*` + "`"
   (Reference: `_LEAD_PUNCT` / `_TRAIL_PUNCT` in features.py.)
   Two exceptions keep one trailing char in the remainder (same convention as
   the native engine): a `%` right after an ASCII digit (`12,5%`), and a `.`
   right after a remainder that is exactly one of
   `BT Co Corp Dr Inc Ltd MISS MR MRS MS Miss Mr Mrs Ms Ng Prof St TBT TP TT Th Tp v.v`
   (`TP.`, `v.v.`). Reference: `token_edges` / `ABBREV_DOT` in features.py.
4. Lowercase (Unicode-aware) for lookup/char ids only; keep original surface
   for output. `syll_id`: vocab hit, else `N+1 + (blake2b(utf8(lower),8B LE)
   mod hash_buckets)` where N=len(vocab.syll), hash_buckets from vocab.json.
5. Long text: chunk ≤512 syllables; prefer breaking after a `.`/`?`/`!`
   syllable once the chunk has ≥16 syllables. (Chunk boundaries can in
   principle change predictions at the seam; the rule above is the
   reference behavior — replicate it for parity.)
6. Batching: the shipped INT8 files are **statically** quantized (QDQ,
   fixed activation scales), so batched and batch=1 runs give identical
   labels. The reference wrapper runs one chunk per call — on CPU batching
   is not faster.

Empty/whitespace-only input → empty output (do not call the model).

## Outputs

`logits` float32 [batch, seq, 2]: column 0 = B (begin word), 1 = I (continue).

Decoding: argmax per syllable, then force B for: first syllable, any
punctuation-only syllable (no alphanumeric chars), and any syllable
immediately after a punctuation-only syllable or after a syllable that ends
with a kept `%`/`.` from step 3 (`12,5%`, `TP.`). Words = maximal B→I… runs,
syllables joined with `_`, original surface preserved. Character offsets
(start of first syllable … end of last syllable, into the NFC text) are
derivable from step 3 spans.

## Artifact profiles (vocab pairing is contractual)

| ONNX file | Paired vocab | Notes |
|---|---|---|
| `cun-seg.onnx` (balanced, static INT8) | `vocab.json` | recommended |
| `cun-seg-max.onnx` (balanced FP32) | `vocab.json` | same architecture, no quantization |
| `cun-seg-lite.onnx` (lite, static INT8) | `vocab-lite.json` | smaller architecture AND hash space (1024 buckets) |
| `cun-seg-nano.onnx` (nano, static INT8) | `vocab-nano.json` | smallest/fastest (512 buckets) |

Feeding the wrong vocab to a graph does not raise — it silently produces
wrong ids for OOV syllables. `manifest.json` declares the pairing per
profile (with SHA-256). The Python wrapper enforces it via
`Segmenter(profile=...)`; other runtimes must pair files the same way.

## Errors / edge cases

- Missing vocab.json next to the .onnx → fail fast before creating a session.
- Characters missing from chars vocab → id 0 (masked out by char_mask=0
  positions only when beyond the string; unknown real chars also get 0).
- Numbers, hyphenated tokens, mixed case: kept as single syllables;
  features carry digit/case signals.

## Golden vectors

`tests/golden.json` (generated from the shipped artifacts at release time):
cases with `text`, `syllables` (featurization), `words` (neural balanced
end-to-end output), `words_native` (native engine output) and `spans`
(neural). A conforming neural implementation must match `words`/`spans`;
a native implementation must match `words_native`.


## Native compatibility mode (`cun-seg.bin`)

The default engine in the Python wrapper is a faithful port of the
Apache-2.0 RDRsegmenter. Its artifact is `cun-seg.bin`: gzip-compressed
JSON containing the tokenize/segmentation rule tree (from `Model.RDR`),
the dictionaries (word list, locations, country/company/name sets,
abbreviations/exceptions), the tone-placement normalizer pairs, and the
pre-tokenizer regex list in reference order. Runtime behavior:

1. Pre-tokenize with the reference tokenizer rules (abbreviations and
   exceptions kept whole; URL/month/date/time/money/phone/number/special
   patterns split around matches; sentence joining per the reference).
2. Apply the tone-placement normalizer to the joined sentence
   (`òa→oà`, `óa→oá`, `ùy→uỳ`, ...; output surfaces are normalized).
3. Initial longest-match segmentation against the dictionaries, then the
   RDR rule tree over 5-word/tag windows (`<W>`/`<T>` are the out-of-range
   sentinels), producing B/I tags per token.
4. Words are maximal B→I… runs joined with `_`; `segment_offsets` maps
   token forms back to the original text sequentially (normalized forms
   are located via their inverse-normalized variants when needed).

Measured exact agreement with the Java reference: 8,946/8,946 held-out
sentences, 44/44 challenge-category inputs, 3,000/3,000 CunLM token-ID
lines. The neural ONNX engine above remains available with
`mode="neural"`; its `normalize_surface=True` option applies the same
tone-placement normalization to output syllables.
