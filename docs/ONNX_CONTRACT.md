# CunSeg: what goes into the ONNX file and what to do with the result

You need this only to run the ONNX files in a runtime of your own. The library in `rust/` does all of it, on every
platform of [INTEGRATION.md](INTEGRATION.md), and is the reference: a program that follows this page gives the same words.
The code: `rust/src/neural.rs`.

The files are standard ONNX (opset 17) without custom operators. Text handling is not in the graph, because ONNX has
neither a dictionary for syllables nor the hash for unknown ones.

## Inputs

| name | dtype | shape | meaning |
|---|---|---|---|
| syll_ids | int64 | [batch, seq] | 0=PAD; 1..N = vocab.json.syll ids; ≥N+1 = hash bucket (below) |
| char_ids | int64 | [batch, seq, 16] | chars of the lowercased syllable (`low` in step 4), vocab.json.chars ids, 0=pad/unknown, truncated at 16 chars |
| char_mask | float32 | [batch, seq, 16] | 1 for real char positions |
| feats | float32 | [batch, seq, 6] | [has_digit, has_non_alnum, is_titlecase, is_upper, mixed_alnum, hyphenated], defined in step 4 (read the dim from the session input shape) |
| mask | float32 | [batch, seq, 1] | 1 for real syllables, 0 padding |

Dynamic axes: batch and seq. Fixed: char length 16.

## Text → model inputs (must match exactly)

Order at run time: steps 1, 2, 3, 5, 6, 4, 7. The numbers of steps 1 to 5 are the same as in earlier versions.
All positions and lengths count Unicode code points, not UTF-16 units or bytes. The regular expressions use
`\p{..}` classes and lookaround; every one of them also has a description in words.

### Terms

| Term | Meaning |
|---|---|
| letter | General_Category L (`\p{L}`) |
| alnum | letter or number: `[\p{L}\p{N}]` |
| word char | alnum or `_`: `[\p{L}\p{N}_]` |
| decimal digit | `\p{Nd}` |
| digit | Unicode `Numeric_Type` Decimal or Digit. This is `\p{Nd}` plus the chars of the list below (`²`, `①`; not `½`) |
| uppercase, lowercase char | the Unicode properties `Uppercase` and `Lowercase` (more than Lu and Ll) |
| cased char | uppercase, lowercase or General_Category Lt |
| upper string | at least one uppercase char, no lowercase and no Lt char |
| lower string | at least one lowercase char, no uppercase and no Lt char |
| title string | at least one cased char; uppercase and Lt chars never directly follow a cased char; lowercase chars always do (`Mai`, `Mở`) |
| lowercase(x) | the full Unicode mapping (`İ` becomes two chars, a final `Σ` becomes `ς`) |

Digits outside `\p{Nd}`: U+00B2–00B3, 00B9, 1369–1371, 19DA, 2070, 2074–2079, 2080–2089, 2460–2468, 2474–247C, 2488–2490, 24EA,
24F5–24FD, 24FF, 2776–277E, 2780–2788, 278A–2792, 10A40–10A43, 10E60–10E68, 11052–1105A, 1F100–1F10A.

Traps: `\w`, `\d` and `\s` differ between regex engines, so use the classes above. In Rust `char::is_alphabetic`
accepts more than letters. .NET regexes, and lookbehinds in Java, do not see a char above U+FFFF as one char.

### Steps

1. Unicode-normalize to **NFC**.
2. Split on whitespace runs: Unicode `White_Space` plus U+001C–U+001F (Python
   `\s`). U+FEFF is not whitespace, unlike in JavaScript. The parts are called tokens.
3. **Token → syllables (changed in v1.2.0).** Do 3a, then 3b and 3c on what 3a leaves. No character is lost:
   the syllables of a token, joined, are the token.

**3a. Parts that stay whole.** Only for a token of at most 2048 code points that contains `.`, `@` or `://`.
Search the token from left to right for `ATOM`; matches do not overlap. Each match is one syllable. The text
before, between and after the matches goes to 3b, each piece on its own. Every other token goes to 3b as one piece.

```
TAIL = (?:[^<>"`|{}“”()\[\]]|\([^()]*\))*(?:[\p{L}\p{N}_/#=&%+~\-]|\([^()]*\))
ATOM = (?:https?|ftp)://TAIL
     | www\.TAIL
     | [\p{L}\p{N}_.+\-]+@[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)+
     | (?<![\p{L}\p{N}_.@\-])[A-Za-z0-9\-]+(?:\.[A-Za-z0-9\-]+)*\.[a-z]{2,6}(?![\p{L}\p{N}_])(?:/(?:TAIL)?)?
     | (?<![\p{L}\p{N}_@])@[\p{L}\p{N}_]+(?:\.[\p{L}\p{N}_]+)*
```

The five lines are tried in this order at each position, greedy, case-sensitive. In words:

- `TAIL`: read chars and closed groups `(...)` without a parenthesis inside, until one of ``< > " ` | { } “ ” ) [ ]``, a `(` that opens
  no such group, or the end. Then go back to the last group, word char or one of `/ # = & % + ~ -`. If there is none, `TAIL` does not match.
- URL (`http://`, `https://`, `ftp://`, `www.`), then e-mail: word chars, `.`, `+` and `-` before the `@` (`trần.văn@gmail.com`), ASCII letters, digits and `-` in the host.
- Domain or file name: not after a word char, `.`, `@` or `-`. Labels of ASCII letters, digits and `-`, joined by dots. The
  match ends after the last label, not the first one, that starts with 2 to 6 letters `a-z` followed by no word char. A `/` and a `TAIL` may follow.
- Handle: `@` not after a word char or `@`, then word chars, then more groups of a dot and word chars.

**3b. Edges.** Detach the leading run of chars in the LEAD set
   and the trailing run of chars in the TRAIL set, each as one syllable;
   the remainder is the core. The exact sets (copy these, do not
   paraphrase — curly quotes and CJK brackets are included):
   LEAD = `([{“‘„‚‹「『《【〝"'` + "`" + `«*#`
   TRAIL = `.,;:?!)]}%”’›」』》】〞"»*` + "`"
   (Reference: `LEAD` / `TRAIL`.)
   Two exceptions keep one trailing char in the core (same convention as
   the native engine): a `%` right after an ASCII digit (`12,5%`), and a `.`
   right after a core that is exactly one of
   `BT Co Corp Dr Inc Ltd MISS MR MRS MS Miss Mr Mrs Ms Ng Prof St TBT TP TT Th Tp v.v`
   (`TP.`, `v.v.`). Reference: `edge_split` / `ABBREV_DOT`.

**3c. Cuts inside the core.** Only for a core with at least one alnum and at least one other char. Any other core is one
syllable. "Before", "after", "start" and "end" mean inside the core. Collect the cuts of
the three rules below and sort them by position; they never overlap. The syllables are the cut marks and the pieces between them. Drop empty pieces.

*Marks.* Scan from left to right. The first row that matches wins, then continue after the mark.

| Mark | Cut when |
|---|---|
| two or more `.` in a row | always, the run is one syllable |
| two or more `-` in a row | always, the run is one syllable |
| `.` | a char follows and it is not a word char |
| ``; ! ? … " “ ” „ « » ( ) [ ] { } \| < > = ` `` | always, one syllable per char |
| `, — – *` | not between two decimal digits |
| `:` | at the start: the core has 3 or more chars. Elsewhere: not between two decimal digits |
| `-` `+` | at the start, before a letter or a char of `[\p{Nl}\p{No}]` |
| `-` `/` | at the end, after a word char |
| U+2190–2BFF, U+1F000–1FAFF, U+FE0F | always; the mark is the whole run of these chars and U+200D, but U+200D cannot start it |

```
CUT = \.{2,}|-{2,}|\.(?=[^\p{L}\p{N}_])|[;!?…"“”„«»()\[\]{}|<>=`]
    | (?<!\p{Nd})[,—–*]|[,—–*](?!\p{Nd})
    | (?<=\P{Nd}):|^:(?=..)|(?<=\p{Nd}):(?!\p{Nd})
    | ^[\-+](?=[\p{L}\p{Nl}\p{No}])|(?<=[\p{L}\p{N}_])[\-/]$
    | [\u2190-\u2bff\u{1f000}-\u{1faff}\ufe0f][\u2190-\u2bff\u{1f000}-\u{1faff}\ufe0f\u200d]*
```

The slash and dot rules use `left` and `right`: the longest runs of letters directly before and after the mark, both possibly empty.

*Slash.* For each `/` that is not the first or last char of the core:

1. No cut if the char directly after `right` is `-` (`115/2015/nđ-cp`).
2. `word` = `left` has 2 or more letters and is a lower string, or `right` has 2 or more letters and is a lower string.
3. Cut if `left` and `right` both have 2 or more letters, and `word` is true or the core has no digit (`và/hoặc`, `TCP/IP`).
4. Cut if `word` is true, and the char before the slash is one of `0123456789%` or the char after it is a digit (`30%/năm`).
5. Otherwise no cut (`km/h`, `24/7`, `A/B`, `15/2020/NĐ-CP`).

*Dot.* For each `.` that is not the last char of the core; `head` is the core before the dot:

1. If `left` has 2 or more letters, is not an upper string, and lowercase(`left`) contains one of
   `aàáãảạăằắẵẳặâầấẫẩậeèéẽẻẹêềếễểệiìíĩỉịoòóõỏọôồốỗổộơờớỡởợuùúũủụưừứữửựyỳýỹỷỵ`:
   - `right` starts with an uppercase char: cut if `right` is not an upper string, or is one letter outside ASCII (`đẹp.Mai`, not `đẹp.MAI`);
   - otherwise cut if `right` is not empty, `left` or `right` has a char outside ASCII, and `right` is not exactly one of
     `doc docx xls xlsx ppt pptx pdf txt csv jpg jpeg png gif zip rar mp3 mp4 html exe apk psd ai com vn net org` (`ông.bà`, not `main.py`, not `bài.pdf`).
2. Otherwise cut if `right` has 2 or more letters and is a title string, and every char of `head` is a digit or `head` is empty (`1.Mở`, not `TP.Huế`).

A number glued to its unit is one syllable: `50m2`, `5km/h`, `20.000đ`, `2tỷ`. There is no rule for units.

| Token | Syllables |
|---|---|
| `đẹp.Mai` `1.Mở` | `đẹp` `.` `Mai`, `1` `.` `Mở` |
| `TP.HCM` `Mr.Vũ` `U.S.A` | unchanged |
| `đi,về` `1,5` | `đi` `,` `về`, `1,5` |
| `và/hoặc` `đồng/tháng` | `và` `/` `hoặc`, `đồng` `/` `tháng` |
| `20.000đ` `5km/h` `50m2` | unchanged |
| `50m2/người` | `50m2` `/` `người` |
| `(https://a.vn/b_(c)).` | `(` `https://a.vn/b_(c)` `).` |
| `trần.văn@gmail.com,` `@ban.toi!` | `trần.văn@gmail.com` `,`, `@ban.toi` `!` |
| `quá❤️❤️` | `quá` `❤️❤️` |

4. **Syllable → ids and features (changed in v1.2.0).** The input is the syllable from the model view (step 6). The output keeps the original surface.
   1. `clean` = the syllable without U+00AD, U+200B, U+200C, U+200D, U+2060 and U+FEFF. If nothing is left, `clean` = the syllable itself:
      a syllable without any char (`char_mask` all 0) gives wrong output for the words around it.
   2. `low` = lowercase(NFC(`clean`)).
   3. Elongated spelling, only if `low` is not a key of `vocab.syll`. `short` = `low` with every run of 3 or more equal chars of
      `[\p{L}\p{Nl}\p{No}]` replaced by one of them. If that changed something, `short` is still not a key, it has 2 or more chars,
      and the first char of NFD(second-last char) equals its last char, remove the last char (`quáaaa` → `quáa` → `quá`).
      If `short` is a key now, `low` = `short`. If not, `low` stays as it was.
   4. `syll_id`: vocab hit of NFC(`low`), else `N+1 + (blake2b(utf8(NFC(low)),8B LE)
      mod hash_buckets)` where N=len(vocab.syll), hash_buckets from vocab.json.
   5. `char_ids`: the first 16 chars of `low`.
   6. `feats`, from `clean`:

| # | Name | 1 when |
|---|---|---|
| 0 | has_digit | a char is a digit |
| 1 | has_non_alnum | a char of lowercase(`clean`) is not alnum |
| 2 | is_titlecase | the first char is uppercase, and at least one of these is true: `clean` is not an upper string; the chars after the first are the same in `clean` and lowercase(`clean`) |
| 3 | is_upper | 2 or more chars and an upper string |
| 4 | mixed_alnum | a char is a digit and a char is a letter |
| 5 | hyphenated | a `-` that is not the first or last char |

5. Long text: chunk ≤512 syllables; prefer breaking after a `.`/`?`/`!`
   syllable once the chunk has ≥16 syllables. (Chunk boundaries can in
   principle change predictions at the seam; the rule above is the
   reference behavior — replicate it for parity.)
   **Line breaks (new in v1.1.0):** when the whitespace before a syllable
   contains a newline (`\n`), that syllable starts a new chunk and is always
   B, so no word spans two lines. Exception: if its first character is
   lowercase (Unicode `Lowercase` property) the newline is a soft wrap and
   counts as a space. Reference: `split_syllables`.
6. **Model view (new in v1.2.0).** In a text written in Title Every Word, rAnDoM case or ALL CAPS, capitals do not mark
   names. The model then gets the lowercase syllables. Decide this per chunk of step 5, and use the result only for step 4.
   Count over the syllables of the chunk that consist of letters only; `n` is their number:
   - the rest after the first letter is empty or a lower string: if the first letter is an uppercase char, `title` += 1, and if this
     syllable is not the first of the chunk and its lowercase is in FUNCTION, `lead` += 1;
   - else, the syllable is an upper string: `upper` += 1;
   - else, the syllable differs from its lowercase: `mixed` += 1 (`iPhone`; not `中文`, which has no case).

   Replace every syllable of the chunk by its lowercase if one of these holds:
   - `mixed` ≥ 3 and `mixed` ≥ 0.2 `n`;
   - `upper` ≥ 4 and `upper` ≥ 0.8 `n`;
   - `lead` ≥ 1 and `n` ≥ 5 and `title` ≥ 0.6 `n`.

   Integer forms such as 5 `mixed` ≥ `n` give the same result. FUNCTION =
   `bị bởi cho có các cách cùng của hoặc hơn khi không là mà một những nhiều nhất này nên nếu phải ra rất sau sẽ theo thì trong trên tại và vào về với xem đang đã được đến để ở`.
   Reference: `reads_lowercase`.
7. Batching: the shipped INT8 files are **statically** quantized (QDQ,
   fixed activation scales), so batched and batch=1 runs give identical
   labels.

Empty/whitespace-only input → empty output (do not call the model).

## Outputs

`logits` float32 [batch, seq, 2]: column 0 = B (begin word), 1 = I (continue).

Decoding: argmax per syllable (I only if logit 1 > logit 0), then force B for:

- the first syllable, and the first syllable of a new line (step 5);
- a punctuation-only syllable (no alnum char), and the syllable right after one;
- the syllable right after one that ends with `%` or `.` and has an alnum char (`12,5%`, `TP.`);
- a syllable that contains `://`, and the syllable right after one (new in v1.2.0).

There are no exceptions (changed in v1.2.0). Earlier versions let the argmax decide for `)`, `]`, `}`, `` ` `` and `**`.
Words = maximal B→I… runs, syllables joined with `_`, original surface preserved. Character offsets
(start of first syllable … end of last syllable, into the NFC text) are
derivable from step 3 spans. Reference: `words`.

**Output step (new in v1.1.0).** Applied to the decoded words, spans follow
the pieces; syllables and model inputs do not change.

1. A word without any alphanumeric char is split, syllable by syllable, into
   the matches of `\.{2,}|[M]|[^M]+`, where M = ASCII punctuation, `¡ « · » ¿`,
   U+2010–2027, U+2030–203B and U+3001–301F. Every mark is its own word
   (`),` → `)` `,`), a run of two or more dots stays whole (`...`), and so
   does a run of other symbols such as an emoji.
2. From any other word, the trailing `…` and `'` chars are taken off, each as
   its own word (`chờ…` → `chờ` `…`).

3. An initial keeps its dot (new in v1.3.0): a `.` that is a syllable of its own joins the word before it when that word is
   one uppercase char, nothing stands between the two, and the text goes on after the dot. `H. Nam` gives `H.` `Nam`; at
   the end of the text the dot stays a word (`nhóm A .`).

Nothing else is split or joined. Reference: `segment_offsets`.

## Artifact profiles (vocab pairing is contractual)

| ONNX file | Paired vocab | Notes |
|---|---|---|
| `cun-seg.onnx` (balanced, static INT8) | `vocab.json` | recommended |
| `cun-seg-max.onnx` (balanced FP32) | `vocab.json` | same architecture, no quantization |
| `cun-seg-lite.onnx` (lite, static INT8) | `vocab-lite.json` | smaller architecture AND hash space (1024 buckets) |
| `cun-seg-nano.onnx` (nano, static INT8) | `vocab-nano.json` | smallest/fastest (512 buckets) |

Feeding the wrong vocab to a graph does not raise — it silently produces
wrong ids for OOV syllables. `manifest.json` has the pairs, with SHA-256.

## Errors / edge cases

- Missing vocab.json next to the .onnx → fail fast before creating a session.
- Characters missing from chars vocab → id 0 (masked out by char_mask=0
  positions only when beyond the string; unknown real chars also get 0).
- Hyphenated tokens and mixed case: kept as single syllables;
  features carry digit/case signals.

## Golden vectors

`tests/golden.json` (generated from the shipped artifacts at release time):
cases with `text`, `syllables` (featurization), `labels` (new in v1.1.0: raw
argmax per syllable of the balanced model, before any forced B; use it to test
decoding without the model), `words` (neural balanced
end-to-end output), `words_native` (native engine output) and `spans`
(neural). A conforming neural implementation must match `words`/`spans`;
a native implementation must match `words_native`.

Characters that differ between two Unicode versions can give different results in two runtimes. The file above avoids them.


## Native compatibility mode (`cun-seg.bin`)

`mode="native"` is a faithful port of the Apache-2.0 RDRsegmenter; it was the
default until v1.2.1. Its artifact is `cun-seg.bin`: gzip-compressed
JSON containing the tokenize/segmentation rule tree (from `Model.RDR`),
the dictionaries (word list, locations, country/company/name sets,
abbreviations/exceptions), the tone-placement normalizer pairs, and the
pre-tokenizer regex list in reference order. Runtime behavior:

1. Pre-tokenize with the reference tokenizer rules (abbreviations and
   exceptions kept whole; URL/month/date/time/money/phone/number/special
   patterns split around matches; sentence joining per the reference).
   When several abbreviations or exceptions occur inside one token, the first
   in the order of the reference's Java `HashSet` wins (fixed in v1.1.0; before,
   the order changed from run to run, so `300km/s` could split two ways).
2. Apply the tone-placement normalizer to the joined sentence
   (`òa→oà`, `óa→oá`, `ùy→uỳ`, ...; output surfaces are normalized).
3. Initial longest-match segmentation against the dictionaries, then the
   RDR rule tree over 5-word/tag windows (`<W>`/`<T>` are the out-of-range
   sentinels), producing B/I tags per token.
4. Words are maximal B→I… runs joined with `_`; `segment_offsets` finds
   the token forms one after another in a copy of the NFC text that went
   through the same normalizer pairs (new in v1.1.0). Every pair keeps the
   length, so positions in the copy are positions in the NFC text. A form that
   the tokenizer cut inside a pair (`hóa@x.vn` → `hó`, `a@x.vn`) is found in
   the NFC text itself.

Measured exact agreement with the Java reference: 8,946/8,946 held-out
sentences, 44/44 challenge-category inputs, 3,000/3,000 token-ID lines
(checked again for v1.2.0 on the 8,946 sentences). The syllable splitting of
step 3 is for the neural models only; the native engine keeps the tokenizer of
the reference. One deliberate difference, since v1.1.0: `segment_words`,
and `segment_offsets` first map every Unicode space except the
newline (no-break space, U+3000, ...) to a plain space, one for one, while the
Java reference keeps it inside the token. The option
`normalize_surface` of the neural engine applies the same
tone-placement normalization to output syllables (also to the `text` of
`segment_offsets` spans, new in v1.1.0).
