//! The neural models: syllables, model inputs and words exactly as in docs/ONNX_CONTRACT.md of CunSeg.
use crate::{bad, Result, WordSpan};
use cun_core::unicode::{isdigit, is_alnum as alnum, is_digit as decimal, is_letter as letter, is_space, is_title as titlecase, nfc};
use cun_core::{Isa, Net, Scratch};
use std::{collections::HashMap, sync::Arc};
use unicode_normalization::UnicodeNormalization;

/// Syllables per call of the model.
const LIMIT: usize = 512;

const LEAD: &str = "([{“‘„‚‹「『《【〝\"'`«*#";
const TRAIL: &str = ".,;:?!)]}%”’›」』》】〞\"»*`";
const ABBREV_DOT: &str = " BT Co Corp Dr Inc Ltd MISS MR MRS MS Miss Mr Mrs Ms Ng Prof St TBT TP TT Th Tp v.v ";
const FILE_EXT: &str = " doc docx xls xlsx ppt pptx pdf txt csv jpg jpeg png gif zip rar mp3 mp4 html exe apk psd ai com vn net org ";
const VOWELS: &str = "aàáãảạăằắẵẳặâầấẫẩậeèéẽẻẹêềếễểệiìíĩỉịoòóõỏọôồốỗổộơờớỡởợuùúũủụưừứữửựyỳýỹỷỵ";
const FUNCTION: &str = " bị bởi cho có các cách cùng của hoặc hơn khi không là mà một những nhiều nhất này nên nếu \
    phải ra rất sau sẽ theo thì trong trên tại và vào về với xem đang đã được đến để ở ";

fn listed(list: &str, word: &str) -> bool { list.contains(&format!(" {word} ")) }
fn string(c: &[char]) -> String { c.iter().collect() }

fn word(c: char) -> bool { alnum(c) || c == '_' }
fn letter_like(c: char) -> bool { alnum(c) && !decimal(c) }
fn is_upper(s: &[char]) -> bool { s.iter().any(|c| c.is_uppercase()) && !s.iter().any(|&c| c.is_lowercase() || titlecase(c)) }
fn is_lower(s: &[char]) -> bool { s.iter().any(|c| c.is_lowercase()) && !s.iter().any(|&c| c.is_uppercase() || titlecase(c)) }
/// Capitals only open a cased run, lowercase letters only continue one.
fn is_title(s: &[char]) -> bool {
    let (mut inside, mut any) = (false, false);
    for &c in s {
        let (up, low) = (c.is_uppercase() || titlecase(c), c.is_lowercase());
        if (up && inside) || (low && !inside) { return false; }
        inside = up || low;
        any |= inside;
    }
    any
}

// ---- step 3a: URL, email, domain or file name, @handle ----

fn starts(t: &[char], i: usize, s: &str) -> bool { s.chars().enumerate().all(|(k, c)| t.get(i + k) == Some(&c)) }
fn run(t: &[char], mut i: usize, ok: impl Fn(char) -> bool) -> usize { while i < t.len() && ok(t[i]) { i += 1; } i }
fn host(c: char) -> bool { c.is_ascii_alphanumeric() || c == '-' }

/// TAIL: chars and (groups); the end is the last group, word char or one of /#=&%+~-
fn tail(t: &[char], mut i: usize) -> Option<usize> {
    let mut end = None;
    while i < t.len() {
        if t[i] == '(' {
            let j = run(t, i + 1, |c| c != '(' && c != ')');
            if t.get(j) != Some(&')') { break; }
            i = j + 1;
            end = Some(i);
        } else if "<>\"`|{}“”)[]".contains(t[i]) {
            break;
        } else {
            i += 1;
            if word(t[i - 1]) || "/#=&%+~-".contains(t[i - 1]) { end = Some(i); }
        }
    }
    end
}

fn atom(t: &[char], i: usize) -> Option<usize> {
    for p in ["https://", "http://", "ftp://", "www."] {
        if starts(t, i, p) { if let Some(e) = tail(t, i + p.len()) { return Some(e); } }
    }
    let at = run(t, i, |c| word(c) || ".+-".contains(c));
    if at > i && t.get(at) == Some(&'@') {
        let first = run(t, at + 1, host);
        let mut e = first;
        while t.get(e) == Some(&'.') && run(t, e + 1, host) > e + 1 { e = run(t, e + 1, host); }
        if first > at + 1 && e > first { return Some(e); }
    }
    let prev = if i > 0 { t[i - 1] } else { ' ' };
    if !word(prev) && !".@-".contains(prev) {
        // the last label with 2-6 lowercase letters and no word char after them
        let (mut j, mut best) = (run(t, i, host), None);
        while j > i && t.get(j) == Some(&'.') && run(t, j + 1, host) > j + 1 {
            let e = run(t, j + 1, |c| c.is_ascii_lowercase());
            if (2..=6).contains(&(e - j - 1)) && !t.get(e).is_some_and(|&c| word(c)) { best = Some(e); }
            j = run(t, j + 1, host);
        }
        if let Some(e) = best {
            return Some(if t.get(e) == Some(&'/') { tail(t, e + 1).unwrap_or(e + 1) } else { e });
        }
    }
    if t[i] == '@' && !word(prev) && prev != '@' {
        let mut e = run(t, i + 1, word);
        if e > i + 1 {
            while t.get(e) == Some(&'.') && run(t, e + 1, word) > e + 1 { e = run(t, e + 1, word); }
            return Some(e);
        }
    }
    None
}

// ---- step 3c: cuts inside the core ----

/// Length of the mark that is cut at c[k], 0 = none.
fn mark(c: &[char], k: usize) -> usize {
    let symbol = |x: char| matches!(x, '\u{2190}'..='\u{2bff}' | '\u{1f000}'..='\u{1faff}' | '\u{fe0f}');
    let (prev, next) = (k.checked_sub(1).map(|p| c[p]), c.get(k + 1).copied());
    let between_digits = prev.is_some_and(decimal) && next.is_some_and(decimal);
    match c[k] {
        x @ ('.' | '-') if next == Some(x) => run(c, k, |y| y == x) - k,
        '.' if next.is_some_and(|n| !word(n)) => 1,
        x if ";!?…\"“”„«»()[]{}|<>=`".contains(x) => 1,
        ',' | '—' | '–' | '*' if !between_digits => 1,
        ':' if (k > 0 || c.len() > 2) && !between_digits => 1,
        '-' | '+' if k == 0 && next.is_some_and(letter_like) => 1,
        '-' | '/' if next.is_none() && prev.is_some_and(word) => 1,
        x if symbol(x) => run(c, k, |y| symbol(y) || y == '\u{200d}') - k,
        _ => 0,
    }
}

/// "đẹp.Mai", "1.Mở": the dot ends a sentence or a list number. Not "TP.HCM", "Mr.Vũ", "U.S.A", "main.py".
fn sentence_dot(left: &[char], right: &[char], head: &[char]) -> bool {
    if left.len() > 1 && !is_upper(left) && string(left).to_lowercase().chars().any(|c| VOWELS.contains(c)) {
        if right.first().is_some_and(|c| c.is_uppercase()) { return !is_upper(right) || (right.len() == 1 && !right[0].is_ascii()); }
        return !right.is_empty() && !left.iter().chain(right).all(char::is_ascii) && !listed(FILE_EXT, &string(right));
    }
    right.len() > 1 && is_title(right) && head.iter().all(|&c| isdigit(c))
}

fn slash(c: &[char], k: usize, left: &[char], right: &[char], has_digit: bool) -> bool {
    if c.get(k + 1 + right.len()) == Some(&'-') { return false; }
    let (l, r) = (left.len() > 1, right.len() > 1);
    let lower = (l && is_lower(left)) || (r && is_lower(right));
    (l && r && (lower || !has_digit)) || (lower && (c[k - 1].is_ascii_digit() || c[k - 1] == '%' || isdigit(c[k + 1])))
}

/// (start, end) of every mark cut out of the core, in order.
fn cuts(c: &[char]) -> Vec<(usize, usize)> {
    let mut out = vec![];
    let mut k = 0;
    while k < c.len() {
        let n = mark(c, k);
        if n > 0 { out.push((k, k + n)); }
        k += n.max(1);
    }
    let has_digit = c.iter().any(|&x| isdigit(x));
    for k in 0..c.len() - 1 {
        if c[k] != '.' && c[k] != '/' { continue; }
        let mut a = k;
        while a > 0 && letter(c[a - 1]) { a -= 1; }
        let (left, right) = (&c[a..k], &c[k + 1..run(c, k + 1, letter)]);
        if if c[k] == '.' { sentence_dot(left, right, &c[..k]) } else { k > 0 && slash(c, k, left, right, has_digit) } { out.push((k, k + 1)); }
    }
    out.sort();
    out
}

// ---- step 3 ----

/// A piece `from..to` of a token without atoms: LEAD run, core with its cuts, TRAIL run.
fn edge_split(token: &[char], from: usize, to: usize, push: &mut impl FnMut(usize, usize)) {
    let t = &token[from..to];
    let i = run(t, 0, |c| LEAD.contains(c));
    let mut j = t.len();
    while j > i && TRAIL.contains(t[j - 1]) { j -= 1; }
    if i < j && j < t.len() && ((t[j] == '%' && t[j - 1].is_ascii_digit()) || (t[j] == '.' && listed(ABBREV_DOT, &string(&t[i..j])))) { j += 1; }
    push(from, from + i);
    let (core, mut p) = (&t[i..j], i);
    if core.iter().any(|&c| alnum(c)) && !core.iter().all(|&c| alnum(c)) {
        for (s, e) in cuts(core) { push(from + p, from + i + s); push(from + i + s, from + i + e); p = i + e; }
    }
    push(from + p, from + j);
    push(from + j, to);
}

pub struct Syll<'t> { pub text: &'t str, pub start: usize, pub end: usize, new_line: bool }

/// Syllables of a text in NFC form. `new_line`: opens a line, and that line does not start with a lowercase letter.
pub fn split_syllables(text: &str) -> Vec<Syll<'_>> {
    let mut out: Vec<Syll> = Vec::with_capacity(text.len() / 5);
    let (mut start, mut new_line, mut rest) = (0, false, text);
    while let Some(c) = rest.chars().next() {
        if is_space(c) {
            new_line |= c == '\n';
            start += 1;
            rest = &rest[c.len_utf8()..];
            continue;
        }
        let token = &rest[..rest.find(is_space).unwrap_or(rest.len())];
        rest = &rest[token.len()..];
        let mut add = |text, start, end| {
            let breaks = std::mem::take(&mut new_line) && !out.is_empty() && !str::starts_with(text, |c: char| c.is_lowercase() && !titlecase(c));
            out.push(Syll { text, start, end, new_line: breaks });
        };
        if token.chars().all(alnum) {
            let n = token.chars().count();
            add(token, start, start + n);
            start += n;
            continue;
        }
        let t: Vec<char> = token.chars().collect();
        let mut byte = 0;
        let mut push = |from: usize, to: usize| if from < to {
            let len = t[from..to].iter().map(|c| c.len_utf8()).sum::<usize>();
            add(&token[byte..byte + len], start + from, start + to);
            byte += len;
        };
        let mut p = 0;
        if t.len() <= 2048 && (token.contains(['.', '@']) || token.contains("://")) {
            let mut i = 0;
            while i < t.len() {
                let Some(e) = atom(&t, i) else { i += 1; continue };
                if p < i { edge_split(&t, p, i, &mut push); }
                push(i, e);
                (p, i) = (e, e);
            }
        }
        if p < t.len() { edge_split(&t, p, t.len(), &mut push); }
        start += t.len();
    }
    out
}

// ---- steps 6 and 4: model view, ids and features ----

/// Title Every Word, rAnDoM and ALL CAPS text: the model gets the lowercase syllables, the output keeps the surface.
fn reads_lowercase(sylls: &[&str]) -> bool {
    let (mut n, mut title, mut mixed, mut lead, mut upper) = (0, 0, 0, 0, 0);
    for (i, s) in sylls.iter().enumerate() {
        let c: Vec<char> = s.chars().collect();
        if !c.iter().all(|&x| letter(x)) { continue; }
        n += 1;
        if c.len() == 1 || is_lower(&c[1..]) {
            if c[0].is_uppercase() {
                title += 1;
                if i > 0 && listed(FUNCTION, &s.to_lowercase()) { lead += 1; }
            }
        } else if is_upper(&c) { upper += 1 } else if *s != s.to_lowercase() { mixed += 1 }   // not 中文: no case
    }
    mixed >= 3 && 5 * mixed >= n || upper >= 4 && 5 * upper >= 4 * n || lead > 0 && n >= 5 && 5 * title >= 3 * n
}

fn syllable_feats(s: &str) -> [f32; 6] {
    let c: Vec<char> = s.chars().collect();
    let low: Vec<char> = s.to_lowercase().chars().collect();
    let (d, a) = (c.iter().any(|&x| isdigit(x)), c.iter().any(|&x| letter(x)));
    let title = c.first().is_some_and(|x| x.is_uppercase()) && (c[1..] == low[1..] || !is_upper(&c));
    [d, low.iter().any(|&x| !alnum(x)), title, c.len() > 1 && is_upper(&c), d && a, c.len() > 2 && c[1..c.len() - 1].contains(&'-')]
        .map(|x| if x { 1.0 } else { 0.0 })
}

#[derive(serde::Deserialize)]
struct Vocab { syll: HashMap<String, usize>, chars: HashMap<char, usize>, hash_buckets: u64, max_chars: usize }

impl Vocab {
    /// Lookup form: lowercase; "quáaaa" becomes "quá" when only that is a known syllable.
    fn lower(&self, clean: &str) -> String {
        let low = nfc(clean).to_lowercase();
        if self.syll.contains_key(&low) { return low; }
        let c: Vec<char> = low.chars().collect();
        let (mut short, mut k) = (vec![], 0);
        while k < c.len() {
            let e = run(&c, k, |x| x == c[k]);
            short.extend(if e - k > 2 && letter_like(c[k]) { &c[k..k + 1] } else { &c[k..e] });
            k = e;
        }
        if short.len() < c.len() && !self.syll.contains_key(&string(&short)) {
            let last = short[short.len() - 1];
            if string(&short[short.len().saturating_sub(2)..]).nfd().next() == Some(last) { short.pop(); }
        }
        let short = string(&short);
        if self.syll.contains_key(&short) { short } else { low }
    }

    /// Model inputs of one syllable.
    fn encode(&self, s: &str, feats: usize) -> cun_core::Syllable {
        let mut clean: String = s.chars().filter(|c| !matches!(c, '\u{ad}' | '\u{200b}'..='\u{200d}' | '\u{2060}' | '\u{feff}')).collect();
        if clean.is_empty() { clean = s.to_string(); }
        let low = self.lower(&clean);
        let key = nfc(&low);
        cun_core::Syllable {
            id: self.syll.get(&*key).copied().unwrap_or_else(|| cun_core::hash_id(&key, self.syll.len(), self.hash_buckets)),
            chars: low.chars().take(self.max_chars).map(|c| self.chars.get(&c).copied().unwrap_or(0)).collect(),
            feats: syllable_feats(&clean)[..feats.min(6)].to_vec(), // files of version 1.0 read 4
        }
    }
}

// ---- decoding ----

fn punct_only(s: &str) -> bool { !s.chars().any(alnum) }
fn ends_glued(s: &str) -> bool { s.ends_with(['%', '.']) && !punct_only(s) }
/// Marks that stand alone in the output.
fn single(c: char) -> bool {
    c.is_ascii_punctuation() || matches!(c, '¡' | '«' | '·' | '»' | '¿' | '\u{2010}'..='\u{2027}' | '\u{2030}'..='\u{203b}' | '\u{3001}'..='\u{301f}')
}

/// Spelling of the rule engine: the tone mark on the last vowel.
pub fn normalize(word: &mut String) {
    const PAIRS: [(&str, &str); 16] = [("òa", "oà"), ("óa", "oá"), ("ỏa", "oả"), ("õa", "oã"), ("ọa", "oạ"), ("òe", "oè"), ("óe", "oé"), ("ỏe", "oẻ"),
        ("õe", "oẽ"), ("ọe", "oẹ"), ("ùy", "uỳ"), ("úy", "uý"), ("ủy", "uỷ"), ("ũy", "uỹ"), ("ụy", "uỵ"), ("Ủy", "Uỷ")];
    for (from, to) in PAIRS { if word.contains(from) { *word = word.replace(from, to); } }
}

/// The words of syllables and `joins`: does the model join a syllable to the one before it? Calls
/// `word(its syllables, bytes at the end that are words of their own, last word of the text)`.
fn words(sylls: &[Syll], joins: &[bool], word: &mut impl FnMut(&[Syll], usize, bool)) {
    let mut from = 0;
    for i in 1..=sylls.len() {
        if i < sylls.len() {
            let (prev, s) = (sylls[i - 1].text, sylls[i].text);
            if joins[i] && !sylls[i].new_line && !punct_only(s) && !punct_only(prev) && !ends_glued(prev) && !prev.contains("://") && !s.contains("://") { continue; }
        }
        // "…" and "'" at the end are words of their own
        let last = sylls[i - 1].text;
        word(&sylls[from..i], if punct_only(last) { 0 } else { last.len() - last.trim_end_matches(['…', '\'']).len() }, i == sylls.len());
        from = i;
    }
}

struct Model { net: Net, vocab: Vocab }

/// Neural model; `clone()` shares it and gives another thread its own memory.
pub struct Neural { model: Arc<Model>, scratch: Scratch }

impl Clone for Neural { fn clone(&self) -> Self { Neural { model: self.model.clone(), scratch: Scratch::default() } } }

impl Neural {
    pub fn from_bytes(onnx: &[u8], vocab: &[u8], isa: Isa) -> Result<Self> {
        let vocab: Vocab = serde_json::from_slice(vocab).map_err(|e| bad(format!("vocab: {e}")))?;
        if vocab.hash_buckets == 0 { return Err(bad("vocab: hash_buckets")); }
        Ok(Neural { model: Arc::new(Model { net: Net::load_for(onnx, isa)?, vocab }), scratch: Scratch::default() })
    }

    fn joins(&mut self, sylls: &[Syll]) -> Result<Vec<bool>> {
        let mut out = Vec::with_capacity(sylls.len());
        while out.len() < sylls.len() {
            let from = out.len();
            let mut to = from + 1;
            while to < sylls.len() && to - from < LIMIT && !sylls[to].new_line && !(to - from >= 16 && matches!(sylls[to - 1].text, "." | "?" | "!")) { to += 1; }
            let chunk: Vec<&str> = sylls[from..to].iter().map(|s| s.text).collect();
            let low: Vec<String> = if reads_lowercase(&chunk) { chunk.iter().map(|s| s.to_lowercase()).collect() } else { vec![] };
            let view = if low.is_empty() { chunk } else { low.iter().map(String::as_str).collect() };
            let heads = self.model.net.run(&mut self.scratch, &view, &|s| self.model.vocab.encode(s, self.model.net.feats()))?;
            let Some(logits) = heads.first().filter(|h| h.len() == 2 * (to - from)) else { return Err(bad("model: 2 labels per syllable expected")) };
            out.extend(logits.chunks_exact(2).map(|x| x[1] > x[0]));
        }
        Ok(out)
    }

    /// Words with character offsets into the NFC form of the text.
    pub fn segment_offsets(&mut self, text: &str) -> Result<Vec<WordSpan>> {
        let text = nfc(text);
        let sylls = split_syllables(&text);
        let mut out: Vec<WordSpan> = vec![];
        words(&sylls, &self.joins(&sylls)?, &mut |group, tail, end| {
            let last = &group[group.len() - 1];
            if let (".", 1, false, Some(w)) = (last.text, group.len(), end, out.last_mut()) {
                // an initial: "H. Nam"
                if w.end == last.start && w.end - w.start == 1 && w.text.starts_with(char::is_uppercase) { w.text.push('.'); w.end += 1; return; }
            }
            if group.len() == 1 && punct_only(last.text) {
                let (mut rest, mut at) = (last.text, last.start);
                while let Some(c) = rest.chars().next() {
                    let len = match c { '.' => rest.len() - rest.trim_start_matches('.').len(), c if single(c) => c.len_utf8(), _ => rest.find(single).unwrap_or(rest.len()) };
                    let end = at + rest[..len].chars().count();
                    out.push(WordSpan { text: rest[..len].into(), start: at, end });
                    (rest, at) = (&rest[len..], end);
                }
                return;
            }
            let mut text = group.iter().map(|s| s.text).collect::<Vec<_>>().join("_");
            let tail = text.split_off(text.len() - tail);
            let cut = last.end - tail.chars().count();
            out.push(WordSpan { text, start: group[0].start, end: cut });
            out.extend(tail.chars().enumerate().map(|(k, c)| WordSpan { text: c.into(), start: cut + k, end: cut + k + 1 }));
        });
        Ok(out)
    }

    pub fn vocab_size(&self) -> (usize, u64) { (self.model.vocab.syll.len(), self.model.vocab.hash_buckets) }
}
