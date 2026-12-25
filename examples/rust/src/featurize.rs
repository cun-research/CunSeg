// docs/ONNX_CONTRACT.md in Rust: text -> syllables -> model inputs, and raw argmax -> words.
// Works on char slices, so every index is a Unicode code point, like in the Python reference.
use blake2::{digest::{Update, VariableOutput}, Blake2bVar};
use std::collections::{HashMap, HashSet};
use unicode_normalization::UnicodeNormalization;
use unicode_properties::{GeneralCategory as Gc, GeneralCategoryGroup, UnicodeGeneralCategory};

const LEAD: &str = "([{“‘„‚‹「『《【〝\"'`«*#";
const TRAIL: &str = ".,;:?!)]}%”’›」』》】〞\"»*`";
const ABBREV_DOT: &str = " BT Co Corp Dr Inc Ltd MISS MR MRS MS Miss Mr Mrs Ms Ng Prof St TBT TP TT Th Tp v.v ";
const FILE_EXT: &str = " doc docx xls xlsx ppt pptx pdf txt csv jpg jpeg png gif zip rar mp3 mp4 html exe apk psd ai com vn net org ";
const VOWELS: &str = "aàáãảạăằắẵẳặâầấẫẩậeèéẽẻẹêềếễểệiìíĩỉịoòóõỏọôồốỗổộơờớỡởợuùúũủụưừứữửựyỳýỹỷỵ";
const FUNCTION: &str = " bị bởi cho có các cách cùng của hoặc hơn khi không là mà một những nhiều nhất này nên nếu \
    phải ra rất sau sẽ theo thì trong trên tại và vào về với xem đang đã được đến để ở ";

fn listed(list: &str, word: &str) -> bool { list.contains(&format!(" {word} ")) }
fn string(c: &[char]) -> String { c.iter().collect() }

// General categories, not char::is_alphabetic: that one also accepts marks and circled letters.
fn letter(c: char) -> bool { c.is_ascii_alphabetic() || (!c.is_ascii() && c.general_category_group() == GeneralCategoryGroup::Letter) }
fn decimal(c: char) -> bool { c.is_ascii_digit() || (!c.is_ascii() && c.general_category() == Gc::DecimalNumber) }
fn alnum(c: char) -> bool { letter(c) || c.is_numeric() }
fn word(c: char) -> bool { alnum(c) || c == '_' }
fn letter_like(c: char) -> bool { alnum(c) && !decimal(c) }
fn titlecase(c: char) -> bool { !c.is_ascii() && c.general_category() == Gc::TitlecaseLetter }
/// Numeric_Type Decimal or Digit: "²" and "①" count, "½" does not.
fn digit(c: char) -> bool {
    decimal(c) || matches!(c as u32, 0xb2..=0xb3 | 0xb9 | 0x1369..=0x1371 | 0x19da | 0x2070 | 0x2074..=0x2079 | 0x2080..=0x2089
        | 0x2460..=0x2468 | 0x2474..=0x247c | 0x2488..=0x2490 | 0x24ea | 0x24f5..=0x24fd | 0x24ff | 0x2776..=0x277e
        | 0x2780..=0x2788 | 0x278a..=0x2792 | 0x10a40..=0x10a43 | 0x10e60..=0x10e68 | 0x11052..=0x1105a | 0x1f100..=0x1f10a)
}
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
    right.len() > 1 && is_title(right) && head.iter().all(|&c| digit(c))
}

fn slash(c: &[char], k: usize, left: &[char], right: &[char], has_digit: bool) -> bool {
    if c.get(k + 1 + right.len()) == Some(&'-') { return false; }
    let (l, r) = (left.len() > 1, right.len() > 1);
    let lower = (l && is_lower(left)) || (r && is_lower(right));
    (l && r && (lower || !has_digit)) || (lower && (c[k - 1].is_ascii_digit() || c[k - 1] == '%' || digit(c[k + 1])))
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
    let has_digit = c.iter().any(|&x| digit(x));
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

/// A piece of a token without atoms: LEAD run, core with its cuts, TRAIL run.
fn edge_split(t: &[char], out: &mut Vec<String>) {
    let i = run(t, 0, |c| LEAD.contains(c));
    let mut j = t.len();
    while j > i && TRAIL.contains(t[j - 1]) { j -= 1; }
    if i < j && j < t.len() && ((t[j] == '%' && t[j - 1].is_ascii_digit()) || (t[j] == '.' && listed(ABBREV_DOT, &string(&t[i..j])))) { j += 1; }
    let core = &t[i..j];
    let mut push = |s: &[char]| if !s.is_empty() { out.push(string(s)) };
    push(&t[..i]);
    let mut p = 0;
    if core.iter().any(|&c| alnum(c)) && !core.iter().all(|&c| alnum(c)) {
        for (s, e) in cuts(core) { push(&core[p..s]); push(&core[s..e]); p = e; }
    }
    push(&core[p..]);
    push(&t[j..]);
}

pub fn split_syllables(text: &str) -> Vec<String> {
    let nfc: Vec<char> = text.nfc().collect();
    let mut out = vec![];
    for t in nfc.split(|&c| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c)).filter(|t| !t.is_empty()) {
        let mut p = 0;
        if t.len() <= 2048 && (0..t.len()).any(|k| t[k] == '.' || t[k] == '@' || starts(t, k, "://")) {
            let mut i = 0;
            while i < t.len() {
                let Some(e) = atom(t, i) else { i += 1; continue };
                edge_split(&t[p..i], &mut out);
                out.push(string(&t[i..e]));
                (p, i) = (e, e);
            }
        }
        edge_split(&t[p..], &mut out);
    }
    out
}

// ---- step 5: chunks and line starts ----

/// Syllables that open a new line, unless that line starts with a lowercase letter.
pub fn line_starts(text: &str) -> HashSet<usize> {
    let (mut out, mut n) = (HashSet::new(), 0);
    for line in text.split('\n') {
        let s = split_syllables(line);
        if n > 0 && s.first().is_some_and(|x| !x.starts_with(char::is_lowercase)) { out.insert(n); }
        n += s.len();
    }
    out
}

pub fn chunk_syllables(sylls: &[String], limit: usize, breaks: &HashSet<usize>) -> Vec<Vec<String>> {
    let (mut out, mut cur) = (vec![], vec![]);
    for (i, s) in sylls.iter().enumerate() {
        if breaks.contains(&i) && !cur.is_empty() { out.push(std::mem::take(&mut cur)); }
        cur.push(s.clone());
        if cur.len() >= limit || (cur.len() >= 16 && matches!(s.as_str(), "." | "?" | "!")) { out.push(std::mem::take(&mut cur)); }
    }
    if !cur.is_empty() { out.push(cur); }
    out
}

// ---- steps 6 and 4: model view, ids and features ----

/// Title Every Word, rAnDoM and ALL CAPS text: the model gets the lowercase syllables, the output keeps the surface.
pub fn model_view(sylls: &[String]) -> Vec<String> {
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
    let flat = mixed >= 3 && 5 * mixed >= n || upper >= 4 && 5 * upper >= 4 * n || lead > 0 && n >= 5 && 5 * title >= 3 * n;
    if flat { sylls.iter().map(|s| s.to_lowercase()).collect() } else { sylls.to_vec() }
}

pub fn syllable_feats(s: &str) -> [f32; 6] {
    let c: Vec<char> = s.chars().collect();
    let low: Vec<char> = s.to_lowercase().chars().collect();
    let (d, a) = (c.iter().any(|&x| digit(x)), c.iter().any(|&x| letter(x)));
    let title = c.first().is_some_and(|x| x.is_uppercase()) && (c[1..] == low[1..] || !is_upper(&c));
    [d, low.iter().any(|&x| !alnum(x)), title, c.len() > 1 && is_upper(&c), d && a, c.len() > 2 && c[1..c.len() - 1].contains(&'-')]
        .map(|x| if x { 1.0 } else { 0.0 })
}

pub fn oov_id(lower: &str, n_vocab: u64, buckets: u64) -> i64 {
    let mut h = Blake2bVar::new(8).unwrap();
    h.update(lower.as_bytes());
    let mut d = [0u8; 8];
    h.finalize_variable(&mut d).unwrap();
    (1 + n_vocab + u64::from_le_bytes(d) % buckets) as i64
}

#[derive(serde::Deserialize)]
pub struct Vocab { syll: HashMap<String, i64>, chars: HashMap<char, i64>, hash_buckets: u64, max_chars: usize }

#[derive(Default)]
pub struct Encoded { pub syll_ids: Vec<i64>, pub char_ids: Vec<i64>, pub char_mask: Vec<f32>, pub feats: Vec<f32>, pub mask: Vec<f32> }

impl Vocab {
    /// Lookup form: lowercase; "quáaaa" becomes "quá" when only that is a known syllable.
    fn lower(&self, clean: &str) -> String {
        let low = clean.nfc().collect::<String>().to_lowercase();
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

    /// Model inputs of one chunk (batch 1), model view included.
    pub fn encode(&self, chunk: &[String]) -> Encoded {
        let mut x = Encoded::default();
        for s in model_view(chunk) {
            let mut clean: String = s.chars().filter(|c| !matches!(c, '\u{ad}' | '\u{200b}'..='\u{200d}' | '\u{2060}' | '\u{feff}')).collect();
            if clean.is_empty() { clean = s.to_string(); }
            let low = self.lower(&clean);
            let key: String = low.nfc().collect();
            x.syll_ids.push(self.syll.get(&key).copied().unwrap_or_else(|| oov_id(&key, self.syll.len() as u64, self.hash_buckets)));
            let ids: Vec<i64> = low.chars().take(self.max_chars).map(|c| self.chars.get(&c).copied().unwrap_or(0)).collect();
            for k in 0..self.max_chars {
                x.char_ids.push(ids.get(k).copied().unwrap_or(0));
                x.char_mask.push(if k < ids.len() { 1.0 } else { 0.0 });
            }
            x.feats.extend(syllable_feats(&clean));
            x.mask.push(1.0);
        }
        x
    }
}

// ---- decoding ----

fn punct_only(s: &str) -> bool { !s.chars().any(alnum) }
fn ends_glued(s: &str) -> bool { s.ends_with(['%', '.']) && !punct_only(s) }

/// labels: raw argmax per syllable, 1 = continue the word.
pub fn words(sylls: &[String], labels: &[i64], breaks: &HashSet<usize>) -> Vec<String> {
    let mut groups: Vec<Vec<&str>> = vec![];
    for (i, s) in sylls.iter().enumerate() {
        let prev = if i > 0 { sylls[i - 1].as_str() } else { "" };
        if i == 0 || labels[i] == 0 || breaks.contains(&i) || punct_only(s) || punct_only(prev) || ends_glued(prev)
            || prev.contains("://") || s.contains("://") { groups.push(vec![]); }
        groups.last_mut().unwrap().push(s);
    }
    let single = |c: char| c.is_ascii_punctuation() || matches!(c, '¡' | '«' | '·' | '»' | '¿' | '\u{2010}'..='\u{2027}'
        | '\u{2030}'..='\u{203b}' | '\u{3001}'..='\u{301f}');
    let mut out = vec![];
    for g in groups {
        let w = g.join("_");
        if punct_only(&w) {
            for s in g {
                let c: Vec<char> = s.chars().collect();
                let mut k = 0;
                while k < c.len() {
                    let e = if c[k] == '.' { run(&c, k, |x| x == '.') } else if single(c[k]) { k + 1 } else { run(&c, k, |x| !single(x)) };
                    out.push(string(&c[k..e]));
                    k = e;
                }
            }
        } else {
            let body = w.trim_end_matches(['…', '\'']);
            out.push(body.to_string());
            out.extend(w[body.len()..].chars().map(String::from));
        }
    }
    out
}
