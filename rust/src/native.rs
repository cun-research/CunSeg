//! The rule engine: the same words as `cunseg.native.NativeRDR` of the Python package, itself a port of RDRsegmenter
//! (Apache-2.0). Reads `cun-seg.bin`.
//!
//! What makes it fast: the parts of a whitespace token depend on nothing but that token, so they are computed once and
//! kept (tokenizer, spelling, lowercase, number of the word); dictionary and rules work with word numbers only.
use cun_core::unicode::{clean, is_digit, is_letter, is_lower, is_space, is_upper, str_is_upper, word_class, WordClass};
use crate::{bad, Result, WordSpan};
use regex::Regex;
use serde::Deserialize;
use std::{borrow::Cow, collections::HashMap, sync::Arc};

#[derive(Deserialize)]
struct Asset {
    normalizer: Vec<(String, String)>,
    abbrev: Vec<String>,
    exception: Vec<String>,
    patterns: Vec<String>,
    eos_punctuation: String,
    short_name: String,
    url_pattern_index: usize,
    month_pattern_index: usize,
    dict: Vec<String>,
    locations: Vec<String>,
    country_l: Vec<String>,
    country_s: Vec<String>,
    company: Vec<String>,
    first_sent_words: Vec<String>,
    middle_names: Vec<String>,
    family_names: Vec<String>,
    rules_flat: Rules,
}

#[derive(Deserialize)]
struct Rules { conds: Vec<Vec<(usize, String)>>, excepts: Vec<i32>, ifnots: Vec<i32>, depths: Vec<i32>, conclusions: Vec<String> }

/// One node of the rule tree: conditions `conds[from..to]` as (place in the context, word number).
struct Rule { from: u32, to: u32, except: u32, otherwise: u32, begin: Option<bool> }
const NONE: u32 = u32::MAX;

// Word numbers. 0 = a word that neither the dictionary nor a rule knows.
const NO_WORD: u32 = 1; // "<W>"
const NO_TAG: u32 = 2; // "<T>"
const TAG_B: u32 = 3;
const TAG_I: u32 = 4;
const FIRST_WORD: u32 = 5;
/// Single words that never join the next capitalised word.
const ALONE: u8 = 1;
const MIDDLE_NAME: u8 = 2;
const FAMILY_NAME: u8 = 4;
/// Longest dictionary word that the reference looks up, in syllables.
const LONGEST: usize = 4;
/// Whitespace tokens that are kept.
const CACHE: usize = 1 << 15;

type Fast<K, V> = HashMap<K, V, std::hash::BuildHasherDefault<Fx>>;

/// Multiply and rotate (FxHash). No protection against made-up collisions, but no map here holds more than CACHE keys
/// of the text.
#[derive(Default)]
struct Fx(u64);
impl std::hash::Hasher for Fx {
    fn finish(&self) -> u64 { self.0 }
    fn write(&mut self, bytes: &[u8]) {
        for c in bytes.chunks(8) {
            let mut b = [0; 8];
            b[..c.len()].copy_from_slice(c);
            self.write_u64(u64::from_le_bytes(b));
        }
    }
    fn write_u8(&mut self, v: u8) { self.write_u64(u64::from(v)) }
    fn write_u32(&mut self, v: u32) { self.write_u64(u64::from(v)) }
    fn write_u64(&mut self, v: u64) { self.0 = (self.0.rotate_left(5) ^ v).wrapping_mul(0x517c_c1b7_2722_0a95).rotate_left(23); }
}

/// A token of the reference and all that the later steps ask about it.
struct Token {
    form: Box<str>,
    word: u32,
    flags: u8,
    letters: bool,
    all_upper: bool,
    // first character
    lower: bool,
    upper: bool,
    digit: bool,
    // the token itself
    one: bool,
    mark: Mark,
    control: bool,
}
#[derive(Clone, Copy, PartialEq)]
enum Mark { None, Quote, Bracket, Comma, Colon, Dot, End }

struct Model {
    normalizer: Vec<(String, String)>,
    abbrev: Vec<String>,
    exception: Vec<String>,
    patterns: Vec<(Regex, Regex)>,
    url: usize,
    month: usize,
    short_name: Regex,
    words: Fast<Box<str>, (u32, u8)>,
    /// Dictionary: (node, word) -> node, from node 0. Bit END: a word ends here.
    tree: Fast<(u32, u32), u32>,
    rules: Vec<Rule>,
    conds: Vec<(u8, u32)>,
}
const END: u32 = 1 << 31;

/// Rule engine; `clone()` shares the model and gives another thread its own cache.
pub struct Native { model: Arc<Model>, cache: Fast<Box<str>, (u32, u32)>, kept: Vec<Token> }

impl Clone for Native { fn clone(&self) -> Self { Native { model: self.model.clone(), cache: Fast::default(), kept: vec![] } } }

/// Order of a Java HashSet: the tokenizer takes the first entry that occurs in the token.
fn java_order(mut words: Vec<String>) -> Vec<String> {
    let mut size = 16;
    while words.len() * 4 > size * 3 { size *= 2; }
    words.sort_by_key(|w| {
        let h = w.chars().fold(0u32, |h, c| h.wrapping_mul(31).wrapping_add(c as u32));
        (h ^ (h >> 16)) as usize & (size - 1)
    });
    words
}

/// Java pattern -> Rust pattern with the classes that the Python reference uses.
fn translate(p: &str) -> String {
    let classes = [
        ("\\p{L}", "\\p{L}\\p{Nl}"),
        ("\\p{Upper}", "A-Z\u{c0}-\u{d6}\u{d8}-\u{de}\u{391}-\u{3a1}\u{3a3}-\u{3ab}\u{410}-\u{42f}"),
        ("\\p{Sc}", "$\u{a2}-\u{a5}\u{20a0}-\u{20bf}"),
        ("\\d", "0-9"),
        ("\\w", "A-Za-z0-9_"),
        ("\\s", " \\t\\n\\x0b\\x0c\\r"),
    ];
    let (mut out, mut rest, mut inside) = (String::new(), p, false);
    while let Some(c) = rest.chars().next() {
        if let Some((java, rust)) = classes.iter().find(|(java, _)| rest.starts_with(java)) {
            if inside { out += rust } else { out += &format!("[{rust}]") }
            rest = &rest[java.len()..];
            continue;
        }
        rest = &rest[c.len_utf8()..];
        if c == '\\' {
            if let Some(n) = rest.chars().next() {
                if n.is_ascii() { out.push('\\'); }
                out.push(n);
                rest = &rest[n.len_utf8()..];
            }
            continue;
        }
        if c == '[' { inside = true; } else if c == ']' { inside = false; }
        out.push(c);
    }
    out
}

fn trim(s: &str) -> &str { s.trim_matches(|c| c <= ' ') }

/// The token as the regular expressions must see it: Python counts "²" as a word character and combining marks as
/// none, Rust the other way round. Such characters are replaced by one of the same length, so offsets stay valid.
fn like_python(t: &str) -> Cow<'_, str> {
    let other = |c: char| match word_class(c) {
        WordClass::Same => c,
        WordClass::OnlyPython => match c.len_utf8() { 2 => 'à', 3 => 'ạ', _ => '\u{10428}' },
        WordClass::OnlyRust => match c.len_utf8() { 2 => '¬', 3 => '※', _ => '\u{1f000}' },
    };
    if t.chars().all(|c| other(c) == c) { t.into() } else { t.chars().map(other).collect::<String>().into() }
}

impl Model {
    fn new(file: &[u8]) -> Result<Model> {
        let mut json = Vec::new();
        std::io::Read::read_to_end(&mut flate2::read::GzDecoder::new(file), &mut json).map_err(|e| bad(format!("cun-seg.bin: {e}")))?;
        let a: Asset = serde_json::from_slice(&json).map_err(|e| bad(format!("cun-seg.bin: {e}")))?;
        let regex = |p: String| Regex::new(&p).map_err(|e| bad(format!("cun-seg.bin: {e}")));
        if a.eos_punctuation != r"(\.+|\?|!|…)" || a.normalizer.iter().any(|(k, v)| k.is_empty() || k.chars().count() != v.chars().count()) { return Err(bad("cun-seg.bin: unknown version")); }

        let mut words: Fast<Box<str>, (u32, u8)> = Fast::default();
        let mut number = |w: &str, flag: u8| {
            let next = words.len() as u32 + FIRST_WORD;
            let e = words.entry(w.into()).or_insert((next, 0));
            e.1 |= flag;
            e.0
        };
        for w in [&a.first_sent_words, &a.country_s, &a.company].into_iter().flatten() { number(w, ALONE); }
        for w in &a.middle_names { number(w, MIDDLE_NAME); }
        for w in &a.family_names { number(w, FAMILY_NAME); }
        let (mut tree, mut nodes): (Fast<(u32, u32), u32>, u32) = (Fast::default(), 0);
        for w in [&a.dict, &a.locations, &a.country_l].into_iter().flatten() {
            let parts: Vec<&str> = w.split(' ').collect();
            if parts.len() < 2 || parts.len() > LONGEST || parts.contains(&"") { continue; }
            let mut at = 0;
            for (k, p) in parts.iter().enumerate() {
                let next = tree.entry((at, number(p, 0))).or_insert_with(|| { nodes += 1; nodes });
                if k + 1 == parts.len() { *next |= END; }
                at = *next & !END;
            }
        }

        let r = a.rules_flat;
        let n = r.conds.len();
        if n == 0 || [r.excepts.len(), r.ifnots.len(), r.depths.len(), r.conclusions.len()] != [n; 4] { return Err(bad("cun-seg.bin: rules")); }
        let (mut rules, mut conds) = (vec![], vec![]);
        for (k, cond) in r.conds.iter().enumerate() {
            let from = conds.len() as u32;
            for (place, value) in cond {
                let value = match place {
                    0 | 3 | 5 | 7 | 9 => match value.as_str() { "B" => TAG_B, "I" => TAG_I, "<T>" => NO_TAG, _ => return Err(bad("cun-seg.bin: rules")) },
                    1 | 2 | 4 | 6 | 8 => if value == "<W>" { NO_WORD } else { number(value, 0) },
                    _ => return Err(bad("cun-seg.bin: rules")),
                };
                conds.push((*place as u8, value));
            }
            // every link leads forward, so a walk ends
            let link = |to: i32| match usize::try_from(to) { Err(_) => Ok(NONE), Ok(t) if t > k && t < n => Ok(t as u32), _ => Err(bad("cun-seg.bin: rules")) };
            rules.push(Rule { from, to: conds.len() as u32, except: link(r.excepts[k])?, otherwise: link(r.ifnots[k])?, begin: (r.depths[k] > 0).then(|| r.conclusions[k] == "B") });
        }
        Ok(Model {
            normalizer: a.normalizer,
            abbrev: java_order(a.abbrev),
            exception: java_order(a.exception),
            patterns: a.patterns.iter().map(|p| Ok((regex(translate(p))?, regex(format!("^(?:{})$", translate(p)))?))).collect::<Result<_>>()?,
            url: a.url_pattern_index,
            month: a.month_pattern_index,
            short_name: regex(translate(&a.short_name))?,
            words,
            tree,
            rules,
            conds,
        })
    }

    /// The tokens of one whitespace token, in order.
    fn tokenize<'t>(&self, token: &'t str, out: &mut Vec<&'t str>) {
        let mut todo = vec![(token, false)]; // (text, finished), the next one at the end
        while let Some((t, finished)) = todo.pop() {
            if finished { out.push(t); continue; }
            if t.is_empty() { continue; }
            let mut cut = |from: usize, to: usize| todo.extend([(trim(&t[to..]), false), (&t[from..to], true), (trim(&t[..from]), false)]);
            if t.chars().nth(1).is_none() || t.chars().all(|c| is_letter(c) || is_digit(c)) { out.push(t); continue; }
            if t.ends_with(',') { cut(t.len() - 1, t.len()); continue; }
            if self.abbrev.iter().any(|a| a == t) { out.push(t); continue; }
            if let Some(body) = t.strip_suffix('.') {
                if let Some(last) = body.chars().next_back().filter(|c| is_letter(*c)) {
                    if body.len() == last.len_utf8() && is_upper(last) || self.short_name.is_match(&like_python(t)) { out.push(t); } else { cut(body.len(), t.len()); }
                    continue;
                }
            }
            if self.exception.iter().any(|a| a == t) { out.push(t); continue; }
            if let Some((at, w)) = self.abbrev.iter().chain(&self.exception).find_map(|w| t.find(w.as_str()).map(|at| (at, w))) { cut(at, at + w.len()); continue; }
            let shape = &*like_python(t);
            if self.patterns.iter().any(|(_, whole)| whole.is_match(shape)) { out.push(t); continue; }
            let mut found = false;
            for (k, (pattern, _)) in self.patterns.iter().enumerate() {
                let Some(m) = pattern.find(shape) else { continue };
                if k == self.url && t.split('.').any(|part| !part.is_ascii() || part.len() == 1 && part.as_bytes()[0].is_ascii_uppercase()) { continue; }
                if k == self.month && !t[..m.start()].chars().any(is_letter) { out.push(t); } else { cut(m.start(), m.end()); }
                found = true;
                break;
            }
            if !found { out.push(t); }
        }
    }

    fn normalize(&self, s: &str) -> String {
        self.normalizer.iter().fold(s.to_string(), |s, (k, v)| if s.contains(k.as_str()) { s.replace(k.as_str(), v) } else { s })
    }

    fn token(&self, t: &str) -> Token {
        let form = self.normalize(t);
        let first = form.chars().next().unwrap_or(' ');
        let (word, flags) = self.words.get(form.to_lowercase().as_str()).copied().unwrap_or((0, 0));
        Token {
            word, flags,
            letters: form.chars().all(is_letter),
            all_upper: str_is_upper(&form),
            lower: is_lower(first), upper: is_upper(first), digit: is_digit(first),
            one: form.chars().nth(1).is_none(),
            mark: match t {
                "." => Mark::Dot,
                "?" | "!" | "…" => Mark::End,
                "," => Mark::Comma,
                ":" => Mark::Colon,
                "\"" | "''" => Mark::Quote,
                "”" | "\u{fffd}" | "'" | ")" | "}" | "]" => Mark::Bracket,
                _ => if t.bytes().all(|b| b == b'.') { Mark::End } else { Mark::None },
            },
            control: t.chars().any(|c| c <= ' '),
            form: form.into(),
        }
    }

    /// Does a sentence that starts at `start` end behind `line[i]`?
    fn ends(&self, line: &[&Token], start: usize, i: usize) -> bool {
        let (t, Some(next)) = (line[i], line.get(i + 1)) else { return true };
        if let (Mark::Colon, Some(x)) = (t.mark, line.get(i + 2)) {
            if next.digit && x.mark == Mark::Dot || x.mark == Mark::Comma { return true; }
        }
        if !matches!(t.mark, Mark::Dot | Mark::End) { return false; }
        if next.mark == Mark::Quote && line[start..=i].iter().filter(|x| x.mark == Mark::Quote).count() % 2 == 1 { return false; }
        if matches!(next.mark, Mark::Bracket | Mark::Comma) || next.lower || next.digit { return false; }
        let before = line[i.saturating_sub(1)];
        !(i == start + 1 && t.mark == Mark::Dot && (before.digit || before.lower || before.upper && before.one))
    }

    /// Before the rules: does a word begin here? One answer per token.
    fn first_guess(&self, tokens: &[&Token], begins: &mut Vec<bool>) {
        begins.clear();
        while let Some(t) = tokens.get(begins.len()) {
            let i = begins.len();
            let rest = &tokens[i + 1..tokens.len().min(i + LONGEST)];
            begins.push(true);
            if !t.letters || t.lower && tokens.get(i + 1).is_some_and(|x| x.upper) { continue; }
            // the longest dictionary word, else capitalised words in a row: one name
            let (mut node, mut more) = (self.tree.get(&(0, t.word)).copied().unwrap_or(NONE), 0);
            for (k, x) in rest.iter().enumerate() {
                if node == NONE { break; }
                node = self.tree.get(&(node & !END, x.word)).copied().unwrap_or(NONE);
                if node != NONE && node & END != 0 { more = k + 1; }
            }
            if more == 0 && t.flags & ALONE == 0 && !t.lower && !t.all_upper {
                more = rest.iter().take_while(|x| !x.lower && x.letters && !matches!(&*x.form, "LBKT" | "RBKT")).count();
                if more > 0 && t.flags & MIDDLE_NAME != 0 && i > 0 && tokens[i - 1].upper && tokens[i - 1].flags & FAMILY_NAME != 0 { begins[i] = false; }
            }
            begins.resize(i + 1 + more, false);
        }
    }

    /// The answer of the last rule that fires in this context, or the first guess.
    fn decide(&self, context: &[u32; 10], guess: bool) -> bool {
        let (mut at, mut fired) = (0, 0);
        loop {
            let r = &self.rules[at as usize];
            let fits = self.conds[r.from as usize..r.to as usize].iter().all(|(place, value)| context[usize::from(*place)] == *value);
            if fits { fired = at; }
            at = if fits { r.except } else { r.otherwise };
            if at == NONE { return self.rules[fired as usize].begin.unwrap_or(guess); }
        }
    }

    /// Calls `word(form, begins a word, first of the sentence)` for the tokens of one sentence.
    fn label(&self, tokens: &[&Token], begins: &mut Vec<bool>, word: &mut impl FnMut(&str, bool, bool)) {
        self.first_guess(tokens, begins);
        let tag = |k: usize| if begins[k] { TAG_B } else { TAG_I };
        for (i, t) in tokens.iter().enumerate() {
            let near = |k: usize| tokens.get(k).map_or((NO_WORD, NO_TAG), |x| (x.word, tag(k)));
            let ((a, ta), (b, tb)) = (near(i.wrapping_sub(1)), near(i.wrapping_sub(2)));
            let ((c, tc), (d, td)) = (near(i + 1), near(i + 2));
            word(&t.form, self.decide(&[tag(i), t.word, a, ta, b, tb, c, tc, d, td], begins[i]), i == 0);
        }
    }
}

impl Native {
    pub fn from_bytes(file: &[u8]) -> Result<Self> { Ok(Native { model: Arc::new(Model::new(file)?), cache: Fast::default(), kept: vec![] }) }

    /// Calls `word` as `Model::label` does, for every token of the cleaned text.
    fn each(&mut self, text: &str, mut word: impl FnMut(&str, bool, bool)) {
        let model = &*self.model;
        let (mut places, mut parts, mut begins) = (vec![], vec![], vec![]);
        for line in text.split('\n').filter(|l| !l.chars().all(is_space)) {
            if self.cache.len() > CACHE || self.kept.len() > 4 * CACHE { self.cache.clear(); self.kept.clear(); }
            places.clear();
            for part in trim(line).split(' ').filter(|p| !p.is_empty()) {
                let (from, to) = self.cache.get(part).copied().unwrap_or_else(|| {
                    parts.clear();
                    model.tokenize(part, &mut parts);
                    let from = self.kept.len() as u32;
                    self.kept.extend(parts.iter().map(|t| model.token(t)));
                    let place = (from, self.kept.len() as u32);
                    if part.len() <= 256 { self.cache.insert(part.into(), place); }
                    place
                });
                places.extend(from..to);
            }
            let line: Vec<&Token> = places.iter().map(|k: &u32| &self.kept[*k as usize]).collect();
            let mut start = 0;
            for i in 0..line.len() {
                if !model.ends(&line, start, i) { continue; }
                let sentence = &line[start..=i];
                start = i + 1;
                if sentence.iter().any(|t| t.control) {
                    // the reference cuts control characters off at both ends of the sentence
                    let joined = sentence.iter().map(|t| &*t.form).collect::<Vec<_>>().join(" ");
                    let own: Vec<Token> = trim(joined.trim_matches(is_space)).split(['\t', '\n', '\x0b', '\x0c', '\r', ' ']).filter(|t| !t.is_empty()).map(|t| model.token(t)).collect();
                    model.label(&own.iter().collect::<Vec<_>>(), &mut begins, &mut word);
                } else {
                    model.label(sentence, &mut begins, &mut word);
                }
            }
        }
    }

    /// Words of the text, their syllables joined with "_".
    pub fn segment_words(&mut self, text: &str) -> Vec<String> {
        let mut out: Vec<String> = vec![];
        self.each(&clean(text), |form, begin, first| {
            if begin { out.push(form.into()); }
            else if first { out.push(format!("_{form}")); } // as the reference writes it
            else if let Some(w) = out.last_mut() { w.push('_'); w.push_str(form); }
        });
        out
    }

    /// The words with one space between them.
    pub fn segment(&mut self, text: &str) -> String {
        let mut out = String::with_capacity(text.len() + 16);
        self.each(&clean(text), |form, begin, first| {
            if (begin || first) && !out.is_empty() { out.push(' '); }
            if !begin { out.push('_'); }
            out.push_str(form);
        });
        out
    }

    /// Words with character offsets into the NFC form of the text.
    pub fn segment_offsets(&mut self, text: &str) -> Vec<WordSpan> {
        let text = clean(text);
        let surface = self.model.normalize(&text);
        let mut out: Vec<WordSpan> = vec![];
        // what is left of both, from character `at` on; spelling changes no number of characters, only of bytes
        let (mut left, mut left_surface, mut at) = (&*text, &*surface, 0);
        let skip = |s: &str, n: usize| s.char_indices().nth(n).map_or(s.len(), |x| x.0);
        self.each(&text, |form, begin, first| {
            let n = form.chars().count();
            let mut found = left_surface.find(form).map(|k| left_surface[..k].chars().count());
            if found != Some(0) {
                // the tokenizer can cut inside a pair ("hóa@x.vn" -> "hó", "a@x.vn"): the text as written comes first
                let limit = found.map_or(left.len(), |k| skip(left, k + n - 1));
                found = left[..limit].find(form).map(|k| left[..k].chars().count()).or(found);
            }
            let start = at + found.unwrap_or(0);
            let used = start - at + n;
            (left, left_surface, at) = (&left[skip(left, used)..], &left_surface[skip(left_surface, used)..], at + used);
            if begin || first { out.push(WordSpan { text: if begin { form.into() } else { format!("_{form}") }, start, end: at }); }
            else if let Some(w) = out.last_mut() { w.text.push('_'); w.text.push_str(form); w.end = at; }
        });
        out
    }
}
