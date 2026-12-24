//! CunSeg native core: faithful port of the Python reference
//! (`public/src/cunseg/native.py`), itself a port of the Apache-2.0
//! RDRsegmenter. Reads `cun-seg.bin` (gzip JSON asset), segments lines.
//!
//! Usage: cunseg-native-core <asset.bin> <input.txt> <output.txt>
//! One output line per input line (segmented text, words joined by space,
//! syllables within a word joined by `_`), mirroring the Java driver.

use std::collections::{HashMap, HashSet, VecDeque};
use std::io::{BufRead, BufReader, BufWriter, Write};

use flate2::read::GzDecoder;
use regex::Regex;
use serde::Deserialize;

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
    rules: Option<NodeJson>,
    rules_flat: Option<FlatJson>,
}

#[derive(Deserialize)]
struct FlatJson {
    conds: Vec<Vec<(usize, String)>>,
    excepts: Vec<i32>,
    ifnots: Vec<i32>,
    depths: Vec<i32>,
    conclusions: Vec<String>,
}

#[derive(Deserialize, Clone)]
struct NodeJson {
    cond: HashMap<String, String>,
    conclusion: String,
    depth: i32,
    #[serde(rename = "except")]
    except_: Option<Box<NodeJson>>,
    ifnot: Option<Box<NodeJson>>,
}

struct Flat {
    conds: Vec<Vec<(usize, String)>>,
    excepts: Vec<i32>,
    ifnots: Vec<i32>,
    depths: Vec<i32>,
    conclusions: Vec<String>,
}

fn flatten(root: &NodeJson) -> Flat {
    let mut f = Flat {
        conds: Vec::new(),
        excepts: Vec::new(),
        ifnots: Vec::new(),
        depths: Vec::new(),
        conclusions: Vec::new(),
    };
    fn visit(f: &mut Flat, node: &NodeJson) -> i32 {
        let idx = f.conds.len() as i32;
        let mut cond: Vec<(usize, String)> = node
            .cond
            .iter()
            .map(|(k, v)| (k.parse::<usize>().unwrap(), v.clone()))
            .collect();
        cond.sort();
        f.conds.push(cond);
        f.excepts.push(-1);
        f.ifnots.push(-1);
        f.depths.push(node.depth);
        f.conclusions.push(node.conclusion.clone());
        if let Some(e) = &node.except_ {
            let c = visit(f, e);
            f.excepts[idx as usize] = c;
        }
        if let Some(n) = &node.ifnot {
            let c = visit(f, n);
            f.ifnots[idx as usize] = c;
        }
        idx
    }
    visit(&mut f, root);
    f
}

/// Java regex -> Rust regex: keep \p{L}/\p{Sc} (supported), ASCII-ify \d/\w/\s.
fn translate_pattern(pat: &str) -> String {
    let mut out = String::new();
    let mut in_class = false;
    let chars: Vec<char> = pat.chars().collect();
    let mut i = 0;
    while i < chars.len() {
        let rest: String = chars[i..].iter().collect();
        if rest.starts_with("\\p{L}") {
            out.push_str("\\p{L}");
            i += 5;
            continue;
        }
        if rest.starts_with("\\p{Sc}") {
            out.push_str("\\p{Sc}");
            i += 6;
            continue;
        }
        if rest.starts_with("\\p{Upper}") {
            if in_class {
                out.push_str("A-Z\u{00c0}-\u{00d6}\u{00d8}-\u{00de}\u{0391}-\u{03a1}\u{03a3}-\u{03ab}\u{0410}-\u{042f}");
            } else {
                out.push_str("[A-Z\u{00c0}-\u{00d6}\u{00d8}-\u{00de}\u{0391}-\u{03a1}\u{03a3}-\u{03ab}\u{0410}-\u{042f}]");
            }
            i += 9;
            continue;
        }
        let c = chars[i];
        if c == '\\' && i + 1 < chars.len() {
            match chars[i + 1] {
                'd' => out.push_str(if in_class { "0-9" } else { "[0-9]" }),
                'w' => out.push_str(if in_class { "A-Za-z0-9_" } else { "[A-Za-z0-9_]" }),
                's' => out.push_str(if in_class { " \t\n\u{b}\u{c}\r" } else { "[ \t\n\u{b}\u{c}\r]" }),
                other => {
                    if other.is_ascii() {
                        out.push('\\');
                    }
                    out.push(other);
                }
            }
            i += 2;
            continue;
        }
        if c == '[' {
            in_class = true;
        } else if c == ']' {
            in_class = false;
        }
        out.push(c);
        i += 1;
    }
    out
}

fn jtrim(s: &str) -> &str {
    s.trim_matches(|c: char| (c as u32) <= 0x20)
}

fn is_letter(c: char) -> bool {
    c.is_alphabetic() && !c.is_numeric() // Java isLetter: not the letter-numbers such as 'Ⅷ'
}
fn is_digit(c: char) -> bool {
    c.is_numeric() && c.to_digit(10).is_some() || ('\u{0660}'..='\u{0669}').contains(&c)
}
fn is_upper(c: char) -> bool {
    c.is_uppercase() && is_letter(c)
}
fn is_lower(c: char) -> bool {
    c.is_lowercase()
}
fn all_letter(s: &str) -> bool {
    s.chars().all(is_letter)
}

/// Iteration order of the reference's Java HashSet: the tokenizer takes the first match, and the
/// order of a Rust HashSet changes from run to run ("7.000km2" -> "km2" or "k m2").
fn java_order(mut words: Vec<String>) -> Vec<String> {
    let mut size = 16;
    while words.len() * 4 > size * 3 {
        size *= 2;
    }
    words.sort_by_key(|w| {
        let h = w.chars().fold(0u32, |h, c| h.wrapping_mul(31).wrapping_add(c as u32));
        (h ^ (h >> 16)) as usize & (size - 1)
    });
    words
}

struct Engine {
    normalizer: Vec<(String, String)>,
    abbrev: Vec<String>,
    exception: Vec<String>,
    dict: HashSet<String>,
    locations: HashSet<String>,
    country_l: HashSet<String>,
    country_s: HashSet<String>,
    company: HashSet<String>,
    first_sent: HashSet<String>,
    middle_names: HashSet<String>,
    family_names: HashSet<String>,
    patterns: Vec<Regex>,
    full_patterns: Vec<Regex>,
    url_idx: usize,
    month_idx: usize,
    short_name: Regex,
    eos_re: Regex,
    flat: Flat,
    cache: HashMap<[String; 10], usize>,
}

impl Engine {
    fn load(asset_path: &str) -> Result<Engine, Box<dyn std::error::Error>> {
        let file = std::fs::File::open(asset_path)?;
        let mut dec = GzDecoder::new(file);
        let mut buf = Vec::new();
        std::io::Read::read_to_end(&mut dec, &mut buf)?;
        let asset: Asset = serde_json::from_slice(&buf)?;
        let patterns: Vec<Regex> = asset
            .patterns
            .iter()
            .map(|p| Regex::new(&translate_pattern(p)).expect("pattern compile"))
            .collect();
        // Java `matches()`: the whole token, whatever alternative `find()` would take first ("10:30").
        let full_patterns: Vec<Regex> = asset
            .patterns
            .iter()
            .map(|p| Regex::new(&format!("^(?:{})$", translate_pattern(p))).expect("pattern compile"))
            .collect();
        Ok(Engine {
            normalizer: asset.normalizer,
            abbrev: java_order(asset.abbrev),
            exception: java_order(asset.exception),
            dict: asset.dict.into_iter().collect(),
            locations: asset.locations.into_iter().collect(),
            country_l: asset.country_l.into_iter().collect(),
            country_s: asset.country_s.into_iter().collect(),
            company: asset.company.into_iter().collect(),
            first_sent: asset.first_sent_words.into_iter().collect(),
            middle_names: asset.middle_names.into_iter().collect(),
            family_names: asset.family_names.into_iter().collect(),
            url_idx: asset.url_pattern_index,
            month_idx: asset.month_pattern_index,
            short_name: Regex::new(&translate_pattern(&asset.short_name)).expect("short_name"),
            eos_re: Regex::new(&translate_pattern(&asset.eos_punctuation)).expect("eos"),
            patterns,
            full_patterns,
            flat: match asset.rules_flat {
                Some(f) => Flat {
                    conds: f.conds,
                    excepts: f.excepts,
                    ifnots: f.ifnots,
                    depths: f.depths,
                    conclusions: f.conclusions,
                },
                None => flatten(&asset.rules.expect("asset thiếu rules/rules_flat")),
            },
            cache: HashMap::new(),
        })
    }

    fn has_punctuation(&self, s: &str) -> bool {
        s.chars().any(|c| !(is_letter(c) || is_digit(c)))
    }

    fn tokenize(&self, s: &str) -> Vec<String> {
        let s = jtrim(s);
        if s.is_empty() {
            return Vec::new();
        }
        let mut temp: VecDeque<String> = s
            .split(|c: char| matches!(c, ' ' | '\t' | '\n' | '\u{b}' | '\u{c}' | '\r'))
            .filter(|p| !p.is_empty())
            .map(|p| p.to_string())
            .collect();
        let mut processed: Vec<usize> = Vec::new();
        let mut tokens: Vec<String> = Vec::new();

        fn recursive(temp: &mut VecDeque<String>, processed: &mut Vec<usize>, token: &str, begin: usize, end: usize) {
            if end < token.len() {
                // substring by byte indices: begin/end are char-boundary safe
                // because regex matches in Rust are byte ranges on char boundaries.
                temp.push_front(jtrim(&token[end..]).to_string());
            }
            processed.push(temp.len());
            temp.push_front(token[begin..end].to_string());
            if begin > 0 {
                temp.push_front(jtrim(&token[..begin]).to_string());
            }
        }

        while let Some(token) = temp.pop_front() {
            if let Some(&top) = processed.last() {
                if temp.len() == top {
                    tokens.push(token);
                    processed.pop();
                    continue;
                }
            }
            if token.is_empty() {
                continue;
            }
            let tlen = token.chars().count();
            if tlen == 1 || !self.has_punctuation(&token) {
                tokens.push(token);
                continue;
            }
            if token.ends_with(',') {
                processed.push(temp.len());
                temp.push_front(",".to_string());
                temp.push_front(jtrim(&token[..token.len() - 1]).to_string());
                continue;
            }
            if self.abbrev.contains(&token) {
                tokens.push(token);
                continue;
            }
            if token.ends_with('.') {
                let prev_char = token.chars().nth(tlen - 2);
                if let Some(pc) = prev_char {
                    if is_letter(pc) {
                        if (tlen == 2 && is_upper(pc)) || self.short_name.is_match(&token) {
                            tokens.push(token);
                            continue;
                        }
                        processed.push(temp.len());
                        temp.push_front(".".to_string());
                        temp.push_front(jtrim(&token[..token.len() - 1]).to_string());
                        continue;
                    }
                }
            }
            if self.exception.contains(&token) {
                tokens.push(token);
                continue;
            }
            let mut hit = false;
            for e in &self.abbrev {
                if let Some(idx) = token.find(e.as_str()) {
                    recursive(&mut temp, &mut processed, &token, idx, idx + e.len());
                    hit = true;
                    break;
                }
            }
            if hit {
                continue;
            }
            for e in &self.exception {
                if let Some(idx) = token.find(e.as_str()) {
                    recursive(&mut temp, &mut processed, &token, idx, idx + e.len());
                    hit = true;
                    break;
                }
            }
            if hit {
                continue;
            }
            if self.full_patterns.iter().any(|p| p.is_match(&token)) {
                tokens.push(token);
                continue;
            }
            let mut matching = false;
            for (pi, pat) in self.patterns.iter().enumerate() {
                let m = match pat.find(&token) {
                    Some(m) => m,
                    None => continue,
                };
                if pi == self.url_idx {
                    let mut has_url = true;
                    for ele in token.split('.') {
                        if ele.chars().count() == 1 && ele.chars().next().map(is_upper).unwrap_or(false) {
                            has_url = false;
                            break;
                        }
                        if ele.chars().any(|c| (c as u32) >= 128) {
                            has_url = false;
                            break;
                        }
                    }
                    if has_url {
                        recursive(&mut temp, &mut processed, &token, m.start(), m.end());
                    } else {
                        continue;
                    }
                } else if pi == self.month_idx {
                    let mut has_letter = false;
                    for ch in token[..m.start()].chars() {
                        if is_letter(ch) {
                            recursive(&mut temp, &mut processed, &token, m.start(), m.end());
                            has_letter = true;
                            break;
                        }
                    }
                    if !has_letter {
                        tokens.push(token.clone());
                    }
                } else {
                    recursive(&mut temp, &mut processed, &token, m.start(), m.end());
                }
                matching = true;
                break;
            }
            if !matching {
                tokens.push(token);
            }
        }
        tokens
    }

    #[allow(dead_code)]
    fn join_sentences(&self, tokens: &[String]) -> Vec<String> {
        let mut sentences: Vec<String> = Vec::new();
        let mut sentence: Vec<String> = Vec::new();
        let n = tokens.len();
        for i in 0..n {
            let token = &tokens[i];
            let next_tok: Option<&String> = if i + 1 < n { Some(&tokens[i + 1]) } else { None };
            let before_tok: Option<&String> = if i > 0 { Some(&tokens[i - 1]) } else { None };
            sentence.push(token.clone());
            if i == n - 1 {
                sentences.push(join_sentence(&sentence));
                return sentences;
            }
            let next = next_tok.unwrap();
            if i + 2 < n && token == ":" {
                let n2 = &tokens[i + 2];
                if (next.chars().next().map(is_digit).unwrap_or(false) && n2 == ".") || n2 == "," {
                    sentences.push(join_sentence(&sentence));
                    sentence.clear();
                    continue;
                }
            }
            if self.eos_re.is_match(token) && self.eos_re.find(token).map(|m| m.start() == 0 && m.end() == token.len()).unwrap_or(false) {
                if next == "\"" || next == "''" {
                    let count = sentence.iter().filter(|t| *t == "\"" || *t == "''").count();
                    if count % 2 == 1 {
                        continue;
                    }
                }
                let first = next.chars().next();
                if matches!(next.as_str(), "\u{201d}" | "\u{fffd}" | "'" | ")" | "}" | "]")
                    || next.is_empty()
                    || first.map(is_lower).unwrap_or(false)
                    || next == ","
                    || first.map(is_digit).unwrap_or(false)
                {
                    continue;
                }
                if sentence.len() == 2 && token == "." {
                    if let Some(bt) = before_tok {
                        let bf = bt.chars().next();
                        if bf.map(is_digit).unwrap_or(false) || bf.map(is_lower).unwrap_or(false) {
                            continue;
                        }
                        if bf.map(is_upper).unwrap_or(false) && bt.chars().count() == 1 {
                            continue;
                        }
                    }
                }
                sentences.push(join_sentence(&sentence));
                sentence.clear();
            }
        }
        sentences
    }

    fn initial_segmentation(&self, sentence: &str) -> Vec<(String, String)> {
        let mut sent = sentence.to_string();
        for (k, v) in &self.normalizer {
            if sent.contains(k.as_str()) {
                sent = sent.replace(k.as_str(), v.as_str());
            }
        }
        let tokens: Vec<String> = sent
            .split(|c: char| matches!(c, ' ' | '\t' | '\n' | '\u{b}' | '\u{c}' | '\r'))
            .filter(|p| !p.is_empty())
            .map(|p| p.to_string())
            .collect();
        let lower_tokens: Vec<String> = tokens.iter().map(|t| t.to_lowercase()).collect();
        let sen_len = tokens.len();
        let mut tags: Vec<(String, String)> = Vec::new();
        let mut i: i64 = 0;
        while i < sen_len as i64 {
            let iu = i as usize;
            let token = &tokens[iu];
            if all_letter(token) {
                if is_lower(token.chars().next().unwrap()) && iu + 1 < sen_len && is_upper(tokens[iu + 1].chars().next().unwrap()) {
                    tags.push((token.clone(), "B".into()));
                    i += 1;
                    continue;
                }
                let mut single = true;
                let mut j = std::cmp::min(iu + 4, sen_len);
                while (j as i64) > i + 1 {
                    let word = lower_tokens[iu..j].join(" ");
                    if self.dict.contains(&word) || self.locations.contains(&word) || self.country_l.contains(&word) {
                        tags.push((token.clone(), "B".into()));
                        for k in iu + 1..j {
                            tags.push((tokens[k].clone(), "I".into()));
                        }
                        i = j as i64 - 1;
                        single = false;
                        break;
                    }
                    j -= 1;
                }
                if single {
                    let lower_tok = &lower_tokens[iu];
                    let first = token.chars().next().unwrap();
                    if self.first_sent.contains(lower_tok)
                        || is_lower(first)
                        || token.chars().all(is_upper)
                        || self.country_s.contains(lower_tok)
                        || self.company.contains(lower_tok)
                    {
                        tags.push((token.clone(), "B".into()));
                        i += 1;
                        continue;
                    }
                    let mut ilower = iu + 1;
                    while ilower < std::cmp::min(iu + 4, sen_len) {
                        let ntoken = &tokens[ilower];
                        let nf = ntoken.chars().next().unwrap();
                        if is_lower(nf) || !all_letter(ntoken) || ntoken == "LBKT" || ntoken == "RBKT" {
                            break;
                        }
                        ilower += 1;
                    }
                    if ilower > iu + 1 {
                        let mut not_middle = true;
                        if self.middle_names.contains(lower_tok) && iu >= 1 {
                            let prev_t = &tokens[iu - 1];
                            if is_upper(prev_t.chars().next().unwrap())
                                && self.family_names.contains(&prev_t.to_lowercase())
                            {
                                tags.push((token.clone(), "I".into()));
                                not_middle = false;
                            }
                        }
                        if not_middle {
                            tags.push((token.clone(), "B".into()));
                        }
                        for k in iu + 1..ilower {
                            tags.push((tokens[k].clone(), "I".into()));
                        }
                        i = ilower as i64 - 1;
                    } else {
                        tags.push((token.clone(), "B".into()));
                    }
                }
            } else {
                tags.push((token.clone(), "B".into()));
            }
            i += 1;
        }
        tags
    }

    fn object_context(&self, tags: &[(String, String)], index: usize) -> [String; 10] {
        let mut ctx: [String; 10] = std::array::from_fn(|k| {
            if k % 2 == 0 { "<W>".to_string() } else { "<T>".to_string() }
        });
        let size = tags.len();
        if index > 1 {
            ctx[4] = tags[index - 2].0.to_lowercase();
            ctx[5] = tags[index - 2].1.clone();
        }
        if index > 0 {
            ctx[2] = tags[index - 1].0.to_lowercase();
            ctx[3] = tags[index - 1].1.clone();
        }
        ctx[1] = tags[index].0.to_lowercase();
        ctx[0] = tags[index].1.clone();
        if index + 1 < size {
            ctx[6] = tags[index + 1].0.to_lowercase();
            ctx[7] = tags[index + 1].1.clone();
        }
        if index + 2 < size {
            ctx[8] = tags[index + 2].0.to_lowercase();
            ctx[9] = tags[index + 2].1.clone();
        }
        ctx
    }

    fn find_fired(&mut self, tags: &[(String, String)], index: usize) -> usize {
        let ctx = self.object_context(tags, index);
        if let Some(&hit) = self.cache.get(&ctx) {
            return hit;
        }
        let mut node: i32 = 0;
        let mut fired: i32 = 0;
        loop {
            let ok = self.flat.conds[node as usize]
                .iter()
                .all(|(ci, cv)| &ctx[*ci] == cv);
            if ok {
                fired = node;
                let nxt = self.flat.excepts[node as usize];
                if nxt < 0 {
                    break;
                }
                node = nxt;
            } else {
                let nxt = self.flat.ifnots[node as usize];
                if nxt < 0 {
                    break;
                }
                node = nxt;
            }
        }
        if self.cache.len() > 200_000 {
            self.cache.clear();
        }
        self.cache.insert(ctx, fired as usize);
        fired as usize
    }

    fn segment_forms(&mut self, sentence: &str) -> Vec<(String, bool)> {
        let line = jtrim(sentence);
        if line.is_empty() {
            return Vec::new();
        }
        let tags = self.initial_segmentation(line);
        let mut out = Vec::new();
        for i in 0..tags.len() {
            let fired = self.find_fired(&tags, i);
            let is_begin = if self.flat.depths[fired] > 0 {
                self.flat.conclusions[fired] == "B"
            } else {
                tags[i].1 == "B"
            };
            out.push((tags[i].0.clone(), is_begin));
        }
        out
    }

    fn segment_tokenized_string(&mut self, sentence: &str) -> String {
        let mut sb = String::new();
        for (form, is_begin) in self.segment_forms(sentence) {
            sb.push(if is_begin { ' ' } else { '_' });
            sb.push_str(&form);
        }
        jtrim(&sb).to_string()
    }

    fn segment_raw_string(&mut self, text: &str) -> String {
        let joined = self.tokenize(text).join(" ");
        self.segment_tokenized_string(&joined)
    }
}

fn join_sentence(tokens: &[String]) -> String {
    let parts: Vec<&String> = tokens.iter().filter(|t| !t.is_empty() && t.as_str() != " ").collect();
    parts.iter().map(|s| s.as_str()).collect::<Vec<_>>().join(" ").trim().to_string()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() != 4 {
        eprintln!("usage: {} <cun-seg.bin> <input.txt> <output.txt>", args[0]);
        std::process::exit(2);
    }
    let mut engine = Engine::load(&args[1])?;
    let input = std::fs::File::open(&args[2])?;
    let output = std::fs::File::create(&args[3])?;
    let reader = BufReader::new(input);
    let mut writer = BufWriter::new(output);
    for line in reader.lines() {
        // Same as Python `_clean`: every Unicode space becomes ' ' (U+001C..1F are spaces for Python only).
        let line: String = line?
            .chars()
            .map(|c| if c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c) { ' ' } else { c })
            .collect();
        let segmented = engine.segment_raw_string(&line);
        writeln!(writer, "{}", segmented)?;
    }
    writer.flush()?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Expected values are the output of the Java Tokenizer.
    #[test]
    fn tokens_match_the_java_reference() {
        let Ok(engine) = Engine::load("../models/cun-seg.bin") else { return };
        for (text, tokens) in [
            ("10:30", "10:30"),
            ("tuoitre.vn/abc-1.htm", "tuoitre.vn/abc-1.htm"),
            ("7.000km2", "7.000 km2"),
            ("300km/s", "300k m/s"),
            ("PGS.TS.BS", "P GS.TS . BS"),
        ] {
            assert_eq!(engine.tokenize(text).join(" "), tokens);
        }
    }
}
