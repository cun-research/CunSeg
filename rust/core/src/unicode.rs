//! Character classes with the meaning they have in Python.
use std::borrow::Cow;
use unicode_normalization::{is_nfc_quick, IsNormalized, UnicodeNormalization};
use unicode_properties::{GeneralCategory as Gc, GeneralCategoryGroup as Group, UnicodeGeneralCategory};

/// Letters of Vietnamese and other Latin text, all precomposed: U+00C0..U+024F without × and ÷, U+1E00..U+1EFF.
fn latin(c: char) -> bool { matches!(c, '\u{c0}'..='\u{24f}' | '\u{1e00}'..='\u{1eff}') && !matches!(c, '×' | '÷') }

/// str.isspace(); char::is_whitespace has no U+001C..U+001F.
pub fn is_space(c: char) -> bool { c.is_whitespace() || ('\x1c'..='\x1f').contains(&c) }
/// str.isalpha()
pub fn is_letter(c: char) -> bool { c.is_ascii_alphabetic() || !c.is_ascii() && (latin(c) || c.general_category_group() == Group::Letter) }
/// str.isdecimal(): category Nd
pub fn is_digit(c: char) -> bool { c.is_ascii_digit() || !c.is_ascii() && !latin(c) && c.general_category() == Gc::DecimalNumber }
/// str.isdigit(): Numeric_Type Decimal or Digit: "²" and "①" count, "½" does not.
pub fn isdigit(c: char) -> bool {
    is_digit(c) || matches!(c as u32, 0xb2..=0xb3 | 0xb9 | 0x1369..=0x1371 | 0x19da | 0x2070 | 0x2074..=0x2079 | 0x2080..=0x2089
        | 0x2460..=0x2468 | 0x2474..=0x247c | 0x2488..=0x2490 | 0x24ea | 0x24f5..=0x24fd | 0x24ff | 0x2776..=0x277e
        | 0x2780..=0x2788 | 0x278a..=0x2792 | 0x10a40..=0x10a43 | 0x10e60..=0x10e68 | 0x11052..=0x1105a | 0x1f100..=0x1f10a)
}
/// Category Lu
pub fn is_upper(c: char) -> bool { if c.is_ascii() { c.is_ascii_uppercase() } else { c.is_uppercase() && c.general_category() == Gc::UppercaseLetter } }
/// Category Ll
pub fn is_lower(c: char) -> bool { if c.is_ascii() { c.is_ascii_lowercase() } else { c.is_lowercase() && c.general_category() == Gc::LowercaseLetter } }
pub fn is_title(c: char) -> bool { !c.is_ascii() && c.general_category() == Gc::TitlecaseLetter }
/// str.isalnum() of one character
pub fn is_alnum(c: char) -> bool { is_letter(c) || c.is_numeric() }
/// str.isupper()
pub fn str_is_upper(s: &str) -> bool { s.chars().any(char::is_uppercase) && !s.chars().any(|c| c.is_lowercase() || is_title(c)) }

pub enum WordClass { Same, OnlyPython, OnlyRust }

/// Is the character a word character (`\w`) in Python and in the regex crate?
pub fn word_class(c: char) -> WordClass {
    if c.is_ascii() || latin(c) { return WordClass::Same; }
    let rust = c.is_alphabetic() || matches!(c, '\u{200c}' | '\u{200d}') || c.general_category_group() == Group::Mark
        || matches!(c.general_category(), Gc::DecimalNumber | Gc::ConnectorPunctuation);
    match (is_alnum(c), rust) { (true, false) => WordClass::OnlyPython, (false, true) => WordClass::OnlyRust, _ => WordClass::Same }
}

pub fn nfc(text: &str) -> Cow<'_, str> {
    if text.chars().all(composed) || is_nfc_quick(text.chars()) == IsNormalized::Yes { text.into() } else { text.nfc().collect::<String>().into() }
}

/// Characters that NFC never changes, not even next to each other: a short way for nearly all Vietnamese text.
fn composed(c: char) -> bool { c < '\u{300}' || matches!(c, '\u{1e00}'..='\u{1eff}' | '\u{2010}'..='\u{2027}') }

/// NFC, then one ' ' for every space character except the line break, so offsets stay.
pub fn clean(text: &str) -> Cow<'_, str> {
    let text = nfc(text);
    let other = |c: char| c != ' ' && c != '\n' && is_space(c);
    if text.contains(other) { text.chars().map(|c| if other(c) { ' ' } else { c }).collect::<String>().into() } else { text }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_short_ways_are_right() {
        for c in '\0'..=char::MAX {
            if composed(c) { assert_eq!(is_nfc_quick(std::iter::once(c)), IsNormalized::Yes, "{c:?}"); }
            if latin(c) { assert_eq!(c.general_category_group(), Group::Letter, "{c:?}"); }
        }
    }
}
