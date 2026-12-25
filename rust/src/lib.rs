//! CunSeg in Rust: the same words as `Segmenter` of the Python package.
pub mod cli;
pub mod ffi;
mod native;
mod neural;
#[cfg(feature = "python")]
mod python;

pub use cun_core::{Error, Isa, Result};
use native::Native;
use neural::Neural;
use std::path::{Path, PathBuf};
use std::str::FromStr;

fn bad(text: impl Into<String>) -> Error { Error(text.into()) }

/// A word, its syllables joined with "_", and its place: characters of the NFC form of the text, `end` exclusive.
#[derive(Clone, Debug, PartialEq, serde::Serialize)]
pub struct WordSpan { pub text: String, pub start: usize, pub end: usize }

/// Auto: the neural model, or the rules where only `cun-seg.bin` is there. Native: the rules (RDRsegmenter).
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub enum Mode { #[default] Auto, Neural, Native }

impl FromStr for Mode {
    type Err = Error;
    fn from_str(s: &str) -> Result<Mode> {
        match s { "auto" => Ok(Mode::Auto), "neural" => Ok(Mode::Neural), "native" => Ok(Mode::Native), _ => Err(bad(format!("unknown mode {s:?} (auto, neural, native)"))) }
    }
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Profile { Balanced, Max, Lite, Nano }

impl FromStr for Profile {
    type Err = Error;
    fn from_str(s: &str) -> Result<Profile> {
        match s {
            "balanced" => Ok(Profile::Balanced),
            "max" | "fp32" => Ok(Profile::Max),
            "lite" | "medium" | "compact" => Ok(Profile::Lite),
            "nano" | "low" | "tiny" => Ok(Profile::Nano),
            _ => Err(bad(format!("unknown profile {s:?} (balanced, max, lite, nano)"))),
        }
    }
}

impl Profile {
    /// The .onnx file and its vocabulary.
    fn files(self) -> [&'static str; 2] {
        match self {
            Profile::Balanced => ["cun-seg.onnx", "vocab.json"],
            Profile::Max => ["cun-seg-max.onnx", "vocab.json"],
            Profile::Lite => ["cun-seg-lite.onnx", "vocab-lite.json"],
            Profile::Nano => ["cun-seg-nano.onnx", "vocab-nano.json"],
        }
    }

    pub fn name(self) -> &'static str { ["balanced", "max", "lite", "nano"][self as usize] }

    /// Of a file that may have a name of an old version.
    fn of(file: &str) -> Profile {
        let has = |any: &[&str]| any.iter().any(|x| file.contains(x));
        if has(&["nano", "low"]) { Profile::Nano } else if has(&["lite", "medium", "compact"]) { Profile::Lite } else if has(&["fp32", "max"]) { Profile::Max } else { Profile::Balanced }
    }
}

const RULES: &str = "cun-seg.bin";
const MODEL_NAMES: [&str; 12] = ["cun-seg.onnx", "cun-seg-max.onnx", "cun-seg-lite.onnx", "cun-seg-nano.onnx", "cun-seg-fp32.onnx", "cun-seg-medium.onnx",
    "cun-seg-low.onnx", "cun-seg-compact.onnx", "cun-seg-q8.onnx", "seg.onnx", "model.int8.onnx", "model.onnx"];

fn name(path: &Path) -> String { path.file_name().unwrap_or_default().to_string_lossy().into_owned() }

fn vocab_of(onnx: &Path) -> Option<PathBuf> {
    let name = name(onnx);
    let own: &[&str] = if name.contains("nano") || name.contains("low") { &["vocab-nano.json", "vocab-low.json"] }
        else if name.contains("lite") || name.contains("medium") { &["vocab-lite.json", "vocab-medium.json"] }
        else if name.contains("compact") { &["vocab-compact.json", "vocab-lite.json"] } else { &[] };
    own.iter().chain(&["vocab.json"]).map(|v| onnx.with_file_name(v)).find(|p| p.is_file())
}

fn onnx_in(place: &Path, profile: Option<Profile>) -> Option<PathBuf> {
    let file = |p: PathBuf| (p.is_file() && vocab_of(&p).is_some()).then_some(p);
    if !place.is_dir() { return file(place.into()).filter(|p| p.extension().is_some_and(|e| e == "onnx")); }
    match profile {
        // a profile without its files is an error, never another model
        Some(p) => p.files().iter().all(|f| place.join(f).is_file()).then(|| place.join(p.files()[0])),
        None => MODEL_NAMES.iter().find_map(|n| file(place.join(n))),
    }
}

fn rules_in(place: &Path) -> Option<PathBuf> {
    let p = if place.is_dir() { place.join(RULES) } else { place.into() };
    (p.is_file() && name(&p) == RULES).then_some(p)
}

/// The model file to use: `model_path` or `model_dir` if one is given (another model never takes their place), else
/// $CUNSEG_MODEL_DIR, $CUNSEG_MODEL_PATH, `bundled` (default: `models` beside the program), ./models/cunseg, ./models.
pub fn find_model(model_path: Option<&Path>, model_dir: Option<&Path>, bundled: Option<&Path>, mode: Mode, profile: Option<Profile>) -> Result<PathBuf> {
    let onnx = || cun_core::find_model(&[model_path, model_dir], "cunseg", bundled, |p| onnx_in(p, profile));
    let rules = || cun_core::find_model(&[model_dir, model_path], "cunseg", bundled, rules_in);
    match (mode, profile) { (Mode::Native, _) => rules(), (Mode::Auto, None) => onnx().or_else(rules), _ => onnx() }.ok_or_else(|| bad(format!(
        "no CunSeg model ({}): give its file or folder, or set CUNSEG_MODEL_DIR",
        if mode == Mode::Native { RULES.into() } else { profile.unwrap_or(Profile::Balanced).files().join(" with ") + " beside it" })))
}

#[derive(Clone)]
enum Engine { Native(Native), Neural(Neural) }

/// Neural model or rule engine. `clone()` shares the model: one clone per thread.
#[derive(Clone)]
pub struct Segmenter {
    engine: Engine,
    path: PathBuf,
    /// Neural words in the spelling of the rule engine: hoá, khoẻ, thuỷ instead of hóa, khỏe, thủy.
    pub normalize_surface: bool,
}

/// The last 3 only for a neural model.
pub struct ModelInfo { pub mode: Mode, pub model_path: PathBuf, pub bytes: usize, pub sha256: String, pub profile: Option<Profile>, pub vocab_size: usize, pub hash_buckets: u64 }

impl Segmenter {
    /// `path`: an .onnx file with its vocabulary beside it, `cun-seg.bin`, or a folder with them. See `find_model`.
    pub fn load(path: impl AsRef<Path>) -> Result<Self> { Self::load_for(path, Isa::detect()) }

    pub fn load_for(path: impl AsRef<Path>, isa: Isa) -> Result<Self> {
        let path = find_model(Some(path.as_ref()), None, None, Mode::Auto, None)?;
        let engine = match vocab_of(&path) {
            Some(vocab) if name(&path) != RULES => Engine::Neural(Neural::from_bytes(&cun_core::read(&path)?, &cun_core::read(&vocab)?, isa)?),
            _ => Engine::Native(Native::from_bytes(&cun_core::read(&path)?)?),
        };
        Ok(Segmenter { engine, path, normalize_surface: false })
    }

    /// A neural model from the contents of its .onnx file and its vocabulary.
    pub fn from_bytes(onnx: &[u8], vocab: &[u8], isa: Isa) -> Result<Self> {
        Ok(Segmenter { engine: Engine::Neural(Neural::from_bytes(onnx, vocab, isa)?), path: PathBuf::new(), normalize_surface: false })
    }

    pub fn segment_offsets(&mut self, text: &str) -> Result<Vec<WordSpan>> {
        match &mut self.engine {
            Engine::Native(s) => Ok(s.segment_offsets(text)),
            Engine::Neural(s) => {
                let mut words = s.segment_offsets(text)?;
                if self.normalize_surface { for w in &mut words { neural::normalize(&mut w.text); } }
                Ok(words)
            }
        }
    }

    pub fn segment_words(&mut self, text: &str) -> Result<Vec<String>> {
        if let Engine::Native(s) = &mut self.engine { return Ok(s.segment_words(text)); }
        Ok(self.segment_offsets(text)?.into_iter().map(|w| w.text).collect())
    }

    /// The words with one space between them.
    pub fn segment(&mut self, text: &str) -> Result<String> {
        if let Engine::Native(s) = &mut self.engine { return Ok(s.segment(text)); }
        Ok(self.segment_words(text)?.join(" "))
    }

    /// `segment` for many texts, on `threads` threads (0: all of the processor).
    pub fn segment_batch<T: AsRef<str> + Sync>(&self, texts: &[T], threads: usize) -> Result<Vec<String>> {
        cun_core::text::parallel(texts.len(), threads, || self.clone(), |own, k| own.segment(texts[k].as_ref()))
    }

    pub fn model_info(&self) -> Result<ModelInfo> {
        let (bytes, sha256) = cun_core::size_and_sha256(&self.path)?;
        let (mode, profile, (vocab_size, hash_buckets)) = match &self.engine {
            Engine::Native(_) => (Mode::Native, None, (0, 0)),
            Engine::Neural(s) => (Mode::Neural, Some(Profile::of(&name(&self.path))), s.vocab_size()),
        };
        Ok(ModelInfo { mode, model_path: self.path.clone(), bytes, sha256, profile, vocab_size, hash_buckets })
    }
}

/// The syllables of a text as the neural model reads them, marks on their own, with their places as in `WordSpan`.
pub fn split_syllables(text: &str) -> Vec<WordSpan> {
    neural::split_syllables(&cun_core::unicode::nfc(text)).into_iter().map(|s| WordSpan { text: s.text.into(), start: s.start, end: s.end }).collect()
}
