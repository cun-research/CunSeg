//! Python module `cunseg._core`; `src/cunseg/__init__.py` has the classes that people use.
use crate::{find_model, Mode, Profile, Result, Segmenter, WordSpan};
use cun_core::unicode;
use pyo3::exceptions::{PyFileNotFoundError, PyRuntimeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use std::path::{Path, PathBuf};
use std::sync::Mutex;

type Span = (String, usize, usize);
fn spans(words: Vec<WordSpan>) -> Vec<Span> { words.into_iter().map(|w| (w.text, w.start, w.end)).collect() }

/// `idle`: working memories that no thread uses now.
#[pyclass(frozen)]
struct Model { model: Segmenter, idle: Mutex<Vec<Segmenter>> }

impl Model {
    /// Without the lock of the interpreter, so that Python threads run side by side.
    fn run<T: Send>(&self, py: Python<'_>, job: impl FnOnce(&mut Segmenter) -> Result<T> + Send) -> PyResult<T> {
        py.detach(|| {
            let mut own = self.idle.lock().unwrap().pop().unwrap_or_else(|| self.model.clone());
            let out = job(&mut own);
            self.idle.lock().unwrap().push(own);
            out
        }).map_err(|e| PyRuntimeError::new_err(e.0))
    }
}

#[pymethods]
impl Model {
    #[new]
    fn new(py: Python<'_>, model_path: Option<PathBuf>, model_dir: Option<PathBuf>, bundled: PathBuf, mode: &str, profile: Option<&str>, normalize_surface: bool) -> PyResult<Self> {
        let mode: Mode = mode.parse().map_err(|e: crate::Error| PyValueError::new_err(e.0))?;
        let profile = profile.map(str::parse::<Profile>).transpose().map_err(|e| PyValueError::new_err(e.0))?;
        let file = find_model(model_path.as_deref(), model_dir.as_deref(), Some(&bundled), mode, profile).map_err(|e| PyFileNotFoundError::new_err(e.0))?;
        let mut model = py.detach(|| Segmenter::load(file)).map_err(|e| PyRuntimeError::new_err(e.0))?;
        model.normalize_surface = normalize_surface;
        Ok(Model { model, idle: Mutex::default() })
    }

    fn segment(&self, py: Python<'_>, text: &str) -> PyResult<String> { self.run(py, |m| m.segment(text)) }
    fn segment_words(&self, py: Python<'_>, text: &str) -> PyResult<Vec<String>> { self.run(py, |m| m.segment_words(text)) }
    fn segment_offsets(&self, py: Python<'_>, text: &str) -> PyResult<Vec<Span>> { self.run(py, |m| m.segment_offsets(text)).map(spans) }
    fn segment_batch(&self, py: Python<'_>, texts: Vec<String>, threads: usize) -> PyResult<Vec<String>> { self.run(py, |m| m.segment_batch(&texts, threads)) }

    fn info<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyDict>> {
        let (i, d) = (self.model.model_info().map_err(|e| PyRuntimeError::new_err(e.0))?, PyDict::new(py));
        d.set_item("mode", if i.mode == Mode::Native { "native" } else { "neural" })?;
        d.set_item("model_path", i.model_path.to_string_lossy())?;
        d.set_item("bytes", i.bytes)?;
        d.set_item("sha256", i.sha256)?;
        d.set_item("labels", ["B", "I"])?;
        if let Some(p) = i.profile {
            d.set_item("profile", p.name())?;
            d.set_item("vocab_size", i.vocab_size)?;
            d.set_item("hash_buckets", i.hash_buckets)?;
        }
        Ok(d)
    }
}

#[pyfunction]
fn nfc(text: &str) -> String { unicode::nfc(text).into_owned() }
#[pyfunction]
fn split_syllables(text: &str) -> Vec<Span> { spans(crate::split_syllables(text)) }
#[pyfunction]
fn main(py: Python<'_>, args: Vec<String>, bundled: PathBuf) -> u8 { py.detach(|| crate::cli::main(args, Some(Path::new(&bundled)))) }

#[pymodule]
fn _core(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_class::<Model>()?;
    m.add_function(wrap_pyfunction!(nfc, m)?)?;
    m.add_function(wrap_pyfunction!(split_syllables, m)?)?;
    m.add_function(wrap_pyfunction!(main, m)?)
}
