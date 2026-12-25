//! Small helpers that both command lines need.
use crate::{Error, Result};
use std::io::Read;
use std::sync::atomic::{AtomicUsize, Ordering};

/// Command line options, `--name value` or `--name=value`.
pub struct Args { left: std::vec::IntoIter<String>, name: String, value: Option<String> }

impl Args {
    /// `args`: without the name of the program.
    pub fn new(args: Vec<String>) -> Args { Args { left: args.into_iter(), name: String::new(), value: None } }

    pub fn of_process() -> Vec<String> { std::env::args_os().skip(1).map(|a| a.to_string_lossy().into_owned()).collect() }

    /// Value of the option that `next` returned last.
    pub fn value(&mut self) -> Result<String> {
        self.value.take().or_else(|| self.left.next()).ok_or_else(|| Error(format!("{} needs a value", self.name)))
    }
}

impl Iterator for Args {
    type Item = String;
    fn next(&mut self) -> Option<String> {
        let a = self.left.next()?;
        (self.name, self.value) = match a.split_once('=') { Some((name, value)) if a.starts_with("--") => (name.into(), Some(value.into())), _ => (a, None) };
        Some(self.name.clone())
    }
}

/// Text of a file; "-" is stdin.
pub fn read_input(file: &str) -> Result<String> {
    let mut text = String::new();
    if file == "-" { std::io::stdin().read_to_string(&mut text).map(|_| ()) } else { std::fs::read_to_string(file).map(|t| text = t) }.map_err(|e| Error(format!("{file}: {e}")))?;
    Ok(text)
}

/// Lines like str.splitlines() of Python.
pub fn split_lines(text: &str) -> Vec<&str> {
    let (mut out, mut start, mut it) = (vec![], 0, text.char_indices().peekable());
    while let Some((i, c)) = it.next() {
        if !matches!(c, '\n' | '\r' | '\x0b' | '\x0c' | '\x1c'..='\x1e' | '\u{85}' | '\u{2028}' | '\u{2029}') { continue; }
        out.push(&text[start..i]);
        start = i + c.len_utf8();
        if c == '\r' && it.next_if(|n| n.1 == '\n').is_some() { start += 1; }
    }
    if start < text.len() { out.push(&text[start..]); }
    out
}

/// `job(worker, 0..n)` on several threads (0: all of the processor), each with a worker of its own; results in order.
pub fn parallel<W, T: Send>(n: usize, threads: usize, worker: impl Fn() -> W + Sync, job: impl Fn(&mut W, usize) -> Result<T> + Sync) -> Result<Vec<T>> {
    let threads = if threads == 0 { std::thread::available_parallelism().map_or(1, usize::from) } else { threads };
    let next = AtomicUsize::new(0);
    let work = || {
        let (mut own, mut done) = (worker(), vec![]);
        loop {
            let k = next.fetch_add(1, Ordering::Relaxed);
            if k >= n { return Ok(done); }
            done.push((k, job(&mut own, k)?));
        }
    };
    let mut done: Vec<(usize, T)> = vec![];
    std::thread::scope(|s| {
        let others: Vec<_> = (1..threads.min(n)).map(|_| s.spawn(work)).collect();
        let mut parts: Vec<Result<Vec<_>>> = vec![work()];
        parts.extend(others.into_iter().map(|h| h.join().unwrap_or_else(|_| Err(Error("a thread stopped".into())))));
        parts.into_iter().try_for_each(|p| p.map(|p| done.extend(p)))
    })?;
    done.sort_unstable_by_key(|x| x.0);
    Ok(done.into_iter().map(|x| x.1).collect())
}
