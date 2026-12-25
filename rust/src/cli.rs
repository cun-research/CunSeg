//! cunseg [options] [files] > out.txt      The same options and output as the Python command `cunseg`.
use cun_core::text::{parallel, read_input, split_lines, Args};
use cun_core::unicode::is_space;
use crate::{Mode, Segmenter};
use std::io::Write;
use std::path::Path;

const HELP: &str = "cunseg [--model-path FILE.onnx|cun-seg.bin|DIR] [--model-dir DIR] [--mode auto|neural|native] [--profile balanced|max|lite|nano]
       [--normalize-surface] [--threads N] [--json|--offsets] [--version] [files; '-' = stdin] > out.txt";

/// Lists as json.dumps() of Python writes them.
fn json(items: impl Iterator<Item = serde_json::Result<String>>) -> crate::Result<String> {
    Ok(format!("[{}]", items.collect::<serde_json::Result<Vec<_>>>().map_err(|e| crate::Error(e.to_string()))?.join(", ")))
}

fn run(args: Vec<String>, bundled: Option<&Path>) -> Result<(), Box<dyn std::error::Error>> {
    let (mut path, mut dir, mut mode, mut profile, mut threads, mut normalize) = (None, None, Mode::Auto, None, 1, false);
    let (mut json_form, mut offsets, mut files) = (false, false, vec![]);
    let mut args = Args::new(args);
    while let Some(a) = args.next() {
        match a.as_str() {
            "--model-path" => path = Some(args.value()?),
            "--model-dir" => dir = Some(args.value()?),
            "--mode" => mode = args.value()?.parse()?,
            "--profile" => profile = Some(args.value()?.parse()?),
            "--threads" => threads = args.value()?.parse()?,
            "--normalize-surface" => normalize = true,
            "--json" => json_form = true,
            "--offsets" => offsets = true,
            "--version" => { println!("cunseg {}", env!("CARGO_PKG_VERSION")); return Ok(()); }
            "-h" | "--help" => { println!("{HELP}"); return Ok(()); }
            _ if a.starts_with('-') && a != "-" => return Err(format!("unknown option {a}\n{HELP}").into()),
            _ => files.push(a),
        }
    }
    let mut model = Segmenter::load(crate::find_model(path.as_deref().map(Path::new), dir.as_deref().map(Path::new), bundled, mode, profile)?)?;
    model.normalize_surface = normalize;
    if files.is_empty() { files.push("-".into()); }
    let texts = files.iter().map(|f| read_input(f)).collect::<Result<Vec<_>, _>>()?;
    let lines: Vec<&str> = texts.iter().flat_map(|t| split_lines(t)).collect();
    let out = parallel(lines.len(), threads, || model.clone(), |own, k| {
        let line = lines[k];
        if line.chars().all(is_space) { return Ok(String::new()); }
        if offsets {
            json(own.segment_offsets(line)?.iter().map(|w| Ok(format!("{{\"text\": {}, \"start\": {}, \"end\": {}}}", serde_json::to_string(&w.text)?, w.start, w.end))))
        } else if json_form {
            json(own.segment_words(line)?.iter().map(serde_json::to_string))
        } else {
            own.segment(line)
        }
    })?;
    let mut stdout = std::io::stdout().lock();
    stdout.write_all(out.join("\n").as_bytes())?;
    if !out.is_empty() { stdout.write_all(b"\n")?; }
    Ok(stdout.flush()?)
}

/// Runs the command; `bundled`: folder with the model to use when none is given. Returns the exit code.
pub fn main(args: Vec<String>, bundled: Option<&Path>) -> u8 {
    match run(args, bundled) {
        Ok(()) => 0,
        Err(e) if e.downcast_ref::<std::io::Error>().is_some_and(|e| e.kind() == std::io::ErrorKind::BrokenPipe) => 0, // `cunseg x | head`
        Err(e) => { eprintln!("cunseg: {e}"); 2 }
    }
}
