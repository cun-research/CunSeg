// Parity harness: featurize.rs and the shipped ONNX model against ../fixture.json (made by
// examples/make_fixture.py from the Python reference): syllables, model inputs, argmax, words, OOV ids.
//   cargo run --release [-- other_fixture.json]        (exit 0 = identical to the reference)
mod featurize;

use featurize::{chunk_syllables, line_starts, oov_id, split_syllables, words, Vocab};
use ort::{session::Session, value::Tensor};
use serde_json::{json, Value};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let path = std::env::args().nth(1).map_or(root.join("examples/fixture.json"), Into::into);
    let fx: Value = serde_json::from_str(&std::fs::read_to_string(path)?)?;
    let vocab: Vocab = serde_json::from_str(&std::fs::read_to_string(root.join(fx["vocab"].as_str().unwrap()))?)?;
    let mut fail = 0;
    for p in fx["oov"].as_array().unwrap() {
        let got = oov_id(p["lower"].as_str().unwrap(), p["n_vocab"].as_u64().unwrap(), p["buckets"].as_u64().unwrap());
        if got != p["id"].as_i64().unwrap() { eprintln!("OOV mismatch {}: {got}", p["lower"]); fail += 1; }
    }
    let mut session = Session::builder()?.with_intra_threads(1)?.commit_from_file(root.join(fx["model"].as_str().unwrap()))?;
    let (fd, cl) = (fx["feat_dim"].as_u64().unwrap() as usize, fx["char_len"].as_u64().unwrap() as usize);
    let cases = fx["cases"].as_array().unwrap();
    for c in cases {
        let text = c["text"].as_str().unwrap();
        let (sylls, breaks) = (split_syllables(text), line_starts(text));
        let chunks = chunk_syllables(&sylls, 512, &breaks);
        let mut all = featurize::Encoded::default();
        let mut labels: Vec<i64> = vec![];
        for chunk in &chunks {
            let (t, x) = (chunk.len(), vocab.encode(chunk));
            all.syll_ids.extend(&x.syll_ids);
            all.char_ids.extend(&x.char_ids);
            all.char_mask.extend(&x.char_mask);
            all.feats.extend(&x.feats);
            all.mask.extend(&x.mask);
            let out = session.run(ort::inputs![
                "syll_ids"  => Tensor::from_array(([1, t], x.syll_ids))?,
                "char_ids"  => Tensor::from_array(([1, t, cl], x.char_ids))?,
                "char_mask" => Tensor::from_array(([1, t, cl], x.char_mask))?,
                "feats"     => Tensor::from_array(([1, t, fd], x.feats))?,
                "mask"      => Tensor::from_array(([1, t, 1], x.mask))?,
            ])?;
            let (_, logits) = out["logits"].try_extract_tensor::<f32>()?;
            labels.extend(logits.chunks(2).map(|r| (r[1] > r[0]) as i64));
        }
        let ints = |v: &[f32]| v.iter().map(|&x| x as i64).collect::<Vec<_>>();
        let got = json!({"syllables": sylls, "chunks": chunks.iter().map(Vec::len).collect::<Vec<_>>(), "syll_ids": all.syll_ids,
            "char_ids": all.char_ids, "char_mask": ints(&all.char_mask), "feats": ints(&all.feats), "mask": ints(&all.mask),
            "labels": labels, "words": words(&sylls, &labels, &breaks)});
        for k in ["syllables", "chunks", "syll_ids", "char_ids", "char_mask", "feats", "mask", "labels", "words"] {
            if got[k] != c[k] { eprintln!("{k} mismatch: {text:?}"); fail += 1; break; }
        }
    }
    println!("rust parity: {} cases, {} OOV probes, {fail} failures", cases.len(), fx["oov"].as_array().unwrap().len());
    std::process::exit(if fail > 0 { 1 } else { 0 });
}
