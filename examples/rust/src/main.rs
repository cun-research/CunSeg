// Parity harness: runs the shipped ONNX model on ../fixture.json inputs (made by
// examples/make_fixture.py from the Python reference) and checks argmax + OOV ids.
//   cargo run --release        (exit 0 = identical to the reference)
use blake2::{digest::{Update, VariableOutput}, Blake2bVar};
use ort::{session::Session, value::Tensor};
use serde_json::Value;

fn oov_id(lower: &str, n_vocab: u64, buckets: u64) -> i64 {
    let mut h = Blake2bVar::new(8).unwrap();
    h.update(lower.as_bytes());
    let mut d = [0u8; 8];
    h.finalize_variable(&mut d).unwrap();
    (1 + n_vocab + u64::from_le_bytes(d) % buckets) as i64
}

fn ints(v: &Value) -> Vec<i64> { v.as_array().unwrap().iter().map(|x| x.as_i64().unwrap()).collect() }
fn floats(v: &Value) -> Vec<f32> { v.as_array().unwrap().iter().map(|x| x.as_f64().unwrap() as f32).collect() }

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
    let fx: Value = serde_json::from_str(&std::fs::read_to_string(root.join("examples/fixture.json"))?)?;
    let mut fail = 0;
    for p in fx["oov"].as_array().unwrap() {
        let got = oov_id(p["lower"].as_str().unwrap(), p["n_vocab"].as_u64().unwrap(), p["buckets"].as_u64().unwrap());
        if got != p["id"].as_i64().unwrap() { eprintln!("OOV mismatch {}: {got}", p["lower"]); fail += 1; }
    }
    let mut s = Session::builder()?.with_intra_threads(1)?.commit_from_file(root.join(fx["model"].as_str().unwrap()))?;
    let (fd, cl) = (fx["feat_dim"].as_u64().unwrap() as usize, fx["char_len"].as_u64().unwrap() as usize);
    let cases = fx["cases"].as_array().unwrap();
    for c in cases {
        let t = c["T"].as_u64().unwrap() as usize;
        let out = s.run(ort::inputs![
            "syll_ids"  => Tensor::from_array(([1, t], ints(&c["syll_ids"])))?,
            "char_ids"  => Tensor::from_array(([1, t, cl], ints(&c["char_ids"])))?,
            "char_mask" => Tensor::from_array(([1, t, cl], floats(&c["char_mask"])))?,
            "feats"     => Tensor::from_array(([1, t, fd], floats(&c["feats"])))?,
            "mask"      => Tensor::from_array(([1, t, 1], floats(&c["mask"])))?,
        ])?;
        for name in fx["outputs"].as_array().unwrap() {
            let name = name.as_str().unwrap();
            let (shape, data) = out[name].try_extract_tensor::<f32>()?;
            let k = shape[2] as usize;
            let got: Vec<i64> = data.chunks(k)
                .map(|r| r.iter().enumerate().fold(0, |b, (i, v)| if *v > r[b] { i } else { b }) as i64)
                .collect();
            if got != ints(&c["argmax"][name]) { eprintln!("{name} mismatch: {}", c["text"]); fail += 1; }
        }
    }
    println!("rust parity: {} cases, {} OOV probes, {fail} failures", cases.len(), fx["oov"].as_array().unwrap().len());
    std::process::exit(if fail > 0 { 1 } else { 0 });
}
