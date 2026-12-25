//! Runs the ONNX files of CunCAPU and CunSeg without ONNX Runtime: syllable and character embeddings, a character
//! convolution, optionally embeddings of neighbouring syllables, residual blocks of dilated convolutions, linear
//! heads. INT8 (QDQ) and FP32 files.
//!
//! INT8 logits are equal to those of ONNX Runtime bit for bit on processors with VNNI, and the same on all others.
//! FP32 logits differ in the last bits because the sums run in another order (x86-64 without AVX2: also from the others).
//!
//! What it does not do that a general runtime does: whole convolution taps outside the sentence are skipped, inputs that
//! are zero after a ReLU are skipped, and embeddings and character convolution are kept per syllable.
mod kernel;
mod onnx;
pub mod text;
pub mod unicode;

pub use kernel::Isa;
use kernel::{Busy, Kernel, Packed, BLOCK, STEPS};
use onnx::{Graph, Node, Tensor};
use std::collections::HashMap;
use std::path::{Path, PathBuf};

#[derive(Debug)]
pub struct Error(pub String);
pub type Result<T> = std::result::Result<T, Error>;
impl std::fmt::Display for Error { fn fmt(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result { f.write_str(&self.0) } }
impl std::error::Error for Error {}
pub(crate) fn err(s: impl Into<String>) -> Error { Error(s.into()) }

/// Id of a syllable that the vocabulary of `known` syllables (id 1 and up) does not have: one of `buckets` behind them.
pub fn hash_id(lower: &str, known: usize, buckets: u64) -> usize {
    use blake2::digest::VariableOutput;
    let mut d = [0u8; 8];
    blake2::Blake2bVar::digest_variable(lower.as_bytes(), &mut d).unwrap(); // 8 bytes is a valid length
    1 + known + (u64::from_le_bytes(d) % buckets) as usize
}

/// The first place with a model. If one of `given` is there, only these count; else the variables <NAME>_MODEL_DIR and
/// <NAME>_MODEL_PATH, `bundled` (default: `models` beside the program), models/<name> and models.
pub fn find_model<T>(given: &[Option<&Path>], name: &str, bundled: Option<&Path>, model_in: impl Fn(&Path) -> Option<T>) -> Option<T> {
    if given.iter().any(Option::is_some) { return given.iter().flatten().find_map(|p| model_in(p)); }
    let variable = |end: &str| std::env::var_os(format!("{}_MODEL_{end}", name.to_uppercase())).filter(|v| !v.is_empty()).map(PathBuf::from);
    let own = bundled.map(PathBuf::from).or_else(|| Some(std::env::current_exe().ok()?.with_file_name("models")));
    [variable("DIR"), variable("PATH"), own, Some(Path::new("models").join(name)), Some("models".into())].into_iter().flatten().find_map(|p| model_in(&p))
}

pub fn read(path: &Path) -> Result<Vec<u8>> { std::fs::read(path).map_err(|e| err(format!("{}: {e}", path.display()))) }

pub fn size_and_sha256(path: &Path) -> Result<(usize, String)> {
    use sha2::Digest;
    let file = read(path)?;
    Ok((file.len(), sha2::Sha256::digest(&file).iter().map(|b| format!("{b:02x}")).collect()))
}

/// Model inputs of one syllable.
pub struct Syllable { pub id: usize, pub chars: Vec<usize>, pub feats: Vec<f32> }

/// Syllables that are kept, with one input row each.
const CACHE_ROWS: usize = 8192;

/// Working memory of one thread, for one `Net`.
#[derive(Default)]
pub struct Scratch {
    /// Place in `Buffers::known` and id.
    known: HashMap<Box<str>, (usize, usize)>,
    x: Vec<f32>,
    bytes: Buffers<u8>,
    floats: Buffers<f32>,
    busy: Busy,
    heads: Vec<Vec<f32>>,
}

/// known: inputs of the first layer for the kept syllables; input: the same for this text; conv, mix: inputs of a block;
/// zero: a row of padding.
#[derive(Default)]
struct Buffers<E> { known: Vec<E>, input: Vec<E>, conv: Vec<E>, mix: Vec<E>, zero: Vec<E> }

pub struct Net { model: Box<dyn Model>, isa: Isa }

impl Net {
    pub fn load(file: &[u8]) -> Result<Net> { Net::load_for(file, Isa::detect()) }

    /// With another set of instructions than the best one, for tests and measurements.
    pub fn load_for(file: &[u8], isa: Isa) -> Result<Net> {
        if !isa.available() { return Err(err(format!("this processor has no {isa:?}"))); }
        let g = onnx::read(file)?;
        let int8 = g.nodes.iter().any(|n| n.op == "DequantizeLinear");
        Ok(Net { model: if int8 { Box::new(Tcn::<u8>::build(&g, isa)?) } else { Box::new(Tcn::<f32>::build(&g, isa)?) }, isa })
    }

    pub fn isa(&self) -> Isa { self.isa }
    /// Features per syllable that the model reads.
    pub fn feats(&self) -> usize { self.model.feats() }

    /// Logits of every head, in the order of the outputs of the file: heads[h][t * labels + label].
    /// `encode` is called once per new syllable; its result must depend on nothing but the string.
    pub fn run<'s>(&self, s: &'s mut Scratch, sylls: &[&str], encode: &dyn Fn(&str) -> Syllable) -> Result<&'s [Vec<f32>]> {
        self.model.run(self.isa, s, sylls, encode)?;
        Ok(&s.heads)
    }
}

trait Model: Send + Sync {
    fn feats(&self) -> usize;
    fn run(&self, isa: Isa, s: &mut Scratch, sylls: &[&str], encode: &dyn Fn(&str) -> Syllable) -> Result<()>;
}

/// Quantization of a float value: scale and zero point.
type Quant = (f32, u8);

struct Table { dim: usize, data: Vec<u8>, quant: Option<Quant> }

impl Table {
    fn new(g: &Walk, name: &str) -> Result<Table> {
        let (t, quant) = g.weights(name)?;
        let &[_, dim] = &t.dims[..] else { return Err(err(format!("{name}: not a table"))) };
        let quant = match quant { Some(dq) => Some((floats(g.tensor(dq.inputs[1])?)?[0], g.tensor(dq.inputs[2])?.raw[0])), None => None };
        if t.dims.contains(&0) || t.raw.len() != t.dims[0] * dim * if quant.is_some() { 1 } else { 4 } { return Err(err(format!("{name}: wrong size"))); }
        Ok(Table { dim, data: t.raw.to_vec(), quant })
    }

    fn row_len(&self) -> usize { self.dim * if self.quant.is_some() { 1 } else { 4 } }
    fn rows(&self) -> usize { self.data.len() / self.row_len() }

    fn row(&self, i: usize, out: &mut [f32]) -> Result<()> {
        let size = self.row_len();
        let row = i.checked_mul(size).and_then(|a| self.data.get(a..a + size)).ok_or_else(|| err("id outside of the embedding table: vocabulary and model do not belong together"))?;
        match self.quant {
            Some((scale, zero)) => for (o, q) in out.iter_mut().zip(row) { *o = (i32::from(*q) - i32::from(zero)) as f32 * scale; },
            None => for (o, b) in out.iter_mut().zip(row.chunks_exact(4)) { *o = f32::from_le_bytes([b[0], b[1], b[2], b[3]]); },
        }
        Ok(())
    }
}

/// A layer with the quantization of its input.
struct Layer<E: Kernel> { p: Packed<E>, input: Quant }
/// Matrix, bias that is added to its output, and the extra bias of the last syllable.
struct Linear<E: Kernel> { layer: Layer<E>, bias: Vec<f32>, last: Vec<f32> }
struct CharConv<E: Kernel> { layer: Layer<E>, taps: usize, pad: usize }
/// x += mix(relu(conv(x))); `bias[left][right]`: bias when the left and right taps lie inside the sentence.
struct Block<E: Kernel> { conv: Layer<E>, dilation: usize, bias: [[Vec<E::Sum>; 2]; 2], mix: Layer<E> }

/// Embeddings of (syllable before, syllable) and (syllable, syllable after): row (a * left + b * right) mod rows; the
/// edge of the text has id 0.
struct Pairs { table: Table, left: u64, right: u64 }

impl Pairs {
    fn new(g: &Walk, gather: &Node, sum: &Node) -> Result<Pairs> {
        let factor = |product: &str| g.producer(product)?.inputs.iter().find_map(|i| g.g.init.get(i)).and_then(|t| Some(u64::from_le_bytes(t.raw[..].try_into().ok()?))).ok_or_else(|| err("pairs of syllables: unknown hash"));
        Ok(Pairs { table: Table::new(g, gather.inputs[0])?, left: factor(sum.inputs[0])?, right: factor(sum.inputs[1])? })
    }

    fn row(&self, a: usize, b: usize, out: &mut [f32]) -> Result<()> {
        let hash = (a as u64).wrapping_mul(self.left).wrapping_add((b as u64).wrapping_mul(self.right));
        self.table.row((hash % self.table.rows() as u64) as usize, out)
    }
}

struct Tcn<E: Kernel> { syll: Table, chars: Table, pairs: Option<Pairs>, char_convs: Vec<CharConv<E>>, proj: Linear<E>, blocks: Vec<Block<E>>, heads: Vec<Linear<E>> }

trait Build: Kernel {
    /// `node` is a Conv (`by_row`: its window as one long row) or a MatMul. `relu`: the quantization behind the ReLU.
    fn layer(g: &Walk, node: &Node, by_row: bool, relu: Option<Quant>) -> Result<Layer<Self>>;
    fn load(isa: Isa, x: &[f32], q: Quant, out: &mut [Self]);
    fn zero(q: Quant) -> Self;
    /// Bias of a convolution without the taps that are not used.
    fn bias(p: &Packed<Self>, used: [bool; 3]) -> Vec<Self::Sum>;
    fn buffers(s: &mut Scratch) -> &mut Buffers<Self>;
}

/// Shape of a weight as (outputs, taps, inputs) and the place of a value in the file.
fn shape(node: &Node, t: &Tensor) -> Result<([usize; 3], impl Fn(usize, usize, usize) -> usize)> {
    let (dims, conv) = match (node.op, &t.dims[..]) {
        ("Conv", &[o, i, k]) => ([o, k, i], true),
        ("MatMul", &[i, o]) => ([o, 1, i], false),
        _ => return Err(err(format!("{}: unknown shape of weights", node.op))),
    };
    let [outputs, taps, inputs] = dims;
    if outputs * taps * inputs == 0 { return Err(err("empty weights")); }
    Ok((dims, move |o, k, i| if conv { (o * inputs + i) * taps + k } else { i * outputs + o }))
}

impl Build for u8 {
    fn layer(g: &Walk, node: &Node, by_row: bool, relu: Option<Quant>) -> Result<Layer<u8>> {
        let (t, dq) = g.weights(node.inputs[1])?;
        let dq = dq.ok_or_else(|| err("INT8 file with a FP32 layer"))?;
        let ([outputs, taps, inputs], at) = shape(node, t)?;
        let (w, w_scale) = (&t.raw, floats(g.tensor(dq.inputs[1])?)?);
        if w.len() != outputs * taps * inputs || w_scale.len() != outputs || g.tensor(dq.inputs[2])?.raw.iter().any(|z| *z != 0) {
            return Err(err("weights are not quantized per output channel with zero point 0"));
        }
        let input = g.quant_of(node.inputs[0])?;
        let out = g.quant_after(node.outputs[0])?;
        let value = |o, k, i| w[at(o, k, i)] as i8;
        let mut p: Packed<u8> = if by_row { Packed::new(taps * inputs, outputs, 1, |o, _, i| value(o, i / inputs, i % inputs)) } else { Packed::new(inputs, outputs, taps, value) };
        p.bias = match node.inputs.get(2) {
            Some(b) => g.tensor(g.producer(b)?.inputs[0])?.raw.chunks_exact(4).map(|b| i32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect(),
            None => vec![0; outputs],
        };
        p.scale = w_scale.iter().map(|s| input.0 * s / out.0).collect();
        p.bias.resize(p.width(), 0);
        p.scale.resize(p.width(), 0.0);
        p.pad = (0..taps).map(|k| (0..p.width()).map(|o| if o < outputs { i32::from(input.1) * (0..inputs).map(|i| i32::from(value(o, k, i))).sum::<i32>() } else { 0 }).collect()).collect();
        let (lo, hi) = (-f32::from(out.1), 255.0 - f32::from(out.1));
        (p.limits, p.post) = match relu {
            None => ((lo, hi), out.0),
            Some((scale, zero)) => {
                if zero != 0 { return Err(err("the zero point behind a ReLU is not 0")); }
                // ONNX Runtime computes round(r * a / b); one multiplication must give the same for every r that exists.
                let same = |m: f32| (0..=hi as i32).all(|r| (r as f32 * m).round_ties_even().min(255.0) == (r as f32 * out.0 / scale).round_ties_even().min(255.0));
                let near = (out.0 / scale).to_bits();
                let post = (0..64).flat_map(|d| [near + d, near - d]).map(f32::from_bits).find(|m| same(*m));
                ((0.0, hi), post.ok_or_else(|| err("no exact factor between two quantizations"))?)
            }
        };
        if by_row || taps == 1 { for (o, b) in p.bias.iter_mut().enumerate() { *b = b.wrapping_sub(p.pad.iter().map(|z| z[o]).sum()); } }
        if g.isa == Isa::NeonDot { p.flip(); }
        Ok(Layer { p, input })
    }

    fn load(isa: Isa, x: &[f32], (scale, zero): Quant, out: &mut [u8]) { kernel::quantize(isa, x, scale, zero, out) }
    fn zero(q: Quant) -> u8 { q.1 }
    fn bias(p: &Packed<u8>, used: [bool; 3]) -> Vec<i32> {
        (0..p.width()).map(|o| p.bias[o].wrapping_sub((0..3).filter(|k| used[*k]).map(|k| p.pad[k][o]).sum())).collect()
    }
    fn buffers(s: &mut Scratch) -> &mut Buffers<u8> { &mut s.bytes }
}

impl Build for f32 {
    fn layer(g: &Walk, node: &Node, by_row: bool, _: Option<Quant>) -> Result<Layer<f32>> {
        let t = g.tensor(node.inputs[1])?;
        let ([outputs, taps, inputs], at) = shape(node, t)?;
        let w = floats(t)?;
        if w.len() != outputs * taps * inputs { return Err(err("weights have the wrong size")); }
        let mut p: Packed<f32> = if by_row { Packed::new(taps * inputs, outputs, 1, |o, _, i| w[at(o, i / inputs, i % inputs)]) } else { Packed::new(inputs, outputs, taps, |o, k, i| w[at(o, k, i)]) };
        p.bias = match node.inputs.get(2) { Some(b) => floats(g.tensor(b)?)?, None => vec![0.0; outputs] };
        p.bias.resize(p.width(), 0.0);
        Ok(Layer { p, input: (1.0, 0) })
    }

    fn load(_: Isa, x: &[f32], _: Quant, out: &mut [f32]) { out.copy_from_slice(x) }
    fn zero(_: Quant) -> f32 { 0.0 }
    fn bias(p: &Packed<f32>, _: [bool; 3]) -> Vec<f32> { p.bias.clone() }
    fn buffers(s: &mut Scratch) -> &mut Buffers<f32> { &mut s.floats }
}

fn floats(t: &Tensor) -> Result<Vec<f32>> {
    if t.raw.is_empty() || t.raw.len() % 4 != 0 { return Err(err("expected FP32 values")); }
    Ok(t.raw.chunks_exact(4).map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])).collect())
}

/// Finds its way in the graph by the names of the values.
struct Walk<'a> { isa: Isa, g: &'a Graph<'a>, made_by: HashMap<&'a str, usize>, used_by: HashMap<&'a str, Vec<usize>> }

impl<'a> Walk<'a> {
    fn new(g: &'a Graph<'a>, isa: Isa) -> Self {
        let (mut made_by, mut used_by) = (HashMap::new(), HashMap::<&str, Vec<usize>>::new());
        for (k, n) in g.nodes.iter().enumerate() {
            for o in &n.outputs { made_by.insert(*o, k); }
            for i in &n.inputs { used_by.entry(i).or_default().push(k); }
        }
        Walk { isa, g, made_by, used_by }
    }
    fn tensor(&self, name: &str) -> Result<&'a Tensor<'a>> { self.g.init.get(name).ok_or_else(|| err(format!("{name}: no such weights"))) }
    fn producer(&self, name: &str) -> Result<&'a Node<'a>> {
        let n = self.made_by.get(name).map(|k| &self.g.nodes[*k]).ok_or_else(|| err(format!("{name}: no such value")))?;
        if n.op == "DequantizeLinear" && n.inputs.len() < 3 { return Err(err("DequantizeLinear without a zero point")); }
        Ok(n)
    }
    /// Weights, with the DequantizeLinear node when they are INT8.
    fn weights(&self, name: &str) -> Result<(&'a Tensor<'a>, Option<&'a Node<'a>>)> {
        if let Some(t) = self.g.init.get(name) { return Ok((t, None)); }
        let dq = self.producer(name)?;
        Ok((self.tensor(dq.inputs[0])?, Some(dq)))
    }
    fn quant(&self, n: &Node) -> Result<Quant> {
        if !n.op.ends_with("quantizeLinear") && n.op != "QuantizeLinear" || n.inputs.len() < 3 { return Err(err(format!("expected a quantized value, found {}", n.op))); }
        let (s, z) = (floats(self.tensor(n.inputs[1])?)?, &self.tensor(n.inputs[2])?.raw);
        if s.len() != 1 || z.len() != 1 { return Err(err("activations are not quantized per tensor")); }
        Ok((s[0], z[0]))
    }
    /// Quantization of a value that a DequantizeLinear made.
    fn quant_of(&self, name: &str) -> Result<Quant> { self.quant(self.producer(name)?) }
    fn next(&self, name: &str) -> Result<&'a Node<'a>> {
        let k = self.used_by.get(name).and_then(|v| v.first()).ok_or_else(|| err(format!("{name}: not used")))?;
        Ok(&self.g.nodes[*k])
    }
    fn quant_after(&self, name: &str) -> Result<Quant> { self.quant(self.next(name)?) }

    /// The bias behind a MatMul and the output of the file that it leads to, if any.
    fn follow(&self, matmul: &Node<'a>) -> Result<(Vec<f32>, Option<usize>)> {
        let (mut name, mut bias) = (matmul.outputs[0], None);
        loop {
            if let Some(o) = self.g.outputs.iter().position(|o| *o == name) { return Ok((bias.ok_or_else(|| err("head without a bias"))?, Some(o))); }
            let n = self.next(name)?;
            if n.op == "Add" && bias.is_none() {
                bias = Some(floats(self.tensor(n.inputs[usize::from(n.inputs[0] == name)])?)?);
            } else if !matches!(n.op, "Add" | "Mul" | "QuantizeLinear" | "DequantizeLinear") || n.op == "Mul" && self.g.nodes.iter().any(|c| c.op == "Conv" && c.inputs[0] == name) {
                return Ok((bias.ok_or_else(|| err("layer without a bias"))?, None));
            }
            name = n.outputs[0];
        }
    }
}

impl<E: Build> Tcn<E> {
    fn build(g: &Graph, isa: Isa) -> Result<Self> {
        let g = &Walk::new(g, isa);
        let named = |op: &str| g.g.nodes.iter().filter(|n| n.op == op && n.inputs.len() > 1 && !n.outputs.is_empty()).collect::<Vec<_>>();
        let (convs, matmuls) = (named("Conv"), named("MatMul"));
        // the tables are the Gather nodes that read FP32 or INT8 weights, not shapes
        let tables: Vec<_> = named("Gather").into_iter().filter(|n| g.weights(n.inputs[0]).is_ok_and(|(t, _)| t.dims.len() == 2)).collect();
        let (mut syll, mut chars, mut pairs) = (None, None, None);
        for n in tables {
            match g.producer(n.inputs[1]) {
                _ if n.inputs[1] == "syll_ids" => syll = Some(Table::new(g, n.inputs[0])?),
                Ok(rest) if rest.op == "Mod" => pairs = Some(Pairs::new(g, n, g.producer(rest.inputs[0])?)?),
                _ => chars = Some(Table::new(g, n.inputs[0])?),
            }
        }
        let (Some(syll), Some(chars)) = (syll, chars) else { return Err(err("no embedding table")) };
        let mut net = Tcn { syll, chars, pairs, char_convs: vec![], proj: Linear { layer: E::layer(g, matmuls.first().ok_or_else(|| err("no projection"))?, false, None)?, bias: vec![], last: vec![] }, blocks: vec![], heads: vec![] };
        let hidden = net.proj.layer.p.outputs;
        let mut k = 0;
        while let Some(n) = convs.get(k) {
            let dims = &g.weights(n.inputs[1])?.0.dims;
            if dims.get(1) == Some(&net.chars.dim) && net.blocks.is_empty() && dims[0] != hidden {
                net.char_convs.push(CharConv { layer: E::layer(g, n, true, None)?, taps: dims[2], pad: n.pads.first().copied().unwrap_or(0) });
                k += 1;
                continue;
            }
            let mix = convs.get(k + 1).ok_or_else(|| err("half of a block"))?;
            let mix = E::layer(g, mix, false, None)?;
            let conv = E::layer(g, n, false, Some(mix.input))?;
            if (conv.p.inputs, conv.p.outputs, conv.p.taps, mix.p.inputs, mix.p.outputs, mix.p.taps) != (hidden, hidden, 3, hidden, hidden, 1) || n.pads != [n.dilation; 2] {
                return Err(err("unknown kind of block"));
            }
            let bias = [false, true].map(|left| [false, true].map(|right| E::bias(&conv.p, [left, true, right])));
            net.blocks.push(Block { conv, dilation: n.dilation, bias, mix });
            k += 2;
        }
        let mut heads: Vec<(usize, Linear<E>)> = vec![];
        for (k, n) in matmuls.iter().enumerate() {
            let layer = if k == 0 { None } else { Some(E::layer(g, n, false, None)?) };
            let width = layer.as_ref().map_or(&net.proj.layer, |l| l).p.width();
            let (mut bias, output) = if k == 0 { (g.first_bias(n)?, None) } else { g.follow(n)? };
            bias.resize(width, 0.0);
            match (layer, output) {
                (None, _) => net.proj.bias = bias,
                (Some(layer), Some(o)) => {
                    // "eb_vec": what CunCAPU adds to the punctuation logits of the last syllable
                    let last = if o == 0 { g.g.init.get("eb_vec").map(floats).transpose()?.unwrap_or_default() } else { vec![] };
                    heads.push((o, Linear { layer, bias, last }));
                }
                _ => return Err(err("a head that leads to no output")),
            }
        }
        heads.sort_by_key(|h| h.0);
        net.heads = heads.into_iter().map(|h| h.1).collect();
        if net.blocks.is_empty() || net.heads.is_empty() || net.proj.layer.p.inputs <= net.others() || net.heads.iter().any(|h| h.layer.p.inputs != hidden)
            || net.char_convs.iter().any(|c| c.pad >= c.taps) { return Err(err("not a model of CunCAPU or CunSeg")); }
        Ok(net)
    }

    /// Inputs of the first layer that are not features.
    fn others(&self) -> usize { self.own() + self.pairs.as_ref().map_or(0, |p| 2 * p.table.dim) }
    fn own(&self) -> usize { self.syll.dim + self.char_convs.iter().map(|c| c.layer.p.outputs).sum::<usize>() }

    /// Inputs of the first layer that depend on the syllable alone; the places for its neighbours stay empty.
    fn encode(&self, isa: Isa, busy: &mut Busy, syll: Syllable, out: &mut Vec<E>) -> Result<()> {
        let dim = self.chars.dim;
        let mut input = vec![0f32; self.proj.layer.p.inputs];
        self.syll.row(syll.id, &mut input)?;
        let mut letters = vec![0f32; CHARS * dim];
        for k in 0..CHARS { self.chars.row(syll.chars.get(k).copied().unwrap_or(0), &mut letters[k * dim..][..dim])?; }
        let mut at = self.syll.dim;
        for c in &self.char_convs {
            let p = &c.layer.p;
            let mut q = vec![E::zero(c.layer.input); (CHARS + 2 * c.taps) * dim];
            E::load(isa, &letters, c.layer.input, &mut q[c.pad * dim..][..CHARS * dim]);
            let (mut row, mut best) = (vec![E::default(); p.stride()], vec![if syll.chars.is_empty() { -10000.0 } else { 0f32 }; p.width()]);
            for k in 0..syll.chars.len().min(CHARS) {
                row[..p.inputs].copy_from_slice(&q[k * dim..][..p.inputs]);
                let mut v = vec![0f32; p.width()];
                E::linear(isa, p, &row, busy, &mut v);
                for (b, v) in best.iter_mut().zip(v) { *b = b.max(v); }
            }
            input[at..at + p.outputs].copy_from_slice(&best[..p.outputs]);
            at += p.outputs;
        }
        let feats = input.len() - self.others();
        if syll.feats.len() != feats { return Err(err(format!("the model wants {feats} features per syllable"))); }
        input[at..at + feats].copy_from_slice(&syll.feats);
        let start = out.len();
        out.resize(start + self.proj.layer.p.stride(), E::default());
        E::load(isa, &input, self.proj.layer.input, &mut out[start..start + input.len()]);
        Ok(())
    }
}

/// Characters per syllable that the models read.
const CHARS: usize = 16;

impl Walk<'_> {
    /// The bias of the projection: the first Add behind it.
    fn first_bias(&self, matmul: &Node) -> Result<Vec<f32>> {
        let mut name = matmul.outputs[0];
        for _ in 0..4 {
            let n = self.next(name)?;
            if n.op == "Add" { return floats(self.tensor(n.inputs[usize::from(n.inputs[0] == name)])?); }
            name = n.outputs[0];
        }
        Err(err("projection without a bias"))
    }
}

impl<E: Build> Linear<E> {
    fn add(&self, isa: Isa, x: &[f32], busy: &mut Busy, out: &mut [f32]) {
        let mut row = vec![E::default(); self.layer.p.stride()];
        E::load(isa, x, self.layer.input, &mut row[..x.len()]);
        E::linear(isa, &self.layer.p, &row, busy, out);
    }
}

impl<E: Build> Model for Tcn<E> {
    fn feats(&self) -> usize { self.proj.layer.p.inputs - self.others() }

    fn run(&self, isa: Isa, s: &mut Scratch, sylls: &[&str], encode: &dyn Fn(&str) -> Syllable) -> Result<()> {
        let mut buffers = std::mem::take(E::buffers(s));
        let done = self.run_in(&mut buffers, isa, s, sylls, encode);
        *E::buffers(s) = buffers;
        done
    }
}

impl<E: Build> Tcn<E> {
    fn run_in(&self, b: &mut Buffers<E>, isa: Isa, s: &mut Scratch, sylls: &[&str], encode: &dyn Fn(&str) -> Syllable) -> Result<()> {
        let (first, t) = (&self.proj.layer, sylls.len());
        let (stride, width) = (first.p.stride(), first.p.width());
        let Scratch { known, x, busy, heads, .. } = s;
        b.input.clear();
        let mut ids = vec![0; t + 2]; // 0 at both ends
        for (syll, id) in sylls.iter().zip(&mut ids[1..]) {
            let at;
            (at, *id) = match known.get(*syll) {
                Some(place) => *place,
                None => {
                    if known.len() >= CACHE_ROWS { known.clear(); b.known.clear(); }
                    let (new, at) = (encode(syll), b.known.len());
                    let id = new.id;
                    self.encode(isa, busy, new, &mut b.known)?;
                    known.insert((*syll).into(), (at, id));
                    (at, id)
                }
            };
            b.input.extend_from_slice(&b.known[at..at + stride]);
        }
        if let Some(pairs) = &self.pairs {
            let (dim, right) = (pairs.table.dim, first.p.inputs - pairs.table.dim);
            let (mut row, mut q) = (vec![0f32; dim], vec![E::default(); dim]);
            for k in 0..=t {
                pairs.row(ids[k], ids[k + 1], &mut row)?;
                E::load(isa, &row, first.input, &mut q);
                if k > 0 { b.input[(k - 1) * stride + right..][..dim].copy_from_slice(&q); }
                if k < t { b.input[k * stride + right - dim..][..dim].copy_from_slice(&q); }
            }
        }
        x.clear();
        for _ in 0..t { x.extend_from_slice(&self.proj.bias); }
        E::linear(isa, &first.p, &b.input, busy, x);
        let Buffers { conv: q, mix: r, zero, .. } = b;
        q.resize(t * width, E::default());
        r.resize(t * width, E::default());
        for block in &self.blocks {
            let (p, d) = (&block.conv.p, block.dilation);
            E::load(isa, x, block.conv.input, q);
            zero.clear();
            zero.resize(width, E::zero(block.conv.input));
            for b in 0..width / BLOCK {
                let mut a = 0;
                while a < t {
                    // up to 4 steps that have the same taps inside the sentence
                    let (left, right) = (a >= d, a + d < t);
                    let n = STEPS.min(if left { t } else { d } - a).min(if right { t - d } else { t } - a);
                    let row = |from: usize| std::array::from_fn(|k| if k < n { &q[(from + k) * width..][..width] } else { &zero[..] });
                    let mut taps: [[&[E]; STEPS]; 3] = [[&zero[..]; STEPS]; 3];
                    let mut used = 0;
                    for (tap, from) in [(left, a.wrapping_sub(d)), (true, a), (right, a + d)] { if tap { taps[used] = row(from); used += 1; } }
                    E::dense(isa, p, b, usize::from(!left), &taps[..used], n, &block.bias[usize::from(left)][usize::from(right)], &mut r[a * width..]);
                    a += n;
                }
            }
            E::linear(isa, &block.mix.p, r, busy, x);
        }
        heads.resize_with(self.heads.len(), Vec::new);
        for (h, out) in self.heads.iter().zip(heads) {
            out.clear();
            for x in x.chunks_exact(width) {
                let mut v = h.bias.clone();
                h.add(isa, &x[..h.layer.p.inputs], busy, &mut v);
                out.extend(&v[..h.layer.p.outputs]);
            }
            let start = out.len().saturating_sub(h.last.len());
            for (o, b) in out[start..].iter_mut().zip(&h.last) { *o += b; }
        }
        Ok(())
    }
}
