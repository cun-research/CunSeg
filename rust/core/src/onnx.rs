//! Reader for the part of the ONNX protobuf that the Cun models use. Every offset is checked: a cut or damaged file
//! gives an error. A valid file with another graph may still end in a panic: load only files made for this reader.
use crate::{err, Result};
use std::{borrow::Cow, collections::HashMap};

/// `raw` holds the little-endian values, whatever field of the message they came from.
pub struct Tensor<'a> { pub dims: Vec<usize>, pub raw: Cow<'a, [u8]> }

#[derive(Default)]
pub struct Node<'a> { pub op: &'a str, pub inputs: Vec<&'a str>, pub outputs: Vec<&'a str>, pub dilation: usize, pub pads: Vec<usize> }

#[derive(Default)]
pub struct Graph<'a> { pub nodes: Vec<Node<'a>>, pub init: HashMap<&'a str, Tensor<'a>>, pub outputs: Vec<&'a str> }

enum Field<'a> { Int(u64), Bytes(&'a [u8]) }

struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn varint(&mut self) -> Result<u64> {
        let mut v = 0u64;
        for shift in (0..64).step_by(7) {
            let (&b, rest) = self.0.split_first().ok_or_else(|| err("ONNX file is cut off"))?;
            self.0 = rest;
            v |= u64::from(b & 0x7f) << shift;
            if b < 0x80 { return Ok(v); }
        }
        Err(err("bad number in the ONNX file"))
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        if n > self.0.len() { return Err(err("ONNX file is cut off")); }
        let (a, b) = self.0.split_at(n);
        self.0 = b;
        Ok(a)
    }

    fn next(&mut self) -> Result<Option<(u64, Field<'a>)>> {
        if self.0.is_empty() { return Ok(None); }
        let key = self.varint()?;
        let field = match key & 7 {
            0 => Field::Int(self.varint()?),
            1 => Field::Bytes(self.take(8)?),
            2 => { let n = self.varint()?; Field::Bytes(self.take(usize::try_from(n).map_err(|_| err("bad length in the ONNX file"))?)?) }
            5 => Field::Bytes(self.take(4)?),
            _ => return Err(err("not an ONNX file")),
        };
        Ok(Some((key >> 3, field)))
    }
}

fn text(b: &[u8]) -> Result<&str> { std::str::from_utf8(b).map_err(|_| err("bad name in the ONNX file")) }

/// Repeated integers, packed or one by one.
fn ints(field: Field, out: &mut Vec<usize>) -> Result<()> {
    match field {
        Field::Int(v) => out.push(v as usize),
        Field::Bytes(b) => { let mut r = Reader(b); while !r.0.is_empty() { out.push(r.varint()? as usize); } }
    }
    Ok(())
}

fn tensor(b: &[u8]) -> Result<(&str, Tensor<'_>)> {
    let (mut r, mut name, mut t) = (Reader(b), "", Tensor { dims: vec![], raw: Cow::Borrowed(&[]) });
    while let Some((id, f)) = r.next()? {
        match (id, f) {
            (1, f) => ints(f, &mut t.dims)?,
            (8, Field::Bytes(v)) => name = text(v)?,
            (4 | 9, Field::Bytes(v)) => t.raw = Cow::Borrowed(v), // packed float_data has the layout of raw_data
            // int32_data: here only int8 and uint8 values, the zero points
            (5, f) => { let mut v = vec![]; ints(f, &mut v)?; t.raw.to_mut().extend(v.iter().map(|x| *x as u8)); }
            _ => {}
        }
    }
    Ok((name, t))
}

/// A node, and the value of a Constant.
fn node(b: &[u8]) -> Result<(Node<'_>, Option<Tensor<'_>>)> {
    let (mut r, mut n, mut constant) = (Reader(b), Node { dilation: 1, ..Node::default() }, None);
    while let Some((id, f)) = r.next()? {
        match (id, f) {
            (1, Field::Bytes(v)) => n.inputs.push(text(v)?),
            (2, Field::Bytes(v)) => n.outputs.push(text(v)?),
            (4, Field::Bytes(v)) => n.op = text(v)?,
            (5, Field::Bytes(v)) => {
                let (mut a, mut name, mut list) = (Reader(v), "", vec![]);
                while let Some((id, f)) = a.next()? {
                    match (id, f) {
                        (1, Field::Bytes(v)) => name = text(v)?,
                        (5, Field::Bytes(v)) => constant = Some(tensor(v)?.1),
                        (8, f) => ints(f, &mut list)?,
                        _ => {}
                    }
                }
                match name {
                    "dilations" => n.dilation = list.first().copied().unwrap_or(1),
                    "pads" => n.pads = list,
                    _ => {}
                }
            }
            _ => {}
        }
    }
    Ok((n, constant))
}

pub fn read(file: &[u8]) -> Result<Graph<'_>> {
    let (mut model, mut g) = (Reader(file), Graph::default());
    while let Some((id, f)) = model.next()? {
        let (7, Field::Bytes(b)) = (id, f) else { continue };
        let mut r = Reader(b);
        while let Some((id, f)) = r.next()? {
            match (id, f) {
                (1, Field::Bytes(v)) => {
                    let (n, constant) = node(v)?;
                    if let (Some(t), Some(name)) = (constant, n.outputs.first()) { g.init.insert(name, t); }
                    g.nodes.push(n);
                }
                (5, Field::Bytes(v)) => { let (name, t) = tensor(v)?; g.init.insert(name, t); }
                (12, Field::Bytes(v)) => {
                    let mut o = Reader(v);
                    while let Some((id, f)) = o.next()? { if let (1, Field::Bytes(v)) = (id, f) { g.outputs.push(text(v)?); } }
                }
                _ => {}
            }
        }
    }
    if g.nodes.is_empty() { return Err(err("not an ONNX file")); }
    Ok(g)
}
